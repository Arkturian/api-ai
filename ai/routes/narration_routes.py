"""
Narration / TTS Routes

POST /ai/tts/narrate                 — Full pipeline: text → AI dramatic preprocessing → ElevenLabs TTS → audio
POST /ai/tts/narrate/preview         — Preview only: returns the dramatic script without generating audio
POST /ai/tts/minimax                 — Direct MiniMax Speech-02 TTS (no dramatic preprocessing) — pay-as-you-go
POST /ai/tts/clone                   — MiniMax voice-cloning: ref-audio + name → voice_id — pay-as-you-go
POST /ai/tts/design                  — MiniMax voice design: text description → voice_id — pay-as-you-go
GET  /ai/tts/elevenlabs/subscription — quota/tier proxy so batch scripts can pre-flight without the key
POST /ai/tts/gemini                  — Gemini-TTS auf dem Ultra-Guthaben, nur bis 12.12.2026 (#2867)
GET  /ai/tts/gemini/stand            — Verbrauch und Deckel des Ultra-Guthabens (Betreiber)
"""
import logging
from typing import Optional

from fastapi import APIRouter, Depends, Form, Header, HTTPException, UploadFile, File
from ai import auth_guard as _ag
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ai.services.narration_service import (
    NarrationService,
    NarrationRequest,
    NarrationResponse,
)
from ai.provider_config import provider_missing

logger = logging.getLogger(__name__)
router = APIRouter()


def get_api_key():
    """Dependency placeholder — matches existing auth pattern."""
    import os
    return os.getenv("AI_API_KEY", "")


@router.get("/tts/elevenlabs/subscription")
async def elevenlabs_subscription(api_key: str = Depends(get_api_key),
                                  x_api_key: Optional[str] = Header(default=None, alias="X-API-KEY")):
    """Proxy for ElevenLabs ``GET /v1/user/subscription``.

    Lets batch scripts (ArTrack's pre-flight quota check, IACP
    2026-07-03) compare remaining character credits against the
    estimated batch size WITHOUT holding the ELEVENLABS_API_KEY
    themselves — the key stays server-side.

    Returns a trimmed view: tier, character_count, character_limit,
    remaining, next_reset_unix. Full upstream body under ``raw``.
    """
    import os
    import httpx

    key = os.getenv("ELEVENLABS_API_KEY", "").strip('"').strip("'")
    if not key:
        raise provider_missing("elevenlabs")
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(
                "https://api.elevenlabs.io/v1/user/subscription",
                headers={"xi-api-key": key},
            )
    except httpx.HTTPError as e:
        raise HTTPException(
            status_code=502,
            detail={"error": "elevenlabs_unreachable", "exc": str(e)[:200]},
        )
    if r.status_code != 200:
        try:
            body = r.json()
        except Exception:
            body = {"raw": r.text[:300]}
        raise HTTPException(
            status_code=502,
            detail={
                "error": "elevenlabs_subscription_error",
                "upstream_status": r.status_code,
                "upstream_body": body,
            },
        )
    data = r.json()
    count = int(data.get("character_count") or 0)
    limit = int(data.get("character_limit") or 0)
    return {
        "tier": data.get("tier"),
        "character_count": count,
        "character_limit": limit,
        "remaining": max(0, limit - count),
        "next_reset_unix": data.get("next_character_count_reset_unix"),
        # #2938: das volle Konto (Rechnungsdaten, Stimmen-Limits) nur fuer den Betreiber.
        **({"raw": data} if _ag.ist_betreiber(x_api_key) else {}),
    }


@router.get("/tts/elevenlabs/cost-status", dependencies=[Depends(_ag.betreiber)])
async def elevenlabs_cost_status():
    """Unser Zeichenzaehler plus ElevenLabs' eigene Abrechnung nebeneinander.

    Story (13.09.): eine Tonengine, die je Szene fuenf Spuren erzeugt,
    multipliziert Aufrufe auf einem Topf, der bis heute in keinem Zaehler
    stand. Hier steht er — und die Sperre greift in jedem Pfad VOR dem
    Sprechen (429 unser Deckel, 402 Kontingent beim Anbieter).
    """
    from ai.services.elevenlabs_cost_tracker import elevenlabs_cost_tracker
    status = elevenlabs_cost_tracker.get_status()
    status["subscription"] = elevenlabs_cost_tracker.subscription_snapshot()
    return status


@router.get("/tts/narrate/{request_id}")
async def narrate_status(request_id: str):
    """Dauerhafter Status eines narrate-Auftrags mit request_id. 404 fuer
    unbekannte Kennungen; `preview` ist ein Endpunkt, keine Kennung."""
    from ai.services import narrate_jobs
    if request_id == "preview" or not narrate_jobs.request_id_ok(request_id):
        raise HTTPException(status_code=404, detail={"error": "unknown_request_id", "request_id": request_id})
    d = narrate_jobs.lesen(request_id)
    if not d or d.get("kind", "narrate") != "narrate":
        raise HTTPException(status_code=404, detail={"error": "unknown_request_id", "request_id": request_id})
    d["stage_semantics"] = narrate_jobs.STAGE_SEMANTICS
    return d


def _narrate_auftrag(request_id: str) -> dict:
    from ai.services import narrate_jobs
    if request_id == "preview" or not narrate_jobs.request_id_ok(request_id):
        raise HTTPException(status_code=404, detail={"error": "unknown_request_id", "request_id": request_id})
    d = narrate_jobs.lesen(request_id)
    if not d or d.get("kind", "narrate") != "narrate":
        raise HTTPException(status_code=404, detail={"error": "unknown_request_id", "request_id": request_id})
    return d


@router.get("/tts/narrate/{request_id}/alignment")
async def narrate_alignment(request_id: str):
    """Rohes Zeichen-Alignment (ElevenLabs) des Auftrags, je Textstueck mit
    Zeitversatz. 404 `alignment_not_stored`, wenn der Auftrag vor dem
    13.09.2026 lief oder ohne with_timestamps."""
    from ai.services import narrate_jobs
    _narrate_auftrag(request_id)
    a = narrate_jobs.nebendatei_lesen(request_id, "alignment")
    if a is None:
        raise HTTPException(status_code=404, detail={"error": "alignment_not_stored", "request_id": request_id})
    return a


@router.post("/tts/narrate/{request_id}/correct")
async def narrate_correct(request_id: str):
    """Korrektur OHNE Neusprechen aus dem gespeicherten Zeichen-Alignment:
    Woerter neu gruppiert (jeder Weissraum trennt), Vertrag bereinigt,
    Enden auf die gemessene Dauer geklemmt (benannt). Ergebnis ersetzt
    das gespeicherte, traegt `corrected_from`, Replay liefert es. Kein
    Anbieteraufruf, keine Zeichen. 409 `alignment_not_stored`, wenn der
    Stoff fehlt — dann gibt es aus Daten nichts zu korrigieren."""
    from ai.services import narrate_jobs, tts_service
    from ai.services.narration_service import bereinige_wortzeiten, klemme_wortzeiten
    d = _narrate_auftrag(request_id)
    if d.get("state") != "done":
        raise HTTPException(status_code=409, detail={"error": "not_done", "request_id": request_id, "state": d.get("state")})
    a = narrate_jobs.nebendatei_lesen(request_id, "alignment")
    if a is None:
        raise HTTPException(status_code=409, detail={
            "error": "alignment_not_stored", "request_id": request_id,
            "hint": "Ohne gespeichertes Zeichen-Alignment gibt es aus Daten nichts neu zu gruppieren; neu sprechen ist eine eigene Entscheidung."})
    alt = d["result"]
    woerter = []
    for chunk in a.get("chunks", []):
        woerter.extend(tts_service.gruppiere_woerter(
            chunk.get("characters", []), chunk.get("character_start_times_seconds", []),
            chunk.get("character_end_times_seconds", []), float(chunk.get("time_offset", 0.0))))
    woerter, verworfen = bereinige_wortzeiten(woerter)
    fc, sr = alt.get("frame_count"), alt.get("sample_rate")
    dauer = (fc / sr) if fc and sr else alt.get("duration_seconds")
    woerter, geklemmt, ueberhang_ms, zu_kurz = klemme_wortzeiten(woerter, dauer)
    neu = dict(alt)
    neu.update({
        "word_timestamps": woerter, "word_timestamps_dropped": verworfen + zu_kurz,
        "word_timestamps_clamped": geklemmt, "alignment_clamped_ms": ueberhang_ms,
        "duration_seconds": dauer, "timestamps_source": "elevenlabs_alignment",
        "timestamp_granularity": "word", "alignment_stored": True,
    })
    aenderungen = [
        {"field": "word_timestamps", "what": "regrouped_from_character_alignment",
         "words_before": len(alt.get("word_timestamps") or []), "words_after": len(woerter)},
        {"field": "word_timestamps[].end", "what": "clamped_to_duration", "count": geklemmt, "max_overrun_ms": ueberhang_ms},
    ]
    try:
        return narrate_jobs.korrigieren(request_id, neu, aenderungen, "stored_character_alignment")
    except narrate_jobs.KorrekturAbgelehnt as e:
        raise HTTPException(status_code=e.status_code, detail=e.detail)


@router.post("/tts/narrate", response_model=NarrationResponse)
async def narrate(req: NarrationRequest, api_key: str = Depends(get_api_key)):
    """
    Dramaturgical TTS — AI-enriched narration in one call.

    Takes plain text + character profile + context, uses an AI agent to build
    a dramaturgically enriched script, then generates audio via ElevenLabs.

    **Character**: Who speaks (name, voice_id, personality, speaking_style)
    **Context**: What kind of content (story_scene, annotation, audioguide), mood, audience
    **Config**: TTS settings (stability, clarity, speed, preprocessing on/off)

    Returns audio (optionally saved to Storage API) + the dramatic script used.
    """
    service = NarrationService()
    from ai.services import narrate_jobs
    rid = req.request_id
    if rid:
        if not narrate_jobs.request_id_ok(rid):
            raise HTTPException(status_code=422, detail={"error": "invalid_request_id",
                                "hint": "8-128 Zeichen aus [A-Za-z0-9_.:-]"})
        h = narrate_jobs.payload_hash(req)
        # Erster Anspruch atomar (O_EXCL); verliert er, gilt der Eintrag
        # des Gewinners — zwei gleichzeitige Aufrufe sprechen nie beide.
        try:
            gewonnen = narrate_jobs.reservieren(rid, h, kind="narrate")
        except narrate_jobs.ClaimConflict:
            gewonnen = None
        alt_eintrag = None if gewonnen else narrate_jobs.lesen(rid)
        if not gewonnen and not alt_eintrag:
            # Anspruch verloren, Eintrag (noch) nicht lesbar: nie sprechen.
            raise HTTPException(status_code=409, detail={"error": "narration_in_progress", "request_id": rid,
                                "retry_after_s": 5, "claim": "conflict"}, headers={"Retry-After": "5"})
        if alt_eintrag:
            if alt_eintrag.get("kind", "narrate") != "narrate":
                raise HTTPException(status_code=409, detail={"error": "request_id_belongs_to_other_endpoint",
                                    "request_id": rid, "kind": alt_eintrag.get("kind")})
            if alt_eintrag.get("payload_hash") != h:
                raise HTTPException(status_code=409, detail={
                    "error": "request_id_payload_mismatch", "request_id": rid,
                    "stored_hash": alt_eintrag.get("payload_hash"), "given_hash": h})
            st = alt_eintrag.get("state")
            if alt_eintrag.get("tombstone"):
                raise HTTPException(status_code=410, detail={
                    "error": "request_id_tombstoned", "request_id": rid,
                    "hint": "Ergebnis nach 30 Tagen entfernt; die Kennung bleibt belegt. Neue Kennung waehlen."})
            if st == "done":
                r = NarrationResponse(**narrate_jobs.wiederholung(alt_eintrag))  # 6701/I21: 410 bei privat
                r.replayed = True
                r.request_id = rid
                return r
            if st == "running":
                if not alt_eintrag.get("stale") or not req.respeak_stale:
                    raise HTTPException(status_code=409, detail={
                        "error": "narration_in_progress", "request_id": rid, "retry_after_s": 5,
                        "stale": bool(alt_eintrag.get("stale")),
                        "hint": ("Verwaist heisst nicht abgeschlossen und nicht unbezahlt. Neusprechen nur "
                                 "ausdruecklich mit respeak_stale=true." if alt_eintrag.get("stale") else "laeuft")},
                        headers={"Retry-After": "5"})
                # stale + ausdrueckliche Zustimmung: atomarer Wiederanspruch
                try:
                    neu = narrate_jobs.uebernehmen(rid, h, "narrate",
                                                   lambda a: a.get("state") == "running" and a.get("stale"))
                except narrate_jobs.ClaimConflict:
                    neu = None
                if not neu:
                    raise HTTPException(status_code=409, detail={"error": "narration_in_progress", "request_id": rid,
                                        "retry_after_s": 5, "claim": "conflict"}, headers={"Retry-After": "5"})
                d = narrate_jobs.lesen(rid); d["respoken_from_stale"] = True; narrate_jobs.schreiben(d)
            elif st == "failed":
                if alt_eintrag.get("failed_stage") in ("tts", "save"):
                    raise HTTPException(status_code=409, detail={
                        "error": "narration_failed_after_tts", "request_id": rid,
                        "failed_stage": alt_eintrag.get("failed_stage"),
                        "hint": ("Der Fehler kam nach dem Sprechen; Zeichen koennen verbraucht sein. "
                                 "Neue request_id waehlen, wenn bewusst neu gesprochen werden soll."),
                        "error_detail": alt_eintrag.get("error")})
                # failed vor dem Sprechen (pre_tts/prepare): neu erlaubt, atomar
                try:
                    neu = narrate_jobs.uebernehmen(rid, h, "narrate",
                                                   lambda a: a.get("state") == "failed" and a.get("failed_stage") in ("pre_tts", "prepare"))
                except narrate_jobs.ClaimConflict:
                    neu = None
                if not neu:
                    raise HTTPException(status_code=409, detail={"error": "narration_in_progress", "request_id": rid,
                                        "retry_after_s": 5, "claim": "conflict"}, headers={"Retry-After": "5"})
    # #4257: Tagesgrenze eines Dienst-JWT in Zeichen, vor dem Anbieter.
    from ai.services import dienst_jwt as _dj
    try:
        _dj.narrate_buchen(len(req.text or ""))
    except HTTPException as e:
        if rid:
            narrate_jobs.scheitern(rid, e.status_code, e.detail)
        raise
    try:
        result = await service.generate(req)
        if rid:
            result.request_id = rid
            narrate_jobs.abschliessen(rid, result.model_dump())
        return result
    except HTTPException as e:
        if rid:
            narrate_jobs.scheitern(rid, e.status_code, e.detail)
        raise
    except Exception as e:
        if rid:
            narrate_jobs.scheitern(rid, None, str(e)[:300])
        # Classify ElevenLabs failures on the exception's ATTRIBUTES
        # (.status_code / .body), not on its class.
        #
        # Why: the previous version imported APIError / AuthorizationError /
        # RateLimitError from `elevenlabs` and matched with isinstance().
        # None of those names exist in the installed SDK — it raises
        # `elevenlabs.core.api_error.ApiError`. The import therefore threw,
        # the bare `except` fell back to empty tuples, every isinstance()
        # was False, and every ElevenLabs error fell through to the generic
        # 500. The mapping was dead from the day it was written (#527), and
        # the silent import fallback is exactly what hid it. Duck-typing on
        # the attributes survives SDK renames; no import, nothing to break.
        status = getattr(e, "status_code", None)
        body = getattr(e, "body", None)
        code = ""
        if isinstance(body, dict):
            _d = body.get("detail")
            if isinstance(_d, dict):
                code = _d.get("code") or _d.get("status") or ""
            elif isinstance(_d, str):
                code = _d

        # Quota first: ElevenLabs reports an exhausted character quota as
        # HTTP 401 (not 402/429) with body.detail.code=quota_exceeded, so a
        # plain status check would misfile it as an auth failure.
        if code == "quota_exceeded" or code == "quota_exceeded_free_tier":
            raise HTTPException(
                status_code=429,
                detail={
                    "error": "elevenlabs_quota_exceeded",
                    "elevenlabs_status": status,
                    "elevenlabs_code": code,
                    "elevenlabs_body": body,
                    "hint": (
                        "ElevenLabs character quota is exhausted. It reports "
                        "this as HTTP 401 with body.detail.code="
                        "quota_exceeded; we re-map it to 429 so callers can "
                        "distinguish 'out of credits' (retry after top-up or "
                        "next billing cycle) from a real auth failure. "
                        "body.detail.message carries the exact credit counts."
                    ),
                },
            )
        if status == 429:
            raise HTTPException(
                status_code=429,
                detail={
                    "error": "elevenlabs_rate_limited",
                    "elevenlabs_status": status,
                    "elevenlabs_code": code,
                    "elevenlabs_body": body,
                    "hint": "ElevenLabs per-minute rate limit hit. Back off and retry.",
                },
            )
        if status in (401, 403):
            raise HTTPException(
                status_code=401,
                detail={
                    "error": "elevenlabs_auth_failed",
                    "elevenlabs_status": status,
                    "elevenlabs_code": code,
                    "elevenlabs_body": body,
                    "hint": (
                        "ElevenLabs returned 401/403. A 401 does NOT always "
                        "mean auth — inspect elevenlabs_code: "
                        "'needs_authorization' = missing/bad key (check "
                        "`systemctl show api-ai -p EnvironmentFiles`); "
                        "'missing_permissions' = scoped key lacks a scope; "
                        "'quota_exceeded' is handled as 429 above."
                    ),
                },
            )
        if status is not None:
            raise HTTPException(
                status_code=502,
                detail={
                    "error": "elevenlabs_api_error",
                    "elevenlabs_status": status,
                    "elevenlabs_code": code,
                    "elevenlabs_body": body,
                    "hint": "ElevenLabs returned a non-2xx that is not auth, rate-limit or quota.",
                },
            )
        # No status_code attribute -> not an ElevenLabs API error at all.
        logger.exception(f"Narration failed with unclassified exception: {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "narration_failed",
                "exception_type": type(e).__name__,
                "message": str(e)[:500],
            },
        )


@router.post("/tts/narrate/preview")
async def narrate_preview(req: NarrationRequest, api_key: str = Depends(get_api_key)):
    """
    Preview the dramatic script without generating audio.

    Useful for reviewing/adjusting the AI's dramaturgical choices
    before spending TTS credits.
    """
    service = NarrationService()
    try:
        # Dieselbe Herkunft wie im Sprechpfad (Story-Codex, q-d98ba93140f0):
        # bis 13.09. lief die Vorschau immer nicht-strikt und zeigte weder
        # `prepared` noch Quelle — eine Vorabpruefung konnte ein
        # aufbereitetes Ergebnis vortaeuschen, das der Rueckfall war.
        script, quelle, modell = await service._preprocess_text_mit_herkunft(req)
        return JSONResponse(content={
            "dramatic_script": script,
            "original_text": req.text,
            "character": req.character.name,
            "mood": req.context.mood,
            "prepared": quelle.startswith("chatgpt:"),
            "preparation_source": quelle,
            "preprocessing_model": modell,
            "preparation_strict": bool(req.config.preparation_strict),
        })
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Preview failed: {str(e)}")


# ── MiniMax Speech-02 TTS (PR-3) ──────────────────────────────────────
#
# Separate endpoint family from /tts/narrate because MiniMax-Speech-02
# is a direct text→audio call without the ElevenLabs dramatic-preprocessing
# pipeline. Keeping them split avoids leaking provider-specific knobs into
# the narration_service abstraction.

class MinimaxTTSRequest(BaseModel):
    text: str = Field(..., description="Text to synthesize")
    voice_id: str = Field(
        default="male-qn-qingse",
        description="Voice ID — built-in preset or a custom cloned voice from /tts/clone",
    )
    model: str = Field(default="speech-02-hd", description="MiniMax TTS model id")
    speed: float = Field(default=1.0, ge=0.5, le=2.0, description="Playback speed")
    emotion: Optional[str] = Field(
        default=None,
        description="Optional: happy / sad / angry / neutral / surprised / fearful / disgusted",
    )
    language: str = Field(
        default="auto",
        description="ISO-like code or 'auto' — MiniMax detects from text",
    )
    collection_id: str = Field(
        default="tts-audio", description="Storage collection for the generated MP3"
    )
    link_id: Optional[str] = Field(default=None)
    confirm_api_billing: bool = Field(
        default=False,
        description="Required true — MiniMax TTS is pay-as-you-go billed per 1k chars",
    )


@router.post("/tts/minimax")
async def tts_minimax(req: MinimaxTTSRequest, api_key: str = Depends(get_api_key)):
    """Direct MiniMax Speech-02 TTS — no dramatic preprocessing.

    Pay-as-you-go: per-1k-chars pricing tracked via `minimax_cost_tracker`.
    Caller must opt in via `confirm_api_billing=true`; the federation-shared
    25 EUR/month cap applies regardless of the flag.
    """
    import base64
    from ai.clients.minimax_client import post_json, base_resp_failed
    from ai.clients.storage_client import save_file_and_record
    from ai.services.minimax_cost_tracker import minimax_cost_tracker
    from ai.routes.text_ai_routes import _check_minimax_billing_gate

    _check_minimax_billing_gate(req.confirm_api_billing, endpoint="minimax-tts")

    logger.info(
        f"MiniMax TTS: model={req.model}, voice={req.voice_id}, "
        f"chars={len(req.text)}, speed={req.speed}"
    )

    voice_setting = {"voice_id": req.voice_id, "speed": req.speed}
    if req.emotion:
        voice_setting["emotion"] = req.emotion

    payload = {
        "model": req.model,
        "text": req.text,
        "voice_setting": voice_setting,
        "audio_setting": {"format": "mp3", "sample_rate": 32000, "bitrate": 128000},
        "stream": False,
        "language_boost": req.language if req.language and req.language != "auto" else None,
    }
    payload = {k: v for k, v in payload.items() if v is not None}

    body = await post_json("t2a_v2", payload, timeout=120.0)
    err = base_resp_failed(body)
    if err:
        raise HTTPException(
            status_code=502,
            detail={"error": "minimax_tts_failed", "upstream_msg": err},
        )

    # MiniMax returns audio bytes hex-encoded in data.audio
    audio_data = (body.get("data") or {}).get("audio")
    if not audio_data:
        raise HTTPException(
            status_code=502,
            detail={"error": "minimax_no_audio_returned", "upstream_body": body},
        )

    try:
        # MiniMax docs: ``audio`` is a hex string of the raw bytes
        audio_bytes = bytes.fromhex(audio_data)
    except ValueError:
        # Some accounts return base64 instead — fall back gracefully
        try:
            audio_bytes = base64.b64decode(audio_data)
        except Exception as e:
            raise HTTPException(
                status_code=502,
                detail={"error": "minimax_audio_decode_failed", "exc": str(e)[:120]},
            )

    request_id = body.get("trace_id") or body.get("request_id") or "unknown"
    filename = f"tts_minimax_{request_id[:12]}.mp3"

    saved_obj = await save_file_and_record(
        data=audio_bytes,
        original_filename=filename,
        context="tts-generation",
        is_public=True,
        collection_id=req.collection_id,
        link_id=req.link_id,
    )

    minimax_cost_tracker.track_tts(model="minimax-speech-02", chars=len(req.text))

    extra_info = body.get("extra_info") or {}
    return {
        "id": saved_obj.id,
        "audio_url": saved_obj.file_url,
        "file_url": saved_obj.file_url,
        "storage_object_id": saved_obj.id,
        "model": req.model,
        "voice_id": req.voice_id,
        "char_count": len(req.text),
        "audio_length_ms": extra_info.get("audio_length"),
        "request_id": request_id,
    }


@router.post("/tts/clone")
async def tts_voice_clone(
    name: str = Form(..., description="Display name for the voice profile"),
    file: UploadFile = File(..., description="Reference audio ~10 seconds (mp3/wav/m4a)"),
    confirm_api_billing: str = Form(
        "false", description="Must be 'true'/'1'/'yes' — pay-as-you-go billed per clone job"
    ),
    api_key: str = Depends(get_api_key),
):
    """MiniMax voice-cloning: 10s reference audio + name → voice_id.

    The returned ``voice_id`` is reusable indefinitely in subsequent
    ``/ai/tts/minimax`` calls. The clone job itself is billed once
    (~$0.10); subsequent TTS at standard per-1k-chars pricing.
    """
    from ai.clients.minimax_client import post_multipart, base_resp_failed
    from ai.services.minimax_cost_tracker import minimax_cost_tracker
    from ai.routes.text_ai_routes import _check_minimax_billing_gate

    confirmed_bool = str(confirm_api_billing).lower() in ("true", "1", "yes", "y")
    _check_minimax_billing_gate(confirmed_bool, endpoint="minimax-voice-clone")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Reference audio file is empty.")

    logger.info(
        f"MiniMax voice clone: name='{name}', ref_audio={file.filename}, bytes={len(data)}"
    )

    body = await post_multipart(
        path="voice_clone",
        fields={"voice_name": name, "purpose": "voice_clone"},
        files={
            "file": (
                file.filename or "reference.mp3",
                data,
                file.content_type or "audio/mpeg",
            )
        },
        timeout=180.0,
    )
    err = base_resp_failed(body)
    if err:
        raise HTTPException(
            status_code=502,
            detail={"error": "minimax_voice_clone_failed", "upstream_msg": err},
        )

    voice_id = body.get("voice_id") or (body.get("data") or {}).get("voice_id")
    if not voice_id:
        raise HTTPException(
            status_code=502,
            detail={"error": "minimax_no_voice_id_returned", "upstream_body": body},
        )

    minimax_cost_tracker.track_voice_clone()

    return {
        "voice_id": voice_id,
        "name": name,
        "ref_audio_filename": file.filename,
        "ref_audio_bytes": len(data),
        "hint": f"Use voice_id='{voice_id}' in subsequent /ai/tts/minimax calls",
    }


# ── MiniMax Voice Design (PR #99) ─────────────────────────────────────
#
# Design a NEW voice from a free-text description — no reference audio
# needed (that's /tts/clone's job). MiniMax's /v1/voice_design takes
# {prompt, preview_text} and returns a persistent voice_id plus a
# hex-encoded trial audio speaking the preview_text with the freshly
# designed voice. The voice_id is immediately usable in /tts/minimax.
#
# Use case (Alex, 2026-07-03): character voices for the Tscheppaschlucht
# audio guides — "Eule Tschauko" + "Tschauko" run on MiniMax-designed
# voices; only Dr. Peter Tschauko stays on ElevenLabs.
#
# Verified live against api.minimax.io before writing this endpoint:
#   POST /v1/voice_design {"prompt": "...", "preview_text": "..."}
#   → {"voice_id": "ttv-voice-...", "trial_audio": "<hex>",
#      "base_resp": {"status_code": 0}}

class MinimaxVoiceDesignRequest(BaseModel):
    prompt: str = Field(
        ...,
        description=(
            "Free-text voice description — character, age, tone, accent, "
            "speaking style. English prompts work best, the designed "
            "voice speaks whatever language preview_text/TTS text is in."
        ),
    )
    preview_text: str = Field(
        ...,
        description="Text the trial audio will speak (in the target language).",
    )
    voice_name: Optional[str] = Field(
        default=None,
        description="Display name stored alongside the trial audio in Storage.",
    )
    confirm_api_billing: bool = Field(
        default=False,
        description="Must be true — pay-as-you-go billed per design call.",
    )


@router.post("/tts/design")
async def tts_voice_design(
    req: MinimaxVoiceDesignRequest, api_key: str = Depends(get_api_key)
):
    """MiniMax voice design: free-text description → persistent voice_id.

    Returns the new ``voice_id`` (reusable in ``/ai/tts/minimax``) plus
    the trial audio saved to Storage so the caller can listen before
    committing to the voice.
    """
    from ai.clients.minimax_client import post_json, base_resp_failed
    from ai.clients.storage_client import save_file_and_record
    from ai.services.minimax_cost_tracker import minimax_cost_tracker
    from ai.routes.text_ai_routes import _check_minimax_billing_gate

    _check_minimax_billing_gate(req.confirm_api_billing, endpoint="minimax-voice-design")

    logger.info(
        f"MiniMax voice design: name='{req.voice_name or 'unnamed'}', "
        f"prompt={len(req.prompt)} chars, preview={len(req.preview_text)} chars"
    )

    body = await post_json(
        "voice_design",
        {"prompt": req.prompt, "preview_text": req.preview_text},
        timeout=120.0,
    )
    err = base_resp_failed(body)
    if err:
        raise HTTPException(
            status_code=502,
            detail={"error": "minimax_voice_design_failed", "upstream_msg": err},
        )

    voice_id = body.get("voice_id") or ""
    trial_hex = body.get("trial_audio") or ""
    if not voice_id:
        raise HTTPException(
            status_code=502,
            detail={"error": "minimax_no_voice_id_returned", "upstream_keys": list(body.keys())},
        )

    # Persist the trial audio so the operator can listen via a plain URL.
    audio_url = None
    storage_id = None
    if trial_hex:
        try:
            audio_bytes = bytes.fromhex(trial_hex)
            safe_name = (req.voice_name or "voice_design").replace(" ", "_")[:40]
            obj = await save_file_and_record(
                data=audio_bytes,
                original_filename=f"voice_design_{safe_name}_{voice_id[-8:]}.mp3",
                context=f"MiniMax voice design trial: {req.voice_name or voice_id}",
                is_public=True,
            )
            storage_id = obj.id
            audio_url = obj.file_url
        except Exception as e:
            # Trial-audio persistence is a nicety — the voice_id is the
            # actual product. Don't fail the request over a storage hiccup.
            logger.warning(f"voice design trial-audio save failed: {e}")

    # Cost posture: MiniMax bills voice design per call in the same
    # PAYG lane as cloning; reuse the clone counter until the tracker
    # grows a dedicated bucket.
    minimax_cost_tracker.track_voice_clone(model="minimax-voice-design")

    return {
        "voice_id": voice_id,
        "voice_name": req.voice_name,
        "trial_audio_storage_id": storage_id,
        "trial_audio_url": audio_url,
        "hint": (
            f"Use voice_id='{voice_id}' in subsequent /ai/tts/minimax calls. "
            "Listen to trial_audio_url first — if the voice isn't right, "
            "call /tts/design again with a refined prompt."
        ),
    }


# ── Gemini TTS auf dem Ultra-Guthaben (#2867) ─────────────────────────
#
# Nur bis GOOGLE_ULTRA_BIS (13.12.2026), Tages- und Gesamtdeckel in
# ai.services.google_ultra. Gemini liefert PCM s16le 24 kHz mono; wir
# wandeln in MP3 und legen es im Storage ab.

GEMINI_TTS_MAX_ZEICHEN = 5000
# Vorab-Schaetzung der Sprechdauer: lieber zu lang als zu kurz, damit die
# Reservierung den Deckel nicht unterlaeuft (gesprochen ~14 Zeichen/s).
GEMINI_TTS_ZEICHEN_JE_MINUTE = 600


class GeminiTTSRequest(BaseModel):
    text: str = Field(..., description="Zu sprechender Text, hoechstens 5000 Zeichen")
    model: Optional[str] = Field(default=None, description="gemini-3.8-flash-tts (Vorgabe) | gemini-3.8-flash-lite-tts")
    voice: str = Field(default="Kore", description="Vorgefertigte Gemini-Stimme, z. B. Kore, Puck, Charon, Aoede")
    style: Optional[str] = Field(default=None, description="Optionale Sprechanweisung, z. B. 'ruhig und warm'")
    collection_id: str = Field(default="tts-audio")
    link_id: Optional[str] = Field(default=None)
    confirm_api_billing: bool = Field(default=False, description="Pflicht: true (Ultra-Guthaben, #2867)")


def _pcm_zu_mp3(pcm: bytes, rate: int = 24000) -> bytes:
    import subprocess
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "s16le", "-ar", str(rate), "-ac", "1",
         "-i", "pipe:0", "-codec:a", "libmp3lame", "-b:a", "128k", "-f", "mp3", "pipe:1"],
        input=pcm, capture_output=True, timeout=120,
    )
    if r.returncode != 0 or not r.stdout:
        raise HTTPException(status_code=502, detail={"error": "mp3_wandlung_fehlgeschlagen",
                                                     "stderr": r.stderr.decode("utf-8", "ignore")[:300]})
    return r.stdout


@router.post("/tts/gemini")
async def tts_gemini(
    req: GeminiTTSRequest,
    authorization: Optional[str] = Header(None),
    x_agent_name: Optional[str] = Header(None, alias="X-Agent-Name"),
    api_key: str = Depends(get_api_key),
):
    """Gemini-TTS ueber die Gemini-API, bezahlt aus dem Ultra-Guthaben (#2867).

    Nur bis 12.12.2026. confirm_api_billing=true ist Pflicht. Tages- und
    Gesamtdeckel: GET /ai/tts/gemini/stand."""
    from ai.services import google_ultra as gu
    from ai.services.bild_verbrauch import aufrufer as _aufrufer
    from ai.clients.storage_client import save_file_and_record

    if not req.confirm_api_billing:
        raise HTTPException(status_code=403, detail={
            "error": "api_billing_confirmation_required", "endpoint": "tts-gemini",
            "hint": "Bezahlt aus dem Google-Ultra-Guthaben. confirm_api_billing: true senden.",
        })
    modell = gu.freigabe("tts", req.model)
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=422, detail={"error": "text_leer"})
    if len(text) > GEMINI_TTS_MAX_ZEICHEN:
        raise HTTPException(status_code=422, detail={"error": "text_zu_lang", "max_zeichen": GEMINI_TTS_MAX_ZEICHEN,
                                                     "zeichen": len(text)})
    wer, _q = _aufrufer(authorization, x_agent_name)
    res = gu.reservieren("tts", modell, len(text) / GEMINI_TTS_ZEICHEN_JE_MINUTE, aufrufer=wer)

    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=gu.schluessel())
        inhalt = f"{req.style.strip()}: {text}" if req.style and req.style.strip() else text
        antwort = client.models.generate_content(
            model=modell,
            contents=inhalt,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=req.voice)
                    )
                ),
            ),
        )
        pcm = b""
        mime = ""
        for kand in (antwort.candidates or []):
            for teil in ((kand.content and kand.content.parts) or []):
                daten = getattr(teil, "inline_data", None)
                if daten and daten.data:
                    pcm += daten.data
                    mime = mime or (daten.mime_type or "")
        if not pcm:
            raise HTTPException(status_code=502, detail={"error": "gemini_kein_audio"})
        rate = 24000
        if "rate=" in mime:
            try:
                rate = int(mime.split("rate=")[1].split(";")[0])
            except ValueError:
                pass
        sekunden = len(pcm) / (rate * 2)
        mp3 = _pcm_zu_mp3(pcm, rate)
    except HTTPException as e:
        if e.status_code >= 500:
            gu.stornieren(res, grund=str(e.detail)[:200])
        raise
    except Exception as e:
        gu.stornieren(res, grund=type(e).__name__)
        logger.error(f"Gemini-TTS: {type(e).__name__}: {str(e)[:300]}")
        raise HTTPException(status_code=502, detail={"error": "gemini_tts_fehlgeschlagen",
                                                     "upstream": str(e)[:300]})

    # Abgerechnet ist ab hier: Google hat geliefert. Scheitert die Ablage,
    # bleibt die Buchung stehen.
    ist = gu.abrechnen(res, sekunden / 60.0, zeichen=len(text))
    gespeichert = await save_file_and_record(
        data=mp3,
        original_filename=f"tts_gemini_{res.id}.mp3",
        context="tts-generation",
        is_public=True,
        collection_id=req.collection_id,
        link_id=req.link_id,
    )
    return {
        "id": gespeichert.id,
        "audio_url": gespeichert.file_url,
        "file_url": gespeichert.file_url,
        "storage_object_id": gespeichert.id,
        "model": modell,
        "voice": req.voice,
        "char_count": len(text),
        "duration_s": round(sekunden, 2),
        "kosten_usd": ist,
        "abrechnung": "google-ultra-guthaben",
    }


@router.get("/tts/gemini/stand", dependencies=[Depends(_ag.betreiber)])
async def tts_gemini_stand():
    """Verbrauch des Ultra-Guthabens (Transkription + TTS), Deckel, Ablauf."""
    from ai.services import google_ultra as gu
    return gu.stand()
