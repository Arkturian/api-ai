"""
Audio AI Routes
===============

Endpoints for audio generation:
- Text-to-Speech (TTS) & Dialog Generation
- Sound Effects (SFX)
- Music Generation
"""

from fastapi import APIRouter, Depends, HTTPException, File, Form, Query, UploadFile, Header
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel
from typing import Dict, Any, Optional
import logging
import time
import re
import io
import os
import json
import base64
import asyncio

logger = logging.getLogger(__name__)
router = APIRouter()


# Import models and services
import sys
sys.path.insert(0, '/Volumes/DatenAP/Code/api-ai/ai/services')

from ai.services.tts_models import SpeechRequest
from ai.services.speech_service import SpeechGenerator
from ai.services.audio_drama_service import AudioDramaGenerator
from ai.clients.storage_client import StorageObject
from ai.routes.music_generation import generate_music_stable_audio, generate_music_elevenlabs
from openai import AsyncOpenAI
from ai.clients.storage_client import storage_api_key
from ai.provider_config import provider_missing


# Response Models
class AudioResponse(BaseModel):
    audio_url: str
    file_url: Optional[str] = None  # Alias for audio_url for frontend compatibility
    storage_object_id: Optional[int] = None
    duration_seconds: Optional[float] = None
    format: str = "mp3"


class SFXRequest(BaseModel):
    prompt: str
    # Wird seit 13.09. an ElevenLabs durchgereicht (duration_seconds);
    # vorher stand das Feld im Schema und ging nirgends hin (Story-Codex,
    # Review q-d98ba93140f0): der Aufrufer bekam ein Geraeusch unbekannter
    # Laenge fuer eine Dauer, die er bestellt hatte.
    duration: Optional[float] = 5.0
    model: Optional[str] = "audio-ldm"
    request_id: Optional[str] = None


class MusicRequest(BaseModel):
    prompt: str
    duration: Optional[int] = 30
    model: Optional[str] = "suno"  # suno or eleven
    request_id: Optional[str] = None
    # Nur /ai/genmusic_eleven: Abschnitte mit fester Dauer (ElevenLabs
    # composition_plan). Dann gilt der Plan, `prompt` dient nur als Name.
    composition_plan: Optional[Dict[str, Any]] = None


def _job_vorab(rid: Optional[str], kind: str, nutzlast: dict):
    """Idempotenz wie bei narrate/mix: (replay_result | None). Wirft 409/410/422."""
    from ai.services import narrate_jobs as nj
    if not rid:
        return None
    if not nj.request_id_ok(rid):
        raise HTTPException(status_code=422, detail={"error": "invalid_request_id"})
    h = nj.dict_hash(nutzlast)
    try:
        gewonnen = nj.reservieren(rid, h, kind=kind)
    except nj.ClaimConflict:
        gewonnen = None
    if gewonnen:
        return None
    alt = nj.lesen(rid)
    if not alt:
        raise HTTPException(status_code=409, detail={"error": f"{kind}_in_progress", "request_id": rid, "claim": "conflict"},
                            headers={"Retry-After": "5"})
    if alt.get("kind") != kind:
        raise HTTPException(status_code=409, detail={"error": "request_id_belongs_to_other_endpoint", "request_id": rid, "kind": alt.get("kind")})
    if alt.get("tombstone"):
        raise HTTPException(status_code=410, detail={"error": "request_id_tombstoned", "request_id": rid})
    if alt.get("payload_hash") != h:
        raise HTTPException(status_code=409, detail={"error": "request_id_payload_mismatch", "request_id": rid})
    st = alt.get("state")
    if st == "done":
        out = nj.wiederholung(alt)  # 6701/I21: 410 bei privat
        return out
    if st == "running":
        raise HTTPException(status_code=409, detail={"error": f"{kind}_in_progress", "request_id": rid, "stale": bool(alt.get("stale"))},
                            headers={"Retry-After": "5"})
    if st == "failed" and alt.get("failed_stage") in ("tts", "save"):
        raise HTTPException(status_code=409, detail={"error": f"{kind}_failed_after_generation", "request_id": rid,
                            "failed_stage": alt.get("failed_stage"), "error_detail": alt.get("error")})
    try:
        neu = nj.uebernehmen(rid, h, kind, lambda a: a.get("state") == "failed")
    except nj.ClaimConflict:
        neu = None
    if not neu:
        raise HTTPException(status_code=409, detail={"error": f"{kind}_in_progress", "request_id": rid, "claim": "conflict"},
                            headers={"Retry-After": "5"})
    return None


class AudioGenRequest(BaseModel):
    """Request model for audio generation (SFX/Music) - compatible with legacy API"""
    prompt: str
    duration_ms: Optional[int] = None
    link_id: Optional[str] = None
    owner_user_id: Optional[int] = None


def get_api_key():
    return "placeholder"  # not verified anywhere; see #514 / auth decision


def is_likely_json(text: str) -> bool:
    """Check if text looks like JSON to prevent expensive TTS mistakes."""
    trimmed = text.strip()

    # Check for obvious JSON structures
    if (trimmed.startswith('{') and trimmed.endswith('}')) or \
       (trimmed.startswith('[') and trimmed.endswith(']')):
        return True

    # Check for JSON patterns
    json_patterns = [
        r'"production_cues"\s*:',
        r'"cues"\s*:',
        r'"background_music"\s*:',
        r'"music"\s*:',
        r'"type"\s*:\s*"dialog"',
        r'"audio_url"\s*:',
        r'"pause_after_ms"\s*:'
    ]

    for pattern in json_patterns:
        if re.search(pattern, trimmed):
            return True

    return False


@router.post("/generate_speech")
async def generate_speech_endpoint(
    req: SpeechRequest,
    api_key: str = Depends(get_api_key)
):
    """
    Handles both single voice TTS and complex audio drama generation.

    Accepts the full SpeechRequest model from dialog.php with:
    - id, timestamp, content (text, language, voice, speed)
    - config (dialog_mode, voice_mapping, add_sfx, add_music, etc.)
    - collection_id, save_options
    """
    try:
        # CRITICAL VALIDATION: Prevent JSON from being synthesized (costs money!)
        if req.content and req.content.text and is_likely_json(req.content.text):
            print(f"🚫 TTS BLOCKED: Text looks like JSON structure!")
            print(f"🚫 Text: {len(req.content.text)} Zeichen")  # 6701/I21: kein Inhalt ins Journal
            raise HTTPException(
                status_code=400,
                detail="TTS generation blocked: Text appears to be JSON. JSON should be parsed, not spoken."
            )

        if req.config.dialog_mode:
            # Dialog/Audio Drama Generation
            generator = AudioDramaGenerator(req, api_key, image_gen_func=None)
            saved_audio_obj, production_plan, generated_image_obj = await generator.generate()

            # Analyze-only mode: return just the analysis
            if saved_audio_obj is None:
                return JSONResponse(content={
                    "analysis_result": production_plan,
                    "message": "analysis_only"
                })

            # Convert StorageObject to dict for JSON response
            response_data = {
                "id": saved_audio_obj.id,
                "file_url": saved_audio_obj.file_url,
                "audio_url": saved_audio_obj.file_url,  # Legacy compatibility
                "object_key": saved_audio_obj.object_key,
                "original_filename": saved_audio_obj.original_filename,
                "mime_type": saved_audio_obj.mime_type,
                "file_size": saved_audio_obj.file_size,
                "thumbnail_url": saved_audio_obj.thumbnail_url,
                "context": saved_audio_obj.context,
                "is_public": saved_audio_obj.is_public,
                "collection_id": saved_audio_obj.collection_id,
                "analysis_result": production_plan
            }

            if generated_image_obj:
                response_data['generated_image'] = {
                    "id": generated_image_obj.id,
                    "file_url": generated_image_obj.file_url
                }

            return JSONResponse(content=response_data)

        else:
            # Simple TTS Generation
            generator = SpeechGenerator(req, api_key, image_gen_func=None)
            saved_audio_obj, _, _ = await generator.generate()

            return {
                "id": saved_audio_obj.id,
                "file_url": saved_audio_obj.file_url,
                "audio_url": saved_audio_obj.file_url,
                "object_key": saved_audio_obj.object_key,
                "original_filename": saved_audio_obj.original_filename,
                "mime_type": saved_audio_obj.mime_type,
                "file_size": saved_audio_obj.file_size,
                "context": saved_audio_obj.context,
                "is_public": saved_audio_obj.is_public,
                "collection_id": saved_audio_obj.collection_id
            }

    except HTTPException:
        # Strukturierte Fehler unveraendert durchlassen. Der generische
        # Zweig darunter fing sie bis 2026-09-12 mit ein und machte aus
        # der 502 {"error": "no_dialog_cues", ...} eine 500 mit dem Dict
        # als Text im detail — der Aufrufer sah nur noch "An error
        # occurred during TTS generation: 502: {...}" und konnte weder
        # Status noch Fehlercode auswerten. Aufgefallen an Alex'
        # Dialog-Builder (admin.arkturian.com/dialog.php).
        raise
    except Exception as e:
        print(f"--- ERROR [TTS Endpoint]: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"An error occurred during TTS generation: {str(e)}")


@router.post("/gensfx")
async def generate_sfx_endpoint(
    request: SFXRequest,
    api_key: str = Depends(get_api_key)
):
    """
    Generates a sound effect using ElevenLabs, analyzes its volume, and saves it to storage if it's not silent.

    Examples:
    - "dog barking"
    - "thunder and rain"
    - "car engine starting"
    """
    import os
    import tempfile
    from pathlib import Path
    from ai.services import tts_service
    from ai.clients.storage_client import save_file_and_record

    from ai.services import narrate_jobs as nj
    rid = request.request_id
    replay = _job_vorab(rid, "sfx", {"prompt": request.prompt, "duration": request.duration, "model": request.model})
    if replay:
        return replay
    try:
        from elevenlabs.client import AsyncElevenLabs

        print(f"--- SFX Gen: Generating SFX ({len(request.prompt)} Zeichen Prompt)")  # 6701/I21
        from ai.services.elevenlabs_cost_tracker import elevenlabs_cost_tracker
        elevenlabs_cost_tracker.pre_check(0, endpoint="gensfx")
        if rid:
            nj.stufe(rid, "tts")
        client = AsyncElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))

        # duration_seconds: die bestellte Dauer geht an den Anbieter (SDK
        # 2.41: 0,5-22 s). Bestellt ist nicht geliefert — gemessen wird unten.
        _args = {"text": request.prompt}
        if request.duration:
            _args["duration_seconds"] = float(request.duration)
        audio_stream = client.text_to_sound_effects.convert(**_args)

        audio_bytes = b""
        async for chunk in audio_stream:
            audio_bytes += chunk
        elevenlabs_cost_tracker.track_sfx(caller="gensfx", seconds_requested=request.duration)
        if rid:
            nj.stufe(rid, "save")

        if not audio_bytes:
            raise HTTPException(status_code=500, detail="ElevenLabs SFX generation returned no data.")

        # --- Audio Analysis ---
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as temp_file:
            temp_file.write(audio_bytes)
            temp_path = Path(temp_file.name)

        mean_volume = tts_service.analyze_audio_level(temp_path)
        print(f"--- SFX Gen: Analyzed audio level: {mean_volume} dB")

        # Discard silent or near-silent SFX
        SILENCE_THRESHOLD = -60.0
        if mean_volume < SILENCE_THRESHOLD:
            print(f"--- SFX Gen: SFX is too quiet ({mean_volume} dB), discarding.")
            temp_path.unlink()
            raise HTTPException(status_code=422, detail=f"Generated SFX was silent and has been discarded.")

        # --- Save to Storage via HTTP ---
        filename = f"sfx_{request.prompt.replace(' ', '_')[:20]}.mp3"

        saved_obj = await save_file_and_record(
            data=audio_bytes,
            original_filename=filename,
            context="sfx-generation",
            is_public=True,
            collection_id="ai-generated-sfx"
        )

        # Dekodiert gemessen, nicht bestellt: die Datei ist die Zeitbasis.
        gemessen = tts_service.probe_audio_duration(audio_bytes)
        temp_path.unlink()
        print(f"--- SFX Gen: Saved SFX to storage object ID {saved_obj.id}")

        result = {
            "id": saved_obj.id,
            "file_url": saved_obj.file_url,
            "audio_url": saved_obj.file_url,
            "storage_object_id": saved_obj.id,
            "format": "mp3",
            "saved": True,
            "duration_seconds": round(float(gemessen), 3) if gemessen else None,
            "duration_requested_s": request.duration,
            "request_id": rid,
            "replayed": False,
        }
        if rid:
            nj.abschliessen(rid, result)
        return result

    except HTTPException as e:
        # Sperren (429/402), 422 usw. unveraendert durchlassen — der
        # generische Zweig unten machte daraus bis 13.09. eine 500.
        if rid:
            nj.scheitern(rid, e.status_code, e.detail)
        raise
    except Exception as e:
        if rid:
            nj.scheitern(rid, None, str(e)[:300])
        logger.error(f"SFX generation error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/gensfx/{request_id}")
async def gensfx_status(request_id: str):
    from ai.services import narrate_jobs as nj
    d = nj.lesen(request_id) if nj.request_id_ok(request_id) else None
    if not d or d.get("kind") != "sfx":
        raise HTTPException(status_code=404, detail={"error": "unknown_request_id", "request_id": request_id})
    return d


@router.get("/genmusic_eleven/{request_id}")
async def genmusic_eleven_status(request_id: str):
    from ai.services import narrate_jobs as nj
    d = nj.lesen(request_id) if nj.request_id_ok(request_id) else None
    if not d or d.get("kind") != "music":
        raise HTTPException(status_code=404, detail={"error": "unknown_request_id", "request_id": request_id})
    return d


async def _fetch_audio_from_url(url: str) -> UploadFile:
    """Download an audio file from a URL and wrap it as an UploadFile.

    Issue #314: URL-based callers (frontend proxies passing storage media
    URLs) previously had to download + re-upload as multipart. Streams with
    a size cap (same defense as the vision image path — a mislabeled huge
    ref must not balloon RSS) and derives a filename from the URL path so the
    downstream ffprobe/extension logic keeps working.

    Ohne Storage-Schluessel: Die Route prueft keinen Aufrufer, mit Schluessel
    koennte jeder nicht oeffentliche Dateien transkribieren lassen (Post 5782).
    Es gehen oeffentliche Dateien und signierte Adressen, private sonst 403
    ``private_media``.
    """
    import httpx
    from urllib.parse import urlparse, parse_qs
    from ai.clients.storage_abruf import (
        GesperrteDatei, PrivateDatei, ZielGesperrt, gesperrt_detail, oeffne, ohne_anfrage,
        private_media_detail, ziel_gesperrt_detail,
    )

    max_bytes = int(os.getenv("TRANSCRIBE_URL_MAX_MB", "100")) * 1024 * 1024
    buf = io.BytesIO()
    total = 0
    try:
        async with httpx.AsyncClient(timeout=60.0, follow_redirects=False) as client:
            async with oeffne(client, url) as r:
                clen = r.headers.get("content-length")
                if clen and int(clen) > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"file_url content-length {clen} exceeds {max_bytes}-byte cap",
                    )
                async for chunk in r.aiter_bytes(65536):
                    total += len(chunk)
                    if total > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"file_url stream exceeded {max_bytes}-byte cap",
                        )
                    buf.write(chunk)
    except HTTPException:
        raise
    except PrivateDatei:
        raise HTTPException(status_code=403, detail=private_media_detail(url))
    except GesperrteDatei:
        raise HTTPException(status_code=451, detail=gesperrt_detail(url))
    except ZielGesperrt as e:
        raise HTTPException(status_code=422, detail=ziel_gesperrt_detail(ZielGesperrt(url, e.grund), "file_url_blocked"))
    except Exception as e:
        grund = str(e).replace(url, ohne_anfrage(url))
        raise HTTPException(status_code=502, detail=f"Failed to fetch file_url: {grund}")
    if total == 0:
        raise HTTPException(status_code=502, detail="file_url returned an empty body")
    buf.seek(0)
    path_name = os.path.basename(urlparse(url).path) or "audio"
    # storage media URLs end in a bare id; honor an explicit format= hint
    if "." not in path_name:
        fmt = (parse_qs(urlparse(url).query).get("format") or ["mp3"])[0]
        path_name = f"{path_name}.{fmt}"
    logger.info(f"transcribe: fetched {total} bytes from file_url -> {path_name}")
    return UploadFile(file=buf, filename=path_name)


# #3980: OpenAI-Preise je Audiominute (Stand 04.09.2026, Post zum transcribe-Vertrag).
_OPENAI_STT_USD_JE_MIN = {
    "whisper-1": 0.006,
    "gpt-4o-transcribe": 0.006,
    "gpt-4o-transcribe-diarize": 0.006,
    "gpt-4o-mini-transcribe": 0.003,
}
_STT_TOR_ENV = "TRANSCRIBE_BILLING_TOR"


def _bestaetigt(wert) -> bool:
    return str(wert).strip().lower() in ("true", "1", "yes", "y")


def _openai_stt_tor(confirm_api_billing, model: str, authorization=None, x_agent_name=None) -> Optional[dict]:
    """#3980: `confirm_api_billing` fuer die bezahlten OpenAI-Modelle.

    TRANSCRIBE_BILLING_TOR:
    - `beobachten` (Vorgabe, auch leer): nichts gesperrt; Warnung im Journal und
      `billing_hinweis` in der Antwort. So sehen comm-api und das MCP-Werkzeug,
      die das Flag heute nicht schicken, den Hinweis, bevor das Tor zugeht.
    - jeder andere Wert (`an`): ohne Flag 403 mit Preis, vor Abruf und Anbieter.
    """
    if _bestaetigt(confirm_api_billing):
        return None
    preis = _OPENAI_STT_USD_JE_MIN.get(model)
    detail = {
        "error": "api_billing_confirmation_required",
        "endpoint": "transcribe-openai",
        "model": model,
        "usd_per_minute": preis,
        "hint": ("Dieser Weg wird je Audiominute ueber das OpenAI-Konto abgerechnet, "
                 "kein Abo. Mit `confirm_api_billing=true` (Formularfeld) bestaetigen."),
    }
    modus = (os.getenv(_STT_TOR_ENV) or "beobachten").strip().lower()
    if modus != "beobachten":
        raise HTTPException(status_code=403, detail=detail)
    try:
        from ai.services.bild_verbrauch import aufrufer as _aufrufer
        wer, _q = _aufrufer(authorization, x_agent_name)
    except Exception:
        wer = "?"
    logger.warning("TRANSCRIBE OHNE confirm_api_billing caller=%s model=%s (#3980, Tor beobachtet)",
                   str(wer)[:64], model)
    return {**detail, "error": None, "status": "beobachtet",
            "hinweis": "Bald Pflicht (#3980): confirm_api_billing=true mitschicken, sonst 403."}


@router.post("/transcribe")
async def transcribe_audio(
    file: Optional[UploadFile] = File(None),
    file_url: Optional[str] = Form(None),
    file_url_q: Optional[str] = Query(None, alias="file_url"),
    model: str = Form("whisper-1"),
    prompt: Optional[str] = Form(None),
    language: Optional[str] = Form(None),
    response_format: Optional[str] = Form(None),
    # Zeitstempel (whisper-1 + verbose_json): "segment", "word" oder
    # "segment,word". Nur mit verbose_json erlaubt (OpenAI-Vertrag).
    timestamp_granularities: Optional[str] = Form(None),
    # Bekannte Sprecher fuer gpt-4o-transcribe-diarize, JSON-Liste:
    # [{"name": "Alex", "start": 12.0, "end": 18.5, "file_url": "..."}].
    # Der Server schneidet je Sprecher 2-10 s aus der Aufnahme (ohne
    # file_url: aus der zu transkribierenden Datei) und reicht sie als
    # known_speaker_references weiter. So tragen getrennt transkribierte
    # Teile einer langen Aufnahme dieselben Sprechernamen.
    speaker_references: Optional[str] = Form(None),
    # GCP-cost-incident hardening (2026-05-30): when `model` starts with
    # `gemini`, the request hits the Gemini API (GCP-billed) and must
    # carry this opt-in form-field set to "true" / "1" / "yes". Whisper
    # and gpt-4o models are billed by OpenAI per minute: same flag, gate
    # per TRANSCRIBE_BILLING_TOR (#3980, `beobachten` until callers send it).
    confirm_api_billing: Optional[str] = Form(None),
    authorization: Optional[str] = Header(None),
    x_agent_name: Optional[str] = Header(None, alias="X-Agent-Name"),
    api_key: str = Depends(get_api_key)
):
    """
    Transcribe an uploaded audio file using OpenAI Whisper / GPT-4o / Gemini.

    Models (OpenAI, je Audiominute bezahlt; confirm_api_billing=true, ohne
    Flag 403 sobald TRANSCRIBE_BILLING_TOR=an, vorher Hinweis in der Antwort):
    - whisper-1: OpenAI Whisper (default, classic)
    - gpt-4o-transcribe / gpt-4o-mini-transcribe: newer gpt-4o transcription
    - gpt-4o-transcribe-diarize: transcription WITH speaker separation —
      use with response_format="diarized_json" to get speaker-labeled segments

    Models (Google, nur bis 12.12.2026 auf dem Ultra-Guthaben, #2867;
    confirm_api_billing=true Pflicht):
    - gemini-3.5-transcribe (Vorgabe fuer Gemini), gemini-3.5-flash-lite

    Parameters:
    - language (optional): ISO code like "de", "en" — improves accuracy
    - response_format (optional): text | json | verbose_json | diarized_json.
      For speaker separation set model=gpt-4o-transcribe-diarize +
      response_format=diarized_json.
      verbose_json (whisper-1) liefert zusaetzlich `segments` (und `words`
      mit timestamp_granularities=word) mit Zeitstempeln.
    - timestamp_granularities (optional, nur verbose_json): segment | word |
      segment,word.
    - speaker_references (optional, nur gpt-4o-transcribe-diarize): JSON-Liste
      [{"name","start","end","file_url"?}], max. 4, je 2-10 s.

    Supports typical audio MIME types (mp3, m4a, wav, webm, etc.).

    Input (one of, checked in this order):
    - `file`: multipart upload (classic path)
    - `file_url`: URL to fetch server-side — as form field or query param
      (?file_url=...). Streams with a size cap. Public or signed URLs only, the
      storage key is not used here (Post 5782). Private files without a
      signature: 403 private_media.
    """
    try:
        # #4468: ohne ffprobe/ffmpeg nicht raten und weiterreichen, 503.
        from ai.services import transkription_bereit
        transkription_bereit.pruefen()
        # #3980: OpenAI-STT ist bezahlt. Vor jedem Abruf und Anbieteraufruf.
        stt_hinweis = None
        if not model.startswith("gemini"):
            stt_hinweis = _openai_stt_tor(confirm_api_billing, model, authorization, x_agent_name)
        if file is None:
            url = file_url or file_url_q
            if not url:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "Provide either a multipart 'file' field or a "
                        "'file_url' (form field or ?file_url= query param)."
                    ),
                )
            file = await _fetch_audio_from_url(url)

        if model.startswith("gemini"):
            # GCP-cost-incident hardening: require explicit opt-in + cap check.
            from .text_ai_routes import _check_api_billing_gate
            confirmed_bool = str(confirm_api_billing).lower() in ("true", "1", "yes", "y")
            _check_api_billing_gate(confirmed_bool, endpoint="transcribe-gemini")
            from ai.services.bild_verbrauch import aufrufer as _aufrufer
            wer, _q = _aufrufer(authorization, x_agent_name)
            return await _transcribe_with_gemini(file, model, prompt, aufrufer=wer)
        else:
            antwort = await _transcribe_with_whisper(
                file, model, prompt,
                language=language,
                response_format=response_format,
                timestamp_granularities=timestamp_granularities,
                speaker_references=speaker_references,
            )
            if stt_hinweis and isinstance(antwort, dict):
                antwort["billing_hinweis"] = stt_hinweis
            return antwort

    except HTTPException:
        raise
    except Exception as e:
        # Map OpenAI/upstream errors to actionable HTTP status codes so the
        # frontend can branch on the real cause instead of opaque 500.
        try:
            from openai import RateLimitError, BadRequestError, APIStatusError
        except Exception:
            RateLimitError = BadRequestError = APIStatusError = ()

        msg = str(e)
        if isinstance(e, RateLimitError) or "insufficient_quota" in msg or "exceeded your current quota" in msg:
            logger.error(f"Transcription quota/rate-limit: {e}")
            raise HTTPException(
                status_code=429,
                detail={
                    "error": "OpenAI quota exhausted or rate-limited. "
                             "Top up the OPENAI billing balance or retry later.",
                    "code": "openai_quota_exhausted",
                    "upstream": msg[:500],
                },
            )
        # More specific BadRequest classification: differentiate between
        # duration overflow, unsupported format, and other "audio not OK".
        if "Invalid file format" in msg or "Supported formats" in msg:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": (
                        "OpenAI rejected the audio format. Allowed: flac, m4a, "
                        "mp3, mp4, mpeg, mpga, oga, ogg, wav, webm. Rename the "
                        "file with a proper extension or transcode it first."
                    ),
                    "code": "audio_unsupported_format",
                    "upstream": msg[:500],
                },
            )
        if "audio duration" in msg or "is longer than 1400 seconds" in msg:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": (
                        "Audio too long for the chosen model. Diarization "
                        "models have a hard cap of 23 min (1400 s) per request. "
                        "Split the audio into shorter chunks or use a non-"
                        "diarize model (e.g. whisper-1 handles longer files)."
                    ),
                    "code": "audio_duration_too_long",
                    "upstream": msg[:500],
                },
            )
        if isinstance(e, BadRequestError):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "OpenAI rejected the request — see upstream for details.",
                    "code": "audio_invalid_for_model",
                    "upstream": msg[:500],
                },
            )
        logger.error(f"Transcription error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# Codec → safe extension mapping for OpenAI's whitelist
# (flac, m4a, mp3, mp4, mpeg, mpga, oga, ogg, wav, webm).
#
# IMPORTANT: only list codecs that ride in containers OpenAI parses
# cleanly *without* re-muxing. Anything not listed here (or mapped to
# ``None``) gets force-transcoded to MP3. AAC for example *can* live in
# an M4A container but a lot of in-the-wild AAC files are raw ADTS or
# have broken MOOV atoms — renaming the extension is not enough and
# OpenAI returns "Invalid file format" + zero-duration. Same story for
# Opus/Vorbis/ALAC: better to spend the 1-2s on ffmpeg than gamble.
_CODEC_TO_EXT = {
    "mp3": ".mp3",
    "flac": ".flac",
    "pcm_s16le": ".wav", "pcm_s24le": ".wav", "pcm_s32le": ".wav",
    "pcm_f32le": ".wav", "pcm_u8":    ".wav",
    # Force-transcode list (kept here for documentation/intent clarity)
    "aac":    None, "alac":   None,
    "opus":   None, "vorbis": None,
    "wmav2":  None, "amr_nb": None, "amr_wb": None,
}


def _audio_duration_seconds(data: bytes) -> Optional[float]:
    """Dauer der Aufnahme per ffprobe (format=duration), None wenn nicht
    lesbar. Fuer comm-api (#4931): Sprachnachrichten tragen Dauer im Verlauf
    und im Preis (STT wird je Minute abgerechnet)."""
    import subprocess
    import tempfile
    try:
        # Datei statt stdin: ffprobe muss fuer die Dauer im Container
        # springen koennen (WAV/OGG mit unbekannter Laenge im Kopf liefert
        # ueber stdin nur N/A).
        with tempfile.NamedTemporaryFile(suffix=".audio", delete=True) as tf:
            tf.write(data); tf.flush()
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", tf.name],
                capture_output=True, timeout=15,
            )
        if probe.returncode == 0:
            val = (probe.stdout or b"").decode("utf-8", "ignore").strip().splitlines()
            if val and val[0] not in ("", "N/A"):
                return round(float(val[0]), 2)
    except Exception as e:
        logger.warning(f"ffprobe duration failed: {e}")
    return None


def _normalize_audio_for_openai(data: bytes, basename: str = "audio") -> tuple[bytes, str]:
    """Ensure ``data`` is in a format OpenAI's audio.transcriptions accepts.

    Returns ``(bytes, ext)`` where ``ext`` is a leading-dot extension. Strategy:

    1. ffprobe the buffer to read the real codec (ignores filename lies).
    2. Codec in :data:`_CODEC_TO_EXT` and not ``None`` → keep bytes as-is,
       attach the matching extension.
    3. Otherwise → ffmpeg-transcode to MP3 (libmp3lame, VBR q4 → ~128 kbps).

    Falls back to returning ``(data, ".mp3")`` (last-resort guess) if both
    ffprobe and ffmpeg fail. The transcribe endpoint then surfaces the real
    OpenAI error to the caller.
    """
    import subprocess
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as src:
        src.write(data)
        src_path = src.name

    try:
        # 1) Probe codec
        codec = None
        try:
            probe = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-select_streams", "a:0",
                    "-show_entries", "stream=codec_name",
                    "-of", "default=nokey=1:noprint_wrappers=1",
                    src_path,
                ],
                capture_output=True, text=True, timeout=15,
            )
            if probe.returncode == 0:
                codec = (probe.stdout or "").strip().splitlines()[0:1]
                codec = codec[0] if codec else None
        except Exception as e:
            logger.warning(f"ffprobe failed: {e}")

        logger.info(f"Audio codec detected: {codec!r}")

        # 2) Mapped codec we can use as-is
        if codec and _CODEC_TO_EXT.get(codec):
            return data, _CODEC_TO_EXT[codec]

        # 3) Unknown / unmapped / needs-transcode → MP3
        dst_path = src_path + ".mp3"
        try:
            r = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error",
                 "-i", src_path,
                 "-vn",                  # drop any video stream
                 "-ac", "1",             # mono is plenty for speech
                 "-ar", "16000",         # 16 kHz, standard ASR rate
                 "-c:a", "libmp3lame",
                 "-q:a", "4",
                 dst_path],
                capture_output=True, timeout=180,
            )
            if r.returncode == 0 and os.path.exists(dst_path):
                with open(dst_path, "rb") as f:
                    new_data = f.read()
                logger.info(
                    f"Transcoded {len(data)} bytes ({codec or 'unknown'}) "
                    f"→ {len(new_data)} bytes mp3"
                )
                return new_data, ".mp3"
            logger.warning(
                f"ffmpeg transcode failed rc={r.returncode}: {r.stderr[:300]!r}"
            )
        except Exception as e:
            logger.warning(f"ffmpeg transcode raised: {e}")
        finally:
            if os.path.exists(dst_path):
                try: os.unlink(dst_path)
                except Exception: pass

        # Last-resort: pretend it's mp3 and let OpenAI's error be authoritative
        return data, ".mp3"
    finally:
        try: os.unlink(src_path)
        except Exception: pass


async def _transcribe_with_whisper(
    file: UploadFile,
    model: str,
    prompt: Optional[str] = None,
    language: Optional[str] = None,
    response_format: Optional[str] = None,
    timestamp_granularities: Optional[str] = None,
    speaker_references: Optional[str] = None,
):
    """Transcribe audio using OpenAI Whisper / GPT-4o transcribe family."""
    if not os.getenv("OPENAI_API_KEY"):
        raise provider_missing("openai")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    # Vor jedem Anbieteraufruf pruefen: ein Vertragsfehler darf nichts kosten.
    granularitaeten = _granularitaeten_pruefen(timestamp_granularities, response_format)
    sprecher = _sprecher_spec_pruefen(speaker_references, model, response_format)

    # Normalize the audio for OpenAI:
    #   1) Probe the actual codec via ffprobe (ignores filename + MIME lies).
    #   2) If codec is in OpenAI's whitelist → keep bytes, just rename the
    #      buffer to the matching extension.
    #   3) If codec is anything else → transcode to MP3 via ffmpeg.
    # This robustly handles: misnamed extensions, raw AAC, weird containers,
    # Voice-Memos .m4a-with-quirks, browser-uploaded blobs etc.
    base, _ = os.path.splitext(file.filename or "audio")
    data, ext = _normalize_audio_for_openai(data, base)
    duration_seconds = _audio_duration_seconds(data)
    # #3958: Tagesgrenze eines Dienst-JWT, vor dem Anbieteraufruf.
    from ai.services import dienst_jwt as _dj
    _dj.transcribe_buchen(duration_seconds)
    # Monatstopf des OpenAI-Schluessels (Bild + Sprache), vor dem Anbieter.
    from ai.services import openai_sprache as _os
    _os.tor()
    audio_buffer = io.BytesIO(data)
    audio_buffer.name = (base or "audio") + ext

    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # Build kwargs conditionally — the OpenAI SDK is strict about unexpected params
    kwargs = {"model": model, "file": audio_buffer}
    if prompt:
        kwargs["prompt"] = prompt
    if language:
        kwargs["language"] = language
    # Sprache erkennen (comm-api #4931: Alex spricht deutsch, manchmal
    # englisch/italienisch): whisper-1 liefert die erkannte Sprache und die
    # Dauer nur im `verbose_json`; die gpt-4o-*-Modelle kennen dieses Format
    # nicht (400) — dort bleibt `language` das, was der Aufrufer vorgab.
    auto_verbose = (not response_format) and model == "whisper-1"
    if response_format:
        kwargs["response_format"] = response_format
    elif auto_verbose:
        kwargs["response_format"] = "verbose_json"
    t0 = time.monotonic()

    # Diarization models REQUIRE chunking_strategy. Without it OpenAI returns
    # 400: 'chunking_strategy is required for diarization models'. Default to
    # "auto" (server-side chunking) which is correct for arbitrary-length
    # meeting recordings; callers can override via the Form field if they
    # need a different strategy.
    if "diarize" in model:
        kwargs.setdefault("chunking_strategy", "auto")
    if granularitaeten:
        kwargs["timestamp_granularities"] = granularitaeten
    if sprecher:
        namen, referenzen = await _sprecher_referenzen_bauen(sprecher, data)
        # extra_body statt Keyword: aeltere SDK-Staende (arkserver) kennen
        # known_speaker_* noch nicht; als Formularfeld kommt es identisch an.
        kwargs["extra_body"] = {
            "known_speaker_names": namen,
            "known_speaker_references": referenzen,
        }

    result = await client.audio.transcriptions.create(**kwargs)
    # #4127: STT-Minuten ins Kostenbuch, seit 29.11. auch in den Monatstopf.
    try:
        _sek = duration_seconds if duration_seconds is not None else getattr(result, "duration", None)
        _min = float(_sek) / 60.0 if _sek is not None else 0.0
        _os.stt_buchen(model, _min, "gezaehlt" if _sek is not None else "geschaetzt")
    except Exception:
        pass

    # diarized_json → return raw payload (segments[] with speaker labels)
    if response_format == "diarized_json":
        raw = jsonable_encoder(result)
        return {
            "model": model,
            "prompt": prompt,
            "language": language,
            "filename": file.filename,
            "response_format": "diarized_json",
            "speaker_names": [x["name"] for x in sprecher] if sprecher else None,
            "diarized": raw,
        }

    latency_ms = int((time.monotonic() - t0) * 1000)
    text = getattr(result, "text", None)
    if text is None:
        return {
            "model": model,
            "filename": file.filename,
            "raw": jsonable_encoder(result),
            "duration_seconds": duration_seconds,
            "latency_ms": latency_ms,
        }

    verbose = auto_verbose or response_format == "verbose_json"
    detected = getattr(result, "language", None) if verbose else None
    api_duration = getattr(result, "duration", None) if verbose else None
    antwort = {
        "text": text,
        "model": model,
        "prompt": prompt,
        # erkannte Sprache (whisper-1 ohne Vorgabe), sonst die Vorgabe
        "language": detected or language,
        "language_source": "detected" if detected else ("requested" if language else None),
        "filename": file.filename,
        "duration_seconds": duration_seconds if duration_seconds is not None else (
            round(float(api_duration), 2) if api_duration is not None else None),
        "latency_ms": latency_ms,
    }
    # Segmente/Woerter nur, wenn der Aufrufer verbose_json AUSDRUECKLICH
    # verlangt hat — der automatische verbose_json-Pfad (Spracherkennung
    # fuer comm-api) bleibt schlank wie bisher.
    if response_format == "verbose_json":
        roh = jsonable_encoder(result)
        antwort["segments"] = roh.get("segments")
        if roh.get("words") is not None:
            antwort["words"] = roh.get("words")
    return antwort


_GRANULARITAETEN = ("segment", "word")
_SPRECHER_MAX = 4
_REF_MIN_S, _REF_MAX_S = 2.0, 10.0


def _granularitaeten_pruefen(wert: Optional[str], response_format: Optional[str]) -> Optional[list]:
    if not wert:
        return None
    teile = [t.strip().lower() for t in wert.split(",") if t.strip()]
    falsch = [t for t in teile if t not in _GRANULARITAETEN]
    if falsch or not teile:
        raise HTTPException(status_code=422, detail={
            "error": "invalid_timestamp_granularities", "invalid": falsch,
            "available": list(_GRANULARITAETEN)})
    if response_format != "verbose_json":
        raise HTTPException(status_code=422, detail={
            "error": "timestamp_granularities_requires_verbose_json",
            "hint": "response_format=verbose_json setzen (nur whisper-1)."})
    return list(dict.fromkeys(teile))


def _sprecher_spec_pruefen(wert: Optional[str], model: str,
                           response_format: Optional[str]) -> Optional[list]:
    if not wert:
        return None
    if "diarize" not in model:
        raise HTTPException(status_code=422, detail={
            "error": "speaker_references_requires_diarize_model",
            "hint": "model=gpt-4o-transcribe-diarize + response_format=diarized_json."})
    try:
        spec = json.loads(wert)
    except ValueError:
        raise HTTPException(status_code=422, detail={"error": "speaker_references_not_json"})
    if not isinstance(spec, list) or not 1 <= len(spec) <= _SPRECHER_MAX:
        raise HTTPException(status_code=422, detail={
            "error": "speaker_references_count", "max": _SPRECHER_MAX})
    aus = []
    for i, e in enumerate(spec):
        if not isinstance(e, dict):
            raise HTTPException(status_code=422, detail={"error": "speaker_reference_not_object", "index": i})
        name = str(e.get("name") or "").strip()
        try:
            start, ende = float(e.get("start")), float(e.get("end"))
        except (TypeError, ValueError):
            raise HTTPException(status_code=422, detail={"error": "speaker_reference_start_end", "index": i})
        dauer = ende - start
        if not name or start < 0 or not (_REF_MIN_S <= dauer <= _REF_MAX_S):
            raise HTTPException(status_code=422, detail={
                "error": "speaker_reference_invalid", "index": i,
                "hint": f"name Pflicht, 0 <= start, Laenge {_REF_MIN_S:g}-{_REF_MAX_S:g} s",
                "length_s": round(dauer, 2)})
        aus.append({"name": name, "start": start, "end": ende,
                    "file_url": (e.get("file_url") or None)})
    namen = [x["name"] for x in aus]
    if len(set(namen)) != len(namen):
        raise HTTPException(status_code=422, detail={"error": "speaker_reference_duplicate_name"})
    return aus


def _ausschnitt_wav(data: bytes, start: float, ende: float) -> bytes:
    """Schneidet [start, ende) als 16-kHz-Mono-WAV. Prueft die Ist-Laenge:
    ein Ausschnitt hinter dem Dateiende waere sonst leer oder zu kurz und
    OpenAI wiese ihn erst nach dem Hochladen ab."""
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".audio") as src:
        src.write(data)
        src.flush()
        r = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.3f}",
             "-t", f"{ende - start:.3f}", "-i", src.name,
             "-ac", "1", "-ar", "16000", "-f", "wav", "pipe:1"],
            capture_output=True, timeout=60,
        )
    if r.returncode != 0 or len(r.stdout) < 44:
        raise HTTPException(status_code=422, detail={
            "error": "speaker_reference_cut_failed", "upstream": r.stderr[:300].decode("utf-8", "replace")})
    ist = (len(r.stdout) - 44) / (16000 * 2)
    if ist < _REF_MIN_S - 0.05:
        raise HTTPException(status_code=422, detail={
            "error": "speaker_reference_beyond_audio", "length_s": round(ist, 2),
            "hint": "start/end liegen (teilweise) hinter dem Ende der Aufnahme."})
    return r.stdout


async def _sprecher_referenzen_bauen(spec: list, data: bytes) -> tuple[list, list]:
    quellen: dict = {}
    namen, referenzen = [], []
    for e in spec:
        url = e["file_url"]
        if url:
            if url not in quellen:
                quellen[url] = await (await _fetch_audio_from_url(url)).read()
            quelle = quellen[url]
        else:
            quelle = data
        wav = _ausschnitt_wav(quelle, e["start"], e["end"])
        namen.append(e["name"])
        referenzen.append("data:audio/wav;base64," + base64.b64encode(wav).decode("ascii"))
    return namen, referenzen


async def _transcribe_with_gemini(
    file: UploadFile,
    model: str,
    prompt: Optional[str] = None,
    aufrufer: str = "(unbekannt)",
):
    """Transkription ueber die Gemini-API auf dem Ultra-Guthaben (#2867).

    Nur die Modelle aus google_ultra.MODELLE["transcribe"], nur bis
    GOOGLE_ULTRA_BIS, mit Tages- und Gesamtdeckel. Der Betrag wird vor dem
    Aufruf nach der Aufnahmedauer reserviert und danach berichtigt."""
    import tempfile
    from pathlib import Path
    from ai.services import google_ultra as gu

    model = gu.freigabe("transcribe", model)

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    dauer = _audio_duration_seconds(data)
    if not dauer:
        raise HTTPException(status_code=422, detail={
            "error": "audio_dauer_unbekannt",
            "hint": "Die Dauer der Aufnahme liess sich nicht lesen; ohne sie "
                    "kann der Betrag nicht vorab geprueft werden.",
        })
    from ai.services import dienst_jwt as _dj   # #3958
    _dj.transcribe_buchen(dauer)
    minuten = dauer / 60.0
    res = gu.reservieren("transcribe", model, minuten, aufrufer=aufrufer)

    try:
        import mimetypes
        from pathlib import Path as _P
        mime = (file.content_type or "").split(";")[0].strip()
        if not mime.startswith("audio/"):
            mime = mimetypes.guess_type(file.filename or "")[0] or "audio/mpeg"
        hinweis = prompt or ("Transcribe this audio file accurately. "
                             "Provide only the transcription text.")
        # REST statt SDK: gemini-3.5-transcribe liefert den Text in
        # parts[].audioTranscription.text, das kennt google-genai 2.6.0 nicht
        # und verwirft es still (16.11., leere Antwort am Ziel).
        datei_name = None
        if len(data) <= gu.INLINE_MAX_BYTES:
            audio_teil = {"inline_data": {"mime_type": mime,
                                          "data": base64.b64encode(data).decode("ascii")}}
        else:
            datei_name, uri = await asyncio.to_thread(gu.hochladen, data, mime,
                                                      _P(file.filename or "a.mp3").suffix)
            audio_teil = {"file_data": {"mime_type": mime, "file_uri": uri}}
        try:
            logger.info(f"Gemini transcription: model={model} dauer={dauer}s aufrufer={aufrufer}")
            antwort = await gu.generate(model, {"contents": [{"parts": [{"text": hinweis}, audio_teil]}]})
        finally:
            if datei_name:
                await asyncio.to_thread(gu.datei_loeschen, datei_name)
        transcription_text = gu.text_aus_antwort(antwort)
        if not transcription_text:
            raise HTTPException(status_code=502, detail={"error": "gemini_leere_antwort"})
        usage = antwort.get("usageMetadata") or {}
        ist = gu.abrechnen(res, minuten, tokens_in=usage.get("promptTokenCount", 0),
                           tokens_out=usage.get("candidatesTokenCount", 0))
        return {
            "text": transcription_text,
            "model": model,
            "prompt": prompt,
            "filename": file.filename,
            "provider": "gemini",
            "duration_s": dauer,
            "kosten_usd": ist,
            "abrechnung": "google-ultra-guthaben",
        }

    except HTTPException as e:
        if e.status_code >= 500:
            gu.stornieren(res, grund=str(e.detail)[:200])
        raise
    except Exception as e:
        gu.stornieren(res, grund=type(e).__name__)
        logger.error(f"Gemini transcription error: {type(e).__name__}: {str(e)[:300]}")
        raise HTTPException(status_code=502, detail={
            "error": "gemini_transkription_fehlgeschlagen",
            "upstream": str(e)[:300],
        })


@router.post("/genmusic", response_model=AudioResponse)
async def generate_music_endpoint(
    request: MusicRequest,
    api_key: str = Depends(get_api_key)
):
    """
    Generate music from text prompt using Stable Audio (AIMLAPI)

    Examples:
    - "upbeat electronic dance music"
    - "calm piano melody"
    - "epic orchestral soundtrack"
    """
    try:
        duration_ms = request.duration * 1000  # Convert seconds to milliseconds
        result = await generate_music_stable_audio(request.prompt, duration_ms)

        return AudioResponse(
            audio_url=result["audio_url"],
            file_url=result["audio_url"],  # For frontend compatibility
            storage_object_id=result["storage_object_id"],
            duration_seconds=float(request.duration),
            format=result["format"]
        )
    except Exception as e:
        logger.error(f"Music generation error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/genmusic_eleven")
async def generate_music_eleven_endpoint(
    request: MusicRequest,
    api_key: str = Depends(get_api_key)
):
    """
    Generate music using ElevenLabs

    Features:
    - High quality music generation
    - Style control
    - Instrumental and vocal options
    - No automatic retry: a rejected prompt returns 422 with the provider suggestion
    """
    from ai.services import narrate_jobs as nj
    rid = request.request_id
    from ai.routes.music_generation import plan_pruefen
    plan = plan_pruefen(request.composition_plan) if request.composition_plan is not None else None
    replay = _job_vorab(rid, "music", {"prompt": request.prompt, "duration": request.duration, "model": "eleven",
                                        **({"composition_plan": plan} if plan else {})})
    if replay:
        return replay
    try:
        duration_ms = request.duration * 1000  # Convert seconds to milliseconds
        if rid:
            nj.stufe(rid, "tts")
        result = await generate_music_elevenlabs(request.prompt, duration_ms,
                                                **({"composition_plan": plan} if plan else {}))
        # Gemessen, nicht bestellt: `duration_seconds` war bis 13.09. die
        # Bestellung, nicht die Datei.
        out = {
            "audio_url": result["audio_url"],
            "file_url": result["audio_url"],
            "storage_object_id": result["storage_object_id"],
            "id": result.get("id"),
            "saved": True,
            "duration_seconds": result.get("duration_seconds"),
            "duration_requested_s": (sum(x["duration_ms"] for x in plan["sections"]) / 1000.0) if plan
                                    else float(request.duration),
            "format": result["format"],
            "request_id": rid,
            "replayed": False,
        }
        if rid:
            nj.abschliessen(rid, out)
        return out
    except HTTPException as e:
        if rid:
            nj.scheitern(rid, e.status_code, e.detail)
        raise
    except Exception as e:
        if rid:
            nj.scheitern(rid, None, str(e)[:300])
        logger.error(f"ElevenLabs music error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
