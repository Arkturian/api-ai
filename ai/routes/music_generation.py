"""
Music Generation Service - Extracted from Legacy API
Implements Stable Audio (AIMLAPI) and ElevenLabs music generation
"""
import os
import asyncio
import httpx
from pathlib import Path
from urllib.parse import urlparse
from fastapi import HTTPException
from ai.clients.storage_client import save_file_and_record
from typing import Optional
import base64 as _b64
from ai.provider_config import provider_missing


async def generate_music_stable_audio(prompt: str, duration_ms: Optional[int] = 30000) -> dict:
    """Generate music using Stable Audio via AIMLAPI"""
    print(f"--- Music Gen: Generating music with Stable Audio ({len(prompt)} Zeichen Prompt)")  # 6701/I21

    aimlapi_key = (os.getenv("AIMLAPI_KEY") or "").strip()
    if not aimlapi_key:
        raise provider_missing("aimlapi")

    payload = {
        "model": "stable-audio",
        "prompt": prompt,
        "seconds_total": max(5, int(duration_ms / 1000)),
        "steps": 100,
    }

    header_variants = [
        {"Authorization": f"Bearer {aimlapi_key}", "Content-Type": "application/json"},
        {"access-token": aimlapi_key, "Content-Type": "application/json"},
        {"X-API-Key": aimlapi_key, "Content-Type": "application/json"},
    ]

    base_url = os.getenv("AIMLAPI_BASE_URL", "https://api.aimlapi.com")
    submit_url = f"{base_url}/v2/generate/audio"
    poll_url = f"{base_url}/v2/generate/audio"

    timeout = httpx.Timeout(connect=10.0, read=25.0, write=25.0, pool=None)
    async with httpx.AsyncClient(timeout=timeout) as client:
        last_error = None
        used_headers = None
        submit_resp = None

        for headers in header_variants:
            try:
                submit_resp = await client.post(submit_url, headers=headers, json=payload)
                if submit_resp.status_code in (401, 403):
                    last_error = f"{submit_resp.status_code} {submit_resp.text}"
                    continue
                submit_resp.raise_for_status()
                used_headers = headers
                break
            except httpx.HTTPStatusError as e:
                last_error = str(e)
                if e.response is not None and e.response.status_code in (401, 403):
                    continue
                raise

        if used_headers is None:
            raise HTTPException(status_code=403, detail=f"Stable Audio auth failed: {last_error}")

        job = submit_resp.json()
        generation_id = job.get("id") or job.get("generation_id") or job.get("generationId")
        if not generation_id:
            raise HTTPException(status_code=500, detail="Stable Audio API did not return a generation ID.")

        audio_url = None
        for _ in range(90):
            poll_resp = await client.get(poll_url, headers=used_headers, params={"generation_id": generation_id})
            poll_resp.raise_for_status()
            result = poll_resp.json()
            status = result.get("status")

            if status in ("completed", "success", "succeeded"):
                file_obj = result.get("audio_file") or {}
                audio_url = file_obj.get("url")
                if audio_url:
                    break
            elif status in ("failed", "error"):
                raise HTTPException(status_code=500, detail=f"Stable Audio job failed: {result}")
            await asyncio.sleep(2)

        if not audio_url:
            raise HTTPException(status_code=504, detail="Timed out waiting for Stable Audio result.")

        audio_resp = await client.get(audio_url, follow_redirects=True)
        audio_resp.raise_for_status()
        music_bytes = audio_resp.content

    path = urlparse(audio_url).path
    ext = os.path.splitext(path)[1].lstrip(".") or "mp3"
    filename = f"music_{prompt.replace(' ', '_')[:20]}.{ext}"

    saved_obj = await save_file_and_record(
        data=music_bytes,
        original_filename=filename,
        context="music-generation",
        is_public=True,
        collection_id="ai-generated-music"
    )

    print(f"--- Music Gen: Saved music to storage object ID {saved_obj.id}")
    return {
        "id": saved_obj.id,
        "file_url": saved_obj.file_url,
        "audio_url": saved_obj.file_url,
        "storage_object_id": saved_obj.id,
        "format": ext
    }


_PLAN_FELDER = {"positive_global_styles", "negative_global_styles", "sections"}
_ABSCHNITT_FELDER = {"section_name", "positive_local_styles", "negative_local_styles", "duration_ms", "lines"}


def plan_pruefen(plan) -> dict:
    """ElevenLabs composition_plan: Abschnitte je 3 bis 120 s, zusammen hoechstens
    5 min. Vor jedem bezahlten Aufruf geprueft, sonst 422."""
    def nein(text):
        raise HTTPException(status_code=422, detail={"error": "invalid_composition_plan", "hint": text})
    if not isinstance(plan, dict) or set(plan) - _PLAN_FELDER:
        nein(f"erlaubte Felder: {sorted(_PLAN_FELDER)}")
    abschnitte = plan.get("sections")
    if not isinstance(abschnitte, list) or not 1 <= len(abschnitte) <= 30:
        nein("sections: 1 bis 30 Abschnitte")
    for k in ("positive_global_styles", "negative_global_styles"):
        if not isinstance(plan.get(k, []), list) or not all(isinstance(x, str) for x in plan.get(k, [])):
            nein(f"{k}: Liste von Texten")
    gesamt = 0
    for i, a in enumerate(abschnitte):
        if not isinstance(a, dict) or set(a) - _ABSCHNITT_FELDER:
            nein(f"Abschnitt {i}: erlaubte Felder {sorted(_ABSCHNITT_FELDER)}")
        d = a.get("duration_ms")
        if not isinstance(d, int) or isinstance(d, bool) or not 3000 <= d <= 120000:
            nein(f"Abschnitt {i}: duration_ms 3000 bis 120000")
        for k in ("positive_local_styles", "negative_local_styles", "lines"):
            if not isinstance(a.get(k, []), list) or not all(isinstance(x, str) for x in a.get(k, [])):
                nein(f"Abschnitt {i}: {k} als Liste von Texten")
        if not isinstance(a.get("section_name", ""), str):
            nein(f"Abschnitt {i}: section_name als Text")
        gesamt += d
    if gesamt > 300000:
        nein("zusammen hoechstens 300000 ms")
    return {"positive_global_styles": list(plan.get("positive_global_styles", [])),
            "negative_global_styles": list(plan.get("negative_global_styles", [])),
            "sections": [{"section_name": a.get("section_name", f"Teil {i + 1}"),
                          "positive_local_styles": list(a.get("positive_local_styles", [])),
                          "negative_local_styles": list(a.get("negative_local_styles", [])),
                          "duration_ms": a["duration_ms"], "lines": list(a.get("lines", []))}
                         for i, a in enumerate(abschnitte)]}


async def generate_music_elevenlabs(prompt: str, duration_ms: Optional[int] = 30000,
                                    composition_plan: Optional[dict] = None) -> dict:
    """Generate music using ElevenLabs Music API"""
    print(f"--- Music Gen (ElevenLabs): Generating music ({len(prompt)} Zeichen Prompt)")  # 6701/I21

    eleven_key = (os.getenv("ELEVENLABS_API_KEY") or "").strip()
    if not eleven_key:
        raise provider_missing("elevenlabs")

    from ai.services.elevenlabs_cost_tracker import elevenlabs_cost_tracker
    elevenlabs_cost_tracker.pre_check(0, endpoint="genmusic_eleven")

    if composition_plan:
        # Plan und Prompt schliessen sich bei ElevenLabs aus; die Laenge ergibt
        # sich aus den Abschnitten.
        payload = {"composition_plan": composition_plan, "model_id": "music_v1"}
        duration_ms = sum(x["duration_ms"] for x in composition_plan["sections"])
    else:
        payload = {
            "prompt": prompt,
            "musicLengthMs": duration_ms or 30000
        }
    headers = {
        "xi-api-key": eleven_key,
        "Content-Type": "application/json"
    }

    music_bytes: Optional[bytes] = None
    # Laengere Stuecke brauchen beim Anbieter laenger als 25 s.
    timeout = httpx.Timeout(connect=10.0, read=180.0 if composition_plan else 25.0, write=25.0, pool=None)

    async with httpx.AsyncClient(timeout=timeout) as client:
        async def _attempt_request(p: dict) -> Optional[bytes]:
            r = await client.post("https://api.elevenlabs.io/v1/music/compose", json=p, headers=headers)
            ctype_ = r.headers.get("content-type", "")

            if r.status_code == 200 and ctype_.startswith("audio/"):
                return r.content

            # Parse JSON body for non-audio responses
            try:
                body = r.json()
            except Exception:
                raise HTTPException(status_code=r.status_code, detail=f"ElevenLabs music API unexpected response: {r.text}")

            # Extract audio from JSON if present
            b64_audio = body.get("audio") or body.get("audioBase64")
            if b64_audio:
                try:
                    return _b64.b64decode(b64_audio)
                except Exception:
                    pass

            audio_url_ = body.get("url") or body.get("audioUrl")
            if audio_url_:
                dl_ = await client.get(audio_url_, follow_redirects=True)
                dl_.raise_for_status()
                return dl_.content

            # bad_prompt: KEIN automatischer zweiter Aufruf mit dem Vorschlag
            # des Anbieters. Das war bis 13.09. so (Story/Story-Codex, Review
            # q-d98ba93140f0): ein zweiter bezahlter Aufruf ohne Entscheidung,
            # und der Inhalt war nicht mehr der bestellte — der Snapshot sagte
            # Prompt A, die Datei kam aus Prompt B, den niemand gesehen hatte.
            # Jetzt 422 mit dem Vorschlag im Detail; der Aufrufer entscheidet.
            detail = body.get("detail") or {}
            if isinstance(detail, dict) and detail.get("status") == "bad_prompt":
                suggestion = ((detail.get("data") or {}).get("prompt_suggestion"))
                raise HTTPException(status_code=422, detail={
                    "error": "music_prompt_rejected",
                    "prompt": p.get("prompt"),
                    "prompt_suggestion": suggestion,
                    "hint": "Anbieter lehnt den Prompt ab. Den Vorschlag bewusst uebernehmen und neu aufrufen — es wird nicht automatisch neu erzeugt.",
                })

            # No usable audio
            raise HTTPException(status_code=r.status_code, detail=f"ElevenLabs music API returned no audio data: {body}")

        music_bytes = await _attempt_request(payload)

        if music_bytes:

            elevenlabs_cost_tracker.track_music(caller="genmusic_eleven", seconds_requested=(duration_ms or 30000) / 1000.0)

    if not music_bytes:
        raise HTTPException(status_code=500, detail="ElevenLabs returned no music data")

    filename = f"music_{prompt.replace(' ', '_')[:20]}.mp3"

    saved_obj = await save_file_and_record(
        data=music_bytes,
        original_filename=filename,
        context="music-generation",
        is_public=True,
        collection_id="ai-generated-music"
    )

    print(f"--- Music Gen (ElevenLabs): Saved music to storage object ID {saved_obj.id}")
    from ai.services.tts_service import probe_audio_duration
    gemessen = probe_audio_duration(music_bytes)
    return {
        "id": saved_obj.id,
        "file_url": saved_obj.file_url,
        "audio_url": saved_obj.file_url,
        "storage_object_id": saved_obj.id,
        "format": "mp3",
        "duration_seconds": round(float(gemessen), 3) if gemessen else None,
    }
