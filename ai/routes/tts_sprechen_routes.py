"""POST /ai/tts/sprechen: Vorlesen ohne Ablage (#4475).

Tor ist die Bezahlpfad-Middleware in main.py (/ai/tts): am Kern wie /ai/transcribe,
auf Kundeninstanzen `X-API-KEY` der Instanz. Die Fachlogik liegt in
`ai.services.tts_sprechen`.
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Header
from fastapi.responses import Response

from ai.services import tts_sprechen as _ts

router = APIRouter()
_sprecher = _ts.Sprecher()


@router.post("/tts/sprechen", response_class=Response,
             responses={200: {"content": {"audio/mpeg": {}}}})
async def tts_sprechen(anfrage: _ts.SprechAnfrage,
                       authorization: Optional[str] = Header(default=None),
                       x_agent_name: Optional[str] = Header(default=None, alias="X-Agent-Name")):
    """Text als MP3 (OpenAI tts-1, tts-1-hd, gpt-4o-mini-tts). Nichts im Storage,
    kein Text im Log. Fehler als `detail: {error, hint}`."""
    try:
        from ai.services.bild_verbrauch import aufrufer as _aufrufer
        wer, _q = _aufrufer(authorization, x_agent_name)
    except Exception:
        wer = "?"
    audio = await _sprecher.sprechen(anfrage, aufrufer=str(wer)[:64])
    return Response(content=audio, media_type="audio/mpeg",
                    headers={"Cache-Control": "no-store"})
