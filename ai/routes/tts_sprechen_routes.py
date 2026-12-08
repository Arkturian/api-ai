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
    """Text als MP3 ueber das OpenAI-Sprachmodell der api-ai (#5474: Vorgabe
    gpt-realtime-2.1-mini; `model` weglassen, alte Namen werden weitergeleitet).
    Kopfzeilen nennen Modell, Stimme und Kosten. Nichts im Storage, kein Text im Log.
    Fehler als `detail: {error, hint}`."""
    try:
        from ai.services.bild_verbrauch import aufrufer as _aufrufer
        wer, _q = _aufrufer(authorization, x_agent_name)
    except Exception:
        wer = "?"
    audio, info = await _sprecher.sprechen(anfrage, aufrufer=str(wer)[:64])
    kopf = {"Cache-Control": "no-store", "X-Sprachmodell": info["modell"], "X-Stimme": info["stimme"],
            "X-Kosten-USD": f"{info['usd']:.6f}"}
    if info.get("weitergeleitet_von"):
        kopf["X-Weitergeleitet-Von"] = info["weitergeleitet_von"]
    if info.get("stimme_ersetzt"):
        kopf["X-Stimme-Ersetzt"] = info["stimme_ersetzt"]
    return Response(content=audio, media_type="audio/mpeg", headers=kopf)


@router.get("/tts/sprechen/stand")
async def tts_sprechen_stand():
    """Vorgabe, weitergeleitete alte Namen, Stimmen und Stimmenersatz. Ohne Kosten."""
    from ai.services import sprachmodelle
    return {**_ts.zustand(), **sprachmodelle.stand()}
