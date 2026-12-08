"""Vorlesen ohne Ablage: OpenAI-Sprache mit dem Schluessel dieser Instanz (#4475, #5474).

Die cloud-api las bisher direkt bei OpenAI vor, mit eigenem Schluessel. Auf Instanzen,
deren OpenAI-Schluessel nur in der api-ai liegt (neoit, #4375), scheiterte das mit 401.
`/ai/generate_speech` passt nicht: Es legt jede Ausgabe samt Text im Storage ab und
kennt kein `instructions`.

Diese Fachlogik prueft den Rumpf, haelt Monatstopf (`openai_sprache.tor`) und Buchung
(`tts_buchen`) ein und liefert die Audio-Bytes. Seit #5474 spricht das Realtime-Modell (`realtime_vorlesen`), weil OpenAI die
TTS-Modelle am 06.01.2027 abschaltet. Gespeichert und protokolliert wird
der Text nie, nur Modell und Zeichenzahl. Das Tor (X-API-KEY) setzt die
Bezahlpfad-Middleware in main.py, weil der Pfad unter /ai/tts liegt.
"""
from __future__ import annotations

import logging
import os
import shutil
from typing import Callable, Optional, Tuple

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ai.provider_config import provider_missing
from ai.services import openai_sprache
from ai.services import realtime_vorlesen as rv
from ai.services import sprachmodelle as sm

log = logging.getLogger(__name__)

MODELLE = sm.MODELLE
MAX_ZEICHEN = 4096
MAX_INSTRUCTIONS = 300
ZEITGRENZE_S = rv.ZEITGRENZE_S


class SprechAnfrage(BaseModel):
    """Rumpf von POST /ai/tts/sprechen. Unbekannte Felder ergeben 422.

    #5474: `model` darf fehlen (dann die Vorgabe der api-ai); alte Namen (tts-1 ...)
    werden auf die Vorgabe weitergeleitet. `speed` und `instructions` gelten fuer alle.
    Alte Stimmen ohne Gegenstueck (nova, onyx, fable) werden ersetzt."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=MAX_ZEICHEN)
    model: Optional[str] = None
    voice: str
    speed: Optional[float] = Field(default=None, ge=0.5, le=1.5)
    instructions: Optional[str] = Field(default=None, max_length=MAX_INSTRUCTIONS)
    confirm_api_billing: bool = False

    @field_validator("text")
    @classmethod
    def _nicht_leer(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text ist leer")
        return v

    @field_validator("model")
    @classmethod
    def _modell(cls, v: Optional[str]) -> Optional[str]:
        sm.modell_aufloesen(v)
        return v

    @field_validator("voice")
    @classmethod
    def _stimme(cls, v: str) -> str:
        sm.stimme_aufloesen(v)
        return v


def zustand() -> dict:
    """Fuer /health: kann diese Instanz vorlesen, mit welchem Modell? Die Monatsgrenze
    steht nicht darin, sie kommt als 429 beim Aufruf."""
    if not os.getenv("OPENAI_API_KEY"):
        return {"faehig": False, "grund": "openai_nicht_konfiguriert"}
    if not shutil.which("ffmpeg"):
        return {"faehig": False, "grund": "ffmpeg_fehlt"}
    return {"faehig": True, "modelle": list(MODELLE), "vorgabe": sm.VORGABE}


class Sprecher:
    """Ein Vorlese-Aufruf. `vorleser` spricht (Realtime), `kodierer` macht MP3 daraus;
    beides kommt ueber den Konstruktor (Tests: Attrappen)."""

    def __init__(self, vorleser: Optional[rv.RealtimeVorleser] = None, kodierer: Callable = rv.kodieren):
        self._vorleser = vorleser or rv.RealtimeVorleser()
        self._kodierer = kodierer

    async def sprechen(self, anfrage: SprechAnfrage, aufrufer: str = "?") -> Tuple[bytes, dict]:
        modell, weitergeleitet = sm.modell_aufloesen(anfrage.model)
        stimme, ersetzt = sm.stimme_aufloesen(anfrage.voice)
        if not anfrage.confirm_api_billing:
            raise HTTPException(status_code=403, detail={
                "error": "api_billing_confirmation_required",
                "endpoint": "tts-sprechen",
                "model": modell,
                "usd_per_million_tokens": sm.PREISE[modell],
                "hint": "Wird je Token ueber den OpenAI-Schluessel dieser Instanz abgerechnet "
                        "(etwa 26 $ je 1 Mio. Zeichen). Mit `confirm_api_billing: true` bestaetigen.",
            })
        if not os.getenv("OPENAI_API_KEY"):
            raise HTTPException(status_code=503, detail=provider_missing("openai").detail)
        openai_sprache.tor()

        zeichen = len(anfrage.text)
        try:
            ergebnis = await self._vorleser.vorlesen(anfrage.text, modell, stimme, speed=anfrage.speed,
                                                     stil=anfrage.instructions)
        except rv.VorleseFehler as exc:
            raise anbieterfehler_http(exc, modell, zeichen, aufrufer) from None
        usd = openai_sprache.tts_buchen(modell, zeichen, usd=sm.kosten_usd(modell, ergebnis.usage))
        try:
            audio = await self._kodierer(ergebnis.pcm, "mp3")
        except (RuntimeError, OSError) as exc:
            log.error("tts_sprechen kodierung art=%s model=%s aufrufer=%s", type(exc).__name__, modell, aufrufer)
            raise HTTPException(status_code=500, detail={
                "error": "kodierung_fehlgeschlagen",
                "hint": "Das Audio kam an, liess sich aber nicht in MP3 umwandeln (ffmpeg)."}) from None
        log.info("tts_sprechen ok model=%s weitergeleitet=%s stimme=%s zeichen=%d bytes=%d usd=%.5f aufrufer=%s",
                 modell, weitergeleitet, stimme, zeichen, len(audio), usd, aufrufer)
        info = {"modell": modell, "stimme": stimme, "usd": usd}
        if weitergeleitet:
            info["weitergeleitet_von"] = weitergeleitet
        if ersetzt:
            info["stimme_ersetzt"] = ersetzt
        return audio, info


def anbieterfehler_http(exc: rv.VorleseFehler, modell: str, zeichen: int, aufrufer: str) -> HTTPException:
    """Ohne Anbietertext: Der enthaelt bei 401 den Anfang des Schluessels."""
    log.error("tts_sprechen fehler art=%s model=%s zeichen=%d status=%s code=%s aufrufer=%s",
              exc.art, modell, zeichen, exc.status, exc.code, aufrufer)
    if exc.art == "zeitgrenze":
        return HTTPException(status_code=504, detail={
            "error": "provider_timeout",
            "hint": f"OpenAI hat nicht innerhalb von {int(ZEITGRENZE_S)} s vorgelesen."})
    if exc.art == "abweichung":
        return HTTPException(status_code=502, detail={
            "error": "vorlesen_abweichung",
            "hint": "Das Modell hat nicht woertlich vorgelesen; es wurde kein Audio ausgeliefert."})
    return HTTPException(status_code=502, detail={
        "error": "provider_error",
        "upstream_status": exc.status,
        "upstream_code": exc.code,
        "hint": "OpenAI hat die Sprachausgabe abgelehnt oder ist nicht erreichbar"
                + (f" (HTTP {exc.status})." if exc.status else "."),
    })
