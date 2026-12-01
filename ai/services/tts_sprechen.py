"""Vorlesen ohne Ablage: OpenAI-TTS mit dem Schluessel dieser Instanz (#4475).

Die cloud-api las bisher direkt bei OpenAI vor, mit eigenem Schluessel. Auf Instanzen,
deren OpenAI-Schluessel nur in der api-ai liegt (neoit, #4375), scheiterte das mit 401.
`/ai/generate_speech` passt nicht: Es legt jede Ausgabe samt Text im Storage ab und
kennt kein `instructions`.

Diese Fachlogik prueft den Rumpf, haelt Monatstopf (`openai_sprache.tor`) und Buchung
(`tts_buchen`) ein und liefert die Audio-Bytes. Gespeichert und protokolliert wird
der Text nie, nur Modell und Zeichenzahl. Das Tor (X-API-KEY) setzt die
Bezahlpfad-Middleware in main.py, weil der Pfad unter /ai/tts liegt.
"""
from __future__ import annotations

import logging
import os
from typing import Callable, Optional

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ai.provider_config import provider_missing
from ai.services import openai_sprache

log = logging.getLogger(__name__)

MODELLE_KLASSISCH = ("tts-1", "tts-1-hd")
MODELL_MINI = "gpt-4o-mini-tts"
MODELLE = MODELLE_KLASSISCH + (MODELL_MINI,)

STIMMEN_KLASSISCH = ("alloy", "ash", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer")
STIMMEN_MINI = STIMMEN_KLASSISCH + ("ballad", "verse", "marin", "cedar")

MAX_ZEICHEN = 4096
MAX_INSTRUCTIONS = 300
ZEITGRENZE_S = 60.0


class SprechAnfrage(BaseModel):
    """Rumpf von POST /ai/tts/sprechen. Unbekannte Felder ergeben 422."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=MAX_ZEICHEN)
    model: str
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
    def _modell(cls, v: str) -> str:
        if v not in MODELLE:
            raise ValueError(f"model muss eines von {list(MODELLE)} sein")
        return v

    @model_validator(mode="after")
    def _passt_zum_modell(self) -> "SprechAnfrage":
        stimmen = STIMMEN_MINI if self.model == MODELL_MINI else STIMMEN_KLASSISCH
        if self.voice not in stimmen:
            raise ValueError(f"voice fuer {self.model} muss eine von {list(stimmen)} sein")
        if self.model == MODELL_MINI and self.speed is not None:
            raise ValueError("speed gilt nur fuer tts-1 und tts-1-hd")
        if self.model != MODELL_MINI and self.instructions is not None:
            raise ValueError("instructions gilt nur fuer gpt-4o-mini-tts")
        return self


def zustand() -> dict:
    """Fuer /health: kann diese Instanz vorlesen? Die Monatsgrenze steht nicht darin,
    sie kommt als 429 beim Aufruf."""
    if os.getenv("OPENAI_API_KEY"):
        return {"faehig": True, "modelle": list(MODELLE)}
    return {"faehig": False, "grund": "openai_nicht_konfiguriert"}


def _standard_client():
    from openai import AsyncOpenAI
    return AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"), timeout=ZEITGRENZE_S, max_retries=1)


class Sprecher:
    """Ein Vorlese-Aufruf. `client_fabrik` liefert den OpenAI-Client (Tests: Attrappe)."""

    def __init__(self, client_fabrik: Callable = _standard_client):
        self._client_fabrik = client_fabrik

    async def sprechen(self, anfrage: SprechAnfrage, aufrufer: str = "?") -> bytes:
        if not anfrage.confirm_api_billing:
            raise HTTPException(status_code=403, detail={
                "error": "api_billing_confirmation_required",
                "endpoint": "tts-sprechen",
                "model": anfrage.model,
                "usd_per_million_chars": openai_sprache.TTS_USD_JE_MIO_ZEICHEN.get(anfrage.model),
                "hint": "Wird je Zeichen ueber den OpenAI-Schluessel dieser Instanz abgerechnet. "
                        "Mit `confirm_api_billing: true` bestaetigen.",
            })
        if not os.getenv("OPENAI_API_KEY"):
            raise HTTPException(status_code=503, detail=provider_missing("openai").detail)
        openai_sprache.tor()

        kw = {"model": anfrage.model, "voice": anfrage.voice, "input": anfrage.text,
              "response_format": "mp3"}
        if anfrage.speed is not None:
            kw["speed"] = anfrage.speed
        if anfrage.instructions:
            kw["instructions"] = anfrage.instructions

        zeichen = len(anfrage.text)
        try:
            antwort = await self._client_fabrik().audio.speech.create(**kw)
            audio = await antwort.aread()
        except HTTPException:
            raise
        except Exception as exc:
            raise _anbieterfehler(exc, anfrage.model, zeichen, aufrufer) from None
        if not audio:
            log.error("tts_sprechen leer model=%s zeichen=%d aufrufer=%s", anfrage.model, zeichen, aufrufer)
            raise HTTPException(status_code=502, detail={
                "error": "provider_error", "upstream_status": None,
                "hint": "OpenAI lieferte kein Audio."})
        openai_sprache.tts_buchen(anfrage.model, zeichen)
        log.info("tts_sprechen ok model=%s zeichen=%d bytes=%d aufrufer=%s",
                 anfrage.model, zeichen, len(audio), aufrufer)
        return audio


def _anbieterfehler(exc: Exception, modell: str, zeichen: int, aufrufer: str) -> HTTPException:
    """Ohne Anbietertext: Der enthaelt bei 401 den Anfang des Schluessels."""
    try:
        from openai import APIStatusError, APITimeoutError
    except Exception:  # pragma: no cover - openai ist installiert
        APIStatusError = APITimeoutError = ()
    if APITimeoutError and isinstance(exc, APITimeoutError):
        log.error("tts_sprechen zeitgrenze model=%s zeichen=%d aufrufer=%s", modell, zeichen, aufrufer)
        return HTTPException(status_code=504, detail={
            "error": "provider_timeout",
            "hint": f"OpenAI hat nicht innerhalb von {int(ZEITGRENZE_S)} s geantwortet."})
    status = getattr(exc, "status_code", None) if APIStatusError and isinstance(exc, APIStatusError) else None
    log.error("tts_sprechen anbieterfehler model=%s zeichen=%d status=%s art=%s aufrufer=%s",
              modell, zeichen, status, type(exc).__name__, aufrufer)
    return HTTPException(status_code=502, detail={
        "error": "provider_error",
        "upstream_status": status,
        "hint": "OpenAI hat die Sprachausgabe abgelehnt oder ist nicht erreichbar"
                + (f" (HTTP {status})." if status else "."),
    })
