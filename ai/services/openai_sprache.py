"""Sprache ueber den OpenAI-Schluessel der Installation im Monatstopf (neoit, 29.11.).

STT (/ai/transcribe, Abschrift) und TTS (generate_speech, Hoerspiel) zaehlen in denselben
Monatstopf wie die Bilder: `OPENAI_MONTHLY_BUDGET_EUR` im openai_cost_tracker. Vorher deckelte
er nur Bilder, Sprache lief ohne Geldgrenze (STT nur im Kostenbuch, TTS gar nicht gebucht).

- `tor()` vor jedem Anbieteraufruf: Topf voll (oder harte Sperre) -> 429 `openai_monatsgrenze`.
- `stt_buchen` / `tts_buchen` nach dem Aufruf: Kostenbuch und Monatstopf.
Buchungsfehler brechen den Aufruf nie ab; das Tor dagegen faellt zu (kein stiller Durchlass).
"""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import HTTPException

log = logging.getLogger(__name__)

TOPF_ENV = "OPENAI_MONTHLY_BUDGET_EUR"

# #3980: OpenAI-Preise je Audiominute (Stand 04.09.2026).
STT_USD_JE_MIN = {
    "whisper-1": 0.006,
    "gpt-4o-transcribe": 0.006,
    "gpt-4o-transcribe-diarize": 0.006,
    "gpt-4o-mini-transcribe": 0.003,
}
# TTS je 1 Mio. Zeichen. gpt-4o-mini-tts rechnet OpenAI in Tokens ab (rund 0,015 $ je Minute);
# bei etwa 900 Zeichen je Minute sind das ~15 $ je Mio. Zeichen, darum "geschaetzt".
TTS_USD_JE_MIO_ZEICHEN = {"tts-1": 15.0, "tts-1-hd": 30.0, "gpt-4o-mini-tts": 15.0}
TTS_GEZAEHLT = {"tts-1", "tts-1-hd"}


def tor() -> None:
    """429, wenn der Monatstopf voll ist. Vor dem Anbieteraufruf rufen."""
    from ai.services.openai_cost_tracker import openai_cost_tracker as t
    try:
        voll = bool(t.should_block_request())
    except Exception:
        log.exception("openai_sprache: Topf nicht lesbar, Aufruf gesperrt")
        voll = True
    if not voll:
        return
    try:
        s = t.get_status()
    except Exception:
        s = {}
    raise HTTPException(status_code=429, detail={
        "error": "openai_monatsgrenze",
        "topf": TOPF_ENV,
        "verbraucht_eur": s.get("total_cost_eur"),
        "grenze_eur": s.get("monthly_budget_eur"),
        "hint": "Monatsgrenze fuer den OpenAI-Schluessel dieser Installation erreicht "
                "(Bild und Sprache gemeinsam). Ab dem naechsten Monat wieder frei.",
    })


def _topf(modell: str, usd: float, art: str) -> None:
    from ai.services.openai_cost_tracker import openai_cost_tracker as t
    t.track_kosten(modell, usd, modality=art)


def stt_buchen(modell: str, minuten: float, genauigkeit: str = "gezaehlt") -> float:
    usd = max(0.0, float(minuten or 0.0)) * STT_USD_JE_MIN.get(modell, 0.006)
    try:
        from ai.services import kostenbuch as kb
        kb.buchen(anbieter="openai_stt", art="geld", modell=modell, minuten=minuten,
                  usd=usd, genauigkeit=genauigkeit)
    except Exception:
        log.exception("openai_sprache: kostenbuch stt")
    try:
        _topf(modell, usd, "stt")
    except Exception:
        log.exception("openai_sprache: monatstopf stt")
    return usd


def tts_buchen(modell: str, zeichen: int, usd: Optional[float] = None) -> float:
    """Bucht eine Sprachausgabe. Mit `usd` (aus den Token des Realtime-Modells, #5474) gilt
    der Betrag als gezaehlt; sonst wird er aus der Zeichenzahl geschaetzt."""
    if usd is None:
        preis = TTS_USD_JE_MIO_ZEICHEN.get(modell, 30.0)
        usd = max(0, int(zeichen or 0)) * preis / 1_000_000
        genauigkeit = "gezaehlt" if modell in TTS_GEZAEHLT else "geschaetzt"
    else:
        usd = max(0.0, float(usd))
        genauigkeit = "gezaehlt"
    try:
        from ai.services import kostenbuch as kb
        kb.buchen(anbieter="openai_tts", art="geld", modell=modell, zeichen=int(zeichen or 0), usd=usd,
                  genauigkeit=genauigkeit)
    except Exception:
        log.exception("openai_sprache: kostenbuch tts")
    try:
        _topf(modell, usd, "tts")
    except Exception:
        log.exception("openai_sprache: monatstopf tts")
    return usd
