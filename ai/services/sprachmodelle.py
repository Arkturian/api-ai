"""OpenAI-Sprachausgabe: welches Modell, welche Stimme, was es kostet (#5474).

OpenAI schaltet tts-1, tts-1-hd und gpt-4o-mini-tts (alle Staende) am 06.01.2027 ab
(Deprecations-Seite, angekuendigt 01.10.2026). Der genannte Nachfolger
`gpt-realtime-2.1-mini` laeuft nicht ueber /v1/audio/speech (404 "Invalid URL"),
nur ueber die Realtime-Verbindung; das macht `realtime_vorlesen`.

Hier liegt nur das Wissen ueber den Anbieter: die Vorgabe, welche alten Namen auf sie
weitergeleitet werden, welche Stimmen es gibt und welche alten Stimmen ersetzt werden.
Aufrufer nennen kein festes Modell mehr; die Antwort sagt, was lief.
"""
from __future__ import annotations

from typing import Optional, Tuple

VORGABE = "gpt-realtime-2.1-mini"
MODELLE = (VORGABE,)

# Abgeschaltet am 06.01.2027; Anfragen mit diesen Namen laufen auf der Vorgabe.
ABGELOEST = (
    "tts-1", "tts-1-hd",
    "gpt-4o-mini-tts", "gpt-4o-mini-tts-2025-03-20", "gpt-4o-mini-tts-2025-12-15",
)

# Stimmen der Realtime-Modelle (am 08.12.2026 von OpenAI abgefragt).
STIMMEN = ("alloy", "ash", "ballad", "coral", "echo", "sage", "shimmer", "verse", "marin", "cedar")
# Stimmen von tts-1, die es dort nicht mehr gibt.
STIMMEN_ERSATZ = {"nova": "marin", "onyx": "cedar", "fable": "ballad"}

SPEED_MIN, SPEED_MAX = 0.25, 1.5

# USD je 1 Mio. Token (OpenAI-Preisliste, 08.12.2026).
PREISE = {
    VORGABE: {"text_ein": 0.60, "text_ein_cache": 0.06, "text_aus": 2.40, "audio_aus": 20.0},
}


def modell_aufloesen(name: Optional[str]) -> Tuple[str, Optional[str]]:
    """(Modell, das laeuft; alter Name oder None). Unbekannte Namen: ValueError."""
    if not name:
        return VORGABE, None
    if name in MODELLE:
        return name, None
    if name in ABGELOEST:
        return VORGABE, name
    raise ValueError(f"model muss eines von {list(MODELLE + ABGELOEST)} sein oder fehlen")


def stimme_aufloesen(name: str) -> Tuple[str, Optional[str]]:
    """(Stimme, die spricht; ersetzte alte Stimme oder None). Unbekannt: ValueError."""
    if name in STIMMEN:
        return name, None
    if name in STIMMEN_ERSATZ:
        return STIMMEN_ERSATZ[name], name
    raise ValueError(f"voice muss eine von {list(STIMMEN + tuple(STIMMEN_ERSATZ))} sein")


def kosten_usd(modell: str, usage: dict) -> float:
    """Kosten eines Realtime-Aufrufs aus `response.usage`. Unbekannte Felder zaehlen 0."""
    p = PREISE[modell]
    usage = usage or {}
    ein = usage.get("input_token_details") or {}
    aus = usage.get("output_token_details") or {}
    cache = int(ein.get("cached_tokens") or 0)
    text_ein = max(0, int(ein.get("text_tokens") or usage.get("input_tokens") or 0) - cache)
    audio_aus = int(aus.get("audio_tokens") or 0)
    text_aus = max(0, int(usage.get("output_tokens") or 0) - audio_aus)
    return (text_ein * p["text_ein"] + cache * p["text_ein_cache"]
            + text_aus * p["text_aus"] + audio_aus * p["audio_aus"]) / 1_000_000


def stand() -> dict:
    return {"vorgabe": VORGABE, "modelle": list(MODELLE), "abgeloest": list(ABGELOEST),
            "stimmen": list(STIMMEN), "stimmen_ersatz": dict(STIMMEN_ERSATZ),
            "speed": [SPEED_MIN, SPEED_MAX]}
