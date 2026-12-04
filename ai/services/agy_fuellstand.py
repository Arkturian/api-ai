"""#5044: Wochenrest je agy-Modellgruppe lesen (Quelle: Login, retrieveUserQuotaSummary).

Eine Aufgabe: den Anteil 0..1 des Wochenrests einer Gruppe liefern, oder None, wenn er nicht
bekannt ist. Der Rueckfall (agy_rueckfall) entscheidet damit, ob er eine Gruppe mit Untergrenze
noch nehmen darf. Ein unbekannter Wert ist nie „voll“: Wer schuetzen soll, schuetzt auch dann.

Konfiguration (Drop-in, wie AGY_RUECKFALL):
- AGY_FUELLSTAND_QUELLE: absoluter Pfad einer JSON-Datei oder https-/http-Adresse. Eine Adresse
  wird mit dem Dienst-JWT der api-ai gelesen (Ausweis aus /etc/api-ai/dienst-ausweis.env).
- AGY_FUELLSTAND_TAKT_S (300): so lange gilt ein gelesener Wert, bevor neu gelesen wird.
- AGY_FUELLSTAND_HOECHSTENS_ALT_S (7200): aelter als das (nach `stand_at`) gilt der Wert nicht.

Form der Quelle:
    {"stand_at": "2026-12-04T08:00:00Z",
     "gruppen": {"claude": {"wochenrest": 0.8196, "resets_at": "..."}, "gemini": {...}}}
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx

logger = logging.getLogger("api-ai.agy_fuellstand")

QUELLE_ENV = "AGY_FUELLSTAND_QUELLE"
TAKT_ENV = "AGY_FUELLSTAND_TAKT_S"
TAKT_VORGABE_S = 300
ALT_ENV = "AGY_FUELLSTAND_HOECHSTENS_ALT_S"
ALT_VORGABE_S = 7200

_CACHE: dict = {"gelesen": 0.0, "daten": None, "fehler": None}
_SPERRE = asyncio.Lock()


def _sek(env: str, vorgabe: int) -> int:
    try:
        return max(10, int(os.getenv(env) or vorgabe))
    except ValueError:
        return vorgabe


def quelle() -> Optional[str]:
    return (os.getenv(QUELLE_ENV) or "").strip() or None


def _zurueck() -> None:
    """Nur fuer Tests und nach einer Konfigurationsaenderung: Cache leeren."""
    _CACHE.update(gelesen=0.0, daten=None, fehler=None)


async def _holen(q: str) -> dict:
    if q.startswith("/"):
        return json.loads(Path(q).read_text())
    if not q.startswith(("https://", "http://")):
        raise ValueError("quelle_unbekannt")
    from ai.services import tresor
    tok = await tresor._dienst_token("betreiber")
    async with httpx.AsyncClient(timeout=10.0) as c:
        r = await c.get(q, headers={"Authorization": f"Bearer {tok}"})
    if r.status_code != 200:
        raise ValueError(f"status_{r.status_code}")
    return r.json()


async def _daten() -> Optional[dict]:
    q = quelle()
    if not q:
        return None
    async with _SPERRE:
        if time.time() - _CACHE["gelesen"] < _sek(TAKT_ENV, TAKT_VORGABE_S):
            return _CACHE["daten"]
        try:
            d = await _holen(q)
            if not isinstance(d, dict):
                raise ValueError("kein_objekt")
            _CACHE.update(daten=d, fehler=None)
        except Exception as e:  # jede Art Fehler heisst hier: Wert unbekannt, laut im Journal
            fehler = getattr(e, "args", [None])[0] if isinstance(e, ValueError) else type(e).__name__
            logger.warning("agy_fuellstand: Quelle nicht lesbar (%s), Wert gilt als unbekannt", fehler)
            _CACHE.update(daten=None, fehler=str(fehler))
        _CACHE["gelesen"] = time.time()
        return _CACHE["daten"]


def _alter_s(d: dict) -> Optional[float]:
    try:
        t = datetime.fromisoformat(str(d.get("stand_at")).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if t.tzinfo is None:
        return None
    return (datetime.now(timezone.utc) - t).total_seconds()


async def wochenrest(gruppe: str) -> Optional[float]:
    """Anteil 0..1 des Wochenrests der Gruppe, oder None (keine Quelle, nicht lesbar, zu alt,
    Gruppe fehlt, Wert kaputt)."""
    d = await _daten()
    if not d:
        return None
    if d.get("ok") is False:
        # Login: Anmeldung abgelaufen oder Google meldet Fehler -> ohne Gruppen, mit `grund`.
        logger.warning("agy_fuellstand: Quelle meldet ok=false (grund=%s)", d.get("grund"))
        return None
    alter = _alter_s(d)
    if alter is None or alter > _sek(ALT_ENV, ALT_VORGABE_S):
        logger.warning("agy_fuellstand: Stand zu alt oder ohne Zeit (alter=%s s)", alter)
        return None
    g = (d.get("gruppen") or {}).get(gruppe)
    wert = g.get("wochenrest") if isinstance(g, dict) else None
    if isinstance(wert, bool) or not isinstance(wert, (int, float)) or not (0.0 <= float(wert) <= 1.0):
        return None
    return float(wert)


def stand() -> dict:
    """Fuer /ai/wege: was zuletzt gelesen wurde, ohne neu zu lesen."""
    d = _CACHE["daten"] or {}
    return {"quelle_gesetzt": bool(quelle()), "stand_at": d.get("stand_at"),
            "gruppen": {g: (v or {}).get("wochenrest") for g, v in (d.get("gruppen") or {}).items()
                        if isinstance(v, dict)},
            "fehler": _CACHE["fehler"]}
