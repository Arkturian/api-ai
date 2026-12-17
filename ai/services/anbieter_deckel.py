"""Reservierung am Monatsdeckel eines Anbieters fuer den Durchreicher (#7228, ReviewCodex M1).

Der Deckel ist der des Kostenzaehlers des Anbieters (DeepSeek, MiniMax), derselbe wie bei
`/ai/deepseek` bzw. `/ai/m3`. Vor dem Aufruf wird der Hoechstbetrag (geschaetzte Eingabe
plus `max_tokens`) unter einer Dateisperre reserviert: gebucht + offene Reservierungen +
Hoechstbetrag muessen unter dem Deckel bleiben, sonst 429 ohne Anbieteraufruf. Danach wird
genau einmal abgeschlossen: buchen (Ist oder, bei offenem Ausgang, Hoechstbetrag) oder,
bei sicherer Ablehnung, freigeben. Buchen und Freigeben geschehen unter derselben Sperre,
damit dazwischen niemand den Betrag doppelt sieht.

Scheitert das Buchen im Zaehler, bleibt die Reservierung stehen (`haengt`), sie zaehlt
bis Monatsende weiter und steht im Journal. Eine Reservierung ohne Abschluss (Prozess
abgestuerzt) verfaellt nach RESERVIERUNG_MAX_S.

Ablage neben der Datei des Zaehlers: `<data_dir>/<anbieter>_reservierungen_<JJJJ-MM>.json`.
uvicorn laeuft mit zwei Prozessen, darum flock statt threading.Lock.
"""
from __future__ import annotations

import fcntl
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

EUR_USD = 1.05                      # wie die Zaehler
RESERVIERUNG_MAX_S = 3600           # laenger laeuft kein Aufruf (TIMEOUT 600 s)
#: Obergrenze der Eingabe: Byte-basierte Tokenizer (BPE auf UTF-8, DeepSeek, MiniMax)
#: bilden nie mehr Tokens als Bytes; dazu ein Zuschlag fuer Vorlagen des Anbieters.
ZUSCHLAG_TOKENS = 1000


@dataclass
class Reservierung:
    anbieter: str
    id: str
    modell: str                     # Name im Zaehler
    ein_max: int
    aus_max: int
    usd: float
    offen: bool = True


def eingabe_schaetzen(bytes_utf8: int) -> int:
    """Obergrenze der Eingabetokens aus der Groesse des Rumpfs in UTF-8-Bytes (ReviewCodex 36001)."""
    return max(1, int(bytes_utf8)) + ZUSCHLAG_TOKENS


def _datei(z: Any, anbieter: str) -> Path:
    return Path(z.data_dir) / f"{anbieter}_reservierungen_{datetime.now():%Y-%m}.json"


class _Sperre:
    def __init__(self, z: Any, anbieter: str):
        self.pfad = Path(z.data_dir) / f".{anbieter}_reservierungen.lock"

    def __enter__(self):
        self.pfad.parent.mkdir(parents=True, exist_ok=True)
        self._f = os.open(self.pfad, os.O_RDWR | os.O_CREAT, 0o600)
        fcntl.flock(self._f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *a):
        fcntl.flock(self._f, fcntl.LOCK_UN)
        os.close(self._f)


def _lesen(pfad: Path) -> Dict[str, Dict[str, Any]]:
    try:
        d = json.loads(pfad.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        # Unlesbar heisst nicht leer: lieber abweisen als den Deckel oeffnen.
        raise


def _schreiben(pfad: Path, d: Dict[str, Dict[str, Any]]) -> None:
    tmp = pfad.with_suffix(".tmp")
    tmp.write_text(json.dumps(d), encoding="utf-8")
    os.replace(tmp, pfad)


def _offen_usd(d: Dict[str, Dict[str, Any]], jetzt: float) -> float:
    summe = 0.0
    for rid in list(d):
        e = d[rid]
        if not e.get("haengt") and jetzt - float(e.get("ts", 0)) > RESERVIERUNG_MAX_S:
            logger.warning("anbieter-deckel: Reservierung %s ohne Abschluss verfallen", rid)
            del d[rid]
            continue
        summe += float(e.get("usd", 0))
    return summe


def reservieren(z: Any, anbieter: str, modell: str, ein_max: int, aus_max: int, fehler) -> Reservierung:
    """Reserviert den Hoechstbetrag oder wirft `fehler(429, …)`. `fehler` baut die Anthropic-Fehlerform."""
    usd = float(z.kosten_usd(modell, ein_max, aus_max))
    try:
        with _Sperre(z, anbieter):
            if z.should_block_request():
                raise fehler(429, f"{anbieter}: Monatsdeckel erreicht", code="monatsdeckel")
            pfad = _datei(z, anbieter)
            d = _lesen(pfad)
            offen = _offen_usd(d, time.time())
            stand = float(z.stand_eur())
            if stand + (offen + usd) / EUR_USD > float(z.monthly_budget_eur):
                _schreiben(pfad, d)
                raise fehler(429, f"{anbieter}: Monatsdeckel reicht fuer diese Anfrage nicht", code="monatsdeckel")
            rid = uuid.uuid4().hex[:16]
            d[rid] = {"ts": time.time(), "usd": usd, "modell": modell}
            _schreiben(pfad, d)
    except (OSError, ValueError) as e:
        logger.warning("anbieter-deckel: %s nicht lesbar (%s)", anbieter, type(e).__name__)
        raise fehler(503, f"{anbieter}: Deckel nicht lesbar", code="deckel_unlesbar")
    return Reservierung(anbieter, rid, modell, ein_max, aus_max, usd)


def abschliessen(z: Any, r: Reservierung, ein: Optional[int], aus: Optional[int], *,
                 ergebnis: str, kontext_setzen) -> None:
    """Bucht und gibt die Reservierung frei, genau einmal. `ein`/`aus` None heisst offener
    Ausgang: gebucht wird der Hoechstbetrag. Synchron, damit es auch bei Abbruch laeuft."""
    if not r.offen:
        return
    r.offen = False
    if ein is None or aus is None:
        ein, aus = r.ein_max, r.aus_max
    try:
        with _Sperre(z, r.anbieter):
            pfad = _datei(z, r.anbieter)
            d = _lesen(pfad)
            try:
                with kontext_setzen():
                    gespeichert = z.track_text(r.modell, int(ein), int(aus), genauigkeit="geschaetzt",
                                               ergebnis=None if ergebnis == "ok" else ergebnis)
                grund = None if gespeichert is not False else "nicht gespeichert"
            except Exception as e:                                  # noqa: BLE001
                grund = type(e).__name__
            if grund is not None:
                # Erst nach bestaetigter Speicherung freigeben; sonst traegt die Reservierung den Betrag.
                logger.error("anbieter-deckel: Buchung %s gescheitert (%s), Reservierung bleibt stehen",
                             r.anbieter, grund)
                if r.id in d:
                    d[r.id]["haengt"] = True
                    _schreiben(pfad, d)
                return
            d.pop(r.id, None)
            _schreiben(pfad, d)
    except (OSError, ValueError) as e:
        logger.error("anbieter-deckel: Reservierung %s nicht abgeschlossen (%s)", r.id, type(e).__name__)


def freigeben(z: Any, r: Reservierung) -> None:
    """Sichere Ablehnung durch den Anbieter (4xx vor jeder Leistung): nichts buchen."""
    if not r.offen:
        return
    r.offen = False
    try:
        with _Sperre(z, r.anbieter):
            pfad = _datei(z, r.anbieter)
            d = _lesen(pfad)
            d.pop(r.id, None)
            _schreiben(pfad, d)
    except (OSError, ValueError) as e:
        logger.error("anbieter-deckel: Reservierung %s nicht freigegeben (%s)", r.id, type(e).__name__)
