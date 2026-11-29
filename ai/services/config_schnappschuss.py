"""Schnappschuss der Config-API für die api-ai (#4270, #4291).

Config legt die Werte der api-ai als Datei neben den Dienst:
`<API_STATE_DIR>/config-fakten/schnappschuss-api-ai.json`, ohne API_STATE_DIR unter
/var/lib/api-ai. AGENTOS_CONFIG_DATEI geht vor (wie im SDK agentos_config).

Gelesen wird wie im SDK (Format 1, dienst "api-ai", Tabelle "werte"), aber ohne Startpflicht:
Fehlt die Datei oder ist sie kaputt, gilt der bisherige Weg (Umgebung, dann Vorgabe). Eine
kaputte Datei nach einer guten verwirft nur den neuen Stand, der letzte gute bleibt.
Neu gelesen wird, sobald sich die Datei ändert (stat), ohne Neustart.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger(__name__)

DIENST = "api-ai"
_FEHLT = object()

_sperre = threading.Lock()
_stand: dict = {"stat": None, "pfad": None, "werte": None}


def pfad() -> Path:
    eigen = os.getenv("AGENTOS_CONFIG_DATEI")
    if eigen:
        return Path(eigen)
    basis = os.getenv("API_STATE_DIR") or "/var/lib/api-ai"
    return Path(basis) / "config-fakten" / f"schnappschuss-{DIENST}.json"


def _lesen(p: Path) -> dict:
    d = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(d, dict) or d.get("format") != 1 or not isinstance(d.get("werte"), dict):
        raise ValueError("kein Schnappschuss im Format 1")
    if d.get("dienst") != DIENST:
        raise ValueError(f"Schnappschuss ist für {d.get('dienst')!r}")
    return d["werte"]


def werte() -> Optional[dict]:
    """Die Werte des Schnappschusses oder None, wenn es keinen gültigen gibt."""
    p = pfad()
    try:
        s = p.stat()
        st = (s.st_ino, s.st_mtime_ns, s.st_size)
    except OSError:
        st = None
    with _sperre:
        if _stand["pfad"] != str(p):
            _stand.update(stat=None, pfad=str(p), werte=None)
        if st is None:
            _stand.update(stat=None, werte=None)        # Datei weg: kein Schnappschuss mehr
            return None
        if st != _stand["stat"]:
            _stand["stat"] = st
            try:
                _stand["werte"] = _lesen(p)
            except (OSError, ValueError) as e:          # letzter guter Stand bleibt
                log.warning("config-schnappschuss %s verworfen: %s", p, type(e).__name__)
        return _stand["werte"]


def wert(schluessel: str, ersatz: Any = None) -> Any:
    w = werte()
    if w is None or schluessel not in w:
        return ersatz
    return w[schluessel]


def herkunft(schluessel: str) -> str:
    w = werte()
    return "config" if w is not None and schluessel in w else "ohne_config"
