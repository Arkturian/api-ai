"""Journal ohne Inhalte privater Konten (Projekt 39, Paket 6701/I21).

Viele Zeilen der api-ai tragen Anfaenge von Prompts, Antworten oder
Rohausgaben der CLIs. Laeuft der Aufruf fuer ein privates Konto, ersetzt
dieser Filter jede Zeile durch Logger, Funktion und `[privat]`: ohne
Argumente, ohne Ausnahmetext, ohne Stapel. Er haengt an den Handlern, also
hinter jedem Logger, auch an solchen, die erst spaeter entstehen.
"""
from __future__ import annotations

import logging

_MARKE = "_privat_journal_filter"


class PrivatFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            from ai.services import aufruf
            privat = aufruf.privat().privat
        except Exception:
            privat = False  # ausserhalb eines Aufrufs: kein Auftrag
        if privat:
            record.msg = f"[privat] {record.name}.{record.funcName}"
            record.args = None
            record.exc_info = None
            record.exc_text = None
            record.stack_info = None
        return True


def installieren(*logger_namen: str) -> int:
    """Haengt den Filter an alle Handler der genannten Logger (und der Wurzel).
    Mehrfacher Aufruf haengt ihn nicht doppelt an. Rueckgabe: Zahl neuer Haken."""
    n = 0
    for name in ("",) + tuple(logger_namen):
        for h in logging.getLogger(name).handlers:
            if not getattr(h, _MARKE, False):
                h.addFilter(PrivatFilter())
                setattr(h, _MARKE, True)
                n += 1
    return n
