"""#7223: Was eine CLI ausgibt, kommt nicht ins Journal.

stdout und stderr von claude, codex, agy und grok koennen Teile von Prompt oder Antwort tragen, also
Gespraechsdaten (#7176: Mitschnitte von Besprechungen). Ins Journal gehen nur Laenge, ein kurzer Abdruck
zum Wiedererkennen gleicher Meldungen und eine feste Fehlerart. Der Text selbst geht weiter nur an den
Aufrufer zurueck, der ihn geschickt hat.
"""
from __future__ import annotations

import hashlib
import logging
import re
from typing import Optional

#: Reihenfolge zaehlt: die erste passende Art gilt.
_ARTEN = (
    ("anmeldung", re.compile(r"\b401\b|unauthori[sz]ed|not logged in|log ?in|credential|refresh token|"
                             r"invalid api key|oauth", re.I)),
    ("kontingent", re.compile(r"\b429\b|quota|rate.?limit|usage limit|credit|too many requests", re.I)),
    ("zeit", re.compile(r"time(d)? ?out|deadline", re.I)),
    ("netz", re.compile(r"econn|network|connection|dns|socket|tls|ssl", re.I)),
    ("fehlt", re.compile(r"not found|no such file|command not found|permission denied|cannot execute", re.I)),
    ("modell", re.compile(r"\bmodel\b|modell", re.I)),
)


def fehlerart(text: Optional[str]) -> str:
    """Feste Art einer Meldung, nie ihr Wortlaut."""
    if not text:
        return "leer"
    for art, muster in _ARTEN:
        if muster.search(text):
            return art
    return "sonst"


def beschreiben(text: Optional[str]) -> str:
    """`laenge=… abdruck=… art=…` fuer das Journal. Der Abdruck (8 Zeichen sha256) erkennt gleiche
    Meldungen wieder, laesst sich bei Freitext aber nicht zurueckrechnen."""
    if not text:
        return "laenge=0 art=leer"
    roh = text if isinstance(text, str) else str(text)
    abdruck = hashlib.sha256(roh.encode("utf-8", "replace")).hexdigest()[:8]
    return f"laenge={len(roh)} abdruck={abdruck} art={fehlerart(roh)}"


def _kette(e: BaseException) -> list:
    """Von aussen nach innen: Gruppen mit genau einem Fehler werden ausgepackt (ReviewCodex 35212: Starlette 0.27
    reicht eine Ausnahme aus der Route als ExceptionGroup weiter, sonst staende nur die Gruppe im Journal)."""
    glieder = [e]
    while isinstance(glieder[-1], BaseExceptionGroup) and len(glieder[-1].exceptions) == 1:
        glieder.append(glieder[-1].exceptions[0])
    return glieder


def ausnahme(e: BaseException) -> str:
    """Eine Ausnahme fuers Journal: Typ und `beschreiben` ihres Texts. Der Text einer Ausnahme kann Antwort
    oder Prompt tragen (ReviewCodex 35125: pydantic nennt den Wert in `input_value`). Eine Gruppe mit genau
    einem Fehler zeigt den inneren; bei mehreren steht ihre Zahl dabei."""
    innen = _kette(e)[-1]
    gruppe = f" in={type(e).__name__}" if innen is not e else ""
    if isinstance(innen, BaseExceptionGroup):
        gruppe += f" fehler={len(innen.exceptions)}"
    return f"typ={type(innen).__name__}{gruppe} {beschreiben(str(innen))}"


def stapel(e: BaseException) -> str:
    """Nur die Aufrufstellen (Datei, Zeile, Quelltext), ohne die Schlusszeile mit dem Text der Ausnahme;
    bei ausgepackten Gruppen aussen zuerst, dann jeder innere Fehler."""
    import traceback
    return "\n".join("".join(traceback.format_tb(g.__traceback__)).rstrip() for g in _kette(e)).strip()


#: Statuswoerter, die agy und grok in ihrem JSON liefern (ReviewCodex 35205: nur bekannte Werte, sonst `?`).
BEKANNTE_STATUS = frozenset({"success", "error", "failed", "failure", "cancelled", "canceled", "timeout",
                             "timed_out", "aborted"})


def status_wort(wert) -> str:
    """Ein bekanntes Statuswort einer CLI (`ERROR`, `failed`) unveraendert, alles andere nur als `?`."""
    s = str(wert or "")
    return s if s.lower() in BEKANNTE_STATUS else "?"


_MARKE = "_ohne_inhalt_filter"


class AusnahmeOhneText(logging.Filter):
    """Haengt eine Zeile eine Ausnahme an (`exc_info`), steht danach nur `ausnahme` und `stapel` im Journal.

    Anlass ReviewCodex 35205: Starlette reicht eine unbehandelte Ausnahme nach der 500-Antwort weiter, uvicorn
    schreibt sie mit `exc_info` an `uvicorn.error`, also samt ihrem Text. Der Filter sitzt an den Handlern
    (wie privat_journal.PrivatFilter), wirkt also auch fuer Logger, die erst spaeter entstehen."""

    def filter(self, record: logging.LogRecord) -> bool:
        info = record.exc_info
        if info and info is not True and len(info) > 1 and isinstance(info[1], BaseException):
            try:
                kopf = record.getMessage()
            except Exception:  # Format passt nicht zu den Argumenten: dann nur die Vorlage
                kopf = str(record.msg)
            e = info[1]
            record.msg = f"{kopf} | {ausnahme(e)}\n{stapel(e)}"
            record.args = None
            record.exc_info = None
            record.exc_text = None
        elif record.exc_text:
            # Schon von einem anderen Handler formatiert: der Text darin bleibt draussen.
            record.exc_text = None
        return True


def installieren(*logger_namen: str) -> int:
    """Haengt den Filter an alle Handler der Wurzel und der genannten Logger, je Handler einmal."""
    n = 0
    for name in ("",) + tuple(logger_namen):
        for h in logging.getLogger(name).handlers:
            if not getattr(h, _MARKE, False):
                h.addFilter(AusnahmeOhneText())
                setattr(h, _MARKE, True)
                n += 1
    return n
