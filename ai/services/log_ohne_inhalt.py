"""#7223: Was eine CLI ausgibt, kommt nicht ins Journal.

stdout und stderr von claude, codex, agy und grok koennen Teile von Prompt oder Antwort tragen, also
Gespraechsdaten (#7176: Mitschnitte von Besprechungen). Ins Journal gehen nur Laenge, ein kurzer Abdruck
zum Wiedererkennen gleicher Meldungen und eine feste Fehlerart. Der Text selbst geht weiter nur an den
Aufrufer zurueck, der ihn geschickt hat.
"""
from __future__ import annotations

import hashlib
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


def ausnahme(e: BaseException) -> str:
    """Eine Ausnahme fuers Journal: Typ und `beschreiben` ihres Texts. Der Text einer Ausnahme kann Antwort
    oder Prompt tragen (ReviewCodex 35125: pydantic nennt den Wert in `input_value`)."""
    return f"typ={type(e).__name__} {beschreiben(str(e))}"


def stapel(e: BaseException) -> str:
    """Nur die Aufrufstellen (Datei, Zeile, Quelltext), ohne die Schlusszeile mit dem Text der Ausnahme."""
    import traceback
    return "".join(traceback.format_tb(e.__traceback__)).rstrip()


def status_wort(wert) -> str:
    """Ein Statuswort einer CLI (`ERROR`, `failed`) unveraendert, alles andere nur als `?`."""
    s = str(wert or "")
    return s if re.fullmatch(r"[A-Za-z_]{1,20}", s) else "?"
