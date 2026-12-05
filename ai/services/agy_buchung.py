"""#5143: Jeder agy-Versuch ins Kostenbuch, auch ein abgelehnter.

Alex, 05.12.2026: nachvollziehen, wer das Gemini-Kontingent verbraucht. Bis hierher buchte nur
der erfolgreiche Lauf (gemini_cli_cost_tracker); abgelehnte Laeufe und Abweisungen ohne
Google-Aufruf standen nur als Statuscode im Aufruferprotokoll, ohne Modell und Konto.

Eine Aufgabe: eine agy-Zeile mit `ergebnis` (und `vorab`) buchen. Wer bucht:
- `_gemini_einmal` (einziger Eingang eines agy-Laufs): ok, kontingent, fehler, zeitueberschreitung.
- Abweisungen VOR dem Lauf, `vorab=True`: tagesdeckel (/ai/claude ueber hydrogen, Kette),
  vermerkt (Gruppe als erschoepft vermerkt oder Weg gesperrt), untergrenze (#5044).
"""
from __future__ import annotations

import os
from typing import Optional

from ai.services import kostenbuch

#: Ergebnis eines gestarteten Laufs
LAUF = ("ok", "kontingent", "fehler", "zeitueberschreitung")
#: Abweisung ohne Google-Aufruf
VORAB = ("tagesdeckel", "vermerkt", "untergrenze")


def _konto() -> Optional[str]:
    """`login:<AGY_RUN_AS_USER>`, die Anmeldung, unter der agy fuer die api-ai laeuft. Die
    Google-Adresse dazu ordnet Login im Usage-Sammler zu (#4988 Teil 2, Login 8c4ee568): Die
    Adresse bleibt an einer Stelle, ein Kontowechsel braucht hier keine Aenderung."""
    user = (os.getenv("AGY_RUN_AS_USER") or "").strip()
    return f"login:{user}" if user else None


def lauf(modell: Optional[str], ergebnis: str, tokens_ein: int = 0, tokens_aus: int = 0,
         gegenwert_usd: float = 0.0) -> None:
    """Ein gestarteter agy-Lauf (Google wurde gefragt)."""
    kostenbuch.buchen(anbieter="agy", art="abo", modell=modell or "agy-vorgabe",
                      tokens_ein=tokens_ein, tokens_aus=tokens_aus, gegenwert_usd=gegenwert_usd,
                      ergebnis=ergebnis if ergebnis in LAUF else "fehler", konto=_konto())


def vorab(modell: Optional[str], grund: str) -> None:
    """Ein agy-Aufruf, den die api-ai abgewiesen hat, bevor Google gefragt wurde."""
    kostenbuch.buchen(anbieter="agy", art="abo", modell=modell or "agy-vorgabe",
                      ergebnis=grund if grund in VORAB else "vermerkt", vorab=True, konto=_konto())


def ergebnis_aus(e: BaseException) -> str:
    """Ergebnis eines gescheiterten Laufs aus seiner Ausnahme."""
    d = getattr(e, "detail", None)
    if isinstance(d, dict) and d.get("error") == "kontingent":
        return "kontingent"
    if getattr(e, "status_code", None) == 504:
        return "zeitueberschreitung"
    return "fehler"
