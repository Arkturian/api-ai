"""Kann diese Instanz transkribieren? (#4468)

Beide Wege von /ai/transcribe brauchen die Medienwerkzeuge:
- OpenAI: `ffprobe` liest Codec und Dauer, `ffmpeg` wandelt um, was OpenAI
  nicht annimmt. Ohne sie ging die Datei bisher als geratenes `.mp3` hinaus,
  und OpenAI antwortete 400 `format` (neoit, 30.11., #4447).
- Gemini: `ffprobe` liest die Dauer, ohne sie gibt es keine Vorabpruefung.

Ohne Dauer stimmen ausserdem die Tagesgrenze des Dienst-JWT und der
Monatstopf nicht. Darum wird nicht geraten, sondern klar abgelehnt.

Geprueft wird bei jedem Aufruf (shutil.which ist billig). Wer `ffmpeg`
nachinstalliert, braucht keinen Neustart.
"""

import shutil
from typing import Optional

from fastapi import HTTPException

WERKZEUGE = ("ffprobe", "ffmpeg")


def fehlende_werkzeuge() -> list:
    return [w for w in WERKZEUGE if shutil.which(w) is None]


def _anbieter_da() -> bool:
    from ai.provider_config import provider_configured
    if provider_configured("openai"):
        return True
    from ai.services import google_ultra as gu
    return bool(gu.schluessel()) and not gu.abgelaufen()


def zustand() -> dict:
    """Fuer /health: {"faehig", "grund", "fehlt"}. Die cloud-api leitet
    daraus ab, ob das Portal das Mikrofon zeigt."""
    fehlt = fehlende_werkzeuge()
    grund: Optional[str] = None
    if fehlt:
        grund = "ffmpeg_fehlt"
    elif not _anbieter_da():
        grund = "anbieter_fehlt"
    return {"faehig": grund is None, "grund": grund, "fehlt": fehlt}


def pruefen() -> None:
    """Vor jedem Abruf und Anbieteraufruf: 503 statt eines geratenen Formats."""
    fehlt = fehlende_werkzeuge()
    if fehlt:
        raise HTTPException(status_code=503, detail={
            "error": "transcribe_nicht_bereit",
            "grund": "ffmpeg_fehlt",
            "fehlt": fehlt,
            "hint": "Auf dieser Instanz fehlen " + ", ".join(fehlt) + ". Ohne sie "
                    "laesst sich weder das Format noch die Dauer der Aufnahme "
                    "pruefen. GET /health -> transcribe zeigt den Zustand.",
        })
