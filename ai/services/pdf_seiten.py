"""PDF in Seitenbilder zerlegen, fuer den Bildweg von /ai/gemini (#4580).

agy liest Bilder, keine PDF-Dateien. Eine PDF (lokal oder aus dem Storage) wird
deshalb vor dem Aufruf in PNG-Seiten zerlegt. Die Seiten liegen im selben
Arbeitsverzeichnis wie die PDF und werden mit den uebrigen Bildern geloescht.

Werkzeug ist `pdftoppm` (poppler-utils), ein Systempaket wie ffmpeg. Fehlt es,
meldet /health `pdf.faehig: false` und der Aufruf 503 `pdf_werkzeug_fehlt`.
Gezaehlt wird vorher mit PyPDF2, damit eine zu lange PDF gar nicht erst gerendert wird.
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import uuid

MAX_SEITEN_ENV = "VISION_PDF_MAX_SEITEN"
MAX_SEITEN_VORGABE = 20
DPI_ENV = "VISION_PDF_DPI"
DPI_VORGABE = 150
ZEITGRENZE_S = 120


class PdfFehler(Exception):
    """Mit `code` und HTTP-`status` fuer die Route."""

    def __init__(self, code: str, status: int = 422, **extra):
        super().__init__(code)
        self.code = code
        self.status = status
        self.extra = extra


def max_seiten() -> int:
    try:
        n = int(os.getenv(MAX_SEITEN_ENV) or MAX_SEITEN_VORGABE)
    except ValueError:
        n = MAX_SEITEN_VORGABE
    return max(1, min(n, 200))


def _dpi() -> int:
    try:
        d = int(os.getenv(DPI_ENV) or DPI_VORGABE)
    except ValueError:
        d = DPI_VORGABE
    return max(50, min(d, 400))


def werkzeug() -> str | None:
    return shutil.which("pdftoppm")


def zustand() -> dict:
    """Fuer /health: kann diese Instanz PDF-Seiten lesen?"""
    if werkzeug():
        return {"faehig": True, "max_seiten": max_seiten()}
    return {"faehig": False, "grund": "pdftoppm_fehlt"}


def ist_pdf(pfad: str) -> bool:
    return os.path.splitext(pfad)[1].lower() == ".pdf"


def seitenzahl(pfad: str) -> int:
    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(pfad)
        if reader.is_encrypted:
            raise PdfFehler("pdf_verschluesselt")
        return len(reader.pages)
    except PdfFehler:
        raise
    except Exception:
        raise PdfFehler("pdf_unlesbar") from None


def zerlegen(pfad: str) -> list:
    """Seitenbilder (PNG) neben der PDF, in Seitenreihenfolge. Wirft PdfFehler."""
    exe = werkzeug()
    if not exe:
        raise PdfFehler("pdf_werkzeug_fehlt", status=503)
    n = seitenzahl(pfad)
    grenze = max_seiten()
    if n < 1:
        raise PdfFehler("pdf_unlesbar")
    if n > grenze:
        raise PdfFehler("pdf_zu_viele_seiten", seiten=n, grenze=grenze)
    praefix = os.path.join(os.path.dirname(pfad) or ".", "aipdf_" + uuid.uuid4().hex[:10])
    try:
        r = subprocess.run([exe, "-r", str(_dpi()), "-png", pfad, praefix],
                           capture_output=True, timeout=ZEITGRENZE_S)
    except subprocess.TimeoutExpired:
        _weg(glob.glob(praefix + "-*.png"))
        raise PdfFehler("pdf_unlesbar", grund="zeitgrenze") from None
    seiten = sorted(glob.glob(praefix + "-*.png"), key=lambda p: int(p.rsplit("-", 1)[1].split(".")[0]))
    if r.returncode != 0 or len(seiten) != n:
        _weg(seiten)
        raise PdfFehler("pdf_unlesbar")
    return seiten


def _weg(pfade) -> None:
    for p in pfade:
        try:
            os.remove(p)
        except OSError:
            pass
