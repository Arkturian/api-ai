"""#4580: PDF im Bildweg von /ai/gemini wird in Seitenbilder zerlegt (pdftoppm).
Belege von P3 (Kassenbons, Rechnungen) kommen oft als PDF; agy liest nur Bilder."""
import os

import pytest
from fastapi import HTTPException
from PyPDF2 import PdfWriter

import main  # noqa: F401
from ai.services import pdf_seiten
from tests.test_gemini_carbon_vision import _direkt, fang  # noqa: F401  (Fixture)


def _pdf(pfad, seiten=2):
    w = PdfWriter()
    for _ in range(seiten):
        w.add_blank_page(width=200, height=300)
    with open(pfad, "wb") as f:
        w.write(f)
    return str(pfad)


def test_zerlegen_liefert_eine_png_je_seite(tmp_path):
    seiten = pdf_seiten.zerlegen(_pdf(tmp_path / "beleg.pdf", 3))
    assert len(seiten) == 3
    assert all(s.endswith(".png") and os.path.getsize(s) > 0 for s in seiten)
    assert [int(s.rsplit("-", 1)[1].split(".")[0]) for s in seiten] == [1, 2, 3]


def test_zu_viele_seiten_ohne_rendern(tmp_path, monkeypatch):
    monkeypatch.setenv("VISION_PDF_MAX_SEITEN", "2")
    with pytest.raises(pdf_seiten.PdfFehler) as e:
        pdf_seiten.zerlegen(_pdf(tmp_path / "lang.pdf", 3))
    assert e.value.code == "pdf_zu_viele_seiten" and e.value.extra == {"seiten": 3, "grenze": 2}
    assert not list(tmp_path.glob("aipdf_*"))


def test_kaputte_pdf_unlesbar(tmp_path):
    p = tmp_path / "kaputt.pdf"
    p.write_bytes(b"%PDF-1.4 kein pdf")
    with pytest.raises(pdf_seiten.PdfFehler) as e:
        pdf_seiten.zerlegen(str(p))
    assert e.value.code == "pdf_unlesbar"


def test_ohne_werkzeug_503(tmp_path, monkeypatch):
    monkeypatch.setattr(pdf_seiten.shutil, "which", lambda _n: None)
    with pytest.raises(pdf_seiten.PdfFehler) as e:
        pdf_seiten.zerlegen(_pdf(tmp_path / "b.pdf"))
    assert e.value.code == "pdf_werkzeug_fehlt" and e.value.status == 503
    assert pdf_seiten.zustand() == {"faehig": False, "grund": "pdftoppm_fehlt"}


def test_lokale_pdf_geht_als_seiten_an_agy_und_wird_geloescht(fang, monkeypatch, tmp_path):  # noqa: F811
    wurzel = tmp_path / "disk"
    wurzel.mkdir()
    pdf = _pdf(wurzel / "rechnung.pdf", 2)
    monkeypatch.setenv("VISION_LOKALE_WURZELN", str(wurzel))
    with pytest.raises(HTTPException):
        _direkt([pdf])  # Fang liefert returncode 1
    assert len(fang.dateien_waehrend) == 2
    assert all(d.endswith(".png") for d in fang.dateien_waehrend)
    assert fang.existierten == [True, True]
    assert not any(os.path.exists(d) for d in fang.dateien_waehrend)
    assert pdf not in fang.eingabe and os.path.exists(pdf)   # Original bleibt, nur gelesen
    assert not list((tmp_path / "home").rglob("*.pdf"))


def test_storage_pdf_wird_zerlegt_adresse_nicht_im_prompt(fang, monkeypatch, tmp_path):  # noqa: F811
    from ai.routes import text_ai_routes as t
    adresse = "https://api-storage.arkturian.com/storage/media/77?exp=1&kid=k1&sig=abc"
    ablage = tmp_path / "geladen"
    ablage.mkdir()
    geladen = _pdf(ablage / "aiimg_x.pdf", 2)
    monkeypatch.setattr(t, "_download_storage_images", lambda _p: [(adresse, geladen)])
    with pytest.raises(HTTPException):
        _direkt([adresse])
    assert len(fang.dateien_waehrend) == 2
    assert adresse not in fang.eingabe and "sig=" not in fang.eingabe
    assert not os.path.exists(geladen)


def test_zu_lange_pdf_422_ohne_agy(fang, monkeypatch, tmp_path):  # noqa: F811
    wurzel = tmp_path / "disk"
    wurzel.mkdir()
    monkeypatch.setenv("VISION_LOKALE_WURZELN", str(wurzel))
    monkeypatch.setenv("VISION_PDF_MAX_SEITEN", "1")
    with pytest.raises(HTTPException) as e:
        _direkt([_pdf(wurzel / "lang.pdf", 2)])
    assert e.value.status_code == 422 and e.value.detail["error"] == "pdf_zu_viele_seiten"
    assert fang.cmd is None
    assert not list((tmp_path / "home").rglob("ailoc_*"))


def test_health_meldet_pdf(fang):  # noqa: F811
    from fastapi.testclient import TestClient
    r = TestClient(main.app).get("/health")
    assert r.json()["pdf"]["faehig"] is True
