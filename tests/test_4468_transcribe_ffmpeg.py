"""#4468: Ohne ffprobe/ffmpeg meldet /health die Transkription als nicht
faehig, und /ai/transcribe lehnt mit 503 ab, statt die Datei als geratenes
`.mp3` an OpenAI zu reichen (neoit, 30.11.: 400 `format` vom Anbieter).

Der PATH zeigt auf einen leeren bzw. einen Ordner mit Attrappen. Am alten
Stand fehlt `transcribe` in /health, und die Anfrage geht an den Anbieter.
"""
import os
import stat
import types

import pytest
from fastapi.testclient import TestClient

import main
from ai.routes import audio_ai_routes as ar


def _attrappen(ordner, namen):
    for n in namen:
        p = ordner / n
        p.write_text("#!/bin/sh\nexit 0\n")
        p.chmod(p.stat().st_mode | stat.S_IXUSR)


@pytest.fixture
def ohne_werkzeuge(tmp_path, monkeypatch):
    leer = tmp_path / "leer"
    leer.mkdir()
    monkeypatch.setenv("PATH", str(leer))
    return leer


@pytest.fixture
def mit_werkzeugen(tmp_path, monkeypatch):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    _attrappen(bin_, ["ffprobe", "ffmpeg"])
    monkeypatch.setenv("PATH", str(bin_))
    return bin_


@pytest.fixture
def anbieter(monkeypatch):
    """OpenAI ersetzt; zaehlt, ob der Anbieter gerufen wurde."""
    aufrufe = []

    class _Tr:
        async def create(self, **kw):
            aufrufe.append(kw)
            return types.SimpleNamespace(text="hallo", language="german", duration=6.0)

    class _Client:
        def __init__(self, **kw):
            self.audio = types.SimpleNamespace(transcriptions=_Tr())

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("API_ACCESS_KEY", raising=False)
    monkeypatch.delenv("TRANSCRIBE_BILLING_TOR", raising=False)
    monkeypatch.setattr(ar, "AsyncOpenAI", _Client)
    monkeypatch.setattr(ar, "_audio_duration_seconds", lambda data: 6.0)
    return aufrufe


def _post(client):
    return client.post("/ai/transcribe", data={"confirm_api_billing": "true"},
                       files={"file": ("diktat.m4a", b"nicht-leer", "application/octet-stream")})


def test_health_ohne_ffmpeg_nicht_faehig(ohne_werkzeuge, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    d = main.health_check()
    assert d["status"] == "healthy"
    assert d["transcribe"] == {"faehig": False, "grund": "ffmpeg_fehlt",
                               "fehlt": ["ffprobe", "ffmpeg"]}


def test_health_nur_ffmpeg_fehlt(tmp_path, monkeypatch):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    _attrappen(bin_, ["ffprobe"])
    monkeypatch.setenv("PATH", str(bin_))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    t = main.health_check()["transcribe"]
    assert t["faehig"] is False and t["fehlt"] == ["ffmpeg"]


def test_health_mit_werkzeugen_und_anbieter_faehig(mit_werkzeugen, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert main.health_check()["transcribe"] == {"faehig": True, "grund": None, "fehlt": []}


def test_health_ohne_anbieter_nicht_faehig(mit_werkzeugen, monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_ULTRA_KEY_FILE", str(tmp_path / "fehlt.env"))
    t = main.health_check()["transcribe"]
    assert t == {"faehig": False, "grund": "anbieter_fehlt", "fehlt": []}


def test_health_bleibt_gesund_wenn_pruefung_scheitert(monkeypatch):
    from ai.services import transkription_bereit as tb

    def kaputt():
        raise RuntimeError("x")
    monkeypatch.setattr(tb, "zustand", kaputt)
    d = main.health_check()
    assert d["status"] == "healthy"
    assert d["transcribe"]["faehig"] is False and d["transcribe"]["grund"] == "nicht_pruefbar"


def test_transcribe_ohne_ffmpeg_503_ohne_anbieter(ohne_werkzeuge, anbieter):
    r = _post(TestClient(main.app, raise_server_exceptions=False))
    assert r.status_code == 503, r.text
    d = r.json()["detail"]
    assert d["error"] == "transcribe_nicht_bereit" and d["grund"] == "ffmpeg_fehlt"
    assert d["fehlt"] == ["ffprobe", "ffmpeg"]
    assert anbieter == []


def test_transcribe_mit_werkzeugen_geht_weiter(mit_werkzeugen, anbieter, monkeypatch):
    monkeypatch.setattr(ar, "_normalize_audio_for_openai", lambda data, base: (data, ".m4a"))
    r = _post(TestClient(main.app, raise_server_exceptions=False))
    assert r.status_code == 200, r.text
    assert len(anbieter) == 1
