"""Sprache ueber den OpenAI-Schluessel im Monatstopf OPENAI_MONTHLY_BUDGET_EUR (neoit, 29.11.).

Vorher deckelte der Topf nur Bilder: STT buchte nur ins Kostenbuch, OpenAI-TTS gar nicht,
und keine der beiden Wege fragte den Topf. Jetzt: voller Topf -> 429 vor dem Anbieter,
und jede Minute bzw. jedes Zeichen zaehlt in denselben Topf wie die Bilder.
"""
import asyncio
import json
import types

import pytest
from fastapi.testclient import TestClient

import main
from ai.routes import audio_ai_routes as ar
from ai.services import openai_sprache as osp
from ai.services import tts_service as tts
from ai.services.openai_cost_tracker import openai_cost_tracker as T


@pytest.fixture
def topf(monkeypatch, tmp_path):
    """Frischer lokaler Topf mit 1 EUR Grenze, eigene Ablage, kein Master."""
    monkeypatch.setattr(T, "data_dir", tmp_path / "openai")
    monkeypatch.setattr(T, "master_url", "")
    monkeypatch.setattr(T, "shared_secret", "")
    monkeypatch.setattr(T, "monthly_budget_eur", 1.0)
    monkeypatch.setattr(T, "block_on_budget_exceeded", True)
    monkeypatch.setattr(T, "_send_telegram_alert", lambda *a, **k: None)
    monkeypatch.setattr(T, "_usage_data", {})
    T._reset_monthly_data()
    monkeypatch.setenv("KOSTENBUCH_DIR", str(tmp_path / "kostenbuch"))
    monkeypatch.setenv("AUFRUFER_LOG_DIR", str(tmp_path / "aufrufer"))
    return tmp_path


def _fuellen(eur=2.0):
    T._usage_data["total_cost_eur"] = eur
    T._save_data()


def _buchungen(tmp_path):
    zeilen = []
    for p in sorted((tmp_path / "kostenbuch").glob("*.jsonl")):
        zeilen += [json.loads(z) for z in p.read_text().splitlines() if z.strip()]
    return zeilen


# ── Tor und Buchung ─────────────────────────────────────────────────────────

def test_tor_offen_unter_der_grenze(topf):
    osp.tor()


def test_tor_429_bei_vollem_topf(topf):
    _fuellen()
    with pytest.raises(Exception) as e:
        osp.tor()
    assert e.value.status_code == 429
    assert e.value.detail["error"] == "openai_monatsgrenze"
    assert e.value.detail["topf"] == "OPENAI_MONTHLY_BUDGET_EUR"
    assert e.value.detail["grenze_eur"] == 1.0


def test_tor_faellt_zu_wenn_topf_nicht_lesbar(topf, monkeypatch):
    def kaputt():
        raise RuntimeError("weg")
    monkeypatch.setattr(T, "should_block_request", kaputt)
    with pytest.raises(Exception) as e:
        osp.tor()
    assert e.value.status_code == 429


def test_stt_zaehlt_in_den_bildtopf(topf):
    T._usage_data["total_cost_eur"] = 0.5          # schon Bilder im Topf
    usd = osp.stt_buchen("whisper-1", 100.0)       # 100 min * 0,006 $
    assert usd == pytest.approx(0.6)
    assert T._usage_data["total_cost_eur"] == pytest.approx(0.5 + 0.6 / 1.05)
    assert T._usage_data["by_model"]["whisper-1"]["modality"] == "stt"
    z = [b for b in _buchungen(topf) if b.get("anbieter") == "openai_stt"]
    assert len(z) == 1


def test_stt_kippt_den_topf(topf):
    osp.stt_buchen("whisper-1", 200.0)             # 1,2 $ = 1,14 EUR > 1 EUR
    assert T.should_block_request()


def test_tts_bucht_zeichen(topf):
    usd = osp.tts_buchen("tts-1", 100_000)         # 15 $ je Mio. Zeichen
    assert usd == pytest.approx(1.5)
    assert T._usage_data["by_model"]["tts-1"]["modality"] == "tts"
    z = [b for b in _buchungen(topf) if b.get("anbieter") == "openai_tts"]
    assert len(z) == 1 and z[0].get("genauigkeit") == "gezaehlt"


# ── /ai/transcribe ──────────────────────────────────────────────────────────

@pytest.fixture
def whisper(monkeypatch):
    aufrufe = []

    class _Tr:
        async def create(self, **kw):
            aufrufe.append(kw)
            return types.SimpleNamespace(text="hallo", language="german", duration=60.0)

    class _Client:
        def __init__(self, **kw):
            self.audio = types.SimpleNamespace(transcriptions=_Tr())

    monkeypatch.delenv("API_ACCESS_KEY", raising=False)
    monkeypatch.delenv("TRANSCRIBE_BILLING_TOR", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(ar, "AsyncOpenAI", _Client)
    monkeypatch.setattr(ar, "_normalize_audio_for_openai", lambda data, base: (data, ".mp3"))
    monkeypatch.setattr(ar, "_audio_duration_seconds", lambda data: 60.0)
    return aufrufe


def _post(client):
    return client.post("/ai/transcribe", data={"confirm_api_billing": "true"},
                       files={"file": ("a.mp3", b"ID3-nicht-leer", "audio/mpeg")})


def test_transcribe_429_vor_dem_anbieter(topf, whisper):
    _fuellen()
    r = _post(TestClient(main.app, raise_server_exceptions=False))
    assert r.status_code == 429, r.text
    assert r.json()["detail"]["error"] == "openai_monatsgrenze"
    assert whisper == []


def test_transcribe_bucht_in_den_topf(topf, whisper):
    r = _post(TestClient(main.app, raise_server_exceptions=False))
    assert r.status_code == 200, r.text
    assert len(whisper) == 1
    assert T._usage_data["total_cost_eur"] == pytest.approx(0.006 / 1.05)


# ── OpenAI-TTS ──────────────────────────────────────────────────────────────

@pytest.fixture
def sprecher(monkeypatch):
    """Seit #5474 spricht der Realtime-Vorleser; Attrappe fuer ihn und fuer ffmpeg."""
    from ai.services import realtime_vorlesen as rv
    aufrufe = []

    class _V:
        def __init__(self, *a, **k):
            pass

        async def vorlesen(self, text, modell, stimme, speed=None, stil=None):
            aufrufe.append({"text": text, "modell": modell})
            return rv.Ergebnis(b"\x00\x00", text, {"output_tokens": 1000,
                                                   "output_token_details": {"audio_tokens": 1000}})

    async def _kodieren(pcm, format="mp3", tempo=None):
        return b"mp3"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(rv, "RealtimeVorleser", _V)
    monkeypatch.setattr(rv, "kodieren", _kodieren)
    return aufrufe


def test_tts_429_vor_dem_anbieter(topf, sprecher):
    _fuellen()
    with pytest.raises(Exception) as e:
        asyncio.run(tts.generate_openai_tts("Hallo Welt", tts.OpenAITTSConfig()))
    assert e.value.status_code == 429
    assert sprecher == []


def test_tts_bucht_in_den_topf(topf, sprecher):
    out = asyncio.run(tts.generate_openai_tts("x" * 1000, tts.OpenAITTSConfig(model="tts-1-hd")))
    assert out == b"mp3" and len(sprecher) == 1 and sprecher[0]["modell"] == "gpt-realtime-2.1-mini"
    assert T._usage_data["total_cost_usd"] == pytest.approx(1000 * 20.0 / 1_000_000)


def test_generate_speech_reicht_429_durch(topf, sprecher, monkeypatch):
    monkeypatch.delenv("API_ACCESS_KEY", raising=False)
    _fuellen()
    r = TestClient(main.app, raise_server_exceptions=False).post("/ai/generate_speech", json={
        "id": "t1", "timestamp": "2026-11-29T00:00:00Z",
        "content": {"text": "Hallo Welt", "voice": "nova"},
        "config": {"provider": "openai", "output_format": "mp3"}})
    assert r.status_code == 429, r.text
    assert sprecher == []


# ── Abschrift (Radio) ───────────────────────────────────────────────────────

def test_abschrift_429_vor_dem_job(topf, monkeypatch):
    monkeypatch.delenv("API_ACCESS_KEY", raising=False)
    from ai.routes import abschrift_routes as abr
    monkeypatch.setattr(abr, "_aufrufer", lambda *a, **k: "test")
    _fuellen()
    r = TestClient(main.app, raise_server_exceptions=False).post("/ai/audio/abschrift", json={
        "request_id": "abschrift-topf-test-0001", "quelle_storage_id": 1,
        "confirm_api_billing": True})
    assert r.status_code == 429, r.text
    assert r.json()["detail"]["error"] == "openai_monatsgrenze"
