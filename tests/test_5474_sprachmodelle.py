"""#5474: OpenAI schaltet tts-1, tts-1-hd und gpt-4o-mini-tts am 06.01.2027 ab.

Der Nachfolger gpt-realtime-2.1-mini spricht nur ueber die Realtime-Verbindung.
Geprueft am REST-Pfad (/ai/tts/sprechen, /ai/generate_speech) und an der
WebSocket-Sitzung, OpenAI als Attrappe, ohne Zugangsdaten.
"""
import asyncio
import base64
import json
import shutil
import types

import pytest
from fastapi.testclient import TestClient

import main
from ai.routes import tts_sprechen_routes as tr
from ai.services import realtime_vorlesen as rv
from ai.services import sprachmodelle as sm
from ai.services import tts_service as tts
from ai.services import tts_sprechen as ts
from ai.services.openai_cost_tracker import openai_cost_tracker as T

TEXT = "Guten Morgen. Kannst du mir sagen, wie spaet es ist? Danke."
# Gemessen am 08.12. mit 3551 Zeichen.
USAGE = {"input_tokens": 913, "output_tokens": 5468,
         "input_token_details": {"text_tokens": 913, "audio_tokens": 0, "cached_tokens": 0},
         "output_token_details": {"text_tokens": 1066, "audio_tokens": 4402}}


@pytest.fixture
def topf(monkeypatch, tmp_path):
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
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-nicht-echt")
    return tmp_path


class FalscheWS:
    """Realtime-Gegenstelle: merkt sich, was gesendet wurde, und antwortet mit `antworten`."""

    def __init__(self, antworten=None, transkript=None, fehler_beim_oeffnen=None, haengt=False):
        self.gesendet, self.url, self.schluessel = [], None, None
        self._antworten = antworten
        self._transkript = transkript
        self._fehler = fehler_beim_oeffnen
        self._haengt = haengt

    def __call__(self, url, schluessel):
        self.url, self.schluessel = url, schluessel
        return self

    async def __aenter__(self):
        if self._fehler:
            raise self._fehler
        return self

    async def __aexit__(self, *a):
        return False

    async def send(self, nachricht):
        self.gesendet.append(json.loads(nachricht))

    async def recv(self):
        if self._haengt:
            await asyncio.sleep(10)
        if self._antworten is None:
            text = self.gesendet[1]["item"]["content"][0]["text"]
            self._antworten = [
                {"type": "response.output_audio.delta", "delta": base64.b64encode(b"\x01\x00" * 10).decode()},
                {"type": "response.output_audio.delta", "delta": base64.b64encode(b"\x02\x00" * 5).decode()},
                {"type": "response.output_audio_transcript.done",
                 "transcript": text if self._transkript is None else self._transkript},
                {"type": "response.done", "response": {"status": "completed", "usage": USAGE}},
            ]
        return json.dumps(self._antworten.pop(0))


async def _mp3_attrappe(pcm, format="mp3", tempo=None):
    return b"ID3" + format.encode() + pcm[:4]


@pytest.fixture
def ws(monkeypatch, topf):
    w = FalscheWS()
    monkeypatch.setattr(tr, "_sprecher", ts.Sprecher(vorleser=rv.RealtimeVorleser(verbinden=w),
                                                     kodierer=_mp3_attrappe))
    return w


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("API_ACCESS_KEY", raising=False)
    return TestClient(main.app, raise_server_exceptions=False)


def _rumpf(**kw):
    r = {"text": TEXT, "voice": "marin", "confirm_api_billing": True}
    r.update(kw)
    return {k: v for k, v in r.items() if v is not None}


# ── /ai/tts/sprechen ─────────────────────────────────────────────────────────

def test_ohne_modell_spricht_die_vorgabe(client, ws, topf):
    r = client.post("/ai/tts/sprechen", json=_rumpf())
    assert r.status_code == 200, r.text
    assert r.content.startswith(b"ID3mp3")
    assert r.headers["X-Sprachmodell"] == "gpt-realtime-2.1-mini"
    assert "X-Weitergeleitet-Von" not in r.headers
    assert ws.url == "wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1-mini"
    sitzung = ws.gesendet[0]["session"]
    assert sitzung["output_modalities"] == ["audio"]
    assert sitzung["audio"]["output"] == {"format": {"type": "audio/pcm", "rate": 24000}, "voice": "marin"}
    assert "woertlich" in sitzung["instructions"].lower() or "wort fuer wort" in sitzung["instructions"].lower()
    assert ws.gesendet[1]["item"]["content"] == [{"type": "input_text", "text": TEXT}]
    assert ws.gesendet[2] == {"type": "response.create"}
    assert float(r.headers["X-Kosten-USD"]) == pytest.approx(sm.kosten_usd(sm.VORGABE, USAGE), abs=1e-6)


@pytest.mark.parametrize("alt", ["tts-1", "tts-1-hd", "gpt-4o-mini-tts", "gpt-4o-mini-tts-2025-12-15"])
def test_alte_namen_werden_weitergeleitet(client, ws, alt):
    r = client.post("/ai/tts/sprechen", json=_rumpf(model=alt))
    assert r.status_code == 200, r.text
    assert r.headers["X-Sprachmodell"] == "gpt-realtime-2.1-mini"
    assert r.headers["X-Weitergeleitet-Von"] == alt
    assert ws.url.endswith("model=gpt-realtime-2.1-mini")


@pytest.mark.parametrize("alt,neu", [("nova", "marin"), ("onyx", "cedar"), ("fable", "ballad")])
def test_alte_stimmen_werden_ersetzt(client, ws, alt, neu):
    r = client.post("/ai/tts/sprechen", json=_rumpf(model="tts-1", voice=alt))
    assert r.status_code == 200, r.text
    assert r.headers["X-Stimme"] == neu and r.headers["X-Stimme-Ersetzt"] == alt
    assert ws.gesendet[0]["session"]["audio"]["output"]["voice"] == neu


def test_speed_und_stil_fuer_alle(client, ws):
    r = client.post("/ai/tts/sprechen", json=_rumpf(model="tts-1", speed=1.2, instructions="ruhig, freundlich"))
    assert r.status_code == 200, r.text
    s = ws.gesendet[0]["session"]
    assert s["audio"]["output"]["speed"] == 1.2
    assert s["instructions"].endswith("Sprechstil: ruhig, freundlich")


def test_bucht_nach_token(client, ws, topf):
    client.post("/ai/tts/sprechen", json=_rumpf())
    zeilen = []
    for p in sorted((topf / "kostenbuch").glob("*.jsonl")):
        zeilen += [json.loads(z) for z in p.read_text().splitlines() if z.strip()]
    b = [z for z in zeilen if z.get("anbieter") == "openai_tts"]
    assert len(b) == 1
    assert b[0]["modell"] == "gpt-realtime-2.1-mini" and b[0]["genauigkeit"] == "gezaehlt"
    assert b[0]["usd"] == pytest.approx(0.09109, abs=1e-4)
    assert T._usage_data["total_cost_usd"] == pytest.approx(0.09109, abs=1e-4)


@pytest.mark.parametrize("aenderung", [{"model": "tts-2"}, {"model": "gpt-realtime-2.1"},
                                       {"voice": "zzz"}, {"speed": 2.0}])
def test_422_vor_dem_anbieter(client, ws, aenderung):
    r = client.post("/ai/tts/sprechen", json=_rumpf(**aenderung))
    assert r.status_code == 422, r.text
    assert ws.gesendet == []


def test_stand(client, topf):
    r = client.get("/ai/tts/sprechen/stand")
    assert r.status_code == 200
    d = r.json()
    assert d["vorgabe"] == "gpt-realtime-2.1-mini" and "tts-1" in d["abgeloest"]
    assert d["stimmen_ersatz"]["nova"] == "marin"


# ── Fehler der Sitzung ───────────────────────────────────────────────────────

def _mit(monkeypatch, w):
    monkeypatch.setattr(tr, "_sprecher", ts.Sprecher(vorleser=rv.RealtimeVorleser(verbinden=w, zeitgrenze_s=0.2),
                                                     kodierer=_mp3_attrappe))


def test_abweichung_liefert_kein_audio(client, topf, monkeypatch):
    _mit(monkeypatch, FalscheWS(transkript="Es ist jetzt halb drei. Gern geschehen!"))
    r = client.post("/ai/tts/sprechen", json=_rumpf())
    assert r.status_code == 502 and r.json()["detail"]["error"] == "vorlesen_abweichung"


def test_fehlerereignis_ohne_anbietertext(client, topf, monkeypatch, caplog):
    _mit(monkeypatch, FalscheWS(antworten=[{"type": "error", "error": {
        "code": "invalid_api_key", "message": "Incorrect API key provided: sk-not-c****"}}]))
    r = client.post("/ai/tts/sprechen", json=_rumpf())
    assert r.status_code == 502
    d = r.json()["detail"]
    assert d["error"] == "provider_error" and d["upstream_code"] == "invalid_api_key"
    assert "sk-" not in r.text and "sk-not-c" not in caplog.text


def test_verbindung_abgelehnt(client, topf, monkeypatch):
    abgelehnt = Exception("server rejected WebSocket connection: HTTP 401")
    abgelehnt.response = types.SimpleNamespace(status_code=401)
    _mit(monkeypatch, FalscheWS(fehler_beim_oeffnen=abgelehnt))
    r = client.post("/ai/tts/sprechen", json=_rumpf())
    assert r.status_code == 502 and r.json()["detail"]["upstream_status"] == 401


def test_zeitgrenze(client, topf, monkeypatch):
    _mit(monkeypatch, FalscheWS(haengt=True))
    r = client.post("/ai/tts/sprechen", json=_rumpf())
    assert r.status_code == 504 and r.json()["detail"]["error"] == "provider_timeout"


def test_abgebrochene_antwort(client, topf, monkeypatch):
    _mit(monkeypatch, FalscheWS(antworten=[{"type": "response.done", "response": {"status": "incomplete"}}]))
    r = client.post("/ai/tts/sprechen", json=_rumpf())
    assert r.status_code == 502 and r.json()["detail"]["upstream_code"] == "response_incomplete"


def test_keine_buchung_ohne_audio(client, topf, monkeypatch):
    _mit(monkeypatch, FalscheWS(transkript="ganz etwas anderes"))
    client.post("/ai/tts/sprechen", json=_rumpf())
    assert not list((topf / "kostenbuch").glob("*.jsonl")) or all(
        "openai_tts" not in p.read_text() for p in (topf / "kostenbuch").glob("*.jsonl"))


# ── /ai/generate_speech (Hoerspiel) ──────────────────────────────────────────

def test_generate_speech_in_stuecken(topf, monkeypatch):
    w = FalscheWS()
    gesehen = []

    async def kodieren(pcm, format="mp3", tempo=None):
        gesehen.append((len(pcm), format, tempo))
        return b"ogg"

    class _V(rv.RealtimeVorleser):
        async def vorlesen(self, text, modell, stimme, speed=None, stil=None):
            gesehen.append((len(text), modell, stimme, speed))
            return rv.Ergebnis(b"\x00\x00" * 3, text, USAGE)

    monkeypatch.setattr(rv, "kodieren", kodieren)
    satz = "Ein Satz mit etwas Inhalt. "
    out = asyncio.run(tts.generate_openai_tts(satz * 300, tts.OpenAITTSConfig(
        model="tts-1-hd", voice="onyx", speed=2.0, output_format="opus"), vorleser=_V(verbinden=w)))
    assert out == b"ogg"
    stuecke = [g for g in gesehen if len(g) == 4]
    assert len(stuecke) == 3 and all(g[1:] == ("gpt-realtime-2.1-mini", "cedar", None) for g in stuecke)
    assert gesehen[-1] == (18, "opus", 2.0)          # 3 Stuecke je 6 Bytes PCM, Tempo nachtraeglich
    assert T._usage_data["total_cost_usd"] == pytest.approx(3 * sm.kosten_usd(sm.VORGABE, USAGE))


def test_generate_speech_modellgeschwindigkeit(topf, monkeypatch):
    gesehen = []

    async def kodieren(pcm, format="mp3", tempo=None):
        gesehen.append(tempo)
        return b"mp3"

    class _V(rv.RealtimeVorleser):
        async def vorlesen(self, text, modell, stimme, speed=None, stil=None):
            gesehen.append(speed)
            return rv.Ergebnis(b"\x00\x00", text, USAGE)

    monkeypatch.setattr(rv, "kodieren", kodieren)
    asyncio.run(tts.generate_openai_tts("Hallo Welt", tts.OpenAITTSConfig(speed=1.3), vorleser=_V()))
    assert gesehen == [1.3, None]


def test_generate_speech_ueber_rest(topf, monkeypatch, client):
    class _V(rv.RealtimeVorleser):
        async def vorlesen(self, text, modell, stimme, speed=None, stil=None):
            return rv.Ergebnis(b"\x00\x00", text, USAGE)

    async def kodieren(pcm, format="mp3", tempo=None):
        return b"ID3-echt"

    monkeypatch.setattr(rv, "RealtimeVorleser", _V)
    monkeypatch.setattr(rv, "kodieren", kodieren)
    from ai.services import speech_service as ss
    abgelegt = []

    async def _ablage(*a, **k):
        abgelegt.append(k.get("data") or (a[0] if a else None))
        return types.SimpleNamespace(id=1, file_url="https://example.invalid/1.mp3", object_key="k",
                                     original_filename=k.get("original_filename"), mime_type="audio/mpeg",
                                     file_size=8, context="tts-generation", is_public=False,
                                     collection_id=None)
    monkeypatch.setattr(ss, "save_file_and_record", _ablage)
    r = client.post("/ai/generate_speech", json={
        "id": "t5474", "timestamp": "2026-12-08T00:00:00Z",
        "content": {"text": "Hallo Welt", "voice": "nova"},
        "config": {"provider": "openai", "output_format": "mp3"}})
    assert r.status_code < 500, r.text
    assert abgelegt == [b"ID3-echt"]


# ── Bausteine ────────────────────────────────────────────────────────────────

def test_kosten_aus_messung():
    # 08.12.: 913 Text ein, 1066 Text aus, 4402 Audio aus -> ~0,091 $ fuer 3551 Zeichen
    assert sm.kosten_usd(sm.VORGABE, USAGE) == pytest.approx(
        (913 * 0.60 + 1066 * 2.40 + 4402 * 20.0) / 1e6)


def test_aehnlichkeit():
    assert rv.aehnlichkeit("Hallo, Welt!", "Hallo Welt.") == 1.0
    assert rv.aehnlichkeit(TEXT, "Es ist halb drei.") < rv.MIN_AEHNLICHKEIT


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg fehlt")
@pytest.mark.parametrize("fmt", ["mp3", "opus", "aac", "flac"])
def test_kodieren_echt(fmt):
    pcm = b"\x00\x00" * 24000
    out = asyncio.run(rv.kodieren(pcm, fmt, tempo=2.5))
    assert len(out) > 50
    if fmt == "mp3":
        assert out[:3] == b"ID3" or out[0] == 0xFF
