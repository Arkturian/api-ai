"""#4475: POST /ai/tts/sprechen liest mit dem OpenAI-Schluessel der api-ai vor.

Vorher gab es keinen Weg ohne Ablage: /ai/generate_speech legt Text und Audio im
Storage ab. Die cloud-api rief OpenAI darum direkt, auf neoit mit einem Platzhalter
(401). Geprueft am REST-Pfad, OpenAI als Attrappe, ohne Zugangsdaten.
"""
import json
import logging
import types

import pytest
from fastapi.testclient import TestClient

import main
from ai.routes import tts_sprechen_routes as tr
from ai.services import realtime_vorlesen as rv
from ai.services import tts_sprechen as ts
from ai.services.openai_cost_tracker import openai_cost_tracker as T

GEHEIMER_TEXT = "Vertraulicher Kundensatz 4711"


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
    return tmp_path


@pytest.fixture
def openai_attrappe(monkeypatch, topf):
    """Faengt jeden Vorlese-Aufruf (seit #5474 Realtime); `fehler` laesst ihn scheitern."""
    st = types.SimpleNamespace(aufrufe=[], fehler=None, audio=b"ID3-mp3-bytes")

    class _Vorleser:
        async def vorlesen(self, text, modell, stimme, speed=None, stil=None):
            st.aufrufe.append({"text": text, "modell": modell, "stimme": stimme, "speed": speed, "stil": stil})
            if st.fehler:
                raise st.fehler
            return rv.Ergebnis(b"\x00\x00", text, {"output_tokens": 10,
                                                   "output_token_details": {"audio_tokens": 10}})

    async def _kodieren(pcm, format="mp3", tempo=None):
        return st.audio

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-nicht-echt")
    monkeypatch.setattr(tr, "_sprecher", ts.Sprecher(vorleser=_Vorleser(), kodierer=_kodieren))
    return st


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("API_ACCESS_KEY", raising=False)
    return TestClient(main.app, raise_server_exceptions=False)


def _rumpf(**kw):
    r = {"text": GEHEIMER_TEXT, "model": "tts-1", "voice": "nova", "confirm_api_billing": True}
    r.update(kw)
    return {k: v for k, v in r.items() if v is not None}


def _buchungen(tmp_path):
    zeilen = []
    for p in sorted((tmp_path / "kostenbuch").glob("*.jsonl")):
        zeilen += [json.loads(z) for z in p.read_text().splitlines() if z.strip()]
    return zeilen


# ── Erfolg ───────────────────────────────────────────────────────────────────

def test_liefert_mp3_und_bucht(client, openai_attrappe, topf, caplog):
    caplog.set_level(logging.DEBUG)
    r = client.post("/ai/tts/sprechen", json=_rumpf(speed=1.2), headers={"X-Agent-Name": "cloud-api"})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "audio/mpeg"
    assert r.content == b"ID3-mp3-bytes"
    assert openai_attrappe.aufrufe == [{"text": GEHEIMER_TEXT, "modell": "gpt-realtime-2.1-mini",
                                        "stimme": "marin", "speed": 1.2, "stil": None}]
    b = [z for z in _buchungen(topf) if z.get("anbieter") == "openai_tts"]
    assert len(b) == 1 and b[0]["zeichen"] == len(GEHEIMER_TEXT) and b[0]["modell"] == "gpt-realtime-2.1-mini"
    assert T._usage_data.get("total_cost_eur", 0) > 0
    assert GEHEIMER_TEXT not in caplog.text


def test_mini_tts_mit_instructions(client, openai_attrappe):
    r = client.post("/ai/tts/sprechen", json=_rumpf(model="gpt-4o-mini-tts", voice="ballad",
                                                    instructions="ruhig, freundlich"))
    assert r.status_code == 200, r.text
    kw = openai_attrappe.aufrufe[0]
    assert kw["stil"] == "ruhig, freundlich" and kw["speed"] is None and kw["stimme"] == "ballad"


def test_nichts_im_storage(client, openai_attrappe, monkeypatch):
    from ai.clients import storage_client as sc

    def _verboten(*a, **k):
        raise AssertionError("Vorlesen darf nichts im Storage ablegen")

    for name in dir(sc):
        obj = getattr(sc, name)
        if callable(obj) and ("save" in name.lower() or "upload" in name.lower()):
            monkeypatch.setattr(sc, name, _verboten)
    assert client.post("/ai/tts/sprechen", json=_rumpf()).status_code == 200


# ── Vertrag (422) ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("aenderung", [
    {"unbekannt": 1},
    {"text": "   "},
    {"text": "x" * 4097},
    {"model": "tts-2"},
    {"voice": "zzz"},
    {"speed": 2.0},
    {"model": "gpt-4o-mini-tts", "voice": "nova", "instructions": "x" * 301},
])
def test_422_vor_dem_anbieter(client, openai_attrappe, aenderung):
    r = client.post("/ai/tts/sprechen", json=_rumpf(**aenderung))
    assert r.status_code == 422, (aenderung, r.text)
    assert openai_attrappe.aufrufe == []


# ── Tore ─────────────────────────────────────────────────────────────────────

def test_403_ohne_bestaetigung(client, openai_attrappe):
    r = client.post("/ai/tts/sprechen", json=_rumpf(confirm_api_billing=None))
    assert r.status_code == 403
    assert r.json()["detail"]["error"] == "api_billing_confirmation_required"
    assert openai_attrappe.aufrufe == []


def test_503_ohne_openai_schluessel(client, openai_attrappe, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    r = client.post("/ai/tts/sprechen", json=_rumpf())
    assert r.status_code == 503
    assert r.json()["detail"]["error"] == "provider_not_configured"
    assert openai_attrappe.aufrufe == []


def test_429_bei_vollem_topf(client, openai_attrappe):
    T._usage_data["total_cost_eur"] = 2.0
    T._save_data()
    r = client.post("/ai/tts/sprechen", json=_rumpf())
    assert r.status_code == 429
    assert r.json()["detail"]["error"] == "openai_monatsgrenze"
    assert openai_attrappe.aufrufe == []


def test_kundeninstanz_verlangt_instanzschluessel(client, openai_attrappe, monkeypatch):
    monkeypatch.setenv("API_ACCESS_KEY", "instanz-test")
    ohne = client.post("/ai/tts/sprechen", json=_rumpf())
    assert ohne.status_code == 401 and ohne.json()["detail"]["error"] == "api_key_required"
    falsch = client.post("/ai/tts/sprechen", json=_rumpf(), headers={"X-API-KEY": "falsch"})
    assert falsch.status_code == 401
    assert openai_attrappe.aufrufe == []
    mit = client.post("/ai/tts/sprechen", json=_rumpf(), headers={"X-API-KEY": "instanz-test"})
    assert mit.status_code == 200


# ── Anbieterfehler ───────────────────────────────────────────────────────────

def test_502_ohne_anbietertext(client, openai_attrappe, caplog):
    openai_attrappe.fehler = rv.VorleseFehler("anbieter", status=401)
    r = client.post("/ai/tts/sprechen", json=_rumpf())
    assert r.status_code == 502
    d = r.json()["detail"]
    assert d["error"] == "provider_error" and d["upstream_status"] == 401
    assert "sk-" not in r.text and "sk-not-c" not in caplog.text


def test_504_bei_zeitgrenze(client, openai_attrappe):
    openai_attrappe.fehler = rv.VorleseFehler("zeitgrenze")
    r = client.post("/ai/tts/sprechen", json=_rumpf())
    assert r.status_code == 504 and r.json()["detail"]["error"] == "provider_timeout"


# ── /health ──────────────────────────────────────────────────────────────────

def test_health_meldet_tts(client, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-nicht-echt")
    assert client.get("/health").json()["tts"] == {"faehig": True, "modelle": list(ts.MODELLE),
                                                   "vorgabe": "gpt-realtime-2.1-mini"}
    monkeypatch.delenv("OPENAI_API_KEY")
    assert client.get("/health").json()["tts"] == {"faehig": False, "grund": "openai_nicht_konfiguriert"}



def test_6929_vorlesen_mit_dienst_jwt_bucht_den_mandanten(client, openai_attrappe, topf, monkeypatch):
    """Dienst-JWT mit ai:tts:sprechen statt Schluessel, der Mandant kommt aus X-Kosten-Mandant."""
    from ai.services import dienst_jwt as dj
    monkeypatch.setenv("API_ACCESS_KEY", "instanz-schluessel")
    monkeypatch.setattr(dj, "entscheiden", lambda m, p, a: {"sub": "service:cloud-api", "recht": dj.recht_fuer(m, p)}
                        if a == "Bearer dienst" else None)
    from ai.services import jwt_pruefung
    monkeypatch.setattr(jwt_pruefung, "claims_oder_none",
                        lambda a: {"sub": "service:cloud-api", "type": "service", "tenant": "arkturian"}
                        if a == "Bearer dienst" else None)
    kopf = {"Authorization": "Bearer dienst", "X-Kosten-Mandant": "user-a1b2", "X-Dienst": "vorlesen"}
    r = client.post("/ai/tts/sprechen", json=_rumpf(), headers=kopf)
    assert r.status_code == 200, r.text
    z = [x for x in _buchungen(topf) if x["anbieter"] == "openai_tts"]
    assert [(x["tenant"], x["tenant_quelle"], x["dienst"]) for x in z] == [("user-a1b2", "kosten_kopf", "vorlesen")]
    assert client.post("/ai/tts/sprechen", json=_rumpf(), headers={"X-Kosten-Mandant": "user-a1b2"}).status_code == 401
