"""#5982: /ai/subq — SubQ Savant, bezahlt, eigener Monatsdeckel (Alex 10.12.2026).

Am echten REST-Pfad; ersetzt ist nur der HTTP-Transport zu SubQ.
"""
import json

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai.routes import text_ai_routes as tr
from ai.services import subq_text as sq

SCHLUESSEL = "subq-test-schluessel-nie-ausgeben"


class SubQ:
    def __init__(self):
        self.rumpfe = []
        self.antwort = httpx.Response(200, json={
            "model": "subq-savant-1.4",
            "choices": [{"message": {"content": "Antwort", "reasoning": "geheim gedacht"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 2000, "total_tokens": 3000,
                      "completion_tokens_details": {"reasoning_tokens": 1500}}})

    def handler(self, req: httpx.Request):
        assert str(req.url) == "https://api.subq.ai/v1/chat/completions"
        assert req.headers["authorization"] == f"Bearer {SCHLUESSEL}"
        self.rumpfe.append(json.loads(req.content))
        if isinstance(self.antwort, Exception):
            raise self.antwort
        return self.antwort


@pytest.fixture
def subq(monkeypatch, tmp_path):
    s = SubQ()
    monkeypatch.setenv("SUBQ_API_KEY", SCHLUESSEL)
    monkeypatch.delenv("SUBQ_MONTHLY_BUDGET_EUR", raising=False)
    monkeypatch.delenv("SUBQ_BASE_URL", raising=False)
    monkeypatch.setenv("VERBRAUCH_DIR", str(tmp_path / "verbrauch"))
    monkeypatch.setenv("KOSTENBUCH_DIR", str(tmp_path / "kostenbuch"))
    monkeypatch.setattr(sq, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(s.handler)))
    from ai.services import bild_verbrauch as bv
    monkeypatch.setattr(bv, "_claims_geprueft", lambda a: {
        "Bearer gut": {"type": "agent", "sub": "agent:Tester", "permissions": ["ai:subq"]},
        "Bearer ohne": {"type": "agent", "sub": "agent:Ohne", "permissions": ["ai:text"]},
        "Bearer mensch": {"type": "user", "sub": "u-1", "email": "gast@example.org"},
    }.get(a))
    s.tmp = tmp_path
    return s


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(tr.router, prefix="/ai")
    return TestClient(app)


AGENT = {"Authorization": "Bearer gut"}


def _rufe(client, **felder):
    return client.post("/ai/subq", headers=AGENT,
                       json={"prompt": "Fasse zusammen", "confirm_api_billing": True, **felder})


def _buch(tmp):
    zeilen = []
    for p in (tmp / "kostenbuch").glob("*.jsonl"):
        zeilen += [json.loads(z) for z in p.read_text().splitlines() if z.strip()]
    return zeilen


def test_ohne_freigabe_403_ohne_aufruf(subq, client):
    r = client.post("/ai/subq", headers=AGENT, json={"prompt": "x"})
    assert r.status_code == 403 and r.json()["detail"]["error"] == "api_billing_confirmation_required"
    assert subq.rumpfe == []


def test_ohne_schluessel_403_provider(subq, client, monkeypatch):
    monkeypatch.delenv("SUBQ_API_KEY")
    r = _rufe(client)
    assert r.status_code == 403 and r.json()["detail"]["error"] == "provider_not_configured"
    assert subq.rumpfe == []


def test_aufruf_rumpf_antwort_buchung(subq, client):
    r = _rufe(client, system="Sei knapp", effort="max", conversation_history=[
        {"role": "user", "content": "vorher"}, {"role": "assistant", "content": "ok"}])
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["response"] == "Antwort" and b["model"] == "subq-savant-1.4"
    assert b["thinking_tokens"] == 1500 and b["effort_applied"] == "max" and b["tokens_used"] == 3000
    assert "geheim gedacht" not in r.text
    rumpf = subq.rumpfe[0]
    assert rumpf == {"model": "subq-savant-1.4", "max_tokens": 16000, "reasoning_effort": "max",
                     "messages": [{"role": "system", "content": "Sei knapp"},
                                  {"role": "user", "content": "vorher"},
                                  {"role": "assistant", "content": "ok"},
                                  {"role": "user", "content": "Fasse zusammen"}]}
    assert "temperature" not in rumpf
    stand = sq.stand()
    assert stand["monat_usd"] == pytest.approx((1000 * 0.10 + 2000 * 0.50) / 1e6)
    assert stand["monat_erfolg"] == 1 and stand["deckel_eur"] == 10.0 and stand["schluessel"] is True
    assert SCHLUESSEL not in json.dumps(stand)
    zeile = [z for z in _buch(subq.tmp) if z.get("anbieter") == "subq"]
    assert len(zeile) == 1 and zeile[0]["art"] == "geld" and zeile[0]["genauigkeit"] == "geschaetzt"


@pytest.mark.parametrize("felder,fehler", [
    ({"model": "gpt-6-luna"}, "modell_nicht_freigegeben"),
    ({"effort": "medium"}, "invalid_effort"),
    ({"temperature": 0.2}, "temperature_fixed"),
    ({"tools": True}, "tools_unsupported_on_endpoint"),
    ({"request_id": "r1"}, "request_id_unsupported_on_endpoint"),
    ({"image_paths": ["/tmp/x.png"]}, "images_unsupported_on_endpoint"),
    ({"max_tokens": 64001}, "max_tokens_zu_gross"),
    ({"conversation_history": [{"role": "system", "content": "x"}]}, "invalid_conversation_history"),
])
def test_ungueltig_422_ohne_aufruf(subq, client, felder, fehler):
    r = _rufe(client, **felder)
    assert r.status_code == 422 and r.json()["detail"]["error"] == fehler
    assert subq.rumpfe == []


def test_temperature_1_geht(subq, client):
    assert _rufe(client, temperature=1).status_code == 200


def test_monatsdeckel_vor_dem_aufruf(subq, client, monkeypatch):
    monkeypatch.setenv("SUBQ_MONTHLY_BUDGET_EUR", "0.001")
    r = _rufe(client)
    assert r.status_code == 429 and r.json()["detail"]["grund"] == "monatsdeckel"
    assert r.json()["detail"]["resets_at"]
    assert subq.rumpfe == []


@pytest.mark.parametrize("wert", ["0", "-1", "zehn", "nan"])
def test_deckel_ungueltig_heisst_aus(subq, client, monkeypatch, wert):
    monkeypatch.setenv("SUBQ_MONTHLY_BUDGET_EUR", wert)
    r = _rufe(client)
    assert r.status_code == 503 and r.json()["detail"]["error"] == "subq_deckel_ungueltig"
    assert subq.rumpfe == []


@pytest.mark.parametrize("status,code,erwartet,grund", [
    (402, "insufficient_credits", 429, "subq_guthaben"),
    (429, "rate_limit_exceeded", 429, "subq_rate_limit"),
    (401, "invalid_api_key", 502, None),
    (400, "context_length_exceeded", 422, None),
])
def test_abgelehnt_storniert_ohne_anbietertext(subq, client, status, code, erwartet, grund):
    subq.antwort = httpx.Response(status, json={"error": {"message": f"geheimer Text {SCHLUESSEL}",
                                                          "type": "x", "code": code}})
    r = _rufe(client)
    assert r.status_code == erwartet
    assert "geheimer Text" not in r.text and SCHLUESSEL not in r.text
    if grund:
        assert r.json()["detail"]["grund"] == grund
    else:
        assert r.json()["detail"]["upstream_code"] == code
    stand = sq.stand()
    assert stand["monat_usd"] == 0 and stand["monat_anfragen"] == 0 and stand["monat_fehler"] == 1


def test_zeitueberschreitung_behaelt_reservierung(subq, client):
    subq.antwort = httpx.ReadTimeout("zu lang")
    r = _rufe(client, max_tokens=1000)
    assert r.status_code == 504
    stand = sq.stand()
    assert stand["monat_usd"] == pytest.approx(sq.hoechstbetrag("subq-savant-1.4", len("Fasse zusammen"), 1000), abs=1e-6)
    assert stand["monat_usd"] > 0 and stand["monat_fehler"] == 1


# --- #6129: Deckel aus der Config-API ------------------------------------------

@pytest.mark.parametrize("config,env,erwartet_eur,herkunft", [
    ("3", "10", 3.0, "config"),
    (None, "5", 5.0, "umgebung"),
    (None, None, 10.0, "vorgabe"),
])
def test_deckel_quelle(subq, monkeypatch, config, env, erwartet_eur, herkunft):
    from ai.services import config_schnappschuss as cs
    monkeypatch.setattr(cs, "wert", lambda k, ersatz=None: config if k == "subq.monatsgrenze_eur" else ersatz)
    if env is None:
        monkeypatch.delenv("SUBQ_MONTHLY_BUDGET_EUR", raising=False)
    else:
        monkeypatch.setenv("SUBQ_MONTHLY_BUDGET_EUR", env)
    assert sq.deckel_usd() == pytest.approx(erwartet_eur * sq.EUR_USD)
    assert sq.stand()["deckel_eur"] == erwartet_eur and sq.stand()["deckel_herkunft"] == herkunft


@pytest.mark.parametrize("roh", ["0", "-1", "drei", True, [3]])
def test_deckel_aus_config_ungueltig_heisst_aus(subq, client, monkeypatch, roh):
    from ai.services import config_schnappschuss as cs
    monkeypatch.setattr(cs, "wert", lambda k, ersatz=None: roh if k == "subq.monatsgrenze_eur" else ersatz)
    monkeypatch.setenv("SUBQ_MONTHLY_BUDGET_EUR", "10")
    r = _rufe(client)
    assert r.status_code == 503 and r.json()["detail"]["error"] == "subq_deckel_ungueltig"
    assert subq.rumpfe == []


# --- Cloud-Security 8b068356 (M1): /ai/subq nicht anonym ------------------------

@pytest.mark.parametrize("kopf,status", [({}, 401), ({"Authorization": "Bearer mensch"}, 403),
                                         ({"Authorization": "Bearer falsch"}, 401)])
def test_subq_ohne_agent_oder_schluessel_abgewiesen(subq, client, kopf, status):
    r = client.post("/ai/subq", headers=kopf, json={"prompt": "x", "confirm_api_billing": True})
    assert r.status_code == status
    assert subq.rumpfe == []


def test_subq_agent_ohne_recht_403(subq, client, monkeypatch):
    monkeypatch.setenv("API_ACCESS_KEY", "instanz-k")
    r = client.post("/ai/subq", headers={"Authorization": "Bearer ohne", "X-API-KEY": "instanz-k"},
                    json={"prompt": "x", "confirm_api_billing": True})
    assert r.status_code == 403 and r.json()["detail"]["error"] == "permission_missing"
    assert subq.rumpfe == []


def test_subq_mit_instanzschluessel_200(subq, client, monkeypatch):
    monkeypatch.setenv("API_ACCESS_KEY", "instanz-k")
    r = client.post("/ai/subq", headers={"X-API-KEY": "instanz-k"},
                    json={"prompt": "x", "confirm_api_billing": True})
    assert r.status_code == 200


def test_cost_status_nur_mit_schluessel(subq, client, monkeypatch):
    monkeypatch.setenv("API_ACCESS_KEY", "instanz-k")
    assert client.get("/ai/subq/cost-status").status_code == 401
    assert client.get("/ai/subq/cost-status", headers=AGENT).status_code == 401   # JWT genuegt hier nicht
    r = client.get("/ai/subq/cost-status", headers={"X-API-KEY": "instanz-k"})
    assert r.status_code == 200 and SCHLUESSEL not in r.text


def test_subq_ist_bezahlpfad_v1_prueft_selbst():
    import main
    assert main._ist_bezahlpfad("/ai/subq") and main._ist_bezahlpfad("/ai/subq/cost-status")
    assert main._ist_bezahlpfad("/ai/subq/v1/responses")
    assert not main._ist_bezahlpfad("/ai/subqx")
