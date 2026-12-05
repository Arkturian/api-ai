"""#4912: service:beitragswerkstatt erzeugt Titelbilder ueber POST /ai/genimage/flow.

Neues Dienstrecht `ai:bild:flow`, Tagesgrenze `flow_bilder` (Vorgabe 5) je Dienst, gezaehlt
je Bild vor dem Aufruf bei Flow. `confirm_api_billing` bleibt Pflicht. Dienste ohne jedes
ai:-Recht gehen an dieser Route den bisherigen Weg (Schluesseltor). Flow selbst ist eine
Attrappe: kein Netz, keine Captcha-Loesung."""
import json

import main
import pytest
from ai.routes import flow_routes as fr
from ai.services import dienst_jwt as dj
from tests.test_3958_dienst_jwt import _kopf, _token, client, netz  # noqa: F401  (Fixtures)

WS = "service:beitragswerkstatt"
WS_RECHTE = ["ai:chatgpt", "ai:bild:flow"]
BILD = {"prompt": "Ruhiger See im Morgenlicht, flacher Stil", "model": "nano-banana-pro",
        "aspect_ratio": "16:9", "count": 1, "confirm_api_billing": True}


@pytest.fixture
def flow(monkeypatch, tmp_path):
    monkeypatch.setenv("VERBRAUCH_DIR", str(tmp_path / "verbrauch"))
    monkeypatch.setattr(fr, "_token", lambda: "useapi-attrappe")
    aufrufe = []

    async def _flow(methode, pfad, json_body=None, timeout=60.0, **kw):
        aufrufe.append((methode, pfad, json_body))
        raise main.HTTPException(418, "bis hierher")
    monkeypatch.setattr(fr, "_flow", _flow)
    return aufrufe


def test_recht_fuer_flow_bild():
    assert dj.recht_fuer("POST", "/ai/genimage/flow") == "ai:bild:flow"
    assert dj.recht_fuer("GET", "/ai/genimage/flow") is None
    assert dj.recht_fuer("POST", "/ai/genimage") is None
    assert "ai:bild:flow" in dj.DIENST_RECHTE


def test_werkstatt_erreicht_flow(client, flow):
    r = client.post("/ai/genimage/flow", headers=_kopf(_token(sub=WS, permissions=WS_RECHTE)), json=BILD)
    assert r.status_code == 418, r.text
    assert len(flow) == 1 and flow[0][1] == "/images" and flow[0][2]["model"] == "nano-banana-pro"


def test_werkstatt_erreicht_weiter_chatgpt(client, flow, monkeypatch):
    from ai.routes import text_ai_routes as tr

    async def fake(prompt, model, api_key):
        raise main.HTTPException(418, "bis hierher")
    monkeypatch.setattr(tr, "_chatgpt_mit_rechten", fake)
    r = client.post("/ai/chatgpt", headers=_kopf(_token(sub=WS, permissions=WS_RECHTE)), json={"prompt": "x"})
    assert r.status_code == 418, r.text


def test_nur_chatgpt_an_flow_403(client, flow):
    r = client.post("/ai/genimage/flow", headers=_kopf(_token(sub=WS, permissions=["ai:chatgpt"])), json=BILD)
    assert r.status_code == 403
    assert r.json()["detail"] == {"error": "dienst_recht_fehlt", "required": "ai:bild:flow"}
    assert flow == []


def test_tagesgrenze_zaehlt_bilder(client, flow):
    kopf = _kopf(_token(sub=WS, permissions=WS_RECHTE))
    r = client.post("/ai/genimage/flow", headers=kopf, json={**BILD, "count": 4})
    assert r.status_code == 418, r.text
    r = client.post("/ai/genimage/flow", headers=kopf, json={**BILD, "count": 2})
    assert r.status_code == 429, r.text
    d = r.json()["detail"]
    assert d["error"] == "dienst_tagesgrenze" and d["feld"] == "flow_bilder" and d["grenze"] == 5
    assert d["stand"] == 4 and d["angefragt"] == 2
    assert len(flow) == 1                      # das zweite ging nie zu Flow
    r = client.post("/ai/genimage/flow", headers=kopf, json=BILD)
    assert r.status_code == 418                # das fuenfte Bild passt noch


def test_grenze_je_dienst_einstellbar(client, flow, monkeypatch):
    monkeypatch.setenv("DIENST_TAGESGRENZEN", json.dumps({WS: {"flow_bilder": 1}}))
    kopf = _kopf(_token(sub=WS, permissions=WS_RECHTE))
    assert client.post("/ai/genimage/flow", headers=kopf, json=BILD).status_code == 418
    assert client.post("/ai/genimage/flow", headers=kopf, json=BILD).status_code == 429
    assert len(flow) == 1


def test_ohne_bestaetigung_403_und_nichts_gezaehlt(client, flow):
    kopf = _kopf(_token(sub=WS, permissions=WS_RECHTE))
    r = client.post("/ai/genimage/flow", headers=kopf, json={**BILD, "confirm_api_billing": False})
    assert r.status_code == 403 and r.json()["detail"]["error"] == "api_billing_confirmation_required"
    assert flow == []
    for _ in range(5):
        assert client.post("/ai/genimage/flow", headers=kopf, json=BILD).status_code == 418


def test_dienst_ohne_ai_recht_unveraendert(client, flow):
    kopf = _kopf(_token(sub="service:tools-api", permissions=["tools:lesen"]))
    r = client.post("/ai/genimage/flow", headers=kopf, json=BILD)
    assert r.status_code == 401 and r.json()["detail"]["error"] == "api_key_required", r.text
    r = client.post("/ai/genimage/flow", headers={**kopf, "X-API-KEY": "instanz-schluessel-nie-ausgeben"}, json=BILD)
    assert r.status_code == 418, r.text


def test_nur_flow_recht_nicht_an_anderen_routen(client, flow):
    kopf = _kopf(_token(sub=WS, permissions=["ai:bild:flow"]))
    r = client.post("/ai/genimage", headers=kopf, json={"prompt": "x"})        # #5144: Schluessel entscheidet
    assert r.status_code == 401 and r.json()["detail"]["error"] == "api_key_required", r.text
    r = client.post("/ai/genvideo/flow", headers=kopf, json={"prompt": "x", "confirm_api_billing": True})
    assert r.status_code == 401, r.text                                        # #5144: Schluessel entscheidet


def test_fremder_mandant_403(client, flow):
    r = client.post("/ai/genimage/flow", headers=_kopf(_token(sub=WS, permissions=WS_RECHTE, tenant="lesser")),
                    json=BILD)
    assert r.status_code == 403 and r.json()["detail"]["error"] == "dienst_mandant_nicht_freigegeben"
    assert flow == []
