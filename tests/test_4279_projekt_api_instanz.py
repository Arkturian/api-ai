"""#4279: project-api ruft auf jeder Kundeninstanz die api-ai der Instanz mit ihrem
Dienstausweis (service:project-api, Mandant der Instanz) statt mit X-API-KEY.
Rechte: ai:text (/ai/kette), ai:verarbeitung, ai:jev, ai:transcribe. Dazu: Kostenbuch und
Aufruferprotokoll buchen einen Dienstausweis unter seinem sub, nicht unter X-Agent-Name.
Gegenproben: ohne Token 401 am Schlüsseltor, fremder Mandant 403, Grenze 429."""
import json

import main
from ai.services import dienst_jwt as dj
from tests.test_3958_dienst_jwt import _kopf, _token, client, netz  # noqa: F401  (Fixtures)

PA = "service:project-api"
PA_RECHTE = ["ai:text", "ai:verarbeitung", "ai:jev", "ai:transcribe"]


def test_recht_fuer_project_api_routen():
    assert dj.recht_fuer("POST", "/ai/kette") == "ai:text"
    assert dj.recht_fuer("POST", "/ai/verarbeitung") == "ai:verarbeitung"
    assert dj.recht_fuer("POST", "/ai/jev") == "ai:jev"
    assert dj.recht_fuer("POST", "/ai/decisions") == "ai:decisions"   # #4383
    assert dj.recht_fuer("GET", "/ai/urteil/stand") is None


def _jev_bis_zur_route(monkeypatch):
    from ai.routes import jev_routes as jr
    seen = []

    def _pruefen(req):
        seen.append(req)
        raise main.HTTPException(418, "bis hierher")
    monkeypatch.setattr(jr, "_pruefen", _pruefen)
    return seen


def test_project_api_auf_der_instanz_ohne_schluessel(client, monkeypatch):
    from ai.services import auth_konfig
    monkeypatch.setattr(auth_konfig, "zustand", lambda: auth_konfig.EIGEN)   # Kundeninstanz: Modelltor scharf
    monkeypatch.setenv("BETREIBER_MANDANT", "lesser")
    seen = _jev_bis_zur_route(monkeypatch)
    kopf = _kopf(_token(sub=PA, permissions=PA_RECHTE, tenant="lesser"))
    r = client.post("/ai/jev?max_attempts=1", headers=kopf, json={"state": "x", "questions": {}})
    assert r.status_code == 418 and len(seen) == 1, r.text
    for pfad in ("/ai/kette", "/ai/verarbeitung"):
        r = client.post(pfad, headers=kopf, json={})
        assert r.status_code not in (401, 403), (pfad, r.status_code, r.text)  # bis zur Route
    # ohne Token: das Schlüsseltor bzw. Modelltor der Instanz weist ab
    for pfad in ("/ai/kette", "/ai/verarbeitung"):
        assert client.post(pfad, json={}).status_code == 401, pfad
    assert client.post("/ai/jev", json={"state": "x", "questions": {}}).status_code == 401


def test_fremder_mandant_auf_der_instanz_403(client, monkeypatch):
    monkeypatch.setenv("BETREIBER_MANDANT", "lesser")
    kopf = _kopf(_token(sub=PA, permissions=PA_RECHTE, tenant="arkturian"))
    r = client.post("/ai/verarbeitung", headers=kopf, json={})
    assert r.status_code == 403 and r.json()["detail"]["error"] == "dienst_mandant_nicht_freigegeben"


def test_jev_grenze_je_dienst(client, monkeypatch):
    monkeypatch.setenv("DIENST_TAGESGRENZEN", json.dumps({PA: {"jev_anfragen": 1, "verarbeitung_anfragen": 1}}))
    _jev_bis_zur_route(monkeypatch)
    kopf = _kopf(_token(sub=PA, permissions=PA_RECHTE))
    assert client.post("/ai/jev", headers=kopf, json={"state": "x", "questions": {}}).status_code == 418
    r = client.post("/ai/jev", headers=kopf, json={"state": "x", "questions": {}})
    assert r.status_code == 429 and r.json()["detail"]["feld"] == "jev_anfragen"
    assert client.post("/ai/verarbeitung", headers=kopf, json={}).status_code == 422
    assert client.post("/ai/verarbeitung", headers=kopf, json={}).status_code == 429


def test_dienstausweis_bucht_unter_sub_nicht_unter_kopf(client, monkeypatch, tmp_path):
    monkeypatch.setenv("AUFRUFER_LOG_DIR", str(tmp_path / "aufrufer"))
    _jev_bis_zur_route(monkeypatch)
    dienst = _kopf(_token(sub=PA, permissions=PA_RECHTE))
    client.post("/ai/jev", headers={**dienst, "X-Agent-Name": "Projekt"}, json={"state": "x", "questions": {}})
    client.post("/ai/claude", headers={"X-Agent-Name": "Story"}, json={})     # ohne Ausweis: Kopf wie bisher
    zeilen = [json.loads(z) for f in (tmp_path / "aufrufer").glob("*.jsonl") for z in f.read_text().splitlines()]
    assert [(z["caller"], z["quelle"]) for z in zeilen] == [(PA, "jwt"), ("Story", "header")]
