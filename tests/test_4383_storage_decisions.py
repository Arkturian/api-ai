"""#4383: storage-api ruft /ai/decisions mit Dienstausweis ["ai:jev", "ai:decisions"].

Seit cf3864e (#4279) gehoert ai:jev zu DIENST_RECHTE. Ein Token mit einem dieser Rechte ist
auf seine Routen begrenzt; /ai/decisions hatte kein Recht, also 403
dienst_route_nicht_freigegeben fuer jede Missbrauchspruefung. Jetzt: /ai/decisions braucht
ai:decisions. Dienste ohne jedes ai:-Recht gehen dort weiter den bisherigen Weg."""
import main
from ai.routes import decisions_routes as dr
from ai.services import dienst_jwt as dj
from tests.test_3958_dienst_jwt import _kopf, _token, client, netz  # noqa: F401  (Fixtures)

ST = "service:storage-api"
ST_RECHTE = ["ai:jev", "ai:decisions"]
FRAGE = {"input": "Ein Foto von einem Berg.",
         "questions": [{"name": "ok", "type": "predicate", "instructions": "Ist das Bild unbedenklich?"}]}


def _bis_zur_route(monkeypatch):
    seen = []

    async def _ausfuehren(body, wer, versuche=3):
        seen.append((body, wer))
        raise main.HTTPException(418, "bis hierher")
    monkeypatch.setattr(dr, "ausfuehren", _ausfuehren)
    return seen


def test_recht_fuer_decisions():
    assert dj.recht_fuer("POST", "/ai/decisions") == "ai:decisions"
    assert dj.recht_fuer("GET", "/ai/decisions/cost-status") == "ai:decisions"
    assert dj.recht_fuer("GET", "/ai/decisions") is None


def test_storage_api_erreicht_decisions(client, monkeypatch):
    seen = _bis_zur_route(monkeypatch)
    r = client.post("/ai/decisions?max_attempts=1", headers=_kopf(_token(sub=ST, permissions=ST_RECHTE)),
                    json=FRAGE)
    assert r.status_code == 418, r.text
    assert len(seen) == 1 and seen[0][1] == ST


def test_storage_api_erreicht_weiter_jev(client, monkeypatch):
    from ai.routes import jev_routes as jr

    def _pruefen(req):
        raise main.HTTPException(418, "bis hierher")
    monkeypatch.setattr(jr, "_pruefen", _pruefen)
    r = client.post("/ai/jev?max_attempts=1", headers=_kopf(_token(sub=ST, permissions=ST_RECHTE)),
                    json={"state": "x", "questions": {}})
    assert r.status_code == 418, r.text


def test_nur_jev_an_decisions_403(client, monkeypatch):
    seen = _bis_zur_route(monkeypatch)
    r = client.post("/ai/decisions", headers=_kopf(_token(sub=ST, permissions=["ai:jev"])), json=FRAGE)
    assert r.status_code == 403
    assert r.json()["detail"] == {"error": "dienst_recht_fehlt", "required": "ai:decisions"}
    assert seen == []


def test_dienst_ohne_ai_recht_unveraendert(client, monkeypatch):
    """tools-api/conversation-api: kein ai:-Recht, Weg wie vor #4279: der Dienst-Weg ist
    nicht zustaendig, das Schluesseltor dieser Instanz entscheidet (ohne Schluessel 401,
    mit Schluessel bis zur Route)."""
    seen = _bis_zur_route(monkeypatch)
    kopf = _kopf(_token(sub="service:tools-api", permissions=["tools:lesen"]))
    r = client.post("/ai/decisions", headers=kopf, json=FRAGE)
    assert r.status_code == 401 and r.json()["detail"]["error"] == "api_key_required", r.text
    r = client.post("/ai/decisions", headers={**kopf, "X-API-KEY": "instanz-schluessel-nie-ausgeben"}, json=FRAGE)
    assert r.status_code == 418, r.text
    assert len(seen) == 1


def test_ohne_token_401(client, monkeypatch):
    seen = _bis_zur_route(monkeypatch)
    assert client.post("/ai/decisions", json=FRAGE).status_code == 401
    assert seen == []


def test_fremder_mandant_403(client, monkeypatch):
    _bis_zur_route(monkeypatch)
    r = client.post("/ai/decisions", headers=_kopf(_token(sub=ST, permissions=ST_RECHTE, tenant="lesser")),
                    json=FRAGE)
    assert r.status_code == 403 and r.json()["detail"]["error"] == "dienst_mandant_nicht_freigegeben"
