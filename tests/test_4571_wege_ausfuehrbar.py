"""#4571 (Projekt 29, I8): GET /ai/wege/ausfuehrbar meldet cloud-api, welche Dienstwege
api-ai fuer Kunden-Mandanten hier ausfuehrt. Getestet am REST-Pfad, ohne Zugangsdaten."""
import pytest

from ai.services import ausfuehrbar as af
from ai.services import dienst_jwt as dj
from ai.services import mandant_wege as mw
from ai.services import verarbeitung as v
from tests.test_3958_dienst_jwt import _kopf, _token, client, netz  # noqa: F401  (Fixtures)

CA = "service:cloud-api"
PFAD = "/ai/wege/ausfuehrbar"


def _wege(antwort):
    return {w["weg"]: w for w in antwort["wege"]}


def test_recht_fuer_route():
    assert dj.recht_fuer("GET", PFAD) == "ai:wege:lesen"
    assert dj.recht_fuer("POST", PFAD) is None
    assert "ai:wege:lesen" in dj.DIENST_RECHTE


def test_bild_nur_pool_mit_deckel(client):
    r = client.get(PFAD, params={"dienst": "bild"}, headers=_kopf(_token(sub=CA, permissions=["ai:wege:lesen"])))
    assert r.status_code == 200, r.text
    w = _wege(r.json())
    assert r.json()["dienst"] == "bild"
    assert w["pool"] == {"weg": "pool", "status": "ausfuehrbar", "pools": ["alle"], "deckel_tag": 50}
    for weg in ("api", "abo", "lokal", "knoten"):
        assert w[weg] == {"weg": weg, "status": "nicht_ausfuehrbar", "grund": "weg_nicht_auf_dem_kern"}


def test_conversation_api_nur_mit_kundenanbieter(client):
    r = client.get(PFAD, params={"dienst": "conversation"},
                   headers=_kopf(_token(sub=CA, permissions=["ai:wege:lesen"])))
    assert r.status_code == 200, r.text
    w = _wege(r.json())
    assert w["api"]["status"] == "ausfuehrbar" and w["api"]["anbieter"] == ["openai"]
    assert w["pool"] == {"weg": "pool", "status": "ausfuehrbar", "pools": ["alle"]}
    assert w["abo"]["grund"] == "weg_nicht_auf_dem_kern"


def test_folgt_den_pruefregeln(monkeypatch):
    """Keine eigene Anzeige-Liste: Deckel und Anbieter kommen aus denselben Quellen wie die Pruefung."""
    monkeypatch.setenv("MANDANT_POOL_TAG", '{"bild": 7}')
    assert _wege(af.ausfuehrbar("bild"))["pool"]["deckel_tag"] == 7
    monkeypatch.setattr(v, "KUNDEN_ANBIETER", ("openai", "anthropic"))
    assert _wege(af.ausfuehrbar("prompt_agent"))["api"]["anbieter"] == ["openai", "anthropic"]
    assert set(af.dienste()) == {d for _, d in mw.DIENST_JE_PFAD} | set(v.VERARBEITUNG_DIENSTE)


def test_unbekannter_dienst_422(client):
    r = client.get(PFAD, params={"dienst": "zauberei"}, headers=_kopf(_token(sub=CA, permissions=["ai:wege:lesen"])))
    assert r.status_code == 422
    assert r.json()["detail"]["error"] == "dienst_unbekannt" and "bild" in r.json()["detail"]["bekannt"]


def test_ohne_ausweis_401(client):
    r = client.get(PFAD, params={"dienst": "bild"})
    assert r.status_code == 401 and r.json()["detail"]["error"] == "operator_key_required"


def test_dienst_ohne_recht_403(client):
    r = client.get(PFAD, params={"dienst": "bild"}, headers=_kopf(_token(sub=CA, permissions=["ai:jev"])))
    assert r.status_code == 403
    assert r.json()["detail"] == {"error": "dienst_recht_fehlt", "required": "ai:wege:lesen"}


def test_agenten_jwt_reicht_nicht(client):
    r = client.get(PFAD, params={"dienst": "bild"},
                   headers=_kopf(_token(typ="agent", sub="agent:Cloud", permissions=["ai:wege:lesen"])))
    assert r.status_code == 401


def test_instanzschluessel_geht(client):
    r = client.get(PFAD, params={"dienst": "tts"}, headers={"X-API-KEY": "instanz-schluessel-nie-ausgeben"})
    assert r.status_code == 200 and _wege(r.json())["pool"]["deckel_tag"] == 200


def test_recht_begrenzt_auf_die_route(client):
    """Ein Token mit ai:wege:lesen ist an anderen /ai/-Routen gesperrt (DIENST_RECHTE)."""
    kopf = _kopf(_token(sub=CA, permissions=["ai:wege:lesen"]))
    r = client.post("/ai/jev", headers=kopf, json={"state": "x", "questions": {}})
    assert r.status_code == 403 and r.json()["detail"]["error"] == "dienst_recht_fehlt"
    # #5144: an einer Route ohne Dienst-Weg oeffnet das JWT nichts, der Schluessel entscheidet
    r = client.post("/ai/genimage", headers=kopf, json={"prompt": "x"})
    assert r.status_code == 401 and r.json()["detail"]["error"] == "api_key_required", r.text
    # #4912: /ai/genimage/flow hat seither ein eigenes Recht (ai:bild:flow)
    r = client.post("/ai/genimage/flow", headers=kopf, json={"prompt": "x"})
    assert r.status_code == 403 and r.json()["detail"] == {"error": "dienst_recht_fehlt", "required": "ai:bild:flow"}


def test_geschwister_wege_unberuehrt(client):
    assert client.get("/ai/wege").status_code == 401


def test_pool_mit_umfang_nur_beim_passenden_dienst(client, monkeypatch, tmp_path):
    """#6584: `bilder=/ai/genimage/flow` steht bei bild mit Umfang, bei video gar nicht."""
    monkeypatch.setenv("AGENTOS_CONFIG_DATEI", str(tmp_path / "fehlt.json"))
    monkeypatch.setenv("MANDANT_POOL_BETREIBER", "alle, bilder=/ai/genimage/flow")
    kopf = _kopf(_token(sub=CA, permissions=["ai:wege:lesen"]))
    bild = _wege(client.get(PFAD, params={"dienst": "bild"}, headers=kopf).json())["pool"]
    video = _wege(client.get(PFAD, params={"dienst": "video"}, headers=kopf).json())["pool"]
    assert bild["pools"] == ["alle", "bilder"] and bild["umfang"] == {"bilder": ["/ai/genimage/flow"]}
    assert video["pools"] == ["alle"] and "umfang" not in video
