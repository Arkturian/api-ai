"""#4321: knowledge-api auf Kundeninstanzen weist sich mit einem Dienst-JWT der lokalen
auth-api aus. Neue Rechte ai:text (/ai/claude, /ai/gemini), ai:vision (/ai/gemini/vision)
und ai:dialog (/ai/dialog/*), Tagesgrenzen je Dienst, Mandant der Instanz ohne Rollout-Wert.
Gegenproben: fehlendes Recht 403, Dienst-JWT ohne ai:-Recht unverändert (kein 403),
fremder Mandant 403, Grenze 429, Statusabfragen zählen nicht."""
import json

import pytest

from ai.services import dienst_jwt as dj
from tests.test_3958_dienst_jwt import _kopf, _token, client, netz  # noqa: F401  (Fixtures)

KN = "service:knowledge-api"
KN_RECHTE = ["ai:text", "ai:vision", "ai:dialog", "ai:chatgpt", "ai:tts:narrate"]


def test_recht_fuer_knowledge_routen():
    assert dj.recht_fuer("POST", "/ai/claude") == "ai:text"
    assert dj.recht_fuer("POST", "/ai/gemini") == "ai:text"
    assert dj.recht_fuer("POST", "/ai/gemini/vision") == "ai:vision"
    for m, p in (("POST", "/ai/dialog/start"), ("GET", "/ai/dialog/status"), ("POST", "/ai/dialog/cancel"),
                 ("GET", "/ai/dialog/tempchunk"), ("POST", "/ai/dialog/clear_temp")):
        assert dj.recht_fuer(m, p) == "ai:dialog", p
    assert dj.recht_fuer("GET", "/ai/claude/cost-status") is None
    assert dj.recht_fuer("POST", "/ai/gemini/send-report") is None
    assert dj.recht_fuer("GET", "/ai/gemini/cost-status") is None


def _durch_die_anmeldung(r):
    """Die Middleware hat nicht abgewiesen: weder 401 (Schlüsseltor) noch 403 dienst_*."""
    d = r.json().get("detail") if r.headers.get("content-type", "").startswith("application/json") else None
    fehler = d.get("error") if isinstance(d, dict) else None
    return r.status_code != 401 and not (isinstance(fehler, str) and fehler.startswith("dienst_"))


def test_knowledge_kommt_mit_dienst_jwt_durch_das_tor(client):
    kopf = _kopf(_token(sub=KN, permissions=KN_RECHTE))
    for pfad in ("/ai/claude", "/ai/gemini", "/ai/gemini/vision"):
        r = client.post(pfad, headers=kopf, json={})            # leerer Rumpf: 422 der Route
        assert _durch_die_anmeldung(r) and r.status_code == 422, (pfad, r.status_code, r.text)
    # ohne Token weisen Vision und Dialog ab (eigene Anmeldung der Routen)
    assert client.post("/ai/gemini/vision", json={}).status_code == 401
    assert client.get("/ai/dialog/status?id=x").status_code == 401
    assert _durch_die_anmeldung(client.get("/ai/dialog/status?id=x", headers=kopf))


def test_fehlendes_recht_403(client):
    kopf = _kopf(_token(sub=KN, permissions=["ai:text"]))
    r = client.post("/ai/dialog/start", headers=kopf, json={})
    assert r.status_code == 403 and r.json()["detail"] == {"error": "dienst_recht_fehlt", "required": "ai:dialog"}
    r = client.post("/ai/gemini/vision", headers=kopf, json={})
    assert r.status_code == 403 and r.json()["detail"]["required"] == "ai:vision"
    r = client.post("/ai/genimage", headers=kopf, json={})                     # #5144: Schluessel entscheidet
    assert r.status_code == 401 and r.json()["detail"]["error"] == "api_key_required", r.text


def test_dienst_ohne_ai_recht_bleibt_unveraendert(client):
    """storage-api, conversation-api: kein ai:-Recht. An /ai/claude kein 403 des Dienstwegs,
    sondern der bisherige Weg (hier das Schlüsseltor: 401)."""
    kopf = _kopf(_token(sub="service:storage-api", permissions=["storage:lesen"]))
    for pfad in ("/ai/claude", "/ai/gemini", "/ai/gemini/vision", "/ai/dialog/start"):
        mit, ohne = client.post(pfad, headers=kopf, json={}), client.post(pfad, json={})
        assert (mit.status_code, mit.json()) == (ohne.status_code, ohne.json()), (pfad, mit.text)


def test_mandant_der_instanz_ohne_rollout_wert(client, monkeypatch):
    kopf = _kopf(_token(sub=KN, permissions=KN_RECHTE, tenant="lesser"))
    r = client.post("/ai/claude", headers=kopf, json={})
    assert r.status_code == 403 and r.json()["detail"]["error"] == "dienst_mandant_nicht_freigegeben"
    monkeypatch.setenv("BETREIBER_MANDANT", "lesser")
    assert _durch_die_anmeldung(client.post("/ai/claude", headers=kopf, json={}))
    monkeypatch.setenv("DIENST_JWT_MANDANTEN", "arkturian")          # ausdrücklicher Wert geht vor
    r = client.post("/ai/claude", headers=kopf, json={})
    assert r.status_code == 403 and r.json()["detail"]["error"] == "dienst_mandant_nicht_freigegeben"


def test_tagesgrenzen_text_vision_dialog(client, monkeypatch):
    monkeypatch.setenv("DIENST_TAGESGRENZEN", json.dumps(
        {KN: {"text_anfragen": 2, "vision_anfragen": 1, "dialog_starts": 1}}))
    kopf = _kopf(_token(sub=KN, permissions=KN_RECHTE))
    assert client.post("/ai/claude", headers=kopf, json={}).status_code == 422
    assert client.post("/ai/gemini", headers=kopf, json={}).status_code == 422      # derselbe Zähler
    r = client.post("/ai/claude", headers=kopf, json={})
    assert r.status_code == 429 and r.json()["detail"]["feld"] == "text_anfragen"
    assert client.post("/ai/gemini/vision", headers=kopf, json={}).status_code == 422
    assert client.post("/ai/gemini/vision", headers=kopf, json={}).status_code == 429
    for _ in range(3):                                                              # Status zählt nicht
        assert _durch_die_anmeldung(client.get("/ai/dialog/status?id=x", headers=kopf))
        assert _durch_die_anmeldung(client.post("/ai/dialog/cancel?id=x", headers=kopf))
        assert _durch_die_anmeldung(client.post("/ai/dialog/clear_temp?id=x", headers=kopf))
    assert _durch_die_anmeldung(client.post("/ai/dialog/start", headers=kopf, json={}))
    r = client.post("/ai/dialog/start", headers=kopf, json={})
    assert r.status_code == 429 and r.json()["detail"]["feld"] == "dialog_starts"


def test_vorgabe_grenzen_vorhanden():
    g = dj.grenzen(KN)
    assert (g["text_anfragen"], g["vision_anfragen"], g["dialog_starts"]) == (500, 300, 50)
