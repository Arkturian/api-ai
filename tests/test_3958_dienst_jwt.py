"""#3958: Dienst-JWT-Weg fuer /ai/transcribe und /ai/chatgpt.

Gegenproben aus AuthAPI, Kommentar 12940: dasselbe Token an /ai/genimage,
/ai/tts und /ai/jev -> 403; ein Token ohne das Recht der Route -> 403;
Agenten-Tokens gehen diesen Weg nicht.
"""
import json
import time
import types

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from jwt.algorithms import RSAAlgorithm

import main
from ai.routes import audio_ai_routes as ar
from ai.routes import text_ai_routes as tr
from ai.services import dienst_jwt as dj
from ai.services import jwt_pruefung as jp

ISS = "auth-api.arkturian.com"
SCHLUESSEL = rsa.generate_private_key(public_exponent=65537, key_size=2048)
FREMD = rsa.generate_private_key(public_exponent=65537, key_size=2048)
YT_RECHTE = ["content:posts:create", "ai:transcribe", "ai:chatgpt"]


def _jwks():
    k = RSAAlgorithm.to_jwk(SCHLUESSEL.public_key(), as_dict=True)
    k.update(kid="auth-primary", use="sig", alg="RS256")
    return {"keys": [k]}


def _token(typ="service", sub="service:youtube-api", permissions=None, key=SCHLUESSEL,
           tenant="arkturian", **extra):
    jetzt = int(time.time())
    claims = {"sub": sub, "iss": ISS, "iat": jetzt - 10, "exp": jetzt + 600, "jti": f"j-{sub}",
              "type": typ, "tenant": tenant,
              "permissions": YT_RECHTE if permissions is None else permissions, **extra}
    return jwt.encode(claims, key, algorithm="RS256", headers={"kid": "auth-primary"})


def _kopf(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def netz(monkeypatch, tmp_path):
    zustand = {"down": False}

    def fetch(url, params):
        if zustand["down"]:
            raise OSError("auth-api weg")
        if url.endswith("jwks.json"):
            return _jwks()
        if url.endswith("revoked-agent-jtis"):
            return {"revoked_jtis": [], "as_of": "2026-11-25T09:00:00Z",
                    "min_agent_iat": None, "owner_min_iat": {}}
        raise AssertionError(url)

    echt = jp.Verifier

    class MitAttrappe(echt):
        def __init__(self, **kw):
            super().__init__(fetch=fetch, **kw)

    monkeypatch.setattr(jp, "Verifier", MitAttrappe)
    jp._zuruecksetzen()
    yield zustand
    jp._zuruecksetzen()


@pytest.fixture
def client(netz, monkeypatch, tmp_path):
    # Das Schluesseltor scharf, wie auf einer Instanz mit API_ACCESS_KEY: so zeigt
    # sich, dass das Dienst-JWT den Schluessel ersetzt und das Agenten-JWT nicht.
    monkeypatch.setenv("API_ACCESS_KEY", "instanz-schluessel-nie-ausgeben")
    monkeypatch.delenv("DIENST_TAGESGRENZEN", raising=False)
    monkeypatch.delenv("DIENST_JWT_MANDANTEN", raising=False)
    monkeypatch.setenv("NARRATE_JOBS_DIR", str(tmp_path / "jobs"))
    return TestClient(main.app, raise_server_exceptions=False)


@pytest.fixture
def whisper(monkeypatch):
    """OpenAI-Attrappe: zaehlt Aufrufe; Dauer fest 600 s."""
    aufrufe = []

    class _Tr:
        async def create(self, **kw):
            aufrufe.append(kw)
            return types.SimpleNamespace(text="hallo", language="german", duration=600.0)

    class _Client:
        def __init__(self, **kw):
            self.audio = types.SimpleNamespace(transcriptions=_Tr())

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(ar, "AsyncOpenAI", _Client)
    monkeypatch.setattr(ar, "_normalize_audio_for_openai", lambda data, base: (data, ".mp3"))
    monkeypatch.setattr(ar, "_audio_duration_seconds", lambda data: 600.0)
    return aufrufe


@pytest.fixture
def chatgpt(monkeypatch):
    aufrufe = []

    async def fake(prompt, model, api_key):
        aufrufe.append(prompt)
        return tr.AIResponse(response="ok", model="gpt-5.6-luna")

    monkeypatch.setattr(tr, "_chatgpt_mit_rechten", fake)
    return aufrufe


def _transcribe(client, kopf):
    return client.post("/ai/transcribe", headers=kopf,
                       files={"file": ("a.mp3", b"ID3-nicht-leer", "audio/mpeg")})


# --- Routen und Rechte ------------------------------------------------------------

def test_recht_fuer_routen():
    assert dj.recht_fuer("POST", "/ai/transcribe") == "ai:transcribe"
    assert dj.recht_fuer("POST", "/ai/chatgpt") == "ai:chatgpt"
    assert dj.recht_fuer("GET", "/ai/chatgpt/abc-123") == "ai:chatgpt"
    assert dj.recht_fuer("GET", "/ai/chatgpt/cost-status") is None
    assert dj.recht_fuer("GET", "/ai/chatgpt/a/b") is None
    assert dj.recht_fuer("GET", "/ai/transcribe") is None
    assert dj.recht_fuer("POST", "/ai/chatgptx") is None


def test_transcribe_mit_dienst_jwt_statt_schluessel(client, whisper):
    r = _transcribe(client, _kopf(_token()))
    assert r.status_code == 200, r.text
    assert r.json()["text"] == "hallo" and len(whisper) == 1


def test_ohne_alles_bleibt_das_schluesseltor(client, whisper):
    r = _transcribe(client, {})
    assert r.status_code == 401 and r.json()["detail"]["error"] == "api_key_required"
    assert whisper == []


def test_agenten_jwt_geht_diesen_weg_nicht(client, whisper):
    r = _transcribe(client, _kopf(_token(typ="agent", sub="agent:YouTube")))
    assert r.status_code == 401 and r.json()["detail"]["error"] == "api_key_required"
    assert whisper == []


def test_chatgpt_mit_dienst_jwt(client, chatgpt):
    r = client.post("/ai/chatgpt", headers=_kopf(_token()), json={"prompt": "hi"})
    assert r.status_code == 200, r.text
    assert len(chatgpt) == 1


@pytest.mark.parametrize("pfad", ["/ai/genimage", "/ai/tts", "/ai/openai/chat"])
def test_dasselbe_token_an_anderen_routen_oeffnet_nichts(client, pfad):
    """#5144: Route ohne Dienst-Weg. Das JWT benennt nur, der Schluessel entscheidet (vorher 403
    dienst_route_nicht_freigegeben, dann konnte sich ein Dienst dort nicht einmal ausweisen)."""
    r = client.post(pfad, headers=_kopf(_token()), json={"prompt": "x"})
    assert r.status_code == 401, (pfad, r.text)
    assert r.json()["detail"]["error"] in ("api_key_required", "operator_key_required")


@pytest.mark.parametrize("pfad,recht", [("/ai/claude", "ai:text"), ("/ai/gemini", "ai:text"),
                                        ("/ai/kette", "ai:text"), ("/ai/jev", "ai:jev"),
                                        ("/ai/decisions", "ai:decisions")])
def test_dasselbe_token_an_routen_mit_eigenem_recht_403(client, pfad, recht):
    """Seit #4321/#4279/#4383 haben diese Routen ein eigenes Recht: weiter 403, jetzt benannt."""
    r = client.post(pfad, headers=_kopf(_token()), json={"prompt": "x"})
    assert r.status_code == 403, (pfad, r.text)
    assert r.json()["detail"] == {"error": "dienst_recht_fehlt", "required": recht}


def test_dasselbe_token_an_cost_status_ohne_betreiberschluessel(client):
    r = client.get("/ai/chatgpt/cost-status", headers=_kopf(_token()))
    assert r.status_code in (401, 503) and "operator_key" in r.json()["detail"]["error"], r.text


def test_token_ohne_recht_der_route_403(client, whisper, chatgpt):
    nur_chat = _kopf(_token(permissions=["ai:chatgpt"]))
    r = _transcribe(client, nur_chat)
    assert r.status_code == 403 and r.json()["detail"] == {"error": "dienst_recht_fehlt",
                                                           "required": "ai:transcribe"}
    nur_trans = _kopf(_token(permissions=["ai:transcribe"]))
    r = client.post("/ai/chatgpt", headers=nur_trans, json={"prompt": "hi"})
    assert r.status_code == 403 and r.json()["detail"]["required"] == "ai:chatgpt"
    ohne_ai = _kopf(_token(sub="service:issue-api", permissions=["content:posts:create"]))
    assert _transcribe(client, ohne_ai).status_code == 403
    assert whisper == [] and chatgpt == []


def test_anderer_dienst_ohne_ai_rechte_an_jev_unveraendert(client, netz, monkeypatch):
    """storage-api, tools-api, conversation-api rufen /ai/jev mit Dienst-JWT."""
    seen = []
    monkeypatch.setattr(main, "JSONResponse", main.JSONResponse)
    from ai.routes import jev_routes as jr

    def _pruefen(req):
        seen.append(req)
        raise main.HTTPException(418, "bis hierher")
    monkeypatch.setattr(jr, "_pruefen", _pruefen)
    tok = _token(sub="service:storage-api", permissions=["storage:read"])
    r = client.post("/ai/jev", headers={**_kopf(tok), "X-API-KEY": "instanz-schluessel-nie-ausgeben"},
                    json={"state": "x", "questions": {}})
    assert r.status_code == 418 and len(seen) == 1


def test_fremder_mandant_403(client, whisper):
    r = _transcribe(client, _kopf(_token(tenant="anderer")))
    assert r.status_code == 403 and r.json()["detail"]["error"] == "dienst_mandant_nicht_freigegeben"
    assert whisper == []


def test_gefaelschte_signatur_401(client, whisper):
    r = _transcribe(client, _kopf(_token(key=FREMD)))
    assert r.status_code == 401 and whisper == []


def test_audience_token_ohne_rechte_401(client, whisper):
    r = _transcribe(client, _kopf(_token(aud="ai-api")))
    assert r.status_code == 401 and whisper == []


def test_auth_api_weg_503_nicht_durch(client, netz, whisper):
    netz["down"] = True
    r = _transcribe(client, _kopf(_token()))
    assert r.status_code == 503 and whisper == []


def test_status_abfrage_mit_dienst_jwt_von_aussen(client):
    # TestClient ist nicht loopback: ohne Recht 401, mit Recht weiter bis zur Route.
    assert client.get("/ai/chatgpt/req-unbekannt").status_code == 401
    r = client.get("/ai/chatgpt/req-unbekannt", headers=_kopf(_token()))
    assert r.status_code == 404 and r.json()["detail"]["error"] == "unknown_request_id"
    r = client.get("/ai/chatgpt/req-unbekannt", headers=_kopf(_token(permissions=["ai:transcribe"])))
    assert r.status_code == 403


# --- Tagesgrenzen -----------------------------------------------------------------

def test_transcribe_minuten_grenze_vor_dem_anbieter(client, whisper, monkeypatch):
    monkeypatch.setenv("DIENST_TAGESGRENZEN", json.dumps(
        {"service:youtube-api": {"transcribe_minuten": 15}}))
    assert _transcribe(client, _kopf(_token())).status_code == 200      # 10 min
    r = _transcribe(client, _kopf(_token()))                           # 20 > 15
    assert r.status_code == 429 and r.json()["detail"]["error"] == "dienst_tagesgrenze"
    assert "Retry-After" in r.headers
    assert len(whisper) == 1


def test_chatgpt_anfragen_grenze(client, chatgpt, monkeypatch):
    monkeypatch.setenv("DIENST_TAGESGRENZEN", json.dumps(
        {"service:youtube-api": {"chatgpt_anfragen": 2}}))
    for _ in range(2):
        assert client.post("/ai/chatgpt", headers=_kopf(_token()), json={"prompt": "hi"}).status_code == 200
    r = client.post("/ai/chatgpt", headers=_kopf(_token()), json={"prompt": "hi"})
    assert r.status_code == 429 and len(chatgpt) == 2
    # Statusabfragen zaehlen nicht
    assert client.get("/ai/chatgpt/req-x", headers=_kopf(_token())).status_code == 404


def test_vorgabe_grenzen_und_kaputtes_json(monkeypatch):
    monkeypatch.setenv("DIENST_TAGESGRENZEN", "{kaputt")
    assert dj.grenzen("service:youtube-api") == dj.VORGABE_GRENZEN
    monkeypatch.setenv("DIENST_TAGESGRENZEN", json.dumps({"service:youtube-api": {"transcribe_minuten": True}}))
    assert dj.grenzen("service:youtube-api")["transcribe_minuten"] == dj.VORGABE_GRENZEN["transcribe_minuten"]


def test_ohne_dienst_aufruf_bucht_transcribe_nichts():
    dj.transcribe_buchen(None)       # kein Dienst im Kontext: kein Fehler, nichts gebucht


def test_dienst_ohne_dauer_422():
    marke = dj.AKTUELL.set({"sub": "service:youtube-api", "recht": "ai:transcribe"})
    try:
        with pytest.raises(main.HTTPException) as e:
            dj.transcribe_buchen(None)
        assert e.value.status_code == 422
    finally:
        dj.AKTUELL.reset(marke)



# --- #6929: Kosten fuer einen Mandanten -------------------------------------------------

def _gebucht(tmp_path):
    return [json.loads(z) for p in (tmp_path / "kb").glob("*.jsonl") for z in p.read_text().splitlines()]


@pytest.mark.parametrize("kopf,mit_recht,erwartet", [
    ("user-a1b2", True, ("user-a1b2", "kosten_kopf")),
    ("User A", True, (None, "kosten_kopf")),            # ungueltig: ohne Mandant, aber nicht abgewiesen
    ("", True, (None, "kosten_kopf")),
    (None, True, ("arkturian", None)),                   # ohne Kopf wie bisher: Mandant des Dienstes
])
def test_dienst_nennt_den_mandanten_fuer_die_kosten(client, whisper, monkeypatch, tmp_path, kopf, mit_recht, erwartet):
    monkeypatch.setenv("KOSTENBUCH_DIR", str(tmp_path / "kb"))
    h = _kopf(_token(sub="service:cloud-api"))
    if kopf is not None:
        h["X-Kosten-Mandant"] = kopf
    r = _transcribe(client, {**h, "X-Dienst": "diktat"})
    assert r.status_code == 200, r.text
    z = [x for x in _gebucht(tmp_path) if x["anbieter"] == "openai_stt"]
    assert [(x["tenant"], x.get("tenant_quelle")) for x in z] == [erwartet]
    assert z[0]["dienst"] == "diktat" and z[0]["aufrufer"] == "service:cloud-api"


@pytest.mark.parametrize("weg", ["schluessel", "agent", "dienst ohne recht der route"])
def test_kosten_kopf_zaehlt_nur_mit_recht_der_route(client, whisper, monkeypatch, tmp_path, weg):
    """Sonst koennte jeder Aufrufer einem fremden Kunden Kosten zuschieben."""
    monkeypatch.setenv("KOSTENBUCH_DIR", str(tmp_path / "kb"))
    h = {"X-Kosten-Mandant": "user-fremd"}
    if weg == "schluessel":
        h["X-API-KEY"] = "instanz-schluessel-nie-ausgeben"
    elif weg == "agent":
        h.update(_kopf(_token(typ="agent", sub="agent:YouTube")), **{"X-API-KEY": "instanz-schluessel-nie-ausgeben"})
    else:
        h.update(_kopf(_token(permissions=["ai:chatgpt"])), **{"X-API-KEY": "instanz-schluessel-nie-ausgeben"})
    # Ein Dienst mit ai:-Rechten, aber ohne das Recht der Route, wird hier schon vorher abgewiesen (403).
    assert _transcribe(client, h).status_code == (403 if weg == "dienst ohne recht der route" else 200)
    assert "user-fremd" not in {x["tenant"] for x in _gebucht(tmp_path)}
    assert all("tenant_quelle" not in x for x in _gebucht(tmp_path))


def test_vorlesen_hat_ein_eigenes_recht():
    assert dj.recht_fuer("POST", "/ai/tts/sprechen") == "ai:tts:sprechen" and "ai:tts:sprechen" in dj.DIENST_RECHTE
    assert dj.recht_fuer("GET", "/ai/tts/sprechen") is None



def test_kosten_kopf_nur_an_den_freigegebenen_pfaden():
    """ReviewCodex 33445: /ai/jev mit ai:jev buchte auf den genannten Mandanten. Recht allein genuegt nicht.
    #7223: dazu die Kette mit ai:text (Mitschnitt der content-api)."""
    from ai.services import kostenbuch as kb
    gut = [("POST", "/ai/tts/sprechen", "ai:tts:sprechen"), ("POST", "/ai/transcribe", "ai:transcribe"),
           ("POST", "/ai/kette", "ai:text")]
    for m, p, r in gut:
        assert kb.kosten_mandant(m, p, {"recht": r}, "user-a") == "user-a"
        assert kb.kosten_mandant(m, p, {"recht": r}, "User A") is None
        assert kb.kosten_mandant(m, p, {"recht": r}, None) is kb._FEHLT
        assert kb.kosten_mandant(m, p, None, "user-a") is kb._FEHLT
    for m, p, r in [("POST", "/ai/jev", "ai:jev"), ("POST", "/ai/audio/abschrift", "ai:transcribe"),
                    ("POST", "/ai/audio/schnitt", "ai:transcribe"), ("POST", "/ai/chatgpt", "ai:chatgpt"),
                    ("POST", "/ai/transcribe", "ai:tts:sprechen"), ("GET", "/ai/transcribe", "ai:transcribe"),
                    ("POST", "/ai/transcribe/", "ai:transcribe")]:
        assert kb.kosten_mandant(m, p, {"recht": r}, "user-a") is kb._FEHLT, p


def test_kosten_kopf_an_chatgpt_bleibt_wirkungslos(client, chatgpt, monkeypatch):
    """Am echten Pfad: dasselbe Token mit ai:chatgpt und Kopf setzt keinen Kostenmandanten."""
    from ai.services import kostenbuch as kb
    gesehen = []
    echt = tr._chatgpt_mit_rechten

    async def merken(*a, **k):
        gesehen.append(dict(kb.KONTEXT.get() or {}))
        return await echt(*a, **k)
    monkeypatch.setattr(tr, "_chatgpt_mit_rechten", merken)
    h = {**_kopf(_token(sub="service:cloud-api")), "X-Kosten-Mandant": "user-fremd"}
    assert client.post("/ai/chatgpt", headers=h, json={"prompt": "x"}).status_code == 200
    assert gesehen and "kosten_mandant" not in gesehen[0] and gesehen[0]["tenant"] == "arkturian"


def test_kette_bucht_auf_den_genannten_mandanten(client, monkeypatch, tmp_path):
    """#7223 am echten Pfad: Dienstausweis mit ai:text, Kette nur ueber codex, Kosten beim Menschen."""
    from ai.services import kette as kt
    from ai.services import kostenbuch as kb
    monkeypatch.setenv("KOSTENBUCH_DIR", str(tmp_path / "kb"))
    monkeypatch.setenv(kt.KETTE_ENV, "agy,codex")
    gerufen = []

    async def codex(prompt, model=None, api_key=None, request=None, x_api_key=None):
        gerufen.append("codex")
        kb.buchen(anbieter="codex", art="abo", modell=model, tokens_ein=10, tokens_aus=5)
        return tr.AIResponse(response="Protokoll", model=model)

    async def agy(*a, **k):
        raise AssertionError("agy darf unter nur_wege nicht laufen")
    monkeypatch.setattr(tr, "chatgpt_endpoint", codex)
    monkeypatch.setattr(tr, "gemini_endpoint", agy)
    h = {**_kopf(_token(sub="service:content-api", permissions=["ai:text"])),
         "X-Kosten-Mandant": "user-a1b2", "X-Dienst": "mitschnitt"}
    r = client.post("/ai/kette", headers=h, json={"prompt": "Transkript", "nur_wege": True,
                                                    "wege": [{"weg": "codex"}]})
    assert r.status_code == 200, r.text
    z = [x for x in _gebucht(tmp_path) if x["anbieter"] == "codex"]
    assert gerufen == ["codex"] and len(z) == 1
    assert (z[0]["tenant"], z[0].get("tenant_quelle"), z[0]["dienst"], z[0]["aufrufer"]) == (
        "user-a1b2", "kosten_kopf", "mitschnitt", "service:content-api")
