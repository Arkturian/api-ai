"""#5144/#5147: Dienste weisen sich ueberall aus, ohne dass ein Ausweis mehr oeffnet.

Anlass: Die Sprechstile der cloud-api (#5144) und die content-api (#5147) sollen im Kostenbuch
als Dienst erscheinen (#5143). Drei Stellen standen dem im Weg:
1. Ein Dienst-JWT mit einem ai:-Recht bekam an jeder Route ohne Dienst-Weg (/ai/openai,
   /ai/translate, /ai/generate_speech) 403 `dienst_route_nicht_freigegeben`. Ausweisen ging dort
   also gar nicht. Jetzt benennt es nur, ueber den Zugang entscheidet der Schluessel.
2. /ai/verarbeitung nahm `X-Dienst: sprechstile` mit 422; beim Betreiber ist X-Dienst ein Etikett.
3. /ai/extern buchte X-Agent-Name bzw. die Adresse statt der geprueften Instanz und ihres Aufrufers.
"""
import json

import pytest

from tests.test_3958_dienst_jwt import _kopf, _token, client, netz  # noqa: F401  (Fixtures)

SCHLUESSEL = {"X-API-KEY": "instanz-schluessel-nie-ausgeben"}


def _protokoll(tmp_path):
    out = []
    for p in sorted((tmp_path / "aufrufer").glob("*.jsonl")):
        out += [json.loads(z) for z in p.read_text().splitlines()]
    return out


@pytest.fixture
def ablage(monkeypatch, tmp_path):
    monkeypatch.setenv("AUFRUFER_LOG_DIR", str(tmp_path / "aufrufer"))
    monkeypatch.setenv("KOSTENBUCH_DIR", str(tmp_path / "kostenbuch"))
    return tmp_path


# --- 1. Ausweis an Routen ohne Dienst-Weg ------------------------------------------

@pytest.mark.parametrize("pfad", ["/ai/translate", "/ai/generate_speech", "/ai/openai/chat"])
def test_ausweis_ohne_schluessel_oeffnet_nichts(client, pfad):  # noqa: F811
    r = client.post(pfad, headers=_kopf(_token(sub="service:content-api", permissions=["ai:chatgpt"])),
                    json={"text": "x", "prompt": "x"})
    assert r.status_code == 401, (pfad, r.text)
    assert r.json()["detail"]["error"] in ("api_key_required", "operator_key_required")


def test_ausweis_mit_schluessel_benennt_den_dienst(client, ablage, monkeypatch):  # noqa: F811
    """Mit Schluessel laeuft der bisherige Weg, und das Protokoll nennt den Dienst."""
    import deep_translator

    class Uebersetzer:
        def __init__(self, source="auto", target="en"):
            pass

        def translate(self, text):
            return "Hello"
    monkeypatch.setattr(deep_translator, "GoogleTranslator", Uebersetzer)   # kein Netz
    kopf = {**SCHLUESSEL, **_kopf(_token(sub="service:content-api", permissions=["ai:chatgpt"]))}
    r = client.post("/ai/translate", headers=kopf, json={"text": "Hallo", "target_language": "en"})
    assert r.status_code == 200, r.text
    zeilen = [z for z in _protokoll(ablage) if z["pfad"] == "/ai/translate"]
    assert zeilen and zeilen[-1]["caller"] == "service:content-api" and zeilen[-1]["quelle"] == "jwt"


def test_recht_der_route_bleibt_pflicht(client):  # noqa: F811
    """Routen MIT Dienst-Weg bleiben streng: ohne ihr Recht 403 dienst_recht_fehlt."""
    r = client.post("/ai/gemini", headers=_kopf(_token(sub="service:cloud-api", permissions=["ai:wege:lesen"])),
                    json={"prompt": "x"})
    assert r.status_code == 403 and r.json()["detail"] == {"error": "dienst_recht_fehlt", "required": "ai:text"}


# --- 2. X-Dienst als Etikett auf /ai/verarbeitung -------------------------------------

def test_verarbeitung_betreiber_nimmt_sprechstile(monkeypatch):
    from ai.routes import verarbeitung_routes as vr
    from ai.services import dienstweg
    monkeypatch.setattr(dienstweg, "mensch_pruefen", lambda m: m or None)
    assert vr._dienst_und_mensch("sprechstile", None, "service") == ("sprechstile", None)
    with pytest.raises(Exception) as e:
        vr._dienst_und_mensch("Sprech Stile!", None, "service")
    assert e.value.status_code == 422
    with pytest.raises(Exception) as e:
        vr._dienst_und_mensch("sprechstile", None, "agent")
    assert e.value.status_code == 403


def test_verarbeitung_kunde_kennt_sprechstile_nicht():
    from ai.routes import verarbeitung_routes as vr
    with pytest.raises(Exception) as e:
        vr._dienstweg_pruefen("sprechstile")
    assert e.value.status_code == 422 and e.value.detail["error"] == "dienst_ungueltig"
    vr._dienstweg_pruefen("conversation")


# --- 3. Extern-Aufrufer im Protokoll -----------------------------------------------

def test_extern_aufrufer_wird_benannt(ablage, monkeypatch):
    import hashlib
    import os
    from fastapi.testclient import TestClient

    import main
    from ai.routes import text_ai_routes as t
    from ai.services import extern_zugang as ez

    geheim = "p3-schluessel-0123456789abcdef"
    with open(os.environ[ez.DATEI_ENV], "w") as f:
        json.dump({"p3": {"sha256": hashlib.sha256(geheim.encode()).hexdigest(), "tag_max": 10}}, f)
    monkeypatch.setenv("VERBRAUCH_DIR", str(ablage / "verbrauch"))

    async def fake(prompt, model=None, api_key=None, request=None):
        return t.AIResponse(response="pong", model=model)
    monkeypatch.setattr(t, "gemini_endpoint", fake)
    c = TestClient(main.app, raise_server_exceptions=False)
    r = c.post("/ai/extern/hydrogen", json={"prompt": "x"},
               headers={"X-API-KEY": geheim, "X-Extern-Aufrufer": "cloud-api:sprechstile",
                        "X-Agent-Name": "Taeuschung"})
    assert r.status_code == 200, r.text
    z = [z for z in _protokoll(ablage) if z["pfad"] == "/ai/extern/hydrogen"][-1]
    assert z["caller"] == "extern:p3/cloud-api:sprechstile" and z["quelle"] == "extern"
