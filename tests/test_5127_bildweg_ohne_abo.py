"""#5127: route=auto nimmt den Abo-Weg nur, wenn die Instanz ein ChatGPT-Abo hat.

hafner (Cloud 2fb7fbce): kein ChatGPT-Abo, trotzdem schickte route=auto kleine Bilder an
codex image_gen; codex nahm OPENAI_API_KEY aus der Umgebung und bekam 401 von /v1/responses.
Soll: ohne Abo direkt ueber die API (routed_via: api), Kostentor bleibt; der Abo-Weg laeuft nie
mit dem API-Schluessel. Am Kern (Anmeldung fuer den Dienst nicht lesbar) bleibt alles wie bisher.
"""
import asyncio
import json
import subprocess

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
from ai.routes import image_ai_routes as g
from ai.routes import text_ai_routes as t
from ai.services import codex_imagegen as c

pytestmark = pytest.mark.abo_echt


@pytest.fixture
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    return tmp_path


def _anmeldung(home, d):
    (home / "auth.json").write_text(json.dumps(d))


ABO = {"auth_mode": "chatgpt", "tokens": {"access_token": "a.b.c", "refresh_token": "r"}}


def _req(**kw):
    basis = dict(prompt="ein Tor", model="gpt-image-2")
    basis.update(kw)
    return g.ImageGenRequest(**basis)


# --- Regel -----------------------------------------------------------------

def test_mit_abo_vorhanden(home):
    _anmeldung(home, ABO)
    assert c.abo_verfuegbar() is True


@pytest.mark.parametrize("d", [
    {"auth_mode": "apikey", "OPENAI_API_KEY": "x"},     # Schluessel statt Abo
    {"OPENAI_API_KEY": "x"},                            # alte Form ohne Tokens
    {"auth_mode": "chatgpt", "tokens": {}},             # ohne Token
    [],                                                 # kein Objekt
])
def test_ohne_abo(home, d):
    _anmeldung(home, d)
    assert c.abo_verfuegbar() is False


def test_ohne_anmeldung(home):
    assert c.abo_verfuegbar() is False


def test_kaputte_anmeldung(home):
    (home / "auth.json").write_text("{kaputt")
    assert c.abo_verfuegbar() is False


def test_nicht_lesbar_gilt_als_vorhanden(home, monkeypatch):
    """Kern: codex laeuft als alex, der Dienst (apiai) darf die Anmeldung nicht lesen."""
    _anmeldung(home, ABO)
    echt = c.Path.read_text

    def verboten(self, *a, **k):
        if self.name == "auth.json":
            raise PermissionError(13, "Permission denied")
        return echt(self, *a, **k)
    monkeypatch.setattr(c.Path, "read_text", verboten)
    assert c.abo_verfuegbar() is True


def test_eignung_nennt_den_grund(home):
    assert g._abo_geeignet(_req()) == (False, "no_subscription")
    _anmeldung(home, ABO)
    assert g._abo_geeignet(_req()) == (True, "ok")


# --- Weiche ------------------------------------------------------------------

def _verdrahten(monkeypatch):
    aufrufe = {"abo": [], "api": []}

    async def fake_abo(**kw):
        aufrufe["abo"].append(kw)
        raise HTTPException(status_code=502, detail={"error": "codex_imagegen_failed"})

    async def fake_api(**kw):
        aufrufe["api"].append(kw)
        return {"id": 2, "image_url": "p", "file_url": "p", "storage_object_id": 2,
                "width": kw.get("width"), "height": kw.get("height"), "provider": "openai"}

    monkeypatch.setattr(c, "generate_with_codex_imagegen", fake_abo)
    monkeypatch.setattr(g, "generate_with_openai_image", fake_api)
    return aufrufe


def test_ohne_abo_geht_auto_direkt_ueber_die_api(home, monkeypatch):
    aufrufe = _verdrahten(monkeypatch)
    monkeypatch.setattr(g, "_check_openai_billing_gate", lambda *a, **k: None)
    r = asyncio.run(g._generate_image_einmal(_req(width=1024, height=688, confirm_api_billing=True), "x"))
    assert aufrufe["abo"] == [] and len(aufrufe["api"]) == 1
    assert r["routed_via"] == "api" and "subscription_attempt" not in r


def test_ohne_abo_am_rest_pfad_bleibt_das_kostentor(home, monkeypatch):
    """REST /ai/genimage: ohne confirm_api_billing 403 vom Kostentor, kein codex-Start."""
    aufrufe = _verdrahten(monkeypatch)
    client = TestClient(main.app, raise_server_exceptions=False)
    r = client.post("/ai/genimage", json={"prompt": "ein Tor", "model": "gpt-image-2",
                                          "width": 1024, "height": 688})
    assert r.status_code == 403, r.text
    assert aufrufe["abo"] == [] and aufrufe["api"] == []


def test_ausdruecklich_abo_bleibt_ausdruecklich(home, monkeypatch):
    """route=subscription ohne Abo: laut scheitern, nie still bezahlen."""
    aufrufe = _verdrahten(monkeypatch)
    with pytest.raises(HTTPException) as e:
        asyncio.run(g._generate_image_einmal(_req(route="subscription", confirm_api_billing=True), "x"))
    assert e.value.status_code == 502 and len(aufrufe["abo"]) == 1 and aufrufe["api"] == []


# --- Abo-Weg ohne API-Schluessel ------------------------------------------------

def test_abo_weg_startet_codex_ohne_api_schluessel(home, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-nicht-echt")
    gesehen = {}

    def lauf(cmd, env, *a, **k):
        gesehen["env"] = dict(env)
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
    monkeypatch.setattr(t, "_run_cli_with_pgid", lauf)
    monkeypatch.setattr(t, "_codex_text_home", lambda haupt: None)
    with pytest.raises(HTTPException):
        asyncio.run(c.generate_with_codex_imagegen(prompt="ein Tor", collection_id="t", link_id=None))
    assert "env" in gesehen and "OPENAI_API_KEY" not in gesehen["env"]


def test_feldbeschreibung_nennt_jedes_bezahlte_bild():
    """Beifund Cloud-worker2: Das Feld sagte nur „Required true for MiniMax models“."""
    client = TestClient(main.app)
    schema = client.get("/openapi.json").json()["components"]["schemas"]["ImageGenRequest"]
    text = schema["properties"]["confirm_api_billing"]["description"]
    assert "EVERY paid image" in text and "api_billing_confirmation_required" in text
    assert "OpenAI" in text and "MiniMax" in text
