"""#5694: Weg `openai_schluessel` in /ai/kette (oneal hat nur den OpenAI-Schluessel).

Am echten Aufrufpfad (REST), ohne Zugangsdaten: OpenAI ist eine Attrappe, jede
CLI ist verboten. Gegenprobe: Auf dem Stand vor #5694 sind die ersten drei Tests
rot (503 kette_aus, 422 Weg unbekannt, Grenze 4000).
"""
import asyncio
import subprocess

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
from ai.routes import text_ai_routes as t
from ai.services import kette as k
from ai.services import openai_text as ot

KEY = "sk-kunde-geheim-5694"
WEG = {"weg": "openai_schluessel", "model": "gpt-6-luna"}


@pytest.fixture(autouse=True)
def umgebung(monkeypatch, tmp_path):
    def verboten(*a, **kw_):
        raise AssertionError("CLI gestartet")

    async def verboten_async(*a, **kw_):
        raise AssertionError("CLI gestartet")
    monkeypatch.setattr(subprocess, "Popen", verboten)
    monkeypatch.setattr(subprocess, "run", verboten)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", verboten_async)
    for n in ("REALTIME_AUTH_ISSUER", "REALTIME_AUTH_JWKS_URL", "REALTIME_AUTH_GRANT_URL", "API_ACCESS_KEY",
              "KETTE_AGY_TAG_MAX", "KETTE_CODEX_TAG_MAX", "KETTE_CLAUDE_TAG_MAX", "KETTE_OPENAI_TAG_MAX",
              "KETTE_BUDGET_HOECHSTENS_S", ot.ANFRAGEN_ENV):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    monkeypatch.setenv(ot.GRENZE_ENV, "0.5")
    monkeypatch.setenv("KOSTENBUCH_DIR", str(tmp_path / "kostenbuch"))
    monkeypatch.setenv(k.KETTE_ENV, "openai_schluessel")
    monkeypatch.setattr(ot, "_monatsdeckel_greift", lambda: False)


def antwort(text="plan"):
    return {"id": "resp_1", "model": "gpt-6-luna", "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
            "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 100,
                      "output_tokens_details": {"reasoning_tokens": 10}, "total_tokens": 1100}}


class Netz:
    def __init__(self):
        self.anfragen, self.timeouts, self.antworten = [], [], []

    def install(self, monkeypatch):
        netz = self

        class Client:
            def __init__(self, *a, timeout=None, **kw_):
                netz.timeouts.append(timeout)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def post(self, url, json=None, headers=None):
                netz.anfragen.append((url, json))
                code, daten = netz.antworten.pop(0) if netz.antworten else (200, antwort())
                return httpx.Response(code, json=daten)

        monkeypatch.setattr(ot.httpx, "AsyncClient", Client)
        return self


@pytest.fixture
def netz(monkeypatch):
    return Netz().install(monkeypatch)


@pytest.fixture
def client():
    return TestClient(main.app, raise_server_exceptions=False)


# --- Gegenprobe: alter Stand rot, neuer gruen ---------------------------------------------------

def test_nur_openai_schluessel_in_der_kette(client, netz):
    """oneal: KI_KETTE nennt nur den Schluesselweg. Alt: 503 kette_aus."""
    r = client.post("/ai/kette", json={"prompt": "Plane", "system": "Planer", "budget_s": 120, "wege": [WEG]})
    assert r.status_code == 200, r.text
    d = r.json()
    assert (d["response"], d["routed_to"], d["model"]) == ("plan", "openai_schluessel", "gpt-6-luna")
    assert d["versucht"] == [{"weg": "openai_schluessel", "code": "ok"}]
    url, rumpf = netz.anfragen[0]
    assert url == ot.UPSTREAM_URL
    # Ohne max_tokens gilt in der Kette die Grenze des Planers, nicht 1000 wie bei /ai/openai.
    assert rumpf["max_output_tokens"] == 8000
    assert rumpf["instructions"] == "Planer" and rumpf["store"] is False
    # Zeitgrenze aus der Kettenfrist, nicht die festen 45 s.
    assert 45 < netz.timeouts[0] <= 120


def test_weg_im_rumpf_neben_abo_weg(client, netz, monkeypatch):
    """Alt: 422 fuer den ganzen Aufruf, weil der Weg unbekannt war."""
    monkeypatch.setenv(k.KETTE_ENV, "codex,openai_schluessel")

    async def codex_leer(prompt, model=None, api_key=None, request=None, x_api_key=None):
        raise HTTPException(status_code=429, detail={"error": "kontingent", "resets_at": None})
    monkeypatch.setattr(t, "chatgpt_endpoint", codex_leer)
    r = client.post("/ai/kette", json={"prompt": "Plane", "wege": [{"weg": "codex"}, WEG]})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["routed_to"] == "openai_schluessel"
    assert [v["code"] for v in d["versucht"]] == ["kontingent", "ok"]


def test_ausgabe_bis_8000_nur_in_der_kette(client, netz):
    r = client.post("/ai/kette", json={"prompt": "Plane", "max_tokens": 9000, "wege": [WEG]})
    assert r.status_code == 200, r.text
    assert netz.anfragen[0][1]["max_output_tokens"] == 8000
    assert "nicht_angewendet" not in r.json()     # max_tokens wirkt hier
    r = client.post("/ai/kette", json={"prompt": "Plane", "max_tokens": 2000, "wege": [WEG]})
    assert netz.anfragen[1][1]["max_output_tokens"] == 2000
    # /ai/openai und /ai/verarbeitung bleiben bei 4000.
    asyncio.run(ot.aufrufen("x", None, None, None, 8000))
    assert netz.anfragen[2][1]["max_output_tokens"] == ot.MAX_AUSGABE_TOKENS == 4000


def test_grosser_befund_ueber_40000_zeichen(client, netz):
    r = client.post("/ai/kette", json={"prompt": "b" * 60000, "wege": [WEG]})
    assert r.status_code == 200, r.text
    with pytest.raises(HTTPException) as e:          # ausserhalb der Kette unveraendert
        asyncio.run(ot.aufrufen("b" * 60000, None, None, None, None))
    assert e.value.detail["error"] == "prompt_zu_lang"


# --- Negativproben ------------------------------------------------------------------------------

def test_instanz_ohne_weg_lehnt_ab_ohne_rueckfall(client, netz, monkeypatch):
    """Kern: KI_KETTE ohne openai_schluessel. 403, kein Modellaufruf, kein anderer Weg."""
    monkeypatch.setenv(k.KETTE_ENV, "agy,codex,claude")
    r = client.post("/ai/kette", json={"prompt": "Plane", "wege": [WEG]})
    assert r.status_code == 403
    assert r.json()["detail"]["error"] == "weg_nicht_freigegeben"
    assert netz.anfragen == []


def test_kette_ohne_namen_nimmt_weg_nur_aus_ki_kette(client, netz, monkeypatch):
    """Nennt der Rumpf keinen Weg, laeuft openai_schluessel nur, weil KI_KETTE ihn fuehrt."""
    r = client.post("/ai/kette", json={"prompt": "Plane"})
    assert r.status_code == 200 and r.json()["routed_to"] == "openai_schluessel"


@pytest.mark.parametrize("wahl", [{"weg": "openai_schluessel", "model": "gpt-5.5"},
                                  {"weg": "openai_schluessel", "effort": "high"}])
def test_modell_und_effort_geprueft(client, netz, wahl):
    r = client.post("/ai/kette", json={"prompt": "Plane", "wege": [wahl]})
    assert r.status_code == 422
    assert netz.anfragen == []


def test_ohne_tagesgrenze_kein_aufruf(client, netz, monkeypatch):
    monkeypatch.delenv(ot.GRENZE_ENV)
    r = client.post("/ai/kette", json={"prompt": "Plane", "wege": [WEG]})
    assert r.status_code == 503
    d = r.json()["detail"]
    assert d["error"] == "cli_fehlt" and d["versucht"] == [{"weg": "openai_schluessel", "code": "fehlt"}]
    assert netz.anfragen == []


def test_ohne_schluessel_kein_aufruf(client, netz, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    r = client.post("/ai/kette", json={"prompt": "Plane", "wege": [WEG]})
    assert r.status_code == 503 and r.json()["detail"]["versucht"][0]["code"] == "fehlt"
    assert netz.anfragen == []


def test_tagesgrenze_erschoepft_429(client, netz, monkeypatch):
    monkeypatch.setenv(ot.GRENZE_ENV, "0.000001")
    r = client.post("/ai/kette", json={"prompt": "Plane", "wege": [WEG]})
    assert r.status_code == 429
    d = r.json()["detail"]
    assert d["error"] == "kontingent" and d["resets_at"]
    assert netz.anfragen == []


def test_schluessel_nie_in_der_antwort(client, netz):
    r = client.post("/ai/kette", json={"prompt": "Plane", "wege": [WEG]})
    assert KEY not in r.text
