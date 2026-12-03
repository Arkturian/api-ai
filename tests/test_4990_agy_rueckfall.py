"""#4990: Rueckfall innerhalb von agy, wenn die Gemini-Gruppe ihr Kontingent erschoepft hat.

Am echten Aufrufpfad (REST: /ai/gemini, /ai/claude ueber hydrogen, /ai/verarbeitung) mit einer
Attrappe fuer den agy-Lauf: Gemini-Modelle melden "Individual quota reached", Claude-Modelle
antworten. Kein Konto, kein Netz."""
import asyncio
import json
import subprocess
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

import main
from ai.routes import text_ai_routes as t
from ai.services import agy_rueckfall as ar
from ai.services import ki_wege as kw

QUOTA = "Individual quota reached. Please upgrade your subscription to increase your limits. Resets in 42h15m28s."
RUECKFALL = json.dumps({"gemini": ["claude-sonnet-5-5-{effort}"], "vorgabe": ["claude-sonnet-5-5-low"]})


@pytest.fixture(autouse=True)
def umgebung(monkeypatch, tmp_path):
    def verboten(*a, **k):
        raise AssertionError("CLI gestartet")

    async def verboten_async(*a, **k):
        raise AssertionError("CLI gestartet")
    monkeypatch.setattr(subprocess, "Popen", verboten)
    monkeypatch.setattr(subprocess, "run", verboten)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", verboten_async)
    for n in ("REALTIME_AUTH_ISSUER", "REALTIME_AUTH_JWKS_URL", "REALTIME_AUTH_GRANT_URL", "API_ACCESS_KEY",
              "CLAUDE_ROUTE", "GEMINI_FORWARD_URL", "AGY_RUN_AS_USER", ar.ENV, "KI_KETTE",
              "KETTE_AGY_TAG_MAX", "CLAUDE_ROUTE_HYDROGEN_TAG_MAX"):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("REALTIME_GRANT_SERVICE_KEY", "dienst")
    monkeypatch.setenv("VERBRAUCH_DIR", str(tmp_path / "verbrauch"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setenv("CLI_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(kw.shutil, "which", lambda n: f"/usr/local/bin/{n}")


@pytest.fixture
def client():
    return TestClient(main.app, raise_server_exceptions=False)


@pytest.fixture
def agy(monkeypatch):
    class Agy:
        modelle = []
        claude_leer = False
        gemini_leer = True
        gemini_kaputt = False

    def lauf(cmd, env=None, timeout=300, cwd="/", input=None, phasen=None):
        assert cmd[0] == "agy", cmd
        m = cmd[cmd.index("--model") + 1] if "--model" in cmd else None
        Agy.modelle.append(m)
        leer = Agy.claude_leer if (m or "").startswith("claude") else Agy.gemini_leer
        if Agy.gemini_kaputt and not (m or "").startswith("claude"):
            return subprocess.CompletedProcess(cmd, 1, "", "agy: interner Fehler")
        if leer:
            out = json.dumps({"status": "ERROR", "error": QUOTA, "response": ""})
        else:
            out = json.dumps({"status": "SUCCESS", "response": "pong",
                              "usage": {"input_tokens": 10, "output_tokens": 2}})
        return subprocess.CompletedProcess(cmd, 0, out, "")
    monkeypatch.setattr(t, "_run_cli_with_pgid", lauf)
    return Agy


def _gemini(client, modell="gemini-4-hydrogen-low"):
    return client.post("/ai/gemini", json={"prompt": "x", "model": modell})


def test_ohne_konfiguration_wie_bisher(client, agy):
    r = _gemini(client)
    assert r.status_code == 502 and r.json()["detail"]["error"] == "kontingent", r.text
    assert agy.modelle == ["gemini-4-hydrogen-low"]


def test_rueckfall_auf_claude_in_agy(client, agy, monkeypatch):
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    r = _gemini(client)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["response"] == "pong" and d["model"] == "claude-sonnet-5-5-low"
    assert d["model_fallback"] is True and d["model_requested"] == "gemini-4-hydrogen-low"
    rf = d["modell_rueckfall"]
    assert rf["von"] == "gemini-4-hydrogen-low" and rf["nach"] == "claude-sonnet-5-5-low"
    assert rf["grund"] == "kontingent"
    bis = datetime.fromisoformat(rf["bis"])
    assert timedelta(hours=42) < bis - datetime.now().astimezone() < timedelta(hours=43)
    assert agy.modelle == ["gemini-4-hydrogen-low", "claude-sonnet-5-5-low"]


def test_zweiter_aufruf_gleich_rueckfall(client, agy, monkeypatch):
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    _gemini(client)
    agy.modelle.clear()
    r = _gemini(client, "gemini-4-hydrogen-high")
    assert r.status_code == 200, r.text
    assert r.json()["modell_rueckfall"]["grund"] == "kontingent_vermerkt"
    assert agy.modelle == ["claude-sonnet-5-5-high"]          # Stufe uebernommen, Gemini nicht erneut


def test_nach_dem_reset_wieder_gemini(client, agy, monkeypatch):
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    _gemini(client)
    p = ar._pfad()
    d = json.loads(p.read_text())
    d["gemini"]["bis"] = (datetime.now().astimezone() - timedelta(minutes=1)).isoformat()
    p.write_text(json.dumps(d))
    agy.modelle.clear()
    _gemini(client)
    assert agy.modelle[0] == "gemini-4-hydrogen-low"


def test_rueckfall_auch_leer(client, agy, monkeypatch):
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    agy.claude_leer = True
    r = _gemini(client)
    assert r.status_code == 502, r.text
    d = r.json()["detail"]
    assert d["error"] == "kontingent" and d["rueckfall_versucht"] == ["claude-sonnet-5-5-low"]
    agy.modelle.clear()
    r = _gemini(client)
    assert r.status_code == 502 and agy.modelle == []          # beide vermerkt: kein Lauf


def test_kaputte_konfiguration_kein_rueckfall(client, agy, monkeypatch):
    monkeypatch.setenv(ar.ENV, "{kein json")
    assert _gemini(client).status_code == 502
    assert agy.modelle == ["gemini-4-hydrogen-low"]


def test_ohne_modell_gruppe_vorgabe(client, agy, monkeypatch):
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    r = client.post("/ai/gemini", json={"prompt": "x"})
    assert r.status_code == 200, r.text
    assert r.json()["modell_rueckfall"]["von"] == "agy-vorgabe"
    assert agy.modelle == [None, "claude-sonnet-5-5-low"]


def test_claude_ueber_hydrogen(client, agy, monkeypatch):
    """n8n-Mail-Analyse: /ai/claude mit CLAUDE_ROUTE=hydrogen stand mit 502."""
    monkeypatch.setenv("CLAUDE_ROUTE", "hydrogen")
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    r = client.post("/ai/claude", json={"prompt": "x"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["routed_to"] == "agy" and d["modell_rueckfall"]["nach"].startswith("claude-sonnet-5-5")


def test_verarbeitung_trotz_gesperrtem_agy(client, agy, monkeypatch):
    """conversation-api/issue-api: /ai/verarbeitung uebersprang agy (gesperrt) und gab 429."""
    monkeypatch.setenv("KI_VERARBEITUNG", json.dumps({"anbieter": "hydrogen", "modell": "gemini-4-hydrogen-low"}))
    kw.ausgang("agy", "kontingent", (datetime.now().astimezone() + timedelta(days=4)).isoformat())
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    r = client.post("/ai/verarbeitung", json={"prompt": "Ordne ein: Login kaputt"})
    assert r.status_code == 200, r.text
    assert "claude-sonnet-5-5-low" in agy.modelle


def test_verarbeitung_ohne_rueckfall_weiter_429(client, agy, monkeypatch):
    monkeypatch.setenv("KI_VERARBEITUNG", json.dumps({"anbieter": "hydrogen", "modell": "gemini-4-hydrogen-low"}))
    kw.ausgang("agy", "kontingent", (datetime.now().astimezone() + timedelta(days=4)).isoformat())
    r = client.post("/ai/verarbeitung", json={"prompt": "Ordne ein: Login kaputt"})
    assert r.status_code == 429, r.text
    assert agy.modelle == []


def test_wege_zeigt_rueckfall(client, agy, monkeypatch):
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    _gemini(client)
    w = client.get("/ai/wege", headers={"X-API-KEY": "dienst"}).json()["wege"]["agy"]
    assert w["rueckfall"]["gemini"] == ["claude-sonnet-5-5-{effort}"]
    assert "gemini" in w["gruppen_erschoepft"]


def test_verarbeitung_traegt_den_vermerk(client, agy, monkeypatch):
    """Zweitpruefung M1: /ai/verarbeitung baute eine eigene Antwort ohne modell_rueckfall."""
    monkeypatch.setenv("KI_VERARBEITUNG", json.dumps({"anbieter": "hydrogen", "modell": "gemini-4-hydrogen-low"}))
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    r = client.post("/ai/verarbeitung", json={"prompt": "Ordne ein: Login kaputt"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["model_fallback"] is True and d["modell"] == "claude-sonnet-5-5-low"
    assert d["modell_rueckfall"]["von"] == "gemini-4-hydrogen-low"


def test_probe_bringt_gemini_zurueck(client, agy, monkeypatch):
    """Zweitpruefung N1: Kommt das Kontingent frueher zurueck (oder ein anderes Konto), nimmt
    der Weg nach der naechsten Probe wieder Gemini, nicht erst am gemeldeten Reset."""
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    _gemini(client)                                      # vermerkt bis +42 h
    agy.gemini_leer = False                              # Kontingent wieder da
    agy.modelle.clear()
    _gemini(client)
    assert agy.modelle == ["claude-sonnet-5-5-low"]      # vor der Probe: gleich Rueckfall
    p = ar._pfad()
    d = json.loads(p.read_text())
    d["gemini"]["probe_ab"] = (datetime.now().astimezone() - timedelta(seconds=1)).isoformat()
    p.write_text(json.dumps(d))
    agy.modelle.clear()
    r = _gemini(client)
    assert r.status_code == 200 and r.json().get("modell_rueckfall") is None, r.text
    assert agy.modelle == ["gemini-4-hydrogen-low"]
    assert "gemini" not in json.loads(p.read_text())     # Vermerk aufgehoben
    agy.modelle.clear()
    _gemini(client)
    assert agy.modelle == ["gemini-4-hydrogen-low"]


def test_probe_nur_ein_aufrufer_je_fenster(agy, monkeypatch):
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    ar.vermerken("gemini-4-hydrogen-low", None)
    p = ar._pfad()
    d = json.loads(p.read_text())
    d["gemini"]["probe_ab"] = (datetime.now().astimezone() - timedelta(seconds=1)).isoformat()
    p.write_text(json.dumps(d))
    assert ar.probe_jetzt("gemini-4-hydrogen-high") is True
    assert ar.probe_jetzt("gemini-4-hydrogen-low") is False


def test_bis_hat_eine_obergrenze(monkeypatch):
    bis = ar.vermerken("gemini-4-hydrogen-low", (datetime.now().astimezone() + timedelta(days=40)).isoformat())
    assert datetime.fromisoformat(bis) - datetime.now().astimezone() <= timedelta(days=8, seconds=5)


def test_probe_mit_anderem_fehler_bedient_der_rueckfall(client, agy, monkeypatch):
    """Nachpruefung Cloud-worker2: Scheitert die Probe nicht am Kontingent (CLI-Fehler,
    Zeitueberschreitung), bekam der Aufrufer den Fehler, obwohl der Rueckfall ihn bedienen kann."""
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    _gemini(client)                                      # vermerkt
    p = ar._pfad()
    d = json.loads(p.read_text())
    d["gemini"]["probe_ab"] = (datetime.now().astimezone() - timedelta(seconds=1)).isoformat()
    p.write_text(json.dumps(d))
    agy.gemini_leer = False
    agy.gemini_kaputt = True
    agy.modelle.clear()
    r = _gemini(client)
    assert r.status_code == 200, r.text
    assert r.json()["modell_rueckfall"]["grund"] == "kontingent_vermerkt"
    assert agy.modelle == ["gemini-4-hydrogen-low", "claude-sonnet-5-5-low"]
    assert "gemini" in json.loads(p.read_text())         # Vermerk bleibt
