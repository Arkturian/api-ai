"""#5044: Untergrenze fuer Claude in agy, codex als Rueckfallziel, Kette ohne agy-Rueckfall.

Cloud 15bc6390: Faellt der Claude-Wochenrest in agy unter 25 %, nimmt der Rueckfall der Dienste
kein Claude mehr, sondern codex im ChatGPT-Abo. Unbekannter Fuellstand = nicht nehmen.
Am echten Aufrufpfad (REST /ai/gemini, /ai/claude ueber hydrogen, /ai/kette, /ai/verarbeitung),
agy-Lauf und codex als Attrappe. Kein Konto, kein Netz."""
import asyncio
import json
import subprocess
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

import main
from ai.routes import text_ai_routes as t
from ai.services import agy_fuellstand as af
from ai.services import agy_rueckfall as ar
from ai.services import ki_wege as kw

QUOTA = "Individual quota reached. Please upgrade your subscription to increase your limits. Resets in 42h15m28s."
RUECKFALL = json.dumps({"gemini": ["claude-sonnet-5-5-{effort}", "codex"], "vorgabe": ["claude-sonnet-5-5-low", "codex"]})
GRENZE = json.dumps({"claude": 0.25})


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
              "CLAUDE_ROUTE", "GEMINI_FORWARD_URL", "GEMINI_KERN_URL", "AGY_RUN_AS_USER", ar.ENV,
              "AGY_RUECKFALL_UNTERGRENZE", "AGY_FUELLSTAND_QUELLE", "AGY_FUELLSTAND_TAKT_S", "AGY_FUELLSTAND_HOECHSTENS_ALT_S", "KI_KETTE", "KI_VERARBEITUNG",
              "KETTE_AGY_TAG_MAX", "KETTE_CODEX_TAG_MAX", "CLAUDE_ROUTE_HYDROGEN_TAG_MAX"):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("REALTIME_GRANT_SERVICE_KEY", "dienst")
    monkeypatch.setenv("VERBRAUCH_DIR", str(tmp_path / "verbrauch"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setenv("CLI_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(kw.shutil, "which", lambda n: f"/usr/local/bin/{n}")
    af._zurueck()
    yield
    af._zurueck()


@pytest.fixture
def client():
    return TestClient(main.app, raise_server_exceptions=False)


@pytest.fixture
def agy(monkeypatch):
    class Agy:
        modelle = []
        codex = []
        claude_leer = False

    def lauf(cmd, env=None, timeout=300, cwd="/", input=None, phasen=None):
        assert cmd[0] == "agy", cmd
        m = cmd[cmd.index("--model") + 1] if "--model" in cmd else None
        Agy.modelle.append(m)
        leer = Agy.claude_leer if (m or "").startswith("claude") else True     # Gemini ist leer
        out = (json.dumps({"status": "ERROR", "error": QUOTA, "response": ""}) if leer else
               json.dumps({"status": "SUCCESS", "response": "pong", "usage": {"input_tokens": 10, "output_tokens": 2}}))
        return subprocess.CompletedProcess(cmd, 0, out, "")

    async def codex(prompt, model=None, api_key=None, request=None, x_api_key=None):
        Agy.codex.append({"model": model, "prompt_model": prompt.model, "tools": prompt.tools})
        return t.AIResponse(response="codex-pong", model=model or "gpt-6.1-terra")
    monkeypatch.setattr(t, "_run_cli_with_pgid", lauf)
    monkeypatch.setattr(t, "chatgpt_endpoint", codex)
    Agy.modelle = []
    Agy.codex = []
    return Agy


def _quelle(tmp_path, monkeypatch, rest, alter_s=60):
    stand = (datetime.now(timezone.utc) - timedelta(seconds=alter_s)).strftime("%Y-%m-%dT%H:%M:%SZ")
    p = tmp_path / "fuellstand.json"
    p.write_text(json.dumps({"stand_at": stand, "gruppen": {"claude": {"wochenrest": rest}}}))
    monkeypatch.setenv("AGY_FUELLSTAND_QUELLE", str(p))
    return p


def _gemini(client, modell="gemini-4-hydrogen-low"):
    return client.post("/ai/gemini", json={"prompt": "x", "model": modell})


def _claude_lief(agy):
    return any((m or "").startswith("claude") for m in agy.modelle)


# ---------------------------------------------------------------- Untergrenze

def test_ohne_untergrenze_wie_bisher_claude(client, agy, monkeypatch):
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    r = _gemini(client)
    assert r.status_code == 200, r.text
    assert r.json()["model"] == "claude-sonnet-5-5-low" and agy.codex == []


def test_ohne_quelle_kein_claude_sondern_codex(client, agy, monkeypatch):
    """Grenze gesetzt, Fuellstand unbekannt: schuetzen, nicht raten."""
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    monkeypatch.setenv("AGY_RUECKFALL_UNTERGRENZE", GRENZE)
    r = _gemini(client)
    assert r.status_code == 200, r.text
    d = r.json()
    assert not _claude_lief(agy), agy.modelle
    assert d["response"] == "codex-pong"
    assert d["modell_rueckfall"]["nach"] == "codex:gpt-6.1-terra"
    u = d["modell_rueckfall"]["uebersprungen"][0]
    assert u["grund"] == "untergrenze" and u["gruppe"] == "claude" and u["wochenrest"] is None
    assert agy.codex == [{"model": None, "prompt_model": None, "tools": False}]   # Vorgabe der Instanz


def test_ueber_der_grenze_claude(client, agy, monkeypatch, tmp_path):
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    monkeypatch.setenv("AGY_RUECKFALL_UNTERGRENZE", GRENZE)
    _quelle(tmp_path, monkeypatch, 0.8196)
    r = _gemini(client)
    assert r.status_code == 200, r.text
    assert r.json()["model"] == "claude-sonnet-5-5-low" and agy.codex == []


def test_unter_der_grenze_codex(client, agy, monkeypatch, tmp_path):
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    monkeypatch.setenv("AGY_RUECKFALL_UNTERGRENZE", GRENZE)
    _quelle(tmp_path, monkeypatch, 0.24)
    r = _gemini(client)
    assert r.status_code == 200, r.text
    assert not _claude_lief(agy) and r.json()["modell_rueckfall"]["uebersprungen"][0]["wochenrest"] == 0.24


def test_genau_auf_der_grenze_claude(client, agy, monkeypatch, tmp_path):
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    monkeypatch.setenv("AGY_RUECKFALL_UNTERGRENZE", GRENZE)
    _quelle(tmp_path, monkeypatch, 0.25)
    assert _gemini(client).json()["model"] == "claude-sonnet-5-5-low"


def test_alter_stand_gilt_nicht(client, agy, monkeypatch, tmp_path):
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    monkeypatch.setenv("AGY_RUECKFALL_UNTERGRENZE", GRENZE)
    _quelle(tmp_path, monkeypatch, 0.9, alter_s=3 * 3600)
    r = _gemini(client)
    assert r.status_code == 200 and not _claude_lief(agy)


def test_kaputte_quelle_gilt_als_unbekannt(client, agy, monkeypatch, tmp_path):
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    monkeypatch.setenv("AGY_RUECKFALL_UNTERGRENZE", GRENZE)
    p = tmp_path / "f.json"
    p.write_text("{kaputt")
    monkeypatch.setenv("AGY_FUELLSTAND_QUELLE", str(p))
    r = _gemini(client)
    assert r.status_code == 200 and not _claude_lief(agy)


def test_claude_ueber_hydrogen_unter_grenze(client, agy, monkeypatch):
    """n8n-Weg: /ai/claude mit CLAUDE_ROUTE=hydrogen."""
    monkeypatch.setenv("CLAUDE_ROUTE", "hydrogen")
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    monkeypatch.setenv("AGY_RUECKFALL_UNTERGRENZE", GRENZE)
    r = client.post("/ai/claude", json={"prompt": "x"})
    assert r.status_code == 200, r.text
    assert not _claude_lief(agy) and r.json()["modell_rueckfall"]["nach"].startswith("codex:")


def test_verarbeitung_unter_grenze_codex(client, agy, monkeypatch):
    """conversation-api/issue-api: einziger Weg agy, der Rueckfall bleibt, aber ohne Claude."""
    monkeypatch.setenv("KI_VERARBEITUNG", json.dumps({"anbieter": "hydrogen", "modell": "gemini-4-hydrogen-low"}))
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    monkeypatch.setenv("AGY_RUECKFALL_UNTERGRENZE", GRENZE)
    r = client.post("/ai/verarbeitung", json={"prompt": "Ordne ein: Login kaputt"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["text"] == "codex-pong" and d["modell_rueckfall"]["nach"].startswith("codex:")
    assert not _claude_lief(agy)


def test_codex_gesperrt_und_claude_unter_grenze_502(client, agy, monkeypatch):
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    monkeypatch.setenv("AGY_RUECKFALL_UNTERGRENZE", GRENZE)
    kw.ausgang("codex", "kontingent", (datetime.now().astimezone() + timedelta(hours=3)).isoformat())
    r = _gemini(client)
    assert r.status_code == 502, r.text
    d = r.json()["detail"]
    assert d["error"] == "kontingent"
    assert [u["grund"] for u in d["uebersprungen"]] == ["untergrenze", "kontingent"]
    assert agy.codex == [] and not _claude_lief(agy)


def test_kaputte_grenze_laut_und_ohne_wirkung(monkeypatch, caplog):
    monkeypatch.setenv("AGY_RUECKFALL_UNTERGRENZE", '{"claude": 25}')
    assert ar.untergrenzen() == {}
    assert "ungueltig" in caplog.text
    monkeypatch.setenv("AGY_RUECKFALL_UNTERGRENZE", "{kaputt")
    assert ar.untergrenzen() == {}


def test_codex_ziel_mit_modell(monkeypatch):
    monkeypatch.setenv(ar.ENV, json.dumps({"gemini": ["codex:gpt-6.1-terra", "codex", "codex:", "codex:Böse"]}))
    assert ar.plan() == {"gemini": ["codex:gpt-6.1-terra", "codex"]}
    assert ar.codex_modell("codex:gpt-6.1-terra") == "gpt-6.1-terra" and ar.codex_modell("codex") is None


def test_wege_zeigt_grenze_und_fuellstand(client, agy, monkeypatch, tmp_path):
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    monkeypatch.setenv("AGY_RUECKFALL_UNTERGRENZE", GRENZE)
    _quelle(tmp_path, monkeypatch, 0.5)
    _gemini(client)
    w = client.get("/ai/wege", headers={"X-API-KEY": "dienst"}).json()["wege"]["agy"]
    assert w["untergrenze"] == {"claude": 0.25}
    assert w["fuellstand"]["gruppen"] == {"claude": 0.5} and w["fuellstand"]["quelle_gesetzt"] is True


# ---------------------------------------------------------------- Kette

def test_kette_ueberspringt_den_agy_rueckfall(client, agy, monkeypatch, tmp_path):
    """project-api: /ai/kette landete ueber den agy-Rueckfall in Claude, statt zum codex-Schritt
    der Kette weiterzugehen (knapp die Haelfte des Claude-Verbrauchs, 03./04.12.)."""
    monkeypatch.setenv("KI_KETTE", "agy,codex,claude")
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    _quelle(tmp_path, monkeypatch, 0.9)                      # Claude waere erlaubt
    r = client.post("/ai/kette", json={"prompt": "x"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["routed_to"] == "codex", d
    assert not _claude_lief(agy), agy.modelle
    assert ar.OHNE_RUECKFALL.get() is False                  # Schalter nach der Kette zurueck


def test_kette_nur_agy_behaelt_den_rueckfall(client, agy, monkeypatch):
    monkeypatch.setenv("KI_KETTE", "agy")
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    r = client.post("/ai/kette", json={"prompt": "x"})
    assert r.status_code == 200, r.text
    assert r.json()["model"] == "claude-sonnet-5-5-low"


def test_ok_false_gilt_als_unbekannt(client, agy, monkeypatch, tmp_path):
    """Login: Anmeldung abgelaufen oder Google-Fehler -> ok:false mit grund, ohne Gruppen."""
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    monkeypatch.setenv("AGY_RUECKFALL_UNTERGRENZE", GRENZE)
    p = tmp_path / "f.json"
    stand = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    p.write_text(json.dumps({"stand_at": stand, "ok": False, "grund": "anmeldung_abgelaufen",
                             "gruppen": {"claude": {"wochenrest": 0.9}}}))
    monkeypatch.setenv("AGY_FUELLSTAND_QUELLE", str(p))
    r = _gemini(client)
    assert r.status_code == 200 and not _claude_lief(agy)


def test_kette_fragt_vermerkt_leere_gruppe_nicht(client, agy, monkeypatch):
    """Am Kern 04.12.: /ai/kette rief agy trotz Vermerk auf und holte sich die Ablehnung."""
    monkeypatch.setenv("KI_KETTE", "agy,codex,claude")
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    ar.vermerken("gemini-4-hydrogen-low", (datetime.now().astimezone() + timedelta(days=3)).isoformat())
    r = client.post("/ai/kette", json={"prompt": "x"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["routed_to"] == "codex" and agy.modelle == [], agy.modelle
    assert d["versucht"][0] == {"weg": "agy", "code": "kontingent", "uebersprungen": True}
