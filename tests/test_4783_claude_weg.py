"""#4783: Claude-Abo der Instanz als Textweg.

- KI_VERARBEITUNG=claude: nur der Claude-Weg, Vorgabe haiku, kein Opus, kein Rueckfall.
- /ai/wege zeigt `claude` (Anmeldung im CLAUDE_CONFIG_DIR, letzter Ausgang).
- Kontingent: die Rueckkehrzeit der Claude-CLI kommt als ISO-8601, die Kette sperrt
  den Weg nur bis dahin statt 24 h.
Am echten Aufrufpfad (REST) und ohne Zugangsdaten; die CLI selbst startet nie.
"""
import asyncio
import json
import subprocess
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
from ai.routes import text_ai_routes as t
from ai.services import kette as k
from ai.services import ki_wege as kw
from ai.services import verarbeitung as v

WIEN = ZoneInfo("Europe/Vienna")


@pytest.fixture(autouse=True)
def umgebung(monkeypatch, tmp_path):
    def verboten(*a, **kw_):
        raise AssertionError("CLI gestartet")

    async def verboten_async(*a, **kw_):
        raise AssertionError("CLI gestartet")
    monkeypatch.setattr(subprocess, "Popen", verboten)
    monkeypatch.setattr(subprocess, "run", verboten)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", verboten_async)
    for n in ("API_ACCESS_KEY", "KETTE_AGY_TAG_MAX", "KETTE_CODEX_TAG_MAX", "KETTE_CLAUDE_TAG_MAX",
              "KETTE_BUDGET_HOECHSTENS_S", "CLAUDE_ROUTE", "REALTIME_AUTH_ISSUER", "REALTIME_AUTH_JWKS_URL",
              "REALTIME_AUTH_GRANT_URL", "GEMINI_FORWARD_URL", "AGY_RUN_AS_USER", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("VERBRAUCH_DIR", str(tmp_path / "verbrauch"))
    monkeypatch.setenv("REALTIME_GRANT_SERVICE_KEY", "dienst")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setenv("CLI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv(k.KETTE_ENV, "agy,codex,claude")
    monkeypatch.setattr(kw.shutil, "which", lambda n: f"/usr/local/bin/{n}")


@pytest.fixture
def client():
    return TestClient(main.app, raise_server_exceptions=False)


def anmeldung(tmp_path, **oauth):
    d = tmp_path / "claude"
    d.mkdir(exist_ok=True)
    o = {"accessToken": "a", "refreshToken": "r", "expiresAt": int((datetime.now().timestamp() + 3600) * 1000),
         "subscriptionType": "pro"}
    o.update(oauth)
    (d / ".credentials.json").write_text(json.dumps({"claudeAiOauth": o}))


# --------------------------------------------------------------- Verarbeitung

class Aufrufe:
    def __init__(self, monkeypatch):
        self.liste = []
        self.plan = {}

        def lauf(weg, model):
            self.liste.append((weg, model))
            aus = self.plan.get(weg, "antwort")
            if isinstance(aus, BaseException):
                raise aus
            return t.AIResponse(response=aus, model=model or weg)

        async def agy(prompt, model=None, api_key=None, request=None):
            return lauf("agy", model)

        async def codex(prompt, model=None, api_key=None, request=None, x_api_key=None):
            return lauf("codex", model)

        async def claude(prompt, model=None, api_key="placeholder", direkt=False):
            return lauf("claude", model)
        monkeypatch.setattr(t, "gemini_endpoint", agy)
        monkeypatch.setattr(t, "chatgpt_endpoint", codex)
        monkeypatch.setattr(t, "_claude_mit_rechten", claude)

    @property
    def wege(self):
        return [a[0] for a in self.liste]


@pytest.fixture
def auf(monkeypatch):
    return Aufrufe(monkeypatch)


def _verarbeiten(client):
    return client.post("/ai/verarbeitung", json={"prompt": "Ordne ein: Login kaputt"})


def test_claude_nur_claude_mit_haiku(client, auf, monkeypatch):
    monkeypatch.setenv(v.ENV, "claude")
    r = _verarbeiten(client)
    assert r.status_code == 200, r.text
    d = r.json()
    assert auf.liste == [("claude", "haiku")]
    assert (d["anbieter"], d["weg"], d["text"]) == ("claude", "claude", "antwort")


def test_claude_sonnet_erlaubt(client, auf, monkeypatch):
    monkeypatch.setenv(v.ENV, '{"anbieter": "claude", "modell": "sonnet"}')
    assert _verarbeiten(client).status_code == 200
    assert auf.liste == [("claude", "sonnet")]


@pytest.mark.parametrize("modell", ["opus", "claude-opus-5-5", "fable"])
def test_claude_ohne_opus(client, auf, monkeypatch, modell):
    monkeypatch.setenv(v.ENV, json.dumps({"anbieter": "claude", "modell": modell}))
    r = _verarbeiten(client)
    assert r.status_code == 503
    assert (r.json()["detail"]["error"], r.json()["detail"]["grund"]) == ("verarbeitung_konfig_ungueltig",
                                                                          "modell_ungueltig")
    assert auf.liste == []


def test_claude_faellt_nie_auf_einen_anderen_weg(client, auf, monkeypatch):
    monkeypatch.setenv(v.ENV, "claude")
    auf.plan["claude"] = HTTPException(status_code=503, detail={"error": "claude_account_unavailable",
                                                                "grund": "kein_konto"})
    r = _verarbeiten(client)
    assert r.status_code == 503
    assert auf.wege == ["claude"]


# --------------------------------------------------------------- /ai/wege

def _wege(client, monkeypatch):
    monkeypatch.setattr(main, "_cli_status", lambda n: {"ok": True, "auth": {"ok": True}})
    monkeypatch.setattr(kw, "agy", lambda: kw._weg("angemeldet"))
    r = client.get("/ai/wege", headers={"X-API-KEY": "dienst"})
    assert r.status_code == 200, r.text
    return r.json()["wege"]


def test_wege_ohne_anmeldung(client, monkeypatch):
    assert _wege(client, monkeypatch)["claude"]["zustand"] == "nicht_angemeldet"


def test_wege_ohne_cli(client, monkeypatch, tmp_path):
    anmeldung(tmp_path)
    monkeypatch.setattr(kw.shutil, "which", lambda n: None)
    assert _wege(client, monkeypatch)["claude"]["zustand"] == "fehlt"


def test_wege_angemeldet_und_abgelaufener_zugriff(client, monkeypatch, tmp_path):
    anmeldung(tmp_path)
    assert _wege(client, monkeypatch)["claude"]["zustand"] == "angemeldet"
    anmeldung(tmp_path, expiresAt=1000)
    w = _wege(client, monkeypatch)["claude"]
    assert (w["zustand"], w.get("grund")) == ("angemeldet", "access_token_abgelaufen")


def test_wege_kein_konto(client, monkeypatch, tmp_path):
    (tmp_path / "claude").mkdir()
    (tmp_path / "claude" / ".credentials.json").write_text(json.dumps({"agentosNoAccount": True, "reason": "x"}))
    w = _wege(client, monkeypatch)["claude"]
    assert (w["zustand"], w.get("grund")) == ("nicht_angemeldet", "kein_konto")


def test_wege_zeigt_kein_token(client, monkeypatch, tmp_path):
    anmeldung(tmp_path, accessToken="GEHEIM-A", refreshToken="GEHEIM-R")
    assert "GEHEIM" not in json.dumps(_wege(client, monkeypatch))


# --------------------------------------------------------------- echter Claude-Pfad

@pytest.fixture
def cli(monkeypatch):
    class Cli:
        rc, aus, err = 0, "", ""

    def lauf(cmd, env=None, timeout=300, cwd="/", input=None, phasen=None):
        assert "ANTHROPIC_API_KEY" not in (env or {})
        return subprocess.CompletedProcess(cmd, Cli.rc, Cli.aus, Cli.err)
    monkeypatch.setattr(t, "_run_cli_with_pgid", lauf)
    return Cli


def _kette_claude(client, monkeypatch):
    # Nur der Claude-Weg, wie auf einer Instanz mit nur dem Claude-Abo.
    monkeypatch.setenv(k.KETTE_ENV, "claude")
    return client.post("/ai/kette", json={"prompt": "x"})


def test_erfolg_macht_claude_ok(client, monkeypatch, tmp_path, cli):
    anmeldung(tmp_path)
    cli.aus = json.dumps({"type": "result", "is_error": False, "result": "pong",
                          "usage": {"input_tokens": 1, "output_tokens": 1}})
    r = _kette_claude(client, monkeypatch)
    assert r.status_code == 200, r.text
    w = _wege(client, monkeypatch)["claude"]
    assert w["zustand"] == "ok" and w["letzter_erfolg"]


def test_kontingent_sperrt_nur_bis_zur_rueckkehr(client, monkeypatch, tmp_path, cli):
    anmeldung(tmp_path)
    cli.rc = 1
    cli.aus = json.dumps({"type": "result", "is_error": True,
                          "result": "5-hour limit reached ∙ resets 3am (Europe/Vienna)"})
    r = _kette_claude(client, monkeypatch)
    assert r.status_code in (429, 503), r.text
    gesperrt, bis = kw.gesperrt("claude")
    assert gesperrt and bis
    ziel = datetime.fromisoformat(bis)
    jetzt = datetime.now(WIEN)
    assert ziel.astimezone(WIEN).hour == 3 and timedelta(0) < ziel - jetzt <= timedelta(days=1)
    assert _wege(client, monkeypatch)["claude"]["zustand"] == "kontingent"


# --------------------------------------------------------------- Rueckkehrzeit lesen

J = datetime(2026, 12, 2, 16, 40, tzinfo=WIEN)   # Mittwoch


@pytest.mark.parametrize("text,soll", [
    ("You've hit your limit · resets 3pm (Europe/Vienna)", "2026-12-03T15:00:00+01:00"),
    ("5-hour limit reached ∙ resets 9pm", "2026-12-02T21:00:00+01:00"),
    ("Weekly limit reached · resets Mon 9am (Europe/Vienna)", "2026-12-07T09:00:00+01:00"),
    ("limit reached, resets Dec 4, 2:30pm (UTC)", "2026-12-04T14:30:00+00:00"),
    ("limit reached, resets 21:15", "2026-12-02T21:15:00+01:00"),
    ("resets 12am", "2026-12-03T00:00:00+01:00"),
    ("try again in 3 hours", "2026-12-02T19:40:00+01:00"),
    ("hit your limit", None),
    ("resets 13pm", None),
])
def test_claude_resets_aus(text, soll):
    assert kw.claude_resets_aus(text, J) == soll


def test_claude_resets_unix_zeit():
    bis = kw.claude_resets_aus("Claude AI usage limit reached|1796220000")
    assert datetime.fromisoformat(bis).timestamp() == 1796220000


# --------------------------------------------------------------- Tagesdeckel aus der Config-API

def schnappschuss(tmp_path, monkeypatch, **werte):
    p = tmp_path / "schnappschuss-api-ai.json"
    p.write_text(json.dumps({"format": 1, "dienst": "api-ai", "werte": werte}))
    monkeypatch.setenv("AGENTOS_CONFIG_DATEI", str(p))


def _claude_ok(tmp_path, cli):
    anmeldung(tmp_path)
    cli.aus = json.dumps({"type": "result", "is_error": False, "result": "pong",
                          "usage": {"input_tokens": 1, "output_tokens": 1}})


def test_deckel_aus_schnappschuss_schlaegt_umgebung(client, monkeypatch, tmp_path, cli):
    """ki.claude_tagesgrenze kommt als Text ("1") und gilt vor KETTE_CLAUDE_TAG_MAX."""
    _claude_ok(tmp_path, cli)
    monkeypatch.setenv("KETTE_CLAUDE_TAG_MAX", "100")
    schnappschuss(tmp_path, monkeypatch, **{"ki.claude_tagesgrenze": "1"})
    assert _kette_claude(client, monkeypatch).status_code == 200
    r = _kette_claude(client, monkeypatch)
    assert r.status_code == 429, r.text


def test_deckel_ohne_schluessel_gilt_umgebung(client, monkeypatch, tmp_path, cli):
    _claude_ok(tmp_path, cli)
    monkeypatch.setenv("KETTE_CLAUDE_TAG_MAX", "1")
    schnappschuss(tmp_path, monkeypatch, **{"ton.modus": "aus"})
    assert _kette_claude(client, monkeypatch).status_code == 200
    assert _kette_claude(client, monkeypatch).status_code == 429


@pytest.mark.parametrize("roh", ["x", "-1", "1.5", "0", 0, True])
def test_deckel_ungueltig_gilt_vorgabe(monkeypatch, tmp_path, roh):
    """Die Config-API liefert nur ganze Zahlen ab 1; 0 im Schnappschuss oeffnet den Deckel nicht."""
    monkeypatch.setenv("KETTE_CLAUDE_TAG_MAX", "1")
    schnappschuss(tmp_path, monkeypatch, **{"ki.claude_tagesgrenze": roh})
    assert k.deckel("claude") == ("kette_claude", 100)


def test_deckel_null_nur_ueber_umgebung(monkeypatch, tmp_path):
    monkeypatch.setenv("KETTE_CLAUDE_TAG_MAX", "0")
    schnappschuss(tmp_path, monkeypatch, **{"ton.modus": "aus"})
    assert k.deckel("claude") == ("kette_claude", 0)


def test_andere_wege_lesen_den_schluessel_nicht(monkeypatch, tmp_path):
    monkeypatch.setenv("KETTE_CODEX_TAG_MAX", "7")
    schnappschuss(tmp_path, monkeypatch, **{"ki.claude_tagesgrenze": "1"})
    assert k.deckel("codex") == ("kette_codex", 7)
