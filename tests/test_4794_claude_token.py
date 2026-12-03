"""#4794: Anmeldung des Claude-Textwegs mit `claude setup-token` (Entwurf: Issue 4794, Kommentar 17964).

Am echten Aufrufpfad (REST), mit echtem Hilfsprozess und pty, aber einer Attrappe fuer die
CLI: `setup-token` zeigt Link und Eingabe wie 2.1.330 (am Kern ohne Konto gesehen) und gibt
das Token in zwei Stuecken aus. Der claude-Aufruf selbst laeuft ueber einen gefaelschten
Runner. Kein echtes Konto, kein Netz.
"""
import json
import logging
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main
from ai.routes import text_ai_routes as t
from ai.services import claude_anmeldung as ca
from ai.services import kette as k

TOKEN = "sk-ant-oat01-" + "Abc_def-0123456789" * 6
GUT = "gut-code#zustand123"
KEY = {"X-API-KEY": "dienst"}
BASIS = "/ai/wege/claude/anmeldung"

ATTRAPPE = r'''#!PY
import os, sys, time
TOKEN = "%TOKEN%"
if sys.argv[1:] != ["setup-token"]:
    sys.exit(3)
w = sys.stdout.write
w("\x1b[?25l\x1b[2J\x1b[H Welcome\x1b[1Cto\x1b[1CClaude\x1b[1CCode\x1b[1Cv2.1.330\r\n")
w("This\x1b[1Cwill\x1b[1Cguide\x1b[1Cyou\x1b[1Cthrough\x1b[1Clong-lived\x1b[1C(1-year)\x1b[1Cauth\x1b[1Ctoken\r\n")
w("Browser didn't open? Use the url below to sign in (c to copy)\r\n\r\n")
w("\x1b]8;;https://claude.ai/oauth/authorize?code=true\x07https://claude.ai/oauth/authorize?code=true&client_id=x&state=abc\x1b]8;;\x07\r\n\r\n")
w("Paste\x1b[1Ccode\x1b[1Chere\x1b[1Cif\x1b[1Cprompted\x1b[1C>\x1b[1C")
sys.stdout.flush()
code = sys.stdin.readline().strip()
if code != "%GUT%":
    # wie 2.1.330 am Kern (03.12.): Meldung, dann wartet die CLI weiter
    w("\r\n \u2718\x1b[1COAuth\x1b[1Cerror:\x1b[1CThat\x1b[1Ccode\x1b[1Cwasn't\x1b[1Caccepted.\r\n\r\n Press\x1b[1CEnter\x1b[1Cto\x1b[1Cretry")
    sys.stdout.flush(); sys.stdin.readline(); time.sleep(600)
w("\r\n\x1b[32mLong-lived authentication token created successfully!\x1b[39m\r\n\r\nYour OAuth token (valid for 1 year):\r\n\r\n\x1b[1m")
w(TOKEN[:50]); sys.stdout.flush(); time.sleep(0.6)
w(TOKEN[50:] + "\x1b[22m\r\n\r\nStore this token securely.\r\n"); sys.stdout.flush()
time.sleep(0.3)
'''


@pytest.fixture(autouse=True)
def umgebung(monkeypatch, tmp_path):
    for n in ("API_ACCESS_KEY", "CLAUDE_ROUTE", "KETTE_CLAUDE_TAG_MAX", "KETTE_BUDGET_HOECHSTENS_S",
              "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_ANMELDUNG_FRIST_S"):
        monkeypatch.delenv(n, raising=False)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    cli = bin_dir / "claude"
    cli.write_text(ATTRAPPE.replace("#!PY", f"#!{sys.executable}").replace("%TOKEN%", TOKEN).replace("%GUT%", GUT))
    cli.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    (tmp_path / "claude").mkdir(mode=0o700)
    monkeypatch.setenv("VERBRAUCH_DIR", str(tmp_path / "verbrauch"))
    monkeypatch.setenv("REALTIME_GRANT_SERVICE_KEY", "dienst")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setenv("CLI_HOME", str(tmp_path / "home"))
    yield
    ca.vorgang_beenden()


@pytest.fixture
def client():
    return TestClient(main.app, raise_server_exceptions=False)


def _wege(client):
    r = client.get("/ai/wege", headers=KEY)
    assert r.status_code == 200, r.text
    return r.json()["wege"]["claude"]


def _start(client):
    r = client.post(BASIS, headers=KEY)
    assert r.status_code == 200, r.text
    return r.json()


def _anmelden(client):
    s = _start(client)
    r = client.post(f"{BASIS}/{s['vorgang']}/code", headers=KEY, json={"code": GUT})
    assert r.status_code == 200, r.text
    return r


# ------------------------------------------------------------------ Rechte

@pytest.mark.parametrize("methode,pfad", [("post", BASIS), ("get", BASIS), ("delete", BASIS),
                                          ("post", f"{BASIS}/0123456789abcdef/code")])
def test_ohne_schluessel_401(client, methode, pfad):
    kw = {"json": {"code": GUT}} if pfad.endswith("/code") else {}
    r = getattr(client, methode)(pfad, **kw)
    assert r.status_code == 401, r.text
    r = getattr(client, methode)(pfad, headers={"X-API-KEY": "falsch"}, **kw)
    assert r.status_code == 401, r.text


# ------------------------------------------------------------------ Ablauf

def test_start_liefert_link_ohne_token(client):
    s = _start(client)
    assert s["zustand"] == "wartet_auf_code"
    assert s["link"].startswith("https://claude.ai/oauth/authorize?")
    assert len(s["vorgang"]) == 16 and s["frist_bis"].endswith("Z")
    assert not ca.token_pfad().exists()
    assert _wege(client)["zustand"] == "nicht_angemeldet"


def test_falscher_code_abgelehnt(client):
    s = _start(client)
    r = client.post(f"{BASIS}/{s['vorgang']}/code", headers=KEY, json={"code": "falsch-code#zustand"})
    assert r.status_code == 422 and r.json()["detail"]["error"] == "code_abgelehnt", r.text
    assert not ca.token_pfad().exists()
    assert _wege(client)["zustand"] == "nicht_angemeldet"


def test_richtiger_code_meldet_an(client, caplog):
    caplog.set_level(logging.DEBUG)
    r = _anmelden(client)
    assert r.json()["zustand"] == "angemeldet"
    assert r.json()["weg"]["zustand"] == "angemeldet" and r.json()["weg"]["art"] == "token"
    p = ca.token_pfad()
    assert p.read_text().strip() == TOKEN
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    w = _wege(client)
    assert w["zustand"] == "angemeldet" and w["art"] == "token"
    # nie das Token oder den Code nach aussen
    for text in (r.text, client.get(BASIS, headers=KEY).text, json.dumps(w), caplog.text):
        assert "sk-ant" not in text and GUT not in text
    # Vorgangsordner aufgeraeumt: kein Code, kein Wegwerf-Konfigordner
    ende = time.time() + 5
    while time.time() < ende and any(ca._vorgang_dir().glob("cfg-*")):
        time.sleep(0.1)
    assert not list(ca._vorgang_dir().glob("code*")) and not list(ca._vorgang_dir().glob("cfg-*"))


def test_ungueltige_eingaben(client):
    s = _start(client)
    r = client.post(f"{BASIS}/{s['vorgang']}/code", headers=KEY, json={"code": "kurz"})
    assert r.status_code == 422 and r.json()["detail"]["error"] == "code_ungueltig"
    r = client.post(f"{BASIS}/0123456789abcdef/code", headers=KEY, json={"code": GUT})
    assert r.status_code == 404 and r.json()["detail"]["error"] == "vorgang_unbekannt"
    r = client.post(f"{BASIS}/../code", headers=KEY, json={"code": GUT})
    assert r.status_code in (404, 405)


def test_neuer_start_ersetzt_alten(client):
    alt = _start(client)
    neu = _start(client)
    assert alt["vorgang"] != neu["vorgang"]
    r = client.post(f"{BASIS}/{alt['vorgang']}/code", headers=KEY, json={"code": GUT})
    assert r.status_code == 404
    r = client.post(f"{BASIS}/{neu['vorgang']}/code", headers=KEY, json={"code": GUT})
    assert r.status_code == 200, r.text


def test_frist_abgelaufen_410(client):
    s = _start(client)
    d = ca._vorgang_lesen()
    d["frist_bis"] = "2000-01-01T00:00:00Z"
    ca._vorgang_schreiben(d)
    assert client.get(BASIS, headers=KEY).json()["zustand"] == "abgelaufen"
    r = client.post(f"{BASIS}/{s['vorgang']}/code", headers=KEY, json={"code": GUT})
    assert r.status_code == 410 and r.json()["detail"]["error"] == "vorgang_abgelaufen"
    assert not ca.token_pfad().exists()


def test_abmelden_loescht_token(client):
    _anmelden(client)
    r = client.delete(BASIS, headers=KEY)
    assert r.status_code == 200 and r.json()["abgemeldet"] is True
    assert not ca.token_pfad().exists()
    assert _wege(client)["zustand"] == "nicht_angemeldet"


# ------------------------------------------------------------------ claude-Aufruf

@pytest.fixture
def lauf(monkeypatch):
    class Lauf:
        envs, rc, aus = [], 0, json.dumps({"type": "result", "is_error": False, "result": "pong",
                                           "usage": {"input_tokens": 1, "output_tokens": 1}})

    def f(cmd, env=None, timeout=300, cwd="/", input=None, phasen=None):
        Lauf.envs.append(dict(env or {}))
        return subprocess.CompletedProcess(cmd, Lauf.rc, Lauf.aus, "")
    monkeypatch.setattr(t, "_run_cli_with_pgid", f)
    monkeypatch.setenv(k.KETTE_ENV, "claude")
    return Lauf


def test_aufruf_bekommt_token_nur_fuer_sich(client, lauf):
    _anmelden(client)
    r = client.post("/ai/kette", json={"prompt": "x"})
    assert r.status_code == 200, r.text
    assert lauf.envs[-1].get("CLAUDE_CODE_OAUTH_TOKEN") == TOKEN
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in os.environ
    assert _wege(client)["zustand"] == "ok"


def test_ohne_token_kein_token_in_der_umgebung(client, lauf, monkeypatch, tmp_path):
    (tmp_path / "claude" / ".credentials.json").write_text(json.dumps(
        {"claudeAiOauth": {"accessToken": "a", "refreshToken": "r", "expiresAt": 9999999999999}}))
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat01-aus-der-unit-xxxxxxxxxxxxxxxx")
    r = client.post("/ai/kette", json={"prompt": "x"})
    assert r.status_code == 200, r.text
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in lauf.envs[-1]


def test_401_macht_token_ungueltig_bis_zur_neuen_anmeldung(client, lauf):
    _anmelden(client)
    lauf.rc = 1
    lauf.aus = json.dumps({"type": "result", "subtype": "success", "is_error": True, "api_error_status": 401,
                           "result": "Failed to authenticate. API Error: 401 OAuth access token is invalid."})
    r = client.post("/ai/kette", json={"prompt": "x"})
    assert r.status_code >= 400
    w = _wege(client)
    assert w["zustand"] == "nicht_angemeldet" and w["grund"] == "token_ungueltig", w
    assert ca.token_pfad().exists()          # nichts geloescht
    # Der Merker verfaellt nicht mit der Zeit
    alt = time.time() - 30 * 86400
    os.utime(ca.merker_pfad(), (alt + 10, alt + 10))
    os.utime(ca.token_pfad(), (alt, alt))
    assert _wege(client)["zustand"] == "nicht_angemeldet"
    # Neue Anmeldung hebt ihn auf
    _anmelden(client)
    assert not ca.merker_pfad().exists()
    assert _wege(client)["zustand"] in ("angemeldet", "ok")


def test_alter_helfer_ueberschreibt_neuen_vorgang_nicht(monkeypatch):
    """Release-Suite 03.12.: Der beendete Helfer las den alten Stand, der neue Start schrieb
    seinen Vorgang, dann schrieb der Helfer den alten zurueck (409 vorgang_ersetzt).
    Hier genau diese Reihenfolge: der neue Vorgang wird geschrieben, waehrend der alte
    Helfer zwischen Lesen und Schreiben steht."""
    import threading
    ca._vorgang_schreiben({"vorgang": "a" * 16, "zustand": "wartet_auf_code"})
    echt = ca._vorgang_lesen
    neu = {"vorgang": "b" * 16, "zustand": "startet"}
    faden = []

    def lesen_mit_einschub():
        d = echt()
        if not faden:
            t_ = threading.Thread(target=ca._vorgang_schreiben, args=(neu,))
            faden.append(t_)
            t_.start()
            time.sleep(0.3)             # der neue Start kommt jetzt dazwischen
        return d
    monkeypatch.setattr(ca, "_vorgang_lesen", lesen_mit_einschub)
    ca._vorgang_setzen("a" * 16, zustand="beendet")
    faden[0].join(5)
    monkeypatch.setattr(ca, "_vorgang_lesen", echt)
    assert ca._vorgang_lesen()["vorgang"] == "b" * 16
