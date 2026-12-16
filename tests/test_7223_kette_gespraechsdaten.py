"""#7223: Gespraechsdaten in der Kette (#7176, Mitschnitt einer Besprechung).

A  Was claude, codex und agy ausgeben, kommt nicht ins Journal, auch nicht im Fehlerfall.
B  `nur_wege` legt fest, welcher Anbieter den Text bekommt; ohne das Feld bleibt die Kette wie bisher.
C  Die Kosten der Kette bucht ein Dienst mit ai:text auf den Mandanten aus X-Kosten-Mandant.
"""
import asyncio
import json
import logging
import subprocess

import pytest
from fastapi.testclient import TestClient

import main
from ai.routes import text_ai_routes as t
from ai.services import kette as k
from ai.services import log_ohne_inhalt as loi

MERK = "Protokoll-Besprechung-Huber-4711"


@pytest.fixture(autouse=True)
def keine_cli(monkeypatch, tmp_path):
    def verboten(*a, **kw):
        raise AssertionError("CLI gestartet")

    async def verboten_async(*a, **kw):
        raise AssertionError("CLI gestartet")
    monkeypatch.setattr(subprocess, "Popen", verboten)
    monkeypatch.setattr(subprocess, "run", verboten)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", verboten_async)
    for n in ("REALTIME_AUTH_ISSUER", "REALTIME_AUTH_JWKS_URL", "REALTIME_AUTH_GRANT_URL", "API_ACCESS_KEY",
              "CLAUDE_ROUTE", "GEMINI_FORWARD_URL", "GEMINI_KERN_URL", "AGY_RUN_AS_USER", "AGY_RUECKFALL",
              "KETTE_AGY_TAG_MAX", "KETTE_CODEX_TAG_MAX", "KETTE_CLAUDE_TAG_MAX", "KETTE_BUDGET_HOECHSTENS_S"):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("REALTIME_GRANT_SERVICE_KEY", "dienst")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setenv("CLI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv("VERBRAUCH_DIR", str(tmp_path / "v"))
    monkeypatch.setenv("KOSTENBUCH_DIR", str(tmp_path / "kb"))


@pytest.fixture
def client():
    return TestClient(main.app, raise_server_exceptions=False)


@pytest.fixture
def cli(monkeypatch):
    class Cli:
        rc, aus, err = 0, "", ""
        befehle = []

    def lauf(cmd, env=None, timeout=300, cwd="/", input=None, phasen=None):
        Cli.befehle.append(cmd)
        return subprocess.CompletedProcess(cmd, Cli.rc, Cli.aus, Cli.err)
    monkeypatch.setattr(t, "_run_cli_with_pgid", lauf)
    return Cli


def _journal(caplog):
    return "\n".join(r.getMessage() for r in caplog.records)


CLAUDE_OK = json.dumps({"type": "result", "is_error": False, "result": f"Zusammenfassung {MERK}",
                        "usage": {"input_tokens": 1, "output_tokens": 1}})

# (Weg in KI_KETTE, rc, stdout, stderr): je ein Ausgang, der heute Text ins Journal schreibt.
FAELLE = {
    "claude_ok": ("claude", 0, CLAUDE_OK, f"Hinweis {MERK}"),
    "claude_kein_json": ("claude", 0, f"Klartext {MERK}", ""),
    "claude_kein_json_fehler": ("claude", 1, f"Klartext {MERK}", ""),
    "claude_is_error": ("claude", 0, json.dumps({"type": "result", "is_error": True, "result": f"Fehler {MERK}"}), ""),
    "claude_leer": ("claude", 1, "", f"stderr {MERK}"),
    "codex_ohne_antwort": ("codex", 0, json.dumps({"type": "item.completed",
                                                   "item": {"type": "reasoning", "text": f"denke {MERK}"}}), ""),
    "codex_upstream": ("codex", 0, json.dumps({"type": "turn.failed", "error": {"message": f"kaputt {MERK}"}}), ""),
    "codex_leer": ("codex", 1, "", f"stderr {MERK}"),
    "agy_kein_json": ("agy", 0, f"Klartext {MERK}", ""),
    "agy_stderr": ("agy", 0, json.dumps({"status": "SUCCESS", "response": "ok",
                                         "usage": {"input_tokens": 1, "output_tokens": 1}}), f"stderr {MERK}"),
    "agy_leer": ("agy", 1, "", f"stderr {MERK}"),
    # ReviewCodex 35125: gueltiges Fehler-JSON von agy, Claude mit unerwartetem Format (pydantic nennt input_value)
    "agy_status_error": ("agy", 0, json.dumps({"status": "ERROR", "error": f"kaputt {MERK}", "response": ""}), ""),
    "claude_formatwechsel": ("claude", 0, json.dumps({"type": "result", "is_error": False,
                                                      "result": [MERK],   # kurz: pydantic kuerzt lange Werte
                                                      "usage": {"input_tokens": 1, "output_tokens": 1}}), ""),
}


@pytest.mark.parametrize("fall", sorted(FAELLE))
def test_cli_ausgabe_kommt_nicht_ins_journal(client, cli, monkeypatch, caplog, fall):
    weg, cli.rc, cli.aus, cli.err = FAELLE[fall]
    monkeypatch.setenv(k.KETTE_ENV, weg)
    caplog.set_level(logging.DEBUG)
    r = client.post("/ai/kette", json={"prompt": f"Transkript {MERK}"})
    assert cli.befehle, "die CLI muss gelaufen sein, sonst prueft der Test nichts"
    assert r.status_code in (200, 503), r.text
    journal = _journal(caplog)
    assert MERK not in journal
    assert "laenge=" in journal                      # die Zeile gibt es noch, nur ohne Text


def test_antwort_geht_weiter_an_den_aufrufer(client, cli, monkeypatch):
    weg, cli.rc, cli.aus, cli.err = FAELLE["claude_ok"]
    monkeypatch.setenv(k.KETTE_ENV, weg)
    r = client.post("/ai/kette", json={"prompt": "x"})
    assert r.status_code == 200 and MERK in r.json()["response"]


def test_beschreiben_ohne_wortlaut():
    z = loi.beschreiben(f"Error 401 Unauthorized {MERK}")
    assert MERK not in z and "art=anmeldung" in z and "laenge=" in z and "abdruck=" in z
    assert loi.beschreiben("") == "laenge=0 art=leer" and loi.beschreiben(None) == "laenge=0 art=leer"
    assert loi.fehlerart("You've hit your usage limit") == "kontingent"
    assert loi.fehlerart("request timed out") == "zeit"
    assert loi.fehlerart("bash: codex: command not found") == "fehlt"
    assert loi.fehlerart("Satz ohne Muster") == "sonst"


# --- B: nur_wege ----------------------------------------------------------------------------


class Wege:
    def __init__(self, monkeypatch):
        self.aufrufe = []
        self.ausgang = {}

        async def agy(prompt, model=None, api_key=None, request=None):
            return self._lauf("agy", model)

        async def codex(prompt, model=None, api_key=None, request=None, x_api_key=None):
            return self._lauf("codex", model)

        async def claude(prompt, model=None, api_key="placeholder", direkt=False):
            return self._lauf("claude", model)
        monkeypatch.setattr(t, "gemini_endpoint", agy)
        monkeypatch.setattr(t, "chatgpt_endpoint", codex)
        monkeypatch.setattr(t, "_claude_mit_rechten", claude)

    def _lauf(self, weg, model):
        self.aufrufe.append(weg)
        a = self.ausgang.get(weg)
        if isinstance(a, BaseException):
            raise a
        return t.AIResponse(response=f"{weg}-text", model=model)


@pytest.fixture
def wege(monkeypatch):
    monkeypatch.setenv(k.KETTE_ENV, "agy,codex,claude")
    return Wege(monkeypatch)


def test_ohne_nur_wege_bleibt_die_kette(client, wege):
    """project-api schickt wege nur fuers Modell und erwartet die Kette als Rueckfall."""
    r = client.post("/ai/kette", json={"prompt": "x", "wege": [{"weg": "codex"}]})
    assert r.status_code == 200 and wege.aufrufe == ["agy"]


def test_nur_wege_schickt_nur_an_den_genannten_weg(client, wege):
    r = client.post("/ai/kette", json={"prompt": "x", "wege": [{"weg": "codex"}], "nur_wege": True})
    assert r.status_code == 200, r.text
    assert wege.aufrufe == ["codex"] and r.json()["routed_to"] == "codex"


def test_nur_wege_ohne_rueckfall_auf_andere_anbieter(client, wege):
    wege.ausgang["codex"] = t._cli_fehler("codex", 500, "aussetzer")
    r = client.post("/ai/kette", json={"prompt": "x", "wege": [{"weg": "codex"}], "nur_wege": True})
    assert r.status_code == 503 and wege.aufrufe == ["codex"]


def test_nur_wege_in_der_genannten_reihenfolge(client, wege):
    wege.ausgang["claude"] = t._cli_fehler("claude", 500, "aussetzer")
    r = client.post("/ai/kette", json={"prompt": "x", "nur_wege": True,
                                       "wege": [{"weg": "claude"}, {"weg": "codex"}]})
    assert r.status_code == 200 and wege.aufrufe == ["claude", "codex"]


def test_nur_wege_nur_mit_freigegebenem_weg(client, wege, monkeypatch):
    monkeypatch.setenv(k.KETTE_ENV, "agy,claude")
    r = client.post("/ai/kette", json={"prompt": "x", "wege": [{"weg": "codex"}], "nur_wege": True})
    d = r.json()["detail"]
    assert (r.status_code, d["error"], d["wege"]) == (403, "weg_nicht_freigegeben", ["codex"])
    assert wege.aufrufe == []


def test_nur_wege_ohne_wege_422(client, wege):
    assert client.post("/ai/kette", json={"prompt": "x", "nur_wege": True}).status_code == 422
    assert client.post("/ai/kette", json={"prompt": "x", "nur_wege": True, "wege": []}).status_code == 422
    assert wege.aufrufe == []


def test_nur_wege_agy_ohne_modellrueckfall(monkeypatch):
    """agy weicht unter nur_wege auf kein anderes Modell aus (AGY_RUECKFALL kann codex nennen)."""
    from ai.services import agy_rueckfall as ar
    monkeypatch.setenv(ar.ENV, json.dumps({"gemini": ["codex:gpt-5.6-luna"], "vorgabe": ["codex:gpt-5.6-luna"]}))
    gesehen = []

    async def rufen(weg, modell, effort):
        gesehen.append(ar.ziele(modell, effort))
        return t.AIResponse(response="ok", model=modell)
    asyncio.run(k.laufen(rufen, {}, 30, False, t.CLI_FRIST.set, t.CLI_FRIST.reset, reihe=["agy"],
                         ohne_rueckfall=True))
    asyncio.run(k.laufen(rufen, {}, 30, False, t.CLI_FRIST.set, t.CLI_FRIST.reset, reihe=["agy"]))
    assert gesehen[0] == [] and gesehen[1]
    assert ar.OHNE_RUECKFALL.get() is False


# --- C: Kosten fuer den Mandanten des Menschen -------------------------------------------------

def test_kosten_kopf_gilt_an_der_kette_mit_ai_text():
    from ai.services import kostenbuch as kb
    assert kb.kosten_mandant("POST", "/ai/kette", {"recht": "ai:text"}, "user-a1b2") == "user-a1b2"
    assert kb.kosten_mandant("POST", "/ai/kette", {"recht": "ai:text"}, "User A") is None
    assert kb.kosten_mandant("POST", "/ai/kette", {"recht": "ai:chatgpt"}, "user-a1b2") is kb._FEHLT
    assert kb.kosten_mandant("POST", "/ai/kette", None, "user-a1b2") is kb._FEHLT
    for p in ("/ai/claude", "/ai/gemini", "/ai/kette/"):
        assert kb.kosten_mandant("POST", p, {"recht": "ai:text"}, "user-a1b2") is kb._FEHLT, p


def test_grok_fehler_kommt_nicht_ins_journal(client, cli, caplog):
    cli.aus = json.dumps({"status": "error", "message": f"kaputt {MERK}"})
    caplog.set_level(logging.DEBUG)
    r = client.post("/ai/grok", json={"prompt": f"Transkript {MERK}"})
    assert cli.befehle and r.status_code == 502
    assert MERK not in _journal(caplog) and "laenge=" in _journal(caplog)


def test_globaler_fehlerfaenger_ohne_text(monkeypatch, caplog):
    """Eine Ausnahme, die bis zum Fehlerfaenger durchlaeuft, steht nur mit Typ und Aufrufstellen im Journal."""
    caplog.set_level(logging.DEBUG)

    def wirft():
        raise ValueError(f"Antwort {MERK}")
    try:
        wirft()
    except ValueError as e:
        r = asyncio.run(main.global_exception_handler(None, e))
    assert r.status_code == 500
    j = _journal(caplog)
    assert MERK not in j and "typ=ValueError" in j and "wirft()" in j


def test_claude_ohne_sitzungsablage(client, cli, monkeypatch):
    weg, cli.rc, cli.aus, cli.err = FAELLE["claude_ok"]
    monkeypatch.setenv(k.KETTE_ENV, weg)
    assert client.post("/ai/kette", json={"prompt": "x"}).status_code == 200
    assert "--no-session-persistence" in cli.befehle[0]


# --- ReviewCodex 35205: Zeile von uvicorn nach einer unbehandelten Ausnahme ------------------------------------

class _Leitung:
    """Transport fuer uvicorn im Speicher."""

    def __init__(self):
        self.daten = b""
        self.zu = False

    def get_extra_info(self, name, default=None):
        return {"sockname": ("127.0.0.1", 8000), "peername": ("127.0.0.1", 50000)}.get(name, default)

    def write(self, b):
        self.daten += b

    def is_closing(self):
        return self.zu

    def close(self):
        self.zu = True

    def pause_reading(self):
        pass

    def resume_reading(self):
        pass

    def set_write_buffer_limits(self, *a, **kw):
        pass


def test_uvicorn_zeile_nach_500_ohne_text(monkeypatch):
    """Am Serverweg: uvicorn (h11) faehrt main.app, kette.laufen wirft, der formatierte uvicorn-Handler
    darf den Text der Ausnahme nicht tragen, wohl aber Typ und Aufrufstellen."""
    import io
    import logging.config
    from uvicorn.config import LOGGING_CONFIG, Config
    from uvicorn.protocols.http.h11_impl import H11Protocol
    from uvicorn.server import ServerState

    monkeypatch.setenv(k.KETTE_ENV, "codex")

    async def wirft(*a, **kw):
        raise ValueError(f"Antwort {MERK}")
    monkeypatch.setattr(k, "laufen", wirft)

    strom = io.StringIO()
    logging.config.dictConfig(LOGGING_CONFIG)
    for h in logging.getLogger("uvicorn").handlers:
        h.setStream(strom)
    # Was der Start des Dienstes tut, nachdem uvicorn seine Handler angelegt hat. Vor #7223 hiess der Schritt
    # nur privat_journal.installieren (Gegenprobe auf dem alten Stand).
    einhaengen = getattr(main, "_journal_filter_installieren", None)
    (einhaengen or (lambda: main._privat_journal.installieren("uvicorn", "uvicorn.error")))()

    rumpf = json.dumps({"prompt": "x"}).encode()
    anfrage = (b"POST /ai/kette HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\n"
               b"Content-Length: " + str(len(rumpf)).encode() + b"\r\n\r\n" + rumpf)

    async def lauf():
        cfg = Config(app=main.app, log_config=None, lifespan="off")
        p = H11Protocol(config=cfg, server_state=ServerState(), app_state={})
        leitung = _Leitung()
        p.connection_made(leitung)
        p.data_received(anfrage)
        for _ in range(200):
            if b"HTTP/1.1 500" in leitung.daten and not p.server_state.tasks:
                break
            await asyncio.sleep(0.01)
        return leitung.daten
    antwort = asyncio.run(lauf())
    journal = strom.getvalue()
    assert b"HTTP/1.1 500" in antwort
    assert "Exception in ASGI application" in journal       # die Zeile gibt es, uvicorn hat geloggt
    assert MERK not in journal
    assert "typ=ValueError" in journal and "wirft" in journal


def test_unbekannter_agy_status_nur_als_fragezeichen(client, cli, monkeypatch, caplog):
    """ReviewCodex 35205: ein Status aus reinen Buchstaben ging durch; jetzt nur bekannte Werte."""
    monkeypatch.setenv(k.KETTE_ENV, "agy")
    cli.aus = json.dumps({"status": "Huberprotokoll", "error": "neutral", "response": ""})
    caplog.set_level(logging.DEBUG)
    client.post("/ai/kette", json={"prompt": "x"})
    j = _journal(caplog)
    assert cli.befehle and "Huberprotokoll" not in j and "status=?" in j
    assert loi.status_wort("ERROR") == "ERROR" and loi.status_wort("failed") == "failed"


def test_gruppe_mit_einem_fehler_wird_ausgepackt():
    """ReviewCodex 35212: Unter Starlette 0.27 kommt die Ausnahme der Route als ExceptionGroup an."""
    def innen():
        raise ValueError(f"Antwort {MERK}")
    try:
        try:
            innen()
        except ValueError as e:
            raise ExceptionGroup("unhandled errors in a TaskGroup", [e])
    except ExceptionGroup as g:
        a, s = loi.ausnahme(g), loi.stapel(g)
    assert "typ=ValueError in=ExceptionGroup" in a and MERK not in a
    assert "innen()" in s and MERK not in s
    zwei = ExceptionGroup("zwei", [ValueError(MERK), KeyError(MERK)])
    assert "typ=ExceptionGroup" in loi.ausnahme(zwei) and "fehler=2" in loi.ausnahme(zwei)
    assert MERK not in loi.ausnahme(zwei)
