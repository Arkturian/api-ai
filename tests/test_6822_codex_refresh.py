"""#6822: Ein abgelehnter Refresh-Token bleibt sichtbar, bis die Anmeldung wieder gilt."""
import asyncio
import base64
import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import main
from ai.routes import text_ai_routes as t
from ai.services import codex_imagegen as ci
from ai.services import ki_wege as kw

# Wortlaut der Kundeninstanz (Betriebsfall 301, 15.12.2026), codex exec mit rc=1.
STDERR = ("2026-12-15T09:00:00Z ERROR codex_login::auth::manager: Failed to refresh token status=401 Unauthorized\n"
          "Your access token could not be refreshed because your refresh token was already used. "
          "Please log out and sign in again.")
OK = "\n".join([json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "pong"}}),
                json.dumps({"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}})])


@pytest.fixture
def codex(monkeypatch, tmp_path):
    """Attrappe von codex samt auth.json; `uhr` verschiebt die Zeit der Buchung."""
    home = tmp_path / "codex"
    home.mkdir()
    for n in ("REALTIME_AUTH_ISSUER", "REALTIME_AUTH_JWKS_URL", "REALTIME_AUTH_GRANT_URL", "API_ACCESS_KEY",
              "CODEX_RUN_AS_USER", "CODEX_AUTH_EXPECTED"):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("CODEX_HOME", str(home))
    monkeypatch.setenv("CLI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("VERBRAUCH_DIR", str(tmp_path / "verbrauch"))
    monkeypatch.setenv("REALTIME_GRANT_SERVICE_KEY", "dienst")
    c = SimpleNamespace(rc=1, aus="", err=STDERR)

    def anmelden(ablauf_in_s):
        pl = base64.urlsafe_b64encode(json.dumps({"exp": int(time.time() + ablauf_in_s)}).encode()).rstrip(b"=")
        (home / "auth.json").write_text(json.dumps({"auth_mode": "chatgpt", "tokens": {
            "access_token": f"a.{pl.decode()}.s", "refresh_token": "geheim-r"}}))

    def status(name):
        return {"ok": True, "auth": main._codex_auth_status()}
    monkeypatch.setattr(t, "_run_cli_with_pgid",
                        lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, c.rc, c.aus, c.err))
    monkeypatch.setattr(main, "_cli_status", status)
    client = TestClient(main.app, raise_server_exceptions=False)
    c.anmelden = anmelden
    c.rufen = lambda: client.post("/ai/chatgpt", json={"prompt": "geheimer-prompt"})
    c.weg = lambda: client.get("/ai/wege", headers={"X-API-KEY": "dienst"}).json()["wege"]["codex"]
    anmelden(-86400 * 17)
    return c


def altern(sekunden):
    """Der letzte Aufruf liegt so lange zurueck."""
    p = kw._ausgang_pfad("codex")
    d = json.loads(p.read_text())
    if "zeit" in d:
        d["zeit"] -= sekunden
    if d.get("refresh"):
        d["refresh"] = {k: v - sekunden for k, v in d["refresh"].items()}
    p.write_text(json.dumps(d))


def test_abgelehnter_refresh_bleibt_nach_einer_stunde_sichtbar(codex):
    assert codex.weg()["zustand"] == "angemeldet"           # ohne Aufruf ist nichts belegt
    assert codex.rufen().json()["detail"]["error"] == "cli_fehlt"
    altern(86400 * 3)
    w = codex.weg()
    assert (w["zustand"], w["grund"]) == ("nicht_angemeldet", "refresh_abgelehnt") and w["seit"]
    a = main._codex_auth_status()
    assert a["ok"] is False and a["reason"] == "refresh_abgelehnt" and a["refresh_abgelehnt_seit"] == w["seit"]


def test_ablehnung_nur_in_stderr_neben_anderem_fehler(codex):
    codex.aus = json.dumps({"type": "turn.failed", "error": {"message": "stream disconnected"}})
    assert codex.rufen().status_code == 502
    altern(7200)
    assert codex.weg()["grund"] == "refresh_abgelehnt"


def test_gelungener_aufruf_hebt_auf(codex):
    codex.rufen()
    codex.rc, codex.aus, codex.err = 0, OK, ""
    assert codex.rufen().status_code == 200
    assert codex.weg()["zustand"] == "ok"
    assert "refresh" not in json.loads(kw._ausgang_pfad("codex").read_text())


def test_neue_anmeldung_hebt_auf(codex):
    codex.rufen()
    altern(7200)
    codex.anmelden(86400 * 10)
    assert codex.weg()["zustand"] == "angemeldet" and main._codex_auth_status()["ok"] is True


def test_verlorenes_rennen_ist_keine_tote_anmeldung(codex):
    """Zwei Laeufe erneuern zugleich: Der Verlierer meldet „already used“, die Anmeldung lebt.
    Laeuft der neue Zugriffstoken spaeter ab, zaehlt die alte Ablehnung nicht."""
    codex.anmelden(86400 * 10)
    codex.rufen()
    altern(86400 * 11)
    codex.anmelden(-3600)
    w = codex.weg()
    assert (w["zustand"], w["grund"]) == ("angemeldet", "access_token_abgelaufen")


def test_voruebergehendes_401_bleibt_bei_einer_stunde(codex):
    codex.err = "unexpected status 401 Unauthorized"
    codex.rufen()
    assert codex.weg()["zustand"] == "nicht_angemeldet"
    altern(7200)
    assert codex.weg()["grund"] == "access_token_abgelaufen"


def test_seit_bleibt_beim_ersten_fehlschlag(codex):
    codex.rufen()
    altern(7200)
    erst = codex.weg()["seit"]
    codex.rufen()
    assert codex.weg()["seit"] == erst


def test_gespeichert_werden_nur_zeiten(codex):
    codex.rufen()
    roh = kw._ausgang_pfad("codex").read_text()
    assert "refresh" in roh and not any(x in roh for x in ("geheim", "sign in", "token"))


@pytest.mark.parametrize("text", [
    "because your refresh token has expired. Please log out and sign in again.",
    "because your refresh token was revoked. Please log out and sign in again.",
    "Your access token could not be refreshed because you have since logged out or signed in to another "
    "account. Please sign in again.",
    "Failed to refresh token status=401 Unauthorized",
])
def test_wortlaute_von_codex(codex, text):
    assert kw.refresh_ablehnung("codex", 500, text).detail["grund"] == "refresh_abgelehnt"


@pytest.mark.parametrize("text", [None, "", "model overloaded", "Failed to refresh token: connection reset",
                                  "unexpected status 401 Unauthorized"])
def test_andere_texte_zaehlen_nicht(codex, text):
    assert kw.refresh_ablehnung("codex", 500, text) is None


@pytest.mark.parametrize("ablauf", [None, "", "kein-datum"])
def test_ohne_lesbaren_ablauf_kein_urteil(codex, ablauf):
    codex.rufen()
    assert kw.refresh_abgelehnt("codex", ablauf) is None


@pytest.mark.parametrize("aus", ["", json.dumps({"type": "turn.failed", "error": {"message": "401"}})])
def test_auch_der_bildweg_vermerkt(codex, monkeypatch, aus):
    from fastapi import HTTPException
    codex.aus = aus
    with pytest.raises(HTTPException) as e:
        asyncio.run(ci.generate_with_codex_imagegen("Apfel", "probe", None))
    assert e.value.status_code == 502
    altern(7200)
    assert codex.weg()["grund"] == "refresh_abgelehnt"


# --- Zweitpruefung ReviewCodex 31945 ---

@pytest.mark.parametrize("text", [
    "Failed to refresh token: connection timed out after 401 ms",
    "Failed to refresh token status=503 request id 401",
    "Session could not be refreshed due to a network error, please sign in again",
    "Your access token could not be refreshed: network error. Please sign in again.",
])
def test_netzfehler_gilt_nicht_dauerhaft(codex, text):
    """M1: 401 als Zeit oder Kennung und eine allgemeine Aufforderung sind keine Ablehnung."""
    codex.err = text
    codex.rufen()
    if kw._ausgang_pfad("codex").exists():
        altern(7200)
    assert codex.weg()["grund"] == "access_token_abgelaufen"


def test_verlorenes_rennen_ist_auch_sofort_gruen(codex):
    """M2: Der Gewinner hat eben eine gueltige Datei geschrieben, der Verlierer meldet „already used“."""
    codex.anmelden(86400)
    assert codex.rufen().json()["detail"]["error"] == "cli_fehlt"      # der Aufruf selbst scheiterte
    assert main._codex_auth_status()["ok"] is True
    assert codex.weg()["zustand"] == "angemeldet"


@pytest.mark.parametrize("text,alter", [
    ("unexpected status 401 Unauthorized", 0),                          # gewoehnliches 401
    (STDERR.replace("was already used", "was revoked"), 0),             # widerrufen: kein Rennen
    (STDERR, 86400 * 3),                                                # Datei seit Tagen unveraendert: kein Rennen
])
def test_andere_ablehnung_bei_gueltigem_token_bleibt_eine_stunde_rot(codex, text, alter):
    codex.anmelden(86400)
    p = kw._anmeldung_mtime("codex")
    os.utime(os.path.join(os.environ["CODEX_HOME"], "auth.json"), (p - alter, p - alter))
    codex.err = text
    codex.rufen()
    assert codex.weg()["zustand"] == "nicht_angemeldet"


def test_nur_thread_started_auf_stdout(codex):
    """M3: rc 1, stdout nur thread.started, der Grund steht allein in stderr."""
    codex.aus = json.dumps({"type": "thread.started", "thread_id": "x"})
    r = codex.rufen()
    assert r.status_code == 500 and r.json()["detail"]["error"] == "cli_fehlt"
    altern(7200)
    assert codex.weg()["grund"] == "refresh_abgelehnt"


def test_nur_thread_started_ohne_ablehnung_bleibt_wie_bisher(codex):
    codex.aus, codex.err = json.dumps({"type": "thread.started", "thread_id": "x"}), "segfault"
    assert codex.rufen().json()["detail"] == "No response from Codex CLI"


@pytest.mark.parametrize("vorher", ["bild", "text"])
def test_gelungenes_bild_hebt_auf(codex, monkeypatch, vorher):
    """M4: Auch ein Bild ueber dasselbe Abo belegt die Anmeldung."""
    import io
    from fastapi import HTTPException
    from PIL import Image
    from ai.clients import storage_client as sc

    async def ablage(**kw_):
        return SimpleNamespace(id=1, file_url="https://storage/1")
    monkeypatch.setattr(sc, "save_file_and_record", ablage)
    if vorher == "text":
        codex.rufen()
    else:
        with pytest.raises(HTTPException):
            asyncio.run(ci.generate_with_codex_imagegen("Apfel", "probe", None))
    assert codex.weg()["grund"] in ("refresh_abgelehnt", "letzter_aufruf")
    buf = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buf, format="PNG")

    def malt(cmd, env, *a, **k):
        ziel = Path(env["CODEX_HOME"]) / "generated_images" / "s" / "bild.png"
        ziel.parent.mkdir(parents=True, exist_ok=True)
        ziel.write_bytes(buf.getvalue())
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"type": "item.completed", "item": {
            "type": "agent_message", "text": json.dumps({"path": str(ziel)})}}), "")
    monkeypatch.setattr(t, "_run_cli_with_pgid", malt)
    asyncio.run(ci.generate_with_codex_imagegen("Apfel", "probe", None))
    assert codex.weg()["zustand"] in ("angemeldet", "ok")
    assert "refresh" not in json.loads(kw._ausgang_pfad("codex").read_text())


def test_bild_hebt_ein_leeres_kontingent_nicht_auf(codex):
    kw.ausgang("codex", "kontingent", None)
    kw.anmeldung_belegt("codex")
    assert kw.gesperrt("codex")[0] is True


def test_anmeldung_ist_trotz_cli_cache_frisch(monkeypatch):
    """Der CLI-Start ist 5 min gemerkt, der Stand der Anmeldung nicht: Sonst waere eine neue so lange rot."""
    main._cli_status_cache.clear()
    staende = [{"ok": False, "reason": "expired"}, {"ok": True}]
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "codex-cli 0.177.4", ""))
    monkeypatch.setattr(main, "_codex_auth_status", lambda: staende.pop(0))
    assert main._cli_status("codex")["auth"]["ok"] is False
    assert main._cli_status("codex")["auth"]["ok"] is True
    main._cli_status_cache.clear()


# --- Nachpruefung ReviewCodex 32165 ---

START = json.dumps({"type": "thread.started", "thread_id": "x"})


def test_401_direkt_nach_dem_rennen_ist_rot(codex):
    """M2: Das Rennen gehoert zu genau einem Aufruf. Der naechste mit gewoehnlichem 401 zaehlt fuer sich."""
    codex.anmelden(86400)
    codex.rufen()
    assert codex.weg()["zustand"] == "angemeldet"
    codex.err = "unexpected status 401 Unauthorized"
    codex.rufen()
    assert codex.weg()["zustand"] == "nicht_angemeldet"
    codex.err = STDERR
    codex.rufen()
    assert codex.weg()["zustand"] == "angemeldet"


def test_401_nach_der_ablehnung_behaelt_den_dauerhaften_vermerk(codex):
    codex.rufen()
    codex.err = "unexpected status 401 Unauthorized"
    codex.rufen()
    altern(7200)
    assert codex.weg()["grund"] == "refresh_abgelehnt"


@pytest.mark.parametrize("aus", ["", START, json.dumps({"type": "turn.failed", "error": {"message": "stream disconnected"}})])
def test_fremde_zeilen_in_stderr(codex, caplog, aus):
    """M3: Nichts aus stderr geht hinaus, auch nicht ins Log, und eine Begleitzeile deutet nichts um."""
    caplog.set_level("DEBUG")
    codex.aus, codex.err = aus, STDERR + "\nLABOR_MARKIERUNG\nINFO: rate limit headers missing"
    r = codex.rufen()
    d = r.json()["detail"]
    assert (d["error"], d["grund"]) == ("cli_fehlt", "refresh_abgelehnt") and d["resets_at"] is None
    assert "LABOR" not in r.text and "codex_login" not in r.text
    assert "LABOR" not in caplog.text and "codex_login" not in caplog.text
    w = codex.weg()
    assert (w["zustand"], w["grund"]) == ("nicht_angemeldet", "refresh_abgelehnt")


def test_leeres_kontingent_vom_anbieter_geht_vor(codex):
    """Nennt der Anbieter selbst das Kontingent, kam der Lauf an: Die alte Zeile in stderr zaehlt nicht."""
    codex.anmelden(86400)
    codex.aus = json.dumps({"type": "turn.failed", "error": {"message": "You've hit your usage limit."}})
    assert codex.rufen().json()["detail"]["error"] == "kontingent"
    assert codex.weg()["zustand"] == "kontingent"


@pytest.mark.parametrize("aus", ["", json.dumps({"type": "turn.failed", "error": {
    "message": "LABOR_MARKIERUNG: your refresh token was revoked"}})])
def test_bildweg_gibt_den_festen_fehler_weiter(codex, caplog, aus):
    """ReviewCodex 32289, ueber REST wie der Aufrufer: auch im Bildfehler steht nichts aus der CLI."""
    caplog.set_level("DEBUG")
    codex.aus, codex.err = aus, STDERR + "\nLABOR_MARKIERUNG"
    client = TestClient(main.app, raise_server_exceptions=False)
    r = client.post("/ai/genimage", json={"prompt": "Apfel", "model": "codex-imagegen", "route": "subscription"})
    d = r.json()["detail"]
    assert (r.status_code, d["error"], d["grund"]) == (502, "cli_fehlt", "refresh_abgelehnt"), d
    assert "LABOR" not in r.text and "LABOR" not in caplog.text
    assert codex.weg()["grund"] == "refresh_abgelehnt"


def test_anderer_bildfehler_bleibt_wie_bisher(codex):
    from fastapi import HTTPException
    codex.aus, codex.err = json.dumps({"type": "turn.failed", "error": {"message": "model overloaded"}}), ""
    with pytest.raises(HTTPException) as e:
        asyncio.run(ci.generate_with_codex_imagegen("Apfel", "probe", None))
    assert e.value.detail == {"error": "codex_imagegen_failed", "message": "model overloaded"}
