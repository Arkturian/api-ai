"""#8682: Ein abgemeldeter Ersatzweg der Kette faellt auf, bevor ihn jemand braucht.

Am 26.12. gab der Claude-Weg am Kern 503, gemeldet hatte es niemand. Gebucht war weiter ok vom 19.12.;
sieht die Anmeldedatei noch gueltig aus, zeigt auch `/ai/wege` ohne die Buchung den alten Stand.
"""
import importlib.util
import json
import threading
import time
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from ai.routes import text_ai_routes as t
from ai.services import ki_wege as kw
from test_4783_claude_weg import _kette_claude, _wege, anmeldung, cli, client, umgebung  # noqa: F401

REPO = Path(__file__).resolve().parents[1]
ABGELEHNT = "Failed to authenticate. OAuth token has expired. Please run /login"


def _ablehnen():
    with pytest.raises(t.HTTPException) as e:
        t._claude_konto_pruefen(ABGELEHNT)
    assert (e.value.status_code, e.value.detail["grund"]) == (503, "anmeldung")


# ------------------------------------------------------------------ Vermerk

def test_ablehnung_steht_in_wege(client, monkeypatch, tmp_path, cli):  # noqa: F811
    anmeldung(tmp_path)
    kw.ausgang("claude", "ok")
    assert _wege(client, monkeypatch)["claude"]["zustand"] == "ok"
    cli.rc, cli.aus = 1, json.dumps({"type": "result", "is_error": True, "result": ABGELEHNT})
    r = _kette_claude(client, monkeypatch)
    assert (r.status_code, r.json()["detail"]["error"]) == (503, "cli_fehlt")
    w = _wege(client, monkeypatch)["claude"]
    assert (w["zustand"], w["grund"]) == ("nicht_angemeldet", "letzter_aufruf")
    assert w["letzter_erfolg"]


def _altern(weg, sekunden):
    pfad = kw._ausgang_pfad(weg)
    a = json.loads(pfad.read_text())
    a["zeit"] -= sekunden
    pfad.write_text(json.dumps(a))


def test_ablehnung_gilt_laenger_als_eine_stunde(client, monkeypatch, tmp_path):  # noqa: F811
    import os
    anmeldung(tmp_path)
    datei = tmp_path / "claude" / ".credentials.json"
    alt = time.time() - 9 * 86400
    os.utime(datei, (alt, alt))
    _ablehnen()
    _altern("claude", 5 * 86400)
    assert _wege(client, monkeypatch)["claude"]["zustand"] == "nicht_angemeldet"
    # Neue Anmeldung nach der Ablehnung hebt sie auf, ein Erfolg ebenso.
    os.utime(datei)
    assert _wege(client, monkeypatch)["claude"]["zustand"] == "angemeldet"
    kw.ausgang("claude", "ok")
    assert _wege(client, monkeypatch)["claude"]["zustand"] == "ok"


def test_kontingent_ist_keine_ablehnung(client, monkeypatch, tmp_path):  # noqa: F811
    anmeldung(tmp_path)
    kw.ausgang("claude", "ok")
    with pytest.raises(t.HTTPException) as e:
        t._claude_konto_pruefen("You've hit your weekly limit · resets 3pm (Europe/Vienna)")
    assert e.value.detail["grund"] == "limit"
    assert kw._ausgang_lesen("claude")["art"] == "ok"      # das Kontingent bucht die Kette


# ------------------------------------------------------------------ Taegliche Probe

@pytest.fixture
def probe():
    spec = importlib.util.spec_from_file_location("kette_wege_pruefen", REPO / "tools/kette_wege_pruefen.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def dienst(monkeypatch):
    """Echter HTTP-Server: `plan` je Weg (Status, detail)."""
    plan, gesehen = {}, []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            rumpf = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            gesehen.append((self.path, rumpf))
            status, detail = plan.get(rumpf["wege"][0]["weg"], (200, None))
            aus = json.dumps({"detail": detail} if detail else {"response": "OK"}).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(aus)))
            self.end_headers()
            self.wfile.write(aus)

        def log_message(self, *a):
            pass
    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setenv("API_AI_URL", f"http://127.0.0.1:{s.server_port}")
    yield plan, gesehen
    s.shutdown()


def _gerufen(gesehen):
    return [r["wege"][0]["weg"] for _, r in gesehen]


def test_probe_nur_ohne_frischen_erfolg(probe, dienst):
    _, gesehen = dienst
    kw.ausgang("agy", "ok")
    kw.ausgang("codex", "ok")
    pfad = kw._ausgang_pfad("claude")
    alt = (datetime.now().astimezone() - timedelta(hours=25)).isoformat(timespec="seconds")
    pfad.write_text(json.dumps({"art": "ok", "letzter_erfolg": alt, "zeit": 0}))
    assert probe.main() == 0
    assert _gerufen(gesehen) == ["claude"]
    assert gesehen[0][0] == "/ai/kette" and gesehen[0][1]["nur_wege"] is True


def test_abgemeldeter_weg_laesst_die_unit_scheitern(probe, dienst, capsys):
    plan, gesehen = dienst
    plan["claude"] = (503, {"error": "cli_fehlt"})
    kw.ausgang("claude", "ok")
    kw.ausgang("claude", "nicht_angemeldet")               # frischer Erfolg, danach abgelehnt
    assert probe.main() == 1
    assert _gerufen(gesehen) == ["agy", "codex", "claude"]
    aus = capsys.readouterr()
    assert "claude nicht angemeldet" in aus.out and "Ersatzweg claude" in aus.err


@pytest.mark.parametrize("antwort,ende", [
    ((429, {"error": "kontingent"}), 0),                   # Anmeldung gilt
    ((403, {"error": "weg_nicht_freigegeben"}), 0),        # Instanz fuehrt den Weg nicht
    ((503, {"error": "kette_aus"}), 0),
    ((503, {"error": "wege_fehler"}), 1),
    ((504, {"error": "budget"}), 1),
    ((403, {"error": "anderes"}), 1),
    ((500, None), 1)])
def test_urteil_je_antwort(probe, dienst, antwort, ende):
    dienst[0]["claude"] = antwort
    assert probe.main() == ende


def test_dienst_nicht_erreichbar(probe, monkeypatch):
    monkeypatch.setenv("API_AI_URL", "http://127.0.0.1:9")
    assert probe.main() == 1


def test_bezahlter_weg_wird_nie_probiert(probe):
    assert probe.WEGE == ("agy", "codex", "claude")


def test_unit_ruft_die_probe_und_meldet():
    kopf, rest = (REPO / ".devops/systemd/api-ai-maintenance-alert.service").read_text().split("[Service]")
    assert "OnFailure=dienst-gescheitert-melden@%n.service" in kopf
    schritte = [z for z in rest.splitlines() if z.startswith("ExecStart=")]
    assert schritte[-1].endswith("/opt/api-ai/app/tools/kette_wege_pruefen.py") and len(schritte) == 2


def test_einrichten_laesst_den_datenordner_des_dienstes_in_ruhe():
    # Am 26.12. machte install.sh ihn zu root:root 0755, /ai/jev antwortete mit 500.
    zeilen = (REPO / ".devops/systemd/install.sh").read_text().splitlines()
    assert not [z for z in zeilen if "/var/lib/api-ai" in z and not z.startswith("#")]
