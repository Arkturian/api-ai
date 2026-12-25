"""#8538: Die agy-Kopie des Dienstes darf sich nicht selbst austauschen, und eine kaputte Kopie ist kein Aussetzer.

Am 24.12.2026 lief der Wrapper einmal als root. agy ersetzte seine Datei, wegen umask 027 mit 0750 fuer root:root.
Danach endete jeder Lauf des Dienstkontos 17 h lang mit 126, gezaehlt als `aussetzer`, gemeldet nirgends.
"""
import os
import pwd
import subprocess
from pathlib import Path

import pytest

from ai.services import kette as k
from ai.services import ki_wege as kw
from tests.test_4990_agy_rueckfall import agy, client, umgebung  # noqa: F401  (Fixtures)

REPO = Path(__file__).resolve().parents[1]
ICH = pwd.getpwuid(os.geteuid()).pw_name
_ECHT = subprocess.run, subprocess.Popen


@pytest.fixture
def echt(monkeypatch, umgebung):  # noqa: F811
    """`umgebung` sperrt subprocess fuer die Routen-Tests, die Wrapper-Tests starten bash wirklich."""
    monkeypatch.setattr(subprocess, "run", _ECHT[0])
    monkeypatch.setattr(subprocess, "Popen", _ECHT[1])


# Tauscht sich wie agy 1.6.3 beim Aufruf selbst aus, wenn der Schalter fehlt.
AGY = """#!/bin/bash
echo gestartet >> "{spur}"
if [[ "${{AGY_CLI_DISABLE_AUTO_UPDATE:-}}" != 1 ]]; then
  mv "$0" "$0.old"; printf 'neu' > "$0"; chmod 0750 "$0"
fi
echo 1.6.3
"""


def _wrapper(tmp_path, konto):
    binaer, spur = tmp_path / "agy", tmp_path / "spur"
    binaer.write_text(AGY.format(spur=spur))
    binaer.chmod(0o755)
    s = (REPO / "deploy/apiai/agy-als-dienst").read_text()
    for alt, neu in (("BIN=/usr/local/lib/api-ai/agy", f"BIN={binaer}"),
                     ("cd /var/lib/apiai-agy/arbeit", f"cd {tmp_path}")):
        assert s.count(alt) == 1, alt
        s = s.replace(alt, neu)
    if konto:
        s = s.replace("KONTO=apiai-agy", f"KONTO={konto}")
    w = tmp_path / "agy-als-dienst"
    w.write_text(s)
    w.chmod(0o755)
    return w, binaer, spur


@pytest.mark.parametrize("args", [["models"], ["--version"], ["--output-format", "json", "--sandbox"]])
def test_fremdes_konto_startet_agy_nicht(tmp_path, echt, args):
    assert ICH != "apiai-agy"
    w, binaer, spur = _wrapper(tmp_path, None)
    vorher = binaer.read_bytes()
    r = subprocess.run([str(w), *args], input="x", capture_output=True, text=True)
    assert (r.returncode, spur.exists()) == (64, False), r.stderr
    assert "nur als apiai-agy" in r.stderr and binaer.read_bytes() == vorher


def test_dienstkonto_ohne_selbst_update(tmp_path, echt):
    w, binaer, spur = _wrapper(tmp_path, ICH)
    vorher = binaer.read_bytes()
    r = subprocess.run([str(w), "--version"], input="", capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "1.6.3" and spur.exists(), r.stderr
    assert binaer.read_bytes() == vorher and binaer.stat().st_mode & 0o777 == 0o755


def _endet_mit(monkeypatch, code):
    from ai.routes import text_ai_routes as t
    monkeypatch.setattr(t, "_run_cli_with_pgid", lambda cmd, **kw_: subprocess.CompletedProcess(
        cmd, code, "", "env: '/usr/local/lib/api-ai/agy': Permission denied\n"))


@pytest.mark.parametrize("code", [126, 127])
def test_nicht_startbar_ist_cli_fehlt(client, monkeypatch, code):  # noqa: F811
    _endet_mit(monkeypatch, code)
    r = client.post("/ai/gemini", json={"prompt": "x", "model": "gemini-4-hydrogen-low"})
    assert r.status_code == 500 and isinstance(r.json()["detail"], dict), r.text
    assert (r.json()["detail"]["error"], r.json()["detail"]["weg"]) == ("cli_fehlt", "agy")
    assert kw._ausgang_lesen("agy")["art"] == "fehlt"


@pytest.mark.parametrize("code,art,ende", [(126, "fehlt", "cli_fehlt"), (127, "fehlt", "cli_fehlt"),
                                           (1, "aussetzer", "wege_fehler")])
def test_kette_trennt_kaputt_von_aussetzer(client, monkeypatch, code, art, ende):  # noqa: F811
    monkeypatch.setenv(k.KETTE_ENV, "agy")
    _endet_mit(monkeypatch, code)
    r = client.post("/ai/kette", json={"prompt": "x"})
    assert r.status_code == 503, r.text
    d = r.json()["detail"]
    assert (d["error"], [v["code"] for v in d["versucht"]]) == (ende, [art])


def test_waechter_startet_wie_der_dienst_und_meldet():
    dienst = (REPO / "deploy/apiai/agy-kopie-pruefen.service").read_text()
    kopf, rest = dienst.split("[Service]")
    assert "OnFailure=dienst-gescheitert-melden@%n.service" in kopf
    assert "User=apiai-agy\n" in rest
    assert "ExecStart=/usr/local/libexec/api-ai/agy-als-dienst --version\n" in rest
    # OnUnitActiveSec stuende nach dem ersten Fehlschlag still.
    zeit = (REPO / "deploy/apiai/agy-kopie-pruefen.timer").read_text()
    assert "\nOnCalendar=" in zeit and "\nOnUnitActiveSec=" not in zeit
