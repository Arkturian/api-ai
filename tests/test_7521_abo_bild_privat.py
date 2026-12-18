"""#7521 (Projekt 39/I28): Abo-Bilder privater Konten hinterlassen nichts im Codex-Heim.

Der echte Fehler: `codex exec` lief im Bildweg ohne `--ephemeral`. codex legte je
Auftrag eine Sitzungsdatei mit Auftragstext und Bild im Text-Home ab (80 Dateien,
421 MB, 16.11.-11.12.), niemand raeumte sie weg. Gemessen am 18.12.2026 18:09Z am
Kern: mit `--ephemeral` keine Sitzungsdatei und keine Aenderung an
thread_history_1.sqlite, das Bild kam trotzdem; ohne die Option eine neue Datei
unter sessions/ und rund 2 MB mehr in der Datenbank.

Schritt 1 sperrte den Weg fuer private Konten (403 `privat_weg_nicht_verfuegbar`),
bis N17 belegt war; seither ist er wieder offen. Getestet am echten REST-Pfad, ohne
Zugangsdaten; codex und der Storage sind Attrappen.
"""
import types

import pytest
from fastapi.testclient import TestClient

import main
from ai.services import jwt_pruefung

INHABERIN = "inhaberin@example.org"


@pytest.fixture
def codex(monkeypatch):
    """Zaehlt jeden codex-Start; liefert keine Pfadzeile (danach 502, nie ein Bild)."""
    from ai.routes import text_ai_routes as t
    laeufe = []

    def fake_run(cmd, env=None, timeout=None, cwd=None, input=None, phasen=None):
        laeufe.append(list(cmd))
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(t, "_run_cli_with_pgid", fake_run)
    tokens = {
        "tok-privat": {"type": "agent", "sub": "agent:PrivatAgent", "agent_name": "PrivatAgent",
                       "owner_email": INHABERIN, "privat": True},
        "tok-offen": {"type": "agent", "sub": "agent:OffenAgent", "agent_name": "OffenAgent",
                      "owner_email": "betrieb@example.org", "privat": False},
    }

    def pruefen(a):
        return tokens.get(a.split(" ", 1)[1]) if a else None
    monkeypatch.setattr(jwt_pruefung, "pruefen", pruefen)
    monkeypatch.setattr(jwt_pruefung, "claims_oder_none", pruefen)
    return laeufe


def _bild(token, **rumpf):
    body = {"prompt": "ein kleiner blauer Kreis", "width": 1024, "height": 1024, **rumpf}
    return TestClient(main.app).post("/ai/genimage", headers={"Authorization": f"Bearer {token}"}, json=body)


@pytest.mark.parametrize("rumpf", [{"route": "subscription"}, {"model": "codex-imagegen"}, {}])
def test_privates_konto_nimmt_den_abo_weg_ohne_sitzung(codex, rumpf):
    """Die Sperre aus Schritt 1 (113e7c8) ist mit N17 aufgehoben: codex startet auch
    fuer ein privates Konto, aber immer mit --ephemeral (Ablage siehe test_7521_n17)."""
    r = _bild("tok-privat", **rumpf)
    assert r.status_code != 403 or r.json()["detail"].get("error") != "privat_weg_nicht_verfuegbar", r.text
    assert len(codex) == 1 and "--ephemeral" in codex[0]


def test_offenes_konto_nimmt_den_abo_weg_wie_bisher(codex):
    """Gegenprobe: fuer alle anderen aendert sich nichts, codex startet."""
    r = _bild("tok-offen", route="subscription")
    assert len(codex) == 1, r.text
    assert r.status_code == 502, r.text   # Attrappe ohne Pfadzeile


# --- Ursache (Schritt 2): codex ohne Sitzungsdatei --------------------------

def test_bildweg_startet_codex_mit_ephemeral(codex):
    """Am alten Stand rot: der Bildweg startete codex ohne --ephemeral."""
    _bild("tok-offen", route="subscription")
    assert "--ephemeral" in codex[0]
    assert codex[0][-1] == "-"


# --- Auffangnetz (Schritt 3): codex-als-alex raeumt das Text-Home auf -------

import os
import re
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _funktion(name_datei, fn="aufraeumen"):
    s = (REPO / "deploy" / "apiai" / name_datei).read_text()
    m = re.search(rf"^{fn}\(\) \{{\n.*?^\}}\n", s, re.S | re.M)
    assert m, f"{fn} fehlt in {name_datei}"
    return m.group(0)


def test_beide_wrapper_raeumen_mit_derselben_funktion_auf():
    assert _funktion("codex-als-alex") == _funktion("codex-als-dienst")


def _wrapper_kopie(tmp_path):
    """codex-als-alex mit Wurzeln unter tmp_path; exec gibt nur aus, was startete."""
    wurzel, haupt = tmp_path / "cli", tmp_path / "haupt"
    (wurzel / "arbeit").mkdir(parents=True)
    haupt.mkdir()
    (haupt / "auth.json").write_text("{}")
    s = (REPO / "deploy" / "apiai" / "codex-als-alex").read_text()
    for alt, neu in (("WURZEL=/var/lib/api-ai-cli\n", f"WURZEL={wurzel}\n"),
                     ("HAUPT=/home/alex/.codex\n", f"HAUPT={haupt}\n"),
                     ("exec env -i", "echo START env -i")):
        assert s.count(alt) == 1, alt
        s = s.replace(alt, neu)
    p = tmp_path / "codex-als-alex"
    p.write_text(s)
    p.chmod(0o755)
    return p, wurzel / "codex-text", haupt


def _datei(p: Path, alter_s: float):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("x")
    t = time.time() - alter_s
    os.utime(p, (t, t))
    return p


def test_text_home_verliert_alte_sitzungen_nicht_den_altbestand(tmp_path):
    p, text, haupt = _wrapper_kopie(tmp_path)
    text.mkdir()
    alt = _datei(text / "sessions" / "2026" / "12" / "17" / "rollout-alt.jsonl", 2 * 86400)
    neu = _datei(text / "sessions" / "2026" / "12" / "18" / "rollout-neu.jsonl", 600)
    bild = _datei(text / "generated_images" / "x" / "a.png", 3 * 3600)
    aufbewahrt = _datei(text / "aufbewahrt-7521" / "sessions" / "2026" / "11" / "26" / "r.jsonl", 20 * 86400)
    eigen = _datei(haupt / "sessions" / "2026" / "12" / "01" / "alex.jsonl", 10 * 86400)
    r = subprocess.run([str(p), "text", "exec", "--json", "-s", "read-only", "-"], input="x",
                       capture_output=True, text=True)
    assert r.returncode == 0 and "START" in r.stdout, r.stderr
    assert not alt.exists() and not bild.exists()
    assert neu.exists(), "juenger als ein Tag bleibt"
    assert aufbewahrt.exists(), "Altbestand liegt ausserhalb von sessions/ und bleibt bis zu Alex' Ja"
    assert eigen.exists()


def test_haupt_home_wird_nie_aufgeraeumt(tmp_path):
    p, text, haupt = _wrapper_kopie(tmp_path)
    eigen = _datei(haupt / "sessions" / "2026" / "12" / "01" / "alex.jsonl", 10 * 86400)
    r = subprocess.run([str(p), "haupt", "exec", "--json", "-"], input="x", capture_output=True, text=True)
    assert r.returncode == 0 and "START" in r.stdout, r.stderr
    assert eigen.exists(), "im Haupt-Home liegen Alex' eigene codex-Sitzungen"


@pytest.mark.parametrize("art", ["gleich", "verweis_auf_haupt", "unterordner_verweis", "text_im_haupt"])
def test_text_home_muss_getrennt_sein(tmp_path, art):
    """ReviewCodex M1 (37922): Zeigt das Text-Home auf das Haupt-Home, raeumte
    aufraeumen Alex' eigene Sitzungen ab. Jetzt bricht der Wrapper vorher ab."""
    p, text, haupt = _wrapper_kopie(tmp_path)
    eigen = [_datei(haupt / o / "behalten", 3 * 86400) for o in ("sessions", "generated_images")]
    s = p.read_text()
    if art == "gleich":
        s = s.replace(f"TEXT=$WURZEL/codex-text\n", f"TEXT={haupt}\n")
    elif art == "verweis_auf_haupt":
        text.symlink_to(haupt, target_is_directory=True)
    elif art == "unterordner_verweis":
        text.mkdir()
        (text / "sessions").symlink_to(haupt / "sessions", target_is_directory=True)
    else:
        innen = haupt / "codex-text"
        innen.mkdir()
        s = s.replace("TEXT=$WURZEL/codex-text\n", f"TEXT={innen}\n")
    p.write_text(s)
    r = subprocess.run([str(p), "text", "exec", "--json", "-s", "read-only", "-"], input="x",
                       capture_output=True, text=True)
    assert r.returncode == 64 and "START" not in r.stdout, (r.returncode, r.stdout, r.stderr)
    assert all(f.exists() for f in eigen)


def test_aufraeumen_meldet_fehler_statt_zu_schweigen(tmp_path):
    """ReviewCodex (37922): Ein Loeschfehler war mit `|| true` unsichtbar."""
    p, text, haupt = _wrapper_kopie(tmp_path)
    text.mkdir()
    gesperrt = text / "sessions" / "2026"
    alt = _datei(gesperrt / "alt.jsonl", 2 * 86400)
    gesperrt.chmod(0o500)
    try:
        r = subprocess.run([str(p), "text", "exec", "--json", "-s", "read-only", "-"], input="x",
                           capture_output=True, text=True)
    finally:
        gesperrt.chmod(0o700)
    if os.geteuid() == 0:
        pytest.skip("root loescht trotz 0500")
    assert r.returncode == 0 and "START" in r.stdout, r.stderr
    assert "aufraeumen in sessions unvollstaendig" in r.stderr
    assert "alt.jsonl" not in r.stderr and alt.exists()
