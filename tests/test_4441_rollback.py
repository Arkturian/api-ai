"""#4441: .devops/rollback.sh findet die Sicherungen der Deploy-Jobs, stellt nur
Code wieder her (.env und venv bleiben), startet neu und prüft /health.

Getestet wird das Skript selbst in einem leeren Arbeitsordner, Neustart und
Health über die Umgebung ersetzt (RESTART_CMD, HEALTH_URL als file://).
Die Eingabe "0\\ny\\n" funktioniert mit der alten und der neuen Fassung.
"""
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

SKRIPT = Path(__file__).resolve().parent.parent / ".devops" / "rollback.sh"

pytestmark = pytest.mark.skipif(shutil.which("rsync") is None, reason="rsync fehlt")


def _aufbau(tmp_path: Path):
    ziel = tmp_path / "serving"
    (ziel / "venv" / "bin").mkdir(parents=True)
    (ziel / "venv" / "bin" / "python").write_text("venv-jetzt")
    (ziel / "main.py").write_text("NEU")
    (ziel / "nur_neu.py").write_text("weg damit")
    env = ziel / ".env"
    env.write_text("GEHEIM=jetzt\n")
    env.chmod(0o600)

    sicher = tmp_path / "backups"
    alt = sicher / "api-ai-20261129-195200"
    (alt / "venv" / "bin").mkdir(parents=True)
    (alt / "venv" / "bin" / "python").write_text("venv-alt")
    (alt / "main.py").write_text("ALT")
    (alt / ".env").write_text("GEHEIM=alt\n")
    (alt / ".env").chmod(0o600)

    ok = tmp_path / "health-ok"
    ok.write_text("{}")
    return ziel, sicher, ok


def _lauf(ziel, sicher, health_url, *args, eingabe="0\ny\n", frist="2"):
    umg = dict(os.environ, DEPLOY_PATH=str(ziel), BACKUP_DIR=str(sicher),
               RESTART_CMD="true", HEALTH_URL=health_url, HEALTH_FRIST_S=frist)
    umg.pop("BACKUP_PREFIX", None)
    return subprocess.run(["bash", str(SKRIPT), *args], input=eingabe, env=umg,
                          capture_output=True, text=True, timeout=60)


def test_vorgabe_findet_sicherung_der_deploy_jobs_und_stellt_code_her(tmp_path):
    ziel, sicher, ok = _aufbau(tmp_path)
    r = _lauf(ziel, sicher, f"file://{ok}")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (ziel / "main.py").read_text() == "ALT"
    assert not (ziel / "nur_neu.py").exists()


def test_env_und_venv_bleiben_unberuehrt(tmp_path):
    ziel, sicher, ok = _aufbau(tmp_path)
    r = _lauf(ziel, sicher, f"file://{ok}")
    assert r.returncode == 0, r.stdout + r.stderr
    env = ziel / ".env"
    assert env.read_text() == "GEHEIM=jetzt\n"
    assert stat.S_IMODE(env.stat().st_mode) == 0o600
    assert (ziel / "venv" / "bin" / "python").read_text() == "venv-jetzt"


def test_vorher_gesicherter_stand_ohne_env_und_wieder_vor(tmp_path):
    ziel, sicher, ok = _aufbau(tmp_path)
    assert _lauf(ziel, sicher, f"file://{ok}").returncode == 0
    vorher = [p for p in sicher.iterdir() if p.name.startswith("api-ai-pre-rollback-")]
    assert len(vorher) == 1
    assert not (vorher[0] / ".env").exists()
    assert not (vorher[0] / "venv").exists()
    r = _lauf(ziel, sicher, f"file://{ok}", "--backup", vorher[0].name, "--yes", eingabe="")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (ziel / "main.py").read_text() == "NEU"
    assert (ziel / ".env").read_text() == "GEHEIM=jetzt\n"


def test_health_rot_ergibt_exit_3(tmp_path):
    ziel, sicher, _ = _aufbau(tmp_path)
    r = _lauf(ziel, sicher, f"file://{tmp_path / 'fehlt'}", frist="1")
    assert r.returncode == 3, r.stdout + r.stderr
    assert "Health nicht grün" in r.stderr
