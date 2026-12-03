"""#4784 (Config e172b2cb): Die Claude-Fassung steht im Repo (deploy/apiai/claude-fassung)
und wandert mit dem Release der api-ai. claude-einrichten.sh liest sie als Vorgabe,
CLAUDE_FASSUNG uebersteuert. --nur-fassung aendert nichts (kein npm, kein Schreiben)."""
import os
import re
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SKRIPT = REPO / "deploy" / "apiai" / "claude-einrichten.sh"
DATEI = REPO / "deploy" / "apiai" / "claude-fassung"


def _lauf(skript: Path, env_extra=None):
    env = {"PATH": "/usr/bin:/bin", "HOME": "/nonexistent"}
    env.update(env_extra or {})
    return subprocess.run(["bash", str(skript), "--nur-fassung"], capture_output=True, text=True,
                          env=env, timeout=20)


def test_datei_traegt_eine_fassung():
    assert re.fullmatch(r"\d+\.\d+\.\d+\n?", DATEI.read_text())


def test_vorgabe_aus_der_datei():
    r = _lauf(SKRIPT)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == DATEI.read_text().strip()


def test_umgebung_uebersteuert():
    r = _lauf(SKRIPT, {"CLAUDE_FASSUNG": "9.8.7"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "9.8.7"


def test_ohne_datei_bricht_ab(tmp_path):
    kopie = tmp_path / "claude-einrichten.sh"
    shutil.copy(SKRIPT, kopie)
    r = _lauf(kopie)
    assert r.returncode == 1
    assert "claude-fassung" in r.stderr
    assert r.stdout == ""


def test_ungueltige_datei_bricht_ab(tmp_path):
    kopie = tmp_path / "claude-einrichten.sh"
    shutil.copy(SKRIPT, kopie)
    (tmp_path / "claude-fassung").write_text("latest\n")
    r = _lauf(kopie)
    assert r.returncode == 1
    assert "unklar" in r.stderr


def test_kein_home_von_alex_mehr():
    assert "/home/alex" not in SKRIPT.read_text()
