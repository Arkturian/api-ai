"""#4784 (Config e172b2cb): Die Claude-Fassung steht im Repo (deploy/apiai/claude-fassung)
und wandert mit dem Release der api-ai. claude-einrichten.sh liest sie als Vorgabe,
CLAUDE_FASSUNG uebersteuert. --nur-fassung aendert nichts (kein npm, kein Schreiben)."""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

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


def test_fassung_loest_die_familien_auf_5_6_auf():
    """#8161: Der Dienst nennt nur Familien (sonnet, opus), welche Version laeuft, entscheidet die CLI.
    Gemessen am 22.12.2026: 2.1.330 nimmt fuer sonnet noch 5.5, 2.1.354 nimmt 5.6. Nicht darunter zurueck."""
    assert tuple(int(z) for z in DATEI.read_text().strip().split(".")) >= (2, 1, 354)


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


def _attrappen(bin_dir: Path):
    """npm, sudo und install als Attrappen: npm legt nur package.json und cli.js an,
    install laesst -o/-g weg (der Test laeuft nicht als root)."""
    bin_dir.mkdir()
    (bin_dir / "npm").write_text(
        "#!/bin/bash\nset -eu\nwhile [[ $# -gt 0 ]]; do case $1 in --prefix) P=$2; shift 2;; "
        "@anthropic-ai/claude-code@*) V=${1##*@}; shift;; *) shift;; esac; done\n"
        "D=$P/lib/node_modules/@anthropic-ai/claude-code; mkdir -p \"$D\"\n"
        "printf '{\"version\":\"%s\",\"bin\":{\"claude\":\"cli.js\"}}' \"$V\" > \"$D/package.json\"\n"
        "printf '#!/bin/sh\\necho \"%s (Claude Code)\"\\n' \"$V\" > \"$D/cli.js\"; chmod 755 \"$D/cli.js\"\n")
    (bin_dir / "sudo").write_text("#!/bin/bash\n[[ $1 == -n ]] && shift; [[ $1 == -u ]] && shift 2; exec \"$@\"\n")
    (bin_dir / "systemctl").write_text(
        "#!/bin/bash\n[[ -z ${ATTRAPPE_ROT:-} || $3 != ${ATTRAPPE_ROT} ]] || exit 1\n"
        "U=\" ${ATTRAPPE_UNITS-api-ai} \"\n"
        "case $3 in LoadState) [[ $U == *\" $5 \"* ]] && echo loaded || echo not-found;;\n"
        "  User) printf '%s\\n' \"${ATTRAPPE_USER:-}\";; esac\n")
    (bin_dir / "getent").write_text("#!/bin/bash\n[[ $2 == \"${ATTRAPPE_OHNE:-}\" ]] && exit 2\necho \"$2:x:1:1::/tmp:/bin/sh\"\n")
    (bin_dir / "install").write_text(
        "#!/bin/bash\nA=(); while [[ $# -gt 0 ]]; do case $1 in -o|-g) shift 2;; *) A+=(\"$1\"); shift;; esac; done\n"
        "exec /usr/bin/install \"${A[@]}\"\n")
    for f in ("npm", "sudo", "install", "systemctl", "getent"):
        (bin_dir / f).chmod(0o755)


def test_legt_fehlende_basis_an(tmp_path):
    """hafner 03.12.: /usr/local/lib/api-ai fehlte, mktemp brach mit Exit 1 ab.
    Kopie des Skripts mit BASIS in einem leeren Ordner, der noch nicht existiert."""
    basis = tmp_path / "frisch" / "api-ai"
    (tmp_path / "frisch").mkdir()
    text = SKRIPT.read_text()
    assert text.count("BASIS=/usr/local/lib/api-ai\n") == 1
    kopie = tmp_path / "claude-einrichten.sh"
    kopie.write_text(text.replace("BASIS=/usr/local/lib/api-ai\n", f"BASIS={basis}\n"))
    shutil.copy(DATEI, tmp_path / "claude-fassung")
    _attrappen(tmp_path / "bin")
    env = {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "HOME": "/nonexistent"}
    r = subprocess.run(["bash", str(kopie)], capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == 0, r.stderr
    assert basis.is_dir() and oct(basis.stat().st_mode & 0o777) == "0o755"
    aufruf = basis / "bin" / "claude"
    assert os.access(aufruf, os.X_OK)
    fassung = DATEI.read_text().strip()
    assert subprocess.run([str(aufruf)], capture_output=True, text=True).stdout.strip() == f"{fassung} (Claude Code)"
    # Unit ohne User= (hafner 03.12.): Probe als root, nicht als apiai
    assert f"Fassung als root: {fassung} (Claude Code)" in r.stdout, r.stdout
    # zweiter Lauf: Fassung stimmt schon, nichts neu installiert
    r2 = subprocess.run(["bash", str(kopie)], capture_output=True, text=True, env=env, timeout=30)
    assert r2.returncode == 0, r2.stderr
    assert "installiert:" not in r2.stdout


def test_probe_als_benutzer_der_unit(tmp_path):
    """Kern: Unit mit User=apiai -> die Schlusszeile probt als apiai."""
    basis = tmp_path / "b"
    kopie = tmp_path / "claude-einrichten.sh"
    kopie.write_text(SKRIPT.read_text().replace("BASIS=/usr/local/lib/api-ai\n", f"BASIS={basis}\n"))
    shutil.copy(DATEI, tmp_path / "claude-fassung")
    _attrappen(tmp_path / "bin")
    env = {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "HOME": "/nonexistent", "ATTRAPPE_USER": "apiai"}
    r = subprocess.run(["bash", str(kopie)], capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == 0, r.stderr
    assert "Fassung als apiai: " in r.stdout, r.stdout


@pytest.mark.parametrize("umgebung,rc,text", [
    ({"ATTRAPPE_UNITS": "agentos-api-ai", "ATTRAPPE_USER": "apiai"}, 0, "Fassung als apiai: "),   # Kundenbox
    ({"ATTRAPPE_UNITS": "x-api-ai", "API_AI_UNIT": "x-api-ai"}, 0, "Fassung als root: "),
    ({"ATTRAPPE_UNITS": ""}, 1, "keine Unit"),                       # frueher still als root geprobt
    ({"ATTRAPPE_ROT": "LoadState"}, 1, "gescheitert"),
    ({"ATTRAPPE_ROT": "User"}, 1, "nicht lesbar"),
    ({"ATTRAPPE_USER": "weg", "ATTRAPPE_OHNE": "weg"}, 1, "gibt es nicht"),
    ({"CLAUDE_ROT": "1"}, 1, "startet nicht"),                       # frueher von echo verdeckt
])
def test_probe_verdeckt_keinen_fehler(tmp_path, umgebung, rc, text):
    """#6832, ReviewCodex 32201/M3: Eine gescheiterte Abfrage heisst nicht root, ein gescheiterter Start nicht gut."""
    kopie = tmp_path / "claude-einrichten.sh"
    kopie.write_text(SKRIPT.read_text().replace("BASIS=/usr/local/lib/api-ai\n", f"BASIS={tmp_path / 'b'}\n"))
    shutil.copy(DATEI, tmp_path / "claude-fassung")
    _attrappen(tmp_path / "bin")
    if umgebung.get("CLAUDE_ROT"):
        (tmp_path / "bin" / "sudo").write_text("#!/bin/bash\nexit 1\n")
    env = {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "HOME": "/nonexistent", **umgebung}
    r = subprocess.run(["bash", str(kopie)], capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == rc and text in (r.stderr if rc else r.stdout), (r.stdout, r.stderr)
