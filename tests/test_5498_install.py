"""#5498 (Teil von #5384): api-ai aus der root-eigenen Kopie nach /opt/api-ai ausrollen.

Ruft das echte deploy/install.sh ohne root auf. Die Testhaken API_AI_INSTALL_WURZEL, API_AI_INSTALL_WARTEN und
API_AI_INSTALL_RUHE gelten nur ohne root. Die privilegierten Befehle (runuser, getent, chown, setfacl, systemctl),
curl und ps sind Stubs, die jeden Aufruf in eine gemeinsame Liste schreiben. git, rsync, mktemp, mv, cmp, grep, stat
und python3 sind echt. Vorlage: 3d-api tests/test_install_sh.py (#5409).

Dazu der Vertrag ueber REST (/health meldet commit), das Lock gegen requirements.txt und die Pfade, die mit dem Umzug
wechseln (Wrapper-Freigabe der codex-Anweisung, kein fester alter Baum im ausgelieferten Code).
"""
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SKRIPT = REPO / "deploy" / "install.sh"
ALTER_COMMIT = "a" * 40
LOCK_ALT = "fastapi==0.104.1\n"
LOCK_NEU = "fastapi==0.104.1\nanyio==4.13.0\n"

linux = pytest.mark.skipif(sys.platform != "linux", reason="install.sh ist fuer den Linux-Kern (rsync, GNU)")

STUBS = {
    "runuser": r"""#!/bin/bash
echo "runuser $*" >> "$API_AI_INSTALL_WURZEL/aufrufe.log"
while [ "$1" != "--" ]; do shift; done; shift
args=("$@")
for i in "${!args[@]}"; do
  if [ "${args[$i]}" = python3 ] && [ "${args[$((i+1))]}" = -m ] && [ "${args[$((i+2))]}" = venv ]; then
    ziel="${args[$((i+3))]}"; mkdir -p "$ziel/bin"
    printf '#!/bin/bash\necho "pip $*" >> "%s/aufrufe.log"\n[ ! -f "%s/pip-rot" ]\n' \
      "$API_AI_INSTALL_WURZEL" "$API_AI_INSTALL_WURZEL" > "$ziel/bin/pip"
    chmod 755 "$ziel/bin/pip"; exit 0
  fi
done
exec "$@"
""",
    "getent": r"""#!/bin/bash
[ "$1" = passwd ] && [ -f "$API_AI_INSTALL_WURZEL/nutzer-$2" ] && { echo "$2:x:990:990::/var/lib/api-ai:/usr/sbin/nologin"; exit 0; }
exit 2
""",
    "chown": r"""#!/bin/bash
echo "chown $*" >> "$API_AI_INSTALL_WURZEL/aufrufe.log"
""",
    "setfacl": r"""#!/bin/bash
echo "setfacl $*" >> "$API_AI_INSTALL_WURZEL/aufrufe.log"
""",
    # Die Unit zeigt auf /opt/api-ai/app, ausser die Datei alte-unit liegt da. Nach einem Start meldet der Dienst den
    # Commit aus app/BUILD_COMMIT; mit der Datei rot-<commit> bleibt er rot.
    "systemctl": r"""#!/bin/bash
W="$API_AI_INSTALL_WURZEL"
echo "systemctl $*" >> "$W/aufrufe.log"
case "$1" in
  show)
    if [ -f "$W/alte-unit" ]; then echo /var/www/api-ai.arkturian.com; else echo /opt/api-ai/app; fi ;;
  restart)
    c="$(cat "$W/opt/api-ai/app/BUILD_COMMIT" 2>/dev/null || true)"
    if [ -n "$c" ] && [ ! -f "$W/rot-$c" ]; then
      printf '{"status": "healthy", "commit": "%s"}' "$c" > "$W/health.json"
    else
      rm -f "$W/health.json"
    fi ;;
esac
""",
    "curl": r"""#!/bin/bash
cat "$API_AI_INSTALL_WURZEL/health.json" 2>/dev/null || exit 7
""",
    # Prozessliste aus der Datei ps.txt (eine Zeile je Prozess, nur args), sonst leer.
    "ps": r"""#!/bin/bash
echo "ps $*" >> "$API_AI_INSTALL_WURZEL/aufrufe.log"
cat "$API_AI_INSTALL_WURZEL/ps.txt" 2>/dev/null || true
""",
}


def _git(cwd, *args):
    env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, env=env,
                          check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def quelle(tmp_path):
    """Kopie wie agentos-deploy sie anlegt, aber mit 700/600: Die Rechte der Quelle duerfen nicht durchschlagen."""
    q = tmp_path / "quelle"
    for d in ("ai/data", "static/realtime-test", "tools", "deploy/apiai", "tests", ".github/workflows", ".devops",
              "docs", "scripts"):
        (q / d).mkdir(parents=True)
    (q / "main.py").write_text("NEU = True\n")
    (q / "ai" / "__init__.py").write_text("")
    (q / "ai" / "data" / "codex_text_anweisung.md").write_text("Anweisung\n")
    (q / "static" / "realtime-test" / "index.html").write_text("<p>\n")
    (q / "tools" / "radio_ton.py").write_text("TON = 1\n")
    (q / "requirements.txt").write_text("fastapi>=0.104.1\n")
    (q / "requirements.lock").write_text(LOCK_ALT)
    (q / "deploy" / "install.sh").write_text("# nicht ausliefern\n")
    (q / "deploy" / "apiai" / "codex-als-dienst").write_text("# nicht ausliefern\n")
    (q / "tests" / "test_x.py").write_text("")
    (q / ".github" / "workflows" / "deploy-arkserver.yml").write_text("")
    (q / ".devops" / "rollback.sh").write_text("")
    (q / "docs" / "INSTANZ.md").write_text("")
    (q / "scripts" / "tenant_leak_check.py").write_text("")
    (q / "devops").write_text("")
    (q / ".env.example").write_text("OPENAI_API_KEY=\n")
    (q / "README.md").write_text("")
    _git(q, "init", "-q")
    _git(q, "add", "-A")
    _git(q, "commit", "-qm", "stand")
    for p in q.rglob("*"):
        if ".git" not in p.parts:
            p.chmod(0o700 if p.is_dir() else 0o600)
    return q


@pytest.fixture
def wurzel(tmp_path):
    w = tmp_path / "wurzel"
    (w / "opt").mkdir(parents=True)
    (w / "var/lib/api-ai/narrate_jobs").mkdir(parents=True)
    s = tmp_path / "stubs"
    s.mkdir()
    for name, text in STUBS.items():
        (s / name).write_text(text)
        (s / name).chmod(0o755)
    (w / "nutzer-apiai").touch()
    # Die Nachbarn in /opt/api-ai (Radio-Werkzeuge, #4054) gibt es am Kern schon.
    for d in ("fassung-venv/bin", "ton-venv/bin", "dfn-modell"):
        (w / "opt/api-ai" / d).mkdir(parents=True)
    (w / "opt/api-ai/ton-venv/bin/python").write_text("ton")
    return w


def _vorstand(w: Path, lock: str = LOCK_ALT):
    """Ein laufender Stand in /opt/api-ai: app mit Code und BUILD_COMMIT, venv mit pip-Stub."""
    app = w / "opt/api-ai/app"
    app.mkdir(parents=True)
    (app / "main.py").write_text("ALT = True\n")
    (app / "nur_alt.py").write_text("WEG = True\n")
    (app / "requirements.lock").write_text(lock)
    (app / "BUILD_COMMIT").write_text(ALTER_COMMIT + "\n")
    (w / "opt/api-ai/venv/bin").mkdir(parents=True)
    pip = w / "opt/api-ai/venv/bin/pip"
    pip.write_text(f'#!/bin/bash\necho "pip $*" >> "{w}/aufrufe.log"\n[ ! -f "{w}/pip-rot" ]\n')
    pip.chmod(0o755)


def _lauf(quelle: Path, w: Path, *, haken: bool = True, ruhe: str = "1"):
    env = {"PATH": f"{w.parent / 'stubs'}:/usr/bin:/bin", "HOME": str(w.parent), "LANG": "C.UTF-8",
           "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}
    if haken:
        env.update({"API_AI_INSTALL_WURZEL": str(w), "API_AI_INSTALL_WARTEN": "2", "API_AI_INSTALL_RUHE": ruhe})
    # umask 077 wie in agentos-deploy: Was das Skript anlegt, muss trotzdem fuer apiai lesbar sein.
    return subprocess.run(["bash", "-c", 'umask 077; exec bash "$0"', str(SKRIPT)], cwd=quelle, env=env,
                          capture_output=True, text=True, timeout=60)


def _aufrufe(w: Path) -> list[str]:
    p = w / "aufrufe.log"
    return p.read_text().splitlines() if p.exists() else []


def _modus(p: Path) -> int:
    return stat.S_IMODE(p.stat().st_mode)


def _baum(p: Path) -> dict:
    return {str(x.relative_to(p)): (x.read_bytes() if x.is_file() else None) for x in sorted(p.rglob("*"))}


@linux
def test_liefert_nur_die_allowlist_mit_festen_rechten_und_commit(quelle, wurzel):
    _vorstand(wurzel)
    r = _lauf(quelle, wurzel)
    assert r.returncode == 0, r.stderr
    ziel = wurzel / "opt/api-ai"
    app = ziel / "app"
    commit = _git(quelle, "rev-parse", "HEAD")
    assert (app / "main.py").read_text() == "NEU = True\n"
    assert (app / "BUILD_COMMIT").read_text().strip() == commit
    # Was der Dienst zur Laufzeit braucht: ai/, static/ (realtime-test) und tools/ (Radio-Werkzeuge).
    for p in ("ai/data/codex_text_anweisung.md", "static/realtime-test/index.html", "tools/radio_ton.py",
              "requirements.txt", "requirements.lock"):
        assert (app / p).is_file(), p
        assert _modus(app / p) == 0o644, p
    for d in (ziel, app, app / "ai", app / "tools"):
        assert _modus(d) == 0o755, d
    for name in (".git", ".github", "tests", "deploy", ".devops", "docs", "scripts", "devops", ".env.example",
                 "README.md", "nur_alt.py"):
        assert not (app / name).exists(), name
    assert (ziel / "app.prev/main.py").read_text() == "ALT = True\n", "Vorstand bleibt als app.prev"
    assert not list(ziel.glob(".app-*")), "kein halber Ordner bleibt liegen"
    # Die Nachbarn in /opt/api-ai bleiben, ausserhalb von /opt schreibt das Skript nichts.
    assert (ziel / "ton-venv/bin/python").read_text() == "ton"
    assert (ziel / "fassung-venv").is_dir() and (ziel / "dfn-modell").is_dir()
    assert not (wurzel / "var/www").exists()
    aufrufe = _aufrufe(wurzel)
    assert f"setfacl -b {ziel}" in aufrufe
    assert "systemctl restart api-ai" in aufrufe
    assert not any(a.startswith("pip ") for a in aufrufe), "Lock unveraendert: kein pip"
    assert aufrufe[-1] == f"chown -R root:root {ziel / 'venv'}", "venv gehoert am Ende root"


@linux
def test_geaendertes_lock_pip_als_apiai_gepinnt_ohne_aufloesung_nur_wheels(quelle, wurzel):
    _vorstand(wurzel, lock=LOCK_NEU)
    r = _lauf(quelle, wurzel)
    assert r.returncode == 0, r.stderr
    aufrufe = _aufrufe(wurzel)
    pip = [a for a in aufrufe if a.startswith("pip ")]
    assert len(pip) == 1, pip
    assert "--no-deps" in pip[0] and "--only-binary :all:" in pip[0]
    assert pip[0].endswith(f"-r {quelle}/requirements.lock"), "das Lock, nicht requirements.txt"
    assert any(a.startswith("runuser -u apiai -- env -i ") and "/venv/bin/pip install" in a for a in aufrufe)
    venv = str(wurzel / "opt/api-ai/venv")
    i_pip = aufrufe.index(pip[0])
    assert aufrufe.index(f"chown -R apiai:apiai {venv}") < i_pip
    assert f"chown -R root:root {venv}" in aufrufe[i_pip:], "venv geht nach pip an root zurueck"
    assert aufrufe.index("systemctl restart api-ai") > i_pip, "pip vor dem Tausch"


@linux
def test_erster_lauf_baut_das_venv_und_endet_rot_mit_dem_weg_zurueck(quelle, wurzel):
    commit = _git(quelle, "rev-parse", "HEAD")
    (wurzel / f"rot-{commit}").touch()
    r = _lauf(quelle, wurzel)
    assert r.returncode == 1
    aufrufe = _aufrufe(wurzel)
    assert any("python3 -m venv" in a for a in aufrufe) and any(a.startswith("pip install") for a in aufrufe)
    assert "kein Vorstand" in r.stderr and "Drop-ins" in r.stderr
    assert [a for a in aufrufe if a.startswith("systemctl restart")] == ["systemctl restart api-ai"]


@linux
def test_rotes_pip_tauscht_nichts(quelle, wurzel):
    _vorstand(wurzel, lock=LOCK_NEU)
    (wurzel / "pip-rot").touch()
    r = _lauf(quelle, wurzel)
    assert r.returncode == 1
    ziel = wurzel / "opt/api-ai"
    assert (ziel / "app/main.py").read_text() == "ALT = True\n"
    assert not (ziel / "app.prev").exists() and not list(ziel.glob(".app-*"))
    aufrufe = _aufrufe(wurzel)
    assert not any(a.startswith("systemctl restart") for a in aufrufe)
    assert aufrufe[-1] == f"chown -R root:root {ziel / 'venv'}"


@linux
def test_rotes_health_holt_vorstand_und_dessen_pakete_zurueck(quelle, wurzel):
    _vorstand(wurzel, lock=LOCK_NEU)
    commit = _git(quelle, "rev-parse", "HEAD")
    (wurzel / f"rot-{commit}").touch()
    r = _lauf(quelle, wurzel)
    assert r.returncode == 1
    app = wurzel / "opt/api-ai/app"
    assert (app / "main.py").read_text() == "ALT = True\n" and (app / "nur_alt.py").exists()
    assert (app / "BUILD_COMMIT").read_text().strip() == ALTER_COMMIT
    assert (wurzel / "opt/api-ai/app.failed/BUILD_COMMIT").read_text().strip() == commit
    aufrufe = _aufrufe(wurzel)
    pip = [a for a in aufrufe if a.startswith("pip ")]
    assert len(pip) == 2 and pip[1].endswith(f"-r {app}/requirements.lock") and "--no-deps" in pip[1]
    neustarts = [i for i, a in enumerate(aufrufe) if a.startswith("systemctl restart")]
    assert len(neustarts) == 2 and aufrufe.index(pip[1]) < neustarts[-1], "Pakete des Vorstands vor dessen Start"
    assert "Vorstand gesund: " + ALTER_COMMIT in r.stderr


@linux
@pytest.mark.parametrize("belegung", ["agy", "codex-dienst", "codex-alex", "narrate"])
def test_belegt_wird_nichts_getauscht_und_nichts_abgeschossen(quelle, wurzel, belegung):
    _vorstand(wurzel, lock=LOCK_NEU)
    if belegung == "narrate":
        (wurzel / "var/lib/api-ai/narrate_jobs/j1.json").write_text('{"id": "j1", "state": "running"}')
    else:
        zeile = {"agy": "/bin/bash /usr/local/libexec/api-ai/agy-als-dienst --print hallo",
                 "codex-dienst": "sudo -n -u apiai-codex /usr/local/libexec/api-ai/codex-als-dienst k1 text exec",
                 "codex-alex": "/bin/bash /usr/local/libexec/api-ai/codex-als-alex text exec --json"}[belegung]
        (wurzel / "ps.txt").write_text(zeile + "\n")
    vorher = (wurzel / "opt/api-ai/app/main.py").read_text()
    r = _lauf(quelle, wurzel, ruhe="1")
    assert r.returncode == 1, r.stderr
    assert "belegt" in r.stderr
    ziel = wurzel / "opt/api-ai"
    assert (ziel / "app/main.py").read_text() == vorher
    assert not (ziel / "app.prev").exists() and not list(ziel.glob(".app-*"))
    aufrufe = _aufrufe(wurzel)
    assert not any(a.startswith("systemctl restart") for a in aufrufe)
    pip = [a for a in aufrufe if a.startswith("pip ")]
    assert len(pip) == 2 and pip[1].endswith(f"-r {ziel / 'app'}/requirements.lock"), "Pakete des Vorstands zurueck"


@linux
def test_ruhe_zaehlt_nur_echte_wrapper_und_laufende_jobs(quelle, wurzel):
    """Eine Suche nach dem Namen und ein fertiger Job halten nichts auf."""
    _vorstand(wurzel)
    (wurzel / "ps.txt").write_text("grep -E agy-als-dienst|codex-als-alex text\nvim /usr/local/libexec/api-ai/x\n")
    (wurzel / "var/lib/api-ai/narrate_jobs/j1.json").write_text('{"id": "j1", "state": "done"}')
    r = _lauf(quelle, wurzel, ruhe="0")
    assert r.returncode == 0, r.stderr
    assert "systemctl restart api-ai" in _aufrufe(wurzel)


@linux
def test_ohne_root_und_ohne_haken_abgelehnt(quelle, wurzel):
    r = _lauf(quelle, wurzel, haken=False)
    assert r.returncode == 2 and "nur als root" in r.stderr


@linux
def test_unit_noch_auf_altem_baum_aendert_nichts(quelle, wurzel):
    _vorstand(wurzel)
    (wurzel / "alte-unit").touch()
    vorher = _baum(wurzel / "opt")
    r = _lauf(quelle, wurzel)
    assert r.returncode == 2 and "Drop-ins" in r.stderr
    assert _baum(wurzel / "opt") == vorher
    assert not any(a.startswith(("systemctl restart", "pip ", "chown")) for a in _aufrufe(wurzel))


@linux
def test_ohne_dienstnutzer_aendert_nichts(quelle, wurzel):
    _vorstand(wurzel)
    (wurzel / "nutzer-apiai").unlink()
    vorher = _baum(wurzel / "opt")
    r = _lauf(quelle, wurzel)
    assert r.returncode == 2 and "apiai fehlt" in r.stderr
    assert _baum(wurzel / "opt") == vorher


@linux
@pytest.mark.parametrize("fehler", ["verweis", "schreibbar", "lock_fehlt"])
def test_unsichere_oder_unvollstaendige_quelle_aendert_nichts(quelle, wurzel, fehler):
    _vorstand(wurzel)
    if fehler == "verweis":
        (quelle / "ai" / "boese.py").symlink_to("/etc/passwd")
    elif fehler == "schreibbar":
        (quelle / "main.py").chmod(0o666)
    else:
        (quelle / "requirements.lock").unlink()
    vorher = _baum(wurzel / "opt")
    r = _lauf(quelle, wurzel)
    assert r.returncode == 2
    assert _baum(wurzel / "opt") == vorher
    assert not any(a.startswith("systemctl restart") for a in _aufrufe(wurzel))


@linux
def test_ziel_hinter_einem_verweis_abgelehnt(quelle, wurzel, tmp_path):
    _vorstand(wurzel)
    fremd = tmp_path / "fremd"
    (wurzel / "opt/api-ai").rename(fremd)
    (wurzel / "opt/api-ai").symlink_to(fremd)
    vorher = _baum(fremd)
    r = _lauf(quelle, wurzel)
    assert r.returncode == 2 and "nicht sicher" in r.stderr
    assert _baum(fremd) == vorher


@linux
def test_schreibbarer_ordner_ueber_dem_ziel_abgelehnt(quelle, wurzel):
    _vorstand(wurzel)
    (wurzel / "opt").chmod(0o775)
    vorher = _baum(wurzel / "opt")
    r = _lauf(quelle, wurzel)
    (wurzel / "opt").chmod(0o755)
    assert r.returncode == 2 and "nicht sicher" in r.stderr
    assert _baum(wurzel / "opt") == vorher


# ---- Vertrag am Repo ----------------------------------------------------------------------------------------------

def _namen(zeilen):
    for z in zeilen:
        z = z.split("#", 1)[0].strip()
        if not z or z.startswith("-"):
            continue
        name = re.match(r"[A-Za-z0-9_.\-]+", z).group(0)
        marker = z.split(";", 1)[1].strip() if ";" in z else ""
        yield name.lower().replace("_", "-"), marker


def test_lock_pinnt_jedes_paket_aus_requirements_txt():
    lock = {}
    for z in (REPO / "requirements.lock").read_text().splitlines():
        z = z.split("#", 1)[0].strip()
        if z:
            name, _, version = z.partition("==")
            assert version, f"nicht gepinnt: {z}"
            lock[name.lower().replace("_", "-")] = version
    fehlt = []
    for name, marker in _namen((REPO / "requirements.txt").read_text().splitlines()):
        if marker and not eval(marker, {"python_version": "3.11"}):   # der Kern laeuft mit 3.11
            continue
        if name not in lock:
            fehlt.append(name)
    assert not fehlt, f"in requirements.txt, aber nicht im Lock: {fehlt}"


def test_ausgelieferter_code_nennt_den_alten_baum_nicht():
    """Nach dem Umzug gibt es /var/www/api-ai.arkturian.com nicht mehr; nichts Ausgeliefertes darf darauf zeigen."""
    treffer = []
    for wurzel in ("main.py", "ai", "static", "tools"):
        p = REPO / wurzel
        for f in ([p] if p.is_file() else p.rglob("*")):
            if f.is_file() and f.suffix in (".py", ".md", ".json", ".html", ".js", ".txt", ".sh"):
                if "/var/www/api-ai.arkturian.com" in f.read_text(errors="ignore"):
                    treffer.append(str(f.relative_to(REPO)))
    assert not treffer, treffer


@linux
@pytest.mark.parametrize("wrapper", ["codex-als-dienst", "codex-als-alex"])
def test_wrapper_geben_die_anweisung_am_neuen_ort_frei(wrapper):
    """Die Anweisung liegt nach dem Umzug unter /opt/api-ai/app; der Code leitet den Pfad aus seinem Ort ab."""
    from ai.routes import text_ai_routes
    rel = Path(text_ai_routes.CODEX_TEXT_ANWEISUNG).relative_to(REPO)
    neu = f"/opt/api-ai/app/{rel}"
    text = (REPO / "deploy" / "apiai" / wrapper).read_text()
    assert f"model_instructions_file={neu})" in text


def test_health_meldet_den_commit_aus_build_commit(tmp_path):
    import main
    d = tmp_path / "BUILD_COMMIT"
    d.write_text("0123456789abcdef0123456789abcdef01234567\n")
    assert main._laufender_commit(str(d)) == "0123456789abcdef0123456789abcdef01234567"
    for falsch in ("", "dev\n", "0123456789ABCDEF0123456789ABCDEF01234567", "abc"):
        d.write_text(falsch)
        assert main._laufender_commit(str(d)) is None, falsch
    assert main._laufender_commit(str(tmp_path / "fehlt")) is None


def test_health_vertrag_hat_das_feld_commit(monkeypatch):
    """Ueber REST: agentos-deploy liest `commit` aus /health. Ohne BUILD_COMMIT (Entwicklung) ist es null."""
    from fastapi.testclient import TestClient
    import main
    monkeypatch.delenv("API_ACCESS_KEY", raising=False)
    r = TestClient(main.app, raise_server_exceptions=False).get("/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "healthy"
    assert "commit" in d and (d["commit"] is None or re.fullmatch(r"[0-9a-f]{40}", d["commit"]))
