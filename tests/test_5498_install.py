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

linux = pytest.mark.skipif(sys.platform != "linux", reason="install.sh ist fuer den Linux-Kern (rsync, GNU)")

HASH = "0" * 64
LOCK = f"# Lock\nfastapi==0.104.1 \\\n    --hash=sha256:{HASH}\nanyio==4.13.0 \\\n    --hash=sha256:{HASH}\n"
EXEC_GUT = ("{ path=/opt/api-ai/app/venv/bin/python ; argv[]=/opt/api-ai/app/venv/bin/python -m uvicorn main:app "
            "--host 127.0.0.1 --port 8000 --workers 2 ; ignore_errors=no ; start_time=[n/a] ; pid=0 ; code=(null) }")

STUBS = {
    # runuser: `python3 -m venv <ziel>` legt ein Schein-venv an (python, das `-m pip` protokolliert und mit pip-rot
    # scheitert; Verweis python3 -> /usr/bin/python3 und lib64 -> lib wie ein echtes venv). Mit venv-boese liegt ein
    # Verweis aus dem venv hinaus darin.
    "runuser": r"""#!/bin/bash
W="$API_AI_INSTALL_WURZEL"
echo "runuser $*" >> "$W/aufrufe.log"
while [ "$1" != "--" ]; do shift; done; shift
args=("$@")
for i in "${!args[@]}"; do
  if [ "${args[$i]}" = python3 ] && [ "${args[$((i+1))]}" = -m ] && [ "${args[$((i+2))]}" = venv ]; then
    ziel="${args[$((i+3))]}"; mkdir -p "$ziel/bin" "$ziel/lib"
    ln -s lib "$ziel/lib64"; ln -s /usr/bin/python3 "$ziel/bin/python3"
    printf '#!/bin/bash\necho "python $*" >> "%s/aufrufe.log"\n[ ! -f "%s/pip-rot" ]\n' "$W" "$W" > "$ziel/bin/python"
    chmod 755 "$ziel/bin/python"
    echo "neu" > "$ziel/lib/marke"
    [ ! -f "$W/venv-boese" ] || ln -s /etc/passwd "$ziel/lib/boese"
    exit 0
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
    # systemctl show im echten Format: je --property=<Feld> Zeilen "<Feld>=<Wert>"; der Wert kommt aus unit-<Feld>
    # (mehrzeilig erlaubt, wie EnvironmentFiles am Kern), sonst der Sollwert. systemctl-show-rot: Abfrage scheitert;
    # unit-<Feld>-fehlt: Feld fehlt in der Ausgabe. Nach einem Start meldet der Dienst den Commit aus app/BUILD_COMMIT;
    # mit der Datei rot-<commit> bleibt er rot.
    "systemctl": r"""#!/bin/bash
W="$API_AI_INSTALL_WURZEL"
echo "systemctl $*" >> "$W/aufrufe.log"
case "$1" in
  show)
    [ ! -f "$W/systemctl-show-rot" ] || exit 1
    shift
    for a in "$@"; do
      case "$a" in --property=*) feld="${a#--property=}" ;; *) continue ;; esac
      [ ! -f "$W/unit-$feld-fehlt" ] || continue
      if [ -f "$W/unit-$feld" ]; then sed "s/^/$feld=/" "$W/unit-$feld"; continue; fi
      case "$feld" in
        LoadState) echo LoadState=loaded ;;
        User) echo User=apiai ;;
        WorkingDirectory) echo WorkingDirectory=/opt/api-ai/app ;;
        ExecStart) echo "ExecStart=$(cat "$W/exec-gut")" ;;
        Environment) echo "Environment=HOME=/var/lib/api-ai PATH=/opt/api-ai/app/venv/bin:/usr/bin:/bin" ;;
        EnvironmentFiles) echo "EnvironmentFiles=/etc/api-ai/secrets.env (ignore_errors=no)"
                          echo "EnvironmentFiles=/etc/api-ai/api-ai.env (ignore_errors=no)" ;;
      esac
    done ;;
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
    (q / "requirements.lock").write_text(LOCK)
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
    (w / "exec-gut").write_text(EXEC_GUT + "\n")
    # Die umgezogene .env (Cloud-Operator, root 600); ihr Inhalt spielt keine Rolle, gelesen wird sie nie.
    (w / "etc/api-ai").mkdir(parents=True)
    (w / "etc/api-ai/api-ai.env").write_text("X=1\n")
    (w / "etc/api-ai/api-ai.env").chmod(0o600)
    # Die Nachbarn in /opt/api-ai (Radio-Werkzeuge #4054, Rueckweg des ersten Laufs) gibt es am Kern schon.
    for d in ("fassung-venv/bin", "ton-venv/bin", "dfn-modell", "vorher"):
        (w / "opt/api-ai" / d).mkdir(parents=True)
    (w / "opt/api-ai/ton-venv/bin/python").write_text("ton")
    return w


def _vorstand(w: Path):
    """Ein laufender Stand in /opt/api-ai/app: Code, BUILD_COMMIT und ein eigenes venv mit Marke."""
    app = w / "opt/api-ai/app"
    (app / "venv/lib").mkdir(parents=True)
    (app / "main.py").write_text("ALT = True\n")
    (app / "nur_alt.py").write_text("WEG = True\n")
    (app / "requirements.lock").write_text(LOCK)
    (app / "BUILD_COMMIT").write_text(ALTER_COMMIT + "\n")
    (app / "venv/lib/marke").write_text("alt\n")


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
    return {str(x.relative_to(p)): (x.read_bytes() if x.is_file() and not x.is_symlink() else str(x.readlink())
                                    if x.is_symlink() else None) for x in sorted(p.rglob("*"))}


def _schreibt(aufrufe) -> list[str]:
    return [a for a in aufrufe if a.startswith(("setfacl", "chown", "runuser", "python ", "systemctl restart"))]


@linux
def test_liefert_allowlist_mit_eigenem_venv_und_commit(quelle, wurzel):
    _vorstand(wurzel)
    r = _lauf(quelle, wurzel)
    assert r.returncode == 0, r.stderr
    ziel = wurzel / "opt/api-ai"
    app = ziel / "app"
    commit = _git(quelle, "rev-parse", "HEAD")
    assert (app / "main.py").read_text() == "NEU = True\n"
    assert (app / "BUILD_COMMIT").read_text().strip() == commit
    for p in ("ai/data/codex_text_anweisung.md", "static/realtime-test/index.html", "tools/radio_ton.py",
              "requirements.txt", "requirements.lock"):
        assert (app / p).is_file(), p
        assert _modus(app / p) == 0o644, p
    for d in (ziel, app, app / "ai", app / "tools"):
        assert _modus(d) == 0o755, d
    for name in (".git", ".github", "tests", "deploy", ".devops", "docs", "scripts", "devops", ".env.example",
                 "README.md", "nur_alt.py"):
        assert not (app / name).exists(), name
    # Eigenes venv je Release: neu gebaut, das alte liegt unveraendert im Vorstand.
    assert (app / "venv/lib/marke").read_text() == "neu\n"
    assert (ziel / "app.prev/venv/lib/marke").read_text() == "alt\n"
    assert (ziel / "app.prev/main.py").read_text() == "ALT = True\n"
    assert not list(ziel.glob(".app-*")), "kein halber Ordner bleibt liegen"
    assert (ziel / "ton-venv/bin/python").read_text() == "ton"
    assert all((ziel / d).is_dir() for d in ("fassung-venv", "dfn-modell", "vorher"))
    assert not (wurzel / "var/www").exists()
    aufrufe = _aufrufe(wurzel)
    pip = [a for a in aufrufe if a.startswith("python -m pip")]
    assert len(pip) == 1, pip
    for schalter in ("--no-deps", "--only-binary :all:", "--require-hashes", "--no-cache-dir"):
        assert schalter in pip[0], schalter
    assert pip[0].endswith(f"-r {quelle}/requirements.lock")
    assert any(a.startswith("runuser -u apiai -- env -i ") and "/venv/bin/python -m pip install" in a for a in aufrufe)
    i_pip = aufrufe.index(pip[0])
    assert any(a.startswith("chown -R root:root ") and a.endswith("/venv") for a in aufrufe[i_pip:]), \
        "venv geht nach pip an root"
    assert aufrufe.index("systemctl restart api-ai") > i_pip, "pip vor dem Tausch"


@linux
def test_erster_lauf_ohne_vorstand_endet_rot_mit_dem_weg_zurueck(quelle, wurzel):
    commit = _git(quelle, "rev-parse", "HEAD")
    (wurzel / f"rot-{commit}").touch()
    r = _lauf(quelle, wurzel)
    assert r.returncode == 1
    assert "kein Vorstand" in r.stderr and "/opt/api-ai/vorher" in r.stderr
    assert [a for a in _aufrufe(wurzel) if a.startswith("systemctl restart")] == ["systemctl restart api-ai"]


@linux
def test_rotes_pip_tauscht_nichts(quelle, wurzel):
    _vorstand(wurzel)
    (wurzel / "pip-rot").touch()
    vorher = _baum(wurzel / "opt/api-ai/app")
    r = _lauf(quelle, wurzel)
    assert r.returncode == 1
    ziel = wurzel / "opt/api-ai"
    assert _baum(ziel / "app") == vorher
    assert not (ziel / "app.prev").exists() and not list(ziel.glob(".app-*"))
    assert not any(a.startswith("systemctl restart") for a in _aufrufe(wurzel))


@linux
def test_venv_mit_verweis_hinaus_tauscht_nichts(quelle, wurzel):
    _vorstand(wurzel)
    (wurzel / "venv-boese").touch()
    vorher = _baum(wurzel / "opt/api-ai/app")
    r = _lauf(quelle, wurzel)
    assert r.returncode == 1
    assert "Verweis aus dem venv hinaus" in r.stderr
    assert _baum(wurzel / "opt/api-ai/app") == vorher
    assert not list((wurzel / "opt/api-ai").glob(".app-*"))
    assert not any(a.startswith("systemctl restart") for a in _aufrufe(wurzel))


@linux
def test_rotes_health_holt_den_vorstand_mit_seinem_venv(quelle, wurzel):
    _vorstand(wurzel)
    commit = _git(quelle, "rev-parse", "HEAD")
    (wurzel / f"rot-{commit}").touch()
    r = _lauf(quelle, wurzel)
    assert r.returncode == 1
    ziel = wurzel / "opt/api-ai"
    app = ziel / "app"
    assert (app / "main.py").read_text() == "ALT = True\n" and (app / "nur_alt.py").exists()
    assert (app / "venv/lib/marke").read_text() == "alt\n", "exakter Paketbestand des Vorstands"
    assert (app / "BUILD_COMMIT").read_text().strip() == ALTER_COMMIT
    assert (ziel / "app.failed/BUILD_COMMIT").read_text().strip() == commit
    assert (ziel / "app.failed/venv/lib/marke").read_text() == "neu\n"
    aufrufe = _aufrufe(wurzel)
    assert len([a for a in aufrufe if a.startswith("python -m pip")]) == 1, "der Rueckweg braucht kein pip"
    assert [a for a in aufrufe if a.startswith("systemctl restart")] == ["systemctl restart api-ai"] * 2
    assert "Vorstand gesund: " + ALTER_COMMIT in r.stderr


@linux
@pytest.mark.parametrize("belegung", ["agy", "codex-dienst", "codex-alex", "narrate"])
def test_belegt_bleibt_der_laufende_stand_unveraendert(quelle, wurzel, belegung):
    _vorstand(wurzel)
    if belegung == "narrate":
        (wurzel / "var/lib/api-ai/narrate_jobs/j1.json").write_text('{"id": "j1", "state": "running"}')
    else:
        zeile = {"agy": "/bin/bash /usr/local/libexec/api-ai/agy-als-dienst --print hallo",
                 "codex-dienst": "sudo -n -u apiai-codex /usr/local/libexec/api-ai/codex-als-dienst k1 text exec",
                 "codex-alex": "/bin/bash /usr/local/libexec/api-ai/codex-als-alex text exec --json"}[belegung]
        (wurzel / "ps.txt").write_text(zeile + "\n")
    vorher = _baum(wurzel / "opt/api-ai/app")
    r = _lauf(quelle, wurzel, ruhe="1")
    assert r.returncode == 1, r.stderr
    assert "belegt" in r.stderr
    ziel = wurzel / "opt/api-ai"
    assert _baum(ziel / "app") == vorher, "Code und venv des laufenden Stands unveraendert"
    assert not (ziel / "app.prev").exists() and not list(ziel.glob(".app-*"))
    assert not any(a.startswith("systemctl restart") for a in _aufrufe(wurzel))


@linux
def test_ruhe_zaehlt_nur_echte_wrapper_und_laufende_jobs(quelle, wurzel):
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


ALT_EXEC = ("{ path=/var/www/api-ai.arkturian.com/venv/bin/python ; argv[]=/var/www/api-ai.arkturian.com/venv/bin/python "
            "-m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 2 ; ignore_errors=no }")


@linux
@pytest.mark.parametrize("feld,wert,grund", [
    ("User", "root", "nicht als apiai"),
    ("LoadState", "not-found", "nicht geladen"),
    ("WorkingDirectory", "/var/www/api-ai.arkturian.com", "Drop-ins"),
    # Arbeitsordner schon umgestellt, Interpreter noch der alte (ReviewCodex 21941/1).
    ("ExecStart", ALT_EXEC, "ExecStart der Unit startet"),
    # Nur das Programm (path) weicht ab, die Argumente stimmen (ReviewCodex 21982).
    ("ExecStart", EXEC_GUT.replace("path=/opt/api-ai/app/venv/bin/python", "path=/usr/bin/false"),
     "startet '/usr/bin/false'"),
    ("ExecStart", EXEC_GUT.replace("--workers 2", "--workers 2 --reload"), "hat die Argumente"),
    ("ExecStart", EXEC_GUT + "\n" + EXEC_GUT, "genau ein ExecStart"),
    ("User", "apiai\napiai", "mehrfach"),
    ("Environment", "PATH=/var/www/api-ai.arkturian.com/venv/bin:/usr/bin HOME=/var/lib/api-ai", "in Environment"),
    ("EnvironmentFiles", "/etc/api-ai/secrets.env (ignore_errors=no)\n/etc/api-ai/api-ai.env (ignore_errors=no)\n"
     "/var/www/api-ai.arkturian.com/.env (ignore_errors=no)", "in EnvironmentFiles"),
    # Die umgezogene .env muss geladen werden, und zwar nicht als „darf fehlen“ (ReviewCodex 22052).
    ("EnvironmentFiles", "/etc/api-ai/secrets.env (ignore_errors=no)", "laedt /etc/api-ai/api-ai.env nicht"),
    ("EnvironmentFiles", "/etc/api-ai/secrets.env (ignore_errors=no)\n/etc/api-ai/api-ai.env (ignore_errors=yes)",
     "laedt /etc/api-ai/api-ai.env nicht"),
])
def test_unit_nicht_vollstaendig_umgestellt_aendert_nichts(quelle, wurzel, feld, wert, grund):
    _vorstand(wurzel)
    (wurzel / f"unit-{feld}").write_text(wert + "\n")
    vorher = _baum(wurzel / "opt")
    r = _lauf(quelle, wurzel)
    assert r.returncode == 2, r.stderr
    assert grund in r.stderr
    assert _baum(wurzel / "opt") == vorher
    assert not _schreibt(_aufrufe(wurzel)), "die Vorabpruefung schreibt nichts"


@linux
@pytest.mark.parametrize("fehler", ["systemctl-show-rot", "unit-ExecStart-fehlt", "unit-User-fehlt",
                                    "unit-LoadState-fehlt", "unit-WorkingDirectory-fehlt",
                                    "unit-Environment-fehlt", "unit-EnvironmentFiles-fehlt"])
def test_unit_abfrage_unvollstaendig_aendert_nichts(quelle, wurzel, fehler):
    """ReviewCodex 21982: Eine gescheiterte oder unvollstaendige Abfrage ist kein „kein alter Pfad“."""
    _vorstand(wurzel)
    (wurzel / fehler).touch()
    vorher = _baum(wurzel / "opt")
    r = _lauf(quelle, wurzel)
    assert r.returncode == 2, r.stderr
    assert "nicht lesbar" in r.stderr or "fehlt in der Abfrage" in r.stderr
    assert _baum(wurzel / "opt") == vorher
    assert not _schreibt(_aufrufe(wurzel))


@linux
@pytest.mark.parametrize("fehler", ["fehlt", "verweis", "schreibbar", "unlesbar", "fuer_alle_lesbar",
                                    "fremde_gruppe_lesbar", "modus_0700", "modus_0400", "acl_leser"])
def test_pflichtdatei_der_unit_muss_wirklich_da_sein(quelle, wurzel, tmp_path, fehler):
    """ReviewCodex 22060: Eintrag richtig, Datei fehlt → systemd scheitert erst beim Start, auch im Rueckweg. Darum
    vorab Exit 2, ohne Tausch und ohne Neustart."""
    _vorstand(wurzel)
    env = wurzel / "etc/api-ai/api-ai.env"
    if fehler == "fehlt":
        env.unlink()
    elif fehler == "verweis":
        env.unlink()
        (tmp_path / "irgendwo.env").write_text("X=1\n")
        env.symlink_to(tmp_path / "irgendwo.env")
    elif fehler == "schreibbar":
        env.chmod(0o622)
    elif fehler == "fuer_alle_lesbar":          # ReviewCodex 22064
        env.chmod(0o644)
    elif fehler == "fremde_gruppe_lesbar":      # Gruppe des Testnutzers ist nicht apiai
        env.chmod(0o640)
    elif fehler == "modus_0700":                # ReviewCodex 22091: nur 0600 oder 0640 sind Vertrag
        env.chmod(0o700)
    elif fehler == "modus_0400":
        env.chmod(0o400)
    elif fehler == "acl_leser":                 # 0600 plus ACL-Leser; die Gruppenstelle zeigt dann nur die Maske
        subprocess.run(["/usr/bin/setfacl", "-m", "u:nobody:r", str(env)], check=True)
        env.chmod(0o600)                        # Modus wieder im Vertrag: nur die ACL-Pruefung darf greifen
    else:
        env.chmod(0o000)
    vorher = _baum(wurzel / "opt")
    r = _lauf(quelle, wurzel)
    env.chmod(0o600) if env.exists() and not env.is_symlink() else None
    assert r.returncode == 2, r.stderr
    assert "/etc/api-ai/api-ai.env" in r.stderr
    if fehler == "acl_leser":
        assert "ACL" in r.stderr, r.stderr
    assert _baum(wurzel / "opt") == vorher
    assert not _schreibt(_aufrufe(wurzel)), "kein Tausch, kein Neustart"


@linux
def test_ohne_dienstnutzer_aendert_nichts(quelle, wurzel):
    _vorstand(wurzel)
    (wurzel / "nutzer-apiai").unlink()
    vorher = _baum(wurzel / "opt")
    r = _lauf(quelle, wurzel)
    assert r.returncode == 2 and "apiai fehlt" in r.stderr
    assert _baum(wurzel / "opt") == vorher
    assert not _schreibt(_aufrufe(wurzel))


@linux
@pytest.mark.parametrize("fehler", ["verweis", "schreibbar", "lock_fehlt", "lock_ohne_hash"])
def test_unsichere_oder_unvollstaendige_quelle_aendert_nichts(quelle, wurzel, fehler):
    _vorstand(wurzel)
    if fehler == "verweis":
        (quelle / "ai" / "boese.py").symlink_to("/etc/passwd")
    elif fehler == "schreibbar":
        (quelle / "main.py").chmod(0o666)
    elif fehler == "lock_fehlt":
        (quelle / "requirements.lock").unlink()
    else:
        (quelle / "requirements.lock").chmod(0o600)
        (quelle / "requirements.lock").write_text("fastapi==0.104.1\n")
    vorher = _baum(wurzel / "opt")
    r = _lauf(quelle, wurzel)
    assert r.returncode == 2, r.stderr
    assert _baum(wurzel / "opt") == vorher
    assert not _schreibt(_aufrufe(wurzel))


@linux
def test_vorstand_als_verweis_abgelehnt_bevor_etwas_geschrieben_wird(quelle, wurzel, tmp_path):
    """ReviewCodex 21941/2: Auch ein unsicherer Kindpfad faellt vor setfacl und chmod auf."""
    _vorstand(wurzel)
    fremd = tmp_path / "fremd"
    fremd.mkdir()
    (wurzel / "opt/api-ai/app.prev").symlink_to(fremd)
    vorher = _baum(wurzel / "opt")
    r = _lauf(quelle, wurzel)
    assert r.returncode == 2 and "Verweis" in r.stderr
    assert _baum(wurzel / "opt") == vorher
    assert not _schreibt(_aufrufe(wurzel))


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
    assert not _schreibt(_aufrufe(wurzel))


@linux
def test_schreibbarer_ordner_ueber_dem_ziel_abgelehnt(quelle, wurzel):
    _vorstand(wurzel)
    (wurzel / "opt").chmod(0o775)
    vorher = _baum(wurzel / "opt")
    r = _lauf(quelle, wurzel)
    (wurzel / "opt").chmod(0o755)
    assert r.returncode == 2 and "nicht sicher" in r.stderr
    assert _baum(wurzel / "opt") == vorher
    assert not _schreibt(_aufrufe(wurzel))


# ---- Vertrag am Repo ----------------------------------------------------------------------------------------------

def _namen(zeilen):
    for z in zeilen:
        z = z.split("#", 1)[0].strip()
        if not z or z.startswith("-"):
            continue
        name = re.match(r"[A-Za-z0-9_.\-]+", z).group(0)
        marker = z.split(";", 1)[1].strip() if ";" in z else ""
        yield name.lower().replace("_", "-"), marker


def _lock():
    """requirements.lock als {name: (version, [hashes])}; Fortsetzungszeilen mit Backslash zusammengefuegt."""
    text = re.sub(r"\\\n\s*", " ", (REPO / "requirements.lock").read_text())
    lock = {}
    for z in text.splitlines():
        z = z.split("#", 1)[0].strip()
        if not z:
            continue
        kopf, *rest = z.split()
        name, _, version = kopf.partition("==")
        assert version, f"nicht gepinnt: {z}"
        lock[name.lower().replace("_", "-")] = (version, [r.split(":", 1)[1] for r in rest
                                                           if r.startswith("--hash=sha256:")])
    return lock


def test_lock_pinnt_jedes_paket_aus_requirements_txt_mit_pruefsumme():
    lock = _lock()
    ohne = [n for n, (_, h) in lock.items() if not h or any(not re.fullmatch(r"[0-9a-f]{64}", x) for x in h)]
    assert not ohne, f"ohne gueltige sha256: {ohne}"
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
def test_wrapper_geben_die_anweisung_nur_am_neuen_ort_frei(wrapper):
    """Die Anweisung liegt nach dem Umzug unter /opt/api-ai/app; der Code leitet den Pfad aus seinem Ort ab. Den Pfad
    im Runner-Baum gibt kein Wrapper mehr frei (ReviewCodex 21941/1). codex-als-dienst kennt seit #6832 auch den
    root-eigenen Ort der Kundeninstanzen, sonst nichts (tests/test_6832_dienstbenutzer.py)."""
    from ai.routes import text_ai_routes
    rel = Path(text_ai_routes.CODEX_TEXT_ANWEISUNG).relative_to(REPO)
    text = (REPO / "deploy" / "apiai" / wrapper).read_text()
    orte = re.findall(r"model_instructions_file=([^|)\s]+)", text)
    kunde = [f"/opt/agentos/api-ai/{rel}"] if wrapper == "codex-als-dienst" else []
    assert orte == [f"/opt/api-ai/app/{rel}", *kunde]
    assert "/var/www/api-ai.arkturian.com" not in text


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


def test_lock_kombination_laeuft(tmp_path):
    """#5518 bis zur Bereinigung: fastapi 0.104.1 mit anyio 4.13.0 (pip check rot) ist im Betrieb belegt. Laeuft der
    Test in einem Interpreter mit genau den Lock-Versionen, startet er die App wie die Unit (`python -m uvicorn
    main:app`, echter Prozess, freier Port) und fragt ueber HTTP ab, auch einen async-Pfad. Der TestClient taugt dafuer
    nicht: starlette 0.27 passt nicht zu httpx 0.28. In einem anderen venv sagt der Test das, statt still gruen zu
    sein; die Test-Umgebung hat heute andere Versionen als der Kern (#5518)."""
    import socket
    import time
    import urllib.error
    import urllib.request
    from importlib.metadata import version, PackageNotFoundError
    lock = _lock()
    abweichend = {}
    for n in ("fastapi", "starlette", "anyio", "uvicorn", "pydantic", "pydantic-core", "httpx"):
        try:
            ist = version(n)
        except PackageNotFoundError:
            ist = None
        if ist != lock[n][0]:
            abweichend[n] = (ist, lock[n][0])
    if abweichend:
        pytest.skip(f"Interpreter hat nicht die Lock-Versionen: {abweichend}")
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp_path), "LANG": "C.UTF-8",
           "API_STATE_DIR": str(tmp_path), "COST_TRACKER_DATA_DIR": str(tmp_path)}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", str(port)],
                            cwd=REPO, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)

    def holen(pfad):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{pfad}", timeout=5) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    try:
        ende = time.monotonic() + 60
        while True:
            assert proc.poll() is None, proc.stderr.read()[-2000:]
            try:
                status, text = holen("/health")
                break
            except OSError:
                assert time.monotonic() < ende, "uvicorn nicht erreichbar"
                time.sleep(0.5)   # Warten auf den Start, kein Wiederholen eines Fehlers
        assert status == 200 and '"healthy"' in text, text[:300]
        status, text = holen("/ai/tts/sprechen/stand")   # async-Route ueber anyio
        assert status in (200, 401, 403), text[:300]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
