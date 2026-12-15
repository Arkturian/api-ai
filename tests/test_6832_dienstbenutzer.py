"""#6832: api-ai auf einer Kundeninstanz vom root-Benutzer auf `apiai` umstellen, mit Rueckweg.

Laeuft ohne root: Der Baum liegt unter tmp_path, systemctl, npm, runuser und visudo sind Attrappen, Besitzwechsel
werden in `box.besitz` vermerkt. Den Lauf mit echten Benutzern und echtem sudo beschreibt docs/INSTANZ.md.
"""
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dienstbenutzer", REPO / "deploy/apiai/dienstbenutzer.py")
db = importlib.util.module_from_spec(spec)
import sys  # noqa: E402
sys.modules["dienstbenutzer"] = db
spec.loader.exec_module(db)

IDS = {"root": 0, "apiai": 901, "apiai-cli": 902, "apiai-codex": 903, "apiai-agy": 904}
UNIT = "agentos-api-ai"


@pytest.fixture
def box(tmp_path, monkeypatch):
    w = tmp_path / "box"
    b = SimpleNamespace(w=w, rufe=[], besitz={}, benutzer={"root": "/root"}, gruppen={"root"}, gesund=True,
                        aktiv=True, user="", verboten=set(), rot_nach_start=False, stopp_rot=False)

    def lege(pfad, inhalt="", rechte=0o600):
        p = w / pfad.lstrip("/")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(inhalt)
        p.chmod(rechte)
        return p

    def proc(pid, befehl, umgebung, gruppe):
        lege(f"/proc/{pid}/cmdline", befehl.replace(" ", "\0"), 0o644)
        lege(f"/proc/{pid}/environ", "\0".join(f"{k}={v}" for k, v in umgebung.items()), 0o644)
        lege(f"/proc/{pid}/cgroup", f"0::/system.slice/{gruppe}", 0o644)

    def lauf(befehl, **k):
        b.rufe.append(befehl)
        aus, rc = "", 0
        if befehl[:2] == ["systemctl", "show"]:
            aus = {"LoadState": "loaded", "ActiveState": "active" if b.aktiv else "inactive", "MainPID": "100",
                   "User": "apiai" if (w / f"etc/systemd/system/{UNIT}.service.d/zzz-apiai.conf").exists() else b.user,
                   }[befehl[4]]
        elif befehl[:2] == ["systemctl", "stop"]:
            rc = 1 if b.stopp_rot else 0
            b.gesund = False
        elif befehl[:2] == ["systemctl", "start"]:
            b.gesund = not (b.rot_nach_start and (w / f"etc/systemd/system/{UNIT}.service.d/zzz-apiai.conf").exists())
        elif befehl[:3] == ["npm", "root", "-g"]:
            aus = "/usr/lib/node_modules"
        elif befehl[:2] == ["npm", "install"]:
            ziel = Path(befehl[befehl.index("--prefix") + 1]) / "lib/node_modules/@openai/codex"
            ziel.mkdir(parents=True)
            (ziel / "package.json").write_text(json.dumps({"version": befehl[-1].rsplit("@", 1)[1]}))
        elif befehl[0] == "groupadd":
            b.gruppen.add(befehl[-1])
        elif befehl[0] == "useradd":
            b.benutzer[befehl[-1]] = befehl[befehl.index("--home-dir") + 1]
            b.gruppen.add(befehl[-1])
        elif befehl[0] == "runuser":
            rc = 1 if befehl[-1] in b.verboten else 0
        return subprocess.CompletedProcess(befehl, rc, aus, "")

    def getpwnam(name):
        if name not in b.benutzer:
            raise KeyError(name)
        return SimpleNamespace(pw_uid=IDS[name], pw_dir=b.benutzer[name])

    def getgrnam(name):
        if name not in b.gruppen:
            raise KeyError(name)
        return SimpleNamespace(gr_gid=IDS[name])
    monkeypatch.setattr(db, "pwd", SimpleNamespace(getpwnam=getpwnam))
    monkeypatch.setattr(db, "grp", SimpleNamespace(getgrnam=getgrnam))
    monkeypatch.setattr(db.shutil, "which", lambda n: f"/usr/bin/{n}")
    lege("/usr/bin/node")
    lege("/usr/lib/node_modules/@openai/codex/package.json", json.dumps({"version": "0.177.4"}))
    lege("/opt/agentos/api-ai/.env", "API_ACCESS_KEY=geheim-wert")
    lege("/var/lib/api-ai/verbrauch/zaehler.json", '{"anfragen": 7}', 0o640)
    lege("/root/.codex/auth.json", "anmeldung-haupt")
    text = w / "root/.codex-text"
    text.mkdir(parents=True)
    (text / "auth.json").symlink_to(w / "root/.codex/auth.json")
    b.umgebung = {"API_STATE_DIR": "/var/lib/api-ai", "API_ACCESS_KEY": "geheim-wert", "HOME": "/root"}
    b.dienst = lambda: proc(100, "/opt/agentos/api-ai/venv/bin/python -m uvicorn main:app", b.umgebung,
                            f"{UNIT}.service")
    b.dienst()
    b.lege, b.proc = lege, proc
    b.d = db.Dienstbenutzer(unit=UNIT, wurzel=w, lauf=lauf, health=lambda port: b.gesund,
                            besitz=lambda p, u, g: b.besitz.__setitem__(str(Path(p).relative_to(w)), (u, g)),
                            warten=lambda s: None)
    return b


@pytest.fixture
def bereit(box, monkeypatch):
    box.d.einrichten()
    monkeypatch.setattr(box.d, "pruefen", lambda: [(True, "alles", "")])
    return box


def baum(w):
    return {str(p.relative_to(w)): (p.read_bytes() if p.is_file() else None) for p in sorted(w.rglob("*"))}


def rechte(p):
    return oct(p.stat().st_mode & 0o7777)


# --- einrichten ---------------------------------------------------------------

def test_einrichten_laesst_den_dienst_in_ruhe(box):
    box.d.einrichten()
    assert not [r for r in box.rufe if r[0] == "systemctl"]
    assert not box.d.dropin.exists() and (box.w / "root/.codex/auth.json").read_text() == "anmeldung-haupt"
    assert "var/lib/api-ai" not in box.besitz
    assert set(box.benutzer) == {"root", "apiai", "apiai-codex"}          # ohne agy kein agy-Benutzer
    home = box.w / "var/lib/api-ai-codex/konten/haupt"
    assert rechte(home) == "0o710" and box.besitz["var/lib/api-ai-codex/konten/haupt"] == (903, 902)
    assert rechte(box.w / "var/lib/api-ai-cli") == "0o2770"
    s = box.d.sudoers.read_text()
    assert "(apiai-codex)" in s and "apiai-agy" not in "".join(z for z in s.splitlines() if not z.startswith("#"))
    assert rechte(box.d.sudoers) == "0o440" and not (box.d.sicherung.parent / "sudoers.probe").exists()


def test_programmordner_sind_auch_unter_umask_077_betretbar(box):
    """main() setzt umask 077. Im Container-Lauf fand sudo den Wrapper nicht, weil /usr/local/libexec 0700 war."""
    alt = os.umask(0o077)
    try:
        box.d.einrichten()
    finally:
        os.umask(alt)
    for p in ("usr/local/libexec", "usr/local/libexec/api-ai", "usr/local/lib/api-ai"):
        assert rechte(box.w / p) == "0o755", p
    assert rechte(box.d.sicherung.parent) == "0o700"


def test_einrichten_ist_wiederholbar(box):
    box.d.einrichten()
    vorher, box.rufe = baum(box.w), []
    box.d.einrichten()
    assert baum(box.w) == vorher
    assert not [r for r in box.rufe if r[0] in ("useradd", "groupadd") or r[:2] == ["npm", "install"]]


def test_kaputte_sudoers_kommt_nie_nach_sudoers_d(box, monkeypatch):
    echt = box.d.lauf
    box.d.lauf = lambda b, **k: subprocess.CompletedProcess(b, 1, "", "kaputt") if b[0] == "visudo" else echt(b, **k)
    with pytest.raises(db.Gescheitert):
        box.d.einrichten()
    assert not box.d.sudoers.exists()


def test_fremdes_home_wird_abgelehnt(box):
    box.benutzer["apiai"] = "/home/apiai"
    with pytest.raises(db.Abgelehnt, match="Home"):
        box.d.einrichten()
    assert not [r for r in box.rufe if r[0] in ("groupadd", "useradd", "usermod")]


# --- umschalten und zurueck ------------------------------------------------------

def test_umschalten_verschiebt_die_anmeldung_und_kopiert_nie(bereit):
    b = bereit
    b.d.umschalten("verschieben")
    ziel = b.w / "var/lib/api-ai-codex/konten/haupt/auth.json"
    assert ziel.read_text() == "anmeldung-haupt" and rechte(ziel) == "0o600"
    assert not (b.w / "root/.codex/auth.json").exists()
    assert [p for p in b.w.rglob("auth.json") if p.is_file()] == [ziel]
    assert b.besitz["var/lib/api-ai/verbrauch/zaehler.json"] == (901, 901)
    assert (b.w / "var/lib/api-ai/verbrauch/zaehler.json").read_text() == '{"anfragen": 7}'
    t = b.d.dropin.read_text()
    assert "User=apiai\n" in t and "API_AI_CODEX_KONTEN=haupt\n" in t and "ProtectSystem=strict\n" in t
    assert "geheim-wert" not in t + b.d.sicherung.read_text()


def test_die_neuere_anmeldung_gilt(bereit):
    """codex hat beim Erneuern den Verweis im Text-Home durch eine Datei ersetzt: Die alte ist verbraucht."""
    text = bereit.w / "root/.codex-text/auth.json"
    text.unlink()
    text.write_text("anmeldung-erneuert")
    os.utime(bereit.w / "root/.codex/auth.json", (1, 1))
    bereit.d.umschalten("verschieben")
    assert (bereit.w / "var/lib/api-ai-codex/konten/haupt/auth.json").read_text() == "anmeldung-erneuert"


def test_neu_laesst_die_alte_anmeldung_liegen(bereit):
    bereit.d.umschalten("neu")
    assert (bereit.w / "root/.codex/auth.json").read_text() == "anmeldung-haupt"
    assert not (bereit.w / "var/lib/api-ai-codex/konten/haupt/auth.json").exists()
    bereit.d.zurueck()
    assert (bereit.w / "root/.codex/auth.json").read_text() == "anmeldung-haupt"


def test_zurueck_stellt_alles_her_mit_der_neuesten_anmeldung(bereit):
    b = bereit
    uid, gid = os.getuid(), os.getgid()
    b.d.umschalten("verschieben")
    (b.w / "var/lib/api-ai-codex/konten/haupt/auth.json").write_text("inzwischen-erneuert")
    b.lege("/var/lib/api-ai/neu.json", "x")
    b.besitz.clear()
    b.d.zurueck()
    assert (b.w / "root/.codex/auth.json").read_text() == "inzwischen-erneuert"
    assert not (b.w / "var/lib/api-ai-codex/konten/haupt/auth.json").exists()
    assert not b.d.dropin.exists() and not b.d.sicherung.exists() and b.gesund
    assert b.besitz["var/lib/api-ai/verbrauch/zaehler.json"] == (uid, gid)
    assert b.besitz["var/lib/api-ai/neu.json"] == (uid, gid)
    assert rechte(b.w / "var/lib/api-ai/verbrauch/zaehler.json") == "0o640"
    b.d.umschalten("verschieben")                                # und wieder vor


@pytest.mark.parametrize("art", ["health", "pruefung", "stopp"])
def test_scheitert_ein_schritt_geht_es_zurueck(bereit, monkeypatch, art):
    b = bereit
    if art == "health":
        b.rot_nach_start = True
    elif art == "pruefung":
        monkeypatch.setattr(b.d, "pruefen", lambda: [(False, "prozesse", "root")])
    else:
        echt, einmal = b.d.lauf, []

        def lauf(befehl, **k):
            if befehl[:2] == ["systemctl", "stop"] and not einmal:
                einmal.append(1)
                return subprocess.CompletedProcess(befehl, 1, "", "haengt")
            return echt(befehl, **k)
        b.d.lauf = lauf
    with pytest.raises(db.Gescheitert, match="Zurueckgerollt"):
        b.d.umschalten("verschieben")
    assert (b.w / "root/.codex/auth.json").read_text() == "anmeldung-haupt"
    assert not b.d.dropin.exists() and not b.d.sicherung.exists() and b.gesund


def test_auch_der_rueckweg_rot_behaelt_die_sicherung(bereit, monkeypatch):
    monkeypatch.setattr(bereit.d, "health", lambda port: False if bereit.d.sicherung.exists() else True)
    with pytest.raises(db.Gescheitert):
        bereit.d.umschalten("verschieben")
    assert bereit.d.sicherung.exists()


def test_rueckweg_folgt_keinem_verweis(bereit):
    """Das Konto-Home gehoert apiai-codex: root darf dort nicht auf fremde Dateien umgelenkt werden."""
    b = bereit
    b.d.umschalten("verschieben")
    a = b.w / "var/lib/api-ai-codex/konten/haupt/auth.json"
    a.unlink()
    a.symlink_to(b.lege("/etc/shadow", "geheim"))
    with pytest.raises(db.Gescheitert):
        b.d.zurueck()
    assert not (b.w / "root/.codex/auth.json").exists()


# --- Vorpruefung: nichts geaendert -------------------------------------------------

def _pfad_unlesbar(b):
    b.lege("/etc/api-ai/ausweis.env", "geheim")
    b.umgebung["DIENST_AUSWEIS_DATEI"] = "/etc/api-ai/ausweis.env"
    b.verboten.add("/etc/api-ai/ausweis.env")
    b.dienst()


def _zustand_anderswo(b):
    b.umgebung["VERBRAUCH_DIR"] = "/srv/verbrauch"
    b.dienst()


def _agy(b):
    b.umgebung["AGY_RUN_AS_USER"] = "apiai-agy"
    b.dienst()


GRUENDE = {
    "fremder codex mit derselben Anmeldung": (
        lambda b: b.proc(200, "node /usr/lib/node_modules/@openai/codex/bin/codex.js", {"HOME": "/root"}, "tmux"),
        "dieselbe Anmeldung"),
    "Aufruf laeuft": (lambda b: b.proc(201, "codex exec --json -", {"HOME": "/root"}, f"{UNIT}.service"),
                      "arbeitet gerade"),
    "Dienst nicht gesund": (lambda b: setattr(b, "gesund", False), "Health"),
    "Dienst steht": (lambda b: setattr(b, "aktiv", False), "laeuft nicht"),
    "schon ein Benutzer": (lambda b: setattr(b, "user", "agentos"), "schon als agentos"),
    "keine Anmeldung": (lambda b: (b.w / "root/.codex/auth.json").unlink(), "keine Anmeldung"),
    "Datei fuer apiai unlesbar": (_pfad_unlesbar, "DIENST_AUSWEIS_DATEI"),
    "Zustand anderswo": (_zustand_anderswo, "VERBRAUCH_DIR"),
    "agy ohne --agy": (_agy, "--agy"),
    "Claude unter root": (lambda b: b.lege("/root/.claude/.credentials.json", "x"), "Claude-Anmeldung"),
    "nicht eingerichtet": (lambda b: shutil.rmtree(b.d.wrapper), "einrichten"),
}


@pytest.mark.parametrize("name", list(GRUENDE))
def test_vorpruefung_lehnt_ab_und_aendert_nichts(bereit, name):
    b = bereit
    stoeren, grund = GRUENDE[name]
    stoeren(b)
    vorher, b.rufe, besitz = baum(b.w), [], dict(b.besitz)
    with pytest.raises(db.Abgelehnt, match=grund) as e:
        b.d.umschalten("verschieben")
    assert "geheim" not in str(e.value) and "/etc/api-ai" not in str(e.value) and "/srv" not in str(e.value)
    assert baum(b.w) == vorher and b.besitz == besitz
    assert not [r for r in b.rufe if r[:2] in (["systemctl", "stop"], ["systemctl", "start"])]


def test_fremder_codex_mit_eigener_anmeldung_stoert_nicht(bereit):
    bereit.proc(200, "codex", {"HOME": "/root", "CODEX_HOME": "/root/agent/.codex"}, "tmux")
    bereit.d.umschalten("verschieben")


def test_fremder_codex_stoert_bei_neu_nicht(bereit):
    bereit.proc(200, "codex", {"HOME": "/root"}, "tmux")
    bereit.d.umschalten("neu")


def test_zweimal_umschalten_wird_abgelehnt(bereit):
    bereit.d.umschalten("verschieben")
    with pytest.raises(db.Abgelehnt, match="schon umgeschaltet"):
        bereit.d.umschalten("verschieben")


def test_zurueck_ohne_umschalten_wird_abgelehnt(bereit):
    with pytest.raises(db.Abgelehnt):
        bereit.d.zurueck()


# --- Wrapper, Argumente --------------------------------------------------------------

def test_wrapper_erlaubt_beide_programmpfade_und_sonst_keinen():
    s = (REPO / "deploy/apiai/codex-als-dienst").read_text()
    for app in db.APP_PFADE:
        assert f"model_instructions_file={app}/ai/data/codex_text_anweisung.md" in s
    assert s.count("model_instructions_file=") == len(db.APP_PFADE)


@pytest.mark.parametrize("argv", [
    ["umschalten", "--unit", UNIT],
    ["pruefen", "--unit", "../x"],
    ["pruefen", "--unit", UNIT, "--konto", "../x"],
    ["pruefen", "--unit", UNIT, "--app", "/tmp/x"],
    ["umschalten", "--unit", UNIT, "--anmeldung", "verschieben", "--codex-home", "/root/../etc"],
    ["umschalten", "--unit", UNIT, "--anmeldung", "kopieren"],
])
def test_schlechte_argumente(argv):
    with pytest.raises(SystemExit) as e:
        db._argumente(argv)
    assert e.value.code == 2
