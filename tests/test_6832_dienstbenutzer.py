"""#6832: api-ai auf einer Kundeninstanz vom root-Benutzer auf `apiai` umstellen, mit Rueckweg.

Laeuft ohne root: Der Baum liegt unter tmp_path, systemctl, npm, runuser und visudo sind Attrappen, Besitzwechsel
stehen je Inode in `box.besitz`. Die Pruefpunkte laufen echt gegen diese Box. Den Lauf mit echten Benutzern und echtem
sudo macht tools/probe_6832.
"""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Deskriptoren und /proc wie auf der Kundenbox")

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dienstbenutzer", REPO / "deploy/apiai/dienstbenutzer.py")
db = importlib.util.module_from_spec(spec)
sys.modules["dienstbenutzer"] = db
spec.loader.exec_module(db)

UNIT = "agentos-api-ai"
KONTO = "var/lib/api-ai-codex/konten/haupt/auth.json"
HAUPT, TEXT = "root/.codex/auth.json", "root/.codex-text/auth.json"


class Box:
    """Eine Kundenbox im Ordner `w`."""
    IDS = {"root": 0, "apiai": 901, "apiai-cli": 902, "apiai-codex": 903, "apiai-agy": 904, "docker": 905,
           "fremd": 906}

    def __init__(self, w):
        self.w, self.rufe, self.besitz, self.befehle = w, [], {}, {}
        self.benutzer = {"root": ("/root", 0, 0)}
        self.gruppen = {"root": set(), "docker": set()}
        self.gesund = self.aktiv = True
        self.user, self.verboten = "", set()
        self.rot_nach_start = self.konto_wirkt_nicht = False
        self.env_datei = {"API_STATE_DIR": "/var/lib/api-ai", "API_ACCESS_KEY": "geheim-wert"}
        w.mkdir()

    # Dateien und Prozesse
    def lege(self, pfad, inhalt="", rechte=0o600):
        p = self.w / str(pfad).lstrip("/")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.unlink(missing_ok=True)
        p.write_text(inhalt)
        p.chmod(rechte)
        self.besitz.pop(p.stat().st_ino, None)
        return p

    def proc(self, pid, befehl, umgebung, gruppe, uid=0, gid=0, gruppen=()):
        self.lege(f"/proc/{pid}/cmdline", befehl.replace(" ", "\0"))
        self.lege(f"/proc/{pid}/environ", "\0".join(f"{k}={v}" for k, v in umgebung.items()))
        self.lege(f"/proc/{pid}/cgroup", f"0::/system.slice/{gruppe}")
        self.lege(f"/proc/{pid}/status", f"Uid:\t{uid}\t{uid}\t{uid}\t{uid}\nGid:\t{gid}\t{gid}\t{gid}\t{gid}\n"
                                         f"Groups:\t{' '.join(map(str, gruppen))}\n")

    def eigner(self, pfad):
        s = os.lstat(self.w / str(pfad).lstrip("/"))
        return (*self.besitz.get(s.st_ino, (0, 0)), s.st_mode & 0o7777)

    @property
    def umgestellt(self):
        return (self.w / f"etc/systemd/system/{UNIT}.service.d/zzz-apiai.conf").exists()

    def starten(self):
        """Wie systemd: erst Environment=, dann die EnvironmentFiles der Reihe nach; die letzte gewinnt."""
        umg, uid, gid, gruppen = {"HOME": "/root", **self.env_datei}, 0, 0, ()
        if self.umgestellt:
            t = (self.w / f"etc/systemd/system/{UNIT}.service.d/zzz-apiai.conf").read_text()
            umg.update(z[12:].split("=", 1) for z in t.splitlines() if z.startswith("Environment="))
            umg.update(self.env_datei)
            for z in t.splitlines():
                if z.startswith("EnvironmentFile="):
                    umg.update(x.split("=", 1) for x in (self.w / z[17:]).read_text().splitlines())
            uid, gid, gruppen = 901, 901, (901, 902)
        self.proc(100, "/opt/agentos/api-ai/venv/bin/python -m uvicorn main:app", umg, f"{UNIT}.service", uid, gid,
                  gruppen)
        self.dienst_umg = umg
        self.gesund = not (self.rot_nach_start and self.umgestellt)

    def health(self, port):
        if not self.gesund:
            return {}
        konto = self.dienst_umg.get("API_AI_CODEX_KONTEN") if not self.konto_wirkt_nicht else None
        return {"status": "healthy", "clis": {"codex": {"ok": True, "auth": {"konto_modus": bool(konto),
                                                                            "aktiv": konto}}}}

    def lauf(self, befehl, **k):
        self.rufe.append(befehl)
        aus, rc = "", 0
        if befehl[:2] == ["systemctl", "show"]:
            aus = {"LoadState": "loaded", "ActiveState": "active" if self.aktiv else "inactive", "MainPID": "100",
                   "User": "apiai" if self.umgestellt else self.user}[befehl[4]]
        elif befehl[:2] == ["systemctl", "stop"]:
            shutil.rmtree(self.w / "proc/100", ignore_errors=True)
            self.gesund = False
        elif befehl[:2] == ["systemctl", "start"]:
            self.starten()
        elif befehl[:3] == ["npm", "root", "-g"]:
            aus = "/usr/lib/node_modules"
        elif befehl[:2] == ["npm", "install"]:
            ziel = Path(befehl[befehl.index("--prefix") + 1]) / "lib/node_modules/@openai/codex"
            ziel.mkdir(parents=True)
            (ziel / "package.json").write_text(json.dumps({"version": befehl[-1].rsplit("@", 1)[1]}))
        elif befehl[0] == "groupadd":
            self.gruppen[befehl[-1]] = set()
        elif befehl[0] == "useradd":
            n = befehl[-1]
            self.benutzer[n] = (befehl[befehl.index("--home-dir") + 1], self.IDS[n], self.IDS[n])
            self.gruppen[n] = set()
        elif befehl[0] == "usermod":
            self.gruppen[befehl[2]].add(befehl[3])
        elif befehl[0] == "runuser" and "/bin/sh" in befehl:
            wer, pfad = befehl[2], befehl[-1]
            zu = {"/root", "/opt/agentos/api-ai/.env"} | self.verboten
            if wer != "apiai":
                zu |= {"/var/lib/api-ai", "/proc/100/environ"}
            aus = "gesperrt" if pfad in zu else "lesbar"
        return subprocess.CompletedProcess(befehl, rc, aus, "")


@pytest.fixture(autouse=True)
def ohne_fsync(monkeypatch):
    """Was ein Stromausfall auf der Platte anrichtet, prueft hier niemand. Echtes fsync macht die Laeufe ueber alle
    Zugriffe auf einem belasteten Rechner um ein Vielfaches langsamer. Gezaehlt und gestoert wird der Aufruf trotzdem."""
    monkeypatch.setattr(os, "fsync", lambda fd: None)


@pytest.fixture
def box(tmp_path, monkeypatch):
    return _box(tmp_path / "box", monkeypatch)


def _box(w, monkeypatch):
    b = Box(w)

    def fehlt(name):
        raise KeyError(name)
    konto = lambda n: SimpleNamespace(pw_name=n, pw_dir=b.benutzer[n][0], pw_uid=b.benutzer[n][1],      # noqa: E731
                                      pw_gid=b.benutzer[n][2])
    gruppe = lambda n: SimpleNamespace(gr_name=n, gr_gid=b.IDS[n], gr_mem=sorted(b.gruppen[n]))         # noqa: E731
    monkeypatch.setattr(db, "pwd", SimpleNamespace(
        getpwnam=lambda n: konto(n) if n in b.benutzer else fehlt(n), getpwall=lambda: [konto(n) for n in b.benutzer],
        getpwuid=lambda u: next((konto(n) for n in b.benutzer if b.benutzer[n][1] == u), None) or fehlt(u)))
    monkeypatch.setattr(db, "grp", SimpleNamespace(
        getgrnam=lambda n: gruppe(n) if n in b.gruppen else fehlt(n), getgrall=lambda: [gruppe(n) for n in b.gruppen],
        getgrgid=lambda g: next((gruppe(n) for n in b.gruppen if b.IDS[n] == g), None) or fehlt(g)))
    monkeypatch.setattr(db.shutil, "which", lambda n: f"/usr/bin/{n}")

    def besitz(ziel, uid, gid, dir_fd=None):
        s = os.fstat(ziel) if isinstance(ziel, int) else os.stat(ziel, dir_fd=dir_fd, follow_symlinks=False)
        b.besitz[s.st_ino] = (uid, gid)
    b.besitz_setzen = besitz
    b.lege("/usr/bin/node")
    b.lege("/usr/lib/node_modules/@openai/codex/package.json", json.dumps({"version": "0.177.4"}))
    b.lege("/opt/agentos/api-ai/.env", "API_ACCESS_KEY=geheim-wert")
    b.lege("/opt/agentos/api-ai/ai/data/codex_text_anweisung.md")
    b.lege("/var/lib/api-ai/verbrauch/zaehler.json", '{"anfragen": 7}', 0o640)
    b.lege(HAUPT, "anmeldung-haupt")
    (b.w / TEXT).parent.mkdir(parents=True)
    (b.w / TEXT).symlink_to(b.w / HAUPT)
    b.starten()
    b.d = db.Dienstbenutzer(unit=UNIT, wurzel=b.w, lauf=b.lauf, health=b.health, besitz=besitz, warten=lambda s: None)
    b.d.eigner_von = lambda s: b.besitz.get(s.st_ino, (0, 0))
    return b


@pytest.fixture
def bereit(box):
    box.d.einrichten()
    return box


def baum(w):
    return {str(p.relative_to(w)): (p.read_bytes() if p.is_file() else None) for p in sorted(w.rglob("*"))
            if "api-ai-sicherung" not in str(p)}


def anmeldungen(b):
    """Jede Datei auf der Box, die eine Anmeldung enthaelt, auch Zwischendateien."""
    return sorted(str(p.relative_to(b.w)) for p in b.w.rglob("*")
                  if "proc" not in p.parts and p.is_file() and not p.is_symlink()
                  and b"anmeldung-" in p.read_bytes())


def dropin(b):
    return b.w / b.d.dropin.lstrip("/")


def vermerk(b):
    return b.w / b.d.VERMERK.lstrip("/")


# --- einrichten ---------------------------------------------------------------

def test_einrichten_laesst_den_dienst_in_ruhe(box):
    box.d.einrichten()
    assert not [r for r in box.rufe if r[0] == "systemctl"]
    assert not box.umgestellt and anmeldungen(box) == [HAUPT]
    assert box.eigner("var/lib/api-ai")[:2] == (0, 0)
    assert set(box.benutzer) == {"root", "apiai", "apiai-codex"}          # ohne agy kein agy-Benutzer
    assert box.eigner("var/lib/api-ai-codex/konten/haupt") == (903, 902, 0o710)
    assert box.eigner("var/lib/api-ai-cli") == (0, 902, 0o2770)
    s = (box.w / "etc/sudoers.d/api-ai").read_text()
    assert "(apiai-codex)" in s and "apiai-agy" not in "".join(z for z in s.splitlines() if not z.startswith("#"))
    assert box.eigner("etc/sudoers.d/api-ai") == (0, 0, 0o440)
    assert not list(box.w.rglob(f"*{box.d.kennung}*")) and not list(box.w.rglob("sudoers.probe"))


def test_programmordner_sind_auch_unter_umask_077_betretbar(box):
    """main() setzt umask 077. Im Container-Lauf fand sudo den Wrapper nicht, weil /usr/local/libexec 0700 war."""
    alt = os.umask(0o077)
    try:
        box.d.einrichten()
    finally:
        os.umask(alt)
    for p in ("usr/local/libexec", "usr/local/libexec/api-ai", "usr/local/lib/api-ai"):
        assert box.eigner(p)[2] == 0o755, p
    assert box.eigner("var/lib/api-ai-sicherung")[2] == 0o700


def test_einrichten_ist_wiederholbar(box):
    box.d.einrichten()
    vorher, box.rufe = baum(box.w), []
    box.d.einrichten()
    assert baum(box.w) == vorher
    assert not [r for r in box.rufe if r[0] in ("useradd", "groupadd", "usermod") or r[:2] == ["npm", "install"]]


def test_kaputte_sudoers_kommt_nie_nach_sudoers_d(box):
    echt = box.d.lauf
    box.d.lauf = lambda b, **k: subprocess.CompletedProcess(b, 1, "", "kaputt") if b[0] == "visudo" else echt(b, **k)
    with pytest.raises(db.Gescheitert):
        box.d.einrichten()
    assert not (box.w / "etc/sudoers.d/api-ai").exists()


KONTEN = {
    "fremdes Home": (lambda b: b.benutzer.update(apiai=("/home/apiai", 901, 901)), "Home"),
    "root-Kennung": (lambda b: b.benutzer.update(apiai=("/var/lib/api-ai", 0, 901)), "root-Konto"),
    "gleiche Kennung": (lambda b: b.benutzer.update({"apiai-codex": ("/var/lib/api-ai-codex", 901, 903)}),
                        "noch ein anderes"),
    "Kennung eines anderen": (lambda b: b.benutzer.update(fremd=("/home/fremd", 901, 906)), "noch ein anderes"),
    "docker": (lambda b: b.gruppen["docker"].add("apiai-codex"), "weiteren Gruppen: docker"),
    "fremder in apiai-cli": (lambda b: b.gruppen["apiai-cli"].add("fremd"), "fremde Konten: fremd"),
    "apiai-cli als Hauptgruppe": (lambda b: b.benutzer.update(fremd=("/home/fremd", 906, 902)),
                                  "in apiai-cli sind fremde Konten: fremd"),
    "apiai als Hauptgruppe": (lambda b: b.benutzer.update(fremd=("/home/fremd", 906, 901)),
                              "in der Gruppe apiai sind fremde Konten: fremd"),
}


@pytest.mark.parametrize("name", list(KONTEN))
@pytest.mark.parametrize("schritt", ["einrichten", "umschalten"])
def test_vorhandene_konten_mit_mehr_rechten_werden_abgelehnt(bereit, name, schritt):
    """M2: Vor der ersten Aenderung, nicht nur das Home."""
    stoeren, grund = KONTEN[name]
    stoeren(bereit)
    vorher, bereit.rufe = baum(bereit.w), []
    with pytest.raises(db.Abgelehnt, match=grund):
        bereit.d.einrichten() if schritt == "einrichten" else bereit.d.umschalten("verschieben")
    assert baum(bereit.w) == vorher
    assert not [r for r in bereit.rufe if r[0] in ("useradd", "usermod") or r[:2] == ["systemctl", "stop"]]


# --- umschalten und zurueck ------------------------------------------------------

def test_umschalten_verschiebt_die_anmeldung_und_kopiert_nie(bereit):
    b = bereit
    b.d.umschalten("verschieben")
    assert anmeldungen(b) == [KONTO] and (b.w / KONTO).read_text() == "anmeldung-haupt"
    assert b.eigner(KONTO) == (903, 903, 0o600)
    assert b.eigner("var/lib/api-ai") == (901, 901, 0o750)
    assert b.eigner("var/lib/api-ai/verbrauch/zaehler.json") == (901, 901, 0o640)
    assert (b.w / "var/lib/api-ai/verbrauch/zaehler.json").read_text() == '{"anfragen": 7}'
    assert all(p[0] for p in b.d.pruefen())
    for p in (dropin(b), vermerk(b), b.w / b.d.umgebung_datei.lstrip("/")):
        assert "geheim-wert" not in p.read_text() and "anmeldung-" not in p.read_text()


def test_env_der_unit_ueberstimmt_die_trennung_nicht(bereit):
    """M3: EnvironmentFile hat Vorrang vor Environment=. Alte Werte in der .env duerfen nicht gewinnen."""
    bereit.env_datei.update(CODEX_RUN_AS_USER="", API_AI_CODEX_KONTEN="", CODEX_HOME="/root/.codex", HOME="/root")
    bereit.starten()
    bereit.d.umschalten("verschieben")
    assert bereit.dienst_umg["CODEX_RUN_AS_USER"] == "apiai-codex" and bereit.dienst_umg["HOME"] == "/var/lib/api-ai"


def test_wirkt_die_umgebung_nicht_geht_es_zurueck(bereit, monkeypatch):
    """Gewinnt doch eine andere Datei, zeigt es der laufende Prozess, und der Name der Variable wird genannt."""
    echt = bereit.starten

    def starten():
        echt()
        if bereit.umgestellt:
            bereit.proc(100, "python -m uvicorn", {**bereit.dienst_umg, "CODEX_RUN_AS_USER": "geheim-wert"},
                        f"{UNIT}.service", 901, 901, (901, 902))
    bereit.starten = starten
    with pytest.raises(db.Gescheitert, match="wirkt nicht: CODEX_RUN_AS_USER.*Zurueckgerollt") as e:
        bereit.d.umschalten("verschieben")
    assert "geheim-wert" not in str(e.value) and anmeldungen(bereit) == [HAUPT]


def test_die_neuere_anmeldung_gilt_und_kommt_an_ihren_ort_zurueck(bereit):
    """codex hat beim Erneuern den Verweis im Text-Home durch eine Datei ersetzt: Die alte ist verbraucht."""
    b = bereit
    b.lege(TEXT, "anmeldung-erneuert")
    os.utime(b.w / HAUPT, (1, 1))
    b.d.umschalten("verschieben")
    assert (b.w / KONTO).read_text() == "anmeldung-erneuert" and anmeldungen(b) == sorted([HAUPT, KONTO])
    b.d.zurueck()
    assert (b.w / TEXT).read_text() == "anmeldung-erneuert" and (b.w / HAUPT).read_text() == "anmeldung-haupt"
    assert anmeldungen(b) == sorted([HAUPT, TEXT])


def test_neu_laesst_die_alte_anmeldung_liegen(bereit):
    bereit.d.umschalten("neu")
    assert anmeldungen(bereit) == [HAUPT]
    bereit.lege(KONTO, "anmeldung-neu")                          # ein Mensch meldet das Konto an
    bereit.d.zurueck()
    assert (bereit.w / HAUPT).read_text() == "anmeldung-haupt" and (bereit.w / KONTO).read_text() == "anmeldung-neu"


def test_zurueck_stellt_alles_her_mit_der_neuesten_anmeldung(bereit):
    b = bereit
    ich = (os.getuid(), os.getgid())
    b.d.umschalten("verschieben")
    b.lege(KONTO, "anmeldung-inzwischen")
    b.lege("/var/lib/api-ai/neu.json", "x", 0o4755)
    b.lege("/var/lib/api-ai/verbrauch/zaehler.json", '{"anfragen": 9}', 0o600)      # vom Dienst ersetzt
    b.d.zurueck()
    assert anmeldungen(b) == [HAUPT] and (b.w / HAUPT).read_text() == "anmeldung-inzwischen"
    assert not b.umgestellt and not vermerk(b).exists() and b.gesund
    assert not (b.w / b.d.umgebung_datei.lstrip("/")).exists()
    assert b.eigner("var/lib/api-ai/neu.json") == (*ich, 0o755)                     # nie setuid an root zurueck
    assert b.eigner("var/lib/api-ai/verbrauch/zaehler.json") == (*ich, 0o600)       # alte Rechte nicht auf Ersatz
    assert (b.w / "var/lib/api-ai/verbrauch/zaehler.json").read_text() == '{"anfragen": 9}'
    b.d.umschalten("verschieben")                                # und wieder vor


# --- M1: Anmeldung nie verloren, nie ueberschrieben, nie doppelt ----------------------

def test_fehlt_die_anmeldung_am_konto_wird_nicht_zurueckgerollt(bereit):
    b = bereit
    b.d.umschalten("verschieben")
    (b.w / KONTO).unlink()
    b.rufe = []
    with pytest.raises(db.Abgelehnt, match="fehlt an beiden Orten"):
        b.d.zurueck()
    assert vermerk(b).exists() and b.umgestellt and b.gesund
    assert not [r for r in b.rufe if r[:2] == ["systemctl", "stop"]]


@pytest.mark.parametrize("konto_da", [True, False])
def test_fremde_anmeldung_am_alten_ort_wird_nie_ueberschrieben(bereit, konto_da):
    b = bereit
    b.d.umschalten("verschieben")
    b.lege(HAUPT, "anmeldung-fremd")
    if not konto_da:
        (b.w / KONTO).unlink()
    with pytest.raises(db.Abgelehnt, match="andere Anmeldung"):
        b.d.zurueck()
    assert (b.w / HAUPT).read_text() == "anmeldung-fremd" and vermerk(b).exists() and b.gesund
    assert (b.w / KONTO).exists() is konto_da


@pytest.mark.parametrize("stelle", ["umbenennen", "fsync", "unlink", "fchmod"])
def test_abbruch_beim_verschieben_hinterlaesst_genau_eine_anmeldung(bereit, monkeypatch, stelle):
    """Auch die Zwischendatei enthaelt eine Anmeldung. Bei `unlink` liegt sie schon an beiden Orten."""
    b = bereit
    echt, scharf = b.d.umbenennen_neu if stelle == "umbenennen" else getattr(os, stelle), []

    def kaputt(*a, **k):
        if scharf and scharf.pop():
            raise OSError(28, "No space left on device")
        return echt(*a, **k)
    echt_verschieben = b.d._anmeldung_verschieben

    def verschieben(von, nach, *rest):
        if stelle == "unlink":
            # Erst das Entfernen der Quelle scheitert, nicht das Aufraeumen davor.
            monkeypatch.setattr(b.d, "weg", lambda p: (_ for _ in ()).throw(OSError(5, "EIO")) if p == von
                                else db.Dienstbenutzer.weg(b.d, p))
        else:
            scharf.append(True)
        try:
            echt_verschieben(von, nach, *rest)
        finally:
            scharf.clear()
            monkeypatch.setattr(b.d, "weg", lambda p: db.Dienstbenutzer.weg(b.d, p))
            monkeypatch.setattr(b.d, "_anmeldung_verschieben", echt_verschieben)
    monkeypatch.setattr(*((b.d, "umbenennen_neu") if stelle == "umbenennen" else (os, stelle)), kaputt)
    monkeypatch.setattr(b.d, "_anmeldung_verschieben", verschieben)
    with pytest.raises(db.Gescheitert, match="Zurueckgerollt"):
        b.d.umschalten("verschieben")
    assert anmeldungen(b) == [HAUPT] and not vermerk(b).exists() and b.gesund


class Hart(BaseException):
    """Abbruch ohne Aufraeumen, wie kill -9."""


@pytest.mark.parametrize("phase", ["angehalten", "anmeldung", "besitz", "dateien", "start", "fertig"])
def test_harter_abbruch_in_jeder_phase_ist_mit_zurueck_heilbar(bereit, monkeypatch, phase):
    """kill -9 oder Stromausfall: kein except laeuft. `zurueck` findet aus dem Vermerk und der wahren Lage heim."""
    b = bereit
    echt = b.d._vermerken

    def vermerken(v, p, **k):
        echt(v, p, **k)
        if p == phase:
            raise Hart
    monkeypatch.setattr(b.d, "_vermerken", vermerken)
    with pytest.raises(Hart):
        b.d.umschalten("verschieben")
    b.d.zurueck()
    assert anmeldungen(b) == [HAUPT] and not b.umgestellt and not vermerk(b).exists() and b.gesund


def test_rueckweg_nach_erneuerung_ist_nach_einem_fehler_wiederholbar(bereit, monkeypatch):
    """ReviewCodex 32356/M1: EIO beim Entfernen im Konto-Home, nachdem die erneuerte Anmeldung schon am Ort liegt."""
    b = bereit
    b.d.umschalten("verschieben")
    b.lege(KONTO, "anmeldung-erneuert")
    echt, einmal = b.d.weg, [1]

    def weg(pfad):
        if pfad == "/" + KONTO and einmal:
            einmal.pop()
            raise OSError(5, "EIO")
        echt(pfad)
    monkeypatch.setattr(b.d, "weg", weg)
    with pytest.raises(OSError):
        b.d.zurueck()
    assert vermerk(b).exists() and anmeldungen(b) == sorted([HAUPT, KONTO])
    b.d.zurueck()
    assert anmeldungen(b) == [HAUPT] and (b.w / HAUPT).read_text() == "anmeldung-erneuert" and b.gesund


def test_fremde_zwischendatei_bleibt_liegen(bereit):
    b = bereit
    b.d.umschalten("verschieben")
    fremd = b.lege("/var/lib/api-ai-codex/konten/haupt/.auth.json.fremd", "gehoert nicht uns")
    b.d.zurueck()
    assert fremd.read_text() == "gehoert nicht uns"


# --- M1: fremde Dateien an unseren Orten ------------------------------------------------

@pytest.mark.parametrize("welche", ["umgebung_datei", "dropin"])
def test_belegter_ort_wird_vor_dem_anhalten_abgelehnt(bereit, welche):
    b = bereit
    p = b.lege(getattr(b.d, welche), "fremd", 0o644)
    b.user = ""
    b.rufe = []
    with pytest.raises(db.Abgelehnt, match="gibt es schon"):
        b.d.umschalten("verschieben")
    assert p.read_text() == "fremd" and not vermerk(b).exists() and anmeldungen(b) == [HAUPT]
    assert not [r for r in b.rufe if r[:2] == ["systemctl", "stop"]]


@pytest.mark.parametrize("welche", ["umgebung_datei", "dropin"])
def test_geaenderte_datei_wird_nie_geloescht(bereit, welche):
    b = bereit
    b.d.umschalten("verschieben")
    p = b.w / getattr(b.d, welche).lstrip("/")
    p.write_text(p.read_text() + "# von Hand ergaenzt\n")
    b.rufe = []
    with pytest.raises(db.Abgelehnt, match="wurde geaendert"):
        b.d.zurueck()
    assert "von Hand" in p.read_text() and vermerk(b).exists() and b.gesund
    assert not [r for r in b.rufe if r[:2] == ["systemctl", "stop"]]


# --- M2: unvollstaendige Sicht auf die Prozesse --------------------------------------------

def _kaputt(monkeypatch, methode, teil, fehler=5):
    """Lesen genau dieses Pfads scheitert mit EIO."""
    echt = getattr(Path, methode)

    def lesen(self, *a, **k):
        if str(self).endswith(teil):
            raise OSError(fehler, "EIO")
        return echt(self, *a, **k)
    monkeypatch.setattr(Path, methode, lesen)


@pytest.mark.parametrize("teil,methode", [("200/status", "read_text"), ("200/cgroup", "read_text"),
                                          ("200/cmdline", "read_bytes"), ("200/environ", "read_bytes")])
def test_nicht_lesbarer_prozess_ist_nicht_belegt_frei(bereit, monkeypatch, teil, methode):
    _agent(bereit, "/root/.codex")
    _kaputt(monkeypatch, methode, teil)
    bereit.rufe = []
    with pytest.raises(db.Abgelehnt, match="nicht lesbar|dieselbe Anmeldung"):
        bereit.d.umschalten("verschieben")
    assert not [r for r in bereit.rufe if r[:2] == ["systemctl", "stop"]] and anmeldungen(bereit) == [HAUPT]


def test_stat_fehler_beim_vergleich_gilt_als_mitbenutzung(bereit, monkeypatch):
    _agent(bereit, "/root/agent/.codex")
    echt = os.stat

    def stat(p, *a, **k):
        if "root/agent" in str(p):
            raise PermissionError(13, "EACCES")
        return echt(p, *a, **k)
    monkeypatch.setattr(os, "stat", stat)
    with pytest.raises(db.Abgelehnt, match="dieselbe Anmeldung"):
        bereit.d.umschalten("verschieben")


def test_stillstand_braucht_die_vollstaendige_sicht(bereit, monkeypatch):
    """Erst beim Anhalten unlesbar: Es wird nichts umbesessen, und der Dienst laeuft weiter wie vorher."""
    b = bereit
    b.proc(300, "bash", {}, "user.slice")
    echt = b.d.lauf

    def lauf(befehl, **k):
        if befehl[:2] == ["systemctl", "stop"]:
            _kaputt(monkeypatch, "read_text", "300/status")
        return echt(befehl, **k)
    b.d.lauf = lauf
    with pytest.raises(db.Gescheitert, match="nicht lesbar.*Zurueckgerollt"):
        b.d.umschalten("verschieben")
    assert b.eigner("var/lib/api-ai")[:2] == (0, 0) and b.gesund and anmeldungen(b) == [HAUPT]


def test_inzwischen_beendeter_prozess_stoert_nicht(bereit, monkeypatch):
    echt = os.listdir
    monkeypatch.setattr(os, "listdir", lambda p=".": echt(p) + ["400"] if str(p).endswith("/proc") else echt(p))
    bereit.d.umschalten("verschieben")


@pytest.mark.parametrize("bis", ["vorher", "nachher"])
def test_unlesbare_prozessliste_haelt_an(bereit, monkeypatch, bis):
    """ReviewCodex 32452/M2a: Path.glob machte aus EACCES eine leere Liste, der Mitbenutzer fiel nicht auf."""
    b = bereit
    _agent(b, "/root/.codex")
    echt, zu = os.listdir, [bis == "vorher"]

    def listdir(p="."):
        if zu[0] and str(p).endswith("/proc"):
            raise PermissionError(13, "EACCES")
        return echt(p)
    monkeypatch.setattr(os, "listdir", listdir)
    if bis == "nachher":
        shutil.rmtree(b.w / "proc/200")
        lauf = b.d.lauf
        b.d.lauf = lambda c, **k: (zu.__setitem__(0, c[:2] == ["systemctl", "stop"] or zu[0]), lauf(c, **k))[1]
    with pytest.raises(db.Abgelehnt if bis == "vorher" else db.Gescheitert, match="Prozessliste nicht lesbar"):
        b.d.umschalten("verschieben")
    assert b.eigner("var/lib/api-ai")[:2] == (0, 0) and b.gesund and anmeldungen(b) == [HAUPT]
    assert not vermerk(b).exists()


def test_unlesbarer_vermerk_gilt_nicht_als_fehlend(bereit, monkeypatch):
    """ReviewCodex 32452/M1: lexists schluckte EIO, und der vorhandene Vermerk wurde ersetzt."""
    b = bereit
    p = b.lege(b.d.VERMERK, "vorhanden")
    echt = os.lstat

    def lstat(q, *a, **k):
        if str(q) == str(p):
            raise OSError(5, "EIO")
        return echt(q, *a, **k)
    monkeypatch.setattr(os, "lstat", lstat)
    b.rufe = []
    with pytest.raises(db.Abgelehnt):
        b.d.umschalten("verschieben")
    monkeypatch.undo()
    assert p.read_text() == "vorhanden" and not [r for r in b.rufe if r[:2] == ["systemctl", "stop"]]


def test_erster_vermerk_ersetzt_nie(bereit):
    bereit.lege(bereit.d.VERMERK, "vorhanden")
    with pytest.raises(db.Abgelehnt, match="schon einen Vermerk"):
        bereit.d._vermerken({}, "angehalten", erster=True)
    assert vermerk(bereit).read_text() == "vorhanden"


def test_unlesbarer_teilbaum_ist_kein_fertiger_rueckweg(bereit, monkeypatch):
    """ReviewCodex 32452/M2b: fwalk uebersprang den Ordner, der Zaehler gehoerte danach noch apiai."""
    b = bereit
    b.d.umschalten("verschieben")
    echt, zu = os.open, [True]

    def auf(p, *a, **k):
        if zu[0] and p == "verbrauch":
            raise OSError(5, "EIO")
        return echt(p, *a, **k)
    monkeypatch.setattr(os, "open", auf)
    assert ("zustand besitz", False) in [(n, g) for g, n, _ in b.d.pruefen()]
    b.rufe = []
    with pytest.raises(db.Abgelehnt):                                        # vor dem Anhalten, nichts geaendert
        b.d.zurueck()
    assert vermerk(b).exists() and b.gesund and b.umgestellt and anmeldungen(b) == [KONTO]
    assert not [r for r in b.rufe if r[:2] == ["systemctl", "stop"]]
    zu[0] = False
    b.d.zurueck()
    assert b.eigner("var/lib/api-ai/verbrauch/zaehler.json")[:2] == (os.getuid(), os.getgid())
    assert anmeldungen(b) == [HAUPT] and b.gesund and not vermerk(b).exists()


def test_fremde_datei_mit_unserem_zwischennamen_bleibt(bereit):
    """ReviewCodex 32452/H1: Scheitert schon das Anlegen, wird nichts aufgeraeumt."""
    b = bereit
    fremd = b.lege(f"/etc/{b.d._zwischen('ziel')}", "fremd")
    with pytest.raises(FileExistsError):
        b.d.datei("/etc/ziel", b"x", 0o600)
    assert fremd.read_text() == "fremd"


# --- Jeder einzelne Dateizugriff scheitert einmal -------------------------------------------

class Stoerung:
    """Der n-te Zugriff auf die Platte, der n-te Systembefehl oder Besitzwechsel scheitert, alle anderen gehen durch.
    Ersetzt die Funktionen im Modul `os` selbst: So scheitern auch die Zugriffe in glob(), exists() oder fwalk(), die
    Fehler gern verschlucken. Was die Box als Attrappe tut, zaehlt nicht.

    Mit `hart` gelingt der n-te Zugriff noch, dann ist der Prozess tot: Kein weiterer Zugriff wirkt, auch keiner aus
    einem except oder finally."""
    ZUGRIFFE = ("open", "stat", "lstat", "fstat", "listdir", "scandir", "mkdir", "link", "unlink", "replace", "fchmod",
                "fsync", "utime")

    def __init__(self, monkeypatch, hart=False):
        self.n, self.ziel, self.was, self.an, self.hart, self.tot = 0, None, None, False, hart, False
        for name in self.ZUGRIFFE:
            monkeypatch.setattr(os, name, self._huelle(name, getattr(os, name)))
        monkeypatch.setattr(io, "open", self._huelle("io.open", io.open))

    def _huelle(self, name, echt):
        def ruf(*a, **k):
            if self.trifft(f"{name}{a[:1]}"):
                if self.hart:
                    ergebnis = echt(*a, **k)
                    if name == "open":
                        os.close(ergebnis)
                    raise Hart
                raise OSError(5, "EIO")
            return echt(*a, **k)
        return ruf

    def trifft(self, was):
        if not self.an:
            return False
        if self.tot:
            raise Hart
        self.n += 1
        if self.n == self.ziel:
            self.was, self.tot = was, self.hart
            return True
        return False

    def _ohne(self, f):
        def ruf(*a, **k):
            vorher, self.an = self.an, False
            try:
                return f(*a, **k)
            finally:
                self.an = vorher
        return ruf

    def einbauen(self, d):
        lauf, besitz = self._ohne(d.lauf), self._ohne(d.besitz)
        d.health = self._ohne(d.health)

        def stelle(echt, was, fehler):
            def ruf(*a, **k):
                if self.trifft(was(*a)):
                    if self.hart:
                        echt(*a, **k)
                        raise Hart
                    return fehler(*a)
                return echt(*a, **k)
            return ruf

        def wirf(e):
            raise e
        d.lauf = stelle(lauf, lambda c: " ".join(c[:4]), lambda c: subprocess.CompletedProcess(c, 1, "", "gestoert"))
        d.besitz = stelle(besitz, lambda *a: f"besitz{a[:1]}", lambda *a: wirf(PermissionError(1, "EPERM")))
        d.umbenennen_neu = stelle(self._ohne(d.umbenennen_neu), lambda *a: f"umbenennen{a[:2]}",
                                  lambda *a: wirf(OSError(5, "EIO")))

    @contextlib.contextmanager
    def scharf(self, n):
        self.n, self.ziel, self.an, self.tot = 0, n, True, False
        try:
            yield
        finally:
            self.an = False


def _zustand(b):
    """`vorher`, `nachher` oder was nicht stimmt. Unabhaengig vom Werkzeug gemessen."""
    ich = (os.getuid(), os.getgid())
    besitz = {b.eigner(str(p.relative_to(b.w)))[:2] for p in [b.w / "var/lib/api-ai", *(b.w / "var/lib/api-ai").rglob("*")]}
    lage = (b.umgestellt, anmeldungen(b), vermerk(b).exists(), (b.w / b.d.umgebung_datei.lstrip("/")).exists(), b.gesund)
    if lage == (False, [HAUPT], False, False, True) and besitz <= {(0, 0), ich} and len(besitz) == 1:
        return "vorher"
    if lage == (True, [KONTO], True, True, True) and besitz == {(901, 901)}:
        return "nachher"
    return f"{lage} {besitz}"


@pytest.mark.parametrize("weg", ["hin", "zurueck"])
def test_jeder_zugriff_scheitert_einmal(tmp_path, monkeypatch, weg):
    """Kein verschluckter Fehler: Wer Erfolg meldet, hat alles getan. Wer ablehnt oder zurueckrollt, hat den Stand von
    vorher. Und aus jedem Rest fuehrt ein ungestoertes `zurueck` heim, ohne dass die Anmeldung je fehlt."""
    stoerung = Stoerung(monkeypatch)

    def lauf(n):
        b = _box(tmp_path / f"{weg}{n}", monkeypatch)
        stoerung.einbauen(b.d)
        b.d.einrichten()
        if weg == "zurueck":
            b.d.umschalten("verschieben")
        try:
            with stoerung.scharf(n):
                b.d.umschalten("verschieben") if weg == "hin" else b.d.zurueck()
            ausgang = "erfolg"
        except db.Abgelehnt:
            ausgang = "abgelehnt"
        except (db.Gescheitert, OSError) as e:
            ausgang = "zurueckgerollt" if "Zurueckgerollt" in str(e) else "gescheitert"
        anzahl = stoerung.n
        assert anmeldungen(b), f"{n} {stoerung.was}: Anmeldung verloren"
        ist = _zustand(b)
        vorher, fertig = ("vorher", "nachher") if weg == "hin" else ("nachher", "vorher")
        soll = {"erfolg": fertig, "abgelehnt": vorher, "zurueckgerollt": "vorher"}.get(ausgang)
        if soll:
            assert ist == soll, f"{n} {stoerung.was}: {ausgang}, aber {ist}"
        elif ist != "vorher":
            assert vermerk(b).exists(), f"{n} {stoerung.was}: gescheitert ohne Vermerk, {ist}"
            b.d.zurueck()
            assert _zustand(b) == "vorher", f"{n} {stoerung.was}: nach zurueck {_zustand(b)}"
        shutil.rmtree(b.w)
        return anzahl, ausgang

    gesamt, ausgang = lauf(None)
    assert ausgang == "erfolg" and gesamt > 100
    print(f"{weg}: {gesamt} Zugriffe")
    ausgaenge = {lauf(n)[1] for n in range(1, gesamt + 1)}
    assert "gescheitert" in ausgaenge or "zurueckgerollt" in ausgaenge


def _frisch(b):
    """Ein neuer Prozess: eigene Kennung, nichts im Gedaechtnis, ungestoert."""
    d = db.Dienstbenutzer(unit=UNIT, wurzel=b.w, lauf=b.lauf, health=b.health, besitz=b.besitz_setzen,
                          warten=lambda s: None)
    d.eigner_von = b.d.eigner_von
    return d


@pytest.mark.parametrize("weg", ["hin", "zurueck"])
def test_harter_abbruch_nach_jedem_zugriff(tmp_path, monkeypatch, weg):
    """kill -9 oder Stromausfall an jeder Stelle (ReviewCodex 32603/M1). Liegt ein Vermerk, fuehrt `zurueck` heim.
    Liegt keiner, ist der alte Stand da, und beides geht wieder. Die Anmeldung bleibt die neueste und wird nie zwei."""
    stoerung = Stoerung(monkeypatch, hart=True)

    def lauf(n):
        b = _box(tmp_path / f"{weg}{n}", monkeypatch)
        soll = "anmeldung-haupt"
        b.d.einrichten()
        if weg == "zurueck":
            b.d.umschalten("verschieben")
            soll = "anmeldung-erneuert"
            b.lege(KONTO, soll)
        stoerung.einbauen(b.d)
        tot = False
        try:
            with stoerung.scharf(n):
                b.d.umschalten("verschieben") if weg == "hin" else b.d.zurueck()
        except Hart:
            tot = True
        anzahl, wo = stoerung.n, f"{n} {stoerung.was}"
        assert tot is (n is not None), wo
        if vermerk(b).exists():
            _frisch(b).zurueck()
        elif weg == "hin":
            _frisch(b).umschalten("verschieben")
            assert _zustand(b) == "nachher", f"{wo}: umschalten danach {_zustand(b)}"
            _frisch(b).zurueck()
        assert _zustand(b) == "vorher", f"{wo}: {_zustand(b)}"
        assert (b.w / HAUPT).read_text() == soll, wo
        shutil.rmtree(b.w)
        return anzahl

    gesamt = lauf(None)
    assert gesamt > 100
    print(f"{weg}: Abbruch nach {gesamt} Zugriffen")
    for n in range(1, gesamt + 1):
        lauf(n)


def _aufruf(b, monkeypatch, schritt):
    """main() wie der Kundenlauf, gegen diese Box. Gibt den Exit-Code zurueck."""
    alt = os.umask(0o022)
    try:
        with monkeypatch.context() as m:
            frisch = _frisch(b)
            m.setattr(db, "Dienstbenutzer", lambda **k: frisch)
            m.setattr(os, "geteuid", lambda: 0)
            return db.main([schritt, "--unit", UNIT])
    finally:
        os.umask(alt)


@pytest.mark.parametrize("wann", ["vorher", "beim Anhalten", "nach Beginn"])
def test_zweiter_name_im_zustand_beim_rueckweg(bereit, monkeypatch, wann):
    """ReviewCodex 32603/M2: Vor dem Anhalten abgelehnt (2). Taucht er erst im Stillstand auf, laeuft der Dienst
    unveraendert weiter (4). Nach Beginn der Ruecknahme heisst es nie mehr „nichts geaendert“ (4)."""
    b = bereit
    b.d.umschalten("verschieben")
    zaehler, zweiter = b.w / "var/lib/api-ai/verbrauch/zaehler.json", b.w / "var/lib/api-ai/zweiter"
    b.rufe, echt = [], b.lauf

    def lauf(befehl, **k):
        if befehl[:2] == ["systemctl", "stop"] and wann == "beim Anhalten":
            os.link(zaehler, zweiter)
        return echt(befehl, **k)
    if wann == "vorher":
        os.link(zaehler, zweiter)
    b.lauf = lauf
    with monkeypatch.context() as m:
        if wann == "nach Beginn":
            verschieben = db.Dienstbenutzer._anmeldung_zurueck
            m.setattr(db.Dienstbenutzer, "_anmeldung_zurueck",
                      lambda d, v: (verschieben(d, v), os.link(zaehler, zweiter)))
        rc = _aufruf(b, monkeypatch, "zurueck")
    angehalten = ["systemctl", "stop"] in [r[:2] for r in b.rufe]
    assert vermerk(b).exists() and b.umgestellt
    if wann == "nach Beginn":
        assert rc == 4 and anmeldungen(b) == [HAUPT] and not b.gesund
    else:
        assert rc == (2 if wann == "vorher" else 4) and angehalten is (wann != "vorher")
        assert anmeldungen(b) == [KONTO] and b.gesund
    zweiter.unlink()
    if wann != "nach Beginn":
        assert _zustand(b) == "nachher"
    b.lauf = echt
    _frisch(b).zurueck()
    assert _zustand(b) == "vorher"


def test_fremde_zwischendatei_bleibt_auch_beim_zurueckrollen(bereit):
    """ReviewCodex 32603/H1: Der belegte Zwischenname im Konto-Home gehoert nicht uns, auch nicht beim Aufraeumen."""
    b = bereit
    fremd = b.lege(Path("/" + KONTO).parent / b.d._zwischen("auth.json"), "fremd")
    with pytest.raises(db.Gescheitert, match="Zurueckgerollt"):
        b.d.umschalten("verschieben")
    assert fremd.read_text() == "fremd" and _zustand(b) == "vorher"


def _agent(b, heim, pid=200):
    b.proc(pid, "node /usr/lib/node_modules/@openai/codex/bin/codex.js", {"HOME": "/root", "CODEX_HOME": heim}, "tmux")


@pytest.mark.parametrize("heim", ["/root/.codex", "/root/.codex-text", "/root/agent1/.codex"])
def test_mitbenutzung_zaehlt_nach_der_datei_nicht_nach_dem_pfad(bereit, heim):
    """steiner: Drei Agenten haengen per Verweis an derselben auth.json. Auch das Text-Home tut das."""
    if "agent1" in heim:
        p = bereit.w / "root/agent1/.codex/auth.json"
        p.parent.mkdir(parents=True)
        p.symlink_to(bereit.w / HAUPT)
    _agent(bereit, heim)
    with pytest.raises(db.Abgelehnt, match="dieselbe Anmeldung"):
        bereit.d.umschalten("verschieben")
    bereit.d.umschalten("neu")


def test_codex_mit_eigener_anmeldung_stoert_nicht(bereit):
    bereit.lege("/root/agent/.codex/auth.json", "eigene")
    _agent(bereit, "/root/agent/.codex")
    bereit.d.umschalten("verschieben")


def test_zweiter_lauf_zur_gleichen_zeit_wird_abgelehnt(bereit):
    with bereit.d.sperre():
        anderer = db.Dienstbenutzer(unit=UNIT, wurzel=bereit.w, lauf=bereit.lauf, health=bereit.health,
                                    besitz=bereit.d.besitz)
        for schritt in (anderer.zurueck, lambda: anderer.umschalten("neu"), anderer.einrichten):
            with pytest.raises(db.Abgelehnt, match="anderer Lauf"):
                schritt()


# --- Rueckweg --------------------------------------------------------------------------

@pytest.mark.parametrize("art", ["health", "konto", "stopp", "dropin"])
def test_scheitert_ein_schritt_geht_es_zurueck(bereit, monkeypatch, art):
    b = bereit
    if art == "health":
        b.rot_nach_start = True
    elif art == "konto":
        b.konto_wirkt_nicht = True
    elif art == "dropin":
        monkeypatch.setattr(b.d, "dropin_text", lambda: 1 / 0)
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
    assert anmeldungen(b) == [HAUPT] and not b.umgestellt and not vermerk(b).exists() and b.gesund
    unberuehrt = (0, 0) if art == "stopp" else (os.getuid(), os.getgid())     # beim Stopp wurde nichts umbesessen
    assert b.eigner("var/lib/api-ai/verbrauch/zaehler.json")[:2] == unberuehrt


def test_auch_der_rueckweg_rot_behaelt_den_vermerk(bereit):
    b = bereit
    b.d.health = lambda port: {} if vermerk(b).exists() else b.health(port)
    with pytest.raises(db.Gescheitert, match="Auch der Rueckweg scheiterte"):
        b.d.umschalten("verschieben")
    assert vermerk(b).exists() and anmeldungen(b) == [HAUPT]


def test_reste_der_dienstkonten_verhindern_das_umbesitzen(bereit):
    """Solange dort noch ein Prozess laeuft, koennte er root Dateien unterschieben."""
    b = bereit
    b.proc(300, "sleep 999", {}, "user.slice", uid=901)
    with pytest.raises(db.Gescheitert, match="laufen noch Prozesse.*Zurueckgerollt"):
        b.d.umschalten("verschieben")
    assert b.eigner("var/lib/api-ai")[:2] == (0, 0) and anmeldungen(b) == [HAUPT]
    assert b.gesund and not b.umgestellt and not vermerk(b).exists()


def test_reste_beim_rueckweg_lassen_den_dienst_weiterlaufen(bereit):
    b = bereit
    b.d.umschalten("verschieben")
    b.proc(300, "sleep 999", {}, "user.slice", uid=903)
    with pytest.raises(db.Gescheitert, match="der Dienst laeuft weiter"):
        b.d.zurueck()
    assert b.gesund and b.umgestellt and vermerk(b).exists() and anmeldungen(b) == [KONTO]
    shutil.rmtree(b.w / "proc/300")
    b.d.zurueck()
    assert anmeldungen(b) == [HAUPT] and not b.umgestellt


# --- M2: root folgt in fremden Ordnern keinem Verweis --------------------------------------

@pytest.mark.parametrize("art", ["verweis", "harter", "ordner"])
def test_untergeschobene_anmeldung_lehnt_der_rueckweg_ab(bereit, art):
    b = bereit
    b.d.umschalten("verschieben")
    fremd = b.lege("/etc/shadow", "geheim")
    k = b.w / KONTO
    k.unlink()
    if art == "verweis":
        k.symlink_to(fremd)
    elif art == "harter":
        os.link(fremd, k)
    else:
        heim = k.parent
        shutil.rmtree(heim)
        heim.symlink_to(b.w / "etc")
        b.lege("/etc/auth.json", "geheim")
    with pytest.raises(db.Abgelehnt, match="unklar"):
        b.d.zurueck()
    assert not (b.w / HAUPT).exists() and vermerk(b).exists() and b.gesund


@pytest.mark.parametrize("art", ["harter", "verweisordner"])
def test_untergeschobenes_im_zustand(bereit, art):
    b = bereit
    b.d.umschalten("verschieben")
    fremd = b.lege("/etc/shadow", "geheim")
    if art == "harter":
        os.link(fremd, b.w / "var/lib/api-ai/boese")
        with pytest.raises(db.Abgelehnt, match="kein gewoehnlicher Eintrag"):
            b.d.zurueck()
    else:
        (b.w / "var/lib/api-ai/boese").symlink_to(b.w / "etc")
        b.d.zurueck()
    assert b.eigner("etc/shadow") == (0, 0, 0o600)


def test_verweis_im_programmpfad_wird_nicht_verfolgt(box):
    (box.w / "usr/local").mkdir(parents=True)
    (box.w / "anderswo").mkdir()
    (box.w / "usr/local/libexec").symlink_to(box.w / "anderswo")
    with pytest.raises(db.Gescheitert, match="Verweis"):
        box.d.einrichten()
    assert not list((box.w / "anderswo").iterdir())


# --- Vorpruefung: nichts geaendert -------------------------------------------------

def _umgebung(**werte):
    def stoeren(b):
        b.env_datei.update(werte)
        b.starten()
    return stoeren


def _unlesbar(b):
    b.lege("/etc/api-ai/ausweis.env", "geheim")
    b.verboten.add("/etc/api-ai/ausweis.env")
    _umgebung(DIENST_AUSWEIS_DATEI="/etc/api-ai/ausweis.env")(b)


GRUENDE = {
    "Aufruf laeuft": (lambda b: b.proc(201, "codex exec --json -", {"HOME": "/root"}, f"{UNIT}.service"),
                      "arbeitet gerade"),
    "Dienst nicht gesund": (lambda b: setattr(b, "gesund", False), "Health"),
    "Dienst steht": (lambda b: setattr(b, "aktiv", False), "laeuft nicht"),
    "schon ein Benutzer": (lambda b: setattr(b, "user", "agentos"), "schon als agentos"),
    "keine Anmeldung": (lambda b: (b.w / HAUPT).unlink(), "keine Anmeldung"),
    "Konto schon angemeldet": (lambda b: b.lege(KONTO, "x"), "schon eine Anmeldung"),
    "Datei fuer apiai unlesbar": (_unlesbar, "DIENST_AUSWEIS_DATEI"),
    "Zustand anderswo": (_umgebung(VERBRAUCH_DIR="/srv/verbrauch"), "VERBRAUCH_DIR"),
    "agy ohne --agy": (_umgebung(AGY_RUN_AS_USER="apiai-agy"), "--agy"),
    "Claude unter root": (lambda b: b.lege("/root/.claude/.credentials.json", "x"), "Claude-Anmeldung"),
    "nicht eingerichtet": (lambda b: shutil.rmtree(b.w / "usr/local/libexec/api-ai"), "einrichten"),
    "harter Verweis im Zustand": (lambda b: os.link(b.w / "opt/agentos/api-ai/.env", b.w / "var/lib/api-ai/x"),
                                  "kein gewoehnlicher Eintrag"),
}


@pytest.mark.parametrize("name", list(GRUENDE))
def test_vorpruefung_lehnt_ab_und_aendert_nichts(bereit, name):
    b = bereit
    stoeren, grund = GRUENDE[name]
    stoeren(b)
    vorher, b.rufe, besitz = baum(b.w), [], {p: b.eigner(p) for p in baum(b.w)}
    with pytest.raises(db.Abgelehnt, match=grund) as e:
        b.d.umschalten("verschieben")
    assert "geheim" not in str(e.value) and "/etc/api-ai" not in str(e.value) and "/srv" not in str(e.value)
    assert baum(b.w) == vorher and {p: b.eigner(p) for p in vorher} == besitz and not vermerk(b).exists()
    assert not [r for r in b.rufe if r[:2] in (["systemctl", "stop"], ["systemctl", "start"])]


def test_zweimal_umschalten_und_zurueck_ohne_vermerk(bereit):
    with pytest.raises(db.Abgelehnt, match="nicht umgeschaltet"):
        bereit.d.zurueck()
    bereit.d.umschalten("verschieben")
    with pytest.raises(db.Abgelehnt, match="schon umgeschaltet"):
        bereit.d.umschalten("verschieben")


# --- pruefen: jeder Punkt wird auch rot ---------------------------------------------------

def _prozess(**anders):
    def stoeren(b):
        b.proc(100, "python -m uvicorn", b.dienst_umg, f"{UNIT}.service",
               **{"uid": 901, "gid": 901, "gruppen": (901, 902), **anders})
    return stoeren


ROT = {
    "hauptprozess kennung": _prozess(uid=0),
    "hauptprozess gruppen": _prozess(gruppen=(901, 902, 905)),
    "hauptprozess umgebung": lambda b: b.proc(100, "python", {}, f"{UNIT}.service", 901, 901, (901, 902)),
    "health": lambda b: setattr(b, "gesund", False),
    "codex konto im dienst": lambda b: setattr(b, "konto_wirkt_nicht", True),
    "inhalt /etc/sudoers.d/api-ai": lambda b: b.lege("/etc/sudoers.d/api-ai", "apiai ALL=(ALL) NOPASSWD: ALL", 0o440),
    "inhalt /usr/local/libexec/api-ai/codex-als-dienst":
        lambda b: b.lege("/usr/local/libexec/api-ai/codex-als-dienst", "#!/bin/sh", 0o755),
    "rechte /var/lib/api-ai-codex/konten/haupt": lambda b: (b.w / KONTO).parent.chmod(0o755),
    "zustand besitz": lambda b: b.lege("/var/lib/api-ai/neu", "x"),
    "konten getrennt": lambda b: b.gruppen["docker"].add("apiai"),
    "apiai liest /opt/agentos/api-ai/.env nicht": lambda b: (b.w / "opt/agentos/api-ai/.env").unlink(),
    "apiai-codex liest /opt/agentos/api-ai/ai/data/codex_text_anweisung.md":
        lambda b: b.verboten.add("/opt/agentos/api-ai/ai/data/codex_text_anweisung.md"),
}


@pytest.mark.parametrize("name", list(ROT))
def test_pruefen_wird_rot(bereit, name):
    bereit.d.umschalten("verschieben")
    assert all(p[0] for p in bereit.d.pruefen())
    ROT[name](bereit)
    assert name in [p for gut, p, _ in bereit.d.pruefen() if not gut]


def test_kaputtes_runuser_ist_keine_belegte_verweigerung(bereit):
    """rc 1 kommt auch, wenn runuser selbst scheitert. Das darf nicht als „darf nicht lesen“ durchgehen."""
    bereit.d.umschalten("verschieben")
    echt = bereit.d.lauf
    bereit.d.lauf = lambda b, **k: subprocess.CompletedProcess(b, 1, "", "") if b[0] == "runuser" else echt(b, **k)
    rot = {p: h for gut, p, h in bereit.d.pruefen() if not gut}
    assert rot["apiai liest /root nicht"] == "nicht messbar"
    # Auch rc 0 ohne eine der zwei festen Antworten belegt nichts.
    bereit.d.lauf = lambda b, **k: subprocess.CompletedProcess(b, 0, "", "") if b[0] == "runuser" else echt(b, **k)
    rot = {p: h for gut, p, h in bereit.d.pruefen() if not gut}
    assert rot["apiai liest /root nicht"] == "nicht messbar"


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
