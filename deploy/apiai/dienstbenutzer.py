#!/usr/bin/env python3
"""api-ai als Dienstbenutzer `apiai` betreiben (#6832). Als root auf der Box der Instanz.

    dienstbenutzer.py einrichten  --unit agentos-api-ai --app /opt/agentos/api-ai --konto haupt
    dienstbenutzer.py umschalten  --unit agentos-api-ai --app /opt/agentos/api-ai --konto haupt \\
                                  --anmeldung verschieben|neu --codex-home /root/.codex
    dienstbenutzer.py pruefen     --unit agentos-api-ai --app /opt/agentos/api-ai --konto haupt
    dienstbenutzer.py zurueck     --unit agentos-api-ai
    dienstbenutzer.py wrapper     --unit agentos-api-ai --app /opt/agentos/api-ai

einrichten  legt Benutzer, Ordner, codex-Kopie, Wrapper und sudoers an. Am laufenden Dienst aendert es nichts,
            und es ist wiederholbar.
umschalten  prueft vorab ohne etwas zu schreiben, haelt den Dienst an, vermerkt den Stand, verschiebt die
            codex-Anmeldung in das Konto-Home, gibt den Zustandsordner an `apiai`, schreibt Drop-in und Umgebung,
            startet und prueft am laufenden Dienst. Scheitert ein Schritt, geht es von selbst zurueck (Exit 3).
pruefen     liest nur. Je Punkt eine Zeile `ok|rot <punkt> <hinweis>`, Exit 1, wenn einer rot ist.
zurueck     nimmt das Umschalten zurueck, mit der neuesten Fassung der Anmeldung.
wrapper     (#7528) setzt nur die Wrapper unter /usr/local/libexec/api-ai neu, die dort schon liegen, aus den Vorlagen
            dieses Stands. Nur wenn die Unit als `apiai` laeuft, sonst Exit 2 ohne Aenderung. Der Kundenlauf ruft es
            vor dem Neustart der api-ai, damit Code und Wrapper zusammen passen.

Exit: 0 gut, 1 Pruefung rot, 2 abgelehnt (nichts geaendert), 3 gescheitert und zurueckgerollt, 4 gescheitert, auch
der Rueckweg (Mensch noetig; der Vermerk bleibt liegen, der Dienst kann stehen).

Anmeldung: Sie wird nie kopiert, denn das Refresh-Token rotiert und zwei Kopien entwerten sich (#6822). `verschieben`
ist nur erlaubt, wenn sonst niemand sie benutzt. Das entscheidet der Aufrufer; ein laufender fremder codex-Prozess mit
derselben Datei (auch ueber einen Verweis) fuehrt zur Ablehnung. Der Rueckweg entscheidet nach dem, was wirklich an
beiden Orten liegt. Eine fremde oder neue Anmeldung ueberschreibt er nie, und fehlt sie an beiden Orten, lehnt er ab.

Dateien: root arbeitet hier auch in Ordnern, die Dienstkonten gehoeren. Deshalb laeuft jede Aenderung ueber
Verzeichnis-Deskriptoren, die Komponente fuer Komponente ohne Verweise geoeffnet wurden, und Besitz und Rechte werden am
offenen Deskriptor gesetzt. Vor dem Umbesitzen steht der Dienst, und kein Prozess der Dienstkonten laeuft mehr.

Inhalte von Anmeldungen und Umgebungsdateien gibt das Skript nie aus, auch nicht in Fehlern.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import errno
import fcntl
import grp
import hashlib
import json
import os
import pwd
import re
import secrets
import shutil
import stat
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Set, Tuple

DIENST, CLI_GRUPPE, CODEX, AGY = "apiai", "apiai-cli", "apiai-codex", "apiai-agy"
HEIME = {DIENST: "/var/lib/api-ai", CODEX: "/var/lib/api-ai-codex", AGY: "/var/lib/apiai-agy"}   # fest in den Wrappern
DROPIN = "zzz-apiai.conf"
VORLAGEN = Path(__file__).resolve().parent
KONTO_FORM = re.compile(r"[a-z][a-z0-9]{1,31}")          # wie codex-als-dienst und codex_konten
UNIT_FORM = re.compile(r"[a-z][a-z0-9-]{1,60}")
APP_PFADE = ("/opt/api-ai/app", "/opt/agentos/api-ai")   # fest im Wrapper (model_instructions_file)
HEALTH_WARTEN_S = 90.0
# Setzt die eigene Umgebungsdatei neu bzw. gehoeren nicht dem Dienst: hier zaehlt der alte Pfad nicht.
OHNE_PFADPROBE = {"HOME", "CLI_HOME", "CODEX_HOME", "CODEX_TEXT_HOME", "PATH", "PWD", "OLDPWD", "SHELL",
                  "INVOCATION_ID", "JOURNAL_STREAM", "SYSTEMD_EXEC_PID", "MEMORY_PRESSURE_WATCH"}
ORDNER = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


class Abgelehnt(RuntimeError):
    """Nichts geaendert."""


class Gescheitert(RuntimeError):
    """Ein Schritt ging nicht durch."""


def _lauf(befehl: List[str], **k) -> subprocess.CompletedProcess:
    return subprocess.run(befehl, capture_output=True, text=True, timeout=k.pop("timeout", 300), **k)


def _health(port: int) -> dict:
    """Antwort von /health, leer wenn nicht erreichbar."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=20) as r:
            d = json.loads(r.read(1_000_000)) if r.status == 200 else {}
            return d if isinstance(d, dict) else {}
    except Exception:                                        # noqa: BLE001 - nicht erreichbar heisst nicht gesund
        return {}


def _besitz(ziel, uid: int, gid: int, dir_fd: Optional[int] = None) -> None:
    """`ziel` ist ein offener Deskriptor oder ein Name in `dir_fd`; einem Verweis wird nie gefolgt."""
    if isinstance(ziel, int):
        os.fchown(ziel, uid, gid)
    else:
        os.chown(ziel, uid, gid, dir_fd=dir_fd, follow_symlinks=False)


def _umbenennen_neu(von: str, nach: str, ordner: int) -> None:
    """Umbenennen in einem Schritt, ohne ein vorhandenes Ziel zu ersetzen (renameat2, RENAME_NOREPLACE). link und
    danach unlink waeren zwei Schritte: Ein harter Abbruch dazwischen hinterliesse eine Datei mit zwei Namen."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(ordner, os.fsencode(von), ordner, os.fsencode(nach), ctypes.c_uint(1)) != 0:
        nummer = ctypes.get_errno()
        raise OSError(nummer, os.strerror(nummer), nach)


def _abdruck(inhalt: bytes) -> str:
    return hashlib.sha256(inhalt).hexdigest()


@dataclass
class Dienstbenutzer:
    unit: str
    app: str = APP_PFADE[1]
    konto: str = "haupt"
    port: int = 8000
    agy: bool = False
    wurzel: Path = Path("/")                                # nur Tests legen einen Unterbaum fest
    lauf: Callable[..., subprocess.CompletedProcess] = _lauf
    health: Callable[[int], dict] = _health
    besitz: Callable[..., None] = _besitz
    umbenennen_neu: Callable[[str, str, int], None] = _umbenennen_neu
    warten: Callable[[float], None] = time.sleep
    # Kennung des Laufs: Zwischendateien tragen sie im Namen. So sind nach einem harten Abbruch genau die eigenen
    # erkennbar, und fremde bleiben liegen.
    kennung: str = field(default_factory=lambda: secrets.token_hex(8))
    # Zwischendateien, die dieser Prozess selbst angelegt und noch nicht abgelegt oder entfernt hat.
    angelegt: Set[str] = field(default_factory=set)

    # --- Orte ------------------------------------------------------------------

    def ort(self, pfad) -> Path:
        return self.wurzel / str(pfad).lstrip("/")

    ZUSTAND = "/var/lib/api-ai"
    CLI = "/var/lib/api-ai-cli"
    CODEX_BASIS = "/var/lib/api-ai-codex"
    PROGRAMME = "/usr/local/lib/api-ai"
    WRAPPER = "/usr/local/libexec/api-ai"
    SUDOERS = "/etc/sudoers.d/api-ai"
    VERMERK_ORDNER = "/var/lib/api-ai-sicherung"
    VERMERK = VERMERK_ORDNER + "/dienstbenutzer.json"

    @property
    def konto_home(self) -> str:
        return f"{self.CODEX_BASIS}/konten/{self.konto}"

    @property
    def dropin(self) -> str:
        return f"/etc/systemd/system/{self.unit}.service.d/{DROPIN}"

    @property
    def umgebung_datei(self) -> str:
        return f"/etc/{self.unit}-dienstbenutzer.env"

    # --- Befehle ---------------------------------------------------------------

    def ruf(self, *befehl: str, **k) -> str:
        r = self.lauf(list(befehl), **k)
        if r.returncode != 0:
            raise Gescheitert(f"{befehl[0]} {befehl[1] if len(befehl) > 1 else ''}: rc={r.returncode} "
                              f"{(r.stderr or '').strip()[-200:]}")
        return (r.stdout or "").strip()

    def zeigt(self, eigenschaft: str) -> str:
        return self.ruf("systemctl", "show", f"{self.unit}.service", "-p", eigenschaft, "--value")

    @staticmethod
    def uid(name: str) -> int:
        return pwd.getpwnam(name).pw_uid

    @staticmethod
    def gid(name: str) -> int:
        return grp.getgrnam(name).gr_gid

    # --- Dateien ueber Deskriptoren ----------------------------------------------

    @contextlib.contextmanager
    def ordner_fd(self, pfad: str, anlegen: bool = False) -> Iterator[int]:
        """Oeffnet `pfad` Komponente fuer Komponente ohne Verweise. Fehlende Ordner entstehen mit 0755, auch unter
        umask 077: Sonst kaemen die Dienstkonten nicht hindurch."""
        fd = os.open(self.wurzel, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            for teil in Path(pfad).parts[1:]:
                try:
                    neu = os.open(teil, ORDNER, dir_fd=fd)
                except FileNotFoundError:
                    if not anlegen:
                        raise
                    os.mkdir(teil, 0o755, dir_fd=fd)
                    neu = os.open(teil, ORDNER, dir_fd=fd)
                    os.fchmod(neu, 0o755)
                except OSError as e:
                    if e.errno in (errno.ELOOP, errno.ENOTDIR):
                        raise Gescheitert(f"{pfad}: {teil} ist ein Verweis oder kein Ordner") from None
                    raise
                os.close(fd)
                fd = neu
            yield fd
        finally:
            os.close(fd)

    def ordner(self, pfad: str, rechte: int, benutzer: str, gruppe: str) -> None:
        with self.ordner_fd(pfad, anlegen=True) as fd:
            self.besitz(fd, self.uid(benutzer), self.gid(gruppe))
            os.fchmod(fd, rechte)

    def datei(self, pfad: str, inhalt: bytes, rechte: int, uid: int = 0, gid: int = 0,
              zeit: Optional[Tuple[int, int]] = None, neu: bool = False) -> None:
        """Neben dem Ziel schreiben und umbenennen. Scheitert etwas, bleibt keine Zwischendatei liegen. Mit `neu`
        wird ein vorhandenes Ziel nie ersetzt."""
        p = Path(pfad)
        zwischen = self._zwischen(p.name)
        with self.ordner_fd(str(p.parent), anlegen=True) as ofd:
            # Scheitert schon das Anlegen, gehoert eine vorhandene Datei dieses Namens nicht uns.
            fd = os.open(zwischen, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600,
                         dir_fd=ofd)
            meine, abgelegt = str(p.parent / zwischen), False
            self.angelegt.add(meine)
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(inhalt)
                    f.flush()
                    if zeit:
                        os.utime(f.fileno(), ns=zeit)
                    self.besitz(f.fileno(), uid, gid)
                    os.fchmod(f.fileno(), rechte)
                    os.fsync(f.fileno())
                if neu:
                    self.umbenennen_neu(zwischen, p.name, ofd)
                    abgelegt = True
                else:
                    os.replace(zwischen, p.name, src_dir_fd=ofd, dst_dir_fd=ofd)
                self.angelegt.discard(meine)
                os.fsync(ofd)
            except Exception:
                # Ganz oder gar nicht: Ein neu abgelegtes Ziel verschwindet wieder, sonst hiesse „gescheitert“ beim
                # Aufrufer etwas anderes als auf der Platte.
                if abgelegt:
                    os.unlink(p.name, dir_fd=ofd)
                elif meine in self.angelegt:
                    os.unlink(zwischen, dir_fd=ofd)
                    self.angelegt.discard(meine)
                raise

    def _zwischen(self, name: str) -> str:
        return f".{name}.{self.kennung}"

    def lesen(self, pfad: str) -> Optional[Tuple[bytes, os.stat_result]]:
        """Inhalt und Angaben einer gewoehnlichen Datei mit genau einem Eintrag, None wenn es sie nicht gibt. Alles
        stammt vom selben Deskriptor."""
        p = Path(pfad)
        try:
            with self.ordner_fd(str(p.parent)) as ofd:
                fd = os.open(p.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=ofd)
        except FileNotFoundError:
            return None
        except OSError as e:
            if e.errno == errno.ELOOP:
                raise Gescheitert(f"{pfad} ist ein Verweis") from None
            raise
        with os.fdopen(fd, "rb") as f:
            s = os.fstat(f.fileno())
            if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1:
                raise Gescheitert(f"{pfad} ist keine gewoehnliche Datei mit genau einem Eintrag")
            return f.read(), s

    def weg(self, pfad: str) -> None:
        p = Path(pfad)
        with contextlib.suppress(FileNotFoundError):
            with self.ordner_fd(str(p.parent)) as ofd:
                os.unlink(p.name, dir_fd=ofd)
                os.fsync(ofd)

    @staticmethod
    def eigner_von(s: os.stat_result) -> Tuple[int, int]:
        return s.st_uid, s.st_gid

    def angaben(self, pfad: str) -> Optional[os.stat_result]:
        """lstat, None nur wenn es den Eintrag nicht gibt. Jeder andere Fehler wird weitergegeben: exists(), lexists(),
        glob() und fwalk() machen daraus still ein „gibt es nicht“, und darauf darf hier nichts bauen."""
        try:
            return os.lstat(self.ort(pfad))
        except FileNotFoundError:
            return None

    def gibt_es(self, pfad: str) -> bool:
        return self.angaben(pfad) is not None

    @contextlib.contextmanager
    def sperre(self) -> Iterator[None]:
        """Nur ein aendernder Lauf zur gleichen Zeit."""
        self.ordner(self.VERMERK_ORDNER, 0o700, "root", "root")
        with self.ordner_fd(self.VERMERK_ORDNER) as ofd:
            fd = os.open("sperre", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=ofd)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise Abgelehnt("ein anderer Lauf ist gerade dabei") from None
            yield
        finally:
            os.close(fd)

    # --- Konten ------------------------------------------------------------------

    def _konten(self) -> List[str]:
        return [DIENST, CODEX] + ([AGY] if self.agy else [])

    def konten_pruefen(self, muessen_da_sein: bool) -> None:
        """Vorhandene Dienstkonten muessen getrennt und ohne weitere Rechte sein. Vor der ersten Aenderung."""
        for name in self._konten():
            try:
                k = pwd.getpwnam(name)
            except KeyError:
                if muessen_da_sein:
                    raise Abgelehnt(f"Konto {name} fehlt, zuerst `einrichten`") from None
                continue
            if k.pw_dir != HEIME[name]:
                raise Abgelehnt(f"{name} gibt es schon mit einem anderen Home, der Wrapper erwartet {HEIME[name]}")
            if k.pw_uid == 0 or k.pw_gid == 0:
                raise Abgelehnt(f"{name} ist ein root-Konto")
            if [p.pw_name for p in pwd.getpwall() if p.pw_uid == k.pw_uid] != [name]:
                raise Abgelehnt(f"die Kennung von {name} hat noch ein anderes Konto")
            eigene = grp.getgrgid(k.pw_gid)
            if eigene.gr_name != name:
                raise Abgelehnt(f"{name} hat nicht die eigene Hauptgruppe")
            mit = self._mitglieder(eigene) - {name}
            if mit:
                raise Abgelehnt(f"in der Gruppe {name} sind fremde Konten: {', '.join(sorted(mit))}")
            fremd = {g.gr_name for g in grp.getgrall() if name in g.gr_mem} - {name, CLI_GRUPPE}
            if fremd:
                raise Abgelehnt(f"{name} ist in weiteren Gruppen: {', '.join(sorted(fremd))}")
        with contextlib.suppress(KeyError):
            fremd = self._mitglieder(grp.getgrnam(CLI_GRUPPE)) - set(HEIME)
            if fremd:
                raise Abgelehnt(f"in {CLI_GRUPPE} sind fremde Konten: {', '.join(sorted(fremd))}")

    @staticmethod
    def _mitglieder(gruppe) -> set:
        """Alle Konten einer Gruppe, auch die mit ihr als Hauptgruppe: Die stehen nicht in gr_mem."""
        return set(gruppe.gr_mem) | {p.pw_name for p in pwd.getpwall() if p.pw_gid == gruppe.gr_gid}

    def _benutzer(self) -> None:
        try:
            grp.getgrnam(CLI_GRUPPE)
        except KeyError:
            self.ruf("groupadd", "--system", CLI_GRUPPE)
        for name in self._konten():
            try:
                pwd.getpwnam(name)
            except KeyError:
                self.ruf("useradd", "--system", "--user-group", "--home-dir", HEIME[name], "--no-create-home",
                         "--shell", "/usr/sbin/nologin", name)
            if name not in grp.getgrnam(CLI_GRUPPE).gr_mem:
                self.ruf("usermod", "-aG", CLI_GRUPPE, name)

    # --- einrichten --------------------------------------------------------------

    def einrichten(self, codex_fassung: Optional[str] = None) -> None:
        for werkzeug in ("sudo", "visudo", "useradd", "groupadd", "usermod", "npm", "runuser"):
            if not shutil.which(werkzeug):
                raise Abgelehnt(f"{werkzeug} fehlt auf der Box")
        if not self.gibt_es("/usr/bin/node"):
            raise Abgelehnt("/usr/bin/node fehlt, der Wrapper startet codex genau damit")
        fassung = codex_fassung or self._fassung_der_box()
        if not re.fullmatch(r"\d+\.\d+\.\d+", fassung or ""):
            raise Abgelehnt("codex-Fassung unklar")
        if self.agy and not self.ort(f"{self.PROGRAMME}/agy").is_file():
            raise Abgelehnt(f"{self.PROGRAMME}/agy fehlt")
        self.konten_pruefen(muessen_da_sein=False)
        with self.sperre():
            self._benutzer()
            self.konten_pruefen(muessen_da_sein=True)
            for pfad, rechte, benutzer, gruppe in self._ordner_soll():
                self.ordner(pfad, rechte, benutzer, gruppe)
            self._codex_kopie(fassung)
            for name in self._wrapper_namen():
                self.datei(f"{self.WRAPPER}/{name}", (VORLAGEN / name).read_bytes(), 0o755)
            self._sudoers_setzen()

    # --- wrapper (#7528) --------------------------------------------------------------

    WRAPPER_AUF_KUNDENBOXEN = ("codex-als-dienst", "agy-als-dienst")

    def wrapper_setzen(self) -> List[str]:
        """Die Wrapper dieses Stands an ihren Ort, aber nur dort, wo die Box schon im Dienstmodus ist. Legt nichts
        an, was `einrichten` anlegt (Benutzer, Ordner, sudoers, Konten): Fehlt der codex-Wrapper, ist die Box nicht
        sauber eingerichtet, und es bleibt beim Fehler. Gibt die Namen der gesetzten Wrapper zurueck."""
        if self.zeigt("LoadState") != "loaded" or self.zeigt("User") != DIENST:
            raise Abgelehnt(f"{self.unit} laeuft nicht als {DIENST}, kein Dienstmodus")
        with self.sperre():
            codex = self.WRAPPER_AUF_KUNDENBOXEN[0]
            if not self.gibt_es(f"{self.WRAPPER}/{codex}"):
                raise Gescheitert(f"{self.WRAPPER}/{codex} fehlt im Dienstmodus, zuerst `einrichten`")
            gesetzt = []
            for name in self.WRAPPER_AUF_KUNDENBOXEN:
                ziel = f"{self.WRAPPER}/{name}"
                if not self.gibt_es(ziel):
                    continue
                self.datei(ziel, (VORLAGEN / name).read_bytes(), 0o755)
                gesetzt.append(name)
            return gesetzt

    def _ordner_soll(self) -> List[Tuple[str, int, str, str]]:
        soll = [(self.CLI, 0o2770, "root", CLI_GRUPPE),
                (f"{self.CLI}/arbeit", 0o2750, DIENST, CLI_GRUPPE),
                (f"{self.CLI}/eingang", 0o2750, DIENST, CLI_GRUPPE),
                (self.CODEX_BASIS, 0o710, CODEX, CLI_GRUPPE),
                (f"{self.CODEX_BASIS}/konten", 0o710, CODEX, CLI_GRUPPE),
                (self.konto_home, 0o710, CODEX, CLI_GRUPPE),
                (f"{self.konto_home}/generated_images", 0o2750, CODEX, CLI_GRUPPE)]
        if self.agy:
            soll += [(HEIME[AGY], 0o700, AGY, AGY), (f"{HEIME[AGY]}/arbeit", 0o2750, AGY, CLI_GRUPPE)]
        return soll

    def _wrapper_namen(self) -> List[str]:
        codex, agy = self.WRAPPER_AUF_KUNDENBOXEN
        return [codex] + ([agy] if self.agy else [])

    def _fassung_der_box(self) -> str:
        """Fassung der auf der Box installierten codex-CLI; nur gelesen, nicht ausgefuehrt."""
        paket = self.ort(self.ruf("npm", "root", "-g")) / "@openai" / "codex" / "package.json"
        try:
            return str(json.loads(paket.read_text())["version"])
        except (OSError, ValueError, KeyError):
            raise Abgelehnt("keine codex-CLI auf der Box gefunden, --codex-fassung angeben") from None

    def _codex_kopie(self, fassung: str) -> None:
        """Root-eigene Programmkopie wie am Kern (#3165). Die CLI der Agenten bleibt unberuehrt."""
        ziel = self.ort(f"{self.PROGRAMME}/codex")
        try:
            if json.loads((ziel / "package.json").read_text()).get("version") == fassung:
                return
        except (OSError, ValueError):
            pass
        self.ordner(self.PROGRAMME, 0o755, "root", "root")
        neu = self.ort(f"{self.PROGRAMME}/codex-npm.{fassung}.{int(time.time())}")
        neu.mkdir(mode=0o755)
        self.ruf("npm", "install", "--global", "--prefix", str(neu), "--ignore-scripts", "--no-fund", "--no-audit",
                 f"@openai/codex@{fassung}", timeout=900)
        self.ruf("chmod", "-R", "a+rX,go-w", str(neu))
        verweis = self.ort(f"{self.PROGRAMME}/codex.neu")
        verweis.unlink(missing_ok=True)
        verweis.symlink_to(neu / "lib/node_modules/@openai/codex")
        os.replace(verweis, ziel)

    def _sudoers_text(self) -> str:
        zeilen = (VORLAGEN / "sudoers-api-ai-konten").read_text().splitlines(keepends=True)
        return "".join(z for z in zeilen if self.agy or f"({AGY})" not in z)

    def _sudoers_setzen(self) -> None:
        # Erst ausserhalb von sudoers.d pruefen: Eine kaputte Datei dort sperrt sudo fuer alle.
        probe = f"{self.VERMERK_ORDNER}/sudoers.probe"
        self.datei(probe, self._sudoers_text().encode(), 0o440)
        try:
            self.ruf("visudo", "-cf", str(self.ort(probe)))
        finally:
            self.weg(probe)
        self.datei(self.SUDOERS, self._sudoers_text().encode(), 0o440)

    # --- was der Dienst bekommen soll ------------------------------------------------

    def soll_umgebung(self) -> Dict[str, str]:
        soll = {"HOME": HEIME[DIENST], "CLI_HOME": HEIME[DIENST], "API_AI_CLI_WRAPPER_DIR": self.WRAPPER,
                "CODEX_RUN_AS_USER": CODEX, "CODEX_HOME": self.CODEX_BASIS, "API_AI_CODEX_KONTEN": self.konto,
                "API_AI_CODEX_KONTEN_WURZEL": f"{self.CODEX_BASIS}/konten",
                "API_AI_CLI_EINGANG": f"{self.CLI}/eingang", "API_AI_CLI_ARBEIT": f"{self.CLI}/arbeit"}
        if self.agy:
            soll["AGY_RUN_AS_USER"] = AGY
        return soll

    def dropin_text(self) -> str:
        schreibbar = [self.ZUSTAND, self.CLI, self.CODEX_BASIS] + ([HEIME[AGY]] if self.agy else []) + ["/tmp"]
        return "\n".join([
            "# #6832: geschrieben von deploy/apiai/dienstbenutzer.py. Rueckweg: dienstbenutzer.py zurueck",
            "[Service]", f"User={DIENST}", f"Group={DIENST}", f"SupplementaryGroups={CLI_GRUPPE}",
            "# Als Datei, nicht als Environment=: Die .env der Unit ist auch eine EnvironmentFile und haette sonst",
            "# Vorrang. Die letzte Datei gewinnt; ob das so ist, prueft das Skript am laufenden Prozess.",
            f"EnvironmentFile={self.umgebung_datei}",
            "ProtectSystem=strict", "ProtectHome=read-only", f"ReadWritePaths={' '.join(schreibbar)}",
            "PrivateTmp=no"]) + "\n"

    # --- Prozesse ----------------------------------------------------------------------

    def umgebung(self, pid: int) -> Dict[str, str]:
        """Umgebung eines Prozesses. Werte verlassen diese Klasse nie."""
        try:
            roh = self.ort(f"/proc/{pid}/environ").read_bytes()
        except OSError:
            return {}
        return dict(z.decode(errors="replace").split("=", 1) for z in roh.split(b"\0") if b"=" in z)

    def _prozesse(self) -> List[dict]:
        """Alle laufenden Prozesse, vollstaendig. Ein inzwischen beendeter faellt weg; laesst sich ein laufender nicht
        lesen, ist die Sicht unvollstaendig, und darauf darf keine Aenderung bauen."""
        aus = []
        try:
            nummern = os.listdir(self.ort("/proc"))
        except OSError as e:
            raise Gescheitert(f"Prozessliste nicht lesbar ({type(e).__name__}), also nicht belegt, was laeuft") from None
        for nummer in nummern:
            if not nummer.isdigit():
                continue
            p = self.ort("/proc") / nummer
            try:
                befehl = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
                angaben = dict(z.split(":", 1) for z in (p / "status").read_text().splitlines() if ":" in z)
                aus.append({"pid": int(p.name), "befehl": befehl, "cgroup": (p / "cgroup").read_text(),
                            "uid": {int(x) for x in angaben["Uid"].split()},
                            "gid": {int(x) for x in angaben["Gid"].split()},
                            "gruppen": {int(x) for x in angaben["Groups"].split()}})
            except (OSError, ValueError, KeyError) as e:
                if self.gibt_es(f"/proc/{nummer}"):
                    raise Gescheitert(f"Prozess {nummer} nicht lesbar ({type(e).__name__}), also nicht belegt, was "
                                      "laeuft") from None
        return aus

    def _prozess(self, pid: int) -> Optional[dict]:
        try:
            return next((p for p in self._prozesse() if p["pid"] == pid), None)
        except (Gescheitert, OSError):
            return None                                      # dann sind die Punkte dazu rot

    def _im_dienst(self, p: dict) -> bool:
        return f"/{self.unit}.service" in p["cgroup"]

    def _anhalten(self) -> None:
        """Dienst steht, und kein Prozess der Dienstkonten laeuft mehr. Erst dann darf root ihre Ordner anfassen:
        Niemand kann dort mehr etwas austauschen."""
        self.ruf("systemctl", "stop", f"{self.unit}.service")
        uids = {self.uid(n) for n in self._konten()}
        for _ in range(10):
            rest = [p for p in self._prozesse() if p["uid"] & uids or self._im_dienst(p)]
            if not rest:
                return
            self.warten(1)
        raise Gescheitert("nach dem Anhalten laufen noch Prozesse der Dienstkonten")

    # --- Anmeldung --------------------------------------------------------------------

    def _quellen(self, codex_home: str) -> List[str]:
        return [f"{codex_home}/auth.json", f"{codex_home}-text/auth.json"]

    def _quelle_waehlen(self, codex_home: str) -> Optional[str]:
        """auth.json des Haupt- oder des Text-Homes. Hat codex beim Erneuern den Verweis im Text-Home durch eine Datei
        ersetzt, gilt nur die neuere; die andere hat ein verbrauchtes Refresh-Token."""
        echte = []
        for q in self._quellen(codex_home):
            with contextlib.suppress(FileNotFoundError):      # jeder andere Fehler heisst nicht „gibt es nicht“
                s = os.lstat(self.ort(q))
                if stat.S_ISREG(s.st_mode):
                    echte.append((s.st_mtime_ns, q))
        return max(echte)[1] if echte else None

    def _mitbenutzer(self, quelle: str) -> bool:
        """Laeuft ausserhalb des Dienstes ein codex, dessen auth.json dieselbe Datei ist? Verglichen wird die Datei
        selbst (Geraet und Inode), nicht der Pfad: Text-Home und Agenten haengen per Verweis daran. Was sich nicht
        vergleichen laesst, gilt als Mitbenutzung."""
        s = os.stat(self.ort(quelle))
        for p in self._prozesse():
            if self._im_dienst(p) or not re.search(r"(?:^|[/ ])codex(?:\.js)?(?: |$)", p["befehl"]):
                continue
            umg = self.umgebung(p["pid"])
            if not umg:
                if self.gibt_es(f"/proc/{p['pid']}"):
                    return True
                continue                                     # inzwischen beendet
            heim = umg.get("CODEX_HOME") or (f"{umg['HOME']}/.codex" if umg.get("HOME") else "")
            try:
                a = os.stat(self.ort(heim) / "auth.json")
            except FileNotFoundError:
                continue                                     # hat keine Anmeldung
            except OSError:
                return True
            if (a.st_dev, a.st_ino) == (s.st_dev, s.st_ino):
                return True
        return False

    def _anmeldung_verschieben(self, von: str, nach: str, uid: int, gid: int, rechte: int) -> None:
        """Vollstaendig ans Ziel, dann die Quelle weg. Scheitert es davor, gibt es nur die Quelle. Ein vorhandenes
        Ziel wird nie ersetzt. Der Dienst steht."""
        gelesen = self.lesen(von)
        if gelesen is None:
            raise Gescheitert("Anmeldung ist inzwischen weg")
        inhalt, s = gelesen
        try:
            self.datei(nach, inhalt, rechte, uid, gid, zeit=(s.st_atime_ns, s.st_mtime_ns), neu=True)
        except FileExistsError:
            raise Gescheitert("am Ziel liegt schon eine Anmeldung") from None
        self.weg(von)

    def _lage(self, v: dict) -> str:
        """Wo liegt die Anmeldung wirklich? `keine` (nichts verschoben), `quelle`, `halb` (Quelle und unsere Kopie am
        Ziel) oder `ziel`. Alles andere ist unklar und wird abgelehnt."""
        if not v.get("quelle"):
            return "keine"
        ziel = f"{self.konto_home}/auth.json"
        try:
            q, z = self.lesen(v["quelle"]), self.lesen(ziel)
        except Gescheitert as e:
            raise Abgelehnt(f"Anmeldung unklar: {e}") from None
        if q is not None:
            if _abdruck(q[0]) != v["abdruck"]:
                raise Abgelehnt("am urspruenglichen Ort liegt inzwischen eine andere Anmeldung. Sie wird nicht "
                                "ueberschrieben, ein Mensch muss entscheiden, welche gilt")
            if z is None:
                return "quelle"
            if _abdruck(z[0]) == v["abdruck"]:
                return "halb"
            raise Abgelehnt("an beiden Orten liegt eine Anmeldung, ein Mensch muss entscheiden, welche gilt")
        if z is None:
            raise Abgelehnt("die Anmeldung fehlt an beiden Orten")
        return "ziel"

    def _anmeldung_zurueck(self, v: dict) -> None:
        lage = self._lage(v)
        ziel = f"{self.konto_home}/auth.json"
        if lage == "halb":
            self.weg(ziel)
        elif lage == "ziel":
            # Erst die Fassung vermerken, die jetzt wandert: Seit dem Umschalten wurde sie vielleicht erneuert. Bricht
            # es zwischen Ablegen und Entfernen ab, erkennt der naechste Lauf sonst die eigene Kopie nicht wieder.
            gelesen = self.lesen(ziel)
            if gelesen is None:
                raise Gescheitert("Anmeldung ist inzwischen weg")
            v["abdruck"] = _abdruck(gelesen[0])
            self._vermerken(v, "rueckgabe")
            self._anmeldung_verschieben(ziel, v["quelle"], *v["quelle_rechte"])

    def _reste_weg(self) -> None:
        """Zwischendateien dieses Laufs, deren Entfernen gescheitert war. Nur belegt eigene: Eine fremde Datei, die
        zufaellig so heisst, steht nicht in der Liste."""
        for pfad in sorted(self.angelegt):
            self.weg(pfad)
            self.angelegt.discard(pfad)

    def _reste_eines_abbruchs(self, v: dict) -> None:
        """Zwischendateien eines frueheren, hart abgebrochenen Laufs, erkennbar an seiner Kennung im Vermerk. Eine
        davon kann die Anmeldung enthalten."""
        self.kennung = v["kennung"]
        orte = [f"{self.konto_home}/auth.json", self.VERMERK, *v["dateien"]] + ([v["quelle"]] if v["quelle"] else [])
        for pfad in orte:
            p = Path(pfad)
            self.weg(str(p.parent / self._zwischen(p.name)))

    def _konflikte(self, v: dict, laeuft: bool) -> None:
        """Alles, woran die Ruecknahme scheitern wuerde. Nur lesen."""
        self._lage(v)
        self._eigene_dateien(v)
        self._bestand(laeuft)

    def _eigene_dateien(self, v: dict) -> List[str]:
        """Drop-in und Umgebung, die dieses Skript geschrieben hat. Liegt dort etwas anderes, wird nichts geloescht."""
        aus = []
        for pfad, abdruck in v["dateien"].items():
            try:
                gelesen = self.lesen(pfad)
            except Gescheitert as e:
                raise Abgelehnt(str(e)) from None
            if gelesen is None:
                continue
            if _abdruck(gelesen[0]) != abdruck:
                raise Abgelehnt(f"{pfad} ist nicht die Datei dieses Skripts oder wurde geaendert, ein Mensch muss "
                                "entscheiden")
            aus.append(pfad)
        return aus

    # --- Vorpruefung -------------------------------------------------------------------

    def vorpruefung(self, anmeldung: str, codex_home: str) -> Optional[str]:
        """Nur lesen. Gibt die Quelle der Anmeldung zurueck, None bei `neu`."""
        for pfad in (self.VERMERK, self.dropin, self.umgebung_datei):
            if self.gibt_es(pfad):
                raise Abgelehnt(f"schon umgeschaltet oder fremd belegt: {pfad} gibt es schon")
        if self.zeigt("LoadState") != "loaded" or self.zeigt("ActiveState") != "active":
            raise Abgelehnt(f"{self.unit} laeuft nicht")
        if self.zeigt("User") not in ("", "root"):
            raise Abgelehnt(f"{self.unit} laeuft schon als {self.zeigt('User')}")
        if self.health(self.port).get("status") != "healthy":
            raise Abgelehnt("Health ist schon vorher nicht gruen")
        for pfad in [self.SUDOERS, self.konto_home] + [f"{self.WRAPPER}/{n}" for n in self._wrapper_namen()]:
            if not self.gibt_es(pfad):
                raise Abgelehnt(f"{pfad} fehlt, zuerst `einrichten`")
        self.konten_pruefen(muessen_da_sein=True)
        umg = self.umgebung(int(self.zeigt("MainPID") or 0))
        if not umg:
            raise Abgelehnt("Umgebung des Dienstes nicht lesbar")
        for name in ("API_STATE_DIR", "VERBRAUCH_DIR", "COST_TRACKER_DATA_DIR", "CLAUDE_CONFIG_DIR"):
            wert = umg.get(name, "").rstrip("/")
            if wert and wert != self.ZUSTAND and not wert.startswith(self.ZUSTAND + "/"):
                # Nur der Name, nie der Wert: Was dort liegt, waere fuer apiai nicht schreibbar.
                raise Abgelehnt(f"{name} liegt nicht unter {self.ZUSTAND}")
        if not umg.get("CLAUDE_CONFIG_DIR") and self.gibt_es("/root/.claude/.credentials.json"):
            raise Abgelehnt("Claude-Anmeldung liegt unter /root/.claude, CLAUDE_CONFIG_DIR ist nicht gesetzt")
        if umg.get("AGY_RUN_AS_USER") and not self.agy:
            raise Abgelehnt("die Instanz nutzt agy, also mit --agy einrichten und umschalten")
        unlesbar = self._fuer_dienst_unlesbar(umg)
        if unlesbar:
            raise Abgelehnt(f"fuer {DIENST} nicht lesbar, Rechte vorher setzen: {', '.join(unlesbar)}")
        for p in self._prozesse():
            programm = re.search(r"(?:^|[/ ])(codex|agy|claude)(?:\.js)?(?: |$)", p["befehl"])
            if programm and self._im_dienst(p):
                raise Abgelehnt(f"{self.unit} arbeitet gerade ({programm.group(1)}), spaeter erneut")
        self._bestand(laeuft=True)
        if anmeldung == "neu":
            return None
        if self.gibt_es(f"{self.konto_home}/auth.json"):
            raise Abgelehnt("das Konto hat schon eine Anmeldung")
        quelle = self._quelle_waehlen(codex_home)
        if quelle is None:
            raise Abgelehnt("keine Anmeldung gefunden, also --anmeldung neu")
        if self._mitbenutzer(quelle):
            raise Abgelehnt("ein anderer codex-Prozess benutzt dieselbe Anmeldung, also --anmeldung neu")
        return quelle

    def _fuer_dienst_unlesbar(self, umg: Dict[str, str]) -> List[str]:
        """Namen der Variablen, deren Datei oder Ordner es gibt, die `apiai` aber nicht lesen darf: Schluesseldateien,
        Dienstausweis, Medienwurzeln. Der Zustandsordner geht beim Umschalten ohnehin an den Dienst."""
        aus = []
        for name, wert in sorted(umg.items()):
            if name in OHNE_PFADPROBE:
                continue
            for teil in (t.strip() for t in re.split(r"[:,]", wert)):
                if not teil.startswith("/") or (teil.rstrip("/") + "/").startswith(self.ZUSTAND + "/"):
                    continue
                try:
                    os.stat(self.ort(teil))
                except FileNotFoundError:
                    continue
                except OSError:
                    pass                                     # da, aber unklar: dann muss die Messung entscheiden
                if self.lesbar(DIENST, teil) is not True:
                    aus.append(name)
                    break
        return aus

    # --- Zustandsordner ------------------------------------------------------------------

    def _gang(self, dfd: int, vor: str = "", laeuft: bool = False) -> Iterator[tuple]:
        """Jeder Eintrag unter `dfd`: (Pfad, Angaben, Deskriptor bei Ordnern, Name, Deskriptor des Elternordners).
        Jeder Fehler bricht ab, ein ausgelassener Teilbaum gaelte sonst als erledigt. Nur solange der Dienst laeuft,
        darf ein Eintrag zwischendurch verschwinden."""
        for name in sorted(os.listdir(dfd)):
            hier = vor + name
            try:
                s = os.stat(name, dir_fd=dfd, follow_symlinks=False)
                fd = os.open(name, ORDNER, dir_fd=dfd) if stat.S_ISDIR(s.st_mode) else None
            except FileNotFoundError:
                if laeuft:
                    continue
                raise
            if fd is None:
                yield hier, s, None, name, dfd
                continue
            try:
                offen = os.fstat(fd)
                if (offen.st_dev, offen.st_ino) != (s.st_dev, s.st_ino):
                    raise Gescheitert(f"{self.ZUSTAND}/{hier} wurde waehrenddessen ausgetauscht")
                yield hier, s, fd, name, dfd
                yield from self._gang(fd, hier + "/", laeuft)
            finally:
                os.close(fd)

    def _bestand(self, laeuft: bool = False) -> Dict[str, list]:
        """Angaben zu jedem Eintrag: [Geraet, Inode, uid, gid, Rechte]. Lehnt ab, was root nicht gefahrlos umbesitzen
        kann (mehrere Eintraege auf dieselbe Datei, anderes Dateisystem, Geraetedateien)."""
        def angaben(s: os.stat_result) -> list:
            return [s.st_dev, s.st_ino, s.st_uid, s.st_gid, stat.S_IMODE(s.st_mode)]
        try:
            with self.ordner_fd(self.ZUSTAND) as fd:
                wurzel = os.fstat(fd)
                aus = {".": angaben(wurzel)}
                for hier, s, _, _, _ in self._gang(fd, laeuft=laeuft):
                    if s.st_dev != wurzel.st_dev or stat.S_ISBLK(s.st_mode) or stat.S_ISCHR(s.st_mode) \
                            or (stat.S_ISREG(s.st_mode) and s.st_nlink != 1):
                        raise Abgelehnt(f"{self.ZUSTAND}/{hier} ist kein gewoehnlicher Eintrag")
                    aus[hier] = angaben(s)
        except Gescheitert as e:
            raise Abgelehnt(str(e)) from None
        return aus

    def _umbesitzen(self, soll: Callable[[str, os.stat_result], Tuple[int, int, Optional[int]]]) -> None:
        """Setzt je Eintrag (uid, gid, Rechte oder None). Der Dienst steht, alles laeuft ueber Deskriptoren. Am Ende
        wird nachgezaehlt: Ein Rest mit anderem Besitzer ist ein Fehler, kein Hinweis."""
        self._bestand()                                      # nochmals pruefen, jetzt im Stillstand

        def setzen(d: int, pfad: str, s: os.stat_result) -> None:
            uid, gid, rechte = soll(pfad, s)
            self.besitz(d, uid, gid)
            if rechte is not None:
                os.fchmod(d, rechte)
        erwartet = {}
        with self.ordner_fd(self.ZUSTAND) as fd:
            s = os.fstat(fd)
            erwartet["."] = soll(".", s)[:2]
            for pfad, s, ofd, name, dfd in self._gang(fd):
                erwartet[pfad] = soll(pfad, s)[:2]
                if ofd is not None:
                    setzen(ofd, pfad, s)
                elif not stat.S_ISREG(s.st_mode):
                    self.besitz(name, *erwartet[pfad], dir_fd=dfd)      # Verweis selbst, Socket, FIFO
                else:
                    d = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=dfd)
                    try:
                        offen = os.fstat(d)
                        if (offen.st_dev, offen.st_ino, offen.st_nlink) != (s.st_dev, s.st_ino, 1):
                            raise Gescheitert(f"{self.ZUSTAND}/{pfad} wurde waehrenddessen ausgetauscht")
                        setzen(d, pfad, s)
                    finally:
                        os.close(d)
            setzen(fd, ".", os.fstat(fd))
            ist = {".": self.eigner_von(os.fstat(fd)), **{p: self.eigner_von(s) for p, s, *_ in self._gang(fd)}}
        if ist != erwartet:
            raise Gescheitert(f"{self.ZUSTAND}: Besitz nicht vollstaendig gesetzt")

    # --- umschalten ------------------------------------------------------------------------

    def _vermerken(self, v: dict, phase: str, erster: bool = False) -> None:
        """Der erste Stand wird nur angelegt, nie ueber einen vorhandenen geschrieben."""
        v["phase"] = phase
        try:
            self.datei(self.VERMERK, json.dumps(v).encode(), 0o600, neu=erster)
        except FileExistsError:
            raise Abgelehnt(f"es gibt schon einen Vermerk: {self.VERMERK}") from None

    def umschalten(self, anmeldung: str, codex_home: str = "/root/.codex") -> None:
        codex_home = codex_home.rstrip("/")
        with self.sperre():
            try:
                quelle = self.vorpruefung(anmeldung, codex_home)
            except (Gescheitert, OSError) as e:
                raise Abgelehnt(f"Vorpruefung nicht vollstaendig: {e if isinstance(e, Gescheitert) else e.strerror}"
                                ) from None
            v = {"unit": self.unit, "konto": self.konto, "port": self.port, "agy": self.agy, "app": self.app,
                 "kennung": self.kennung, "zeit": int(time.time()), "quelle": None, "dateien": {}, "bestand": {}}
            try:
                self._vermerken(v, "angehalten", erster=True)
            except OSError as e:
                raise Abgelehnt(f"Vermerk nicht schreibbar: {e.strerror}") from None
            try:
                self._anhalten()
                v["bestand"] = self._bestand()
                if quelle is not None:
                    if self._mitbenutzer(quelle):
                        raise Gescheitert("ein anderer codex-Prozess benutzt jetzt dieselbe Anmeldung")
                    gelesen = self.lesen(quelle)
                    if gelesen is None:
                        raise Gescheitert("Anmeldung ist inzwischen weg")
                    inhalt, s = gelesen
                    v.update(quelle=quelle, abdruck=_abdruck(inhalt),
                             quelle_rechte=[s.st_uid, s.st_gid, stat.S_IMODE(s.st_mode)])
                    self._vermerken(v, "anmeldung")
                    self._anmeldung_verschieben(quelle, f"{self.konto_home}/auth.json", self.uid(CODEX),
                                                self.gid(CODEX), 0o600)
                self._vermerken(v, "besitz")
                uid, gid = self.uid(DIENST), self.gid(DIENST)
                self._umbesitzen(lambda p, s: (uid, gid, 0o750 if p == "." else None))
                inhalte = {self.umgebung_datei: "".join(f"{k}={w}\n" for k, w in self.soll_umgebung().items()),
                           self.dropin: self.dropin_text()}
                v["dateien"] = {p: _abdruck(t.encode()) for p, t in inhalte.items()}
                self._vermerken(v, "dateien")
                for pfad, text in inhalte.items():
                    self.datei(pfad, text.encode(), 0o644, neu=True)
                self._vermerken(v, "start")
                self._starten()
                rot = [f"{p}: {h}" for ok, p, h in self.pruefen() if not ok]
                if rot:
                    raise Gescheitert("Pruefung rot: " + "; ".join(rot))
                self._vermerken(v, "fertig")
            except Exception as e:                           # noqa: BLE001 - jeder Fehler fuehrt zurueck
                try:
                    self._zurueck(v)
                except Exception as r:                       # noqa: BLE001
                    raise Gescheitert(f"{e}. Auch der Rueckweg scheiterte: {r}") from e
                raise Gescheitert(f"{e}. Zurueckgerollt, der Dienst laeuft wie vorher.") from e

    def _starten(self) -> None:
        self.ruf("systemctl", "daemon-reload")
        self.ruf("systemctl", "start", f"{self.unit}.service")
        ende = HEALTH_WARTEN_S
        while ende > 0:
            if self.health(self.port).get("status") == "healthy":
                return
            self.warten(3)
            ende -= 3
        raise Gescheitert("Health nach dem Start nicht gruen")

    # --- zurueck ---------------------------------------------------------------------

    def zurueck(self) -> None:
        with self.sperre():
            gelesen = self.lesen(self.VERMERK)
            if gelesen is None:
                raise Abgelehnt("kein Vermerk, es wurde nicht umgeschaltet")
            v = json.loads(gelesen[0])
            if v["unit"] != self.unit:
                raise Abgelehnt(f"der Vermerk gehoert zu {v['unit']}")
            self.konto, self.port, self.agy, self.app = v["konto"], v["port"], v["agy"], v["app"]
            try:
                self._reste_eines_abbruchs(v)
                if v["phase"] != "angehalten":
                    self._konflikte(v, laeuft=True)          # ablehnen, solange der Dienst noch laeuft
            except (Abgelehnt, Gescheitert, OSError) as e:
                if v["phase"] == "fertig":
                    raise Abgelehnt(f"Lage unklar: {e}") from None
                raise Gescheitert(f"Lage unklar: {e}. {self.UNFERTIG}") from None
            try:
                self._zurueck(v)
            except Abgelehnt as e:                           # ab hier ist schon etwas geaendert
                raise Gescheitert(f"{e}. {self.UNFERTIG}") from e

    UNFERTIG = "Der Rueckweg ist nicht fertig: Ursache beheben, dann `zurueck` erneut aufrufen"

    def _zurueck(self, v: dict) -> None:
        """Entscheidet nach dem, was wirklich da ist, nicht nach der Phase. Ist die Lage der Anmeldung unklar, startet
        der Dienst nicht, und der Vermerk bleibt."""
        self._reste_weg()
        if v["phase"] == "angehalten":                       # bis hierher wurde nur angehalten
            self._starten()
            self.weg(self.VERMERK)
            return
        try:
            self._anhalten()
            self._konflikte(v, laeuft=False)                 # nochmals, jetzt kann niemand mehr etwas austauschen
        except (Abgelehnt, Gescheitert, OSError) as e:
            if v["phase"] != "fertig":                       # halber Stand: so darf der Dienst nicht starten
                raise Gescheitert(f"{e}. Der Dienst steht. {self.UNFERTIG}") from e
            self._starten()
            raise Gescheitert(f"{e}. Nichts zurueckgerollt, der Dienst laeuft weiter") from e
        self._vermerken(v, "rueckgabe")                      # ab hier ist der Stand nicht mehr vollstaendig
        self._anmeldung_zurueck(v)
        vorher = v["bestand"]
        w_uid, w_gid = vorher["."][2:4]

        def soll(pfad: str, s: os.stat_result) -> Tuple[int, int, Optional[int]]:
            alt = vorher.get(pfad)
            uid, gid = alt[2:4] if alt and alt[:2] == [s.st_dev, s.st_ino] else (w_uid, w_gid)
            if pfad == ".":
                return uid, gid, alt[4]
            # Rechte hat das Umschalten nur am Ordner selbst geaendert, also bleiben sie hier, wie sie sind. Die alten
            # kehren nie zurueck: Eine Inode wird nach dem Loeschen neu vergeben, Gleichheit belegt keine Herkunft.
            # setuid und setgid an einer Datei gehen nie an root ueber.
            maske = 0o777 if stat.S_ISREG(s.st_mode) else 0o3777
            return uid, gid, (None if stat.S_ISLNK(s.st_mode) else stat.S_IMODE(s.st_mode) & maske)
        self._umbesitzen(soll)
        for pfad in self._eigene_dateien(v):
            self.weg(pfad)
        self._starten()
        self.weg(self.VERMERK)

    # --- pruefen -----------------------------------------------------------------------

    def lesbar(self, benutzer: str, pfad: str) -> Optional[bool]:
        """Darf `benutzer` den Pfad lesen? None, wenn das nicht messbar war (Konto fehlt, Pfad fehlt, Werkzeug kaputt):
        Das ist weder eine Erlaubnis noch eine belegte Verweigerung. Beide Antworten kommen im selben Aufruf mit rc 0,
        denn rc 1 meldet runuser auch fuer eigene Fehler."""
        try:
            os.stat(self.ort(pfad))
        except OSError:
            return None
        r = self.lauf(["runuser", "-u", benutzer, "--", "/bin/sh", "-c",
                       'if test -r "$1"; then echo lesbar; else echo gesperrt; fi', "sh", str(pfad)])
        return {"lesbar": True, "gesperrt": False}.get((r.stdout or "").strip()) if r.returncode == 0 else None

    def pruefen(self) -> List[Tuple[bool, str, str]]:
        aus: List[Tuple[bool, str, str]] = []

        def punkt(name: str, gut: bool, hinweis: str = "") -> None:
            aus.append((bool(gut), name, "" if gut else hinweis))

        def rechte(pfad: str, soll: int, benutzer: str, gruppe: str) -> None:
            try:
                s = os.lstat(self.ort(pfad))
                uid, gid = self.eigner_von(s)
                ist = (oct(stat.S_IMODE(s.st_mode)), pwd.getpwuid(uid).pw_name, grp.getgrgid(gid).gr_name)
            except (OSError, KeyError) as e:
                punkt(f"rechte {pfad}", False, type(e).__name__)
                return
            punkt(f"rechte {pfad}", ist == (oct(soll), benutzer, gruppe), f"ist {' '.join(ist)}")

        def darf(benutzer: str, pfad: str, soll: bool) -> None:
            ist = self.lesbar(benutzer, pfad)
            punkt(f"{benutzer} liest {pfad}{'' if soll else ' nicht'}", ist is soll,
                  "nicht messbar" if ist is None else ("lesbar" if ist else "nicht lesbar"))

        try:
            self.konten_pruefen(muessen_da_sein=True)
            punkt("konten getrennt", True)
        except Abgelehnt as e:
            punkt("konten getrennt", False, str(e))
            return aus
        punkt("unit benutzer", self.zeigt("User") == DIENST, f"User={self.zeigt('User') or 'root'}")

        # Am laufenden Hauptprozess, nicht an der Unit: Dort zeigt sich, was wirklich gilt.
        pid = int(self.zeigt("MainPID") or 0)
        haupt = self._prozess(pid)
        punkt("hauptprozess kennung", bool(haupt) and haupt["uid"] == {self.uid(DIENST)}
              and haupt["gid"] == {self.gid(DIENST)}, f"laeuft nicht durchgehend als {DIENST}")
        punkt("hauptprozess gruppen", bool(haupt) and haupt["gruppen"] - {self.gid(DIENST)} == {self.gid(CLI_GRUPPE)},
              "andere Zusatzgruppen als erwartet")
        umg = self.umgebung(pid)
        falsch = sorted(k for k, w in self.soll_umgebung().items() if umg.get(k) != w)
        punkt("hauptprozess umgebung", not falsch,
              f"wirkt nicht: {', '.join(falsch)}" if umg else "nicht lesbar, also nicht belegt")
        # /health startet codex im Dienst selbst, also ueber sudo, Wrapper und die Sandbox der Unit.
        h = self.health(self.port)
        c = (h.get("clis") or {}).get("codex") or {}
        a = c.get("auth") or {}
        punkt("health", h.get("status") == "healthy", "nicht healthy")
        punkt("codex im dienst", c.get("ok") is True, "codex startet im Dienst nicht")
        punkt("codex konto im dienst", a.get("konto_modus") is True and a.get("aktiv") == self.konto,
              "der Dienst benutzt das Konto nicht")

        rechte(self.ZUSTAND, 0o750, DIENST, DIENST)
        for pfad, soll, benutzer, gruppe in self._ordner_soll():
            rechte(pfad, soll, benutzer, gruppe)
        try:
            with self.ordner_fd(self.ZUSTAND) as fd:
                fremd = sum(self.eigner_von(s)[0] != self.uid(DIENST) for _, s, *_ in self._gang(fd, laeuft=True))
            punkt("zustand besitz", not fremd, f"{fremd} Eintraege gehoeren nicht {DIENST}")
        except (OSError, Gescheitert) as e:
            punkt("zustand besitz", False, f"nicht vollstaendig lesbar ({type(e).__name__})")
        for pfad, soll, vorlage in [(self.SUDOERS, 0o440, self._sudoers_text().encode())] + [
                (f"{self.WRAPPER}/{n}", 0o755, (VORLAGEN / n).read_bytes()) for n in self._wrapper_namen()]:
            rechte(pfad, soll, "root", "root")
            try:
                gleich = self.ort(pfad).read_bytes() == vorlage
            except OSError:
                gleich = False
            punkt(f"inhalt {pfad}", gleich, "weicht vom ausgelieferten Stand ab")

        # Trennung: keiner kommt an root-Daten, codex nicht an Schluessel und Zustand des Dienstes.
        for wer in self._konten():
            darf(wer, "/root", False)
            darf(wer, f"{self.app}/.env", False)
        for wer in self._konten()[1:]:
            darf(wer, f"/proc/{pid}/environ", False)
            darf(wer, self.ZUSTAND, False)
        darf(CODEX, f"{self.app}/ai/data/codex_text_anweisung.md", True)
        return aus


def _argumente(argv: Optional[List[str]]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="api-ai als Dienstbenutzer betreiben (#6832)")
    p.add_argument("schritt", choices=("einrichten", "umschalten", "pruefen", "zurueck", "wrapper"))
    p.add_argument("--unit", required=True)
    p.add_argument("--app", choices=APP_PFADE, default=APP_PFADE[1])
    p.add_argument("--konto", default="haupt", help="Name des codex-Kontos in api-ai, kein Anmeldename")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--agy", action="store_true", help="auch agy (nur wenn die Instanz diesen Weg hat)")
    p.add_argument("--codex-fassung")
    p.add_argument("--anmeldung", choices=("verschieben", "neu"))
    p.add_argument("--codex-home", default="/root/.codex")
    a = p.parse_args(argv)
    if not UNIT_FORM.fullmatch(a.unit):
        p.error("--unit ohne .service, nur a-z, 0-9 und -")
    if not KONTO_FORM.fullmatch(a.konto):
        p.error("--konto: a-z und 0-9, 2 bis 32 Zeichen")
    if a.schritt == "umschalten" and not a.anmeldung:
        p.error("umschalten braucht --anmeldung verschieben|neu")
    if not a.codex_home.startswith("/") or ".." in a.codex_home.split("/"):
        p.error("--codex-home: absoluter Pfad")
    return a


def main(argv: Optional[List[str]] = None) -> int:
    a = _argumente(argv)
    if os.geteuid() != 0:
        print("nur als root", file=sys.stderr)
        return 2
    os.umask(0o077)
    d = Dienstbenutzer(unit=a.unit, app=a.app, konto=a.konto, port=a.port, agy=a.agy)
    try:
        if a.schritt == "einrichten":
            d.einrichten(a.codex_fassung)
        elif a.schritt == "umschalten":
            d.umschalten(a.anmeldung, a.codex_home)
        elif a.schritt == "zurueck":
            d.zurueck()
        elif a.schritt == "wrapper":
            print(f"wrapper: gesetzt {' '.join(d.wrapper_setzen())}")
            return 0
        else:
            punkte = d.pruefen()
            for gut, name, hinweis in punkte:
                print(f"{'ok ' if gut else 'rot'} {name}{'  ' + hinweis if hinweis else ''}")
            return 0 if all(p[0] for p in punkte) else 1
    except Abgelehnt as e:
        print(f"abgelehnt: {e}", file=sys.stderr)
        return 2
    except Exception as e:                                   # noqa: BLE001
        print(f"gescheitert: {type(e).__name__}: {e}", file=sys.stderr)
        if a.schritt in ("einrichten", "wrapper"):
            return 3
        # Liegt der Vermerk noch, ist auch der Rueckweg nicht durchgelaufen. Unlesbar heisst nicht weg.
        try:
            return 4 if d.gibt_es(d.VERMERK) else 3
        except OSError:
            return 4
    print(f"{a.schritt}: fertig")
    return 0


if __name__ == "__main__":
    sys.exit(main())
