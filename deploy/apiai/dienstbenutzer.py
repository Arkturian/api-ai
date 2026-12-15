#!/usr/bin/env python3
"""api-ai als Dienstbenutzer `apiai` betreiben (#6832). Als root auf der Box der Instanz.

    dienstbenutzer.py einrichten  --unit agentos-api-ai --app /opt/agentos/api-ai --konto haupt
    dienstbenutzer.py umschalten  --unit agentos-api-ai --app /opt/agentos/api-ai --konto haupt \\
                                  --anmeldung verschieben|neu --codex-home /root/.codex
    dienstbenutzer.py pruefen     --unit agentos-api-ai --app /opt/agentos/api-ai --konto haupt
    dienstbenutzer.py zurueck     --unit agentos-api-ai

einrichten  legt Benutzer, Ordner, codex-Kopie, Wrapper und sudoers an. Am laufenden Dienst aendert es nichts,
            und es ist wiederholbar.
umschalten  prueft vorab ohne etwas zu schreiben, haelt den Dienst an, sichert, verschiebt die codex-Anmeldung in
            das Konto-Home, gibt die Zustandsordner an `apiai`, schreibt das Drop-in, startet und verlangt Health.
            Scheitert ein Schritt, geht es von selbst zurueck (Exit 3).
pruefen     liest nur. Je Punkt eine Zeile `ok|rot <punkt> <hinweis>`, Exit 1, wenn einer rot ist.
zurueck     nimmt das Umschalten zurueck, mit der neuesten Fassung der Anmeldung.

Exit: 0 gut, 1 Pruefung rot, 2 Vorpruefung abgelehnt (nichts geaendert), 3 gescheitert und zurueckgerollt,
4 gescheitert, auch der Rueckweg (Mensch noetig).

Die codex-Anmeldung wird nie kopiert: Das Refresh-Token rotiert, zwei Kopien entwerten sich gegenseitig (#6822).
`--anmeldung verschieben` ist nur erlaubt, wenn sonst niemand das Verzeichnis benutzt. Das entscheidet der Aufrufer;
ein laufender fremder codex-Prozess fuehrt zur Ablehnung. Bei `neu` bleibt die alte Anmeldung, wo sie ist, und das
Konto wartet auf eine eigene Anmeldung durch einen Menschen. Inhalte von Anmeldungen und Umgebungsdateien gibt das
Skript nie aus.
"""
from __future__ import annotations

import argparse
import grp
import hashlib
import json
import os
import pwd
import re
import shutil
import stat
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

DIENST, CLI_GRUPPE, CODEX, AGY = "apiai", "apiai-cli", "apiai-codex", "apiai-agy"
DROPIN = "zzz-apiai.conf"
VORLAGEN = Path(__file__).resolve().parent
KONTO_FORM = re.compile(r"[a-z][a-z0-9]{1,31}")          # wie codex-als-dienst und codex_konten
UNIT_FORM = re.compile(r"[a-z][a-z0-9-]{1,60}")
APP_PFADE = ("/opt/api-ai/app", "/opt/agentos/api-ai")   # fest im Wrapper (model_instructions_file)
HEALTH_WARTEN_S = 90.0
HEIME = {DIENST: "/var/lib/api-ai", CODEX: "/var/lib/api-ai-codex", AGY: "/var/lib/apiai-agy"}   # fest in den Wrappern
# Setzt das Drop-in neu bzw. gehoeren nicht dem Dienst: hier zaehlt der alte Pfad nicht.
OHNE_PFADPROBE = {"HOME", "CLI_HOME", "CODEX_HOME", "CODEX_TEXT_HOME", "PATH", "PWD", "OLDPWD", "SHELL",
                  "INVOCATION_ID", "JOURNAL_STREAM", "SYSTEMD_EXEC_PID", "MEMORY_PRESSURE_WATCH"}


class Abgelehnt(RuntimeError):
    """Vorpruefung: nichts geaendert."""


class Gescheitert(RuntimeError):
    """Ein Schritt ging nicht durch."""


def _lauf(befehl: List[str], **k) -> subprocess.CompletedProcess:
    return subprocess.run(befehl, capture_output=True, text=True, timeout=k.pop("timeout", 300), **k)


def _health(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as r:
            return r.status == 200 and json.loads(r.read(1_000_000)).get("status") == "healthy"
    except Exception:                                        # noqa: BLE001 - nicht erreichbar heisst nicht gesund
        return False


@dataclass
class Dienstbenutzer:
    unit: str
    app: str = APP_PFADE[1]
    konto: str = "haupt"
    port: int = 8000
    agy: bool = False
    wurzel: Path = Path("/")                                # nur Tests legen einen Unterbaum fest
    lauf: Callable[..., subprocess.CompletedProcess] = _lauf
    health: Callable[[int], bool] = _health
    besitz: Callable[..., None] = field(default=lambda p, u, g: os.chown(p, u, g, follow_symlinks=False))
    warten: Callable[[float], None] = time.sleep

    # --- Orte ------------------------------------------------------------------

    def ort(self, pfad: str) -> Path:
        return self.wurzel / pfad.lstrip("/")

    @property
    def zustand(self) -> Path:
        return self.ort("/var/lib/api-ai")

    @property
    def cli(self) -> Path:
        return self.ort("/var/lib/api-ai-cli")

    @property
    def codex_basis(self) -> Path:
        return self.ort("/var/lib/api-ai-codex")

    @property
    def konto_home(self) -> Path:
        return self.codex_basis / "konten" / self.konto

    @property
    def programme(self) -> Path:
        return self.ort("/usr/local/lib/api-ai")

    @property
    def wrapper(self) -> Path:
        return self.ort("/usr/local/libexec/api-ai")

    @property
    def sudoers(self) -> Path:
        return self.ort("/etc/sudoers.d/api-ai")

    @property
    def dropin(self) -> Path:
        return self.ort(f"/etc/systemd/system/{self.unit}.service.d/{DROPIN}")

    @property
    def sicherung(self) -> Path:
        return self.ort("/var/lib/api-ai-sicherung/dienstbenutzer.json")

    # --- Hilfen ----------------------------------------------------------------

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

    @staticmethod
    def _anlegen(pfad: Path) -> None:
        """Legt fehlende Ordner mit 0755 an. Unter umask 077 waeren sie sonst fuer die Dienstbenutzer zu."""
        for p in [*reversed(pfad.parents), pfad]:
            if not p.exists():
                p.mkdir()
                p.chmod(0o755)

    def ordner(self, pfad: Path, rechte: int, benutzer: str, gruppe: str) -> None:
        if pfad.is_symlink():
            raise Gescheitert(f"{pfad} ist ein Verweis")
        self._anlegen(pfad)
        self.besitz(pfad, self.uid(benutzer), self.gid(gruppe))
        pfad.chmod(rechte)

    def datei(self, ziel: Path, inhalt: bytes, rechte: int, benutzer: str = "root", gruppe: str = "root") -> None:
        """Neben dem Ziel schreiben und umbenennen; nie eine halbe Datei am Ziel."""
        self._anlegen(ziel.parent)
        neu = ziel.with_name(f".{ziel.name}.neu")
        neu.unlink(missing_ok=True)
        fd = os.open(neu, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(inhalt)
        self.besitz(neu, self.uid(benutzer), self.gid(gruppe))
        neu.chmod(rechte)
        os.replace(neu, ziel)

    # --- einrichten --------------------------------------------------------------

    def einrichten(self, codex_fassung: Optional[str] = None) -> None:
        for werkzeug in ("sudo", "visudo", "useradd", "groupadd", "npm"):
            if not shutil.which(werkzeug):
                raise Abgelehnt(f"{werkzeug} fehlt auf der Box")
        if not self.ort("/usr/bin/node").exists():
            raise Abgelehnt("/usr/bin/node fehlt, der Wrapper startet codex genau damit")
        fassung = codex_fassung or self._fassung_der_box()
        if not re.fullmatch(r"\d+\.\d+\.\d+", fassung or ""):
            raise Abgelehnt(f"codex-Fassung unklar: {fassung}")
        for name, heim in HEIME.items():
            try:
                ist = pwd.getpwnam(name).pw_dir
            except KeyError:
                continue
            if ist != heim and (name != AGY or self.agy):
                raise Abgelehnt(f"{name} gibt es schon mit dem Home {ist}, der Wrapper erwartet {heim}")
        if self.agy and not (self.programme / "agy").is_file():
            raise Abgelehnt(f"{self.programme}/agy fehlt")
        self._benutzer()
        self.ordner(self.cli, 0o2770, "root", CLI_GRUPPE)
        for name in ("arbeit", "eingang"):
            self.ordner(self.cli / name, 0o2750, DIENST, CLI_GRUPPE)
        self.ordner(self.codex_basis, 0o710, CODEX, CLI_GRUPPE)
        self.ordner(self.codex_basis / "konten", 0o710, CODEX, CLI_GRUPPE)
        self.ordner(self.konto_home, 0o710, CODEX, CLI_GRUPPE)
        self.ordner(self.konto_home / "generated_images", 0o2750, CODEX, CLI_GRUPPE)
        if self.agy:
            self.ordner(self.ort("/var/lib/apiai-agy"), 0o700, AGY, AGY)
            self.ordner(self.ort("/var/lib/apiai-agy/arbeit"), 0o2750, AGY, CLI_GRUPPE)
        self._codex_kopie(fassung)
        for name in self._wrapper_namen():
            self.datei(self.wrapper / name, (VORLAGEN / name).read_bytes(), 0o755)
        self._sudoers_setzen()

    def _wrapper_namen(self) -> List[str]:
        return ["codex-als-dienst"] + (["agy-als-dienst"] if self.agy else [])

    def _fassung_der_box(self) -> str:
        """Fassung der auf der Box installierten codex-CLI; nur gelesen, nicht ausgefuehrt."""
        paket = self.ort(self.ruf("npm", "root", "-g")) / "@openai" / "codex" / "package.json"
        try:
            return str(json.loads(paket.read_text())["version"])
        except (OSError, ValueError, KeyError):
            raise Abgelehnt("keine codex-CLI auf der Box gefunden, --codex-fassung angeben") from None

    def _benutzer(self) -> None:
        def gibt_es(art, name) -> bool:
            try:
                art(name)
                return True
            except KeyError:
                return False
        if not gibt_es(grp.getgrnam, CLI_GRUPPE):
            self.ruf("groupadd", "--system", CLI_GRUPPE)
        for name, heim in HEIME.items():
            if name == AGY and not self.agy:
                continue
            if not gibt_es(pwd.getpwnam, name):
                self.ruf("useradd", "--system", "--user-group", "--home-dir", heim, "--no-create-home",
                         "--shell", "/usr/sbin/nologin", name)
            self.ruf("usermod", "-aG", CLI_GRUPPE, name)

    def _codex_kopie(self, fassung: str) -> None:
        """Root-eigene Programmkopie wie am Kern (#3165). Die CLI der Agenten bleibt unberuehrt."""
        ziel = self.programme / "codex"
        try:
            if json.loads((ziel / "package.json").read_text()).get("version") == fassung:
                return
        except (OSError, ValueError):
            pass
        self.ordner(self.programme, 0o755, "root", "root")
        neu = self.programme / f"codex-npm.{fassung}.{int(time.time())}"
        neu.mkdir(mode=0o755)
        self.ruf("npm", "install", "--global", "--prefix", str(neu), "--ignore-scripts", "--no-fund", "--no-audit",
                 f"@openai/codex@{fassung}", timeout=900)
        self.ruf("chmod", "-R", "a+rX,go-w", str(neu))
        verweis = self.programme / "codex.neu"
        verweis.unlink(missing_ok=True)
        verweis.symlink_to(neu / "lib/node_modules/@openai/codex")
        os.replace(verweis, ziel)

    def _sudoers_text(self) -> str:
        zeilen = (VORLAGEN / "sudoers-api-ai-konten").read_text().splitlines(keepends=True)
        return "".join(z for z in zeilen if self.agy or f"({AGY})" not in z)

    def _sudoers_setzen(self) -> None:
        # Erst ausserhalb von sudoers.d pruefen: Eine kaputte Datei dort sperrt sudo fuer alle.
        probe = self.sicherung.parent / "sudoers.probe"
        self.ordner(self.sicherung.parent, 0o700, "root", "root")
        self.datei(probe, self._sudoers_text().encode(), 0o440)
        try:
            self.ruf("visudo", "-cf", str(probe))
        finally:
            probe.unlink(missing_ok=True)
        self.datei(self.sudoers, self._sudoers_text().encode(), 0o440)

    # --- umschalten ----------------------------------------------------------------

    def dropin_text(self) -> str:
        zeilen = [
            "# #6832: geschrieben von deploy/apiai/dienstbenutzer.py. Rueckweg: dienstbenutzer.py zurueck",
            "[Service]",
            f"User={DIENST}", f"Group={DIENST}", f"SupplementaryGroups={CLI_GRUPPE}",
            "Environment=HOME=/var/lib/api-ai", "Environment=CLI_HOME=/var/lib/api-ai",
            "Environment=API_AI_CLI_WRAPPER_DIR=/usr/local/libexec/api-ai",
            f"Environment=CODEX_RUN_AS_USER={CODEX}", "Environment=CODEX_HOME=/var/lib/api-ai-codex",
            f"Environment=API_AI_CODEX_KONTEN={self.konto}",
        ]
        if self.agy:
            zeilen.append(f"Environment=AGY_RUN_AS_USER={AGY}")
        schreibbar = ["/var/lib/api-ai", "/var/lib/api-ai-cli", "/var/lib/api-ai-codex", "/tmp"]
        if self.agy:
            schreibbar.insert(3, "/var/lib/apiai-agy")
        zeilen += ["ProtectSystem=strict", "ProtectHome=read-only", f"ReadWritePaths={' '.join(schreibbar)}",
                   "PrivateTmp=no"]
        return "\n".join(zeilen) + "\n"

    def umgebung(self, pid: int) -> dict:
        """Umgebung des laufenden Dienstes. Werte verlassen diese Klasse nie."""
        try:
            roh = self.ort(f"/proc/{pid}/environ").read_bytes()
        except OSError:
            return {}
        return dict(z.decode(errors="replace").split("=", 1) for z in roh.split(b"\0") if b"=" in z)

    def _prozesse(self) -> List[tuple]:
        """(pid, uid, Programm samt Argumenten, cgroup) aller Prozesse."""
        aus = []
        for p in self.ort("/proc").glob("[0-9]*"):
            try:
                befehl = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
                aus.append((int(p.name), p.stat().st_uid, befehl, (p / "cgroup").read_text()))
            except (OSError, ValueError):
                continue
        return aus

    def vorpruefung(self, anmeldung: str, codex_home: Path) -> None:
        if self.dropin.exists() or self.sicherung.exists():
            raise Abgelehnt("schon umgeschaltet (Drop-in oder Sicherung vorhanden)")
        if self.zeigt("LoadState") != "loaded" or self.zeigt("ActiveState") != "active":
            raise Abgelehnt(f"{self.unit} laeuft nicht")
        if self.zeigt("User") not in ("", "root"):
            raise Abgelehnt(f"{self.unit} laeuft schon als {self.zeigt('User')}")
        if not self.health(self.port):
            raise Abgelehnt("Health ist schon vorher nicht gruen")
        for pfad in [self.sudoers, self.konto_home] + [self.wrapper / n for n in self._wrapper_namen()]:
            if not pfad.exists():
                raise Abgelehnt(f"{pfad} fehlt, zuerst `einrichten`")
        if not self.zustand.is_dir() or self.zustand.is_symlink():
            raise Abgelehnt(f"{self.zustand} ist kein Ordner")
        pid = int(self.zeigt("MainPID") or 0)
        umg = self.umgebung(pid)
        if not umg:
            raise Abgelehnt("Umgebung des Dienstes nicht lesbar")
        for name in ("API_STATE_DIR", "VERBRAUCH_DIR", "COST_TRACKER_DATA_DIR", "CLAUDE_CONFIG_DIR"):
            wert = umg.get(name, "").rstrip("/")
            if wert and wert != "/var/lib/api-ai" and not wert.startswith("/var/lib/api-ai/"):
                # Nur der Name, nie der Wert: Was dort liegt, waere fuer apiai nicht schreibbar.
                raise Abgelehnt(f"{name} liegt nicht unter /var/lib/api-ai")
        if not umg.get("CLAUDE_CONFIG_DIR") and (self.ort("/root/.claude/.credentials.json")).exists():
            raise Abgelehnt("Claude-Anmeldung liegt unter /root/.claude, CLAUDE_CONFIG_DIR ist nicht gesetzt")
        if umg.get("AGY_RUN_AS_USER") and not self.agy:
            raise Abgelehnt("die Instanz nutzt agy, also mit --agy einrichten und umschalten")
        unlesbar = self._fuer_dienst_unlesbar(umg)
        if unlesbar:
            raise Abgelehnt(f"fuer {DIENST} nicht lesbar, Rechte vorher setzen: {', '.join(unlesbar)}")
        eigene = f"/{self.unit}.service"
        for p, _, befehl, gruppe in self._prozesse():
            programm = re.search(r"(?:^|[/ ])(codex|agy|claude)(?:\.js)?(?: |$)", befehl)
            if not programm:
                continue
            if eigene in gruppe:
                raise Abgelehnt(f"{self.unit} arbeitet gerade ({programm.group(1)}), spaeter erneut")
            if anmeldung == "verschieben" and programm.group(1) == "codex" \
                    and self._codex_home_von(p) == codex_home:
                raise Abgelehnt("ein anderer codex-Prozess benutzt dieselbe Anmeldung, also --anmeldung neu")
        if anmeldung == "verschieben":
            if (self.konto_home / "auth.json").exists():
                raise Abgelehnt("das Konto hat schon eine Anmeldung")
            if self._neueste_anmeldung(codex_home) is None:
                raise Abgelehnt(f"keine Anmeldung in {codex_home}, also --anmeldung neu")

    def _fuer_dienst_unlesbar(self, umg: dict) -> List[str]:
        """Namen der Variablen, deren Datei oder Ordner es gibt, die `apiai` aber nicht lesen darf: Schluesseldateien,
        Dienstausweis, Medienwurzeln. Was unter /var/lib/api-ai liegt, bekommt der Dienst beim Umschalten selbst.
        Genannt werden nur Namen."""
        aus = []
        for name, wert in sorted(umg.items()):
            if name in OHNE_PFADPROBE:
                continue
            for teil in re.split(r"[:,]", wert):
                teil = teil.strip()
                if not teil.startswith("/") or (teil.rstrip("/") + "/").startswith("/var/lib/api-ai/"):
                    continue
                if self.ort(teil).exists() and not self._darf(DIENST, "test", "-r", teil):
                    aus.append(name)
                    break
        return aus

    def _codex_home_von(self, pid: int) -> Optional[Path]:
        umg = self.umgebung(pid)
        if umg.get("CODEX_HOME"):
            return self.ort(umg["CODEX_HOME"].rstrip("/"))
        return self.ort(f"{umg['HOME'].rstrip('/')}/.codex") if umg.get("HOME") else None

    def _neueste_anmeldung(self, codex_home: Path) -> Optional[Path]:
        """auth.json des Haupt-Homes oder des Text-Homes. Hat codex beim Erneuern den Verweis im Text-Home durch
        eine Datei ersetzt, gilt nur die neuere; die andere hat ein verbrauchtes Refresh-Token."""
        kandidaten = [codex_home / "auth.json", codex_home.with_name(codex_home.name + "-text") / "auth.json"]
        echte = [k for k in kandidaten if k.is_file() and not k.is_symlink()]
        return max(echte, key=lambda k: k.stat().st_mtime) if echte else None

    def umschalten(self, anmeldung: str, codex_home: str = "/root/.codex") -> None:
        heim = self.ort(codex_home.rstrip("/"))
        self.vorpruefung(anmeldung, heim)
        bestand = []
        for p in [self.zustand, *sorted(self.zustand.rglob("*"))]:
            s = p.lstat()
            if s.st_nlink > 1 and stat.S_ISREG(s.st_mode):
                raise Abgelehnt(f"{p} hat mehrere harte Verweise")
            bestand.append([str(p.relative_to(self.zustand)), s.st_uid, s.st_gid, stat.S_IMODE(s.st_mode)])
        stand = {"unit": self.unit, "konto": self.konto, "port": self.port, "codex_home": str(heim),
                 "anmeldung": None, "bestand": bestand, "zeit": int(time.time())}
        self.ordner(self.sicherung.parent, 0o700, "root", "root")
        self.datei(self.sicherung, json.dumps(stand).encode(), 0o600)
        try:
            self.ruf("systemctl", "stop", f"{self.unit}.service")
            if anmeldung == "verschieben":
                quelle = self._neueste_anmeldung(heim)
                if quelle is None:
                    raise Gescheitert("Anmeldung ist inzwischen weg")
                s = quelle.stat()
                # Vor dem Verschieben vermerken: Bricht es dazwischen ab, weiss der Rueckweg, wohin sie gehoert.
                stand["anmeldung"] = [s.st_uid, s.st_gid, stat.S_IMODE(s.st_mode)]
                self.datei(self.sicherung, json.dumps(stand).encode(), 0o600)
                self._anmeldung_verschieben(quelle, self.konto_home / "auth.json", self.uid(CODEX), self.gid(CODEX),
                                            0o600)
            self._besitz_dienst()
            self.datei(self.dropin, self.dropin_text().encode(), 0o644)
            self._starten()
            rot = [f"{p}: {h}" for ok, p, h in self.pruefen() if not ok]
            if rot:
                raise Gescheitert("Pruefung rot: " + "; ".join(rot))
        except Exception as e:                               # noqa: BLE001 - jeder Fehler fuehrt zurueck
            self.zurueck()                                   # wirft selbst, wenn auch das scheitert
            raise Gescheitert(f"{e}. Zurueckgerollt, Dienst laeuft wie vorher.") from e

    def _anmeldung_verschieben(self, quelle: Path, ziel: Path, uid: int, gid: int, rechte: int) -> None:
        """Ueber Dateisysteme hinweg: erst vollstaendig ans Ziel, dann die Quelle weg. Der Dienst steht."""
        zeit = quelle.lstat()
        if not stat.S_ISREG(zeit.st_mode):
            # Beim Rueckweg gehoert der Ordner apiai-codex: root folgt dort keinem Verweis.
            raise Gescheitert("Anmeldung ist keine gewoehnliche Datei")
        neu = ziel.with_name(".auth.json.neu")
        neu.unlink(missing_ok=True)
        fd = os.open(neu, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(quelle.read_bytes())
            f.flush()
            os.fsync(f.fileno())
        os.utime(neu, ns=(zeit.st_atime_ns, zeit.st_mtime_ns))
        self.besitz(neu, uid, gid)
        neu.chmod(rechte)
        os.replace(neu, ziel)
        quelle.unlink()

    def _besitz_dienst(self) -> None:
        uid, gid = self.uid(DIENST), self.gid(DIENST)
        for p in [self.zustand, *self.zustand.rglob("*")]:
            self.besitz(p, uid, gid)
        self.zustand.chmod(0o750)

    def _starten(self) -> None:
        self.ruf("systemctl", "daemon-reload")
        self.ruf("systemctl", "start", f"{self.unit}.service")
        ende = HEALTH_WARTEN_S
        while ende > 0:
            if self.health(self.port):
                return
            self.warten(3)
            ende -= 3
        raise Gescheitert("Health nach dem Start nicht gruen")

    # --- zurueck ---------------------------------------------------------------------

    def zurueck(self) -> None:
        if not self.sicherung.exists():
            raise Abgelehnt("keine Sicherung, es wurde nicht umgeschaltet")
        stand = json.loads(self.sicherung.read_text())
        if stand["unit"] != self.unit:
            raise Abgelehnt(f"die Sicherung gehoert zu {stand['unit']}")
        self.konto, self.port = stand["konto"], stand["port"]
        self.ruf("systemctl", "stop", f"{self.unit}.service")
        self.dropin.unlink(missing_ok=True)
        konto_anmeldung = self.konto_home / "auth.json"
        if stand["anmeldung"] and konto_anmeldung.exists():
            heim = Path(stand["codex_home"])
            uid, gid, rechte = stand["anmeldung"]
            self._anmeldung_verschieben(konto_anmeldung, heim / "auth.json", uid, gid, rechte)
        vorher = {name: rest for name, *rest in stand["bestand"]}
        wurzel_uid, wurzel_gid, _ = vorher["."]
        for p in [self.zustand, *self.zustand.rglob("*")]:
            # Was erst danach entstand, gehoert wie der Ordner selbst.
            uid, gid, rechte = vorher.get(str(p.relative_to(self.zustand)), (wurzel_uid, wurzel_gid, None))
            self.besitz(p, uid, gid)
            if rechte is not None and not p.is_symlink():
                p.chmod(rechte)
        self._starten()
        self.sicherung.unlink()

    # --- pruefen -----------------------------------------------------------------------

    def _darf(self, benutzer: str, *befehl: str) -> bool:
        return self.lauf(["runuser", "-u", benutzer, "--", *befehl]).returncode == 0

    def pruefen(self) -> List[tuple]:
        aus: List[tuple] = []

        def punkt(name: str, gut: bool, hinweis: str = "") -> None:
            aus.append((bool(gut), name, "" if gut else hinweis))

        def rechte(pfad: Path, soll: int, benutzer: str, gruppe: str) -> None:
            try:
                s = pfad.lstat()
                ist = (oct(stat.S_IMODE(s.st_mode)), pwd.getpwuid(s.st_uid).pw_name, grp.getgrgid(s.st_gid).gr_name)
            except (OSError, KeyError) as e:
                punkt(f"rechte {pfad}", False, type(e).__name__)
                return
            punkt(f"rechte {pfad}", ist == (oct(soll), benutzer, gruppe), f"ist {' '.join(ist)}")

        punkt("unit benutzer", self.zeigt("User") == DIENST, f"User={self.zeigt('User') or 'root'}")
        pid = int(self.zeigt("MainPID") or 0)
        uids = {u for _, u, _, g in self._prozesse() if f"/{self.unit}.service" in g}
        punkt("prozesse", pid > 0 and uids and 0 not in uids, "ein Prozess des Dienstes laeuft als root")
        punkt("health", self.health(self.port), "nicht healthy")
        rechte(self.zustand, 0o750, DIENST, DIENST)
        rechte(self.cli, 0o2770, "root", CLI_GRUPPE)
        rechte(self.cli / "arbeit", 0o2750, DIENST, CLI_GRUPPE)
        rechte(self.cli / "eingang", 0o2750, DIENST, CLI_GRUPPE)
        rechte(self.konto_home, 0o710, CODEX, CLI_GRUPPE)
        rechte(self.sudoers, 0o440, "root", "root")
        fremd = []
        for p in self.zustand.rglob("*"):
            try:
                if p.lstat().st_uid != self.uid(DIENST):
                    fremd.append(p)
            except FileNotFoundError:                        # der Dienst laeuft und raeumt auf
                continue
        punkt("zustand besitz", not fremd, f"{len(fremd)} Eintraege gehoeren nicht {DIENST}")
        for name in self._wrapper_namen():
            rechte(self.wrapper / name, 0o755, "root", "root")
            try:
                gleich = hashlib.sha256((self.wrapper / name).read_bytes()).digest() == \
                    hashlib.sha256((VORLAGEN / name).read_bytes()).digest()
            except OSError:
                gleich = False
            punkt(f"wrapper {name}", gleich, "weicht vom ausgelieferten Stand ab")
        # Trennung: keiner der beiden Benutzer kommt an root-Daten, codex nicht an die Schluessel des Dienstes.
        for wer in (DIENST, CODEX):
            punkt(f"{wer} liest /root nicht", not self._darf(wer, "ls", "/root"), "darf /root auflisten")
            punkt(f"{wer} liest .env nicht", not self._darf(wer, "cat", f"{self.app}/.env"), "darf die .env lesen")
        punkt("codex liest Dienstumgebung nicht", not self._darf(CODEX, "cat", f"/proc/{pid}/environ"),
              "darf die Umgebung des Dienstes lesen")
        punkt("codex liest Zustand nicht", not self._darf(CODEX, "ls", "/var/lib/api-ai"), "darf den Zustand lesen")
        punkt("codex liest Anweisung", self._darf(CODEX, "test", "-r",
                                                  f"{self.app}/ai/data/codex_text_anweisung.md"), "nicht lesbar")
        r = self.lauf(["runuser", "-u", DIENST, "--", "sudo", "-n", "-u", CODEX,
                       "/usr/local/libexec/api-ai/codex-als-dienst", self.konto, "text", "--version"])
        punkt("codex startet ueber den Wrapper", r.returncode == 0, (r.stderr or "").strip()[-160:])
        return aus


def _argumente(argv: Optional[List[str]]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="api-ai als Dienstbenutzer betreiben (#6832)")
    p.add_argument("schritt", choices=("einrichten", "umschalten", "pruefen", "zurueck"))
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
        # Liegt die Sicherung noch, ist auch der Rueckweg nicht durchgelaufen.
        return 4 if a.schritt != "einrichten" and d.sicherung.exists() else 3
    print(f"{a.schritt}: fertig")
    return 0


if __name__ == "__main__":
    sys.exit(main())
