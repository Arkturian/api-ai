"""Aufraeumen im Takt (Projekt 39, Paket 6701/I21; ersetzt #4410).

`narrate_jobs.aufraeumen()` war gebaut und getestet, lief aber nie. Jetzt
laeuft ein Durchgang kurz nach dem Start und danach alle 24 h, in jedem
Worker angestossen, aber hinter einer Dateisperre: Es raeumt immer nur einer.

Ein Durchgang:
  * Auftraege aelter als narrate_jobs.TTL_DAYS -> Grabstein, Nebendateien weg;
  * Bildkopien fuer CLI-Vision, die nach einem Abbruch liegen blieben
    (`vision-<user>`, `.aiapi-neutral/.vision`, `/tmp/vision-privat-*`), aelter als 1 h;
  * Akten privater Auftraege (privat_auftrag) aelter als 7 Tage;
  * im Dienstmodus Eingang und Arbeitsordner der CLIs (`cli_dienst.eingang()`,
    `cli_dienst.arbeit()`, #7522), aelter als 1 h: Bildkopien und Arbeitsordner,
    die nach einem harten Abbruch liegen blieben.
Geloescht wird nur unterhalb dieser Ordner, nie Ordner ausserhalb.
"""
from __future__ import annotations

import asyncio
import fcntl
import glob
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

logger = logging.getLogger("api-ai.aufraeumen")

TAKT_S = 24 * 3600
ERSTER_LAUF_S = 120
VISION_MAX_ALTER_S = 3600
AKTEN_MAX_ALTER_S = 7 * 86400


def _staat() -> Path:
    return Path(os.getenv("API_STATE_DIR") or "/var/lib/api-ai")


def vision_ordner() -> List[Path]:
    out = [Path(p) for p in glob.glob(str(_staat() / "vision-*"))]
    eigen = (os.getenv("CODEX_VISION_DIR") or "").strip()
    if eigen:
        out.append(Path(eigen))
    try:
        import pwd
        home = os.getenv("CLI_HOME") or pwd.getpwuid(os.getuid()).pw_dir
        out.append(Path(home) / ".aiapi-neutral" / ".vision")
    except Exception as e:
        logger.warning("aufraeumen: CLI-Heim unbekannt (%s)", type(e).__name__)
    return out


def alte_dateien_loeschen(ordner: Iterable[Path], max_alter_s: float, jetzt: float) -> int:
    n = 0
    for o in ordner:
        if not o.is_dir():
            continue
        for p in o.iterdir():
            try:
                if p.is_file() and not p.is_symlink() and jetzt - p.stat().st_mtime > max_alter_s:
                    p.unlink()
                    n += 1
            except OSError as e:
                logger.warning("aufraeumen: %s nicht geloescht (%s)", p.name, type(e).__name__)
    return n


def cli_ordner() -> List[Path]:
    """#7522: Eingang und Arbeitsordner der CLIs, nur im Dienstmodus (sonst gibt es sie nicht).
    Nur absolute Pfade unterhalb von / (ReviewCodex 37930: "/" wurde sonst zu Path("."))."""
    from ai.services import cli_dienst
    if not cli_dienst.aktiv():
        return []
    out = []
    for roh in (cli_dienst.eingang(), cli_dienst.arbeit()):
        p = Path(roh) if roh else None
        if p is None or not p.is_absolute() or p == Path("/"):
            logger.error("aufraeumen: CLI-Ordner ungueltig, uebersprungen")
            continue
        out.append(p)
    return out


def _juengste_aenderung(p: Path, jetzt: float) -> float:
    """mtime eines Eintrags; bei einem Ordner die juengste darin (ohne Verweisen zu folgen).
    Laesst sich etwas nicht lesen, gilt der Eintrag als frisch (ReviewCodex 37930): lieber
    einen Rest einen Tag laenger als eine laufende Datei weg."""
    try:
        t = p.lstat().st_mtime
    except OSError as e:
        return _gilt_als_frisch(e, jetzt)
    if p.is_dir() and not p.is_symlink():
        fehler: list = []
        for wurzel, ordner, dateien in os.walk(p, onerror=fehler.append):
            for n in ordner + dateien:
                try:
                    t = max(t, os.lstat(os.path.join(wurzel, n)).st_mtime)
                except OSError as e:
                    return _gilt_als_frisch(e, jetzt)
        if fehler:
            return _gilt_als_frisch(fehler[0], jetzt)
    return t


def _gilt_als_frisch(e: BaseException, jetzt: float) -> float:
    """Fester Hinweis ohne Namen (ReviewCodex 37930 Nachtrag): der Rest bleibt sichtbar."""
    logger.warning("aufraeumen: Eintrag nicht lesbar, bleibt bis zum naechsten Durchgang (%s)", type(e).__name__)
    return jetzt


def alte_eintraege_loeschen(ordner: Iterable[Path], max_alter_s: float, jetzt: float) -> int:
    """Wie alte_dateien_loeschen, nimmt aber auch alte Unterordner ganz weg (Arbeitsordner
    unter arbeit/). Ein Ordner gilt als alt, wenn auch nichts darin juenger ist. Eine Wurzel,
    die selbst ein Verweis ist, wird nicht betreten."""
    n = 0
    for o in ordner:
        if o.is_symlink():
            # Cloud-release 37933: nicht still auslassen, ohne Pfad melden
            logger.error("aufraeumen: CLI-Ordner ist ein Verweis, nicht betreten")
            continue
        if not o.is_dir():
            continue
        try:
            eintraege = list(o.iterdir())
        except OSError as e:
            # Cloud-release 37933: ein Fehler an einer Wurzel bricht den Durchgang nicht ab
            logger.error("aufraeumen: CLI-Ordner nicht lesbar (%s)", type(e).__name__)
            continue
        for p in eintraege:
            try:
                if p.is_symlink() or jetzt - _juengste_aenderung(p, jetzt) <= max_alter_s:
                    continue
                if p.is_dir():
                    shutil.rmtree(p)
                elif p.is_file():
                    p.unlink()
                else:
                    continue
                n += 1
            except OSError as e:
                logger.warning("aufraeumen: Eintrag nicht geloescht (%s)", type(e).__name__)
    return n


def codex_heim_aufraeumen() -> int:
    """#7529: Auffangnetz fuer Abo-Bilder, deren Lauf-Ordner nicht entfernt werden konnte. Im
    Dienstmodus darf apiai unter generated_images nicht loeschen; der Wrapper raeumt als
    CLI-Benutzer auf. 1 heisst angestossen, 0 nichts zu tun oder gescheitert (im Journal)."""
    import subprocess
    from ai.services import cli_dienst
    user = (os.getenv("CODEX_RUN_AS_USER") or "").strip()
    if not (cli_dienst.aktiv() and user):
        return 0
    try:
        r = subprocess.run(cli_dienst.codex_aufraeumen_befehl(user), capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.error("aufraeumen: codex-Heim nicht angestossen (%s)", type(e).__name__)
        return 0
    if r.returncode != 0:
        logger.error("aufraeumen: codex-Heim, Wrapper rc=%s", r.returncode)
        return 0
    return 1


def privat_tmp_loeschen(jetzt: float, wurzel: str = "/tmp") -> int:
    n = 0
    for d in glob.glob(os.path.join(wurzel, "vision-privat-*")):
        try:
            if os.path.isdir(d) and not os.path.islink(d) and jetzt - os.stat(d).st_mtime > VISION_MAX_ALTER_S:
                shutil.rmtree(d)
                n += 1
        except OSError as e:
            logger.warning("aufraeumen: %s nicht geloescht (%s)", os.path.basename(d), type(e).__name__)
    return n


def durchgang(jetzt: Optional[float] = None,
              auftraege: Optional[Callable[[], int]] = None) -> Dict[str, int]:
    """Ein Durchgang, ohne Sperre (die haelt `gesperrt_durchgang`)."""
    from ai.services import narrate_jobs, privat_auftrag
    t = time.time() if jetzt is None else jetzt
    return {
        "grabsteine": (auftraege or (lambda: narrate_jobs.aufraeumen(t)))(),
        "vision_kopien": alte_dateien_loeschen(vision_ordner(), VISION_MAX_ALTER_S, t),
        "vision_privat": privat_tmp_loeschen(t),
        "privat_akten": alte_dateien_loeschen([privat_auftrag._akten_dir()], AKTEN_MAX_ALTER_S, t),
        "cli_reste": alte_eintraege_loeschen(cli_ordner(), VISION_MAX_ALTER_S, t),
        "codex_heim": codex_heim_aufraeumen(),
    }


def gesperrt_durchgang(jetzt: Optional[float] = None) -> Optional[Dict[str, int]]:
    """Durchgang hinter einer Dateisperre. None, wenn gerade ein anderer Worker raeumt."""
    sperre = _staat() / ".aufraeumen.lock"
    sperre.parent.mkdir(parents=True, exist_ok=True)
    with open(sperre, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        try:
            return durchgang(jetzt)
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


async def schleife(erster_lauf_s: float = ERSTER_LAUF_S, takt_s: float = TAKT_S) -> None:
    await asyncio.sleep(erster_lauf_s)
    while True:
        try:
            ergebnis = await asyncio.to_thread(gesperrt_durchgang)
            if ergebnis is not None:
                logger.info("aufraeumen: %s", ergebnis)
        except Exception as e:  # ein Fehler darf den Takt nicht beenden, wird aber gemeldet
            logger.error("aufraeumen: Durchgang gescheitert (%s)", type(e).__name__)
        await asyncio.sleep(takt_s)
