"""Aufraeumen im Takt (Projekt 39, Paket 6701/I21; ersetzt #4410).

`narrate_jobs.aufraeumen()` war gebaut und getestet, lief aber nie. Jetzt
laeuft ein Durchgang kurz nach dem Start und danach alle 24 h, in jedem
Worker angestossen, aber hinter einer Dateisperre: Es raeumt immer nur einer.

Ein Durchgang:
  * Auftraege aelter als narrate_jobs.TTL_DAYS -> Grabstein, Nebendateien weg;
  * Bildkopien fuer CLI-Vision, die nach einem Abbruch liegen blieben
    (`vision-<user>`, `.aiapi-neutral/.vision`, `/tmp/vision-privat-*`), aelter als 1 h;
  * Akten privater Auftraege (privat_auftrag) aelter als 7 Tage.
Geloescht wird nur unterhalb dieser Ordner und nur Dateien, nie Ordner ausserhalb.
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
