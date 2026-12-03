"""#4794: Anmeldung des Claude-Textwegs mit `claude setup-token` (Entwurf: Issue 4794, Kommentar 17964).

Der Inhaber einer Instanz bestaetigt im Portal seiner Instanz mit seinem eigenen Konto:
Start -> Link -> Code. Daraus entsteht ein langlebiges Token (rund ein Jahr), das nur der
claude-Aufruf der api-ai bekommt, als `CLAUDE_CODE_OAUTH_TOKEN` in seiner eigenen Umgebung.

Ablage im CLAUDE_CONFIG_DIR des Dienstes (Ordner 700, Eigner = Benutzer der Unit):
- `.agentos-oauth-token`             das Token, 600, atomar geschrieben
- `.agentos-oauth-token.ungueltig`   Merker nach einem 401 mit diesem Token
- `.agentos-anmeldung/`              Vorgang (vorgang.json, kurz der Code), 700

Der Vorgang laeuft als eigener Hilfsprozess (`python -m ai.services.claude_anmeldung lauf <id>`),
weil die api-ai mehrere Worker hat: Start und Code koennen in verschiedenen Workern ankommen.
`setup-token` laeuft in einem Wegwerf-Konfigordner. Kein pty-Text geht ins Journal, und
das Token steht nie in einer Antwort oder einem Protokoll.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger("api-ai.claude_anmeldung")

TOKEN_NAME = ".agentos-oauth-token"
MERKER_NAME = ".agentos-oauth-token.ungueltig"
VORGANG_ORDNER = ".agentos-anmeldung"
FRIST_ENV = "CLAUDE_ANMELDUNG_FRIST_S"
FRIST_VORGABE_S = 600
CODE_WARTEN_S = 60
START_WARTEN_S = 30

_TOKEN_RE = re.compile(r"sk-ant-oat\d{2}-[A-Za-z0-9_-]{20,}")
# Im laufenden Strom nur ein abgeschlossenes Token (Trenner danach), nie ein halb gelesenes.
_TOKEN_FERTIG_RE = re.compile(r"sk-ant-oat\d{2}-[A-Za-z0-9_-]{20,}(?=[^A-Za-z0-9_-])")
_LINK_RE = re.compile(r"https://(?:[a-z0-9-]+\.)*(?:claude\.ai|claude\.com|anthropic\.com)/\S*oauth\S*")
_CODE_RE = re.compile(r"[A-Za-z0-9_\-#.~]{8,1024}")
_VORGANG_RE = re.compile(r"[0-9a-f]{16}")
# Jede Steuerfolge wird zu einem Leerzeichen: so klebt das Token nie an Text danach.
_STEUER_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-9;?<>=]*[ -/]*[@-~]|\x1b[@-Z\\-_]|[\x00-\x08\x0b-\x1f\x7f]")
_OFFEN = ("startet", "wartet_auf_code", "code_eingegangen")
# 2.1.330 nach einem falschen Code (am Kern 03.12.): "OAuth error: That code wasn't accepted. …
# Press Enter to retry" -- die CLI laeuft danach weiter, endet also nicht von selbst.
_ABGELEHNT_RE = re.compile(r"OAuth\s*error|Press\s*Enter\s*to\s*retry", re.I)


# ------------------------------------------------------------------ Ablage

def ablage() -> Path:
    return Path(os.getenv("CLAUDE_CONFIG_DIR") or os.path.join(
        os.getenv("HOME") or os.path.expanduser("~"), ".claude"))


def token_pfad() -> Path:
    return ablage() / TOKEN_NAME


def merker_pfad() -> Path:
    return ablage() / MERKER_NAME


def _vorgang_dir() -> Path:
    return ablage() / VORGANG_ORDNER


def _atomar(pfad: Path, text: str) -> None:
    pfad.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=pfad.parent, prefix=f".{pfad.name}.")   # 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, pfad)
        tmp = None
    finally:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def token_lesen() -> Optional[str]:
    """Das Token, wenn eine gueltig geformte Datei liegt; sonst None. Wirft nie."""
    try:
        t = token_pfad().read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return t if _TOKEN_RE.fullmatch(t) else None


def token_schreiben(token: str) -> None:
    if not _TOKEN_RE.fullmatch(token or ""):
        raise ValueError("token_unklar")
    _atomar(token_pfad(), token + "\n")
    try:
        merker_pfad().unlink()
    except FileNotFoundError:
        pass


def token_ungueltig_melden() -> None:
    """Nach einem 401: Merker setzen, aber nur wenn ein Token liegt. Wirft nie."""
    try:
        if token_pfad().exists():
            _atomar(merker_pfad(), datetime.now(timezone.utc).isoformat(timespec="seconds") + "\n")
            logger.warning("claude_anmeldung: Token abgelehnt (401), Weg bis zur neuen Anmeldung nicht_angemeldet")
    except OSError as e:
        logger.warning("claude_anmeldung: Merker nicht geschrieben (%s)", type(e).__name__)


def abmelden() -> bool:
    """Loescht Token und Merker. True, wenn ein Token lag."""
    lag = False
    for p in (token_pfad(), merker_pfad()):
        try:
            p.unlink()
            lag = lag or p.name == TOKEN_NAME
        except FileNotFoundError:
            pass
    return lag


def zustand() -> Optional[dict]:
    """Zustand der Token-Anmeldung fuer /ai/wege, None ohne Tokendatei (dann gilt .credentials.json)."""
    p = token_pfad()
    try:
        st = p.stat()
        roh = p.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    except PermissionError:
        return {"zustand": "fehler", "grund": "anmeldung_nicht_lesbar", "art": "token"}
    except OSError:
        return {"zustand": "fehler", "grund": "anmeldung_nicht_pruefbar", "art": "token"}
    seit = datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(timespec="seconds")
    if not _TOKEN_RE.fullmatch(roh):
        return {"zustand": "fehler", "grund": "token_unklar", "art": "token", "seit": seit}
    try:
        if merker_pfad().stat().st_mtime >= st.st_mtime:
            return {"zustand": "nicht_angemeldet", "grund": "token_ungueltig", "art": "token", "seit": seit}
    except FileNotFoundError:
        pass
    except OSError:
        return {"zustand": "fehler", "grund": "anmeldung_nicht_pruefbar", "art": "token", "seit": seit}
    return {"zustand": "angemeldet", "art": "token", "seit": seit}


def mtime() -> Optional[float]:
    try:
        return token_pfad().stat().st_mtime
    except OSError:
        return None


# ------------------------------------------------------------------ Vorgang

class AnmeldungFehler(Exception):
    def __init__(self, status: int, code: str, **extra):
        super().__init__(code)
        self.status, self.code, self.extra = status, code, extra


def _frist_s() -> int:
    try:
        return max(60, min(3600, int(os.getenv(FRIST_ENV) or FRIST_VORGABE_S)))
    except ValueError:
        return FRIST_VORGABE_S


def _vorgang_lesen() -> dict:
    try:
        d = json.loads((_vorgang_dir() / "vorgang.json").read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


@contextlib.contextmanager
def _sperre():
    """Eine Sperre fuer jedes Lesen-Aendern-Schreiben von vorgang.json, ueber Worker und
    Hilfsprozesse hinweg. Sonst schreibt ein beendeter Helfer seinen alten Stand ueber den
    eben angelegten neuen Vorgang (Release-Suite 03.12., 409 vorgang_ersetzt)."""
    _vorgang_dir().mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(_vorgang_dir() / ".vorgang.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _vorgang_schreiben(d: dict) -> None:
    with _sperre():
        _atomar(_vorgang_dir() / "vorgang.json", json.dumps(d, ensure_ascii=False))


def _vorgang_setzen(vid: str, **neu) -> None:
    with _sperre():
        d = _vorgang_lesen()
        if d.get("vorgang") != vid:
            return                          # ein neuerer Vorgang hat uebernommen
        d.update(neu)
        _atomar(_vorgang_dir() / "vorgang.json", json.dumps(d, ensure_ascii=False))


def _ist_helfer(pid) -> bool:
    try:
        with open(f"/proc/{int(pid)}/cmdline", "rb") as f:
            return b"ai.services.claude_anmeldung" in f.read()
    except (OSError, ValueError, TypeError):
        return False


def _helfer_beenden(d: dict) -> None:
    pid = d.get("pid")
    if pid and _ist_helfer(pid):
        try:
            os.kill(int(pid), signal.SIGTERM)
        except OSError:
            pass


def _frist_vorbei(d: dict) -> bool:
    try:
        return datetime.fromisoformat(str(d.get("frist_bis")).replace("Z", "+00:00")) < datetime.now(timezone.utc)
    except (TypeError, ValueError):
        return True


def stand() -> dict:
    """Oeffentlicher Stand des Vorgangs: nie Code, nie Token; den Link nur solange er gilt."""
    d = _vorgang_lesen()
    if not d:
        return {"vorgang": None, "zustand": "keiner"}
    z = d.get("zustand")
    if z in ("startet", "wartet_auf_code") and _frist_vorbei(d):
        z = "abgelaufen"
    aus = {"vorgang": d.get("vorgang"), "zustand": z, "frist_bis": d.get("frist_bis"),
           "geaendert_am": d.get("geaendert_am")}
    if z == "wartet_auf_code":
        aus["link"] = d.get("link")
    if d.get("grund") and z not in ("wartet_auf_code", "angemeldet"):
        aus["grund"] = d.get("grund")
    return aus


def _jetzt_z() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def starten() -> dict:
    """Startet einen neuen Vorgang (ein offener wird beendet) und wartet auf den Link."""
    if not shutil.which("claude"):
        raise AnmeldungFehler(503, "claude_fehlt")
    alt = _vorgang_lesen()
    if alt:
        _helfer_beenden(alt)
    vid = secrets.token_hex(8)
    frist = datetime.fromtimestamp(time.time() + _frist_s(), timezone.utc).isoformat(timespec="seconds")
    try:
        _vorgang_dir().mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(_vorgang_dir(), 0o700)
        for p in _vorgang_dir().glob("code*"):
            p.unlink()
        _vorgang_schreiben({"vorgang": vid, "zustand": "startet", "pid": None,
                            "frist_bis": frist.replace("+00:00", "Z"), "geaendert_am": _jetzt_z()})
    except OSError as e:
        logger.error("claude_anmeldung: Ablage nicht schreibbar (%s)", type(e).__name__)
        raise AnmeldungFehler(503, "ablage_nicht_schreibbar")
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN")}
    wurzel = Path(__file__).resolve().parents[2]
    p = subprocess.Popen([sys.executable, "-m", "ai.services.claude_anmeldung", "lauf", vid],
                         cwd=str(wurzel), env=env, start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    threading.Thread(target=p.wait, daemon=True).start()        # kein Zombie im Worker
    _vorgang_setzen(vid, pid=p.pid)
    ende = time.monotonic() + START_WARTEN_S
    while time.monotonic() < ende:
        d = _vorgang_lesen()
        if d.get("vorgang") != vid:
            raise AnmeldungFehler(409, "vorgang_ersetzt")
        if d.get("zustand") != "startet":
            break
        time.sleep(0.2)
    s = stand()
    logger.info("claude_anmeldung: Vorgang %s gestartet, Zustand %s", vid, s.get("zustand"))
    if s.get("zustand") == "startet":
        _helfer_beenden(_vorgang_lesen())
        _vorgang_setzen(vid, zustand="fehler", grund="kein_link")
        raise AnmeldungFehler(504, "kein_link")
    if s.get("zustand") != "wartet_auf_code":
        raise AnmeldungFehler(502, "start_gescheitert", grund=s.get("grund"))
    return s


def code_geben(vid: str, code: str) -> dict:
    if not _VORGANG_RE.fullmatch(vid or ""):
        raise AnmeldungFehler(404, "vorgang_unbekannt")
    code = (code or "").strip()
    if not _CODE_RE.fullmatch(code):
        raise AnmeldungFehler(422, "code_ungueltig")
    d = _vorgang_lesen()
    if d.get("vorgang") != vid:
        raise AnmeldungFehler(404, "vorgang_unbekannt")
    s = stand()
    if s["zustand"] == "abgelaufen":
        raise AnmeldungFehler(410, "vorgang_abgelaufen")
    if s["zustand"] != "wartet_auf_code":
        raise AnmeldungFehler(409, "vorgang_nicht_offen", zustand=s["zustand"])
    try:
        _atomar(_vorgang_dir() / f"code-{vid}", code)
    except OSError:
        raise AnmeldungFehler(503, "ablage_nicht_schreibbar")
    ende = time.monotonic() + CODE_WARTEN_S
    while time.monotonic() < ende:
        d = _vorgang_lesen()
        z = d.get("zustand") if d.get("vorgang") == vid else "ersetzt"
        if z not in ("wartet_auf_code", "code_eingegangen"):
            break
        time.sleep(0.2)
    s = stand()
    logger.info("claude_anmeldung: Vorgang %s nach Code: %s", vid, s.get("zustand"))
    if s["zustand"] == "angemeldet":
        return s
    if s["zustand"] == "code_abgelehnt":
        raise AnmeldungFehler(422, "code_abgelehnt")
    if s["zustand"] == "abgelaufen":
        raise AnmeldungFehler(410, "vorgang_abgelaufen")
    raise AnmeldungFehler(504 if s["zustand"] in _OFFEN else 502, "anmeldung_offen" if s["zustand"] in _OFFEN
                          else "anmeldung_gescheitert", zustand=s["zustand"], grund=s.get("grund"))


def vorgang_beenden() -> None:
    d = _vorgang_lesen()
    if d:
        _helfer_beenden(d)
        if d.get("zustand") in _OFFEN:
            _vorgang_setzen(d.get("vorgang"), zustand="beendet", geaendert_am=_jetzt_z())


# ------------------------------------------------------------------ Hilfsprozess

def _klartext(roh: bytes) -> str:
    return _STEUER_RE.sub(" ", roh.decode("utf-8", "replace"))


def lauf(vid: str) -> int:
    """Faehrt `claude setup-token` in einem pty. Schreibt nur Zustaende, nie Text der CLI."""
    import fcntl
    import pty
    import select
    import struct
    import termios

    def ende(*_a):
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, ende)

    d = _vorgang_lesen()
    if d.get("vorgang") != vid:
        return 1
    frist = time.time() + _frist_s()
    try:
        frist = datetime.fromisoformat(str(d.get("frist_bis")).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        pass
    wegwerf = Path(tempfile.mkdtemp(prefix="cfg-", dir=_vorgang_dir()))
    code_datei = _vorgang_dir() / f"code-{vid}"
    env = {"HOME": str(wegwerf), "CLAUDE_CONFIG_DIR": str(wegwerf), "PATH": os.getenv("PATH") or "/usr/bin:/bin",
           "TERM": "xterm-256color", "NO_COLOR": "1", "LANG": "C.UTF-8"}
    kind, fd = pty.fork()
    if kind == 0:
        try:
            os.execvpe("claude", ["claude", "setup-token"], env)
        finally:
            os._exit(127)
    puffer = b""
    zustand_jetzt = "startet"
    try:
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 60, 2000, 0, 0))
        code_ab = None
        while True:
            jetzt = time.time()
            if zustand_jetzt in ("startet", "wartet_auf_code") and jetzt > frist:
                _vorgang_setzen(vid, zustand="abgelaufen", geaendert_am=_jetzt_z())
                return 0
            if code_ab is not None and jetzt - code_ab > CODE_WARTEN_S + 30:
                _vorgang_setzen(vid, zustand="fehler", grund="kein_token", geaendert_am=_jetzt_z())
                return 0
            r, _, _ = select.select([fd], [], [], 0.3)
            if r:
                try:
                    stueck = os.read(fd, 65536)
                except OSError:
                    stueck = b""
                if not stueck:
                    if zustand_jetzt == "code_eingegangen":
                        tok = _TOKEN_RE.search(_klartext(puffer))
                        if tok:
                            token_schreiben(tok.group(0))
                            _vorgang_setzen(vid, zustand="angemeldet", geaendert_am=_jetzt_z())
                        else:
                            _vorgang_setzen(vid, zustand="code_abgelehnt", geaendert_am=_jetzt_z())
                    else:
                        _vorgang_setzen(vid, zustand="fehler", grund="cli_beendet", geaendert_am=_jetzt_z())
                    return 0
                puffer = (puffer + stueck)[-262144:]
                text = _klartext(puffer)
                if zustand_jetzt == "startet":
                    m = _LINK_RE.search(text)
                    if m and "aste code" in text:
                        zustand_jetzt = "wartet_auf_code"
                        _vorgang_setzen(vid, zustand=zustand_jetzt, link=m.group(0), geaendert_am=_jetzt_z())
                elif zustand_jetzt == "code_eingegangen":
                    tok = _TOKEN_FERTIG_RE.search(text)
                    if tok:
                        token_schreiben(tok.group(0))
                        _vorgang_setzen(vid, zustand="angemeldet", geaendert_am=_jetzt_z())
                        return 0
                    if _ABGELEHNT_RE.search(text):
                        _vorgang_setzen(vid, zustand="code_abgelehnt", geaendert_am=_jetzt_z())
                        return 0
            if zustand_jetzt == "wartet_auf_code" and code_datei.exists():
                try:
                    code = code_datei.read_text(encoding="utf-8").strip()
                finally:
                    try:
                        code_datei.unlink()
                    except OSError:
                        pass
                puffer = b""
                os.write(fd, code.encode("utf-8"))
                time.sleep(0.2)
                os.write(fd, b"\r")
                code = ""
                zustand_jetzt, code_ab = "code_eingegangen", time.time()
                _vorgang_setzen(vid, zustand=zustand_jetzt, link=None, geaendert_am=_jetzt_z())
    finally:
        try:
            os.kill(kind, signal.SIGKILL)
        except OSError:
            pass
        try:
            os.waitpid(kind, 0)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass
        puffer = b""
        shutil.rmtree(wegwerf, ignore_errors=True)
        try:
            code_datei.unlink()
        except OSError:
            pass
        d = _vorgang_lesen()
        if d.get("vorgang") == vid and d.get("zustand") in _OFFEN:
            _vorgang_setzen(vid, zustand="beendet", geaendert_am=_jetzt_z())


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "lauf" and _VORGANG_RE.fullmatch(sys.argv[2]):
        sys.exit(lauf(sys.argv[2]))
    sys.exit(2)
