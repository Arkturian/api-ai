"""Welche Modellwege hat diese Instanz? (#3639, Alex 21.11.)

Die Pipeline misst damit vor und nach jedem Lauf, ob jeder genannte Weg da ist.
Ohne Modellaufruf. Nicht im oeffentlichen /health, denn das wuerde zeigen,
welche Abos ein Kunde hat.

`zustand`: fehlt | nicht_angemeldet | angemeldet (vorhanden, unbewiesen) |
ok (letzter echter Aufruf gelang) | kontingent (zeitweise, `bis` falls bekannt)
| fehler.

agy und codex buchen ihre Ausgaenge hier (#3645). Damit zeigt `/ai/wege` auch
dort `ok`, wo der Dienst die Anmeldung nicht lesen darf (#2937), und die Kette
der cloud-api bekommt feste Fehlercodes statt Freitext:

- `cli_fehlt`: nicht installiert oder nicht angemeldet.
- `kontingent`: zeitweise leer, mit `resets_at`, falls die CLI es nennt.

Lehnt der Anbieter den Refresh-Token ab und ist der Zugriffstoken abgelaufen, bleibt
codex `nicht_angemeldet` (grund `refresh_abgelehnt`, `seit`), bis ein Aufruf gelingt oder
eine neue Anmeldung da ist (#6822: auf einer Kundeninstanz 17 Tage unbemerkt).

Die HTTP-Status bleiben, und der alte Wortlaut steht in `hint`, weil die cloud-api
bis zu ihrem Umbau daran erkennt. Gespeichert werden nie Prompt oder Fehlertext.
"""
from __future__ import annotations

import fcntl
import json
import logging
import os
import pwd
import re
import shutil
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

from fastapi import HTTPException

from ai.services import cli_dienst, openai_text

logger = logging.getLogger(__name__)

_AGY_TOKEN = (".gemini", "antigravity-cli", "antigravity-oauth-token")
_CLI_WEGE = ("agy", "codex", "claude")
# Ein Fehlschlag gilt so lange. Danach zaehlt wieder die Anmeldung auf der Platte,
# sonst bliebe ein Weg nach neuer Anmeldung rot, bis zufaellig jemand ihn ruft.
_FEHLER_GILT_S = 3600
_KONTINGENT_OHNE_BIS_GILT_S = 24 * 3600
CLAUDE_HYDROGEN_MAX_ENV = "CLAUDE_ROUTE_HYDROGEN_TAG_MAX"
CLAUDE_HYDROGEN_MAX_VORGABE = 85

# Wortlaute aus dem Journal von arkserver, 07.-21.11.2026.
_QUOTA = re.compile(r"individual quota|resource_exhausted|usage.?limit|rate.?limit|insufficient_quota|"
                    r"quota (?:reached|exceeded)|exhausted your|out of credits", re.I)
_ANMELDUNG = re.compile(r"not logged in|please (?:run|use) .{0,20}login|could not be refreshed|"
                        r"invalid[_ ]grant|unauthorized|token_expired", re.I)
# #6822: Ausdrueckliche Ablehnung des Refresh-Tokens (Wortlaute aus codex 0.177). Enger als
# `_ANMELDUNG`: ein `unauthorized` oder ein Netzfehler kann voruebergehen, diese Ablehnung nicht.
# 401 zaehlt nur als genannter Status, nie als Zahl irgendwo in der Zeile.
_REFRESH_ABGELEHNT = re.compile(r"your refresh token (?:was already used|has expired|was revoked)|"
                                r"could not be refreshed because you have since logged out or signed in to another|"
                                r"failed to refresh token:? status(?:=|: ?| )401\b", re.I)
_SCHON_BENUTZT = re.compile(r"your refresh token was already used", re.I)
# So lange vor der Ablehnung darf ein anderer Lauf die Anmeldung erneuert haben (codex-Frist 300 s, reichlich).
_RENNEN_S = 900
# Fester Text: stderr kann alles Moegliche enthalten. „could not be refreshed“ erkennt auch die cloud-api.
_HINT_ABGELEHNT = "CLI error: access token could not be refreshed, refresh token rejected. Please sign in again."
# agy meldet Anmeldung und Zeitueberschreitung mit demselben Satz.
_UNKLAR = re.compile(r"authentication failed", re.I)
# Formen wie in cloud-api `wieder_ab` (#3128): "Resets in 42h15m28s", "reset after 9h15m42s",
# "try again at Nov 21st, 2026 1:52 PM", "... Nov 19th 7:20 PM", "... 10:25 PM", "... in 3 hours".
_RESET_ANKER = re.compile(r"(?:try again|resets?|reset will occur|available again)\s+(?:at|after|in|on)\s+"
                          r"([^.\n\"]{2,60})", re.I)
_KURZDAUER = re.compile(r"^\s*(?:(\d+)h)?(?:(\d+)m(?!s))?(?:(\d+)s)?(?=\W|$)", re.I)
_RELATIV = re.compile(r"(\d+)\s*(days?|hours?|hrs?|minutes?|mins?)\b", re.I)
_UHR = re.compile(r"\b(\d{1,2}):(\d{2})\s*([AP]M)?\b", re.I)
_DATUM = re.compile(r"\b([A-Za-z]{3})[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b,?(?:\s+(\d{4})\b)?", re.I)
_MONATE = {m: i for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug",
                                       "sep", "oct", "nov", "dec"), start=1)}


def ist_refresh_ablehnung(text: Optional[str]) -> bool:
    return bool(_REFRESH_ABGELEHNT.search(text or ""))


def einordnen(text: str) -> Optional[tuple]:
    """(Fehlercode, Zustand fuer /ai/wege) oder None, wenn es keins von beiden ist."""
    t = text or ""
    if _QUOTA.search(t):
        return "kontingent", "kontingent"
    if _UNKLAR.search(t):
        return "cli_fehlt", "fehler"
    if _ANMELDUNG.search(t) or _REFRESH_ABGELEHNT.search(t):
        return "cli_fehlt", "nicht_angemeldet"
    return None


def resets_aus(text: str, jetzt: Optional[datetime] = None) -> Optional[str]:
    """ISO-8601 aus dem Fehlertext, sonst None. Uhrzeiten sind Ortszeit des Hosts,
    denn die CLI laeuft auf demselben Rechner."""
    anker = _RESET_ANKER.search(text or "")
    if not anker:
        return None
    roh = anker.group(1).strip()
    basis = (jetzt or datetime.now().astimezone()).replace(microsecond=0)

    def lokal(naiv: datetime) -> str:
        # Ohne vorgegebene Zeit rechnet astimezone die Sommerzeit des Zieltags richtig.
        ziel = naiv.replace(tzinfo=basis.tzinfo) if jetzt else naiv.astimezone()
        return ziel.replace(microsecond=0).isoformat()

    try:
        m = _KURZDAUER.match(roh)
        if m and any(m.groups()):
            h, mi, se = (int(x or 0) for x in m.groups())
            return (basis + timedelta(hours=h, minutes=mi, seconds=se)).isoformat()
        uhr = _UHR.search(roh)
        std = mnt = None
        if uhr:
            std, mnt = int(uhr.group(1)), int(uhr.group(2))
            ampm = (uhr.group(3) or "").upper()
            if ampm == "PM" and std < 12:
                std += 12
            elif ampm == "AM" and std == 12:
                std = 0
            if not (0 <= std <= 23 and 0 <= mnt <= 59):
                return None
        # Vor dem Datum: In "1 day 2 hours" saehe "day 2" sonst wie ein Monat aus.
        rel = _RELATIV.findall(roh) if not uhr else []
        if rel:
            sek = {"d": 86400, "h": 3600, "m": 60}
            return (basis + timedelta(seconds=sum(int(z) * sek[e[0].lower()] for z, e in rel))).isoformat()
        datum = _DATUM.search(roh)
        if datum:
            monat = _MONATE.get(datum.group(1).lower())
            if not monat:
                return None
            jahr = int(datum.group(3)) if datum.group(3) else basis.year
            ziel = datetime(jahr, monat, int(datum.group(2)), std or 0, mnt or 0)
            if not datum.group(3) and ziel < basis.replace(tzinfo=None) - timedelta(days=1):
                ziel = ziel.replace(year=jahr + 1)
            return lokal(ziel)
        if uhr:
            ziel = basis.replace(tzinfo=None, hour=std, minute=mnt, second=0)
            if ziel <= basis.replace(tzinfo=None):
                ziel += timedelta(days=1)
            return lokal(ziel)
    except (ValueError, OverflowError, OSError):
        return None
    return None


def _ausgang_pfad(weg: str) -> Path:
    return Path(os.getenv("VERBRAUCH_DIR") or "/var/lib/api-ai/verbrauch") / f"ki_weg_{weg}.json"


def _ausgang_lesen(weg: str) -> dict:
    try:
        d = json.loads(_ausgang_pfad(weg).read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def ausgang(weg: str, art: str, bis: Optional[str] = None) -> None:
    """Bucht den letzten Ausgang. Ein Fehler hier trifft nie den Aufruf."""
    if weg not in _CLI_WEGE:
        return
    neu = {"art": art, "bis": bis, "zeit": time.time(), "schon_benutzt": None}
    if art == "ok":
        neu["letzter_erfolg"] = datetime.now().astimezone().isoformat(timespec="seconds")
    if art in ("ok", "kontingent"):
        neu["refresh"] = None                  # beides belegt: Die Anmeldung gilt.
    _ausgang_schreiben(weg, neu)


def refresh_ablehnung(weg: str, status: int, protokoll: Optional[str],
                      antwort: Optional[str] = None) -> Optional[HTTPException]:
    """#6822: Hat der Anbieter den Refresh-Token abgelehnt? Dann genau eine Buchung und ein fester
    Fehler, sonst None. Aufrufen nur nach einem gescheiterten Lauf.

    `protokoll` ist stderr, `antwort` der Fehler des Anbieters zum Lauf. Begleitzeilen in stderr
    deuten die Ablehnung nicht um. Nennt aber der Anbieter selbst ein leeres Kontingent, kam der
    Lauf an ihm an: Dann gilt die Anmeldung. Weder gespeichert noch ausgegeben wird Text der CLI."""
    texte = [protokoll or "", antwort or ""]
    if weg not in _CLI_WEGE or _QUOTA.search(texte[1]) or not any(_REFRESH_ABGELEHNT.search(t) for t in texte):
        return None
    r = _ausgang_lesen(weg).get("refresh")
    jetzt = time.time()
    seit = r.get("seit") if isinstance(r, dict) else None
    _ausgang_schreiben(weg, {"art": "nicht_angemeldet", "bis": None, "zeit": jetzt,
                             "schon_benutzt": any(_SCHON_BENUTZT.search(t) for t in texte),
                             "refresh": {"seit": seit or jetzt, "zuletzt": jetzt}})
    logger.error("ki_wege: %s lehnt den Refresh-Token ab, neue Anmeldung noetig", weg)
    return HTTPException(status_code=status, detail={
        "error": "cli_fehlt", "weg": weg, "resets_at": None, "grund": "refresh_abgelehnt", "hint": _HINT_ABGELEHNT})


def anmeldung_belegt(weg: str) -> None:
    """Ein Aufruf gelang, der selbst keinen Ausgang bucht (Abo-Bild): Die Anmeldung gilt. Ein leeres
    Kontingent bleibt gebucht, denn ein Bild sagt darueber nichts."""
    a = _ausgang_lesen(weg)
    if a.get("art") == "nicht_angemeldet":
        ausgang(weg, "ok")
    elif a.get("refresh"):
        _ausgang_schreiben(weg, {"refresh": None})


def _verlorenes_rennen(weg: str, a: dict) -> bool:
    """Meldete der letzte gebuchte Aufruf „already used“, weil ein anderer Lauf kurz vorher erneuert
    hat? Nur fragen, wenn der Zugriffstoken auf der Platte gilt. Andere Ablehnungen sind nie ein
    Rennen. `schon_benutzt` gehoert zu genau dieser Buchung, jede andere loescht es."""
    if not a.get("schon_benutzt"):
        return False
    stand = _anmeldung_mtime(weg)
    try:
        return stand is not None and float(a.get("zeit") or 0) - _RENNEN_S < stand
    except (TypeError, ValueError):
        return False


def refresh_abgelehnt(weg: str, ablauf: Optional[str]) -> Optional[str]:
    """Seit wann die Anmeldung tot ist (ISO), sonst None.

    Tot heisst: Der Zugriffstoken ist abgelaufen (`ablauf`), und die letzte Ablehnung kam danach.
    Eine fruehere Ablehnung zaehlt nicht: Erneuern zwei Laeufe zugleich, verliert einer mit
    „already used“, obwohl der andere die neue Anmeldung geschrieben hat. Eine neue Anmeldung
    hebt den Vermerk so von selbst auf."""
    r = _ausgang_lesen(weg).get("refresh")
    if not isinstance(r, dict) or not ablauf:
        return None
    try:
        ende = datetime.fromisoformat(ablauf.replace("Z", "+00:00")).timestamp()
        zuletzt, seit = float(r.get("zuletzt") or 0), float(r.get("seit") or 0)
        if not ende < zuletzt or ende > time.time():
            return None
        return datetime.fromtimestamp(max(seit, ende)).astimezone().isoformat(timespec="seconds")
    except (TypeError, ValueError, OverflowError, OSError, AttributeError):
        return None


def _ausgang_schreiben(weg: str, felder: dict) -> None:
    tmp = None
    try:
        pfad = _ausgang_pfad(weg)
        pfad.parent.mkdir(parents=True, exist_ok=True)
        a = {k: v for k, v in {**_ausgang_lesen(weg), **felder}.items() if k not in ("refresh", "schon_benutzt") or v}
        fd, tmp = tempfile.mkstemp(dir=pfad.parent, prefix=f".ki_weg_{weg}.")   # 0600
        with os.fdopen(fd, "w") as f:
            json.dump(a, f)
        os.replace(tmp, pfad)
        tmp = None
    except Exception as e:                                    # noqa: BLE001
        logger.warning("ki_wege: Ausgang nicht gebucht (%s)", type(e).__name__)
    finally:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def fehler(weg: str, status: int, text: str, felder: Optional[dict] = None) -> Optional[HTTPException]:
    """HTTPException mit festem Code, oder None, wenn der Text keins von beiden ist."""
    e = einordnen(text)
    if e is None:
        return None
    code, zustand = e
    bis = resets_aus(text) if code == "kontingent" else None
    ausgang(weg, zustand, bis)
    return HTTPException(status_code=status, detail={
        "error": code, "weg": weg, "resets_at": bis, "hint": text, **(felder or {})})


def nicht_installiert(weg: str, text: str) -> HTTPException:
    ausgang(weg, "fehlt")
    return HTTPException(status_code=500, detail={"error": "cli_fehlt", "weg": weg, "resets_at": None,
                                                  "hint": text})


def _weg(zustand: str, **extra) -> dict:
    return {"zustand": zustand, "bis": None, "letzter_erfolg": None, **extra}


def _agy_home() -> str:
    user = (os.getenv("AGY_RUN_AS_USER") or "").strip()
    if user:
        return pwd.getpwnam(user).pw_dir
    return os.getenv("CLI_HOME") or pwd.getpwuid(os.getuid()).pw_dir


def agy() -> dict:
    if not shutil.which("agy") and not cli_dienst.aktiv():
        return _weg("fehlt")
    try:
        os.stat(os.path.join(_agy_home(), *_AGY_TOKEN))
    except FileNotFoundError:
        return _weg("nicht_angemeldet")
    except KeyError:
        return _weg("fehler", grund="agy_benutzer_fehlt")
    except PermissionError:
        # Fehlendes Leserecht sagt nichts ueber die Anmeldung.
        return _weg("fehler", grund="anmeldung_nicht_lesbar")
    except OSError:
        return _weg("fehler", grund="anmeldung_nicht_pruefbar")
    return _weg("angemeldet")


def codex(cli_status: Callable[[str], dict]) -> dict:
    s = cli_status("codex") or {}
    if not s.get("ok"):
        fehler = str(s.get("error") or "")
        if "not found" in fehler:
            return _weg("fehlt")
        return _weg("fehler", grund="cli_nicht_startbar")
    auth = s.get("auth") or {}
    if auth.get("ok") is True:
        return _weg("angemeldet")
    grund = auth.get("reason")
    if auth.get("konto_modus"):
        # Kontowahl (#3165): Sie misst die Anmeldung selbst, auch ohne Aufruf (#6832). Ein `unauthorized`
        # ohne ausdrueckliche Ablehnung des Refresh-Tokens bleibt unten ein `fehler`, es kann voruebergehen.
        if auth.get("refresh_abgelehnt_seit"):
            return _weg("nicht_angemeldet", grund="refresh_abgelehnt", seit=auth["refresh_abgelehnt_seit"])
        if grund == "logged_out":
            return _weg("nicht_angemeldet", grund="absent")
    if grund == "not_readable_by_service" or auth.get("ok") is None:
        return _weg("fehler", grund="anmeldung_nicht_lesbar")
    if grund in ("expired", "refresh_abgelehnt") and auth.get("has_refresh_token"):
        seit = refresh_abgelehnt("codex", auth.get("access_token_expires_at"))
        if seit:
            return _weg("nicht_angemeldet", grund="refresh_abgelehnt", seit=seit)
        # Der Zugriffstoken laeuft regelmaessig ab, codex erneuert ihn beim naechsten Aufruf.
        return _weg("angemeldet", grund="access_token_abgelaufen")
    if grund in ("absent", "expired", "unreadable"):
        return _weg("nicht_angemeldet", grund=grund)
    return _weg("fehler", grund=str(grund or "unbekannt")[:40])


_CLAUDE_EPOCHE = re.compile(r"limit reached\|(\d{10})\b", re.I)
_CLAUDE_RESETS = re.compile(r"\bresets?\s+(?:at\s+|on\s+)?([^\n|]{1,80})", re.I)
_CLAUDE_UHR = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap]m)\b|\b(\d{1,2}):(\d{2})\b", re.I)
_CLAUDE_ZONE = re.compile(r"\(([A-Za-z_]+(?:/[A-Za-z0-9_+-]+)+|UTC)\)")
_WOCHENTAGE = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def claude_resets_aus(text: str, jetzt: Optional[datetime] = None) -> Optional[str]:
    """#4783: Rueckkehr des Claude-Kontingents als ISO-8601, sonst None.

    Die Claude-CLI nennt sie ohne Praeposition und meist ohne Minuten, etwa
    „resets 3pm (Europe/Vienna)“, „resets Mon 9am“, „resets Dec 4, 2:30pm“ oder
    aelter „usage limit reached|<Unix-Zeit>“. Ohne Zone gilt die Zeit des Hosts.
    Was hier nicht passt, liest `resets_aus` (Dauern, „try again at …“)."""
    t = text or ""
    e = _CLAUDE_EPOCHE.search(t)
    if e:
        return datetime.fromtimestamp(int(e.group(1))).astimezone().replace(microsecond=0).isoformat()
    m = _CLAUDE_RESETS.search(t)
    uhr = _CLAUDE_UHR.search(m.group(1)) if m else None
    if not uhr:
        return resets_aus(t, jetzt)
    rest = m.group(1)
    try:
        from zoneinfo import ZoneInfo
        z = _CLAUDE_ZONE.search(rest)
        zone = ZoneInfo(z.group(1)) if z else None
        basis = (jetzt or datetime.now().astimezone()).replace(microsecond=0)
        if zone is not None:
            basis = basis.astimezone(zone)
        if uhr.group(3):
            std, mnt = int(uhr.group(1)), int(uhr.group(2) or 0)
            ampm = uhr.group(3).lower()
            if not 1 <= std <= 12:
                return None
            std = (std % 12) + (12 if ampm == "pm" else 0)
        else:
            std, mnt = int(uhr.group(4)), int(uhr.group(5))
        if not (0 <= std <= 23 and 0 <= mnt <= 59):
            return None
        ziel = basis.replace(hour=std, minute=mnt, second=0)
        datum = _DATUM.search(rest)
        monat = _MONATE.get(datum.group(1).lower()[:3]) if datum else None
        tag = re.search(r"\b(" + "|".join(_WOCHENTAGE) + r")[a-z]*\b", rest, re.I)
        if monat:
            jahr = int(datum.group(3)) if datum.group(3) else basis.year
            ziel = ziel.replace(year=jahr, month=monat, day=int(datum.group(2)))
            if not datum.group(3) and ziel < basis - timedelta(days=1):
                ziel = ziel.replace(year=jahr + 1)
        elif tag:
            vor = (_WOCHENTAGE.index(tag.group(1).lower()) - basis.weekday()) % 7
            ziel = ziel + timedelta(days=vor)
            if ziel <= basis:
                ziel += timedelta(days=7)
        elif ziel <= basis:
            ziel += timedelta(days=1)
        return ziel.isoformat()
    except (ValueError, OverflowError, KeyError, OSError):
        return None


def _claude_anmeldung() -> str:
    return os.path.join(os.getenv("CLAUDE_CONFIG_DIR") or os.path.join(
        os.getenv("HOME") or pwd.getpwuid(os.getuid()).pw_dir, ".claude"), ".credentials.json")


def claude() -> dict:
    """#4783: Claude-Abo der Instanz (CLI `claude`, eigene Anmeldung in CLAUDE_CONFIG_DIR).
    Gelesen werden nur Schluesselnamen, nie ein Token."""
    if not shutil.which("claude"):
        return _weg("fehlt")
    # #4794: Ein Token aus `setup-token` hat Vorrang vor .credentials.json.
    from ai.services import claude_anmeldung
    tok = claude_anmeldung.zustand()
    if tok is not None:
        z = tok.pop("zustand")
        return _weg(z, **tok)
    try:
        with open(_claude_anmeldung(), encoding="utf-8") as f:
            d = json.load(f)
    except FileNotFoundError:
        return _weg("nicht_angemeldet")
    except PermissionError:
        return _weg("fehler", grund="anmeldung_nicht_lesbar")
    except (OSError, ValueError):
        return _weg("fehler", grund="anmeldung_nicht_pruefbar")
    if not isinstance(d, dict) or d.get("agentosNoAccount"):
        return _weg("nicht_angemeldet", grund="kein_konto")
    o = d.get("claudeAiOauth")
    if not isinstance(o, dict) or not o.get("refreshToken"):
        return _weg("nicht_angemeldet", grund="ohne_anmeldung")
    try:
        abgelaufen = float(o.get("expiresAt") or 0) / 1000 < time.time()
    except (TypeError, ValueError):
        abgelaufen = False
    # Der Zugriffstoken laeuft regelmaessig ab, die CLI erneuert ihn beim naechsten Aufruf.
    return _weg("angemeldet", grund="access_token_abgelaufen") if abgelaufen else _weg("angemeldet")


def hydrogen_tag_max() -> int:
    """Tagesdeckel fuer /ai/claude ueber agy. Vorgabe 85 (Cloud, #3652): zusammen mit
    den 500 der Sprechstile deutlich unter der bekannten Grenze von rund 970."""
    try:
        wert = int((os.getenv(CLAUDE_HYDROGEN_MAX_ENV) or "").strip())
    except ValueError:
        return CLAUDE_HYDROGEN_MAX_VORGABE
    return wert if wert > 0 else CLAUDE_HYDROGEN_MAX_VORGABE


def hydrogen_tag_buchen() -> None:
    """Zaehlt einen Aufruf. Am Deckel 429 `kontingent` bis Mitternacht. Ist der Zaehler
    nicht schreibbar, geht nichts hinaus: Eine Sperre von 130 h traefe alle Wege."""
    tag_buchen("claude_hydrogen", hydrogen_tag_max())


def tag_buchen(name: str, tag_max: int) -> None:
    """Tageszaehler `<name>_<tag>.json` unter VERBRAUCH_DIR, gemeinsam fuer
    /ai/claude (#3652) und /ai/extern/hydrogen (#3656, je Aufrufer)."""
    if not re.fullmatch(r"[a-z0-9_-]{1,64}", name or ""):
        raise HTTPException(status_code=503, detail={"error": "hydrogen_zaehler_fehlt"})
    jetzt = datetime.now().astimezone().replace(microsecond=0)
    tag = jetzt.date().isoformat()
    verzeichnis = Path(os.getenv("VERBRAUCH_DIR") or "/var/lib/api-ai/verbrauch")
    tmp = None
    try:
        verzeichnis.mkdir(parents=True, exist_ok=True)
        fd = os.open(verzeichnis / f".{name}.lock", os.O_RDWR | os.O_CREAT, 0o600)
        with os.fdopen(fd, "r+") as sperre:
            fcntl.flock(sperre, fcntl.LOCK_EX)
            pfad = verzeichnis / f"{name}_{tag}.json"
            try:
                n = int(json.loads(pfad.read_text()).get("anfragen") or 0)
            except FileNotFoundError:
                n = 0
            if n >= tag_max:
                naechster = (jetzt.replace(tzinfo=None) + timedelta(days=1)).replace(hour=0, minute=0, second=0)
                bis = naechster.astimezone().isoformat()
                sek = max(1, int((naechster.astimezone() - jetzt).total_seconds()))
                raise HTTPException(status_code=429, headers={"Retry-After": str(sek)}, detail={
                    "error": "kontingent", "weg": "agy", "grund": "tagesdeckel", "resets_at": bis,
                    "hint": "daily quota reached, try again at 00:00"})
            wfd, tmp = tempfile.mkstemp(dir=verzeichnis, prefix=f".{name}.")   # 0600
            with os.fdopen(wfd, "w") as f:
                json.dump({"anfragen": n + 1}, f)
            os.replace(tmp, pfad)
            tmp = None
    except (OSError, ValueError, TypeError, AttributeError) as e:
        logger.error("ki_wege: Hydrogen-Zaehler nicht nutzbar (%s)", type(e).__name__)
        raise HTTPException(status_code=503, detail={"error": "hydrogen_zaehler_fehlt"})
    finally:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def tag_stand(name: str) -> int:
    """Heutiger Zaehlerstand, 0 wenn es keinen gibt."""
    tag = datetime.now().astimezone().date().isoformat()
    pfad = Path(os.getenv("VERBRAUCH_DIR") or "/var/lib/api-ai/verbrauch") / f"{name}_{tag}.json"
    try:
        return int(json.loads(pfad.read_text()).get("anfragen") or 0)
    except (OSError, ValueError, TypeError, AttributeError):
        return 0


def tag_zaehlen(name: str) -> None:
    """Zaehlt mit, sperrt nie (#3658: direkte /ai/gemini-Aufrufe im Google-Zaehler)."""
    try:
        tag_buchen(name, 10 ** 9)
    except HTTPException:
        logger.warning("ki_wege: Zaehler %s nicht gebucht", name)


def gesperrt(weg: str) -> tuple:
    """(True, bis) solange der letzte Aufruf des Wegs ein leeres Kontingent meldete."""
    a = _ausgang_lesen(weg)
    if a.get("art") != "kontingent":
        return False, None
    bis = a.get("bis")
    try:
        alter = time.time() - float(a.get("zeit") or 0)
    except (TypeError, ValueError):
        return False, None
    try:
        if bis:
            return (datetime.fromisoformat(bis) > datetime.now().astimezone()), bis
    except (ValueError, TypeError):
        pass
    return alter < _KONTINGENT_OHNE_BIS_GILT_S, None


def _anmeldung_mtime(weg: str) -> Optional[float]:
    """Wann die Anmeldung zuletzt geschrieben wurde, None wenn nicht lesbar."""
    try:
        if weg == "agy":
            pfad = os.path.join(_agy_home(), *_AGY_TOKEN)
        elif weg == "claude":
            from ai.services import claude_anmeldung
            pfad = str(claude_anmeldung.token_pfad()) if claude_anmeldung.mtime() is not None \
                else _claude_anmeldung()
        else:
            home = os.getenv("CODEX_HOME") or os.path.join(
                os.getenv("CLI_HOME") or pwd.getpwuid(os.getuid()).pw_dir, ".codex")
            pfad = os.path.join(home, "auth.json")
        return os.stat(pfad).st_mtime
    except (OSError, KeyError):
        return None


def _mit_ausgang(weg: str, basis: dict) -> dict:
    """Legt den letzten echten Aufruf ueber das, was auf der Platte sichtbar ist."""
    a = _ausgang_lesen(weg)
    if not a:
        return basis
    aus = {**basis, "letzter_erfolg": a.get("letzter_erfolg")}
    z = basis["zustand"]
    # Darf der Dienst die Anmeldung nicht lesen, sagt die Platte nichts: Dann zaehlt der Aufruf.
    offen = z == "angemeldet" or basis.get("grund") == "anmeldung_nicht_lesbar"
    if z == "fehlt" or not offen:
        return aus
    art = a.get("art")
    try:
        alter = time.time() - float(a.get("zeit") or 0)
    except (TypeError, ValueError):
        alter = float("inf")

    def setzen(zustand: str, **extra) -> dict:
        neu = {k: v for k, v in aus.items() if k != "grund"}
        neu.update(zustand=zustand, **extra)
        return neu

    if art == "ok":
        return setzen("ok")
    if art == "kontingent":
        bis = a.get("bis")
        try:
            laeuft = datetime.fromisoformat(bis) > datetime.now().astimezone() if bis \
                else alter < _KONTINGENT_OHNE_BIS_GILT_S
        except (ValueError, TypeError):
            laeuft = alter < _KONTINGENT_OHNE_BIS_GILT_S
        # Ein Kontingentfehler belegt auch: Die Anmeldung gilt.
        return setzen("kontingent", bis=bis) if laeuft else setzen("angemeldet")
    # #8682: Die Ablehnung der Claude-Anmeldung gilt bis zu einer neuen Anmeldung oder einem Erfolg.
    # Die Datei allein sieht weiter gueltig aus, denn einen toten Refresh-Token erkennt man ihr nicht an.
    dauerhaft = weg == "claude" and art == "nicht_angemeldet"
    if art in ("fehlt", "nicht_angemeldet", "fehler") and (dauerhaft or alter < _FEHLER_GILT_S):
        # Die Platte zeigt die CLI samt Anmeldung: Das gebuchte „fehlt“ ist ueberholt.
        if art == "fehlt" and z == "angemeldet":
            return aus
        # Seit dem Fehlschlag neu angemeldet. Fuer `kontingent` gilt das bewusst nicht:
        # Eine Token-Erneuerung schreibt die Datei auch, das Kontingent bleibt leer.
        stand = _anmeldung_mtime(weg)
        if stand is not None and stand > time.time() - alter:
            return aus
        # Ohne `grund` gilt der Zugriffstoken auf der Platte noch (#6822).
        if z == "angemeldet" and not basis.get("grund") and _verlorenes_rennen(weg, a):
            return aus
        return setzen(art, grund="letzter_aufruf")
    return aus


def wege(cli_status: Callable[[str], dict]) -> dict:
    from ai.services import agy_rueckfall          # #4990: nur, wenn konfiguriert oder vermerkt
    rf = agy_rueckfall.stand()
    rf = rf if (rf["rueckfall"] or rf["gruppen_erschoepft"]) else {}
    return {"wege": {"agy": {**_mit_ausgang("agy", agy()), **rf},
                     "codex": _mit_ausgang("codex", codex(cli_status)),
                     "claude": _mit_ausgang("claude", claude()),
                     "openai_schluessel": openai_text.weg_zustand()}}
