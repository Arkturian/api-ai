"""Ist dieser Auftrag einer eines privaten Kontos? (Projekt 39, Paket 6701/I21)

Ein privates Konto (auth-api I3, Spalte users.privat) bedeutet fuer die api-ai:
Ergebnisse nur verschluesselt im Namen der Inhaberin ablegen (privat_ablage)
und auf dem eigenen Rechner keinen Klartext behalten (narrate_jobs, devlog,
Journal).

Woher die Antwort kommt, in dieser Reihenfolge:
  * Kein Bearer-Token: kein Konto, alles wie bisher (`ohne_konto`). Ein Kopf
    wie X-Agent-Name oder X-Auftrag-Mensch wird ohne Dienst-JWT nie geglaubt.
  * Token abgelehnt (401): ebenfalls kein Konto. Es nennt niemanden.
  * Token gerade nicht pruefbar (503, auth-api oder Widerrufsliste weg):
    privat ohne Inhaber (`unbekannt`). Ablagen scheitern dann, Klartext entsteht keiner.
  * Dienst-JWT mit X-Auftrag-Mensch: Auskunft der auth-api zur E-Mail.
    Dienst-JWT ohne den Kopf: Auftrag des Dienstes selbst, nicht privat.
  * Agenten-, Menschen- und delegierte Tokens: Claim `privat` (seit I3 in jedem
    Token). Fehlt er (aeltere Tokens), Auskunft der auth-api.
  * Auskunft 404, Fehler, keine Dienstidentitaet: privat (fail-closed), mit der
    E-Mail, die der Auftrag nennt, als Inhaber.

Die Auskunft (`GET /api/v1/auth/users/privat?agent=|email=`, Recht
`users:read-privat`) liefert keine Adresse. Inhaber ist deshalb immer die
Adresse aus dem Token (`email`, beim Agenten `owner_email`) bzw. aus X-Auftrag-Mensch.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Dict, Optional, Tuple

logger = logging.getLogger("api-ai.privat")

Abfrage = Callable[[str, str], Awaitable[bool]]
Uhr = Callable[[], float]


@dataclass(frozen=True)
class Auftrag:
    privat: bool
    inhaber: Optional[str]  # E-Mail der Inhaberin, nur fuer die Ablage
    grund: str  # ohne_konto | dienst | claim | auskunft | unbekannt
    # Agent aus einem geprueften Agenten-JWT, dessen owner_email die Inhaberin ist.
    # Nur an ihn darf eine private Ablage gebunden werden (grant_scope).
    agent: Optional[str] = None

    def fuer_akte(self) -> dict:
        return {"privat": self.privat, "inhaber": self.inhaber, "grund": self.grund, "agent": self.agent}

    @classmethod
    def aus_akte(cls, d: dict) -> "Auftrag":
        return cls(bool(d.get("privat", True)), d.get("inhaber") or None, str(d.get("grund") or "akte"),
                   d.get("agent") or None)


OFFEN = Auftrag(False, None, "ohne_konto")


class StatusUnbekannt(Exception):
    def __init__(self, grund: str):
        super().__init__(grund)
        self.grund = grund


def _sauber(wert: Optional[str]) -> Optional[str]:
    w = (wert or "").strip()
    return w or None


def schalter_pruefen() -> bool:
    """Schalter `ki.private_konten` aus dem Config-Schnappschuss der api-ai. Gleiche Regel
    wie `funktion.private_konten` der storage-api (N1): Nur ein ausdrueckliches `aus`
    schaltet Auskunft und fail-closed ab. Fehlt der Schnappschuss oder der Wert, wird geprueft."""
    from ai.services import config_schnappschuss as cs
    return str(cs.wert("ki.private_konten", "an")).strip().lower() != "aus"


class Ermittler:
    """Beantwortet „privat?“ je Auftrag, mit kurzem Zwischenspeicher vor der auth-api.
    „Unbekannt“ wird nie gemerkt.

    `schalter()` False (Instanz ohne private Konten): keine Auskunft, kein fail-closed.
    Ein Claim `privat: true` im Token gilt trotzdem."""

    def __init__(self, abfrage: Abfrage, *, ttl: float = 60.0, uhr: Uhr = time.monotonic,
                 schalter: Callable[[], bool] = schalter_pruefen):
        self._abfrage = abfrage
        self._schalter = schalter
        self._ttl = ttl
        self._uhr = uhr
        self._cache: Dict[Tuple[str, str], Tuple[bool, float]] = {}

    async def _ist_privat(self, art: str, wert: str) -> bool:
        key = (art, wert.lower() if art == "email" else wert)
        jetzt = self._uhr()
        treffer = self._cache.get(key)
        if treffer and treffer[1] > jetzt:
            return treffer[0]
        privat = bool(await self._abfrage(*key))  # wirft StatusUnbekannt
        self._cache[key] = (privat, jetzt + self._ttl)
        return privat

    async def _auskunft(self, art: str, wert: Optional[str], inhaber: Optional[str]) -> Auftrag:
        if not self._schalter():
            return Auftrag(False, inhaber, "schalter_aus")
        if not wert:
            return Auftrag(True, inhaber, "unbekannt")
        try:
            return Auftrag(await self._ist_privat(art, wert), inhaber, "auskunft")
        except StatusUnbekannt as e:
            logger.warning("privat: Status unbekannt (%s), gilt als privat", e.grund)
            return Auftrag(True, inhaber, "unbekannt")

    async def ermitteln(self, claims: Optional[dict], auftrag_mensch: Optional[str]) -> Auftrag:
        if not claims:
            return OFFEN
        typ = str(claims.get("type") or "")
        if typ == "service":
            mensch = _sauber(auftrag_mensch)
            if not mensch:
                return Auftrag(False, None, "dienst")
            return await self._auskunft("email", mensch, mensch)
        claim = claims.get("privat")
        if typ == "agent":
            inhaber = _sauber(claims.get("owner_email"))
            name = _sauber(claims.get("agent_name")) or _sauber(str(claims.get("sub") or "").removeprefix("agent:"))
            if isinstance(claim, bool):
                return Auftrag(claim, inhaber, "claim", name if inhaber else None)
            a = await self._auskunft("agent", name, inhaber)
            return Auftrag(a.privat, a.inhaber, a.grund, name if inhaber else None)
        inhaber = _sauber(claims.get("email"))
        if isinstance(claim, bool):
            return Auftrag(claim, inhaber, "claim")
        return await self._auskunft("email", inhaber, inhaber)


async def nachweislich_offen(art: str, wert: str) -> bool:
    """True nur bei der Auskunft „nicht privat“; unbekannt oder Fehler: False.
    Instanz ohne private Konten (Schalter aus): True."""
    if not _schalter_sicher():
        return True
    if not wert:
        return False
    try:
        return not await ermittler()._ist_privat(art, wert)
    except Exception as e:
        logger.info("privat: %s nicht feststellbar (%s)", art, type(e).__name__)
        return False


def auth_api_abfrage(basis: Callable[[], Optional[str]], token: Callable[[], Awaitable[str]],
                     *, timeout: float = 5.0) -> Abfrage:
    """Die echte Frage an die auth-api. 200 -> `privat`; alles andere -> StatusUnbekannt."""
    import httpx

    async def abfrage(art: str, wert: str) -> bool:
        b = basis()
        if not b:
            raise StatusUnbekannt("auth_adresse_fehlt")
        try:
            tok = await token()
        except Exception as e:  # kein Ausweis: unbekannt, nie „nicht privat“
            raise StatusUnbekannt(f"ausweis {type(e).__name__}")
        try:
            async with httpx.AsyncClient(timeout=timeout) as c:
                r = await c.get(f"{b}/api/v1/auth/users/privat", params={art: wert},
                                headers={"Authorization": f"Bearer {tok}"})
        except httpx.HTTPError as e:
            raise StatusUnbekannt(f"auth-api {type(e).__name__}")
        if r.status_code != 200:
            raise StatusUnbekannt(f"auth-api http {r.status_code}")
        try:
            return bool(r.json()["privat"])
        except (ValueError, KeyError, TypeError):
            raise StatusUnbekannt("auth-api antwort")

    return abfrage


def _auth_basis() -> Optional[str]:
    eigen = (os.getenv("AUTH_API_URL") or "").strip()
    if eigen:
        return eigen.rstrip("/")
    u = (os.getenv("API_AI_DIENST_TOKEN_URL") or "").strip()
    return u.split("/api/", 1)[0] if "/api/" in u else None


async def _dienst_token() -> str:
    from ai.services import tresor
    return await tresor._dienst_token("privat-auskunft")


_ermittler: Optional[Ermittler] = None


def ermittler() -> Ermittler:
    global _ermittler
    if _ermittler is None:
        _ermittler = Ermittler(auth_api_abfrage(_auth_basis, _dienst_token))
    return _ermittler


def setzen_fuer_tests(e: Optional[Ermittler]) -> None:
    global _ermittler
    _ermittler = e


async def aus_koepfen(authorization: Optional[str], auftrag_mensch: Optional[str]) -> Auftrag:
    """Auftrag aus den Koepfen einer Anfrage. Wirft nie: ein Fehler hier ergibt privat."""
    import asyncio
    from fastapi import HTTPException
    from ai.services import jwt_pruefung
    try:
        claims = await asyncio.to_thread(jwt_pruefung.pruefen, authorization)
    except HTTPException as e:
        if e.status_code == 401 or not _schalter_sicher():
            return OFFEN  # abgelehnt bzw. Instanz ohne private Konten: nennt niemanden
        return Auftrag(True, None, "unbekannt")  # gerade nicht pruefbar
    except Exception as e:
        if not _schalter_sicher():
            return OFFEN
        logger.warning("privat: Pruefung gescheitert (%s), gilt als privat", type(e).__name__)
        return Auftrag(True, None, "unbekannt")
    try:
        return await ermittler().ermitteln(claims, auftrag_mensch)
    except Exception as e:
        logger.warning("privat: Ermittlung gescheitert (%s), gilt als privat", type(e).__name__)
        return Auftrag(True, None, "unbekannt")


def _schalter_sicher() -> bool:
    try:
        return schalter_pruefen()
    except Exception:
        return True  # Schalter nicht lesbar: pruefen


from starlette.requests import Request  # noqa: E402


async def aus_anfrage(request: Request) -> Auftrag:
    """FastAPI-Abhaengigkeit fuer Wege ausserhalb des POST-Kontexts (Statusabfragen)."""
    k = request.headers
    return await aus_koepfen(k.get("authorization"), k.get("x-auftrag-mensch"))


# --- Akten fuer asynchrone Auftraege (Kling, Hunyuan3D) ------------------------
# Das Ergebnis wird oft erst bei einer spaeteren Statusabfrage abgelegt. Dann
# zaehlt, wer den Auftrag ERTEILT hat. Gemerkt wird nur ein privater Auftrag.

def _akten_dir() -> Path:
    return Path(os.getenv("PRIVAT_AKTEN_DIR") or "/var/lib/api-ai/privat_auftraege")


def _akte(art: str, job_id: str) -> Path:
    h = hashlib.sha256(f"{art}\0{job_id}".encode("utf-8")).hexdigest()[:40]
    return _akten_dir() / f"{art}-{h}.json"


def merken(art: str, job_id: str, auftrag: Auftrag) -> None:
    """Wirft bei privat, wenn die Akte nicht geschrieben werden kann."""
    if not auftrag.privat or not job_id:
        return
    p = _akte(art, job_id)
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({**auftrag.fuer_akte(), "am": int(time.time())}), encoding="utf-8")
    os.replace(tmp, p)


def wiederfinden(art: str, job_id: str) -> Optional[Auftrag]:
    p = _akte(art, job_id)
    if not p.exists():
        return None
    try:
        return Auftrag.aus_akte(json.loads(p.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return Auftrag(True, None, "akte_unlesbar")


def strenger(*auftraege: Optional[Auftrag]) -> Auftrag:
    """Der erste private Auftrag gewinnt, sonst OFFEN."""
    for a in auftraege:
        if a is not None and a.privat:
            return a
    for a in auftraege:
        if a is not None:
            return a
    return OFFEN
