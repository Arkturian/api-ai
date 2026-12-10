"""Textweg ueber SubQ (Subquadratic), bezahlt, mit eigenem Monatsdeckel (#5982).

Alex, 10.12.2026: SubQ Savant testen und einbinden, 10 EUR Guthaben. Cloud
(abe4c4ad): bezahlter Textweg wie /ai/deepseek, nicht in KI_KETTE.

Grenzen:

- Ohne `SUBQ_API_KEY` 403 `provider_not_configured` (provider_config).
- Monatsdeckel `SUBQ_MONTHLY_BUDGET_EUR` (Vorgabe 10), Monat in Wiener Zeit.
  Unlesbar oder <= 0 heisst aus (503), nicht offen.
- Vor dem Aufruf wird der hoechstmoegliche Betrag unter flock reserviert
  (uvicorn hat zwei Prozesse), danach auf den Ist-Wert berichtigt. Bei einer
  Zeitueberschreitung bleibt die Reservierung stehen; einen abgelehnten Aufruf
  berechnet SubQ nicht (Doku: 429 "nothing is charged"), er wird storniert.
- Nur Modelle aus PREISE. SubQ fuehrt in der Preview "Free"; gerechnet wird
  vorsichtig mit dem Preis der Drittlisten, im Kostenbuch als `geschaetzt`.

Der Schluessel steht nie in Log oder Antwort. Fehlertexte von SubQ werden nicht
durchgereicht, nur Status und `code`.

Quellen: docs.subq.ai (Models & pricing, Chat Completions, Rate limits), 10.12.2026.
"""
from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import math
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import httpx
from fastapi import HTTPException

logger = logging.getLogger(__name__)

WIEN = ZoneInfo("Europe/Vienna")
EUR_USD = 1.05                     # wie die Zaehler und das Kostenbuch

# modell -> (Eingabe, Ausgabe) in USD je 1 Mio. Tokens (Drittlisten, SubQ selbst: Preview "Free")
PREISE = {"subq-savant-1.4": (0.10, 0.50)}
VORGABE_MODELL = "subq-savant-1.4"
KONTEXT = {"subq-savant-1.4": 4_000_000}   # Eingabe und Ausgabe zusammen (docs.subq.ai)
EFFORTS = ("low", "high", "max")   # Doku: Vorgabe high; "none" lehnt SubQ ab

VORGABE_AUSGABE_TOKENS = 16000     # Doku empfiehlt > 16000 (Reasoning zaehlt mit)
MAX_AUSGABE_TOKENS = 64000
MAX_EINGABE_ZEICHEN = 2_000_000
TIMEOUT_S = 300.0

KEY_ENV = "SUBQ_API_KEY"
DECKEL_ENV = "SUBQ_MONTHLY_BUDGET_EUR"
VORGABE_DECKEL_EUR = 10.0


def _client() -> httpx.AsyncClient:
    """Ohne Umleitungen und ohne Proxy aus der Umgebung; Tests ersetzen den Transport."""
    return httpx.AsyncClient(timeout=TIMEOUT_S, follow_redirects=False, trust_env=False)


def basis_url() -> str:
    return (os.getenv("SUBQ_BASE_URL") or "https://api.subq.ai/v1").rstrip("/")


def schluessel() -> Optional[str]:
    return (os.getenv(KEY_ENV) or "").strip() or None


DECKEL_CONFIG = "subq.monatsgrenze_eur"   # Config-API #6129 (Kern 7, p3 3), Zahl als Text


def _als_eur(roh: Any) -> Optional[float]:
    if isinstance(roh, bool):
        return None
    try:
        eur = float(str(roh).strip())
    except ValueError:
        return None
    return eur if math.isfinite(eur) and eur > 0 else None


def deckel_usd() -> Optional[float]:
    """Gueltiger Monatsdeckel in USD oder None (aus).

    Reihenfolge: Schnappschuss der Config-API (`subq.monatsgrenze_eur`), dann die
    Umgebung (`SUBQ_MONTHLY_BUDGET_EUR`), dann die Vorgabe. Ein ungueltiger Wert
    an der ersten vorhandenen Stelle heisst aus, nie offen."""
    from ai.services import config_schnappschuss as cs
    roh = cs.wert(DECKEL_CONFIG)
    if roh is None:
        roh = (os.getenv(DECKEL_ENV) or "").strip() or VORGABE_DECKEL_EUR
    eur = _als_eur(roh)
    if eur is None:
        logger.error("subq: Monatsdeckel %r ungueltig, Weg aus", roh)
        return None
    return eur * EUR_USD


def deckel_herkunft() -> str:
    from ai.services import config_schnappschuss as cs
    if cs.wert(DECKEL_CONFIG) is not None:
        return "config"
    return "umgebung" if (os.getenv(DECKEL_ENV) or "").strip() else "vorgabe"


def _jetzt() -> datetime:
    return datetime.now(WIEN)


def _dir() -> Path:
    return Path(os.getenv("VERBRAUCH_DIR") or "/var/lib/api-ai/verbrauch")


def _monatsdatei(monat: str) -> Path:
    return _dir() / f"subq_{monat}.json"


class _Sperre:
    def __enter__(self):
        _dir().mkdir(parents=True, exist_ok=True)
        fd = os.open(_dir() / ".subq.lock", os.O_RDWR | os.O_CREAT, 0o600)
        self._f = os.fdopen(fd, "r+")
        fcntl.flock(self._f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *a):
        fcntl.flock(self._f, fcntl.LOCK_UN)
        self._f.close()
        return False


def _lesen(pfad: Path) -> dict:
    try:
        d = json.loads(pfad.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _schreiben(pfad: Path, d: dict) -> None:
    tmp = pfad.with_name(f".{pfad.name}.{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(d, f)
    os.replace(tmp, pfad)


def _naechster_monat(j: datetime) -> str:
    jahr, monat = (j.year + 1, 1) if j.month == 12 else (j.year, j.month + 1)
    return j.replace(year=jahr, month=monat, day=1, hour=0, minute=0, second=0, microsecond=0).isoformat()


def _kontingent(grund: str, resets_at: Optional[str] = None, hinweis: str = "quota reached") -> HTTPException:
    return HTTPException(status_code=429, detail={"error": "kontingent", "weg": "subq", "grund": grund,
                                                   "resets_at": resets_at, "hint": hinweis})


@dataclass
class Reservierung:
    monat: str
    usd: float


def reservieren(usd: float) -> Reservierung:
    deckel = deckel_usd()
    if deckel is None:
        raise HTTPException(status_code=503, detail={"error": "subq_deckel_ungueltig",
                                                      "hint": f"{DECKEL_ENV} ist keine Zahl > 0."})
    jetzt = _jetzt()
    monat = jetzt.strftime("%Y-%m")
    with _Sperre():
        d = _lesen(_monatsdatei(monat))
        bisher = float(d.get("usd") or 0)
        if bisher + usd > deckel:
            raise _kontingent("monatsdeckel", _naechster_monat(jetzt), "monthly quota reached")
        d.update(usd=round(bisher + usd, 8), anfragen=int(d.get("anfragen") or 0) + 1)
        _schreiben(_monatsdatei(monat), d)
    return Reservierung(monat=monat, usd=usd)


def _berichtigen(r: Reservierung, ist: float, feld: str) -> None:
    with _Sperre():
        d = _lesen(_monatsdatei(r.monat))
        d["usd"] = round(max(float(d.get("usd") or 0) + ist - r.usd, 0.0), 8)
        d[feld] = int(d.get(feld) or 0) + 1
        if feld == "erfolg":
            d["letzter_erfolg"] = _jetzt().isoformat(timespec="seconds")
        _schreiben(_monatsdatei(r.monat), d)


def abrechnen(r: Reservierung, ist: float) -> None:
    _berichtigen(r, ist, "erfolg")


def stornieren(r: Reservierung) -> None:
    """Der Aufruf wurde nachweislich nicht berechnet."""
    with _Sperre():
        d = _lesen(_monatsdatei(r.monat))
        d["usd"] = round(max(float(d.get("usd") or 0) - r.usd, 0.0), 8)
        d["anfragen"] = max(int(d.get("anfragen") or 0) - 1, 0)
        d["fehler"] = int(d.get("fehler") or 0) + 1
        _schreiben(_monatsdatei(r.monat), d)


def behalten(r: Reservierung) -> None:
    """Ausgang unklar: Der Hoechstbetrag bleibt gebucht."""
    _berichtigen(r, r.usd, "fehler")


def kosten(modell: str, usage: dict) -> float:
    ein, aus = PREISE[modell]
    return (int(usage.get("prompt_tokens") or 0) * ein
            + int(usage.get("completion_tokens") or 0) * aus) / 1_000_000.0


def hoechstbetrag(modell: str, zeichen: int, max_ausgabe: int) -> float:
    """Obergrenze vor dem Aufruf: je Zeichen hoechstens ein Token, dazu Rahmen."""
    ein, aus = PREISE[modell]
    return ((zeichen + 200) * ein + max_ausgabe * aus) / 1_000_000.0


def eingaben_pruefen(modell: Optional[str], effort: Optional[str], max_tokens: Optional[int],
                     zeichen: int) -> tuple:
    m = (modell or VORGABE_MODELL).strip()
    if m not in PREISE:
        raise HTTPException(status_code=422, detail={"error": "modell_nicht_freigegeben", "model": m[:80],
                                                     "available": sorted(PREISE)})
    e = (effort or "").strip().lower() or None
    if e is not None and e not in EFFORTS:
        raise HTTPException(status_code=422, detail={"error": "invalid_effort", "available": list(EFFORTS)})
    if zeichen == 0:
        raise HTTPException(status_code=422, detail={"error": "prompt_leer"})
    if zeichen > MAX_EINGABE_ZEICHEN:
        raise HTTPException(status_code=422, detail={"error": "prompt_zu_lang", "max_zeichen": MAX_EINGABE_ZEICHEN})
    gewuenscht = max_tokens if isinstance(max_tokens, int) and max_tokens > 0 else VORGABE_AUSGABE_TOKENS
    if gewuenscht > MAX_AUSGABE_TOKENS:
        raise HTTPException(status_code=422, detail={"error": "max_tokens_zu_gross", "max": MAX_AUSGABE_TOKENS})
    return m, e, gewuenscht


async def aufrufen(messages: List[Dict[str, Any]], modell: Optional[str], effort: Optional[str],
                   max_tokens: Optional[int], response_format: Optional[Dict[str, Any]] = None) -> dict:
    """Ein Aufruf von Chat Completions. Liefert Text, Tokens und Kosten oder wirft."""
    zeichen = sum(len(str(x.get("content") or "")) for x in messages)
    m, e, max_ausgabe = eingaben_pruefen(modell, effort, max_tokens, zeichen)
    key = schluessel()
    if not key:
        from ai.provider_config import provider_missing
        raise provider_missing("subq")

    r = await asyncio.to_thread(reservieren, hoechstbetrag(m, zeichen, max_ausgabe))
    rumpf: Dict[str, Any] = {"model": m, "messages": messages, "max_tokens": max_ausgabe}
    if e:
        rumpf["reasoning_effort"] = e
    if response_format:
        rumpf["response_format"] = response_format
    try:
        async with _client() as c:
            antwort = await c.post(f"{basis_url()}/chat/completions", json=rumpf,
                                   headers={"Authorization": f"Bearer {key}"})
    except httpx.TimeoutException:
        await asyncio.to_thread(behalten, r)
        logger.warning("subq: Zeitueberschreitung")
        raise HTTPException(status_code=504, detail={"error": "subq_timeout"})
    except httpx.HTTPError as exc:
        # Nur ein Verbindungsfehler ist sicher unberechnet.
        await asyncio.to_thread(stornieren if isinstance(exc, httpx.ConnectError) else behalten, r)
        logger.warning("subq: Netzfehler %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail={"error": "subq_netzfehler"})

    if antwort.status_code != 200:
        raise await _fehler(antwort, r)

    from ai.services import kostenbuch as kb
    try:
        daten = antwort.json()
        usage = daten.get("usage") or {}
        wahl = (daten.get("choices") or [{}])[0] or {}
        inhalt = ((wahl.get("message") or {}).get("content") or "").strip()
        fertig = wahl.get("finish_reason")
        denk = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        ist = kosten(m, usage) if usage else r.usd    # ohne usage bleibt der Hoechstbetrag
    except (ValueError, TypeError, AttributeError, IndexError):
        await asyncio.to_thread(behalten, r)
        kb.buchen(anbieter="subq", art="geld", modell=m, usd=r.usd, genauigkeit="geschaetzt", ergebnis="fehler")
        raise HTTPException(status_code=502, detail={"error": "subq_antwort_unlesbar"})
    kb.buchen(anbieter="subq", art="geld", modell=daten.get("model") or m, usd=ist,
              tokens_ein=int(usage.get("prompt_tokens") or 0), tokens_aus=int(usage.get("completion_tokens") or 0),
              genauigkeit="geschaetzt", ergebnis="ok" if inhalt else "fehler")
    if not inhalt:
        await asyncio.to_thread(_berichtigen, r, ist, "fehler")   # berechnet wurde trotzdem
        raise HTTPException(status_code=502, detail={"error": "subq_leer", "finish_reason": fertig})
    await asyncio.to_thread(abrechnen, r, ist)
    return {"text": inhalt, "model": daten.get("model") or m, "effort": e,
            "tokens": int(usage.get("total_tokens") or 0), "thinking": denk,
            "finish_reason": fertig, "usd": round(ist, 8)}


async def _fehler(antwort: httpx.Response, r: Reservierung) -> HTTPException:
    """Abgelehnte Aufrufe berechnet SubQ nicht. Nur Status und Code, nie den Text."""
    try:
        roh = antwort.json()
        f = roh.get("error") if isinstance(roh, dict) else None
    except ValueError:
        f = None
    f = f if isinstance(f, dict) else {}
    code = str(f.get("code") or "")[:60] or None
    status = antwort.status_code
    logger.warning("subq: SubQ %s code=%s", status, code or "-")
    if status >= 500:
        await asyncio.to_thread(behalten, r)        # Modellseite: ob berechnet, ist offen
        return HTTPException(status_code=502, detail={"error": "subq_nicht_verfuegbar",
                                                      "upstream_status": status, "upstream_code": code})
    await asyncio.to_thread(stornieren, r)
    if status == 402:
        return _kontingent("subq_guthaben", hinweis="SubQ credits exhausted")
    if status == 429:
        return _kontingent("subq_rate_limit", hinweis="SubQ rate limit or model busy, retry shortly")
    if status in (401, 403):
        return HTTPException(status_code=502, detail={"error": "subq_schluessel_abgelehnt",
                                                      "upstream_status": status, "upstream_code": code})
    return HTTPException(status_code=422 if status in (400, 404, 413, 422) else 502,
                         detail={"error": "subq_abgelehnt", "upstream_status": status, "upstream_code": code})


def stand() -> dict:
    """Fuer cost-status. Ohne Schluessel, ohne Prompts."""
    jetzt = _jetzt()
    d = _lesen(_monatsdatei(jetzt.strftime("%Y-%m")))
    deckel = deckel_usd()
    return {"modell": VORGABE_MODELL, "modelle": sorted(PREISE), "schluessel": bool(schluessel()),
            "deckel_usd": round(deckel, 4) if deckel else None,
            "deckel_eur": round(deckel / EUR_USD, 2) if deckel else None,
            "deckel_herkunft": deckel_herkunft(),
            "monat_usd": round(float(d.get("usd") or 0), 6), "monat_anfragen": int(d.get("anfragen") or 0),
            "monat_erfolg": int(d.get("erfolg") or 0), "monat_fehler": int(d.get("fehler") or 0),
            "letzter_erfolg": d.get("letzter_erfolg"), "resets_at": _naechster_monat(jetzt),
            "preise": "geschaetzt (Drittlisten; SubQ fuehrt die Preview als Free)"}
