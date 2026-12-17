"""6586/I5: Kein Kunden-Mandant rechnet auf dem Kern mit Abos oder Schluesseln des Betreibers.

Jeder POST /ai/* mit einem GEPRUEFTEN JWT eines anderen Mandanten als dem Betreiber
geht hier durch, bevor ein Anbieter laeuft. Der Pfad bestimmt den Dienst (bild,
video, stt, tts, realtime, conversation), der Dienstweg kommt aus dem Zugangsregister
der cloud-api (ai/services/dienstweg.py).

Auf dem Kern laeuft fuer Kunden heute nur der Schluesselweg von /ai/verarbeitung
(eigene Pruefung dort, ebenso /ai/jev und /ai/decisions ueber urteil_pruefen) und
der Pool-Weg: `weg: pool` heisst, der Mandant gehoert zum Pool des Kontoregisters
und darf die Wege des Betreibers nutzen (edera, p3; Cloud 27.11.), aber nur in einem
Pool aus `betreiber_freigaben()` (#6584), sonst 403 `pool_ohne_betreiberweg`; traegt der
Pool nur einen Umfang (`bilder=/ai/genimage/flow`), gilt er nur dafuer, sonst 403
`pool_dienst_nicht_freigegeben`. Dann gilt ein Tagesdeckel je Mandant und Dienst
(MANDANT_POOL_TAG, Vorgabe bild 50, video 10, sonst 200 Aufrufe; zuerst gilt `<mandant>/<pool>:<dienst>`, dann `<pool>:<dienst>`). Fuer alle anderen Wege gibt es auf dem Kern noch nichts mit
dem Schluessel des Kunden: Abo- und lokale Wege laufen auf seinen Rechnern
(Knotenweg folgt). Die Antwort nennt den Grund, es laeuft nie ein Weg des Betreibers.

MANDANT_WEGE:
- `beobachten` (Vorgabe): nichts wird abgewiesen, jede Abweisung, die `an` braeuchte,
  steht im Journal und in MANDANT_WEGE_DIR/<datum>.jsonl. Erst messen, dann verlangen.
- `an`: abweisen. Ein Fehler hier weist ebenfalls ab (fail-closed).
- `aus`: keine Pruefung.

Betreiber und Aufrufe ohne geprueftes JWT laufen unveraendert.
"""
from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import HTTPException
from fastapi.responses import JSONResponse

logger = logging.getLogger("api-ai.mandant_wege")

MODUS_ENV = "MANDANT_WEGE"
MODI = ("aus", "beobachten", "an")

#: pruefen selbst (Schluesselweg bzw. urteil_pruefen) oder sind Verwaltung des Mandanten
EIGENE = ("/ai/verarbeitung", "/ai/jev", "/ai/decisions", "/ai/mandanten/")

#: (Praefix, Dienst) -- das erste passende gilt
DIENST_JE_PFAD = (
    ("/ai/genimage", "bild"), ("/ai/generate-images", "bild"), ("/ai/upscale", "bild"),
    ("/ai/gendepth", "bild"), ("/ai/scene/", "bild"),
    ("/ai/genvideo", "video"),
    ("/ai/transcribe", "stt"),
    ("/ai/tts", "tts"), ("/ai/generate_speech", "tts"),
    ("/ai/realtime", "realtime"),
    ("/ai/claude", "conversation"), ("/ai/chatgpt", "conversation"), ("/ai/gemini", "conversation"),
    ("/ai/kette", "conversation"), ("/ai/deepseek", "conversation"), ("/ai/subq", "conversation"), ("/ai/anbieter", "conversation"), ("/ai/m3", "conversation"),
    ("/ai/openai", "conversation"), ("/ai/grok", "conversation"), ("/ai/translate", "conversation"),
    ("/ai/dialog/", "conversation"),
)


def modus() -> str:
    m = (os.getenv(MODUS_ENV) or "beobachten").strip().lower()
    return m if m in MODI else "an"           # Tippfehler: lieber streng


def dienst_fuer(pfad: str) -> Optional[str]:
    for praefix, dienst in DIENST_JE_PFAD:
        if _unter(pfad, praefix):
            return dienst
    return None


def _unter(pfad: str, praefix: str) -> bool:
    """/ai/tts deckt /ai/tts und /ai/tts/minimax, aber nicht /ai/ttsx oder /ai/openai-cost-…"""
    p = praefix.rstrip("/")
    return pfad == p or pfad.startswith(p + "/")


def _eigene(pfad: str) -> bool:
    return any(_unter(pfad, e) for e in EIGENE)


def _vermerken(zeile: dict) -> None:
    try:
        d = Path(os.getenv("MANDANT_WEGE_DIR") or "/var/lib/api-ai/mandant_wege")
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"{datetime.now():%Y-%m-%d}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(zeile, ensure_ascii=False) + "\n")
    except OSError as e:
        logger.warning("mandant_wege: Vermerk nicht geschrieben (%s)", type(e).__name__)


#: #6584: Nur diese Pools des Kontoregisters tragen die Wege des Betreibers (Flow, Captcha,
#: Abos). Ein anderer Pool (z. B. `martin`, nur das eigene Konto eines Menschen) bekommt
#: 403 `pool_ohne_betreiberweg`. Quelle: Config-API `ki.betreiber_pools`, dann die Umgebung
#: MANDANT_POOL_BETREIBER (Komma-Liste), dann die Vorgabe. Ungueltig heisst: keiner.
#: Ein Eintrag `name` traegt alle Dienste, `name=umfang+umfang` nur diese: ein Dienst
#: (`bild`) oder ein Pfad unter /ai/ (`/ai/genimage/flow`). Beispiel (Alex 14.12., Martin nur
#: Flow-Bilder): `alle, bilder=/ai/genimage/flow`. Sonst 403 `pool_dienst_nicht_freigegeben`.
BETREIBER_POOLS_CONFIG = "ki.betreiber_pools"
BETREIBER_POOLS_ENV = "MANDANT_POOL_BETREIBER"
BETREIBER_POOLS_VORGABE = ("alle",)
_POOL_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


_PFAD_UMFANG = re.compile(r"^/ai/[a-z0-9_-]+(/[a-z0-9_-]+)*$")


def _umfang_gueltig(u: str) -> bool:
    from ai.services import dienstweg
    return u in dienstweg.DIENSTE or bool(_PFAD_UMFANG.fullmatch(u))


def _freigaben_lesen(roh) -> Optional[dict]:
    """{pool: None (alle Dienste) | (umfang, ...)}; None, wenn leer oder ein Eintrag ungueltig ist."""
    if isinstance(roh, str):
        teile = [t.strip().lower() for t in roh.split(",")]
    elif isinstance(roh, (list, tuple)):
        teile = [str(t).strip().lower() for t in roh]
    else:
        return None
    aus: dict = {}
    for t in (t for t in teile if t):
        name, gleich, rest = (x.strip() for x in t.partition("="))
        if not _POOL_NAME.fullmatch(name) or name in aus:
            return None
        if not gleich:
            aus[name] = None
            continue
        umfang = [u.strip() for u in rest.split("+")]
        if not umfang or not all(_umfang_gueltig(u) for u in umfang):
            return None
        aus[name] = tuple(dict.fromkeys(umfang))
    return aus or None


def betreiber_freigaben() -> dict:
    """Pools, deren Mitglieder die Wege des Betreibers nutzen duerfen, je mit Umfang (None = alle Dienste).
    Fail-closed: ein ungueltiger Wert heisst kein Pool."""
    from ai.services import config_schnappschuss as cs
    roh = cs.wert(BETREIBER_POOLS_CONFIG)
    if roh is None:
        roh = (os.getenv(BETREIBER_POOLS_ENV) or "").strip() or None
    if roh is None:
        return {p: None for p in BETREIBER_POOLS_VORGABE}
    freigaben = _freigaben_lesen(roh)
    if freigaben is None:
        logger.error("mandant_wege: Betreiber-Pools %r ungueltig, kein Pool traegt Betreiberwege", roh)
        return {}
    return freigaben


def betreiber_pools() -> tuple:
    """Namen der Pools aus `betreiber_freigaben()` (fail-closed: leer)."""
    return tuple(betreiber_freigaben())


def betreiber_pools_herkunft() -> str:
    from ai.services import config_schnappschuss as cs
    if cs.wert(BETREIBER_POOLS_CONFIG) is not None:
        return "config"
    return "umgebung" if (os.getenv(BETREIBER_POOLS_ENV) or "").strip() else "vorgabe"


def umfang_deckt(umfang: Optional[tuple], dienst: str, pfad: Optional[str] = None) -> bool:
    """None deckt alles; sonst der Dienst selbst oder ein Pfad-Umfang, unter dem `pfad` liegt."""
    if umfang is None:
        return True
    return any(u == dienst or (u.startswith("/") and pfad is not None and _unter(pfad, u)) for u in umfang)


def pool_sperre(w, mandant: str, dienst: str, pfad: Optional[str] = None) -> Optional[HTTPException]:
    """#6584: None, wenn der Pool-Weg `w` fuer diesen Dienst (bzw. Pfad) die Wege des Betreibers nutzen darf,
    sonst 403. Ohne `pfad` (z. B. /ai/verarbeitung) zaehlen nur Dienst-Umfaenge."""
    freigaben = betreiber_freigaben()
    if not w.pool or w.pool not in freigaben:
        return HTTPException(status_code=403, detail={
            "error": "dienstweg_nicht_nutzbar", "grund": "pool_ohne_betreiberweg", "mandant": mandant,
            "dienst": dienst, "weg": "pool", "pool": w.pool,
            "hint": "Dieser Pool traegt keine Wege des Betreibers. Es laeuft kein Weg des Betreibers."})
    umfang = freigaben[w.pool]
    if umfang_deckt(umfang, dienst, pfad):
        return None
    return HTTPException(status_code=403, detail={
        "error": "dienstweg_nicht_nutzbar", "grund": "pool_dienst_nicht_freigegeben", "mandant": mandant,
        "dienst": dienst, "weg": "pool", "pool": w.pool, "umfang": list(umfang),
        "hint": "Dieser Pool traegt die Wege des Betreibers nur fuer den genannten Umfang. "
                "Es laeuft kein Weg des Betreibers."})


POOL_DECKEL_VORGABE = {"bild": 50, "video": 10}
POOL_DECKEL_SONST = 200


def _ohne_doppelte(paare: list) -> dict:
    """JSON-Objekt, in dem ein mehrfach genannter Schluessel ungueltig ist (None). json nimmt sonst den letzten."""
    aus: dict = {}
    for schluessel, wert in paare:
        aus[schluessel] = None if schluessel in aus else wert
    return aus


def pool_deckel(dienst: str, pool: Optional[str] = None, mandant: Optional[str] = None) -> int:
    """Tagesdeckel je Mandant und Dienst auf dem Pool-Weg (MANDANT_POOL_TAG als JSON, z. B. {"bild": 50}).
    Ein Schluessel `<pool>:<dienst>` (z. B. {"bilder:bild": 12}) gilt fuer diesen Pool vor dem Dienst,
    ein Schluessel `<mandant>/<pool>:<dienst>` nur fuer diesen Mandanten und vor beiden (#4462).
    Gueltig sind nur ganze Zahlen ab 0. Ein anderer Wert oder ein doppelter Schluessel sperrt genau diesen
    Schluessel (0), eine leere oder unlesbare Tabelle alle: Ein Tippfehler erhoeht nie eine Grenze. Die Vorgaben
    gelten nur, wenn die Variable fehlt oder die Tabelle den Schluessel nicht nennt."""
    werte = {**POOL_DECKEL_VORGABE, "sonst": POOL_DECKEL_SONST}
    roh = os.getenv("MANDANT_POOL_TAG")
    if roh is not None:
        try:
            tabelle = json.loads(roh, object_pairs_hook=_ohne_doppelte)
        except ValueError:
            tabelle = None
        if not isinstance(tabelle, dict):
            logger.warning("mandant_wege: MANDANT_POOL_TAG leer oder unlesbar, der Pool-Weg ist gesperrt")
            return 0
        for schluessel, wert in tabelle.items():
            if type(wert) is not int or wert < 0:                  # bool ist ein int, deshalb type()
                logger.warning("mandant_wege: MANDANT_POOL_TAG[%s] ungueltig, gesperrt", schluessel)
                wert = 0
            werte[schluessel] = wert
    if pool and mandant and f"{mandant}/{pool}:{dienst}" in werte:
        return werte[f"{mandant}/{pool}:{dienst}"]
    if pool and f"{pool}:{dienst}" in werte:
        return werte[f"{pool}:{dienst}"]
    return werte.get(dienst, werte["sonst"])


def _zaehlen(mandant: str, dienst: str) -> int:
    """Zaehlt einen Aufruf des Tages und gibt den neuen Stand zurueck (nur Zahlen, kein Inhalt)."""
    import fcntl
    d = Path(os.getenv("MANDANT_WEGE_DIR") or "/var/lib/api-ai/mandant_wege") / "zaehler"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{datetime.now():%Y-%m-%d}_{mandant}_{dienst}.txt"
    with open(p, "a+", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        try:
            n = int((f.read() or "0").strip() or 0)
        except ValueError:
            n = 0
        n += 1
        f.seek(0)
        f.truncate()
        f.write(str(n))
    return n


async def urteil(pfad: str, mandant: str, mensch: Optional[str]) -> Optional[HTTPException]:
    """None: Der Mandant darf diesen Pfad nutzen (Pool-Weg innerhalb des Deckels).
    Sonst die Abweisung mit Grund."""
    dienst = dienst_fuer(pfad)
    if dienst is None:
        return HTTPException(status_code=403, detail={
            "error": "dienstweg_nicht_nutzbar", "grund": "kein_dienst_fuer_pfad", "mandant": mandant,
            "hint": "Dieser Pfad gehoert zu keinem Dienst des Zugangsregisters und laeuft nur fuer den Betreiber."})
    from ai.services import dienstweg
    try:
        w = await dienstweg.aufloesen(mandant, dienst, mensch)
    except HTTPException as e:
        return e
    if w.weg == "pool":
        sperre = pool_sperre(w, mandant, dienst, pfad)
        if sperre is not None:
            return sperre
        grenze = pool_deckel(dienst, w.pool, mandant)
        n = _zaehlen(mandant, dienst)
        if n > grenze:
            return HTTPException(status_code=429, detail={
                "error": "kontingent", "grund": "pool_tagesdeckel", "mandant": mandant, "dienst": dienst,
                "weg": "pool", "pool": w.pool, "grenze": grenze,
                "hint": "Der Tagesdeckel dieses Mandanten auf dem gemeinsamen Pool ist erreicht."})
        return None
    return HTTPException(status_code=503, detail={
        "error": "weg_nicht_auf_dem_kern", "mandant": mandant, "dienst": dienst, "weg": w.weg,
        "anbieter": w.anbieter, "quelle": w.quelle,
        "hint": "Dieser Weg laeuft auf den Rechnern des Mandanten bzw. mit seinem Schluessel; auf dem Kern "
                "gibt es ihn fuer diesen Pfad noch nicht. Es laeuft kein Weg des Betreibers."})


async def pruefen(pfad: str, mandant: Optional[str], jwt_typ: Optional[str],
                  mensch_kopf: Optional[str], aufrufer: str) -> Optional[JSONResponse]:
    """None = weiter. Sonst die Abweisung (nur im Modus `an`)."""
    m = modus()
    if m == "aus" or mandant is None or _eigene(pfad):
        return None
    from ai.services import verarbeitung as v
    if mandant == v.betreiber():
        return None
    try:
        mensch = mensch_kopf if jwt_typ == "service" else None
        e = await urteil(pfad, mandant, mensch)
    except Exception as fehler:                                    # noqa: BLE001
        logger.warning("mandant_wege: Pruefung gescheitert (%s) mandant=%s pfad=%s",
                       type(fehler).__name__, mandant, pfad)
        e = HTTPException(status_code=503, detail={"error": "dienstweg_nicht_lesbar", "grund": "pruefung_fehler",
                                                   "mandant": mandant})
    if e is None:
        _vermerken({"ts": datetime.now().astimezone().isoformat(timespec="seconds"), "modus": m, "mandant": mandant,
                    "pfad": pfad, "aufrufer": (aufrufer or "?")[:64], "status": 200, "error": None,
                    "grund": "pool", "dienst": dienst_fuer(pfad), "weg": "pool", "anbieter": None})
        return None
    d = e.detail if isinstance(e.detail, dict) else {"error": str(e.detail)}
    _vermerken({"ts": datetime.now().astimezone().isoformat(timespec="seconds"), "modus": m, "mandant": mandant,
                "pfad": pfad, "aufrufer": (aufrufer or "?")[:64], "status": e.status_code,
                "error": d.get("error"), "grund": d.get("grund"), "dienst": d.get("dienst"),
                "weg": d.get("weg"), "anbieter": d.get("anbieter")})
    if m == "beobachten":
        logger.warning("mandant_wege beobachten: mandant=%s pfad=%s aufrufer=%s wuerde %s %s/%s", mandant, pfad,
                       (aufrufer or "?")[:64], e.status_code, d.get("error"), d.get("grund"))
        return None
    logger.warning("mandant_wege: abgewiesen mandant=%s pfad=%s aufrufer=%s %s %s/%s", mandant, pfad,
                   (aufrufer or "?")[:64], e.status_code, d.get("error"), d.get("grund"))
    return JSONResponse(status_code=e.status_code, content={"detail": d})
