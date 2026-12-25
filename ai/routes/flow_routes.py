"""
Google-Flow-Routen — Veo/Omni-Videos ueber useapi.net (Alex, 14.11.2026).

POST /ai/genvideo/flow               — Auftrag abgeben (Text, Startbild oder ein Video zum Bearbeiten)
GET  /ai/genvideo/flow/status/{id}   — Stand abfragen; fertige Clips landen
                                       einmal im Storage und werden einmal gebucht
GET  /ai/genvideo/flow/account       — verknuepfte Konten, Guthaben, Captchas

Hintergrund: Alex hat ein Google-Ultra-Abo. Flow hat keine offizielle API;
useapi.net haelt eine Anmeldung in seinem Google-Konto und reicht Auftraege
an Flow weiter. Gerechnet wird in Flow-Credits des Ultra-Kontos, dazu je
Erzeugung eine Captcha-Loesung (300 frei, danach ein bezahlter Anbieter).
Deshalb dieselbe Bremse wie bei allen Medienpfaden: `confirm_api_billing`.
Den Euro-Deckel der API-Pfade beruehrt das nicht, es ist ein eigener Topf.

Upstream: https://api.useapi.net/v1/google-flow (Bearer USEAPI_TOKEN).
Die Ergebnis-Links von Google verfallen nach ~6 h, darum der Storage.
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException
from ai import auth_guard as _ag
from ai.services import privat_ablage as _pab  # 6701/I21
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
router = APIRouter()

FLOW_BASE = os.getenv("USEAPI_FLOW_BASE", "https://api.useapi.net/v1/google-flow")

# Modelle und erlaubte Dauern laut useapi-Doku (14.11.2026). Flow nimmt
# falsche Werte mit 400 zurueck, aber erst nach der Captcha-Loesung — also
# hier pruefen, bevor etwas verbraucht wird.
VEO_DAUERN = (4, 6, 8)
MODELLE: Dict[str, tuple] = {
    "veo-3.1-fast": VEO_DAUERN,
    "veo-3.1-quality": (8,),
    "veo-3.1-lite": VEO_DAUERN,
    "veo-3.1-lite-low-priority": VEO_DAUERN,
    "omni-flash": (4, 6, 8, 10),
    "omni-flash-1.2": tuple(range(3, 16)),
}
VORGABE_MODELL = os.getenv("FLOW_DEFAULT_MODEL", "veo-3.1-fast")

# Google hat diese Modelle am 05.12.2026 eingestellt. useapi nimmt die Namen weiter an und rechnet mit dem Nachfolger.
EINGESTELLT = {"veo-3.1-fast": "veo-3.1-lite", "veo-3.1-quality": "omni-flash-1.2", "omni-flash": "omni-flash-1.2"}

# Credits je Clip mit Ultra (Doku 14.12.2026). Nur Schaetzung fuer
# max_credits und die Antwort; die Wahrheit ist `remainingCredits`.
_CREDITS_FEST = {"veo-3.1-lite": 5, "veo-3.1-lite-low-priority": 0}


def credits_schaetzung(modell: str, dauer: int, aufloesung: str, anzahl: int) -> Optional[int]:
    modell = EINGESTELLT.get(modell, modell)
    if modell in _CREDITS_FEST:
        je = _CREDITS_FEST[modell]
    elif modell == "omni-flash-1.2":
        basis = 1 if aufloesung == "360p" else 3
        je = basis * min(dauer, 10) + 2 * basis * max(0, dauer - 10)
    else:
        je = None
    return None if je is None else je * anzahl


_SEITEN = {"landscape": "landscape", "16:9": "landscape", "quer": "landscape",
           "portrait": "portrait", "9:16": "portrait", "hoch": "portrait"}


def _token() -> str:
    t = os.getenv("USEAPI_TOKEN", "")
    if not t:
        raise HTTPException(status_code=503, detail={
            "error": "flow_not_configured",
            "hint": "USEAPI_TOKEN ist auf diesem Host nicht gesetzt (/etc/api-ai/useapi.env).",
        })
    return t


def _client(timeout: float = 60.0) -> httpx.AsyncClient:
    """Eigene Fabrik, damit Tests den Transport tauschen koennen."""
    return httpx.AsyncClient(timeout=timeout)


def _fehler_text(r: httpx.Response) -> Any:
    try:
        return r.json()
    except Exception:
        return r.text[:300]


async def _flow(method: str, pfad: str, *, json_body: Optional[dict] = None,
                inhalt: Optional[bytes] = None, content_type: Optional[str] = None,
                timeout: float = 60.0) -> Dict[str, Any]:
    kopf = {"Authorization": f"Bearer {_token()}"}
    if content_type:
        kopf["Content-Type"] = content_type
    async with _client(timeout=timeout) as c:
        r = await c.request(method, f"{FLOW_BASE}{pfad}", json=json_body, content=inhalt, headers=kopf)
    if r.status_code >= 400:
        detail = {"error": "flow_error", "flow_status": r.status_code, "flow": _fehler_text(r)}
        if r.status_code == 429 and r.headers.get("retry-after"):
            detail["retry_after_s"] = r.headers.get("retry-after")
        if r.status_code == 596:
            detail["hint"] = ("Die Google-Anmeldung bei useapi ist abgelaufen. Alex muss das Konto "
                              "einmal neu verknuepfen: https://useapi.net/assets/setup-browser/google-flow.html")
        # 4xx von Flow reichen wir als solche durch (der Aufrufer kann sie
        # beheben), alles andere ist ein Upstream-Fehler.
        status = r.status_code if r.status_code in (400, 402, 403, 404, 408, 429) else 502
        raise HTTPException(status_code=status, detail=detail)
    try:
        return r.json()
    except Exception:
        raise HTTPException(status_code=502, detail={"error": "flow_non_json", "text": r.text[:200]})


# --- Auftragsablage ---------------------------------------------------------

def _ablage() -> Path:
    return Path(os.getenv("FLOW_JOBS_DIR") or "/var/lib/api-ai/flow_jobs")


_JOB_ID = re.compile(r"^[A-Za-z0-9:._@%-]{1,200}$")


def _job_pfad(job_id: str) -> Path:
    if not _JOB_ID.match(job_id or ""):
        raise HTTPException(status_code=422, detail={"error": "invalid_job_id"})
    sicher = job_id.replace("/", "_").replace(":", "_")
    return _ablage() / f"{sicher}.json"


@asynccontextmanager
async def _gesperrt(job_id: str, frist_s: float = 300.0):
    """Sperre je Auftrag ueber Worker hinweg. Nicht blockierend versucht:
    ein blockierendes flock im selben Prozess hielte die Ereignisschleife an,
    waehrend der Halter gerade hochlaedt — Verklemmung."""
    d = _ablage()
    d.mkdir(parents=True, exist_ok=True)
    ende = time.monotonic() + frist_s
    with open(_job_pfad(job_id).with_suffix(".lock"), "a") as f:
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > ende:
                    raise HTTPException(status_code=409, detail={"error": "flow_job_busy",
                                                                 "hint": "Wird gerade gesichert; gleich erneut abfragen."})
                await asyncio.sleep(0.5)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _lesen(job_id: str) -> Dict[str, Any]:
    p = _job_pfad(job_id)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _schreiben(job_id: str, daten: Dict[str, Any]) -> None:
    p = _job_pfad(job_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(daten, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


# --- Startbilder -------------------------------------------------------------

_SAFETY_TAKT_S = 5.0

# Vertrauliche Ergebnisse (EDERA-EDWARD, 17.11.2026: Produkt-Renderings).
# private=true legt das Ergebnis mit private_media ab und bindet es an den
# Scope des angemeldeten Agenten, damit er es ueber assets_download lesen
# kann. Gleiche Abbildung wie storage-MCP und cloud-api (Post #5250).
_SCOPE_ID_RE = re.compile(r"[A-Za-z0-9._-]+")


def scope_fuer(agent: str) -> Optional[str]:
    if not agent:
        return None
    if len(agent) <= 120 and _SCOPE_ID_RE.fullmatch(agent):
        return f"cloud-session:{agent}"
    roh = agent.encode("utf-8")
    if 2 * len(roh) <= 120:
        return f"cloud-session-x:{roh.hex()}"
    return f"cloud-session-x:h{hashlib.sha256(roh).hexdigest()}"


def privat_ablage(privat: bool, agent: str, quelle: str) -> Dict[str, Any]:
    """Ablage-Optionen fuer _datei_sichern. Gebunden wird nur an ein geprueftes JWT."""
    if not privat:
        return {}
    return {"privat": True, "grant_scope": scope_fuer(agent) if quelle == "jwt" else None}


def _quell_adresse(wert: str, anfrage: str = "?variant=full") -> str:
    """Storage-ID oder Adresse -> Adresse."""
    w = str(wert).strip()
    if w.isdigit():
        basis = os.getenv("STORAGE_API_URL", "https://api-storage.arkturian.com").rstrip("/")
        return f"{basis}/storage/media/{int(w)}{anfrage}"
    return w


async def _quelle_laden(wert: str, was: str, grenze_mb: int, arten: tuple) -> tuple:
    """Datei des Aufrufers holen (SSRF-geprueft, Storage-Schluessel nur fuer eigene Links) -> (Bytes, Typ).
    `was` (image, video) steht in den Fehlern."""
    from ai.clients import storage_abruf as sa
    url = _quell_adresse(wert, "" if was == "video" else "?variant=full")
    grenze = grenze_mb * 1024 * 1024
    frist = time.monotonic() + sa.SAFETY_WARTEN_S
    try:
        while True:
            try:
                async with httpx.AsyncClient(timeout=60.0, follow_redirects=False) as c:
                    async with sa.oeffne(c, url, mit_schluessel=False) as r:  # #2659/#2938: Aufrufer-Adresse, kein Dienstschluessel
                        typ = (r.headers.get("content-type") or "").split(";")[0].strip().lower()
                        buf = bytearray()
                        async for teil in r.aiter_bytes(65536):
                            buf.extend(teil)
                            if len(buf) > grenze:
                                raise HTTPException(status_code=422, detail={"error": f"{was}_too_large",
                                                                             "max_mb": grenze_mb})
                break
            except sa.SicherheitAusstehend:
                # Frisch hochgeladen, Storage prueft noch (~1 min, Tschepp 14.11.): warten statt scheitern.
                if time.monotonic() >= frist:
                    raise HTTPException(status_code=422, detail=sa.ausstehend_detail(url))
                await asyncio.sleep(_SAFETY_TAKT_S)
    except HTTPException:
        raise
    except sa.PrivateDatei:
        raise HTTPException(status_code=403, detail=sa.private_media_detail(url))
    except sa.GesperrteDatei:
        raise HTTPException(status_code=451, detail=sa.gesperrt_detail(url))
    except sa.ZielGesperrt as e:
        raise HTTPException(status_code=422, detail=sa.ziel_gesperrt_detail(e))
    except Exception as e:
        raise HTTPException(status_code=422, detail={"error": f"{was}_fetch_failed",
                                                     "url": sa.ohne_anfrage(url), "reason": type(e).__name__})
    if typ not in arten:
        raise HTTPException(status_code=422, detail={"error": f"{was}_type_not_supported", "got": typ,
                                                     "allowed": list(arten)})
    return bytes(buf), typ


async def _asset_anlegen(inhalt: bytes, typ: str, timeout: float = 60.0) -> str:
    """Bei useapi ablegen, also an Google geben. Liefert die mediaGenerationId."""
    antwort = await _flow("POST", "/assets", inhalt=inhalt, content_type=typ, timeout=timeout)
    mid = (antwort.get("mediaGenerationId") or {}).get("mediaGenerationId")
    if not mid:
        raise HTTPException(status_code=502, detail={"error": "flow_asset_without_id"})
    return mid


async def _bild_hochladen(wert: str) -> str:
    return await _asset_anlegen(*await _quelle_laden(wert, "image", 20, ("image/png", "image/jpeg", "image/webp")))


# --- Video bearbeiten (#6886) ---------------------------------------------------

VIDEO_MODELL = "omni-flash-1.2"     # nur dieses Modell nimmt ein Video an (useapi-Doku 14.12.2026)
VIDEO_MAX_MB = 100
VIDEO_BILDER_JE_S = 24              # Flow zaehlt den Ausschnitt immer mit 24 Bildern je Sekunde
# 3 s wie beim Erzeugen: Am 15.12.2026 lehnte Google 2 s ab (UNSUPPORTED_MODEL_PARAMETERS) und nahm 3 s.
VIDEO_MIN_BILDER, VIDEO_MAX_BILD, VIDEO_SICHER_BILDER = 72, 360, 240     # 3 s, 15 s, 10 s
# Marken im ftyp-Kasten von MP4-Dateien. QuickTime (`qt  `) benutzt denselben Aufbau und wird hier abgelehnt.
VIDEO_MARKEN = re.compile(rb"iso[m2-9]|mp4[12]|avc1|M4V[ HP]|MSNV|dash")
VIDEO_HINWEIS_LANG = ("Laut Anbieter scheitern Bearbeitungen hochgeladener Videos ueber 10 s meist bei Google. "
                      "Besser mit video_start_s/video_end_s in Stuecke teilen.")


def _mp4_vollstaendig(inhalt: bytes) -> bool:
    """Ein MP4 ist eine Folge von Kaesten (Laenge, Art). Vorn steht `ftyp` mit einer MP4-Marke, jeder Kasten liegt ganz
    in der Datei, und Verzeichnis (`moov`) und Bilddaten (`mdat`) sind da. Eine abgeschnittene Datei faellt hier auf."""
    if inhalt[4:8] != b"ftyp" or not VIDEO_MARKEN.fullmatch(inhalt[8:12]):
        return False
    stelle, arten = 0, set()
    while stelle < len(inhalt):
        kopf = 8
        laenge = int.from_bytes(inhalt[stelle:stelle + 4], "big")
        if laenge == 1:                                             # 64-Bit-Laenge hinter der Art
            kopf, laenge = 16, int.from_bytes(inhalt[stelle + 8:stelle + 16], "big")
        elif laenge == 0:                                           # reicht bis zum Ende der Datei
            laenge = len(inhalt) - stelle
        if laenge < kopf or stelle + laenge > len(inhalt):
            return False
        arten.add(inhalt[stelle + 4:stelle + 8])
        stelle += laenge
    return {b"moov", b"mdat"} <= arten


def _video_messen(inhalt: bytes) -> Dict[str, Any]:
    """Laenge und Masse. Gemessen wird vor dem Hochladen: Danach laege der Film schon bei Google.

    Dass es ein ganzes MP4 ist, belegt sein Aufbau, bevor ffprobe die fremde Datei liest. ffprobe selbst darf nur den
    einen Demuxer und nur die lokale Datei benutzen. Es zaehlt die Bilder, die wirklich in der Datei stehen: Das
    Verzeichnis allein verspricht auch Bilder, die fehlen. Dekodiert wird nicht. Fehler nennen nie Text aus der Datei
    oder von ffprobe."""
    unlesbar = HTTPException(status_code=422, detail={"error": "video_unreadable",
                                                      "hint": ("Erwartet wird ein vollstaendiges MP4 mit Bildspur "
                                                               "(nicht fragmentiert).")})
    if not _mp4_vollstaendig(inhalt):
        raise unlesbar
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(inhalt)
        f.flush()
        try:
            r = subprocess.run(["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", "mov",
                                "-select_streams", "V:0", "-count_packets", "-show_entries",
                                "stream=width,height,duration,nb_frames,nb_read_packets:stream_side_data=rotation:format=duration",
                                "-of", "json", f.name], capture_output=True, text=True, timeout=30)
        except FileNotFoundError:
            raise HTTPException(status_code=503, detail={"error": "ffprobe_missing"})
        except subprocess.TimeoutExpired:
            raise unlesbar
    # Auch bei rc 0 meldet ffprobe Schaeden nur als Text, etwa ein angeschnittenes letztes Bild, das mitgezaehlt wird.
    if r.returncode != 0 or r.stderr.strip():
        raise unlesbar
    try:
        d = json.loads(r.stdout)
        bild = d["streams"][0]
        breite, hoehe = int(bild["width"]), int(bild["height"])
        dauer = float(bild.get("duration") or d["format"]["duration"])       # die Tonspur ist oft laenger als das Bild
        if breite <= 0 or hoehe <= 0 or not (math.isfinite(dauer) and dauer > 0):
            raise ValueError("Masse")
        if not 0 < int(bild["nb_frames"]) == int(bild["nb_read_packets"]):      # fehlt eines: KeyError
            raise ValueError("Bilder fehlen")
        gedreht = any(abs(int(float(x.get("rotation") or 0))) % 180 == 90 for x in bild.get("side_data_list") or [])
    except (ValueError, KeyError, IndexError, TypeError):
        raise unlesbar
    if gedreht:
        breite, hoehe = hoehe, breite
    return {"dauer_s": dauer, "seite": "portrait" if hoehe > breite else "landscape"}


def _ausschnitt(dauer: float, von: float, bis: Optional[float]) -> tuple:
    """-> (erstes Bild, Endbild), genau so, wie sie an Flow gehen. Laenge, Hinweis und Kosten folgen nur daraus.
    Flow zaehlt bis 360, der Ausschnitt muss also in den ersten 15 s liegen. Was darueber hinausgeht, schnitte Flow
    still ab, hier wird es abgelehnt."""
    film = math.floor(dauer * VIDEO_BILDER_JE_S + 0.01)         # nur ganze Bilder; 15,02 s sind 360
    start = round(von * VIDEO_BILDER_JE_S)
    ende = film if bis is None else min(round(bis * VIDEO_BILDER_JE_S), film)
    if ende > VIDEO_MAX_BILD or ende - start < VIDEO_MIN_BILDER:
        raise HTTPException(status_code=422, detail={
            "error": "video_range_invalid", "video_duration_s": round(dauer, 2),
            "range": [von, round(ende / VIDEO_BILDER_JE_S, 2)], "min_s": 3, "latest_end_s": 15,
            "hint": ("Flow liest nur die ersten 15 s. Ausschnitt mit video_start_s und video_end_s waehlen, "
                     "spaetere Stellen vorher als eigenes MP4 schneiden.")})
    return start, ende


# --- Ergebnis sichern --------------------------------------------------------

def _konto_fuer_akte() -> Dict[str, Any]:
    """6701/I21: Ein privater Auftrag merkt sich Inhaberin und Status in der Akte,
    denn das Video wird oft erst bei einer spaeteren Statusabfrage gesichert."""
    from ai.services import aufruf
    a = aufruf.privat()
    return {"konto": a.fuer_akte()} if a.privat else {}


def _konto_aus_akte(akte: Dict[str, Any]):
    from ai.services.privat_auftrag import OFFEN, Auftrag
    k = akte.get("konto")
    return Auftrag.aus_akte(k) if isinstance(k, dict) else OFFEN


async def _video_sichern(url: str, collection_id: Optional[str], link_id: Optional[str],
                         name: str, **ablage) -> Dict[str, Any]:
    return await _datei_sichern(url, None, "video/mp4", collection_id, link_id, name, **ablage)


def _host(url: Optional[str]) -> Optional[str]:
    """Nur der Host einer Adresse: Pfad und Abfrage von Google sind signiert."""
    from urllib.parse import urlparse
    try:
        return urlparse(url or "").netloc or None
    except ValueError:
        return None


async def _laden(c: httpx.AsyncClient, url: str, mime: str, grenze: int):
    async with c.stream("GET", url, follow_redirects=True) as r:
        r.raise_for_status()
        buf = bytearray()
        async for teil in r.aiter_bytes(65536):
            buf.extend(teil)
            if len(buf) > grenze:
                raise ValueError("file exceeds size cap")
        return buf, (r.headers.get("content-type") or mime).split(";")[0].strip() or mime


async def _asset_adresse(media_id: str) -> Optional[str]:
    """Frische signierte Adresse ueber useapi (GET /assets/{mediaGenerationId}).

    Seit 15.12.2026 antwortet Google auf die fifeUrl (lh3.googleusercontent.com/asb/…)
    mit 403; /assets liefert eine Adresse auf flow-content.google (#6724)."""
    from urllib.parse import quote
    antwort = await _flow("GET", f"/assets/{quote(media_id, safe='')}")
    return antwort.get("url") or None


_BILD_ENDUNG = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}


def _bild_typ(buf: bytes, mime: str) -> str:
    """Bildtyp aus den ersten Bytes; ohne bekannte Kennung gilt der gemeldete Typ (#6805)."""
    if buf[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if buf[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if buf[:4] == b"RIFF" and buf[8:12] == b"WEBP":
        return "image/webp"
    return mime


def _name_passend(name: str, mime: str) -> str:
    """Endung passend zum Bildtyp; andere Typen (Video) behalten den Namen."""
    endung = _BILD_ENDUNG.get(mime)
    return os.path.splitext(name)[0] + endung if endung else name


async def _datei_sichern(url: Optional[str], inhalt: Optional[bytes], mime: str,
                         collection_id: Optional[str], link_id: Optional[str], name: str,
                         privat: bool = False, grant_scope: Optional[str] = None,
                         mandant: Optional[str] = None, konto=None,
                         media_id: Optional[str] = None) -> Dict[str, Any]:
    """Ergebnis von Google (Link oder Bytes) in den Storage legen.

    `mandant`: Herkunft fuer storage-api (#4132). Spaet gesicherte Videos nehmen
    ihn aus der Akte des Auftrags, sonst gilt der gepruefte Mandant des Aufrufs.
    `media_id`: mediaGenerationId; scheitert der Link mit einem HTTP-Status, holt
    AiApi einmal eine frische Adresse ueber /assets (#6724)."""
    from ai.services import aufruf
    from ai.clients.storage_client import storage_api_key, zurueckgehalten
    storage_url = os.getenv("STORAGE_API_URL", "https://api-storage.arkturian.com")
    grenze = int(os.getenv("FLOW_MAX_VIDEO_MB", "500")) * 1024 * 1024
    try:
        async with _client(timeout=300.0) as c:
            if inhalt is not None:
                buf = bytearray(inhalt)
            else:
                try:
                    buf, mime = await _laden(c, url, mime, grenze)
                except httpx.HTTPStatusError as e:
                    if not media_id:
                        raise
                    logger.warning("flow: Link %s von %s, hole Adresse ueber /assets",
                                   e.response.status_code, _host(str(e.request.url)))
                    try:
                        frisch = await _asset_adresse(media_id)
                    except HTTPException as fe:
                        logger.warning("flow: /assets gescheitert: %s",
                                       (fe.detail or {}).get("flow_status") if isinstance(fe.detail, dict)
                                       else fe.status_code)
                        raise e
                    if not frisch:
                        raise
                    buf, mime = await _laden(c, frisch, mime, grenze)
            mime = _bild_typ(bytes(buf[:12]), mime)
            name = _name_passend(name, mime)
            daten = {"is_public": "false" if privat else "true", "analyze": "false", "ai_mode": "none",
                     "reuse_existing": "false"}
            if privat:
                daten["private"] = "true"
                if grant_scope:
                    daten["grant_scope"] = grant_scope
            if collection_id:
                daten["collection_id"] = collection_id
            if link_id:
                daten["link_id"] = link_id
            koepfe = {"X-API-KEY": storage_api_key(), **aufruf.herkunft_kopf(mandant)}
            # 6701/I21: Auftrag eines privaten Kontos -> verschluesselt im Namen der Inhaberin.
            # `konto` kommt bei spaet gesicherten Videos aus der Akte des Auftrags.
            konto_privat = _pab.vorbereiten(daten, koepfe, konto)
            up = await c.post(f"{storage_url}/storage/upload",
                              files={"file": (name, bytes(buf), mime)},
                              data=daten, headers=koepfe)
            _pab.antwort_pruefen(up, konto_privat)
            up.raise_for_status()
            antwort = up.json()
            sid = antwort.get("id")
            out = {"storage_object_id": sid,
                   "storage_url": f"https://api-storage.arkturian.com/storage/media/{sid}" if sid else None}
            if privat:
                out["private"] = True
                out["grant_scope"] = antwort.get("grant_scope")  # was Storage wirklich gebunden hat
                if not antwort.get("grant_scope"):
                    out["hint"] = ("Privat abgelegt, aber an keinen Agenten gebunden (kein JWT): "
                                   "lesen nur Besitzer und Admins.")
            elif not konto_privat:
                out.update(zurueckgehalten(antwort))
            return out
    except Exception as e:
        out = {"storage_object_id": None, "save_error": type(e).__name__}
        if isinstance(e, httpx.HTTPStatusError):
            out["save_status"] = e.response.status_code
            out["save_host"] = _host(str(e.request.url))
        logger.warning("flow: Sichern fehlgeschlagen: %s %s von %s", out["save_error"],
                       out.get("save_status", "-"), out.get("save_host", "-"))
        return out


def _clips(job: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(((job.get("response") or {}).get("media")) or [])


async def _abschliessen(job_id: str, job: Dict[str, Any], *, sichern: bool,
                        collection_id: Optional[str], link_id: Optional[str]) -> Dict[str, Any]:
    """Fertigen Auftrag einmal sichern und einmal buchen. Mehrfaches Abfragen
    (MCP-Agenten pollen) darf weder doppelt hochladen noch doppelt zaehlen."""
    async with _gesperrt(job_id):
        akte = _lesen(job_id)
        gesichert: Dict[str, Any] = dict(akte.get("gesichert") or {})
        offen = False
        for i, m in enumerate(_clips(job)):
            mid = m.get("mediaGenerationId") or f"clip{i}"
            if mid in gesichert and gesichert[mid].get("storage_object_id"):
                continue
            if not sichern:
                continue
            if not m.get("videoUrl"):
                offen = True  # Google liefert den Link manchmal spaeter nach
                continue
            gesichert[mid] = await _video_sichern(m["videoUrl"], akte.get("collection_id", collection_id),
                                                  akte.get("link_id", link_id), f"flow_{i}_{int(time.time())}.mp4",
                                                  **privat_ablage(bool(akte.get("private")),
                                                                  akte.get("agent") or "", akte.get("quelle") or ""),
                                                  **({"mandant": akte["mandant"]} if akte.get("mandant") else {}),
                                                  konto=_konto_aus_akte(akte),
                                                  media_id=m.get("mediaGenerationId"))
        akte["gesichert"] = gesichert
        if not akte.get("gebucht") and _clips(job):
            from ai.services import bild_verbrauch as bv
            ids = [g.get("storage_object_id") for g in gesichert.values() if g.get("storage_object_id")]
            bv.buchen(agent=akte.get("agent") or bv.UNBEKANNT, quelle=akte.get("quelle") or "keine",
                      art="video", anzahl=len(_clips(job)),
                      model=((job.get("request") or {}).get("model")) or akte.get("model"),
                      routed_via="google-flow", kosten_usd=None,
                      storage_id=ids[0] if len(ids) == 1 else (ids or None), request_id=job_id,
                      mandant=akte.get("mandant"), credits=akte.get("estimated_credits"))
            akte["gebucht"] = True
        _schreiben(job_id, akte)
    return {"gesichert": gesichert, "links_ausstehend": offen}


def _antwort(job_id: str, job: Dict[str, Any], extra: Optional[dict] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"job_id": job_id, "status": job.get("status") or "unknown"}
    clips = []
    gesichert = (extra or {}).get("gesichert") or {}
    for i, m in enumerate(_clips(job)):
        mid = m.get("mediaGenerationId") or f"clip{i}"
        g = gesichert.get(mid) or {}
        clip = {"media_generation_id": m.get("mediaGenerationId"),
                "storage_object_id": g.get("storage_object_id"),
                "storage_url": g.get("storage_url"),
                "flow_url": m.get("videoUrl"),
                "save_error": g.get("save_error")}
        for k in ("private", "grant_scope", "public", "abuse_status", "hint"):
            if k in g:
                clip[k] = g[k]
        clips.append(clip)
    if clips:
        out["clips"] = clips
    resp = job.get("response") or {}
    if resp.get("remainingCredits") is not None:
        out["remaining_credits"] = resp.get("remainingCredits")
    if job.get("status") == "failed":
        out["error"] = job.get("error")
        out["error_code"] = job.get("code")
        if resp.get("failureReasons"):
            out["failure_reasons"] = resp.get("failureReasons")
    if (extra or {}).get("links_ausstehend"):
        out["hint"] = "Google hat noch nicht alle Video-Links geliefert; spaeter erneut abfragen."
    return out


# --- Endpunkte ---------------------------------------------------------------

class FlowVideoRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Szene/Bewegung")
    model: Optional[str] = Field(default=None, description=f"{', '.join(MODELLE)}; Vorgabe {VORGABE_MODELL}")
    aspect_ratio: str = Field(default="landscape", description="landscape (16:9) | portrait (9:16)")
    duration: int = Field(default=8, description="Sekunden; Veo 4/6/8, quality nur 8, omni-flash 4-10, omni-flash-1.2 3-15. Nicht mit reference_video")
    resolution: str = Field(default="720p", description="720p | 360p (360p nur Omni)")
    count: int = Field(default=1, ge=1, le=4, description="Clips je Auftrag (1-4), jeder kostet")
    start_image: Optional[str] = Field(default=None, description="Startbild: Storage-ID oder https-Adresse")
    end_image: Optional[str] = Field(default=None, description="Endbild (braucht start_image)")
    reference_video: Optional[str] = Field(default=None, description=(
        "Video bearbeiten: MP4 als Storage-ID oder https-Adresse, hoechstens 100 MB. ACHTUNG: Der ganze Film geht an "
        "useapi.net und Google und bleibt dort, auch mit private=true und auch, wenn nur ein Ausschnitt bearbeitet "
        "wird. Wer weniger weitergeben darf, schneidet vorher selbst. Nur omni-flash-1.2, nicht mit "
        "start_image/end_image/duration. Das Ergebnis ist so lang wie der Ausschnitt; er ist mindestens 3 s lang, liegt in den ersten 15 s und klappt sicher nur bis 10 s"))
    video_start_s: float = Field(default=0, ge=0, description="Beginn des bearbeiteten Ausschnitts in Sekunden; gesendet wird der ganze Film")
    video_end_s: Optional[float] = Field(default=None, gt=0, description="Ende des bearbeiteten Ausschnitts in Sekunden; gesendet wird der ganze Film")
    wait_for_result: bool = Field(default=False, description="true = bis zum Ende warten (60-180 s)")
    timeout_s: int = Field(default=300, ge=30, le=600)
    save_to_storage: bool = Field(default=True, description="Google-Links verfallen nach ~6 h")
    collection_id: Optional[str] = Field(default="ai-generated-video")
    link_id: Optional[str] = None
    max_credits: Optional[int] = Field(default=None, description="Abbruch vor dem Auftrag, wenn die Schaetzung hoeher liegt")
    private: bool = Field(default=False, description="true = Clips vertraulich ablegen (anonym 403), an den angemeldeten Agenten gebunden. Gilt nur fuer das Ergebnis, Vorlagen gehen immer an useapi.net und Google")
    confirm_api_billing: Optional[bool] = Field(
        default=False, description="Pflicht true: verbraucht Flow-Credits des Ultra-Kontos und Captcha-Loesungen")


def _bearbeiten_pruefen(request: FlowVideoRequest, modell: str) -> None:
    """Was sich mit einem Video nicht vertraegt, vor jedem Aufruf."""
    if modell != VIDEO_MODELL:
        raise HTTPException(status_code=422, detail={"error": "model_without_video_input", "got": modell,
                                                     "allowed": [VIDEO_MODELL]})
    stoert = [n for n in ("duration", "start_image", "end_image")
              if n in request.model_fields_set and getattr(request, n) is not None]
    if stoert:
        raise HTTPException(status_code=422, detail={
            "error": "not_with_reference_video", "fields": stoert,
            "hint": "Das Ergebnis ist so lang wie der Ausschnitt: video_start_s und video_end_s."})
    if request.video_end_s is not None and request.video_end_s <= request.video_start_s:
        raise HTTPException(status_code=422, detail={"error": "video_range_invalid",
                                                     "hint": "video_end_s muss nach video_start_s liegen."})


@router.post("/genvideo/flow")
async def flow_video(request: FlowVideoRequest,
                     authorization: Optional[str] = Header(default=None),
                     x_agent_name: Optional[str] = Header(default=None, alias="X-Agent-Name")):
    """Video ueber Google Flow (Veo 3.1 / Omni) mit Alex' Ultra-Konto."""
    if not request.confirm_api_billing:
        raise HTTPException(status_code=403, detail={
            "error": "api_billing_confirmation_required", "endpoint": "flow-video",
            "hint": ("Verbraucht Flow-Credits des Google-Ultra-Kontos und je Clip eine Captcha-Loesung. "
                     "`confirm_api_billing: true` mitschicken."),
        })
    bearbeiten = request.reference_video is not None
    modell = (request.model or (VIDEO_MODELL if bearbeiten else VORGABE_MODELL)).strip()
    if modell not in MODELLE:
        raise HTTPException(status_code=422, detail={"error": "unknown_model", "got": modell,
                                                     "available": list(MODELLE)})
    if bearbeiten:
        _bearbeiten_pruefen(request, modell)
    elif request.video_start_s or request.video_end_s is not None:
        raise HTTPException(status_code=422, detail={"error": "video_range_requires_reference_video"})
    elif request.duration not in MODELLE[modell]:
        raise HTTPException(status_code=422, detail={"error": "duration_not_supported", "model": modell,
                                                     "got": request.duration, "allowed": list(MODELLE[modell])})
    seite = _SEITEN.get(request.aspect_ratio.strip().lower())
    if not seite:
        raise HTTPException(status_code=422, detail={"error": "invalid_aspect_ratio",
                                                     "allowed": ["landscape", "portrait"]})
    aufl = request.resolution.strip().lower()
    if aufl not in ("720p", "360p") or (aufl == "360p" and modell.startswith("veo")):
        raise HTTPException(status_code=422, detail={"error": "invalid_resolution", "got": request.resolution,
                                                     "hint": "720p; 360p nur bei omni-flash*"})
    if request.end_image and not request.start_image:
        raise HTTPException(status_code=422, detail={"error": "end_image_requires_start_image"})
    _token()  # 503 vor jedem Laden und Hochladen

    body: Dict[str, Any] = {"prompt": request.prompt, "model": modell, "aspectRatio": seite,
                            "resolution": aufl, "count": request.count, "async": True}
    dauer, film = request.duration, None
    if bearbeiten:
        film, _ = await _quelle_laden(request.reference_video, "video", VIDEO_MAX_MB, ("video/mp4",))
        mass = await asyncio.to_thread(_video_messen, film)
        start, ende = _ausschnitt(mass["dauer_s"], request.video_start_s, request.video_end_s)
        body.update({"startFrameIndex_1": start, "endFrameIndex_1": ende})
        bilder = ende - start
        if "aspect_ratio" not in request.model_fields_set:
            body["aspectRatio"] = mass["seite"]
        dauer = math.ceil(bilder / VIDEO_BILDER_JE_S)          # angefangene Sekunden zaehlen voll
    else:
        body["duration"] = dauer
    schaetzung = credits_schaetzung(modell, dauer, aufl, request.count)
    if request.max_credits is not None and schaetzung is not None and schaetzung > request.max_credits:
        raise HTTPException(status_code=422, detail={"error": "over_max_credits",
                                                     "estimated_credits": schaetzung,
                                                     "max_credits": request.max_credits})
    if film is not None:
        body["referenceVideo_1"] = await _asset_anlegen(film, "video/mp4", timeout=300.0)
    if request.start_image:
        body["startImage"] = await _bild_hochladen(request.start_image)
    if request.end_image:
        body["endImage"] = await _bild_hochladen(request.end_image)

    from ai.services import bild_verbrauch as bv
    agent, quelle = bv.aufrufer(authorization, x_agent_name)
    # Nach einem Upload wartet useapi auch bei async rund 30 s, bis Google das Video verarbeitet hat.
    antwort = await _flow("POST", "/videos", json_body=body, timeout=240.0 if bearbeiten else 60.0)
    job_id = antwort.get("jobid") or antwort.get("jobId")
    if not job_id:
        raise HTTPException(status_code=502, detail={"error": "flow_without_job_id"})
    async with _gesperrt(job_id):
        from ai.services import aufruf
        _schreiben(job_id, {"agent": agent, "quelle": quelle, "model": modell, "mandant": aufruf.mandant(),
                            "collection_id": request.collection_id, "link_id": request.link_id,
                            "private": bool(request.private),
                            **_konto_fuer_akte(),
                            "angelegt": time.time(), "estimated_credits": schaetzung})
    logger.info("flow: Auftrag %s (%s, %s, %ss, x%d) von %s", job_id, modell,
                "Bearbeitung" if bearbeiten else "neu", dauer, request.count, agent)

    if not request.wait_for_result:
        out = {"job_id": job_id, "status": antwort.get("status") or "created", "model": modell,
               "estimated_credits": schaetzung,
               "hint": f"Stand: GET /ai/genvideo/flow/status/{job_id} (meist 60-180 s)"}
        if modell in EINGESTELLT:
            out["runs_as"] = EINGESTELLT[modell]
        if bearbeiten:
            out["edit_seconds"] = round(bilder / VIDEO_BILDER_JE_S, 2)
            if bilder > VIDEO_SICHER_BILDER:
                out["warning"] = VIDEO_HINWEIS_LANG
        return out

    frist = time.monotonic() + request.timeout_s
    job: Dict[str, Any] = antwort
    while time.monotonic() < frist:
        await asyncio.sleep(10)
        job = await _flow("GET", f"/jobs/{job_id}")
        if job.get("status") in ("completed", "failed"):
            break
    return await _stand_ausgeben(job_id, job, request.save_to_storage, request.collection_id,
                                 request.link_id, schaetzung)


async def _stand_ausgeben(job_id, job, sichern, collection_id, link_id, schaetzung=None):
    extra = None
    if job.get("status") == "completed":
        extra = await _abschliessen(job_id, job, sichern=sichern,
                                    collection_id=collection_id, link_id=link_id)
    out = _antwort(job_id, job, extra)
    if schaetzung is not None:
        out["estimated_credits"] = schaetzung
    return out


@router.get("/genvideo/flow/account", dependencies=[Depends(_ag.angemeldet)])
async def flow_account():
    """Verknuepfte Google-Konten (Adresse gekuerzt), Gesundheit, Captcha-Guthaben."""
    konten = await _flow("GET", "/accounts")
    try:
        captcha = await _flow("GET", "/accounts/captcha-providers")
    except HTTPException as e:
        captcha = {"error": e.detail}

    def kurz(mail: str) -> str:
        name, _, dom = str(mail).partition("@")
        return f"{name[:1]}***@{dom}" if dom else "***"

    liste = []
    for mail, info in (konten or {}).items():
        eintrag = {"account": kurz(mail)}
        if isinstance(info, dict):
            for k in ("health", "credits", "remainingCredits", "tier", "error", "quarantine"):
                if k in info:
                    eintrag[k] = info[k]
        liste.append(eintrag)
    return {"accounts": liste, "linked": len(liste), "captcha": captcha,
            "setup": "https://useapi.net/assets/setup-browser/google-flow.html" if not liste else None}


@router.get("/genvideo/flow/status/{job_id:path}")
async def flow_status(job_id: str, save_to_storage: bool = True):
    """Stand eines Auftrags. Fertige Clips werden einmal gesichert und gebucht."""
    _job_pfad(job_id)  # Form pruefen
    job = await _flow("GET", f"/jobs/{job_id}")
    return await _stand_ausgeben(job_id, job, save_to_storage, None, None)


# --- Bilder (Nano Banana in Flow, Alex 14.11.2026) ---------------------------

BILD_MODELLE = ("nano-banana-3", "nano-banana-2-lite", "nano-banana-2", "nano-banana-pro")
# #5976 (Alex 10.12.2026): Nano Banana 3 ist Vorgabe; der Schalter bleibt dienstlokal.
BILD_VORGABE = os.getenv("FLOW_IMAGE_DEFAULT_MODEL", "nano-banana-3")
BILD_SEITEN = ("16:9", "4:3", "1:1", "3:4", "9:16", "auto")
# Nur Nano Banana 3 kennt Aufloesung und Denkstufe (useapi: sonst 400) und nimmt 14 Referenzen.
NB3 = "nano-banana-3"
NB3_AUFLOESUNGEN = ("1k", "2k")
NB3_DENKSTUFEN = ("low", "medium", "high")
MAX_REFERENZEN = {NB3: 14}
MAX_REFERENZEN_SONST = 10
UPSCALE_STUFEN = ("2k", "4k", "8k")
# Flow nimmt Nano Banana Pro am 22.12.2026 vom Netz; useapi rechnet danach unter diesem Namen NB3.
ABLAUF_HINWEIS = {
    "nano-banana-pro": ("Google Flow nimmt Nano Banana Pro am 22.12.2026 vom Netz. Danach rechnet Flow "
                        "unter diesem Namen nano-banana-3 (siehe model_name_type je Bild)."),
}


class FlowImageRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    model: Optional[str] = Field(default=None, description=f"{', '.join(BILD_MODELLE)}; Vorgabe {BILD_VORGABE}")
    aspect_ratio: str = Field(default="1:1", description="16:9 | 4:3 | 1:1 | 3:4 | 9:16 | auto (nur mit Referenzen)")
    count: int = Field(default=1, ge=1, le=4, description="Bilder je Auftrag; useapi nimmt sonst 4")
    seed: Optional[int] = Field(default=None, ge=0)
    reference_images: Optional[List[str]] = Field(default=None, description="bis 14 (nano-banana-3) bzw. 10, Storage-ID oder https-Adresse")
    resolution: Optional[str] = Field(default=None, description="nur nano-banana-3: 1k (Vorgabe von Flow) | 2k")
    thinking_level: Optional[str] = Field(default=None, description="nur nano-banana-3: low | medium (Vorgabe von Flow) | high")
    collection_id: Optional[str] = Field(default="ai-generated-image")
    link_id: Optional[str] = None
    upscale: Optional[str] = Field(default=None, description="2k | 4k | 8k (8k nur nano-banana-3 mit resolution 2k): Flow skaliert kostenlos hoch (je Bild eine weitere Captcha-Loesung)")
    private: bool = Field(default=False, description="true = Bilder vertraulich ablegen (anonym 403), an den angemeldeten Agenten gebunden")
    confirm_api_billing: Optional[bool] = Field(
        default=False, description="Pflicht true: je Auftrag eine Captcha-Loesung (300 frei), ggf. Flow-Credits")


def _bilder(antwort: Dict[str, Any]) -> List[Dict[str, Any]]:
    medien = antwort.get("media") or (antwort.get("response") or {}).get("media") or []
    out = []
    for m in medien:
        g = ((m or {}).get("image") or {}).get("generatedImage") or {}
        if g:
            out.append(g)
    return out


@router.post("/genimage/flow")
async def flow_image(request: FlowImageRequest,
                     authorization: Optional[str] = Header(default=None),
                     x_agent_name: Optional[str] = Header(default=None, alias="X-Agent-Name")):
    """Bild ueber Google Flow (Nano Banana) mit Alex' Ultra-Konto; nur Abo, kein Bezahl-Rueckfall."""
    if not request.confirm_api_billing:
        raise HTTPException(status_code=403, detail={
            "error": "api_billing_confirmation_required", "endpoint": "flow-image",
            "hint": ("Laeuft ueber das Google-Ultra-Abo (Flow) und verbraucht je Auftrag eine "
                     "Captcha-Loesung. `confirm_api_billing: true` mitschicken."),
        })
    modell = (request.model or BILD_VORGABE).strip()
    if modell not in BILD_MODELLE:
        raise HTTPException(status_code=422, detail={"error": "unknown_model", "got": modell,
                                                     "available": list(BILD_MODELLE)})
    seite = request.aspect_ratio.strip()
    if seite not in BILD_SEITEN:
        raise HTTPException(status_code=422, detail={"error": "invalid_aspect_ratio", "allowed": list(BILD_SEITEN)})
    refs = list(request.reference_images or [])
    if seite == "auto" and not refs:
        raise HTTPException(status_code=422, detail={"error": "auto_requires_reference"})
    max_refs = MAX_REFERENZEN.get(modell, MAX_REFERENZEN_SONST)
    if len(refs) > max_refs:
        raise HTTPException(status_code=422, detail={"error": "too_many_references", "max": max_refs,
                                                     "model": modell})
    aufloesung = (request.resolution or "").strip().lower() or None
    denkstufe = (request.thinking_level or "").strip().lower() or None
    for feld, wert, erlaubt in (("resolution", aufloesung, NB3_AUFLOESUNGEN),
                                ("thinking_level", denkstufe, NB3_DENKSTUFEN)):
        if wert is None:
            continue
        if modell != NB3:
            raise HTTPException(status_code=422, detail={"error": "option_only_for_model", "field": feld,
                                                         "model": modell, "requires": NB3})
        if wert not in erlaubt:
            raise HTTPException(status_code=422, detail={"error": f"invalid_{feld}", "allowed": list(erlaubt)})
    hoch = (request.upscale or "").strip().lower() or None
    if hoch not in (None, *UPSCALE_STUFEN):
        raise HTTPException(status_code=422, detail={"error": "invalid_upscale", "allowed": list(UPSCALE_STUFEN)})
    if hoch == "8k" and not (modell == NB3 and aufloesung == "2k"):
        # useapi: 8k nur aus einem 2k-Bild von Nano Banana 3, sonst 400 nach der Captcha-Loesung des Bildes.
        raise HTTPException(status_code=422, detail={"error": "upscale_8k_requires", "model": NB3,
                                                     "resolution": "2k"})
    _token()

    body: Dict[str, Any] = {"prompt": request.prompt, "model": modell, "aspectRatio": seite,
                            "count": request.count}
    if request.seed is not None:
        body["seed"] = request.seed
    if aufloesung:
        body["resolution"] = aufloesung
    if denkstufe:
        body["thinkingLevel"] = denkstufe
    for i, ref in enumerate(refs, start=1):
        body[f"reference_{i}"] = await _bild_hochladen(str(ref))

    from ai.services import bild_verbrauch as bv
    from ai.services import dienst_jwt
    agent, quelle = bv.aufrufer(authorization, x_agent_name)
    dienst = dienst_jwt.AKTUELL.get()
    if dienst and dienst.get("recht") == dienst_jwt.RECHT_BILD_FLOW:
        agent, quelle = dienst["sub"], "dienst"       # #4912: Verbrauch auf den Dienst
    dienst_jwt.flow_bilder_buchen(request.count)      # 429 ueber der Tagesgrenze, vor Flow
    antwort = await _flow("POST", "/images", json_body=body, timeout=240.0)  # sync, meist 10-20 s
    job_id = antwort.get("jobId") or antwort.get("jobid")
    bilder = []
    for i, g in enumerate(_bilder(antwort)):
        inhalt = None
        if not g.get("fifeUrl") and g.get("encodedImage"):
            import base64
            inhalt = base64.b64decode(g["encodedImage"])
        ablage = privat_ablage(bool(request.private), agent, quelle)
        gesichert = await _datei_sichern(g.get("fifeUrl"), inhalt, "image/png", request.collection_id,
                                         request.link_id, f"flow_{modell}_{i}_{int(time.time())}.png", **ablage,
                                         media_id=g.get("mediaGenerationId"))
        eintrag = {"storage_object_id": gesichert.get("storage_object_id"),
                   "image_url": gesichert.get("storage_url"),
                   "media_generation_id": g.get("mediaGenerationId"),
                   "model_name_type": g.get("modelNameType"),  # Rohwert von Flow: welches Modell wirklich lief
                   "seed": g.get("seed"), "save_error": gesichert.get("save_error")}
        for k in ("private", "grant_scope", "public", "abuse_status", "hint", "save_status", "save_host"):
            if k in gesichert:
                eintrag[k] = gesichert[k]
        if hoch and g.get("mediaGenerationId"):
            # Hochskalieren kostet keine Flow-Credits; scheitert es, bleibt das 1K-Bild.
            try:
                import base64
                gross = await _flow("POST", "/images/upscale", timeout=240.0,
                                    json_body={"mediaGenerationId": g["mediaGenerationId"], "resolution": hoch})
                roh = base64.b64decode(gross.get("encodedImage") or "")
                if not roh:
                    raise ValueError("leer")
                g2 = await _datei_sichern(None, roh, "image/jpeg", request.collection_id, request.link_id,
                                          f"flow_{modell}_{i}_{hoch}_{int(time.time())}.jpg", **ablage)
                if g2.get("storage_object_id"):
                    eintrag.update({"original_storage_object_id": eintrag["storage_object_id"],
                                    "original_url": eintrag["image_url"],
                                    "storage_object_id": g2["storage_object_id"],
                                    "image_url": g2["storage_url"], "upscaled": hoch})
                    # Die Angaben gehoeren zur Datei, auf die der Link jetzt zeigt.
                    for k in ("public", "abuse_status", "hint"):
                        eintrag.pop(k, None)
                        if k in g2:
                            eintrag[k] = g2[k]
                else:
                    eintrag["upscale_error"] = g2.get("save_error")
            except HTTPException as e:
                eintrag["upscale_error"] = e.detail
            except Exception as e:
                eintrag["upscale_error"] = type(e).__name__
        bilder.append(eintrag)
        bv.buchen(agent=agent, quelle=quelle, art="bild", anzahl=1, model=modell,
                  routed_via="google-flow", kosten_usd=None,
                  storage_id=eintrag.get("storage_object_id"), request_id=job_id)
    if not bilder:
        raise HTTPException(status_code=502, detail={"error": "flow_no_images", "job_id": job_id})
    if not any(b.get("storage_object_id") for b in bilder):
        # #6724: kein Bild gesichert -> kein 200 ohne Adresse; der Aufrufer darf es erneut versuchen.
        erstes = bilder[0]
        raise HTTPException(status_code=502, detail={
            "error": "flow_save_failed", "retryable": True, "job_id": job_id,
            "media_generation_ids": [b.get("media_generation_id") for b in bilder],
            "save_error": erstes.get("save_error"), "save_status": erstes.get("save_status"),
            "save_host": erstes.get("save_host")})
    out: Dict[str, Any] = {"job_id": job_id, "model": modell, "routed_via": "google-flow", "images": bilder,
                           "image_url": bilder[0]["image_url"], "storage_object_id": bilder[0]["storage_object_id"]}
    if antwort.get("remainingCredits") is not None:
        out["remaining_credits"] = antwort.get("remainingCredits")
    if modell in ABLAUF_HINWEIS:
        out["hinweis"] = ABLAUF_HINWEIS[modell]
    logger.info("flow: Bild %s (%s, %s, x%d) von %s", job_id, modell,
                ",".join(sorted({str(b.get("model_name_type")) for b in bilder})), len(bilder), agent)
    return out
