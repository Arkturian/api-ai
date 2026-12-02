"""POST /ai/audio/abschrift — Abschrift langer Sendungen (Projekt 32, Paket A2).

Vertrag `radio-schnitt-v2` (Abschrift unverändert seit v1), Content-Beitrag 6630 (bestätigt von Story-Codex,
Stand v35), Abschnitt 1. Asynchron mit Pflicht-`request_id`:

- gleiche `request_id`, gleicher fachlicher Rumpf → derselbe Job, keine
  zweite Buchung; eine erneuerte signierte `quelle_url` zählt nicht zum Rumpf
- gleiche `request_id`, anderer Rumpf → 409 `request_id_konflikt`
- Abschrift ist bezahlte STT (zwei Durchläufe: whisper-1 für Wörter,
  gpt-4o-transcribe-diarize für Sprecher) → `confirm_api_billing: true`

Gebucht wird erst, wenn der Lauf wirklich einen Anbieter aufruft. Bricht er
vorher ab (Quelle nicht lesbar, zu lang, Tagesgrenze), kann dieselbe
`request_id` neu anlaufen; danach nicht mehr ohne neue Kennung.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, field_validator

from ai.services import abschrift_lang as al
from ai.services import config_schnappschuss as cs

logger = logging.getLogger("api-ai.abschrift")
def _nicht_fuer_private_konten() -> None:
    """6701/I21: Abschrift, Vorschlaege, Fassung, Schnitt und Ton legen Aufnahme,
    Woerter und Semantik als Dateien neben dem Auftrag ab (narrate_jobs). Fuer ein
    privates Konto gibt es diesen Weg deshalb nicht."""
    from ai.services import aufruf
    if aufruf.privat().privat:
        raise HTTPException(status_code=403, detail={
            "error": "privat_weg_nicht_verfuegbar",
            "hint": "Dieser Weg legt Aufnahme und Abschrift auf dem Rechner ab und steht privaten Konten nicht zur Verfuegung."})


router = APIRouter(dependencies=[Depends(_nicht_fuer_private_konten)])

KIND = "abschrift"
MAX_MB = int(os.getenv("ABSCHRIFT_MAX_MB", "1024"))
MAX_MIN = int(os.getenv("ABSCHRIFT_MAX_MIN", "180"))
USD_JE_MIN = 0.006            # whisper-1 und gpt-4o-transcribe-diarize, je Durchlauf
DURCHLAEUFE = 2
DIARIZE_MODELL = "gpt-4o-transcribe-diarize"
WORT_MODELL = "whisper-1"
_REF_MIN_MS, _REF_MAX_MS, _REF_MAX = 2000, 10000, 4

_LAEUFE: set = set()          # starke Referenzen auf laufende Tasks


class SprecherName(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    start_ms: int = Field(..., ge=0)
    ende_ms: int = Field(..., gt=0)


class AbschriftAnfrage(BaseModel):
    request_id: str
    quelle_storage_id: int = Field(..., ge=1)
    quelle_url: Optional[str] = None
    sprache: Optional[str] = Field("de", max_length=8)
    sprecher_namen: Optional[List[SprecherName]] = Field(None, max_length=_REF_MAX)
    fuelllaute_vorgabe: bool = True
    confirm_api_billing: bool = False


# ── Zugang ───────────────────────────────────────────────────────────────────

def _aufrufer(request: Request, authorization: Optional[str], x_api_key: Optional[str]) -> str:
    """Dienst-JWT mit ai:transcribe (Middleware hat geprüft), Federation-JWT
    oder X-API-KEY. Die Route kostet Geld und liest Kundendaten: anonym nie."""
    dienst = getattr(request.state, "dienst", None)
    if dienst:
        return f"service:{dienst.get('sub')}"
    from ai.auth_guard import angemeldet
    return angemeldet(authorization=authorization, x_api_key=x_api_key)


# ── Anbieter (in Tests ersetzt) ──────────────────────────────────────────────

def _openai():
    from openai import AsyncOpenAI
    if not os.getenv("OPENAI_API_KEY"):
        from ai.provider_config import provider_missing
        raise provider_missing("openai")
    return AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def _buchen(modell: str, minuten: float) -> None:
    try:
        from ai.services import openai_sprache
        openai_sprache.stt_buchen(modell, minuten)
    except Exception:
        logger.exception("kostenbuch abschrift")


async def _whisper_woerter(mp3: bytes, sprache: Optional[str], vorgabe: Optional[str], minuten: float) -> list:
    buf = io.BytesIO(mp3)
    buf.name = "stueck.mp3"
    kw = {"model": WORT_MODELL, "file": buf, "response_format": "verbose_json",
          "timestamp_granularities": ["word"]}
    if sprache:
        kw["language"] = sprache
    if vorgabe:
        kw["prompt"] = vorgabe
    from ai.services import openai_sprache
    openai_sprache.tor()
    erg = await _openai().audio.transcriptions.create(**kw)
    _buchen(WORT_MODELL, minuten)
    from fastapi.encoders import jsonable_encoder
    return list(jsonable_encoder(erg).get("words") or [])


async def _loecher_nachholen(teile_w: list, quelle: Path, peaks: bytes, sprache, vorgabe, sperre, puls) -> tuple[list, list]:
    """A9: bricht whisper-1 in einem Fenster ab (Stimme ohne Wort, al.fenster_loecher), wird es
    einmal in zwei überlappende Hälften geteilt und neu abgeschrieben (Hoaxilla 29.11.: 364 s
    ganz 17 Wörter, zweimal; Hälften 69 + 55). Übernommen wird, was mehr Wörter liefert.
    → (Teile, [{von_ms, bis_ms, vorher, nachher, uebernommen}])"""
    halb = al.WORT_UEBERLAPP_MS // 2

    async def eins(von, bis):
        async with sperre:
            m = await asyncio.to_thread(_stueck_mp3, quelle, von, bis)
            return await puls(_whisper_woerter(m, sprache, vorgabe, (bis - von) / 60_000))

    async def pruefen(t):
        if not al.fenster_loecher(t["words"], t["von_ms"], t["bis_ms"], peaks):
            return [t], None
        mitte = (t["von_ms"] + t["bis_ms"]) // 2
        h = [(t["von_ms"], mitte + halb), (mitte - halb, t["bis_ms"])]
        w1, w2 = await asyncio.gather(*[eins(a, b) for a, b in h])
        neu = [{"von_ms": a, "bis_ms": b, "words": w} for (a, b), w in zip(h, (w1, w2))]
        vorher, nachher = len(t["words"]), len(al.woerter_zusammenfuehren(neu))
        info = {"von_ms": t["von_ms"], "bis_ms": t["bis_ms"], "vorher": vorher, "nachher": nachher,
                "uebernommen": nachher > vorher}
        return (neu if nachher > vorher else [t]), info
    erg = await asyncio.gather(*[pruefen(t) for t in teile_w])
    teile = [x for liste, _i in erg for x in liste]
    return teile, [i for _l, i in erg if i]


async def _diarize(mp3: bytes, sprache: Optional[str], namen: list, referenzen: list, minuten: float) -> list:
    buf = io.BytesIO(mp3)
    buf.name = "stueck.mp3"
    kw = {"model": DIARIZE_MODELL, "file": buf, "response_format": "diarized_json",
          "chunking_strategy": "auto"}
    if sprache:
        kw["language"] = sprache
    if namen:
        kw["extra_body"] = {"known_speaker_names": namen, "known_speaker_references": referenzen}
    from ai.services import openai_sprache
    openai_sprache.tor()
    erg = await _openai().audio.transcriptions.create(**kw)
    _buchen(DIARIZE_MODELL, minuten)
    from fastapi.encoders import jsonable_encoder
    return list(jsonable_encoder(erg).get("segments") or [])


async def _quelle_holen(url: str, ziel: Path) -> tuple[int, str]:
    """Streamt auf Platte, mit Deckel und derselben Zielsperre wie /ai/transcribe."""
    import httpx
    from ai.clients.storage_abruf import (GesperrteDatei, PrivateDatei, ZielGesperrt, gesperrt_detail,
                                          oeffne, ohne_anfrage, private_media_detail, ziel_gesperrt_detail)
    deckel = MAX_MB * 1024 * 1024
    h, n = hashlib.sha256(), 0
    try:
        async with httpx.AsyncClient(timeout=120.0, follow_redirects=False) as client:
            async with oeffne(client, url) as r:
                with ziel.open("wb") as f:
                    async for chunk in r.aiter_bytes(1 << 16):
                        n += len(chunk)
                        if n > deckel:
                            raise HTTPException(status_code=413, detail={"error": "quelle_zu_gross", "max_mb": MAX_MB})
                        h.update(chunk)
                        f.write(chunk)
    except HTTPException:
        raise
    except PrivateDatei:
        raise HTTPException(status_code=403, detail=private_media_detail(url))
    except GesperrteDatei:
        raise HTTPException(status_code=451, detail=gesperrt_detail(url))
    except ZielGesperrt as e:
        raise HTTPException(status_code=422, detail=ziel_gesperrt_detail(ZielGesperrt(url, e.grund), "quelle_url_blocked"))
    except Exception as e:
        raise HTTPException(status_code=502, detail={"error": "quelle_nicht_lesbar",
                                                     "grund": str(e).replace(url, ohne_anfrage(url))[:300]})
    if n == 0:
        raise HTTPException(status_code=502, detail={"error": "quelle_leer"})
    return n, h.hexdigest()


# ── ffmpeg ───────────────────────────────────────────────────────────────────

def _probe(pfad: Path) -> tuple[int, int]:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                        "stream=sample_rate,channels", "-of", "json", str(pfad)],
                       capture_output=True, text=True, timeout=60)
    try:
        s = json.loads(r.stdout)["streams"][0]
        return int(s["sample_rate"]), int(s["channels"])
    except Exception:
        raise HTTPException(status_code=422, detail={"error": "quelle_kein_audio"})


def _pcm_mono(pfad: Path, sr: int) -> bytes:
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(pfad), "-ac", "1", "-ar", str(sr),
                        "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1"], capture_output=True, timeout=1800)
    if r.returncode != 0 or not r.stdout:
        raise HTTPException(status_code=422, detail={"error": "quelle_nicht_dekodierbar",
                                                     "upstream": r.stderr[-300:].decode("utf-8", "replace")})
    return r.stdout


def _stueck_mp3(pfad: Path, von_ms: int, bis_ms: int) -> bytes:
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{von_ms / 1000:.3f}", "-t", f"{(bis_ms - von_ms) / 1000:.3f}",
                        "-i", str(pfad), "-ac", "1", "-ar", "16000", "-b:a", "64k", "-f", "mp3", "pipe:1"],
                       capture_output=True, timeout=600)
    if r.returncode != 0 or not r.stdout:
        raise HTTPException(status_code=500, detail={"error": "stueck_schnitt_fehlgeschlagen", "von_ms": von_ms})
    return r.stdout


def _referenzen_aus(mp3: bytes, segmente: list, min_gesamt_ms: int = 0) -> tuple[list, list]:
    """Je Sprecher das längste Segment (2–10 s) als bekannte Referenz, die
    Sprecher mit der meisten Sprechzeit zuerst. `min_gesamt_ms` lässt Splitter
    weg (#4278: ein 37-s-Splitteretikett war Referenz für das zweite Stück)."""
    import base64
    from ai.routes.audio_ai_routes import _ausschnitt_wav
    bestes: dict = {}
    gesamt: dict = {}
    for s in segmente:
        d = al._ms(s["end"]) - al._ms(s["start"])
        gesamt[s["speaker"]] = gesamt.get(s["speaker"], 0) + max(0, d)
        if d >= _REF_MIN_MS and d > bestes.get(s["speaker"], (0, None))[0]:
            bestes[s["speaker"]] = (d, s)
    reihe = sorted((e for e in bestes if gesamt[e] >= min_gesamt_ms), key=lambda e: -gesamt[e])
    namen, refs = [], []
    for etikett in reihe[:_REF_MAX]:
        d, s = bestes[etikett]
        start = float(s["start"])
        ende = start + min(d, _REF_MAX_MS) / 1000
        try:
            wav = _ausschnitt_wav(mp3, start, ende)
        except HTTPException:
            continue
        namen.append(str(etikett))
        refs.append("data:audio/wav;base64," + base64.b64encode(wav).decode("ascii"))
    return namen, refs


def _roh_pfad(rid: str) -> Path:
    from ai.services import narrate_jobs as nj
    return nj.jobs_dir() / f"{rid}.roh.json"


def _peaks_pfad(rid: str) -> Path:
    from ai.services import narrate_jobs as nj
    return nj.jobs_dir() / f"{rid}.peaks.bin"


# ── Lauf ─────────────────────────────────────────────────────────────────────

async def _lauf(rid: str, req: AbschriftAnfrage, url: str) -> None:
    from ai.services import narrate_jobs as nj
    try:
        with tempfile.TemporaryDirectory(prefix="abschrift-") as d:
            quelle = Path(d) / "quelle"
            nj.stufe(rid, "laden")
            groesse, sha = await _quelle_holen(url, quelle)
            sr, kanaele = await asyncio.to_thread(_probe, quelle)
            pcm = await asyncio.to_thread(_pcm_mono, quelle, sr)
            samples = len(pcm) // 2
            dauer_ms = samples * 1000 // sr
            if dauer_ms > MAX_MIN * 60_000:
                raise HTTPException(status_code=422, detail={"error": "quelle_zu_lang", "max_min": MAX_MIN,
                                                             "dauer_ms": dauer_ms})
            peaks, werte = await asyncio.to_thread(al.peaks, pcm, sr)
            del pcm
            _peaks_pfad(rid).write_bytes(peaks)

            # #3958: Tagesgrenze eines Dienst-JWT, vor dem ersten Anbieteraufruf
            from ai.services import dienst_jwt as dj
            grenzen = al.stuecke(dauer_ms)
            fenster = al.wort_fenster(dauer_ms)
            dj.transcribe_buchen(sum(b - a for a, b in [*grenzen, *fenster]) / 1000)

            teile_w, teile_d = [], []
            namen, refs = [], []
            if req.sprecher_namen:
                mp3_ganz = await asyncio.to_thread(_stueck_mp3, quelle, 0, dauer_ms)
                segs = [{"speaker": s.name, "start": s.start_ms / 1000, "end": s.ende_ms / 1000}
                        for s in req.sprecher_namen]
                namen, refs = _referenzen_aus(mp3_ganz, segs)
                del mp3_ganz
            nj.stufe(rid, "anbieter")
            # Parallel (Hoaxilla 28.11.: 40 min brauchten nacheinander über 25 min, fast
            # nur Warten auf den Sprecher-Aufruf): alle Wort-Durchläufe und die Sprecher
            # von Stück 1 zugleich; danach die übrigen Sprecher zugleich, mit den
            # Referenzen aus Stück 1. Gleiche Aufrufe, gleiche Kosten.
            # A9: Wörter in 30-s-Fenstern (Vorgabe wirkt nur am Anfang eines Aufrufs),
            # höchstens WORT_PARALLEL zugleich; die Sprecher in den langen Stücken.
            mp3s = [await asyncio.to_thread(_stueck_mp3, quelle, von, bis) for von, bis in grenzen]
            vorgabe = al.FUELL_VORGABE if req.fuelllaute_vorgabe else None

            async def puls(aufgabe):
                erg = await aufgabe
                nj.stufe(rid, "anbieter")          # hält updated_at frisch
                return erg
            minuten = [(bis - von) / 60_000 for von, bis in grenzen]
            sperre = asyncio.Semaphore(max(1, al.WORT_PARALLEL))

            fenster_mp3 = [await asyncio.to_thread(_stueck_mp3, quelle, von, bis) for von, bis in fenster]

            async def wort_fenster(m, mi):
                async with sperre:
                    return await puls(_whisper_woerter(m, req.sprache, vorgabe, mi))
            woerter_auf = [asyncio.ensure_future(wort_fenster(m, (bis - von) / 60_000))
                           for m, (von, bis) in zip(fenster_mp3, fenster)]
            del fenster_mp3
            try:
                erste = list(namen)
                segs0 = await puls(_diarize(mp3s[0], req.sprache, erste, refs, minuten[0]))
                if not namen:
                    namen, refs = _referenzen_aus(
                        mp3s[0], segs0, min_gesamt_ms=int(max(20_000, (grenzen[0][1] - grenzen[0][0]) * al.SPLITTER_ANTEIL)))
                rest = await asyncio.gather(*[puls(_diarize(m, req.sprache, namen, refs, mi))
                                              for m, mi in zip(mp3s[1:], minuten[1:])])
                alle_w = await asyncio.gather(*woerter_auf)
            except BaseException:
                for f in woerter_auf:
                    f.cancel()
                raise
            for k, ((von, bis), segs) in enumerate(zip(grenzen, [segs0, *rest])):
                teil = {"von_ms": von, "bis_ms": bis, "segments": segs}
                bekannt = erste if k == 0 else namen
                if bekannt:
                    teil["bekannt"] = list(bekannt)     # Etiketten = Namen der Referenzen
                teile_d.append(teil)
            teile_w = [{"von_ms": von, "bis_ms": bis, "words": words}
                       for (von, bis), words in zip(fenster, alle_w)]
            teile_w, nachgeholt = await _loecher_nachholen(teile_w, quelle, peaks, req.sprache, vorgabe, sperre, puls)
            del mp3s
            nj.stufe(rid, "speichern")
            # Rohantworten behalten: ohne sie ließ sich die Sprecherzuordnung
            # des Langtests (28.11.) nicht mehr nachvollziehen.
            try:
                _roh_pfad(rid).write_text(json.dumps({"woerter": teile_w, "sprecher": teile_d},
                                                     ensure_ascii=False), encoding="utf-8")
            except Exception:
                logger.warning("abschrift rohdaten rid=%s nicht geschrieben", rid)

            woerter = al.woerter_zusammenfuehren(teile_w)
            nj.stufe(rid, "ausrichten")
            woerter, ausrichtung = await _ausrichten(quelle, woerter, dauer_ms)
            segmente = al.segmente_aus_diarize(teile_d)
            namen_map = {s.name: s.name for s in (req.sprecher_namen or [])}
            woerter, sprecher, unsicher = al.sprecher_zuordnen(woerter, segmente, namen_map)
            ergebnis = al.abschrift_bauen(
                quelle={"storage_id": req.quelle_storage_id, "sha256": sha, "bytes": groesse,
                        "sample_rate": sr, "kanaele": kanaele, "samples": samples,
                        "dauer_s": round(samples / sr, 3)},
                woerter=woerter, sprecher=sprecher, unsicher=unsicher,
                peaks_info={"storage_id": None, "je_sekunde": al.PEAKS_JE_SEKUNDE, "werte": werte,
                            "format": "int8-minmax-mono", "abruf": f"/ai/audio/abschrift/{rid}/peaks"},
                herkunft={"woerter": WORT_MODELL, "sprecher": DIARIZE_MODELL,
                          "fuelllaute_vorgabe": req.fuelllaute_vorgabe,
                          "stuecke": [{"von_ms": a, "bis_ms": b} for a, b in grenzen],
                          "wort_fenster": {"ms": al.WORT_FENSTER_MS, "ueberlapp_ms": al.WORT_UEBERLAPP_MS,
                                           "anzahl": len(fenster), "nachgeholt": nachgeholt},
                          "ausrichtung": ausrichtung},
            )
            ergebnis["abschrift_storage_id"] = None
            await _speichern(rid, ergebnis, peaks)
        nj.abschliessen(rid, ergebnis)
        logger.info("abschrift fertig rid=%s woerter=%d dauer_ms=%d", rid, len(ergebnis["woerter"]), dauer_ms)
    except HTTPException as e:
        nj.scheitern(rid, e.status_code, e.detail)
        logger.warning("abschrift gescheitert rid=%s status=%s", rid, e.status_code)
    except Exception as e:
        nj.scheitern(rid, 500, {"error": "abschrift_fehlgeschlagen", "grund": type(e).__name__})
        logger.exception("abschrift fehlgeschlagen rid=%s", rid)


async def _speichern(rid: str, ergebnis: dict, peaks: bytes) -> None:
    """Private Ablage im Storage. Scheitert sie, bleibt das Ergebnis über GET
    lesbar; die bezahlte Abschrift ist damit nicht verloren."""
    try:
        from ai.clients.storage_client import save_file_and_record
        p = await save_file_and_record(data=peaks, original_filename=f"abschrift_{rid}.peaks.bin",
                                       context="radio-schnitt", is_public=False, private=True, analyze=False)
        ergebnis["peaks"]["storage_id"] = p.id
        a = await save_file_and_record(data=json.dumps(ergebnis, ensure_ascii=False).encode("utf-8"),
                                       original_filename=f"abschrift_{rid}.json", context="radio-schnitt",
                                       is_public=False, private=True, analyze=False)
        ergebnis["abschrift_storage_id"] = a.id
    except Exception as e:
        ergebnis["storage_fehler"] = type(e).__name__
        logger.warning("abschrift storage rid=%s %s", rid, type(e).__name__)


def _antwort(d: dict) -> dict:
    zustand = {"running": "laeuft", "done": "fertig", "failed": "fehler"}.get(d.get("state"), d.get("state"))
    out = {"vertrag": al.VERTRAG, "job_id": d["request_id"], "request_id": d["request_id"],
           "status": zustand, "stufe": d.get("stage")}
    if d.get("stale") and zustand == "laeuft":
        out["haengt"] = True
    if zustand == "fertig":
        out["ergebnis"] = d.get("result")
    if zustand == "fehler":
        out["fehler"] = (d.get("error") or {}).get("detail")
        out["fehler_stufe"] = d.get("failed_stage")
        out["neuanlauf_moeglich"] = d.get("failed_stage") in ("pre_tts", "laden")
    return out


# ── Routen ───────────────────────────────────────────────────────────────────

@router.post("/audio/abschrift", status_code=202)
async def abschrift_starten(req: AbschriftAnfrage, request: Request,
                            authorization: Optional[str] = Header(None),
                            x_api_key: Optional[str] = Header(None, alias="X-API-KEY")):
    from ai.services import narrate_jobs as nj
    wer = _aufrufer(request, authorization, x_api_key)
    rid = req.request_id
    if not nj.request_id_ok(rid):
        raise HTTPException(status_code=422, detail={"error": "invalid_request_id"})
    if not req.confirm_api_billing:
        raise HTTPException(status_code=403, detail={
            "error": "billing_noetig", "usd_je_minute": USD_JE_MIN * DURCHLAEUFE,
            "hinweis": "Zwei bezahlte STT-Durchläufe (Wörter und Sprecher). confirm_api_billing: true mitschicken."})
    from ai.services import openai_sprache
    openai_sprache.tor()                    # Monatstopf voll: 429 vor dem Job
    for s in req.sprecher_namen or []:
        if not (_REF_MIN_MS <= s.ende_ms - s.start_ms):
            raise HTTPException(status_code=422, detail={"error": "sprecher_referenz_zu_kurz", "name": s.name,
                                                         "min_ms": _REF_MIN_MS})
    h = al.anfrage_hash(req.model_dump())
    alt = nj.lesen(rid)
    if alt:
        if alt.get("kind") != KIND:
            raise HTTPException(status_code=409, detail={"error": "request_id_gehoert_anderer_route", "request_id": rid})
        if alt.get("payload_hash") != h:
            raise HTTPException(status_code=409, detail={"error": "request_id_konflikt", "job_id": rid})
        if not (alt.get("state") == "failed" and alt.get("failed_stage") in ("pre_tts", "laden")):
            return JSONResponse(status_code=200, content={**_antwort(alt), "wiederholt": True})
    gewonnen = None
    try:
        gewonnen = nj.reservieren(rid, h, kind=KIND, extra={"aufrufer": wer[:64]})
    except nj.ClaimConflict:
        pass
    if not gewonnen:
        try:
            gewonnen = nj.uebernehmen(rid, h, KIND, lambda a: a.get("state") == "failed"
                                      and a.get("failed_stage") in ("pre_tts", "laden")
                                      and a.get("payload_hash") == h)
        except nj.ClaimConflict:
            gewonnen = None
        if not gewonnen:
            d = nj.lesen(rid) or {"request_id": rid, "state": "running"}
            return JSONResponse(status_code=200, content={**_antwort(d), "wiederholt": True})
    url = req.quelle_url
    if not url:
        base = os.getenv("STORAGE_API_URL", "https://api-storage.arkturian.com").rstrip("/")
        url = f"{base}/storage/media/{int(req.quelle_storage_id)}?variant=full"
    task = asyncio.create_task(_lauf(rid, req, url))
    _LAEUFE.add(task)
    task.add_done_callback(_LAEUFE.discard)
    logger.info("abschrift gestartet rid=%s aufrufer=%s quelle=%s", rid, wer[:64], req.quelle_storage_id)
    return {**_antwort(nj.lesen(rid) or gewonnen), "wiederholt": False}


@router.get("/audio/abschrift/{request_id}")
async def abschrift_status(request_id: str, request: Request,
                           authorization: Optional[str] = Header(None),
                           x_api_key: Optional[str] = Header(None, alias="X-API-KEY")):
    from ai.services import narrate_jobs as nj
    _aufrufer(request, authorization, x_api_key)
    d = nj.lesen(request_id) if nj.request_id_ok(request_id) else None
    if not d or d.get("kind") != KIND:
        raise HTTPException(status_code=404, detail={"error": "unbekannte_request_id", "request_id": request_id})
    return _antwort(d)


@router.get("/audio/abschrift/{request_id}/peaks")
async def abschrift_peaks(request_id: str, request: Request,
                          authorization: Optional[str] = Header(None),
                          x_api_key: Optional[str] = Header(None, alias="X-API-KEY")):
    from ai.services import narrate_jobs as nj
    _aufrufer(request, authorization, x_api_key)
    d = nj.lesen(request_id) if nj.request_id_ok(request_id) else None
    if not d or d.get("kind") != KIND or d.get("state") != "done":
        raise HTTPException(status_code=404, detail={"error": "keine_peaks", "request_id": request_id})
    p = _peaks_pfad(request_id)
    if not p.exists():
        raise HTTPException(status_code=404, detail={"error": "keine_peaks", "request_id": request_id})
    return Response(content=p.read_bytes(), media_type="application/octet-stream",
                    headers={"X-Peaks-Werte": str(len(p.read_bytes()) // 2)})


# ── Vorschläge (Projekt 32, A3; Vertrag Abschnitt 2) ─────────────────────────

KIND_V = "vorschlaege"
GEBAUT = ("wiederholung", "pause", "aeh", "fuellwort", "wiederholung_inhalt", "abschweifung", "tonqualitaet")
SEMANTISCH = ("wiederholung_inhalt", "abschweifung")
JEV_KENNUNG = "radio-schnitt"


async def _jev_urteile(kandidaten: list) -> tuple[dict, int]:
    """Index → P(„nur Füllstoff“). Jede gescheiterte Gruppe fehlt einfach
    (kein Vorschlag statt eines falschen). Gibt (urteile, fehlgeschlagene Gruppen)."""
    from ai.services import jev_service as js
    from ai.services import vorschlaege as vs
    urteile, fehler = {}, 0
    if not kandidaten:
        return urteile, 0
    try:
        from ai.services import verarbeitung as _v
        _v.urteil_pruefen()          # #4135: Kunden-Mandant nie über den Schlüssel des Betreibers
        if not js.schluessel():
            raise RuntimeError("kein jev-schluessel")
    except Exception as e:
        logger.warning("vorschlaege jev nicht verfuegbar: %s", type(e).__name__)
        return {}, len(vs.jev_anfragen(kandidaten))
    for body in vs.jev_anfragen(kandidaten):
        try:
            js.budget_pruefen(JEV_KENNUNG)
            code, data, _hdr = await js.aufrufen({**body, "model": js.default_model()})
        except Exception as e:
            fehler += 1
            logger.warning("vorschlaege jev fehler: %s", type(e).__name__)
            continue
        if code != 200:
            js.buchen(JEV_KENNUNG, None, 0, 0, 0.0, fehler=True)
            fehler += 1
            continue
        usage = (data or {}).get("usage") or {}
        js.buchen(JEV_KENNUNG, data.get("model"), usage.get("input_tokens", 0), usage.get("output_tokens", 0),
                  js.kosten(usage.get("input_tokens", 0)))
        for schl, a in ((data or {}).get("answers") or {}).items():
            try:
                urteile[int(schl[1:])] = float(a["noul"])
            except (KeyError, ValueError, TypeError):
                continue
    return urteile, fehler


async def _jev_noul(anfragen: list) -> dict:
    """Je (schlüssel, body, umkehren) ein Jev-Aufruf; Ergebnis schlüssel → Sicherheit.
    Fehler lassen den Schlüssel weg (Sicherheit bleibt null)."""
    from ai.services import jev_service as js
    out = {}
    if not anfragen:
        return out
    try:
        from ai.services import verarbeitung as _v
        _v.urteil_pruefen()
        if not js.schluessel():
            raise RuntimeError("kein jev-schluessel")
    except Exception as e:
        logger.warning("semantik jev nicht verfuegbar: %s", type(e).__name__)
        return out
    for schl, body, umkehren in anfragen:
        try:
            js.budget_pruefen(JEV_KENNUNG)
            code, data, _hdr = await js.aufrufen({**body, "model": js.default_model()})
        except Exception as e:
            logger.warning("semantik jev fehler: %s", type(e).__name__)
            continue
        if code != 200:
            js.buchen(JEV_KENNUNG, None, 0, 0, 0.0, fehler=True)
            continue
        usage = (data or {}).get("usage") or {}
        js.buchen(JEV_KENNUNG, data.get("model"), usage.get("input_tokens", 0), usage.get("output_tokens", 0),
                  js.kosten(usage.get("input_tokens", 0)))
        try:
            p = float(next(iter(((data or {}).get("answers") or {}).values()))["noul"])
        except (StopIteration, KeyError, TypeError, ValueError):
            continue
        out[schl] = round(1.0 - p if umkehren else p, 3)
    return out


def _semantik_sperre() -> Optional[str]:
    """Inhaltliche Markierungen laufen über die Abos des Betreibers. Ein Kunden-Mandant
    bekommt sie hier nicht (#4135); bezahlte Wege (openai) nimmt die Rolle nie."""
    from ai.services import aufruf
    from ai.services import verarbeitung as v
    m = aufruf.mandant()
    if m is not None and m != v.betreiber():
        return "kunden_mandant"
    try:
        kf = v.konfig()
    except HTTPException as e:
        return (e.detail or {}).get("error", "verarbeitung_ungueltig") if isinstance(e.detail, dict) else "verarbeitung_ungueltig"
    if kf.anbieter == "openai":
        return "nur_abo"
    return None


async def _semantik(abschrift: dict, vorgaben: Optional[str], filter_: dict,
                    roh_pfad: Optional[Path] = None) -> tuple[list, dict]:
    """Ein Modellaufruf über die Abos (Rolle /ai/verarbeitung), Prüfung im Code,
    Jev als Zweitmeinung. Scheitert der Modellaufruf: keine Markierungen, mit Grund."""
    from ai.routes import kette_routes as kr
    from ai.services import kette as k
    from ai.services import verarbeitung as v
    from ai.services import vorschlaege as vs
    from ai.routes import text_ai_routes as t
    info: dict = {"modell": None, "abschnitte": 0, "markierungen": 0, "jev_eingeordnet": 0}
    sperre = _semantik_sperre()
    if sperre:
        info["nicht_gelaufen"] = sperre
        return [], info
    teile = vs.abschnitte(abschrift["woerter"])
    info["abschnitte"] = len(teile)
    if len(teile) < 2:
        return [], info
    prompt, system = vs.semantik_prompt(teile, vorgaben)
    system += "\n\n" + v.schema_anweisung(vs.SEMANTIK_SCHEMA)
    kf = v.konfig()
    weg_fest, vorgabe = v.ANBIETER[kf.anbieter]
    reihe = [weg_fest] if weg_fest else None
    wahl = {weg_fest: {"model": kf.modell or vorgabe}} if weg_fest else {}
    try:
        erg = await k.laufen(kr.rufer(prompt, system), wahl, k.budget_hoechstens(), False,
                             t.CLI_FRIST.set, t.CLI_FRIST.reset, reihe=reihe)
        text = getattr(erg["out"], "response", None) or ""
        if roh_pfad is not None:          # Rohantwort behalten: Auswertung ohne neuen Lauf
            try:
                roh_pfad.write_text(json.dumps({"weg": erg.get("weg"), "model": erg.get("model"), "text": text},
                                               ensure_ascii=False), encoding="utf-8")
            except OSError:
                pass
        daten = v.json_lesen(text, vs.SEMANTIK_SCHEMA)
    except HTTPException as e:
        info["nicht_gelaufen"] = (e.detail or {}).get("error", f"http_{e.status_code}") \
            if isinstance(e.detail, dict) else f"http_{e.status_code}"
        return [], info
    except ValueError as e:
        info["nicht_gelaufen"] = f"antwort_ungueltig:{str(e)[:60]}"
        return [], info
    info["modell"] = f"{erg['weg']}:{erg['model']}"
    sicher = await _jev_noul(vs.semantik_jev(daten, teile))
    info["jev_eingeordnet"] = len(sicher)
    eintraege = [e for e in vs.semantik_eintraege(daten, teile, abschrift["woerter"], sicher,
                                                  abschrift.get("unsicher") or [])
                 if filter_.get(e["filter"])]
    info["markierungen"] = len(eintraege)
    info["vom_modell"] = {"wiederholungen": len(daten.get("wiederholungen") or []),
                          "abschweifungen": len(daten.get("abschweifungen") or [])}
    return eintraege, info


class VorschlaegeAnfrage(BaseModel):
    request_id: str
    abschrift_storage_id: int = Field(..., ge=1)
    abschrift_fp: str = Field(..., pattern=r"^sha256:[0-9a-f]{64}$")
    filter: dict = Field(default_factory=lambda: {"wiederholung": True, "pause": {"ab_ms": 800, "ziel_ms": 400},
                                                  "aeh": True, "fuellwort": True,
                                                  "wiederholung_inhalt": True, "abschweifung": True,
                                                  "tonqualitaet": True})
    vorgaben: Optional[str] = Field(None, max_length=4000)


def _abschrift_finden(storage_id: int) -> tuple[str, dict]:
    """Die Abschrift liegt als Job auf diesem Dienst (samt Peaks). Andere Hosts
    kennen sie nicht: 422 statt eines stillen Neuabschreibens."""
    from ai.services import narrate_jobs as nj
    for p in sorted(nj.jobs_dir().glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        r = d.get("result") or {}
        if d.get("kind") == KIND and d.get("state") == "done" and r.get("abschrift_storage_id") == storage_id:
            return d["request_id"], r
    raise HTTPException(status_code=422, detail={"error": "abschrift_unbekannt", "abschrift_storage_id": storage_id,
                                                 "hinweis": "Abschrift zuerst über POST /ai/audio/abschrift erstellen."})


TON_RASTER_MS = 10_000      # Gegenprobe und Markierung rechnen mit 10-s-Abschnitten


def _ton_ergebnis(abschrift_storage_id: int, abschrift_fp: str, abschnitt_ms: int = TON_RASTER_MS) -> Optional[tuple]:
    """Jüngste fertige Tonanalyse des Originals zu dieser Abschrift mit diesem Raster:
    (request_id, Ergebnis) oder None. Andere Fenstergrößen zählen nicht (Story-Codex 28.11.)."""
    from ai.services import narrate_jobs as nj
    beste = None
    for p in nj.jobs_dir().glob("*.json"):
        if p.name.count(".") > 1:
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        r = d.get("result") or {}
        if (d.get("kind") == "ton" and d.get("state") == "done" and r.get("ton") == "original"
                and r.get("abschrift_storage_id") == abschrift_storage_id and r.get("abschrift_fp") == abschrift_fp
                and r.get("abschnitt_ms") == abschnitt_ms):
            if beste is None or (d.get("updated_at") or "") > (beste[2] or ""):
                beste = (d["request_id"], r, d.get("updated_at"))
    return (beste[0], beste[1]) if beste else None


def _vorschlaege_pfad(rid: str) -> Path:
    from ai.services import narrate_jobs as nj
    return nj.jobs_dir() / f"{rid}.vorschlaege.json"


@router.post("/audio/vorschlaege", status_code=202)
async def vorschlaege_starten(req: VorschlaegeAnfrage, request: Request,
                              authorization: Optional[str] = Header(None),
                              x_api_key: Optional[str] = Header(None, alias="X-API-KEY")):
    from ai.services import narrate_jobs as nj
    wer = _aufrufer(request, authorization, x_api_key)
    rid = req.request_id
    if not nj.request_id_ok(rid):
        raise HTTPException(status_code=422, detail={"error": "invalid_request_id"})
    h = al.anfrage_hash(req.model_dump())
    alt = nj.lesen(rid)
    if alt:
        if alt.get("kind") != KIND_V:
            raise HTTPException(status_code=409, detail={"error": "request_id_gehoert_anderer_route", "request_id": rid})
        if alt.get("payload_hash") != h:
            raise HTTPException(status_code=409, detail={"error": "request_id_konflikt", "job_id": rid})
        if alt.get("state") != "failed":
            return JSONResponse(status_code=200, content={**_antwort(alt), "wiederholt": True})
    a_rid, abschrift = _abschrift_finden(req.abschrift_storage_id)
    if abschrift.get("abschrift_fp") != req.abschrift_fp:
        raise HTTPException(status_code=422, detail={"error": "abschrift_veraltet", "erwartet": req.abschrift_fp,
                                                     "gefunden": abschrift.get("abschrift_fp")})
    try:
        gewonnen = nj.reservieren(rid, h, kind=KIND_V, extra={"aufrufer": wer[:64]}) or \
            nj.uebernehmen(rid, h, KIND_V, lambda a: a.get("state") == "failed" and a.get("payload_hash") == h)
    except nj.ClaimConflict:
        gewonnen = None
    if not gewonnen:
        d = nj.lesen(rid) or {"request_id": rid, "state": "running"}
        return JSONResponse(status_code=200, content={**_antwort(d), "wiederholt": True})
    f = req.filter or {}
    if any(f.get(x) for x in SEMANTISCH):
        # Der Modellaufruf über eine ganze Sendung dauert Minuten: im Hintergrund,
        # der Editor fragt GET /ai/audio/vorschlaege/{request_id} ab.
        task = asyncio.create_task(_vorschlaege_hintergrund(rid, req, a_rid, abschrift))
        _LAEUFE.add(task)
        task.add_done_callback(_LAEUFE.discard)
        return JSONResponse(status_code=202, content={**_antwort(nj.lesen(rid) or {"request_id": rid, "state": "running"}),
                                                      "wiederholt": False})
    try:
        await _vorschlaege_rechnen(rid, req, a_rid, abschrift)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail={"error": "vorschlaege_fehlgeschlagen"})
    return {**_antwort(nj.lesen(rid)), "wiederholt": False}


async def _vorschlaege_hintergrund(rid: str, req: "VorschlaegeAnfrage", a_rid: str, abschrift: dict) -> None:
    """Fehler stehen schon im Job (scheitern), hier nur nicht als verwaiste Task-Ausnahme."""
    try:
        await _vorschlaege_rechnen(rid, req, a_rid, abschrift)
    except Exception:
        pass


async def _vorschlaege_rechnen(rid: str, req: "VorschlaegeAnfrage", a_rid: str, abschrift: dict) -> None:
    from ai.services import narrate_jobs as nj
    from ai.services import vorschlaege as vs
    f = req.filter or {}
    try:
        peaks = _peaks_pfad(a_rid).read_bytes()
        kandidaten, urteile, jev_fehler = None, {}, 0
        if f.get("fuellwort"):
            zusatz = f["fuellwort"].get("liste") if isinstance(f["fuellwort"], dict) else None
            kandidaten = vs.fuellwort_kandidaten(abschrift["woerter"], vs.fuellwortliste("de", zusatz),
                                                 abschrift.get("unsicher") or [])
            urteile, jev_fehler = await _jev_urteile(kandidaten)
        if f.get("tonqualitaet"):
            ton = _ton_ergebnis(req.abschrift_storage_id, req.abschrift_fp)
            ton_info: dict = {"ton_analyse": ton[0] if ton else None, "abschnitt_ms": TON_RASTER_MS}
            if ton:
                tq = vs.tonqualitaet_eintraege(ton[1].get("abschnitte") or [], abschrift["woerter"],
                                               abschrift.get("unsicher") or [])
                ton_info["markierungen"] = len(tq)
            else:
                tq = []
                ton_info["nicht_gelaufen"] = "ton_analyse_fehlt"
                ton_info["hinweis"] = "Erst POST /ai/audio/ton mit ton: original für diese Abschrift"
        else:
            tq, ton_info = [], None
        semantik, sem_info = [], None
        if any(f.get(x) for x in SEMANTISCH):
            nj.stufe(rid, "semantik")
            semantik, sem_info = await _semantik(abschrift, req.vorgaben, f,
                                                 roh_pfad=_vorschlaege_pfad(rid).with_suffix(".semantik.json"))
        liste = vs.erzeugen(abschrift, peaks, req.abschrift_storage_id, f,
                            fuellwort_urteile=urteile, fuellwort_kandidaten_liste=kandidaten,
                            semantik=semantik + tq)
        if ton_info is not None:
            liste["tonqualitaet"] = ton_info
        if sem_info is not None:
            liste["semantik"] = sem_info
        if kandidaten is not None:
            liste["fuellwort_pruefung"] = {"kandidaten": len(kandidaten), "eingeordnet": len(urteile),
                                           "jev_gruppen_fehlgeschlagen": jev_fehler}
        liste["filter"] = req.filter
        liste["nicht_gebaut"] = sorted(k for k, v in (req.filter or {}).items() if v and k not in GEBAUT)
        daten, fp = vs.datei_bytes(liste)
        _vorschlaege_pfad(rid).write_bytes(daten)
        sid, fehler = None, None
        try:
            from ai.clients.storage_client import save_file_and_record
            o = await save_file_and_record(data=daten, original_filename=f"vorschlaege_{rid}.json",
                                           context="radio-schnitt", is_public=False, private=True, analyze=False)
            sid = o.id
        except Exception as e:
            fehler = type(e).__name__
        ergebnis = {"vertrag": vs.VERTRAG, "vorschlaege_storage_id": sid, "vorschlaege_fp": fp,
                    "abschrift_storage_id": req.abschrift_storage_id, "abschrift_fp": req.abschrift_fp,
                    "anzahl": len(liste["eintraege"]), "nicht_gebaut": liste["nicht_gebaut"],
                    "abruf": f"/ai/audio/vorschlaege/{rid}/datei"}
        if fehler:
            ergebnis["storage_fehler"] = fehler
        nj.abschliessen(rid, ergebnis)
    except HTTPException as e:
        nj.scheitern(rid, e.status_code, e.detail)
        raise
    except Exception as e:
        nj.scheitern(rid, 500, {"error": "vorschlaege_fehlgeschlagen", "grund": type(e).__name__})
        logger.exception("vorschlaege rid=%s", rid)
        raise
    logger.info("vorschlaege rid=%s abschrift=%s eintraege=%d", rid, req.abschrift_storage_id, ergebnis["anzahl"])


@router.get("/audio/vorschlaege/{request_id}")
async def vorschlaege_status(request_id: str, request: Request,
                             authorization: Optional[str] = Header(None),
                             x_api_key: Optional[str] = Header(None, alias="X-API-KEY")):
    from ai.services import narrate_jobs as nj
    _aufrufer(request, authorization, x_api_key)
    d = nj.lesen(request_id) if nj.request_id_ok(request_id) else None
    if not d or d.get("kind") != KIND_V:
        raise HTTPException(status_code=404, detail={"error": "unbekannte_request_id", "request_id": request_id})
    return _antwort(d)


@router.get("/audio/vorschlaege/{request_id}/datei")
async def vorschlaege_datei(request_id: str, request: Request,
                            authorization: Optional[str] = Header(None),
                            x_api_key: Optional[str] = Header(None, alias="X-API-KEY")):
    from ai.services import narrate_jobs as nj
    _aufrufer(request, authorization, x_api_key)
    d = nj.lesen(request_id) if nj.request_id_ok(request_id) else None
    p = _vorschlaege_pfad(request_id)
    if not d or d.get("kind") != KIND_V or d.get("state") != "done" or not p.exists():
        raise HTTPException(status_code=404, detail={"error": "keine_vorschlaege", "request_id": request_id})
    return Response(content=p.read_bytes(), media_type="application/json")


# ── Fassung (Projekt 32, A6): Entrauschen, Lautheit je Sprecher ──────────────
#
# Rechnet ein eigener Prozess in FASSUNG_PYTHON (numpy, torch, DeepFilterNet;
# tools/radio_fassung.py), weil api-ai selbst kein numpy hat. Kostet kein Geld
# (nur Rechenzeit hier), darum ohne confirm_api_billing. Höchstens ein Lauf
# zugleich: DeepFilterNet nimmt die CPU.

KIND_F = "fassung"
FASSUNG_PYTHON = os.getenv("FASSUNG_PYTHON", "/opt/api-ai/fassung-venv/bin/python")
DFN_MODELL_DIR = os.getenv("DFN_MODELL_DIR", "/opt/api-ai/dfn-modell/DeepFilterNet3")
_FASSUNG_SKRIPT = Path(__file__).resolve().parents[2] / "tools" / "radio_fassung.py"
_FASSUNG_SPERRE = asyncio.Semaphore(1)
SEGMENT_LUECKE_MS = 1500


class Entrauschen(BaseModel):
    an: bool = True
    atten_lim_db: Optional[float] = Field(None, ge=0, le=100)
    staerke_vorgabe: float = Field(1.0, ge=0, le=1)
    staerke: dict[str, float] = Field(default_factory=dict)
    # #4289: nur in Sprechersegmenten der Abschrift; Musik, Jingles, Atmo bleiben trocken
    nur_sprache: bool = True


class FassungEinstellungen(BaseModel):
    model_config = {"extra": "forbid"}
    entrauschen: Entrauschen = Field(default_factory=Entrauschen)
    lautheit_je_sprecher: bool = True
    kompressor: bool = True
    deesser: bool = True
    ziel_lufs: float = Field(-23.0, ge=-31, le=-14)
    max_peak_db: float = Field(-1.0, ge=-6, le=0)
    # Sabrinas Korrektur je Sprecher (Story-Codex S4), zusätzlich zum Ausgleich
    lautstaerke_db: dict[str, float] = Field(default_factory=dict)
    # N5: Abschnitte, die durch die Fassung schlechter werden, bleiben unbearbeitet (Original) und werden gemeldet
    gegenprobe: bool = True

    @field_validator("lautstaerke_db")
    @classmethod
    def _lautstaerke(cls, v):
        for k, db in v.items():
            if not re.fullmatch(r"S\d{1,3}", k) or not -12 <= db <= 12:
                raise ValueError("lautstaerke_db: Schlüssel S1 …, Werte −12 bis +12 dB")
        return v


class FassungAnfrage(BaseModel):
    request_id: str
    abschrift_storage_id: int = Field(..., ge=1)
    abschrift_fp: str = Field(..., pattern=r"^sha256:[0-9a-f]{64}$")
    quelle_url: Optional[str] = None
    einstellungen: FassungEinstellungen = Field(default_factory=FassungEinstellungen)


def sprecher_segmente(woerter: list, luecke_ms: int = SEGMENT_LUECKE_MS) -> list[dict]:
    """Zusammenhängende Wörter eines Sprechers als Segment; kurze Lücken desselben
    Sprechers werden überbrückt. Wörter ohne Sprecher bleiben außen vor."""
    out: list[dict] = []
    for w in woerter:
        s = w.get("sprecher")
        if not s:
            continue
        if out and out[-1]["sprecher"] == s and w["start_ms"] - out[-1]["bis_ms"] <= luecke_ms:
            out[-1]["bis_ms"] = max(out[-1]["bis_ms"], w["ende_ms"])
        else:
            out.append({"sprecher": s, "von_ms": w["start_ms"], "bis_ms": w["ende_ms"]})
    return out


def _fassung_pfad(rid: str) -> Path:
    from ai.services import narrate_jobs as nj
    return nj.jobs_dir() / f"{rid}.fassung.wav"


def _fassung_peaks_pfad(rid: str) -> Path:
    from ai.services import narrate_jobs as nj
    return nj.jobs_dir() / f"{rid}.fassung.peaks.bin"


def _sha_datei(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


async def _arbeiter(quelle: Path, segmente: list, aus: Path, einstellungen: dict, frist_s: float,
                   puls=None) -> tuple[int, dict, str]:
    seg = aus.with_suffix(".segmente.json")
    seg.write_text(json.dumps(segmente), encoding="utf-8")
    proc = await asyncio.create_subprocess_exec(
        "nice", "-n", "10", FASSUNG_PYTHON, "-I", str(_FASSUNG_SKRIPT), "--ein", str(quelle), "--segmente", str(seg),
        "--aus", str(aus), "--einstellungen", json.dumps(einstellungen), "--modell", DFN_MODELL_DIR,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    arbeit = asyncio.ensure_future(proc.communicate())
    ende = asyncio.get_running_loop().time() + frist_s
    try:
        while True:
            rest = ende - asyncio.get_running_loop().time()
            if rest <= 0:
                raise asyncio.TimeoutError
            done, _ = await asyncio.wait({arbeit}, timeout=min(60.0, rest))
            if done:
                out, err = arbeit.result()
                break
            if puls:
                puls()                       # hält updated_at frisch (sonst nach 10 min „haengt“)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise HTTPException(status_code=504, detail={"error": "fassung_zeitueberschreitung", "frist_s": int(frist_s)})
    try:
        bericht = json.loads(out.decode("utf-8").strip().splitlines()[-1])
    except Exception:
        bericht = {}
    return proc.returncode, bericht, err.decode("utf-8", "replace")[-600:]


async def _ton_rechnen(datei: Path, vergleich: Optional[Path] = None, frist_s: float = 1800.0) -> dict:
    """tools/radio_ton.py in TON_PYTHON; letzte Zeile von stdout ist das Ergebnis."""
    args = ["nice", "-n", "10", TON_PYTHON, "-I", str(_TON_SKRIPT), "--ein", str(datei),
            "--modelle", str(ton_modelle_dir())]
    if vergleich is not None:
        args += ["--vergleich", str(vergleich)]
    proc = await asyncio.create_subprocess_exec(
        *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        env={**os.environ, "TON_GERAET": os.getenv("TON_GERAET", "cpu"), "OMP_NUM_THREADS": "4"})
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=frist_s)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise RuntimeError("ton_zeitueberschreitung")
    if proc.returncode != 0:
        raise RuntimeError(f"ton_rc_{proc.returncode}")
    return json.loads(out.decode("utf-8").strip().splitlines()[-1])


async def _gegenprobe(rid: str, quelle: Path, aus: Path, tmp: Path, req: "FassungAnfrage",
                      abschrift: dict) -> tuple[dict, Path]:
    """N5: Tonanalyse von Original und Fassung, Vergleich je Abschnitt; verschlechterte Abschnitte
    werden durch das Original ersetzt (Gesamtverstärkung, 200 ms Übergang). Fällt die Analyse
    aus, bleibt die Fassung unverändert und die Antwort sagt warum (kein stiller Erfolg)."""
    from ai.services import ton_gegenprobe as tg
    if ton_modus() == "aus" or not (Path(TON_PYTHON).exists() and _TON_SKRIPT.exists()):
        return {"nicht_gelaufen": "ton_aus" if ton_modus() == "aus" else "ton_nicht_eingerichtet"}, aus
    dauer_s = float((abschrift.get("quelle") or {}).get("dauer_s") or 3600)
    try:
        await _ton_gewichte_sichern()
        vorher = _ton_ergebnis(req.abschrift_storage_id, req.abschrift_fp)
        o = vorher[1] if vorher else await _ton_rechnen(quelle, frist_s=max(600.0, dauer_s))
        from ai.services import narrate_jobs as nj
        nj.stufe(rid, "gegenprobe")                    # hält updated_at frisch zwischen den Läufen
        f = await _ton_rechnen(aus, vergleich=quelle, frist_s=max(600.0, dauer_s))
    except (HTTPException, RuntimeError, ValueError) as e:
        grund = e.detail.get("error") if isinstance(e, HTTPException) and isinstance(e.detail, dict) else str(e)[:60]
        logger.warning("fassung rid=%s gegenprobe nicht gelaufen: %s", rid, grund)
        return {"nicht_gelaufen": grund}, aus
    try:
        erg = tg.pruefen(o.get("abschnitte") or [], f.get("abschnitte") or [])
    except tg.RasterUngleich:
        logger.warning("fassung rid=%s gegenprobe: raster ungleich", rid)
        return {"nicht_gelaufen": "raster_ungleich"}, aus
    bereiche = tg.bereiche(erg["schlechter"])
    bericht = {"geprueft": erg["geprueft"], "pegel_ref_db": erg["pegel_ref_db"], "schlechter": erg["schlechter"],
               "zurueckgenommen": bereiche, "original_analyse": vorher[0] if vorher else "im_lauf",
               "schwellen": {"ovrl_delta": tg.GEGEN_OVRL_DELTA, "korrelation_min": tg.GEGEN_KORR_MIN,
                             "pegel_db": tg.GEGEN_PEGEL_DB}}
    if not bereiche:
        return bericht, aus
    neu = tmp / "fassung_gegenprobe.wav"
    proc = await asyncio.create_subprocess_exec(
        "nice", "-n", "10", FASSUNG_PYTHON, "-I", str(_FASSUNG_SKRIPT), "--ein", str(quelle), "--fassung", str(aus),
        "--aus", str(neu), "--flicken", json.dumps({"bereiche": bereiche, "gain_db": erg["pegel_ref_db"]}),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, err = await asyncio.wait_for(proc.communicate(), timeout=max(600.0, dauer_s))
    try:
        fb = json.loads(out.decode("utf-8").strip().splitlines()[-1])
    except Exception:
        fb = {}
    if proc.returncode != 0 or not neu.exists() or fb.get("samples") != (abschrift.get("quelle") or {}).get("samples"):
        logger.warning("fassung rid=%s flicken rc=%s", rid, proc.returncode)
        raise HTTPException(status_code=500, detail={"error": "gegenprobe_flicken_fehlgeschlagen", "bericht": fb})
    bericht["versatz_samples"] = fb.get("versatz_samples")
    bericht["lufs_nachher"] = fb.get("nachher")
    logger.info("fassung rid=%s gegenprobe: %d bereiche zurueckgenommen", rid, len(bereiche))
    return bericht, neu


async def _fassung_lauf(rid: str, req: FassungAnfrage, abschrift: dict, url: str) -> None:
    from ai.services import narrate_jobs as nj
    try:
        async with _FASSUNG_SPERRE:
            with tempfile.TemporaryDirectory(prefix="fassung-") as d:
                quelle = Path(d) / "quelle"
                nj.stufe(rid, "laden")
                groesse, sha = await _quelle_holen(url, quelle)
                soll = (abschrift.get("quelle") or {}).get("sha256")
                if sha != soll:
                    raise HTTPException(status_code=422, detail={"error": "quelle_passt_nicht",
                                                                 "erwartet": soll, "gefunden": sha})
                segmente = sprecher_segmente(abschrift.get("woerter") or [])
                dauer_s = float((abschrift.get("quelle") or {}).get("dauer_s") or 3600)
                nj.stufe(rid, "rechnen")
                aus = Path(d) / "fassung.wav"
                rc, bericht, fehler = await _arbeiter(quelle, segmente, aus, req.einstellungen.model_dump(),
                                                      frist_s=max(900.0, dauer_s * 1.5),
                                                      puls=lambda: nj.stufe(rid, "rechnen"))
                if rc == 3:
                    raise HTTPException(status_code=422, detail={"error": "versatz_zu_gross", "bericht": bericht})
                if rc != 0 or not aus.exists():
                    logger.warning("fassung rid=%s arbeiter rc=%s: %s", rid, rc, fehler)
                    raise HTTPException(status_code=500, detail={"error": "fassung_fehlgeschlagen", "rc": rc})
                sha_nachher = _sha_datei(quelle)
                q = abschrift["quelle"]
                if bericht.get("samples") != q.get("samples") or bericht.get("samples_fassung") != q.get("samples") \
                        or bericht.get("sample_rate") != q.get("sample_rate"):
                    raise HTTPException(status_code=500, detail={"error": "fassung_laenge_falsch", "bericht": bericht})
                gegen = None
                if req.einstellungen.gegenprobe:
                    nj.stufe(rid, "gegenprobe")
                    gegen, aus = await _gegenprobe(rid, quelle, aus, Path(d), req, abschrift)
                nj.stufe(rid, "speichern")
                ziel = _fassung_pfad(rid)
                ziel.write_bytes(aus.read_bytes())
                f_sha = _sha_datei(ziel)
                pcm = await asyncio.to_thread(_pcm_mono, ziel, q["sample_rate"])
                peaks, werte = await asyncio.to_thread(al.peaks, pcm, q["sample_rate"])
                del pcm
                _fassung_peaks_pfad(rid).write_bytes(peaks)
                sid, sfehler = None, None
                try:
                    from ai.clients.storage_client import save_file_and_record
                    o = await save_file_and_record(data=ziel.read_bytes(), original_filename=f"fassung_{rid}.wav",
                                                   context="radio-schnitt", is_public=False, private=True,
                                                   analyze=False)
                    sid = o.id
                except Exception as e:
                    sfehler = type(e).__name__
        ergebnis = {
            "vertrag": al.VERTRAG, "fassung_storage_id": sid, "fassung_sha256": f_sha,
            "abschrift_storage_id": req.abschrift_storage_id, "abschrift_fp": req.abschrift_fp,
            "quelle": {"storage_id": q.get("storage_id"), "sha256_abschrift": soll, "sha256_geladen": sha,
                       "sha256_nach_rechnen": sha_nachher, "bytes": groesse},
            "samples": bericht["samples_fassung"], "sample_rate": bericht["sample_rate"], "kanaele": bericht["kanaele"],
            "versatz_samples": bericht.get("versatz_samples"),
            "lautheit": {"vorher": bericht.get("vorher"), "nachher": bericht.get("nachher")},
            "herkunft": {"einstellungen": req.einstellungen.model_dump(), "stufen": bericht.get("stufen"),
                         "segmente": len(segmente), "werkzeug": "tools/radio_fassung.py"},
            "peaks": {"je_sekunde": al.PEAKS_JE_SEKUNDE, "werte": werte, "format": "int8-minmax-mono",
                      "abruf": f"/ai/audio/fassung/{rid}/peaks"},
            "abruf": f"/ai/audio/fassung/{rid}/datei",
            "gegenprobe": gegen,
        }
        if gegen and gegen.get("versatz_samples"):
            ergebnis["versatz_samples"] = gegen["versatz_samples"]
        if sfehler:
            ergebnis["storage_fehler"] = sfehler
        nj.abschliessen(rid, ergebnis)
        logger.info("fassung fertig rid=%s versatz=%s", rid, ergebnis["versatz_samples"])
    except HTTPException as e:
        nj.scheitern(rid, e.status_code, e.detail)
        logger.warning("fassung gescheitert rid=%s status=%s", rid, e.status_code)
    except Exception as e:
        nj.scheitern(rid, 500, {"error": "fassung_fehlgeschlagen", "grund": type(e).__name__})
        logger.exception("fassung fehlgeschlagen rid=%s", rid)


@router.post("/audio/fassung", status_code=202)
async def fassung_starten(req: FassungAnfrage, request: Request,
                          authorization: Optional[str] = Header(None),
                          x_api_key: Optional[str] = Header(None, alias="X-API-KEY")):
    from ai.services import narrate_jobs as nj
    wer = _aufrufer(request, authorization, x_api_key)
    rid = req.request_id
    if not nj.request_id_ok(rid):
        raise HTTPException(status_code=422, detail={"error": "invalid_request_id"})
    if not (Path(FASSUNG_PYTHON).exists() and _FASSUNG_SKRIPT.exists()):
        raise HTTPException(status_code=503, detail={"error": "fassung_nicht_eingerichtet",
                                                     "hinweis": "FASSUNG_PYTHON bzw. tools/radio_fassung.py fehlt."})
    h = al.anfrage_hash(req.model_dump())
    alt = nj.lesen(rid)
    if alt:
        if alt.get("kind") != KIND_F:
            raise HTTPException(status_code=409, detail={"error": "request_id_gehoert_anderer_route", "request_id": rid})
        if alt.get("payload_hash") != h:
            raise HTTPException(status_code=409, detail={"error": "request_id_konflikt", "job_id": rid})
        if alt.get("state") != "failed":
            return JSONResponse(status_code=200, content={**_antwort(alt), "wiederholt": True})
    _a_rid, abschrift = _abschrift_finden(req.abschrift_storage_id)
    if abschrift.get("abschrift_fp") != req.abschrift_fp:
        raise HTTPException(status_code=422, detail={"error": "abschrift_veraltet", "erwartet": req.abschrift_fp,
                                                     "gefunden": abschrift.get("abschrift_fp")})
    try:
        gewonnen = nj.reservieren(rid, h, kind=KIND_F, extra={"aufrufer": wer[:64]}) or \
            nj.uebernehmen(rid, h, KIND_F, lambda a: a.get("state") == "failed" and a.get("payload_hash") == h)
    except nj.ClaimConflict:
        gewonnen = None
    if not gewonnen:
        d = nj.lesen(rid) or {"request_id": rid, "state": "running"}
        return JSONResponse(status_code=200, content={**_antwort(d), "wiederholt": True})
    url = req.quelle_url
    if not url:
        base = os.getenv("STORAGE_API_URL", "https://api-storage.arkturian.com").rstrip("/")
        url = f"{base}/storage/media/{int(abschrift['quelle']['storage_id'])}?variant=full"
    task = asyncio.create_task(_fassung_lauf(rid, req, abschrift, url))
    _LAEUFE.add(task)
    task.add_done_callback(_LAEUFE.discard)
    logger.info("fassung gestartet rid=%s aufrufer=%s abschrift=%s", rid, wer[:64], req.abschrift_storage_id)
    return {**_antwort(nj.lesen(rid) or gewonnen), "wiederholt": False}


def _fassung_job(request_id: str) -> dict:
    from ai.services import narrate_jobs as nj
    d = nj.lesen(request_id) if nj.request_id_ok(request_id) else None
    if not d or d.get("kind") != KIND_F:
        raise HTTPException(status_code=404, detail={"error": "unbekannte_request_id", "request_id": request_id})
    return d


@router.get("/audio/fassung/{request_id}")
async def fassung_status(request_id: str, request: Request,
                         authorization: Optional[str] = Header(None),
                         x_api_key: Optional[str] = Header(None, alias="X-API-KEY")):
    _aufrufer(request, authorization, x_api_key)
    return _antwort(_fassung_job(request_id))


@router.get("/audio/fassung/{request_id}/peaks")
async def fassung_peaks(request_id: str, request: Request,
                        authorization: Optional[str] = Header(None),
                        x_api_key: Optional[str] = Header(None, alias="X-API-KEY")):
    _aufrufer(request, authorization, x_api_key)
    d = _fassung_job(request_id)
    p = _fassung_peaks_pfad(request_id)
    if d.get("state") != "done" or not p.exists():
        raise HTTPException(status_code=404, detail={"error": "keine_peaks", "request_id": request_id})
    return Response(content=p.read_bytes(), media_type="application/octet-stream")


@router.get("/audio/fassung/{request_id}/datei")
async def fassung_datei(request_id: str, request: Request,
                        authorization: Optional[str] = Header(None),
                        x_api_key: Optional[str] = Header(None, alias="X-API-KEY")):
    _aufrufer(request, authorization, x_api_key)
    d = _fassung_job(request_id)
    p = _fassung_pfad(request_id)
    if d.get("state") != "done" or not p.exists():
        raise HTTPException(status_code=404, detail={"error": "keine_fassung", "request_id": request_id})
    return datei_mit_range(request, p, "audio/wav", f"fassung_{request_id}.wav")


def datei_mit_range(request: Request, pfad: Path, media_type: str, name: str):
    """Datei mit Byte-Range (RFC 9110): 206 mit Content-Range, 416 außerhalb,
    sonst 200. Starlette 0.27 kann das in FileResponse noch nicht (Story-Codex 28.11.)."""
    from fastapi.responses import FileResponse, StreamingResponse
    groesse = pfad.stat().st_size
    kopf = {"Accept-Ranges": "bytes", "Content-Disposition": f'inline; filename="{name}"'}
    roh = (request.headers.get("range") or "").strip()
    if not roh:
        return FileResponse(pfad, media_type=media_type, headers=kopf)
    import re
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", roh)
    if not m or (m.group(1) == "" and m.group(2) == ""):
        return Response(status_code=416, headers={**kopf, "Content-Range": f"bytes */{groesse}"})
    if m.group(1) == "":                       # letzte n Bytes
        n = int(m.group(2))
        if n == 0:
            return Response(status_code=416, headers={**kopf, "Content-Range": f"bytes */{groesse}"})
        start, ende = max(0, groesse - n), groesse - 1
    else:
        start = int(m.group(1))
        ende = min(int(m.group(2)), groesse - 1) if m.group(2) else groesse - 1
    if start >= groesse or ende < start:
        return Response(status_code=416, headers={**kopf, "Content-Range": f"bytes */{groesse}"})

    def stuecke():
        with pfad.open("rb") as f:
            f.seek(start)
            rest = ende - start + 1
            while rest > 0:
                b = f.read(min(1 << 16, rest))
                if not b:
                    break
                rest -= len(b)
                yield b
    return StreamingResponse(stuecke(), status_code=206, media_type=media_type,
                             headers={**kopf, "Content-Range": f"bytes {start}-{ende}/{groesse}",
                                      "Content-Length": str(ende - start + 1)})


# ── Schnitt (Projekt 32, A7; Vertrag Abschnitt 5) ────────────────────────────
#
# Alle Ankerfehler kommen synchron als 422, bevor ein Job entsteht. Was nur am Ton
# prüfbar ist (Stille an jeder Schnittstelle, Überlappung nach dem Einrasten), endet
# den Job mit 422 und `eintraege`; ein Export entsteht nur, wenn jede Schnittstelle besteht.

KIND_S = "schnitt"
_SCHNITT_SKRIPT = Path(__file__).resolve().parents[2] / "tools" / "radio_schnitt.py"


class SchnittAnfrage(BaseModel):
    request_id: str
    quelle_storage_id: int = Field(..., ge=1)
    quelle_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    abschrift_storage_id: int = Field(..., ge=1)
    abschrift_fp: str = Field(..., pattern=r"^sha256:[0-9a-f]{64}$")
    vorschlaege_storage_id: int = Field(..., ge=1)
    vorschlaege_fp: str = Field(..., pattern=r"^sha256:[0-9a-f]{64}$")
    ton: Optional[str] = Field(None, max_length=128)
    quelle_url: Optional[str] = None
    blende_ms: int = Field(20, ge=1, le=200)
    schwelle_db: float = Field(-40.0, ge=-80, le=-20)
    ziel_lufs: Optional[float] = Field(-23.0, ge=-31, le=-14)
    max_peak_db: float = Field(-1.0, ge=-6, le=0)
    format: str = "wav"
    eintraege: List[dict] = Field(default_factory=list, max_length=5000)


def _vorschlaege_finden(storage_id: int) -> tuple[str, dict, bytes]:
    from ai.services import narrate_jobs as nj
    for p in sorted(nj.jobs_dir().glob("*.json")):
        if p.name.endswith((".vorschlaege.json", ".semantik.json", ".roh.json", ".segmente.json")):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        r = d.get("result") or {}
        if d.get("kind") == KIND_V and d.get("state") == "done" and r.get("vorschlaege_storage_id") == storage_id:
            daten = _vorschlaege_pfad(d["request_id"]).read_bytes()
            return d["request_id"], json.loads(daten), daten
    raise HTTPException(status_code=422, detail={"error": "vorschlaege_unbekannt", "vorschlaege_storage_id": storage_id})


def _ton_finden(ton: str, req: SchnittAnfrage) -> Optional[Path]:
    """None = Original (wird geladen); sonst der Pfad der Fassung auf diesem Dienst."""
    if ton == "original":
        return None
    from ai.services import narrate_jobs as nj
    d = nj.lesen(ton) if nj.request_id_ok(ton) else None
    r = (d or {}).get("result") or {}
    if not d or d.get("kind") != KIND_F or d.get("state") != "done" or not _fassung_pfad(ton).exists():
        raise HTTPException(status_code=422, detail={"error": "ton_unbekannt", "ton": ton,
                                                     "hinweis": "\"original\" oder die request_id einer fertigen Fassung"})
    if r.get("abschrift_storage_id") != req.abschrift_storage_id or r.get("abschrift_fp") != req.abschrift_fp:
        raise HTTPException(status_code=422, detail={"error": "fassung_andere_abschrift", "ton": ton})
    if (r.get("quelle") or {}).get("sha256_geladen") != req.quelle_sha256:
        raise HTTPException(status_code=409, detail={"error": "quelle_geaendert", "ton": ton})
    return _fassung_pfad(ton)


def _schnitt_pfad(rid: str) -> Path:
    from ai.services import narrate_jobs as nj
    return nj.jobs_dir() / f"{rid}.schnitt.wav"


def _schnitt_peaks_pfad(rid: str) -> Path:
    from ai.services import narrate_jobs as nj
    return nj.jobs_dir() / f"{rid}.schnitt.peaks.bin"


async def _schnitt_rechnen(ton: Path, auftraege: list, aus: Path, einstellungen: dict, frist_s: float,
                           puls=None) -> tuple[int, dict, str]:
    datei = aus.with_suffix(".auftraege.json")
    datei.write_text(json.dumps(auftraege), encoding="utf-8")
    proc = await asyncio.create_subprocess_exec(
        "nice", "-n", "10", FASSUNG_PYTHON, "-I", str(_SCHNITT_SKRIPT), "--ton", str(ton), "--auftraege", str(datei),
        "--aus", str(aus), "--einstellungen", json.dumps(einstellungen),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    arbeit = asyncio.ensure_future(proc.communicate())
    ende = asyncio.get_running_loop().time() + frist_s
    try:
        while True:
            rest = ende - asyncio.get_running_loop().time()
            if rest <= 0:
                raise asyncio.TimeoutError
            done, _ = await asyncio.wait({arbeit}, timeout=min(60.0, rest))
            if done:
                out, err = arbeit.result()
                break
            if puls:
                puls()
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise HTTPException(status_code=504, detail={"error": "schnitt_zeitueberschreitung", "frist_s": int(frist_s)})
    try:
        bericht = json.loads(out.decode("utf-8").strip().splitlines()[-1])
    except Exception:
        bericht = {}
    return proc.returncode, bericht, err.decode("utf-8", "replace")[-600:]


async def _schnitt_lauf(rid: str, req: SchnittAnfrage, abschrift: dict, auftraege: list, ton_pfad: Optional[Path],
                        url: str) -> None:
    from ai.services import narrate_jobs as nj
    try:
        async with _FASSUNG_SPERRE:
            with tempfile.TemporaryDirectory(prefix="schnitt-") as d:
                if ton_pfad is None:
                    nj.stufe(rid, "laden")
                    ton_pfad = Path(d) / "quelle"
                    _n, sha = await _quelle_holen(url, ton_pfad)
                    if sha != req.quelle_sha256:
                        raise HTTPException(status_code=409, detail={"error": "quelle_geaendert",
                                                                     "erwartet": req.quelle_sha256, "gefunden": sha})
                nj.stufe(rid, "rechnen")
                aus = Path(d) / "schnitt.wav"
                einst = {"schwelle_db": req.schwelle_db, "blende_ms": req.blende_ms, "ziel_lufs": req.ziel_lufs,
                         "max_peak_db": req.max_peak_db}
                dauer_s = float((abschrift.get("quelle") or {}).get("dauer_s") or 3600)
                rc, bericht, fehler = await _schnitt_rechnen(ton_pfad, auftraege, aus, einst,
                                                             frist_s=max(900.0, dauer_s), puls=lambda: nj.stufe(rid, "rechnen"))
                if rc == 4:
                    raise HTTPException(status_code=422, detail=bericht)
                if rc != 0 or not aus.exists():
                    logger.warning("schnitt rid=%s rechnen rc=%s: %s", rid, rc, fehler)
                    raise HTTPException(status_code=500, detail={"error": "schnitt_fehlgeschlagen", "rc": rc,
                                                                 "bericht": bericht})
                q = abschrift["quelle"]
                entfernt = bericht.get("entfernt") or {}
                soll = int(q["samples"]) - sum(b - a for a, b in entfernt.values())
                if bericht.get("samples_quelle") != q["samples"] or bericht.get("samples") != soll:
                    raise HTTPException(status_code=500, detail={"error": "schnitt_laenge_falsch", "soll": soll,
                                                                 "bericht": bericht})
                nj.stufe(rid, "speichern")
                ziel = _schnitt_pfad(rid)
                ziel.write_bytes(aus.read_bytes())
                pcm = await asyncio.to_thread(_pcm_mono, ziel, q["sample_rate"])
                peaks, werte = await asyncio.to_thread(al.peaks, pcm, q["sample_rate"])
                del pcm
                _schnitt_peaks_pfad(rid).write_bytes(peaks)
                sid, sfehler = None, None
                try:
                    from ai.clients.storage_client import save_file_and_record
                    o = await save_file_and_record(data=ziel.read_bytes(), original_filename=f"schnitt_{rid}.wav",
                                                   context="radio-schnitt", is_public=False, private=True, analyze=False)
                    sid = o.id
                except Exception as e:
                    sfehler = type(e).__name__
        ergebnis = {
            "vertrag": al.VERTRAG, "storage_id": sid, "sha256": _sha_datei(ziel), "ton": req.ton,
            "quelle_sha256": req.quelle_sha256, "abschrift_fp": req.abschrift_fp, "vorschlaege_fp": req.vorschlaege_fp,
            "samples": bericht["samples"], "samples_quelle": bericht["samples_quelle"], "sample_rate": bericht["sample_rate"],
            "kanaele": bericht["kanaele"], "dauer_s": bericht["dauer_s"], "lufs": bericht.get("lufs"),
            "lufs_ffmpeg": (bericht.get("ffmpeg") or {}).get("lufs"), "begrenzer": bericht.get("begrenzer"),
            "angewandt": [a["eintrag_id"] for a in auftraege], "entfernt": entfernt, "messung": bericht.get("messung"),
            "einstellungen": {"schwelle_db": req.schwelle_db, "blende_ms": req.blende_ms, "ziel_lufs": req.ziel_lufs,
                              "max_peak_db": req.max_peak_db, "suche_ms": 200, "naechste_ms": 50},
            "peaks": {"je_sekunde": al.PEAKS_JE_SEKUNDE, "werte": werte, "format": "int8-minmax-mono",
                      "abruf": f"/ai/audio/schnitt/{rid}/peaks"},
            "abruf": f"/ai/audio/schnitt/{rid}/datei",
        }
        if sfehler:
            ergebnis["storage_fehler"] = sfehler
        nj.abschliessen(rid, ergebnis)
        logger.info("schnitt fertig rid=%s eintraege=%d", rid, len(auftraege))
    except HTTPException as e:
        nj.scheitern(rid, e.status_code, e.detail)
        logger.warning("schnitt gescheitert rid=%s status=%s", rid, e.status_code)
    except Exception as e:
        nj.scheitern(rid, 500, {"error": "schnitt_fehlgeschlagen", "grund": type(e).__name__})
        logger.exception("schnitt fehlgeschlagen rid=%s", rid)


@router.post("/audio/schnitt", status_code=202)
async def schnitt_starten(req: SchnittAnfrage, request: Request,
                          authorization: Optional[str] = Header(None),
                          x_api_key: Optional[str] = Header(None, alias="X-API-KEY")):
    from ai.services import narrate_jobs as nj
    from ai.services import schnitt as sn
    wer = _aufrufer(request, authorization, x_api_key)
    rid = req.request_id
    if not nj.request_id_ok(rid):
        raise HTTPException(status_code=422, detail={"error": "invalid_request_id"})
    if not req.ton:
        raise HTTPException(status_code=422, detail={"error": "ton_fehlt",
                                                     "hinweis": "ton ist Pflicht: \"original\" oder eine Fassung"})
    if req.format != "wav":
        raise HTTPException(status_code=422, detail={"error": "format_ungueltig", "erlaubt": ["wav"]})
    if not (Path(FASSUNG_PYTHON).exists() and _SCHNITT_SKRIPT.exists()):
        raise HTTPException(status_code=503, detail={"error": "schnitt_nicht_eingerichtet"})
    h = al.anfrage_hash(req.model_dump())
    alt = nj.lesen(rid)
    if alt:
        if alt.get("kind") != KIND_S:
            raise HTTPException(status_code=409, detail={"error": "request_id_gehoert_anderer_route", "request_id": rid})
        if alt.get("payload_hash") != h:
            raise HTTPException(status_code=409, detail={"error": "request_id_konflikt", "job_id": rid})
        if alt.get("state") != "failed":
            return JSONResponse(status_code=200, content={**_antwort(alt), "wiederholt": True})
    _a, abschrift = _abschrift_finden(req.abschrift_storage_id)
    if abschrift.get("abschrift_fp") != req.abschrift_fp:
        raise HTTPException(status_code=422, detail={"error": "anker_veraltet", "grund": "abschrift_fp",
                                                     "erwartet": req.abschrift_fp, "gefunden": abschrift.get("abschrift_fp")})
    q = abschrift.get("quelle") or {}
    if q.get("storage_id") != req.quelle_storage_id or q.get("sha256") != req.quelle_sha256:
        raise HTTPException(status_code=409, detail={"error": "quelle_geaendert", "erwartet": req.quelle_sha256,
                                                     "gefunden": q.get("sha256")})
    _v, vorschlaege, vbytes = _vorschlaege_finden(req.vorschlaege_storage_id)
    fp = "sha256:" + hashlib.sha256(vbytes).hexdigest()
    if fp != req.vorschlaege_fp or vorschlaege.get("abschrift_fp") != req.abschrift_fp:
        raise HTTPException(status_code=422, detail={"error": "vorschlaege_veraltet", "erwartet": req.vorschlaege_fp,
                                                     "gefunden": fp})
    ton_pfad = _ton_finden(req.ton, req)
    auftraege = sn.pruefen(req.eintraege, abschrift, vorschlaege)          # 422 mit allen Fehlern
    try:
        gewonnen = nj.reservieren(rid, h, kind=KIND_S, extra={"aufrufer": wer[:64]}) or \
            nj.uebernehmen(rid, h, KIND_S, lambda a: a.get("state") == "failed" and a.get("payload_hash") == h)
    except nj.ClaimConflict:
        gewonnen = None
    if not gewonnen:
        d = nj.lesen(rid) or {"request_id": rid, "state": "running"}
        return JSONResponse(status_code=200, content={**_antwort(d), "wiederholt": True})
    url = req.quelle_url
    if not url:
        base = os.getenv("STORAGE_API_URL", "https://api-storage.arkturian.com").rstrip("/")
        url = f"{base}/storage/media/{int(req.quelle_storage_id)}?variant=full"
    task = asyncio.create_task(_schnitt_lauf(rid, req, abschrift, auftraege, ton_pfad, url))
    _LAEUFE.add(task)
    task.add_done_callback(_LAEUFE.discard)
    logger.info("schnitt gestartet rid=%s aufrufer=%s eintraege=%d ton=%s", rid, wer[:64], len(auftraege), req.ton)
    return {**_antwort(nj.lesen(rid) or gewonnen), "wiederholt": False}


def _schnitt_job(request_id: str) -> dict:
    from ai.services import narrate_jobs as nj
    d = nj.lesen(request_id) if nj.request_id_ok(request_id) else None
    if not d or d.get("kind") != KIND_S:
        raise HTTPException(status_code=404, detail={"error": "unbekannte_request_id", "request_id": request_id})
    return d


@router.get("/audio/schnitt/{request_id}")
async def schnitt_status(request_id: str, request: Request,
                         authorization: Optional[str] = Header(None),
                         x_api_key: Optional[str] = Header(None, alias="X-API-KEY")):
    _aufrufer(request, authorization, x_api_key)
    return _antwort(_schnitt_job(request_id))


@router.get("/audio/schnitt/{request_id}/peaks")
async def schnitt_peaks(request_id: str, request: Request,
                        authorization: Optional[str] = Header(None),
                        x_api_key: Optional[str] = Header(None, alias="X-API-KEY")):
    _aufrufer(request, authorization, x_api_key)
    d = _schnitt_job(request_id)
    p = _schnitt_peaks_pfad(request_id)
    if d.get("state") != "done" or not p.exists():
        raise HTTPException(status_code=404, detail={"error": "keine_peaks", "request_id": request_id})
    return Response(content=p.read_bytes(), media_type="application/octet-stream")


@router.get("/audio/schnitt/{request_id}/datei")
async def schnitt_datei(request_id: str, request: Request,
                        authorization: Optional[str] = Header(None),
                        x_api_key: Optional[str] = Header(None, alias="X-API-KEY")):
    _aufrufer(request, authorization, x_api_key)
    d = _schnitt_job(request_id)
    p = _schnitt_pfad(request_id)
    if d.get("state") != "done" or not p.exists():
        raise HTTPException(status_code=404, detail={"error": "kein_schnitt", "request_id": request_id})
    return datei_mit_range(request, p, "audio/wav", f"schnitt_{request_id}.wav")


# ── Tonanalyse (Projekt 32, N3): Brouhaha + DNSMOS in api-ai ─────────────────
#
# Alex 28.11.: die Netze laufen in api-ai selbst, steuerbar je Installation.
# ton.modus (Config-Schnappschuss, sonst TON_MODUS): aus | bei_bedarf (Vorgabe; fehlende Gewichte beim ersten Aufruf aus
# fester Quelle mit SHA-256) | geladen (Gewichte müssen vorhanden sein). Kostenlos.

KIND_T = "ton"
TON_PYTHON = os.getenv("TON_PYTHON", "/opt/api-ai/ton-venv/bin/python")
_TON_SKRIPT = Path(__file__).resolve().parents[2] / "tools" / "radio_ton.py"
TON_GEWICHTE = {
    "brouhaha/best.ckpt": (
        "https://raw.githubusercontent.com/marianne-m/brouhaha-vad/9132cbe62ac78f90abdbc21bcf6ec6cfe9bb4891/"
        "models/best/checkpoints/best.ckpt",
        "9c237e4a7b1de8b456dbee25db853342bf374b19d8732b72b61356519e390ae1"),
    "dnsmos/sig_bak_ovr.onnx": (
        "https://raw.githubusercontent.com/microsoft/DNS-Challenge/82f1b17e7776a43eee395d0f45bae8abb700ad00/"
        "DNSMOS/DNSMOS/sig_bak_ovr.onnx",
        "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd"),
}
_TON_LADEN = asyncio.Lock()


def ton_modus() -> str:
    """Config-Schnappschuss `ton.modus` (#4291) vor TON_MODUS, sonst bei_bedarf.
    Unbekanntes schaltet ab, nicht an."""
    m = cs.wert("ton.modus")
    if not isinstance(m, str) or not m.strip():
        m = os.getenv("TON_MODUS") or "bei_bedarf"
    m = m.strip().lower()
    return m if m in ("aus", "bei_bedarf", "geladen") else "aus"


def ton_modelle_dir() -> Path:
    return Path(os.getenv("TON_MODELLE", "/var/lib/api-ai/ton-modelle"))


def _ton_fehlend(gewichte: Optional[dict] = None) -> list[str]:
    d = ton_modelle_dir()
    return [rel for rel, (_u, sha) in (gewichte or TON_GEWICHTE).items()
            if not (d / rel).exists() or _sha_datei(d / rel) != sha]


async def _ton_gewichte_sichern(gewichte: Optional[dict] = None) -> None:
    """bei_bedarf: fehlende Gewichte aus fester Quelle holen, Prüfsumme vor dem Ablegen."""
    import httpx
    gewichte = gewichte or TON_GEWICHTE
    async with _TON_LADEN:
        fehlend = await asyncio.to_thread(_ton_fehlend, gewichte)
        if not fehlend:
            return
        if ton_modus() != "bei_bedarf":
            raise HTTPException(status_code=503, detail={"error": "ton_modelle_fehlen", "fehlend": fehlend,
                                                         "modus": ton_modus()})
        for rel in fehlend:
            url, sha = gewichte[rel]
            ziel = ton_modelle_dir() / rel
            ziel.parent.mkdir(parents=True, exist_ok=True)
            tmp = ziel.with_suffix(ziel.suffix + ".teil")
            h = hashlib.sha256()
            async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as c:
                async with c.stream("GET", url) as r:
                    if r.status_code != 200:
                        raise HTTPException(status_code=503, detail={"error": "ton_modell_nicht_ladbar", "modell": rel,
                                                                     "status": r.status_code})
                    with tmp.open("wb") as f:
                        async for b in r.aiter_bytes(1 << 20):
                            h.update(b)
                            f.write(b)
            if h.hexdigest() != sha:
                tmp.unlink(missing_ok=True)
                raise HTTPException(status_code=503, detail={"error": "ton_modell_pruefsumme", "modell": rel})
            tmp.replace(ziel)
            logger.info("ton: modell geladen %s", rel)


# A9: Forced Aligner für die Wortzeiten der Abschrift (1,2 GB, nur bei Bedarf geladen).
_ALIGNER_REV = "4b8a02957378d0f2da2ef74091156b032c485a89"
_ALIGNER_URL = f"https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-german/resolve/{_ALIGNER_REV}/"
ALIGNER_GEWICHTE = {f"aligner/wav2vec2-large-xlsr-53-german/{n}": (_ALIGNER_URL + n, sha) for n, sha in (
    ("config.json", "42175a918795a7343c58dbcad995603912a0d85c729cc4d7b8eb089a7a569183"),
    ("preprocessor_config.json", "ca5999a45e98bb76ea87a461ba28a23ad32a5bb9f733b8e0f6546ff38b6c612d"),
    ("special_tokens_map.json", "bb7068de1150661a10b55f9e4b12a0e77af8bf91f5e45e1b58afaf1d0e17f675"),
    ("vocab.json", "31d0914432f4492a24ce83abfd767421844afe5cef20346a48c6c877dee28378"),
    ("pytorch_model.bin", "bff6d75ab89d8ca9cd103df9beb9c10f547501cf5a34aeabea1c8d736c1b81cb"),
)}
_AUSRICHTEN_SKRIPT = Path(__file__).resolve().parents[2] / "tools" / "radio_ausrichten.py"


def ausrichten_an() -> bool:
    return os.getenv("ABSCHRIFT_AUSRICHTEN", "1").strip() not in ("0", "aus", "false")


async def _ausrichten(quelle: Path, woerter: list, dauer_ms: int) -> tuple[list, dict]:
    """Wortzeiten aufs Signal legen (A9). Scheitert es, bleiben die whisper-Zeiten und
    `herkunft.ausrichtung` nennt den Grund: die bezahlte Abschrift geht nie verloren."""
    if not ausrichten_an():
        return woerter, {"nicht_gelaufen": "abgeschaltet"}
    if ton_modus() == "aus":
        return woerter, {"nicht_gelaufen": "ton_aus"}
    if not (Path(TON_PYTHON).exists() and _AUSRICHTEN_SKRIPT.exists()):
        return woerter, {"nicht_gelaufen": "ton_nicht_eingerichtet"}
    if not woerter:
        return woerter, {"nicht_gelaufen": "keine_woerter"}
    try:
        await _ton_gewichte_sichern(ALIGNER_GEWICHTE)
    except HTTPException as e:
        return woerter, {"nicht_gelaufen": (e.detail or {}).get("error", "modell_fehlt")}
    with tempfile.TemporaryDirectory(prefix="ausr-") as d:
        ein = Path(d) / "woerter.json"
        ein.write_text(json.dumps([{"wort": w["wort"], "start_ms": w["start_ms"], "ende_ms": w["ende_ms"]}
                                   for w in woerter], ensure_ascii=False), encoding="utf-8")
        proc = await asyncio.create_subprocess_exec(
            "nice", "-n", "10", TON_PYTHON, "-I", str(_AUSRICHTEN_SKRIPT), "--ein", str(quelle),
            "--woerter", str(ein), "--modelle", str(ton_modelle_dir()),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            env={**os.environ, "TON_GERAET": os.getenv("TON_GERAET", "cpu"), "OMP_NUM_THREADS": "4"})
        try:
            out, _err = await asyncio.wait_for(proc.communicate(), timeout=max(900.0, dauer_ms / 1000))
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return woerter, {"nicht_gelaufen": "zeitueberschreitung"}
    if proc.returncode != 0:
        logger.warning("ausrichten rc=%s", proc.returncode)
        return woerter, {"nicht_gelaufen": "rechenfehler"}
    try:
        erg = json.loads(out.decode("utf-8").strip().splitlines()[-1])
        neu, n = al.ausrichtung_anwenden(woerter, erg["woerter"])
    except Exception:
        logger.exception("ausrichten ergebnis")
        return woerter, {"nicht_gelaufen": "ergebnis_unlesbar"}
    return neu, {"modell": "jonatasgrosman/wav2vec2-large-xlsr-53-german", "revision": _ALIGNER_REV,
                 "ausgerichtet": n, "behalten": len(woerter) - n, "abweichend": erg.get("abweichend"),
                 "sekunden": erg.get("sekunden")}


class TonAnfrage(BaseModel):
    request_id: str
    abschrift_storage_id: int = Field(..., ge=1)
    abschrift_fp: str = Field(..., pattern=r"^sha256:[0-9a-f]{64}$")
    ton: Optional[str] = Field(None, max_length=128)
    quelle_url: Optional[str] = None
    abschnitt_s: float = Field(10.0, ge=10.0, le=60.0)


async def _ton_lauf(rid: str, req: TonAnfrage, abschrift: dict, ton_pfad: Optional[Path], url: str) -> None:
    from ai.services import narrate_jobs as nj
    try:
        await _ton_gewichte_sichern()
        async with _FASSUNG_SPERRE:
            with tempfile.TemporaryDirectory(prefix="ton-") as d:
                if ton_pfad is None:
                    nj.stufe(rid, "laden")
                    ton_pfad = Path(d) / "quelle"
                    _n, sha = await _quelle_holen(url, ton_pfad)
                    if sha != (abschrift.get("quelle") or {}).get("sha256"):
                        raise HTTPException(status_code=409, detail={"error": "quelle_geaendert"})
                nj.stufe(rid, "rechnen")
                proc = await asyncio.create_subprocess_exec(
                    "nice", "-n", "10", TON_PYTHON, "-I", str(_TON_SKRIPT), "--ein", str(ton_pfad),
                    "--modelle", str(ton_modelle_dir()), "--abschnitt_s", str(req.abschnitt_s),
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                    env={**os.environ, "TON_GERAET": os.getenv("TON_GERAET", "cpu"), "OMP_NUM_THREADS": "4"})
                dauer_s = float((abschrift.get("quelle") or {}).get("dauer_s") or 3600)
                try:
                    out, err = await asyncio.wait_for(proc.communicate(), timeout=max(600.0, dauer_s))
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
                    raise HTTPException(status_code=504, detail={"error": "ton_zeitueberschreitung"})
                if proc.returncode != 0:
                    logger.warning("ton rid=%s rc=%s: %s", rid, proc.returncode, err.decode("utf-8", "replace")[-400:])
                    raise HTTPException(status_code=500, detail={"error": "ton_fehlgeschlagen", "rc": proc.returncode})
                bericht = json.loads(out.decode("utf-8").strip().splitlines()[-1])
        nj.abschliessen(rid, {"vertrag": al.VERTRAG, "ton": req.ton, "abschrift_storage_id": req.abschrift_storage_id,
                              "abschrift_fp": req.abschrift_fp, **bericht})
        logger.info("ton fertig rid=%s abschnitte=%d", rid, len(bericht.get("abschnitte") or []))
    except HTTPException as e:
        nj.scheitern(rid, e.status_code, e.detail)
    except Exception as e:
        nj.scheitern(rid, 500, {"error": "ton_fehlgeschlagen", "grund": type(e).__name__})
        logger.exception("ton fehlgeschlagen rid=%s", rid)


@router.post("/audio/ton", status_code=202)
async def ton_starten(req: TonAnfrage, request: Request,
                      authorization: Optional[str] = Header(None),
                      x_api_key: Optional[str] = Header(None, alias="X-API-KEY")):
    from ai.services import narrate_jobs as nj
    wer = _aufrufer(request, authorization, x_api_key)
    rid = req.request_id
    if not nj.request_id_ok(rid):
        raise HTTPException(status_code=422, detail={"error": "invalid_request_id"})
    if not req.ton:
        raise HTTPException(status_code=422, detail={"error": "ton_fehlt"})
    if ton_modus() == "aus":
        raise HTTPException(status_code=503, detail={"error": "ton_aus", "hinweis": "ton.modus dieser Installation ist aus",
                                                     "quelle": cs.herkunft("ton.modus")})
    if not (Path(TON_PYTHON).exists() and _TON_SKRIPT.exists()):
        raise HTTPException(status_code=503, detail={"error": "ton_nicht_eingerichtet"})
    h = al.anfrage_hash(req.model_dump())
    alt = nj.lesen(rid)
    if alt:
        if alt.get("kind") != KIND_T:
            raise HTTPException(status_code=409, detail={"error": "request_id_gehoert_anderer_route", "request_id": rid})
        if alt.get("payload_hash") != h:
            raise HTTPException(status_code=409, detail={"error": "request_id_konflikt", "job_id": rid})
        if alt.get("state") != "failed":
            return JSONResponse(status_code=200, content={**_antwort(alt), "wiederholt": True})
    _a, abschrift = _abschrift_finden(req.abschrift_storage_id)
    if abschrift.get("abschrift_fp") != req.abschrift_fp:
        raise HTTPException(status_code=422, detail={"error": "abschrift_veraltet"})
    if req.ton == "original":
        ton_pfad = None
    else:
        d = nj.lesen(req.ton) if nj.request_id_ok(req.ton) else None
        r = (d or {}).get("result") or {}
        if not d or d.get("kind") != KIND_F or d.get("state") != "done" or not _fassung_pfad(req.ton).exists():
            raise HTTPException(status_code=422, detail={"error": "ton_unbekannt", "ton": req.ton})
        if r.get("abschrift_storage_id") != req.abschrift_storage_id:
            raise HTTPException(status_code=422, detail={"error": "fassung_andere_abschrift", "ton": req.ton})
        ton_pfad = _fassung_pfad(req.ton)
    try:
        gewonnen = nj.reservieren(rid, h, kind=KIND_T, extra={"aufrufer": wer[:64]}) or \
            nj.uebernehmen(rid, h, KIND_T, lambda a: a.get("state") == "failed" and a.get("payload_hash") == h)
    except nj.ClaimConflict:
        gewonnen = None
    if not gewonnen:
        d = nj.lesen(rid) or {"request_id": rid, "state": "running"}
        return JSONResponse(status_code=200, content={**_antwort(d), "wiederholt": True})
    url = req.quelle_url
    if not url:
        base = os.getenv("STORAGE_API_URL", "https://api-storage.arkturian.com").rstrip("/")
        url = f"{base}/storage/media/{int(abschrift['quelle']['storage_id'])}?variant=full"
    task = asyncio.create_task(_ton_lauf(rid, req, abschrift, ton_pfad, url))
    _LAEUFE.add(task)
    task.add_done_callback(_LAEUFE.discard)
    return {**_antwort(nj.lesen(rid) or gewonnen), "wiederholt": False}


@router.get("/audio/ton/{request_id}")
async def ton_status(request_id: str, request: Request,
                     authorization: Optional[str] = Header(None),
                     x_api_key: Optional[str] = Header(None, alias="X-API-KEY")):
    from ai.services import narrate_jobs as nj
    _aufrufer(request, authorization, x_api_key)
    d = nj.lesen(request_id) if nj.request_id_ok(request_id) else None
    if not d or d.get("kind") != KIND_T:
        raise HTTPException(status_code=404, detail={"error": "unbekannte_request_id", "request_id": request_id})
    return _antwort(d)
