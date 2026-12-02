"""Auftragsbuch fuer /ai/tts/narrate: request_id, dauerhafter Status,
payloadgebundene Idempotenz.

Story-Codex (13.09., unter Alex' Audio-Auftrag): ein Aufrufer, der in
seinen Timeout laeuft, hatte bisher keinen Anker auf das Ergebnis — der
Server sprach zu Ende und speicherte, der Client wusste es nicht und
sprach neu: doppelt bezahlt. Vertrag in Content #4976, p-b12b0d4d6062.

Regeln, die hier gelten:
- Eine Kennung ist an ihren Inhalt gebunden (sha256 der kanonischen
  Nutzlast). Dieselbe Kennung mit anderem Inhalt ist ein Fehler, keine
  Ueberschreibung.
- `done` wird ohne Anbieteraufruf wiederholt (`replayed`).
- `running` wird nie ein zweites Mal gesprochen (409) — ausser der
  Eintrag ist verwaist (`stale`, > 10 min ohne Abschluss), dann meldet
  der Status das ausdruecklich, und ein neuer POST darf sprechen.
- `failed` vor dem Sprechen (`pre_tts`) darf wiederholt werden; `failed`
  nach dem Sprechen (`tts`/`save`) nicht automatisch — Zeichen koennen
  verbraucht sein, das entscheidet ein Mensch (409).
- Je Host eigener Bestand (Datei), nicht foederationsweit.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

# Kein fuehrender Punkt: die Kennung ist ein Dateiname in jobs_dir, und
# ".." oder ".versteckt" haben dort nichts verloren. Kein Trennzeichen
# ist erlaubt, also keine Pfadtraversierung — der Name-Vergleich unten
# haelt das zusaetzlich fest.
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_:-][A-Za-z0-9_.:-]{7,127}$")
STALE_AFTER_S = 600
TTL_DAYS = 30
_PRE_TTS_STATUS = {402, 422, 429}


def jobs_dir() -> Path:
    return Path(os.getenv("NARRATE_JOBS_DIR", "/var/lib/api-ai/narrate_jobs"))


def request_id_ok(request_id: str) -> bool:
    if not REQUEST_ID_RE.match(request_id or ""):
        return False
    return Path(request_id).name == request_id and ".." not in request_id


def payload_hash(req: Any) -> str:
    """Kanonische Form dessen, was das ERGEBNIS bestimmt — einschliesslich
    `save_options` (Speicherung, Sichtbarkeit): dieselbe Kennung mit
    `is_public: false` bekaeme sonst beim Replay die oeffentliche Datei
    des ersten Aufrufs, ein falsches Ergebnis, das richtig aussieht
    (Story-Codex/Story, Review q-d98ba93140f0). Nur `request_id` und
    `respeak_stale` bleiben draussen: sie sind Steuerung, nicht Inhalt."""
    d = req.model_dump() if hasattr(req, "model_dump") else dict(req)
    kern = {k: d.get(k) for k in ("text", "character", "context", "config", "collection_id", "link_id", "save_options")}
    roh = json.dumps(kern, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(roh.encode("utf-8")).hexdigest()


def dict_hash(d: dict, ohne=("request_id",)) -> str:
    """Hash einer beliebigen Nutzlast (gensfx, genmusic_eleven) — alles
    zaehlt, was das Ergebnis bestimmt; nur die Steuerfelder bleiben draussen."""
    k = {a: b for a, b in dict(d).items() if a not in set(ohne)}
    roh = json.dumps(k, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(roh.encode("utf-8")).hexdigest()


def _pfad(request_id: str) -> Path:
    return jobs_dir() / f"{request_id}.json"


class ClaimConflict(Exception):
    """Ein anderer Prozess haelt gerade die Sperre auf diese Kennung."""


@contextlib.contextmanager
def sperre(request_id: str, wartezeit_s: float = 2.0):
    """Kurze, prozessuebergreifende Sperre je Kennung (Datei per os.link —
    atomar auf POSIX, auch ueber Prozesse). Nur fuer Pruefung + Uebergang
    gehalten, Millisekunden. Wer sie nicht bekommt, bekommt ClaimConflict
    -> 409, nie einen zweiten Anbieteraufruf (Story-Codex, Restpunkt 1)."""
    jobs_dir().mkdir(parents=True, exist_ok=True)
    lock = jobs_dir() / f"{request_id}.lock"
    tmp = jobs_dir() / f".{request_id}.{os.getpid()}.{time.time_ns()}.locktmp"
    tmp.write_text(str(os.getpid()))
    frist = time.time() + wartezeit_s
    try:
        while True:
            try:
                os.link(tmp, lock)
                break
            except FileExistsError:
                try:
                    if time.time() - lock.stat().st_mtime > 30:
                        lock.unlink(missing_ok=True)   # verwaiste Sperre (Prozess starb)
                        continue
                except FileNotFoundError:
                    continue
                if time.time() > frist:
                    raise ClaimConflict(request_id)
                time.sleep(0.02)
        try:
            yield
        finally:
            lock.unlink(missing_ok=True)
    finally:
        tmp.unlink(missing_ok=True)


def _atomar_neu(request_id: str, d: dict) -> bool:
    """Datei mit INHALT atomar anlegen: tmp schreiben, dann os.link auf den
    Zielnamen (scheitert mit EEXIST, wenn es ihn gibt). Ein Leser sieht
    nie eine leere Datei — das war die Luecke von O_EXCL + spaeterem
    write (Story-Codex, Restpunkt 1)."""
    tmp = jobs_dir() / f".{request_id}.{os.getpid()}.{time.time_ns()}.tmp"
    tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    try:
        os.link(tmp, _pfad(request_id))
        return True
    except FileExistsError:
        return False
    finally:
        tmp.unlink(missing_ok=True)


def lesen(request_id: str) -> Optional[dict]:
    p = _pfad(request_id)
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if d.get("state") == "running":
        try:
            alter = time.time() - datetime.fromisoformat(d["updated_at"]).timestamp()
        except Exception:
            alter = STALE_AFTER_S + 1
        d["stale"] = alter > STALE_AFTER_S
    return d


def schreiben(d: dict) -> None:
    jobs_dir().mkdir(parents=True, exist_ok=True)
    d["updated_at"] = datetime.now().isoformat()
    tmp = _pfad(d["request_id"]).with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    tmp.replace(_pfad(d["request_id"]))


def reservieren(request_id: str, hash_: str, kind: str = "narrate", extra: Optional[dict] = None) -> Optional[dict]:
    """Atomar: O_EXCL. Zwei gleichzeitige Aufrufe mit derselben Kennung —
    genau einer bekommt die Reservierung, der andere None und liest den
    Eintrag des Gewinners. `exists()+write()` liesse beide sprechen."""
    jobs_dir().mkdir(parents=True, exist_ok=True)
    d = {"request_id": request_id, "kind": kind, "state": "running", "payload_hash": hash_,
         "stage": "pre_tts", "created_at": datetime.now().isoformat(),
         "updated_at": datetime.now().isoformat()}
    if _privat():
        d["privat"] = True  # 6701/I21: nur Steuerfelder, keine Zusatzangaben
    elif extra:
        d.update(extra)
    with sperre(request_id):
        return d if _atomar_neu(request_id, d) else None


def uebernehmen(request_id: str, hash_: str, kind: str, erlaubt) -> Optional[dict]:
    """Wiederanspruch (nach failed/pre_tts, failed/prepare oder ausdruecklich
    nach stale) — atomar unter der Sperre: nur wenn der Eintrag noch im
    erwarteten Zustand ist, wird er auf running gesetzt. Zwei gleichzeitige
    Wiederansprueche: genau einer gewinnt, der andere bekommt None."""
    with sperre(request_id):
        alt = lesen(request_id) or {}
        if not erlaubt(alt):
            return None
        d = {"request_id": request_id, "kind": kind, "state": "running", "payload_hash": hash_,
             "stage": "pre_tts", "created_at": alt.get("created_at") or datetime.now().isoformat(),
             "attempts": int(alt.get("attempts", 0)) + 1}
        if _privat() or alt.get("privat"):
            d["privat"] = True
        schreiben(d)
        return d


def anlegen(request_id: str, hash_: str, kind: str = "narrate") -> dict:
    """Nur fuer Tests und Werkzeuge: ueberschreibt ohne Zustandspruefung.
    Im Antwortpfad `reservieren` (erster Anspruch) oder `uebernehmen`
    (Wiederanspruch) nehmen — beide sind atomar."""
    alt = lesen(request_id) or {}
    d = {"request_id": request_id, "kind": kind, "state": "running", "payload_hash": hash_,
         "stage": "pre_tts", "created_at": alt.get("created_at") or datetime.now().isoformat(),
         "attempts": int(alt.get("attempts", 0)) + 1}
    schreiben(d)
    return d


# Was die Stufen kosten koennen — damit "vor dem Sprechen" nicht als
# "kostenlos" gelesen wird (Story-Codex, Restpunkt 2).
STAGE_SEMANTICS = {
    "pre_tts": "vor jedem Modell- und Anbieteraufruf; Neuanlauf kostet nichts",
    "prepare": "dramaturgische Aufbereitung ueber /ai/chatgpt (codex-CLI, ChatGPT-Abo: keine gezaehlten Einheiten, Kontingent des Abos); Neuanlauf wiederholt diesen Aufruf, verbraucht keine ElevenLabs-Zeichen",
    "tts": "Anbieteraufruf laeuft; Zeichen koennen verbraucht sein -> kein automatischer Neuanlauf",
    "save": "Anbieteraufruf abgeschlossen, Speicherung lief; Zeichen verbraucht -> kein automatischer Neuanlauf",
    "done": "Ergebnis gespeichert",
}


def stufe(request_id: str, stage: str) -> None:
    d = lesen(request_id)
    if d:
        d["stage"] = stage
        schreiben(d)


def abschliessen(request_id: str, result: dict) -> None:
    d = lesen(request_id) or {"request_id": request_id}
    if d.get("privat") or _privat():
        # 6701/I21: Das Ergebnis eines privaten Kontos bleibt nicht auf dem Rechner.
        d.update({"state": "done", "stage": "done", "privat": True, "ergebnis": "nicht_aufbewahrt"})
        d.pop("result", None)
    else:
        d.update({"state": "done", "result": result, "stage": "done"})
    d.pop("stale", None)
    schreiben(d)


def wiederholung(alt: dict) -> dict:
    """Ergebnis fuer eine Wiederholung derselben Kennung. Ein privater Auftrag hat
    keins aufbewahrt: 410 privat_ohne_wiederholung."""
    if alt.get("privat") or "result" not in alt:
        from fastapi import HTTPException
        raise HTTPException(status_code=410, detail={
            "error": "privat_ohne_wiederholung", "request_id": alt.get("request_id"),
            "hint": "Ergebnisse privater Konten werden nicht aufbewahrt. Fuer einen neuen Lauf eine neue request_id waehlen."})
    out = dict(alt["result"])
    out["replayed"] = True
    return out


def _privat() -> bool:
    from ai.services import aufruf
    return bool(aufruf.privat().privat)


def scheitern(request_id: str, status_code: Optional[int], detail: Any) -> str:
    """Ordnet den Fehler einer Stufe zu. Vor dem Sprechen (Sperren, 422)
    ist ein erneuter Versuch harmlos; danach koennen Zeichen weg sein."""
    d = lesen(request_id) or {"request_id": request_id}
    stage = d.get("stage", "pre_tts")
    if stage == "tts" and status_code in _PRE_TTS_STATUS:
        # Sperren (402/429) und 422 kommen VOR dem Anbieteraufruf
        failed_stage = "pre_tts"
    else:
        failed_stage = stage if stage != "done" else "save"
    d.update({"state": "failed", "failed_stage": failed_stage,
              "error": {"status_code": status_code, "detail": detail if isinstance(detail, (dict, str)) else str(detail)}})
    d.pop("stale", None)
    schreiben(d)
    return failed_stage


_VOR_AUFRUF_STATUS = {402, 403, 422, 429}


def vorab(rid: Optional[str], kind: str, nutzlast: dict):
    """Idempotenz-Vorspann fuer Endpunkte ohne Stufenmarken (chatgpt,
    genimage): (replay_result | None). Wirft 409/410/422. Ein
    gescheiterter Aufruf darf nur neu, wenn der Fehler VOR dem Aufruf lag
    (Sperren, 4xx-Validierung); alles andere kann Kontingent oder Geld
    verbraucht haben -> 409, ein Mensch entscheidet mit neuer Kennung."""
    from fastapi import HTTPException
    if not rid:
        return None
    if not request_id_ok(rid):
        raise HTTPException(status_code=422, detail={"error": "invalid_request_id"})
    h = dict_hash(nutzlast)
    try:
        gewonnen = reservieren(rid, h, kind=kind)
    except ClaimConflict:
        gewonnen = None
    if gewonnen:
        return None
    alt = lesen(rid)
    if not alt:
        raise HTTPException(status_code=409, detail={"error": f"{kind}_in_progress", "request_id": rid, "claim": "conflict"},
                            headers={"Retry-After": "5"})
    if alt.get("kind") != kind:
        raise HTTPException(status_code=409, detail={"error": "request_id_belongs_to_other_endpoint", "request_id": rid, "kind": alt.get("kind")})
    if alt.get("tombstone"):
        raise HTTPException(status_code=410, detail={"error": "request_id_tombstoned", "request_id": rid})
    if alt.get("payload_hash") != h:
        raise HTTPException(status_code=409, detail={"error": "request_id_payload_mismatch", "request_id": rid})
    st = alt.get("state")
    if st == "done":
        return wiederholung(alt)
    if st == "running":
        raise HTTPException(status_code=409, detail={"error": f"{kind}_in_progress", "request_id": rid, "stale": bool(alt.get("stale"))},
                            headers={"Retry-After": "5"})
    if st == "failed" and alt.get("failed_stage") != "pre_tts":
        raise HTTPException(status_code=409, detail={"error": f"{kind}_failed_after_call", "request_id": rid,
                            "failed_stage": alt.get("failed_stage"), "error_detail": alt.get("error"),
                            "hint": "Der Fehler kam nach dem Aufruf; Kontingent oder Geld koennen verbraucht sein. Neue request_id waehlen, wenn bewusst neu gerechnet werden soll."})
    try:
        neu = uebernehmen(rid, h, kind, lambda a: a.get("state") == "failed" and a.get("failed_stage") == "pre_tts")
    except ClaimConflict:
        neu = None
    if not neu:
        raise HTTPException(status_code=409, detail={"error": f"{kind}_in_progress", "request_id": rid, "claim": "conflict"},
                            headers={"Retry-After": "5"})
    return None


def nachtrag_fehler(rid: Optional[str], status_code, detail) -> None:
    """Fehler ohne Stufenmarken: Sperren/Validierung (402/403/422/429)
    gelten als vor dem Aufruf, alles andere als danach."""
    if not rid:
        return
    d = lesen(rid) or {"request_id": rid}
    d["stage"] = "pre_tts" if status_code in _VOR_AUFRUF_STATUS else "tts"
    schreiben(d)
    scheitern(rid, status_code, detail)


def status_lesen(request_id: str, kind: str, ausgeschlossen=()) -> dict:
    from fastapi import HTTPException
    if request_id in ausgeschlossen or not request_id_ok(request_id):
        raise HTTPException(status_code=404, detail={"error": "unknown_request_id", "request_id": request_id})
    d = lesen(request_id)
    if not d or d.get("kind") != kind:
        raise HTTPException(status_code=404, detail={"error": "unknown_request_id", "request_id": request_id})
    return d


NEBENDATEIEN = ("alignment",)


def _nebendatei_pfad(request_id: str, name: str) -> Path:
    return jobs_dir() / f"{request_id}.{name}.json"


def nebendatei_schreiben(request_id: str, name: str, data: Any) -> None:
    """Grosse Rohdaten (Zeichen-Alignment) neben dem Auftrag, nicht in der
    Antwort. Sie sind der Stoff, aus dem eine Korrektur OHNE Neusprechen
    gemacht wird — Aufnahme 125030 (13.09.) hatte sie nicht mehr.
    6701/I21: Bei einem privaten Konto wird nichts abgelegt."""
    if _privat():
        return
    jobs_dir().mkdir(parents=True, exist_ok=True)
    ziel = _nebendatei_pfad(request_id, name)
    tmp = ziel.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(ziel)


def nebendatei_lesen(request_id: str, name: str) -> Optional[Any]:
    p = _nebendatei_pfad(request_id, name)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class KorrekturAbgelehnt(Exception):
    def __init__(self, status_code: int, detail: dict):
        super().__init__(detail.get("error"))
        self.status_code = status_code
        self.detail = detail


def korrigieren(request_id: str, result_neu: dict, aenderungen: list, quelle: str) -> dict:
    """Ersetzt das Ergebnis eines abgeschlossenen Auftrags durch eine
    Korrektur aus gespeicherten Daten — kein Anbieteraufruf. Das erste
    Original bleibt unter `result_original`; jede Korrektur traegt
    `corrected_from` (Nummer, Zeitpunkt, Hash des Vorgaengers, benannte
    Aenderungen, Quelle). Replay unter derselben Kennung liefert danach
    die Korrektur."""
    with sperre(request_id):
        d = lesen(request_id)
        if not d:
            raise KorrekturAbgelehnt(404, {"error": "unknown_request_id", "request_id": request_id})
        if d.get("tombstone"):
            raise KorrekturAbgelehnt(410, {"error": "request_id_tombstoned", "request_id": request_id})
        if d.get("state") != "done" or not isinstance(d.get("result"), dict):
            raise KorrekturAbgelehnt(409, {"error": "not_done", "request_id": request_id, "state": d.get("state")})
        alt = d["result"]
        vorher = (alt.get("corrected_from") or {}).get("correction_no", 0)
        herkunft = {
            "correction_no": vorher + 1,
            "at": datetime.now().isoformat(),
            "previous_result_sha256": dict_hash(alt, ohne=()),
            "changes": list(aenderungen),
            "source": quelle,
        }
        if "result_original" not in d:
            d["result_original"] = alt
        neu = dict(result_neu)
        neu["corrected_from"] = herkunft
        d["result"] = neu
        d["corrected_at"] = herkunft["at"]
        d.pop("stale", None)
        schreiben(d)
        return d


# 6701/I21 (ersetzt #4410): Was ein Grabstein behalten darf. Alles andere
# (Ergebnis, Fehlertexte, Radio-Felder `text`, `eintraege`, `semantik`) faellt.
STEUERFELDER = ("request_id", "kind", "state", "payload_hash", "stage", "created_at",
                "updated_at", "attempts", "failed_stage", "aufrufer", "privat")


def _json_oder_none(p: Path) -> Any:
    if p.suffix != ".json":
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _ist_auftrag(p: Path, d: Any) -> bool:
    return isinstance(d, dict) and d.get("request_id") == p.name[:-len(".json")] and "state" in d


def aufraeumen(jetzt: Optional[float] = None) -> int:
    """Nach TTL_DAYS bleibt vom Auftrag nur ein Grabstein aus STEUERFELDERN
    (`tombstone: true`). Eine freigegebene Kennung koennte eine alte
    Wiederholung neu bezahlen lassen (Review q-d98ba93140f0, Punkt 1).
    Nebendateien (Alignment, Abschrift, Aufnahme, Spitzenwerte, Vorschlaege)
    aelter als TTL_DAYS werden geloescht. Rueckgabe: Zahl neuer Grabsteine."""
    grenze = (time.time() if jetzt is None else jetzt) - TTL_DAYS * 86400
    n = 0
    try:
        dateien = list(jobs_dir().iterdir())
    except OSError:
        return 0
    for p in dateien:
        try:
            if not p.is_file() or p.stat().st_mtime >= grenze:
                continue
            d = _json_oder_none(p)
            if not _ist_auftrag(p, d):
                p.unlink(missing_ok=True)  # Nebendatei oder Reste: weg
                continue
            if d.get("tombstone") and set(d) <= set(STEUERFELDER) | {"tombstone", "tombstoned_at"}:
                continue
            import glob as _glob
            for q in jobs_dir().glob(_glob.escape(p.name[:-len(".json")]) + ".*"):
                if q != p and not _ist_auftrag(q, _json_oder_none(q)):
                    q.unlink(missing_ok=True)  # Nebendateien des Auftrags fallen mit
            grab = {k: d[k] for k in STEUERFELDER if k in d}
            grab["tombstone"] = True
            grab["tombstoned_at"] = d.get("tombstoned_at") or datetime.now().isoformat()
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(grab, ensure_ascii=False), encoding="utf-8")
            os.utime(tmp, (p.stat().st_atime, p.stat().st_mtime))
            tmp.replace(p)
            n += 1
        except OSError:
            continue
    return n
