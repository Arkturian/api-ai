"""Dienst-JWT-Weg fuer einzelne Routen (#3958, AuthAPI 25.11.2026).

Ein Dienst der Federation (auth-api `type=service`, z. B. `service:youtube-api`)
bekommt fuer genau benannte Routen ein eigenes Recht, statt den geteilten
`API_ACCESS_KEY` zu tragen:

    POST /ai/transcribe            -> `ai:transcribe`
    POST /ai/chatgpt               -> `ai:chatgpt`
    GET  /ai/chatgpt/{request_id}  -> `ai:chatgpt`
    POST /ai/audio/abschrift       -> `ai:transcribe` (Projekt 32, A2)
    POST /ai/realtime/token, /usage, /session/heartbeat, /session/end -> `ai:realtime` (#4257)
    POST /ai/tts/narrate (+/preview), GET /ai/tts/narrate/...        -> `ai:tts:narrate` (#4257)
    GET  /ai/audio/abschrift/...   -> `ai:transcribe`
    POST /ai/audio/fassung, GET /ai/audio/fassung/... -> `ai:transcribe` (A6)
    POST /ai/claude, POST /ai/gemini, POST /ai/kette -> `ai:text` (#4321, knowledge-api
                                   und project-api auf Instanzen, #4279)
    POST /ai/verarbeitung          -> `ai:verarbeitung` (#4279, project-api auf Instanzen)
    POST /ai/jev                   -> `ai:jev` (#4279)
    POST /ai/gemini/vision         -> `ai:vision` (#4321)
    /ai/dialog/* (start, status, cancel, tempchunk, clear_temp) -> `ai:dialog` (#4321)
    GET  /ai/wege/ausfuehrbar      -> `ai:wege:lesen` (#4571, cloud-api)
    POST /ai/genimage/flow         -> `ai:bild:flow` (#4912, service:beitragswerkstatt), je Bild gezaehlt

Zusatzrecht ohne eigene Route (#8482): `ai:ablage:story:film` neben `ai:tts:narrate`.
Damit bindet /ai/tts/narrate eine private Aufnahme beim Hochladen an `story:film`.

Regeln (fail-closed):
- Geprueft wird mit agentos_jwt (JWKS der auth-api, RS256, kid, Aussteller,
  Widerruf, Typ). Nur `type=service` ohne `aud` oder mit `aud=service:api-ai` (#5190)
  geht diesen Weg. Agenten- und
  Menschen-Tokens bleiben beim bisherigen Verhalten.
- Das Recht steht woertlich in `permissions` (auth-api `create_service_token`).
- Ein Dienst-JWT mit einem dieser Rechte ist auf seine Routen begrenzt: an jeder
  anderen /ai/-Route 403, auch wenn das Tor dort sonst offen waere.
- Ein Dienst-JWT ohne das Recht der Route: 403.
- Der Mandant des Tokens muss in DIENST_JWT_MANDANTEN stehen. Ohne Eintrag gilt der
  Mandant der Instanz (BETREIBER_MANDANT, sonst arkturian): ein Dienst der eigenen
  Instanz braucht keinen Rollout-Wert (#4321).
- Tagesgrenzen je Dienst (DIENST_TAGESGRENZEN, JSON): Audiominuten fuer
  transcribe, Anfragen fuer chatgpt. Gebucht wird vor dem Anbieteraufruf.
- `confirm_api_billing` bleibt unveraendert in den Routen.

Dienst-JWTs ohne eines dieser Rechte (tools-api, conversation-api an /ai/jev und
/ai/decisions) aendern nichts an ihrem Weg. Wer eines traegt (storage-api: ai:jev und
ai:decisions), braucht fuer jede Route das passende Recht (#4383).

Protokolliert werden sub, Route und Grund, nie das Token.
"""
from __future__ import annotations

import contextvars
import fcntl
import json
import logging
import os
import re
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import jwt
from fastapi import HTTPException

logger = logging.getLogger("api-ai.dienst_jwt")

RECHT_TRANSCRIBE = "ai:transcribe"
RECHT_CHATGPT = "ai:chatgpt"
RECHT_REALTIME = "ai:realtime"          # #4257 (service:tschepp-voice-token)
RECHT_NARRATE = "ai:tts:narrate"        # #4257 (service:tschepp-redaktion)
RECHT_TEXT = "ai:text"                  # #4321 (service:knowledge-api): /ai/claude, /ai/gemini
RECHT_VISION = "ai:vision"              # #4321: /ai/gemini/vision
RECHT_DIALOG = "ai:dialog"              # #4321: /ai/dialog/*
RECHT_VERARBEITUNG = "ai:verarbeitung"  # #4279 (service:project-api auf Instanzen)
RECHT_JEV = "ai:jev"                    # #4279
RECHT_DECISIONS = "ai:decisions"        # #4383 (service:storage-api, Missbrauchspruefung)
RECHT_WEGE = "ai:wege:lesen"            # #4571 (cloud-api, GET /api/dienstwege/optionen)
RECHT_BILD_FLOW = "ai:bild:flow"        # #4912 (service:beitragswerkstatt): Titelbilder ueber Flow
RECHT_TTS_SPRECHEN = "ai:tts:sprechen"  # #6929 (service:cloud-api): Vorlesen im Portal
# #8482 (AuthAPI 45603): Zusatzrecht, oeffnet keine Route. Der Bereich ist hier fest
# zugeordnet und wird NIE aus dem Namen des Rechts abgeleitet: Ein falsch eingetragenes
# `ai:ablage:<x>` koennte sonst in jeden Bereich binden. Neuer Bereich = neue Zeile hier
# und eine Einordnung bei AuthAPI.
RECHT_ABLAGE_STORY_FILM = "ai:ablage:story:film"
ABLAGE_BEREICHE = {RECHT_ABLAGE_STORY_FILM: "story:film"}
DIENST_RECHTE = frozenset({RECHT_TRANSCRIBE, RECHT_CHATGPT, RECHT_REALTIME, RECHT_NARRATE,
                           RECHT_TEXT, RECHT_VISION, RECHT_DIALOG, RECHT_VERARBEITUNG, RECHT_JEV,
                           RECHT_DECISIONS, RECHT_WEGE, RECHT_BILD_FLOW, RECHT_TTS_SPRECHEN})

# Statische Geschwister von /ai/chatgpt/{request_id}, die keine Kennung sind.
_CHATGPT_KEINE_KENNUNG = frozenset({"cost-status"})

VORGABE_GRENZEN = {"transcribe_minuten": 120, "chatgpt_anfragen": 200,
                   # #4257: Realtime je Dienst eigenes Budget (EUR/Tag, Parallel-Sitzungen),
                   # Vertonung in ElevenLabs-Zeichen je Tag.
                   "realtime_eur": 3.0, "realtime_parallel": 2, "narrate_zeichen": 3000,
                   # #4321: Text und Vision laufen über Abos (kein Geld), Dialog vertont.
                   "text_anfragen": 500, "vision_anfragen": 300, "dialog_starts": 50,
                   # #4279: project-api der Instanz (Konten der Instanz).
                   "verarbeitung_anfragen": 500, "jev_anfragen": 2000,
                   # #4912: Flow-Bilder je Tag (Abo, je Bild eine Captcha-Loesung).
                   "flow_bilder": 5}

_DIALOG_ROUTEN = {("POST", "/ai/dialog/start"), ("GET", "/ai/dialog/status"), ("POST", "/ai/dialog/cancel"),
                  ("GET", "/ai/dialog/tempchunk"), ("POST", "/ai/dialog/clear_temp")}
# Routen, die vor #4321 keinen Dienst-Weg hatten: Dienst-JWTs ohne jedes ai:-Recht
# laufen dort weiter über den bisherigen Weg (Schlüssel, Herkunft), statt 403.
_OHNE_AI_RECHT_UNVERAENDERT = frozenset({RECHT_TEXT, RECHT_VISION, RECHT_DIALOG, RECHT_VERARBEITUNG, RECHT_JEV,
                                         RECHT_DECISIONS, RECHT_BILD_FLOW})
# /ai/decisions hat keinen Zaehler hier: Grenze je Host und Kennung in decisions_service
# (DECISIONS_DAILY_MAX_USD / _REQUESTS), wie vor #4279.
# Je Recht: (Zähler, POST-Pfade, die zählen). Statusabfragen zählen nicht.
_ZAEHLER = {RECHT_CHATGPT: ("chatgpt_anfragen", None), RECHT_TEXT: ("text_anfragen", None),
            RECHT_VISION: ("vision_anfragen", None), RECHT_DIALOG: ("dialog_starts", {"/ai/dialog/start"}),
            RECHT_VERARBEITUNG: ("verarbeitung_anfragen", None), RECHT_JEV: ("jev_anfragen", None)}

_REALTIME_ROUTEN = ("/ai/realtime/token", "/ai/realtime/usage",
                    "/ai/realtime/session/heartbeat", "/ai/realtime/session/end")

#: Geprueftes Ergebnis des laufenden Aufrufs ({"sub", "recht"[, "ablage"]}), fuer die Routen.
AKTUELL: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar("dienst_jwt", default=None)


def recht_fuer(methode: str, pfad: str) -> Optional[str]:
    """Welches Recht braucht diese Route auf dem Dienst-Weg? None: keine Dienst-Route."""
    methode = (methode or "").upper()
    if methode == "POST" and pfad == "/ai/transcribe":
        return RECHT_TRANSCRIBE
    # Projekt 32 (A2): Abschrift langer Sendungen ist dieselbe bezahlte STT.
    if methode == "POST" and pfad == "/ai/audio/abschrift":
        return RECHT_TRANSCRIBE
    if methode == "GET" and pfad.startswith("/ai/audio/abschrift/"):
        return RECHT_TRANSCRIBE
    if methode == "POST" and pfad == "/ai/audio/vorschlaege":
        return RECHT_TRANSCRIBE
    if methode == "GET" and pfad.startswith("/ai/audio/vorschlaege/"):
        return RECHT_TRANSCRIBE
    # A6: Fassung (Entrauschen, Lautheit) gehört zur selben Radio-Schnitt-Kette.
    if methode == "POST" and pfad == "/ai/audio/fassung":
        return RECHT_TRANSCRIBE
    if methode == "GET" and pfad.startswith("/ai/audio/fassung/"):
        return RECHT_TRANSCRIBE
    if methode == "POST" and pfad == "/ai/audio/schnitt":
        return RECHT_TRANSCRIBE
    if methode == "POST" and pfad == "/ai/audio/ton":
        return RECHT_TRANSCRIBE
    if methode == "GET" and pfad.startswith("/ai/audio/ton/"):
        return RECHT_TRANSCRIBE
    if methode == "GET" and pfad.startswith("/ai/audio/schnitt/"):
        return RECHT_TRANSCRIBE
    if methode == "POST" and pfad in _REALTIME_ROUTEN:
        return RECHT_REALTIME
    if methode == "POST" and pfad == "/ai/tts/sprechen":
        return RECHT_TTS_SPRECHEN
    if methode == "POST" and pfad in ("/ai/tts/narrate", "/ai/tts/narrate/preview"):
        return RECHT_NARRATE
    if methode == "GET" and pfad.startswith("/ai/tts/narrate/"):
        return RECHT_NARRATE
    if methode == "POST" and pfad in ("/ai/claude", "/ai/gemini", "/ai/kette"):
        return RECHT_TEXT
    if methode == "POST" and pfad == "/ai/verarbeitung":
        return RECHT_VERARBEITUNG
    if methode == "POST" and pfad == "/ai/jev":
        return RECHT_JEV
    # #4383: Ein Token mit ai:jev ist seit #4279 auf seine Routen begrenzt. storage-api traegt
    # ai:jev und ai:decisions; ohne diese Zuordnung lief /ai/decisions auf 403.
    if methode == "POST" and pfad == "/ai/decisions":
        return RECHT_DECISIONS
    if methode == "GET" and pfad == "/ai/decisions/cost-status":
        return RECHT_DECISIONS
    if methode == "POST" and pfad == "/ai/gemini/vision":
        return RECHT_VISION
    if methode == "GET" and pfad == "/ai/wege/ausfuehrbar":
        return RECHT_WEGE
    if methode == "POST" and pfad == "/ai/genimage/flow":
        return RECHT_BILD_FLOW
    if (methode, pfad) in _DIALOG_ROUTEN:
        return RECHT_DIALOG
    if methode == "POST" and pfad == "/ai/chatgpt":
        return RECHT_CHATGPT
    if methode == "GET" and pfad.startswith("/ai/chatgpt/"):
        rest = pfad[len("/ai/chatgpt/"):]
        if rest and "/" not in rest and rest not in _CHATGPT_KEINE_KENNUNG:
            return RECHT_CHATGPT
    return None


def _bearer(authorization: Optional[str]) -> Optional[str]:
    if not isinstance(authorization, str) or not authorization.lower().startswith("bearer "):
        return None
    return authorization.split(" ", 1)[1].strip() or None


def _roh(token: str) -> dict:
    """Ungepruefte Claims, NUR um zu entscheiden, ob gepruft werden muss.
    Nie Grundlage eines Ja."""
    try:
        d = jwt.decode(token, options={"verify_signature": False})
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _rechte(claims: dict) -> frozenset:
    p = claims.get("permissions")
    if not isinstance(p, list):
        return frozenset()
    return frozenset(x for x in p if isinstance(x, str))


def _mandanten() -> frozenset:
    roh = os.getenv("DIENST_JWT_MANDANTEN") or os.getenv("BETREIBER_MANDANT") or "arkturian"
    return frozenset(t.strip() for t in roh.split(",") if t.strip())


def _abweisen(status: int, fehler: str, sub: str, pfad: str, **extra) -> HTTPException:
    logger.warning("DIENST-JWT %s sub=%s path=%s", fehler, sub[:64], pfad)
    return HTTPException(status_code=status, detail={"error": fehler, **extra})


def entscheiden(methode: str, pfad: str, authorization: Optional[str]) -> Optional[dict]:
    """None: dieser Weg ist nicht zustaendig (bisheriges Verhalten).
    dict {"sub", "recht"[, "ablage"]}: Dienst-JWT geprueft, Route freigegeben.
    HTTPException: 401/403/503."""
    if (methode or "").upper() == "OPTIONS" or not pfad.startswith("/ai/"):
        return None
    token = _bearer(authorization)
    if token is None:
        return None
    roh = _roh(token)
    if roh.get("type") != "service":
        return None      # Agenten-, Menschen- und andere Tokens: unveraendert
    soll = recht_fuer(methode, pfad)
    roh_rechte = _rechte(roh) & DIENST_RECHTE
    if soll is None:
        # #5144/#5147: Route ohne Dienst-Weg. Das JWT benennt hier nur den Aufrufer (Kostenbuch,
        # Middleware `_aufrufer_protokoll` prueft es selbst); ueber den Zugang entscheidet der
        # bisherige Weg (Schluessel). Vorher 403 `dienst_route_nicht_freigegeben`: Ein Dienst mit
        # ai:-Recht konnte sich an /ai/translate, /ai/openai usw. gar nicht ausweisen.
        return None
    if soll in _OHNE_AI_RECHT_UNVERAENDERT and not roh_rechte:
        return None      # #4321: Dienste ohne ai:-Recht rufen Text/Vision/Dialog wie bisher

    from ai.services import jwt_pruefung
    claims = jwt_pruefung.pruefen(authorization)     # 401 ungueltig, 503 nicht pruefbar
    if not claims or claims.get("type") != "service":
        raise _abweisen(401, "invalid_token", str(roh.get("sub") or "?"), pfad)
    sub = str(claims.get("sub") or "")
    rechte = _rechte(claims)
    if soll not in rechte:
        raise _abweisen(403, "dienst_recht_fehlt", sub, pfad, required=soll)
    if str(claims.get("tenant") or "") not in _mandanten():
        raise _abweisen(403, "dienst_mandant_nicht_freigegeben", sub, pfad)
    if not sub.startswith("service:"):
        raise _abweisen(403, "dienst_sub_ungueltig", sub, pfad)
    erg = {"sub": sub, "recht": soll}
    if soll == RECHT_NARRATE:
        bereiche = [bereich for recht, bereich in ABLAGE_BEREICHE.items() if recht in rechte]
        if len(bereiche) == 1:       # mehrdeutig heisst: keine Bindung
            erg["ablage"] = bereiche[0]
    return erg


def ablage_bereich() -> Optional[str]:
    """#8482: Storage-Bereich, an den die Aufnahme dieses Aufrufs gebunden wird. Kommt nur
    aus dem geprueften Dienst-JWT, nie aus der Anfrage. None: ohne Bindung ablegen."""
    return (AKTUELL.get() or {}).get("ablage")


# ---------------------------------------------------------------- Tagesgrenzen

def grenzen(sub: str) -> dict:
    """Grenzen je Dienst aus DIENST_TAGESGRENZEN (JSON), sonst VORGABE_GRENZEN.
    Kaputtes JSON gilt als nicht gesetzt (Vorgabe greift, nie unbegrenzt)."""
    g = dict(VORGABE_GRENZEN)
    try:
        tabelle = json.loads(os.getenv("DIENST_TAGESGRENZEN") or "{}")
    except ValueError:
        logger.error("DIENST_TAGESGRENZEN ist kein gueltiges JSON, Vorgabe gilt")
        return g
    eigen = tabelle.get(sub) if isinstance(tabelle, dict) else None
    if isinstance(eigen, dict):
        for k in g:
            v = eigen.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
                g[k] = v
    return g


def _name(sub: str) -> str:
    n = re.sub(r"[^a-z0-9-]+", "-", sub.lower()).strip("-")[:56]
    return f"dienst_{n or 'unbekannt'}"


def _verzeichnis() -> Path:
    return Path(os.getenv("VERBRAUCH_DIR") or "/var/lib/api-ai/verbrauch")


def _naechster_tag(jetzt: datetime) -> tuple:
    naechster = (jetzt.replace(tzinfo=None) + timedelta(days=1)).replace(hour=0, minute=0, second=0)
    bis = naechster.astimezone()
    return bis.isoformat(), max(1, int((bis - jetzt).total_seconds()))


def buchen(sub: str, feld: str, menge: float, grenze: float) -> dict:
    """Bucht `menge` auf den Tageszaehler des Dienstes, wenn die Grenze reicht.
    Sonst 429. Zaehler nicht nutzbar: 503 (nie ungezaehlt durch)."""
    jetzt = datetime.now().astimezone().replace(microsecond=0)
    name = _name(sub)
    verzeichnis = _verzeichnis()
    tmp = None
    try:
        verzeichnis.mkdir(parents=True, exist_ok=True)
        fd = os.open(verzeichnis / f".{name}.lock", os.O_RDWR | os.O_CREAT, 0o600)
        with os.fdopen(fd, "r+") as sperre:
            fcntl.flock(sperre, fcntl.LOCK_EX)
            pfad = verzeichnis / f"{name}_{jetzt.date().isoformat()}.json"
            try:
                stand = json.loads(pfad.read_text())
                if not isinstance(stand, dict):
                    raise ValueError("kein Objekt")
            except FileNotFoundError:
                stand = {}
            bisher = float(stand.get(feld) or 0)
            if bisher + menge > grenze:
                bis, sek = _naechster_tag(jetzt)
                logger.warning("DIENST-JWT tagesgrenze sub=%s feld=%s stand=%s menge=%s grenze=%s",
                               sub[:64], feld, bisher, menge, grenze)
                raise HTTPException(status_code=429, headers={"Retry-After": str(sek)}, detail={
                    "error": "dienst_tagesgrenze", "caller": sub, "feld": feld,
                    "stand": round(bisher, 2), "angefragt": round(menge, 2), "grenze": grenze,
                    "resets_at": bis})
            stand[feld] = round(bisher + menge, 3)
            wfd, tmp = tempfile.mkstemp(dir=verzeichnis, prefix=f".{name}.")   # 0600
            with os.fdopen(wfd, "w") as f:
                json.dump(stand, f)
            os.replace(tmp, pfad)
            tmp = None
            return stand
    except HTTPException:
        raise
    except (OSError, ValueError, TypeError, AttributeError) as e:
        logger.error("DIENST-JWT Zaehler %s nicht nutzbar (%s)", name, type(e).__name__)
        raise HTTPException(status_code=503, detail={"error": "dienst_zaehler_fehlt"})
    finally:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def vor_aufruf(erg: dict, methode: str, pfad: str) -> None:
    """Grenze je Anfrage (POST) fuer chatgpt, Text, Vision und Dialog-Start, vor dem Rumpf.
    Statusabfragen zaehlen nicht."""
    z = _ZAEHLER.get(erg.get("recht"))
    if not z or (methode or "").upper() != "POST" or (z[1] is not None and pfad not in z[1]):
        return
    buchen(erg["sub"], z[0], 1, grenzen(erg["sub"])[z[0]])


def narrate_buchen(zeichen: int) -> None:
    """#4257: aus /ai/tts/narrate, VOR dem Anbieter. Kein Dienst-Aufruf: nichts."""
    erg = AKTUELL.get()
    if not erg or erg.get("recht") != RECHT_NARRATE:
        return
    buchen(erg["sub"], "narrate_zeichen", max(0, int(zeichen)), grenzen(erg["sub"])["narrate_zeichen"])


def flow_bilder_buchen(anzahl: int) -> None:
    """#4912: aus /ai/genimage/flow, nach der Pruefung der Eingaben und VOR Flow.
    Gezaehlt werden Bilder, nicht Anfragen (count bis 4). Kein Dienst-Aufruf: nichts."""
    erg = AKTUELL.get()
    if not erg or erg.get("recht") != RECHT_BILD_FLOW:
        return
    buchen(erg["sub"], "flow_bilder", max(1, int(anzahl)), grenzen(erg["sub"])["flow_bilder"])


def transcribe_buchen(dauer_sekunden: Optional[float]) -> None:
    """Aus der transcribe-Route, nach dem Messen der Dauer und VOR dem Anbieter.
    Kein Dienst-Aufruf: nichts. Dauer unbekannt: 422 (ohne Dauer keine Grenze)."""
    erg = AKTUELL.get()
    if not erg or erg.get("recht") != RECHT_TRANSCRIBE:
        return
    if not isinstance(dauer_sekunden, (int, float)) or dauer_sekunden <= 0:
        raise HTTPException(status_code=422, detail={
            "error": "audio_dauer_unbekannt",
            "hint": "Die Dauer der Aufnahme liess sich nicht messen; ohne sie gilt keine Tagesgrenze."})
    minuten = float(dauer_sekunden) / 60.0
    buchen(erg["sub"], "transcribe_minuten", minuten, grenzen(erg["sub"])["transcribe_minuten"])
