#!/usr/bin/env python3
"""
Arkturian AI API
================

Production-ready AI/ML API for the Arkturian platform.

Features:
- Text AI: Claude, ChatGPT, Gemini
- Image AI: Generation, Upscaling, Depth Maps
- Audio AI: TTS, SFX, Music Generation
- Dialog System: Multi-character conversations with TTS

Author: Arkturian Team
"""

from dotenv import load_dotenv
try:
    load_dotenv()  # Load environment variables from .env file
except PermissionError:
    # #2937: als apiai ist die .env (0600 root) nicht lesbar; systemd laedt
    # sie ohnehin als EnvironmentFile (Drop-in env-file.conf).
    pass

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import hmac
import logging
import os
import re
from typing import Optional
from ai.provider_config import providers_status as _providers_status
from ai import auth_guard as _ag
from ai.services import auth_konfig, kern_tor, ki_wege

# Import routes
from ai.routes import text_ai_routes, image_ai_routes, audio_ai_routes, dialog_routes, video_ai_routes, narration_routes, image_generation_routes, translate_routes, internal_routes, dashboard_routes, music_ai_routes, realtime_routes, hunyuan3d_routes, kling_routes, flow_routes

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
from ai.services import privat_journal as _privat_journal  # noqa: E402  6701/I21
from ai.services import log_ohne_inhalt as _ohne_inhalt  # noqa: E402  #7223


def _journal_filter_installieren() -> None:
    """Filter an alle Handler der Wurzel und von uvicorn: beim Import und noch einmal beim Start, weil uvicorn
    seine Handler erst dann anlegt. 6701/I21: Zeilen privater Konten ohne Inhalt. #7223: Ausnahmen ohne Text,
    auch in der Zeile, die uvicorn nach einer 500 schreibt (ReviewCodex 35205)."""
    _privat_journal.installieren("uvicorn", "uvicorn.error")
    _ohne_inhalt.installieren("uvicorn", "uvicorn.error")


_journal_filter_installieren()
from ai.clients.storage_abruf import AnfrageAusProtokoll  # noqa: E402
logging.getLogger("httpx").addFilter(AnfrageAusProtokoll())

# Create FastAPI app
app = FastAPI(
    title="Arkturian AI API",
    version="1.0.0",
    description="AI/ML services for the Arkturian platform",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production: specify allowed origins
    # #2938: Zugang laeuft ueber Kopfzeilen (Bearer, X-API-KEY), nie ueber
    # Cookies. Mit "*" + credentials spiegelt Starlette jede Herkunft.
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------- #1184
# NUR MESSEN, NICHTS ABWEISEN.
#
# Befund vom 2026-08-17: Text- und Medien-Endpunkte sind ohne jede
# Anmeldung aus dem Internet erreichbar — `get_api_key()` ist ein
# Platzhalter, und der nginx davor prueft nichts.
#
# Einen Schluesselzwang einzuschalten braeche jeden bestehenden
# Aufrufer auf einen Schlag (guide-api, automation-api, knowledge-api,
# swfme, die MCP-Werkzeuge). Deshalb ZUERST die Frage beantworten, die
# die Entscheidung ueberhaupt erst treffbar macht: **Wer ruft heute
# ohne Schluessel?**
#
# Diese Middleware weist NICHTS ab und aendert KEINE Antwort. Sie
# schreibt eine Zeile, damit die Migration auf Zahlen steht statt auf
# Vermutungen. Der Zwang kommt spaeter und ist Alexanders Entscheidung.
# ---------------------------------------------------------------- #1184
# ZUGANGSSPERRE — Alexanders Entscheidung vom 2026-08-18.
#
# Statischer `X-API-KEY`. Wer ihn nicht traegt, kommt nicht durch.
# Legitime Traeger: die MCP-Server, KIs die Alexander den Schluessel
# direkt gibt, und das admin-Dashboard.
#
# ZWEI Dinge, die hier bewusst so sind:
#
# 1. **Ohne gesetzten Schluessel wird NICHT gesperrt.** Sonst waere der
#    Dienst in der Sekunde des Ausrollens tot — bevor irgendein
#    Aufrufer den Schluessel hat. Der Start warnt dann laut. Scharf
#    wird es, sobald `API_ACCESS_KEY` je Host gesetzt ist; das ist ein
#    Konfigurationsschritt, kein Deploy.
#
# 2. **Der GCP-Budget-Webhook ist ausgenommen.** Google kann keinen
#    Schluessel von uns tragen. Gemessen am 2026-08-18: 30 Aufrufe in
#    sieben Tagen, zuletzt 08:58 — er feuert, die Ausnahme ist NICHT
#    gegenstandslos. Wuerde er gesperrt, verstummten die
#    Kostenwarnungen, die es nur gibt, weil im Mai 209,56 EUR
#    unbemerkt abflossen.
_API_KEY_ENV = "API_ACCESS_KEY"
_KEY_HEADER = "x-api-key"
# Pfade, die per Bauart keinen Schluessel tragen koennen.
# Pfade ohne X-API-KEY-Zwang. Zwei sehr verschiedene Gruende:
#
# * Der GCP-Webhook KANN keinen Schluessel tragen (fremder Absender).
# * `/ai/realtime/token` hat eine STAERKERE eigene Pruefung — Nutzer-JWT
#   gegen den Aussteller plus Vollmacht. Ein zusaetzlicher statischer
#   Schluessel wuerde dort nichts sichern, sondern nur den Browser
#   aussperren: Der schickt zurecht keinen API-Schluessel, denn ein
#   Schluessel im Browser ist oeffentlich.
#
#   Gemessen auf Davids Kundeninstanz am 2026-08-19: Der Browser bekam
#   `401 api_key_required`, bevor mein JWT-Pfad ueberhaupt lief. Meine
#   Sperre von gestern haette den Realtime-Zugang jeder Instanz
#   erschlagen, sobald jemand `API_ACCESS_KEY` setzt — auch unseren,
#   beim Scharfschalten.
_OFFENE_PFADE = (
    "/ai/gemini/gcp-budget-webhook",
    "/ai/realtime/token",
)

# ---------------------------------------------------------------- #1755
# TOR NACH KOSTENKLASSE — der Schluessel wird nur dort verlangt, wo ein
# Aufruf echtes Geld kostet.
#
# Warum nicht auf allen /ai/-Pfaden: Die CLI-Pfade (/ai/claude,
# /ai/chatgpt, /ai/gemini, /ai/grok) laufen ueber Alexanders Abos und
# kosten je Aufruf nichts. Sie tragen die Last: am 01.09. gezaehlte 758
# anonyme Aufrufe je Woche. Ein Schluesselzwang dort haette beim
# Scharfschalten jeden dieser Aufrufer gebrochen — „wer abweist, wird
# zuletzt scharf". Die Bezahlpfade dagegen wurden in sieben Tagen
# (03.-10.09., beide Hosts) 15-mal gerufen, alle aus dem Haus, keiner
# von aussen. Dort kostet ein Zwang niemanden etwas und schuetzt drei
# Geldtoepfe.
#
# `confirm_api_billing` ersetzt das NICHT: das ist eine Selbsterklaerung
# des Aufrufers, keine Authentifizierung.
#
# Aufgenommen ist jeder Pfad, der einen bezahlten Anbieter erreicht —
# auch /ai/generate_speech und /ai/dialog/*, die im Befund von #1755
# nicht aufgezaehlt sind: sie erzeugen Sprache ueber OpenAI/ElevenLabs
# und sind damit Bezahlpfade wie die uebrigen. Ein Bezahlpfad, der in
# einer Liste der Bezahlpfade fehlt, ist der teurere Fehler. Folge:
# Alexanders Dialog-Bauer (admin.arkturian.com/dialog.php) muss den
# Kopf `X-API-KEY` mitschicken, bevor das Tor scharf geschaltet wird.
_BEZAHLPFADE = (
    "/ai/deepseek",
    "/ai/m3",
    "/ai/genimage",
    "/ai/genvideo",
    "/ai/gen3d",
    "/ai/transcribe",
    "/ai/tts",
    "/ai/genmusic",
    "/ai/genmusic_eleven",
    "/ai/gensfx",
    "/ai/music",
    "/ai/scene",
    "/ai/generate_speech",
    "/ai/dialog",
    # Jev (TypeSafe) — pro Token abgerechnet, 0,042 USD/1M Eingabe (#5083).
    "/ai/jev",
    # #2938 (Befund 59): weitere Anbieter- bzw. Lastpfade.
    "/ai/translate",     # OpenAI
    "/ai/upscale",       # Replicate
    "/ai/gendepth",      # Replicate
    "/ai/audio",         # ffmpeg + oeffentlicher Upload
    "/ai/decisions",     # OpenAI Decisions
    "/ai/realtime/token",
    "/ai/realtime/live",
    "/ai/openai",        # #3640: Platform-Schluessel der Instanz
    "/ai/verarbeitung",  # #4095: je nach Instanz Schluesselweg (openai)
    "/ai/subq",          # #5982/#6129: SubQ (Cloud-Security 8b068356); /v1/ prueft selbst
    "/ai/anbieter",      # #7228: DeepSeek/MiniMax/Z.ai fuer Agenten, prueft selbst (Agenten-JWT)
)


def _ist_bezahlpfad(pfad: str) -> bool:
    """Trifft der Pfad einen Anbieter, der pro Aufruf abrechnet?

    Verglichen wird auf Segmentgrenze, nicht als nackter Praefix: sonst
    faenge `/ai/m3` auch ein spaeteres `/ai/m3x`, und `/ai/music` auch
    `/ai/musicbox`.
    """
    for kandidat in _BEZAHLPFADE:
        if pfad == kandidat or pfad.startswith(kandidat + "/"):
            return True
    return False

if not os.getenv(_API_KEY_ENV):
    # Laut, nicht still: Eine Sperre, die mangels Konfiguration nicht
    # greift, ist genau die Art Luecke, die man fuer geschlossen haelt.
    logging.getLogger("api-ai.authwatch").warning(
        "%s ist NICHT gesetzt — die Zugangssperre (#1184/#1755) ist AUS, "
        "die Bezahlpfade (%s) sind offen erreichbar. Schluessel setzen, "
        "um sie scharf zu schalten.", _API_KEY_ENV, ", ".join(_BEZAHLPFADE),
    )


@app.middleware("http")
async def _aufrufer_protokoll(request, call_next):
    """Wer erzeugt welche Last? (Cloud, 30.10.2026: nach einer Woche sehen,
    wer /ai/claude & Co. ruft.) Je POST /ai/* eine Zeile JSONL in
    AUFRUFER_LOG_DIR/<datum>.jsonl: X-Agent-Name, sonst das geprueftes
    JWT-`sub`, sonst die IP. Nur Etikett, nie Recht; ein Fehler hier
    darf nie den Aufruf treffen."""
    import time as _time
    t0 = _time.monotonic()
    pfad = request.url.path
    if not (request.method == "POST" and pfad.startswith("/ai/")):
        return await call_next(request)
    caller, quelle, marke = "?", "ip", None
    dienst_aud = None     # #5190: Zielgruppe eines geprueften Dienst-JWT, "ohne" bis zum Ende der Uebergangszeit
    try:
        # #4127: Wer ruft, schon VOR dem Aufruf bestimmen -- das Kostenbuch bucht
        # jede Leistung mit Pfad und Aufrufer dieses Aufrufs (ai/services/kostenbuch.py).
        import asyncio as _asyncio
        from ai.services import kostenbuch as _kb
        k = request.headers
        # Ein vorgelegtes JWT wird immer geprueft: sein `tenant` ist die Herkunft
        # von Storage-Uploads in seinem Auftrag (#4132), auch neben X-Agent-Name.
        claims = None
        if k.get("authorization"):
            from ai.services import jwt_pruefung as _jp
            claims = await _asyncio.to_thread(_jp.claims_oder_none, k.get("authorization"))
        caller, quelle = (k.get("x-agent-name") or "").strip()[:64], "header"
        # #4321: Ein gepruefter Dienstausweis (type=service) ist die Identitaet,
        # nicht der frei waehlbare Kopf: Kostenbuch und Tagesgrenze buchen gleich.
        if claims and str(claims.get("type") or "") == "service" and str(claims.get("sub") or "").strip():
            caller, quelle = str(claims.get("sub")).strip()[:64], "jwt"
            dienst_aud = str(claims.get("aud") or "ohne")[:40]
        if not caller and claims:
            caller = str(claims.get("sub") or "").strip()[:64]
            quelle = "jwt"
        # #5144: Eine andere Instanz ueber /ai/extern (Schluessel schon geprueft, _extern_tor):
        # Aufrufer ist `extern:<kennung>/<X-Extern-Aufrufer>`, nicht der frei waehlbare Kopf.
        extern = getattr(request.state, "extern", None)
        if extern:
            caller, quelle = f"extern:{extern[0]}/{extern[2]}"[:64], "extern"
        if not caller:
            caller = (k.get("x-real-ip") or (k.get("x-forwarded-for") or "").split(",")[0].strip()
                      or (request.client.host if request.client else "?"))
            quelle = "ip"
        tenant = str((claims or {}).get("tenant") or "").strip() or None
        jwt_typ = str((claims or {}).get("type") or "").strip() or None
        # #5143: User-Agent fuer Aufrufer ohne Kennung; X-Dienst nur mit Dienst-JWT (6586/I5),
        # damit ein Dienst seine Teile trennt (cloud-api: sprechstile), ohne sich umzubenennen.
        dienst = ((k.get("x-dienst") or "").strip()[:40] or None) if jwt_typ == "service" else None
        kontext = {"pfad": pfad, "aufrufer": caller, "quelle": quelle, "tenant": tenant,
                   "jwt_typ": jwt_typ, "ua": (k.get("user-agent") or "")[:60], "dienst": dienst}
        # #7947: Agent ohne Mandant im Token, Besitzer beim Betreiber: nur die Buchung geht an den Betreiber.
        bm = _kb.besitzer_mandant(claims)
        if bm:
            kontext["besitzer_mandant"] = bm
        # #6929: Fuer wen ein Dienst die Leistung erbringt (cloud-api: der Mensch beim Vorlesen). Gilt nur, wenn
        # ein Dienst-JWT das Recht genau dieser Route traegt (request.state.dienst), und nur fuer das Kostenbuch:
        # kein Recht, kein Weg, keine Grenze. Ungueltig heisst unbekannt, nie abweisen.
        km = _kb.kosten_mandant(request.method, pfad, getattr(request.state, "dienst", None),
                                k.get("x-kosten-mandant"))
        if km is not _kb._FEHLT:
            kontext["kosten_mandant"] = km
        marke = _kb.KONTEXT.set(kontext)
    except Exception as e:
        logging.getLogger("api-ai.aufrufer").warning("Aufrufer vorab: %s", type(e).__name__)
    # 6701/I21: privates Konto? Eigener Schritt, der nie offen ausfaellt: aus_koepfen
    # wirft nicht und ergibt im Zweifel privat.
    from ai.services import aufruf as _af_p
    from ai.services import privat_auftrag as _pa
    _auftrag = await _pa.aus_koepfen(request.headers.get("authorization"),
                                     request.headers.get("x-auftrag-mensch"))
    if marke is None:
        marke = _af_p.KONTEXT.set({"pfad": pfad, "aufrufer": caller, "quelle": quelle, "privat": _auftrag})
    else:
        _af_p.KONTEXT.get()["privat"] = _auftrag
    try:
        # 6586/I5: Kunden-Mandanten nie ueber Abos oder Schluessel des Betreibers
        # (ai/services/mandant_wege.py, MANDANT_WEGE beobachten|an|aus).
        sperre = None
        if marke is not None:
            from ai.services import aufruf as _af
            from ai.services import mandant_wege as _mw
            sperre = await _mw.pruefen(pfad, _af.mandant(), _af.jwt_typ(),
                                       request.headers.get("x-auftrag-mensch"), caller)
        antwort = sperre if sperre is not None else await call_next(request)
    finally:
        if marke is not None:
            try:
                _kb.KONTEXT.reset(marke)
            except Exception:
                pass
    try:
        import json as _json
        from datetime import datetime as _dt
        from pathlib import Path as _P
        k = request.headers
        zeile = {"ts": _dt.now().astimezone().isoformat(timespec="seconds"), "pfad": pfad,
                 "caller": caller, "quelle": quelle, "ua": (k.get("user-agent") or "")[:60],
                 "weitergereicht": bool(k.get("x-api-ai-forwarded")),
                 "status": antwort.status_code, "ms": int((_time.monotonic() - t0) * 1000)}
        if dienst_aud:
            zeile["aud"] = dienst_aud
        d = _P(os.getenv("AUFRUFER_LOG_DIR") or "/var/lib/api-ai/aufrufer")
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"{_dt.now():%Y-%m-%d}.jsonl", "a") as f:
            f.write(_json.dumps(zeile, ensure_ascii=False) + "\n")
    except Exception as e:
        logging.getLogger("api-ai.aufrufer").warning("Aufrufer-Protokoll: %s", type(e).__name__)
    return antwort


@app.middleware("http")
async def _jev_jwt_pflicht(request, call_next):
    """Sicherheitsbefund Jev, 28.09.2026: /ai/jev war ohne Anmeldung
    oeffentlich nutzbar, weil das Schluesseltor (API_ACCESS_KEY, #1755) auf
    keinem Host scharf ist — jeder konnte den TypeSafe-Schluessel benutzen.
    Fuer /ai/jev gilt deshalb unabhaengig vom Tor: ein gegen die gepinnte
    auth-api-JWKS gepruefetes Agenten-JWT, sonst 401 VOR Validierung und
    Anbieteraufruf. Das MCP-Gateway reicht das JWT des Aufrufers durch."""
    pfad = request.url.path
    # /ai/decisions (OpenAI, 26.10.2026) hinter demselben Tor: derselbe
    # Grund — sonst waere der OpenAI-Schluessel oeffentlich nutzbar.
    if (pfad in ("/ai/jev", "/ai/decisions") or pfad.startswith(("/ai/jev/", "/ai/decisions/"))) \
            and request.method != "OPTIONS":
        import asyncio as _asyncio
        from ai.routes import jev_routes as _jev
        sub = await _asyncio.to_thread(_jev._jwt_sub_geprueft, request.headers.get("authorization"))
        if not sub:
            logging.getLogger("api-ai.authwatch").warning(
                "JEV GESPERRT path=%s client=%s ua=%s", pfad,
                (request.client.host if request.client else "?"),
                (request.headers.get("user-agent") or "?")[:60])
            return JSONResponse(status_code=401, content={"detail": {
                "error": "jwt_required",
                "hint": "/ai/jev verlangt ein Agenten-JWT der Federation (Authorization: Bearer ...)."}})
    return await call_next(request)


@app.middleware("http")
async def _kette_tor(request, call_next):
    """#3658: Ohne KI_KETTE ist /ai/kette aus (503), vor dem Lesen des Rumpfs und
    ohne CLI. Direkte /ai/gemini-Aufrufe zaehlen im Google-Zaehler mit, sperren aber
    nie (die Kette wechselt dadurch frueher auf ChatGPT)."""
    pfad = request.url.path
    if request.method != "OPTIONS" and (pfad == "/ai/kette" or pfad.startswith("/ai/kette/")):
        from ai.services import kette as _kette
        if not _kette.kette():
            return JSONResponse(status_code=503, content={"detail": {
                "error": "kette_aus", "hint": "Diese Instanz fuehrt keine Kette (KI_KETTE leer)."}})
    antwort = await call_next(request)
    if request.method == "POST" and pfad == "/ai/gemini" and antwort.status_code == 200:
        from ai.services import kette as _kette
        if "agy" in _kette.kette():
            ki_wege.tag_zaehlen(_kette.DECKEL["agy"][0])
    return antwort


@app.middleware("http")
async def _require_api_key(request, call_next):
    erwartet = (os.getenv(_API_KEY_ENV) or "").strip()
    pfad = request.url.path
    if not _ist_bezahlpfad(pfad) or pfad in _OFFENE_PFADE:
        return await call_next(request)
    # #3958: Ein geprueftes Dienst-JWT mit dem Recht dieser Route ersetzt den Schluessel.
    if getattr(request.state, "dienst", None):
        return await call_next(request)
    # #3640: Diese Routen pruefen selbst (betreiber_oder_instanz), auch ohne
    # gesetzten API_ACCESS_KEY. Hier wuerde nur der Betreiberschluessel scheitern.
    if pfad == "/ai/openai" or pfad.startswith("/ai/openai/"):
        return await call_next(request)
    # #6129: Der Durchreicher fuer codex-Agenten prueft selbst (Agenten-JWT oder Schluessel).
    if pfad.startswith("/ai/subq/v1/"):
        return await call_next(request)
    # #7228: Der Anbieter-Durchreicher prueft selbst (nur Agenten-JWT mit Recht je Anbieter).
    if pfad.startswith("/ai/anbieter/"):
        return await call_next(request)
    if not erwartet:
        # #3607: Unser Kern bleibt ohne Schluessel offen (nginx schuetzt, #1755).
        # Eine Kundeninstanz ohne Schluessel haette alle Bezahlpfade offen, also zu.
        if auth_konfig.zustand() == auth_konfig.VORGABE:
            return await call_next(request)
        logging.getLogger("api-ai.authwatch").error(
            "GESPERRT path=%s: Kundeninstanz ohne %s (#3607)", pfad, _API_KEY_ENV)
        return JSONResponse(status_code=503, content={"detail": {
            "error": "api_key_not_configured",
            "hint": "Diese Instanz braucht API_ACCESS_KEY fuer die Bezahlpfade.",
        }})
    geliefert = request.headers.get(_KEY_HEADER) or ""
    # `compare_digest` statt `==`: gleiche Laufzeit unabhaengig davon,
    # an welcher Stelle zwei Schluessel sich unterscheiden.
    if not (geliefert and hmac.compare_digest(geliefert, erwartet)):
        logging.getLogger("api-ai.authwatch").warning(
            "GESPERRT path=%s client=%s ua=%s (#1184 — %s)",
            pfad,
            (request.client.host if request.client else "?"),
            (request.headers.get("user-agent") or "?")[:60],
            "kein Schluessel" if not geliefert else "falscher Schluessel",
        )
        return JSONResponse(
            status_code=401,
            content={"detail": {
                "error": "api_key_required",
                "hint": ("Dieser Dienst verlangt den Kopf `X-API-KEY`. "
                         "Den Schluessel vergibt Alexander."),
            }},
        )
    return await call_next(request)


# #3607: Die Modellrouten starten eine CLI auf dem Abo der Instanz. Auf unserem
# Kern bleiben sie vorerst ohne Schluessel (#1755). Eine Kundeninstanz (eigene
# auth-api) verlangt ihn immer; fehlt er dort, bleiben die Routen zu.
_MODELLPFADE = ("/ai/chatgpt", "/ai/claude", "/ai/gemini", "/ai/grok", "/ai/kette")


def _modelltor_gilt(pfad: str) -> bool:
    if pfad in _OFFENE_PFADE:
        return False
    if not any(pfad == k or pfad.startswith(k + "/") for k in _MODELLPFADE):
        return False
    return auth_konfig.zustand() != auth_konfig.VORGABE


@app.middleware("http")
async def _modelltor(request, call_next):
    pfad = request.url.path
    if not _modelltor_gilt(pfad):
        return await call_next(request)
    if getattr(request.state, "dienst", None):   # #3958
        return await call_next(request)
    soll = (os.getenv(_API_KEY_ENV) or "").strip()
    if not soll:
        logging.getLogger("api-ai.authwatch").error(
            "GESPERRT path=%s: Kundeninstanz ohne %s (#3607)", pfad, _API_KEY_ENV)
        return JSONResponse(status_code=503, content={"detail": {
            "error": "api_key_not_configured",
            "hint": "Diese Instanz braucht API_ACCESS_KEY fuer die Modellrouten.",
        }})
    kopf = request.headers.get(_KEY_HEADER) or ""
    if not (kopf and hmac.compare_digest(kopf, soll)):
        logging.getLogger("api-ai.authwatch").warning(
            "GESPERRT path=%s client=%s (#3607 — %s)", pfad,
            (request.client.host if request.client else "?"),
            "kein Schluessel" if not kopf else "falscher Schluessel")
        return JSONResponse(status_code=401, content={"detail": {
            "error": "api_key_required",
            "hint": "Dieser Dienst verlangt den Kopf `X-API-KEY`.",
        }})
    return await call_next(request)


@app.middleware("http")
async def _openai_tor(request, call_next):
    """#3640: Der Schluessel wird VOR dem Lesen des Rumpfs geprueft. Die
    Route-Abhaengigkeit allein liefe erst nach dem JSON-Parser: Kaputtes JSON
    bekaeme ohne Schluessel 422 statt 401."""
    pfad = request.url.path
    if request.method != "OPTIONS" and (pfad == "/ai/openai" or pfad.startswith("/ai/openai/")):
        try:
            _ag.betreiber_oder_instanz(request.headers.get(_KEY_HEADER))
        except HTTPException as e:
            return JSONResponse(status_code=e.status_code, content={"detail": e.detail})
    return await call_next(request)


@app.middleware("http")
async def _extern_tor(request, call_next):
    """#3656: Der Schluessel einer anderen Instanz wird VOR dem Lesen des Rumpfs
    geprueft. Ohne Zugangsdatei ist der Weg aus (503), so auf allen Instanzen."""
    pfad = request.url.path
    if request.method != "OPTIONS" and (pfad == "/ai/extern" or pfad.startswith("/ai/extern/")):
        from ai.services import extern_zugang
        try:
            request.state.extern = extern_zugang.pruefen(request.headers.get(_KEY_HEADER),
                                                         request.headers.get("X-Extern-Aufrufer"))
        except HTTPException as e:
            return JSONResponse(status_code=e.status_code, content={"detail": e.detail})
    return await call_next(request)


# #1184: Nur Beobachtung. Misst, wen ein Tor auf dem Kern sperren wuerde, und
# sperrt selbst niemanden. Die Stimme hat ihren eigenen Grant-Weg.
_KERN_TOR_PFADE = _MODELLPFADE + _BEZAHLPFADE
_KERN_TOR_OFFEN = _OFFENE_PFADE + ("/ai/realtime/live",)


@app.middleware("http")
async def _kern_tor_beobachtung(request, call_next):
    kern_tor.beobachten(request, _KERN_TOR_PFADE, _KERN_TOR_OFFEN)
    return await call_next(request)


@app.middleware("http")
async def _log_auth_presence(request, call_next):
    try:
        pfad = request.url.path
        if pfad.startswith("/ai/") and request.method == "POST":
            hat_bearer = bool(request.headers.get("authorization"))
            hat_key = bool(request.headers.get("x-api-key"))
            if not (hat_bearer or hat_key):
                # Nur den anonymen Fall protokollieren — der belegte ist
                # der Normalfall und wuerde das Journal fluten.
                ua = (request.headers.get("user-agent") or "?")[:80]
                # Zusatzkopfzeilen NUR fuer den einen unidentifizierten
                # Aufrufer (#1184): `axios/1.13.5` ruft /ai/claude, und
                # weder sein Prozess noch sein Quelltext liess sich
                # zuordnen — die Kandidaten laufen als root, Cloud hat
                # meine Vermutung widerlegt. Vielleicht verraet ihn eine
                # eigene Kopfzeile.
                #
                # Maskiert wird nach dem Muster aus der Betriebsregel:
                # zwischen ':' und '@' (URL-Form) UND klassische
                # Zuweisungen. Diese Aufrufe sind per Definition
                # anmeldungsfrei, aber „anonym" heisst nicht „harmlos" —
                # ein Sitzungskennzeichen in einer Kopfzeile gehoert
                # nicht ungefiltert ins Journal.
                extra = ""
                if "axios" in ua:
                    import re as _re
                    teile = []
                    for k, v in request.headers.items():
                        if k.lower() in ("user-agent", "accept", "connection",
                                         "host", "content-length"):
                            continue
                        v = _re.sub(r":[^:@]*@", ":***@", str(v))
                        if _re.search(r"(key|token|secret|auth|cookie)", k, _re.I):
                            v = "***"
                        teile.append(f"{k}={v[:60]}")
                    extra = " kopfzeilen[" + " ".join(teile[:8]) + "]"
                logging.getLogger("api-ai.authwatch").warning(
                    "ANONYM path=%s client=%s ua=%s%s (#1184 — nicht abgewiesen)",
                    pfad,
                    (request.client.host if request.client else "?"),
                    ua, extra,
                )
    except Exception:
        # Eine Messung darf den Dienst nie stoeren.
        pass
    return await call_next(request)


@app.middleware("http")
async def _dienst_jwt(request, call_next):
    """#3958: Dienst-JWT (auth-api, type=service) mit woertlichem Recht je Route.
    Als letzte Middleware angelegt, laeuft also zuerst: vor Schluesseltor,
    Modelltor und Jev-Tor. Ein Dienst-JWT mit ai:-Rechten ist auf seine Routen
    begrenzt (sonst 403). Ohne Dienst-JWT: unveraendert."""
    import asyncio as _asyncio
    from ai.services import dienst_jwt as _dj
    try:
        erg = await _asyncio.to_thread(_dj.entscheiden, request.method, request.url.path,
                                       request.headers.get("authorization"))
        if erg:
            await _asyncio.to_thread(_dj.vor_aufruf, erg, request.method, request.url.path)
    except HTTPException as e:
        return JSONResponse(status_code=e.status_code, content={"detail": e.detail},
                            headers=getattr(e, "headers", None))
    if not erg:
        return await call_next(request)
    request.state.dienst = erg
    marke = _dj.AKTUELL.set(erg)
    try:
        return await call_next(request)
    finally:
        _dj.AKTUELL.reset(marke)


# Include routers
app.include_router(text_ai_routes.router, prefix="/ai", tags=["Text AI"])
app.include_router(image_ai_routes.router, prefix="/ai", tags=["Image AI"])
app.include_router(video_ai_routes.router, prefix="/ai", tags=["Video AI"])
app.include_router(audio_ai_routes.router, prefix="/ai", tags=["Audio AI"])
app.include_router(dialog_routes.router, prefix="/ai/dialog", tags=["Dialog System"])
app.include_router(image_generation_routes.router, prefix="/ai/scene", tags=["Scene Images"])
app.include_router(narration_routes.router, prefix="/ai", tags=["Narration TTS"])
from ai.routes import tts_sprechen_routes  # noqa: E402  (#4475)
app.include_router(tts_sprechen_routes.router, prefix="/ai", tags=["Vorlesen (#4475)"])
from ai.routes import jev_routes  # noqa: E402
app.include_router(jev_routes.router, prefix="/ai", tags=["Jev (TypeSafe)"])
from ai.routes import decisions_routes  # noqa: E402
app.include_router(decisions_routes.router, prefix="/ai", tags=["Decisions (OpenAI)"])
from ai.routes import verbrauch_routes  # noqa: E402
app.include_router(verbrauch_routes.router, prefix="/ai", tags=["Verbrauch"])
from ai.routes import mandanten_routes  # noqa: E402  #4135
app.include_router(mandanten_routes.router, prefix="/ai", tags=["Mandanten"])
from ai.routes import codex_konten_routes  # noqa: E402
app.include_router(codex_konten_routes.router, prefix="/ai", tags=["Codex-Konten"])
from ai.routes import kette_routes  # noqa: E402
app.include_router(kette_routes.router, prefix="/ai", tags=["Kette (#3658)"])
from ai.routes import verarbeitung_routes  # noqa: E402
app.include_router(verarbeitung_routes.router, prefix="/ai", tags=["Verarbeitung (#4095)"])
from ai.routes import wege_routes  # noqa: E402  (#4571)
app.include_router(wege_routes.router, prefix="/ai", tags=["Wege (#4571)"])
from ai.routes import claude_anmeldung_routes  # noqa: E402  (#4794)
from ai.routes import subq_routes  # noqa: E402  (#6129)
app.include_router(claude_anmeldung_routes.router, prefix="/ai", tags=["Claude-Anmeldung (#4794)"])
app.include_router(subq_routes.router, prefix="/ai", tags=["SubQ fuer Agenten (#6129)"])
from ai.routes import anbieter_routes  # noqa: E402  (#7228)
app.include_router(anbieter_routes.router, prefix="/ai", tags=["Fremde Modelle fuer Agenten (#7228)"])
from ai.routes import extern_routes  # noqa: E402
app.include_router(extern_routes.router, prefix="/ai", tags=["Extern (#3656)"])
from ai.routes import audio_mix_routes  # noqa: E402
app.include_router(audio_mix_routes.router, prefix="/ai", tags=["Audio Mix"])
from ai.routes import abschrift_routes  # noqa: E402  (Projekt 32, A2)
app.include_router(abschrift_routes.router, prefix="/ai", tags=["Abschrift Radio-Schnitt"])
app.include_router(music_ai_routes.router, prefix="/ai", tags=["Music AI"])
app.include_router(hunyuan3d_routes.router, prefix="/ai", tags=["Hunyuan 3D"])
app.include_router(kling_routes.router, prefix="/ai", tags=["Kling Video"])
app.include_router(flow_routes.router, prefix="/ai", tags=["Google Flow Video"])
app.include_router(translate_routes.router, prefix="/ai", tags=["Translation"])
app.include_router(realtime_routes.router, prefix="/ai", tags=["Realtime AI"])
app.include_router(internal_routes.router, prefix="/internal", tags=["Internal"])
app.include_router(dashboard_routes.router, prefix="/ai", tags=["Status Dashboard"])

# Static Realtime Test-HP — talk-to-the-model demo for OpenAI gpt-realtime
# and ElevenLabs Conv. AI. Served at /ai/realtime/test/.
_STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
if os.path.isdir(os.path.join(_STATIC_DIR, "realtime-test")):
    app.mount(
        "/ai/realtime/test",
        StaticFiles(directory=os.path.join(_STATIC_DIR, "realtime-test"), html=True),
        name="realtime-test",
    )

# Health check
_CLI_STATUS_TTL_S = 300.0
_cli_status_cache: dict = {}


def _cli_status(name: str = "codex") -> dict:
    """Ist das CLI, an dem ein ganzer Pfad haengt, aufrufbar — mit dem
    Environment DIESES Prozesses (PATH der Unit, CODEX_HOME)?

    Anlass 2026-09-04 (Automation/Guardian): auf arkturian zog der
    naechtliche Updater codex 0.153.2 ohne Plattformpaket, `codex
    --version` warf, jeder /ai/chatgpt-Aufruf endete mit 500 — und /health
    sagte weiter „healthy“, der Katalog „einsatzbereit“. Ein Health-Check,
    der das CLI nicht anfasst, prueft nur den Python-Prozess. 5 min
    Cache, damit Monitore den Dienst nicht mit npm-Starts fluten."""
    import subprocess
    import time as _t
    now = _t.monotonic()
    c = _cli_status_cache.get(name)
    if c and now - c["at"] < _CLI_STATUS_TTL_S:
        if "auth" in c["status"]:
            # #6822: Nur der CLI-Start ist teuer. Die Anmeldung kann sich jederzeit aendern.
            return {**c["status"], "auth": _codex_auth_status()}
        return c["status"]
    env = os.environ.copy()
    env["NO_COLOR"] = "1"
    try:
        cmd = [name, "--version"]
        if name == "codex":
            # Als alex, wenn so konfiguriert — sonst legt schon der
            # Gesundheitscheck root-eigene tmp/arg0-Pfade in Alex' Home an.
            from ai.routes.text_ai_routes import codex_als_benutzer
            cmd = codex_als_benutzer(cmd, env)
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=10, env=env)
        out = (r.stdout or "").strip()
        err = (r.stderr or "").strip()
        ok = r.returncode == 0 and bool(out)
        status = {"ok": ok, "version": out.split()[-1] if ok else None,
                  "error": None if ok else (err or out or f"exit {r.returncode}")[-300:]}
        if name == "codex":
            status["auth"] = _codex_auth_status()
    except FileNotFoundError:
        status = {"ok": False, "version": None, "error": f"{name}: not found on PATH"}
    except Exception as exc:
        status = {"ok": False, "version": None, "error": f"{type(exc).__name__}: {exc}"[:300]}
    status["checked_at"] = _t.strftime("%Y-%m-%dT%H:%M:%S%z")
    _cli_status_cache[name] = {"at": now, "status": status}
    return status


def _codex_auth_erwartet() -> dict:
    """Soll codex hier angemeldet sein? `CODEX_AUTH_EXPECTED=false` heisst: Die Instanz laeuft bewusst
    ohne Anmeldung, `ok: false` ist dort kein Befund. Gilt mit und ohne Kontowahl (#7615)."""
    if os.getenv("CODEX_AUTH_EXPECTED", "true").strip().lower() not in ("0", "false", "no", "nein"):
        return {"expected": True}
    return {"expected": False,
            "note": "codex auf dieser Instanz bewusst ohne Anmeldung, kein Konsument (CODEX_AUTH_EXPECTED)"}


def _codex_auth_status() -> dict:
    """Anmeldezustand des codex-CLI — nur Metadaten aus auth.json, nie ein
    Token. Anlass pdrei 09.09. (Automation): Binary ok, /health gruen, aber
    die Anmeldung seit 14.07. nicht erneuert -> jeder Aufruf 502 "access
    token could not be refreshed". Aufloesung wie der CLI-Lauf: CODEX_HOME,
    sonst <CLI_HOME oder pw_dir>/.codex."""
    import base64
    import json as _json
    import pwd as _pwd
    import time as _t
    try:
        from ai.services import cli_dienst
        if cli_dienst.konto_modus():
            # #3165: eigene Anmeldungen je Konto, nur apiai-codex liest sie. Den
            # Stand liefert die Messung der Kontowahl (account/read).
            from ai.services import codex_konten
            u = codex_konten.uebersicht()
            aktiv = next((k for k in u["konten"] if k["name"] == u["aktiv"]), {})
            st = aktiv.get("state") or "unbekannt"
            return {**_codex_auth_erwartet(), "konto_modus": True, "aktiv": u["aktiv"],
                    "ok": True if st == "ok" else (None if st in ("unbekannt", "probe_error") else False),
                    "reason": None if st == "ok" else st,
                    "refresh_abgelehnt_seit": aktiv.get("refresh_abgelehnt_seit"),
                    "konten": {k["name"]: k["state"] for k in u["konten"]}}
        cli_home = os.getenv("CLI_HOME") or _pwd.getpwuid(os.getuid()).pw_dir
        home = os.getenv("CODEX_HOME") or os.path.join(cli_home, ".codex")
        path = os.path.join(home, "auth.json")
        # Instanz-Entscheid (Automation, 09.09.): auf pdrei nutzt niemand den
        # codex-Pfad (1 Aufruf in 30 Tagen, der war die Sonde) — dort ist
        # "keine Anmeldung" der beschlossene Zustand, kein Befund. Ein Waechter
        # liest `expected: false` und schweigt, statt taeglich dasselbe zu melden.
        base = _codex_auth_erwartet()
        # os.path.exists sagt bei fehlendem Leserecht still False. Als apiai
        # (#2937) ist /home/alex 0700: das ist "nicht lesbar", nicht "fehlt",
        # sonst meldet /health eine fehlende Anmeldung, die da ist.
        try:
            os.stat(path)
        except FileNotFoundError:
            return {**base, "ok": False, "reason": "absent", "path": path}
        except PermissionError:
            return {**base, "ok": None, "reason": "not_readable_by_service", "path": path,
                    "note": "Dienst laeuft ohne Leserecht auf die codex-Anmeldung (#2937); "
                            "ob codex angemeldet ist, zeigt der Aufruf selbst."}
        d = _json.load(open(path, "r", encoding="utf-8"))
        tokens = d.get("tokens") or {}
        exp = None
        tok = tokens.get("access_token") if isinstance(tokens, dict) else None
        if tok and tok.count(".") >= 2:
            pl = tok.split(".")[1]
            pl += "=" * (-len(pl) % 4)
            exp = (_json.loads(base64.urlsafe_b64decode(pl)) or {}).get("exp")
        now = _t.time()
        mtime = os.path.getmtime(path)
        out = {
            "auth_mode": d.get("auth_mode"),
            "last_refresh": d.get("last_refresh"),
            "access_token_expires_at": _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime(exp)) if exp else None,
            "age_days": round((now - mtime) / 86400, 1),
            "has_refresh_token": bool(isinstance(tokens, dict) and tokens.get("refresh_token")),
        }
        out.update(base)
        if d.get("auth_mode") == "apikey" or (not tokens and d.get("OPENAI_API_KEY")):
            out["ok"] = True
        elif exp is None:
            out["ok"] = False
            out["reason"] = "unreadable"
            out["hint"] = "kein lesbarer Access-Token in auth.json"
        elif exp > now:
            out["ok"] = True
        else:
            out["ok"] = False
            out["reason"] = "expired"
            out["hint"] = ("Access-Token abgelaufen; Erneuerung beim naechsten Aufruf nur, wenn "
                           "der Refresh-Token noch gilt — sonst 502. Fix: `codex login` als Dienstbenutzer.")
            from ai.services import ki_wege
            seit = ki_wege.refresh_abgelehnt("codex", out["access_token_expires_at"])
            if seit:
                out["reason"] = "refresh_abgelehnt"
                out["refresh_abgelehnt_seit"] = seit
                out["hint"] = "Anbieter lehnt den Refresh-Token ab. Fix: `codex login` als Dienstbenutzer."
        return out
    except Exception as exc:
        return {"ok": False, "reason": "unreadable", "hint": f"{type(exc).__name__}: {exc}"[:200]}


def _realtime_faehigkeiten() -> list:
    """Welche Realtime-Werkzeuge diese Instanz kennt.

    Warum das hier steht (OnealServ-Codex, 2026-08-27): `/health`
    meldete keinen nachpruefbaren Stand, und die Frage „laeuft dort
    schon der neue Code" liess sich von aussen nicht beantworten.

    Ein Commit-Hash waere die naheliegende Antwort und die schlechtere:
    Der Deploy packt ein tar aus, das mitgelieferte `.git` bleibt auf
    einem alten Stand stehen — genau daran habe ich am 2026-08-26 eine
    Stunde verloren. Was man wirklich wissen will, ist nicht „welcher
    Commit", sondern „kann diese Instanz X". Also antworte ich darauf.

    Faellt der Import aus, bleibt die Liste leer statt den Health-Check
    mitzureissen: Ein Gesundheitsbericht, der selbst krank werden
    kann, ist keiner.
    """
    try:
        from ai.routes.realtime_routes import READ_TOOL_NAMES
        return sorted(READ_TOOL_NAMES)
    except Exception:
        return []


def _transkription_zustand() -> dict:
    """Wie _realtime_faehigkeiten: faellt die Pruefung aus, meldet /health
    "nicht faehig" mit Grund, statt selbst zu scheitern oder "faehig" zu raten."""
    try:
        from ai.services import transkription_bereit
        return transkription_bereit.zustand()
    except Exception as exc:
        logger.warning(f"transcribe-Zustand nicht pruefbar: {exc}")
        return {"faehig": False, "grund": "nicht_pruefbar", "fehlt": []}


def _tts_zustand() -> dict:
    try:
        from ai.services import tts_sprechen
        return tts_sprechen.zustand()
    except Exception as exc:
        logger.warning(f"tts-Zustand nicht pruefbar: {exc}")
        return {"faehig": False, "grund": "nicht_pruefbar"}


def _pdf_zustand() -> dict:
    try:
        from ai.services import pdf_seiten
        return pdf_seiten.zustand()
    except Exception as exc:
        logger.warning(f"pdf-Zustand nicht pruefbar: {exc}")
        return {"faehig": False, "grund": "nicht_pruefbar"}


def _laufender_commit(datei: str) -> Optional[str]:
    """Commit aus BUILD_COMMIT neben main.py (schreibt deploy/install.sh, #5498); sonst None.

    agentos-deploy und install.sh pruefen ihn nach jedem Neustart. Nur ein voller Hash zaehlt, alles andere ist None.
    """
    try:
        with open(datei, encoding="ascii") as f:
            c = f.read().strip()
    except (OSError, UnicodeDecodeError):
        return None
    return c if re.fullmatch(r"[0-9a-f]{40}", c) else None


_COMMIT = _laufender_commit(os.path.join(os.path.dirname(os.path.abspath(__file__)), "BUILD_COMMIT"))


@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "arkturian-ai-api",
        "version": "1.0.0",
        "commit": _COMMIT,
        "realtime_tools": _realtime_faehigkeiten(),
        # Der codex-Pfad (Kleinhirn, Prosa, Sol/Luna) haengt an einem
        # Node-CLI; ein gebrochenes CLI ist ein gebrochener Dienst.
        "clis": {"codex": _cli_status("codex")},
        # Welche Provider DIESE Instanz konfiguriert hat — read-only, ohne
        # Geheimnisse, ohne Erzeugung (Kundeninstanzen ohne unsere Toepfe).
        "providers": _providers_status(),
        # #3604: vorgabe | eigen | unvollstaendig, ohne Werte.
        "realtime_auth": auth_konfig.zustand(),
        # #4127: Menuepunkt im Portal nur, wo es den Pfad gibt (CloudV2).
        "faehigkeiten": ["kosten"],
        # #4468: ohne ffprobe/ffmpeg kein Diktat; die cloud-api blendet
        # danach das Mikrofon aus.
        "transcribe": _transkription_zustand(),
        # #4580: PDF-Seiten fuer den Bildweg von /ai/gemini (pdftoppm).
        "pdf": _pdf_zustand(),
        # #4475: Vorlesen ohne Ablage (/ai/tts/sprechen); die cloud-api bietet
        # danach die Stimme an.
        "tts": _tts_zustand(),
    }

@app.get("/ai/wege", dependencies=[Depends(_ag.betreiber_oder_instanz)])
def ki_wege_endpoint():
    """#3639: Zustand je Modellweg fuer die Pipeline, ohne Modellaufruf.
    Bewusst nicht in /health: das zeigt sonst, welche Abos ein Kunde hat."""
    return ki_wege.wege(_cli_status)


@app.get("/")
def root():
    """Root endpoint with API info"""
    return {
        "service": "Arkturian AI API",
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "text_ai": [
                "POST /ai/claude",
                "POST /ai/chatgpt",
                "POST /ai/gemini",
                "POST /ai/gemini/vision"
            ],
            "image_ai": [
                "POST /ai/genimage (Higgsfield default)",
                "GET /ai/genimage/models",
                "POST /ai/upscale",
                "POST /ai/gendepth"
            ],
            "video_ai": [
                "POST /ai/genvideo (Image-to-Video)",
                "GET /ai/genvideo/status/{request_id}",
                "POST /ai/genvideo/cancel/{request_id}",
                "GET /ai/genvideo/models"
            ],
            "translation": [
                "POST /ai/translate",
                "POST /ai/translate/batch",
                "GET /ai/translate/languages"
            ],
            "audio_ai": [
                "POST /ai/generate_speech",
                "POST /ai/gensfx",
                "POST /ai/genmusic",
                "POST /ai/genmusic_eleven",
                "POST /ai/transcribe"
            ],
            "dialog": [
                "POST /ai/dialog/start",
                "GET /ai/dialog/status",
                "POST /ai/dialog/cancel"
            ]
        }
    }

# Exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler"""
    # #7223: Text einer Ausnahme kann Gespraechsdaten tragen
    logger.error("Unhandled exception: %s\n%s", _ohne_inhalt.ausnahme(exc), _ohne_inhalt.stapel(exc))
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc) if app.debug else "An error occurred"
        }
    )

# Startup/Shutdown events
@app.on_event("startup")
async def startup_event():
    """Startup tasks"""
    logger.info("🚀 Arkturian AI API starting up...")
    auth_konfig.unvollstaendig()  # #3604: meldet eine halbe Konfiguration beim Start
    # #3165: eigene codex-Konten messen und ggf. wechseln (nur im Kontomodus)
    from ai.services import cli_dienst
    if cli_dienst.konto_modus():
        import asyncio as _asyncio
        _asyncio.get_event_loop().create_task(codex_konten_routes.mess_schleife())
        logger.info("codex-konten: Messschleife gestartet")
    # 6701/I21, #7223: Journal-Filter auch an Handlern, die uvicorn erst beim Start anlegt
    _journal_filter_installieren()
    # 6701/I21 (ersetzt #4410): alte Auftragsdateien und Bildkopien im Takt aufraeumen
    if (os.getenv("AUFRAEUMEN_TAKT") or "an").strip().lower() != "aus":
        import asyncio as _asyncio
        from ai.services import aufraeum_takt
        _asyncio.get_event_loop().create_task(aufraeum_takt.schleife())
        logger.info("aufraeumen: Takt gestartet (alle 24 h)")
    logger.info("✅ All AI services initialized")

@app.on_event("shutdown")
async def shutdown_event():
    """Shutdown tasks"""
    logger.info("👋 Arkturian AI API shutting down...")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8003,  # Different port from artrack(8001) and storage(8002)
        reload=True,
        log_level="info"
    )
