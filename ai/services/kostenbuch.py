"""#4127: Kostenbuch je Aufruf und Bericht fuer GET /ai/kosten.

Alex, 26.11.2026: „Ich brauche volle Kostentransparenz“ — TTS, STT, zustandslos,
Prompt Agent, Conversation-Tracking, getrennt nach Geld und Abo, auf Abruf.

Bis hierher gab es nur Monatszaehler je Anbieter (ohne Aufrufer) und das
Aufruferprotokoll (ohne Kosten). Das Kostenbuch verbindet beides: An jeder
Stelle, an der ein Zaehler bucht, kommt eine Zeile dazu, mit Pfad und Aufrufer
des laufenden Aufrufs (Kontext aus der Middleware `_aufrufer_protokoll`).

Datei: KOSTENBUCH_DIR (Vorgabe /var/lib/api-ai/kostenbuch)/<JJJJ-MM-TT>.jsonl,
Tag in Wiener Zeit. Eine Zeile:

    {"ts", "pfad", "aufrufer", "quelle", "anbieter", "art": "geld|abo|guthaben",
     "modell", "anzahl", "tokens_ein", "tokens_aus", "zeichen", "minuten",
     "credits", "usd", "gegenwert_usd", "genauigkeit"}

`usd` ist echtes Geld. Bei Abo-Wegen steht der API-Gegenwert, den die Zaehler
schon immer rechnen, nur in `gegenwert_usd`: er wird nie bezahlt.

Ein Fehler beim Buchen darf nie den Aufruf treffen (die Leistung ist erbracht).
"""
from __future__ import annotations

import fcntl
import json
import logging
import os
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional
from zoneinfo import ZoneInfo

logger = logging.getLogger("api-ai.kostenbuch")

WIEN = ZoneInfo("Europe/Vienna")
EUR_USD = 1.05          # wie die Zaehler (EUR_USD_RATE)
ARTEN = ("geld", "abo", "guthaben", "kunde_geld")   # kunde_geld: Schluessel des Kunden (#4135), nie in der Summe
GENAUIGKEITEN = ("gezaehlt", "geschaetzt")
GRUPPEN = ("weg", "aufrufer", "anbieter", "tag", "aufrufer_modell", "mandant")
TAKTE = ("tag", "stunde")
_SCHREIB_PUFFER_S = 2
MAX_TAGE = 400

# Pfad und Aufrufer des laufenden Aufrufs; gesetzt von main._aufrufer_protokoll.
from ai.services.aufruf import KONTEXT, _MANDANT_RE  # noqa: E402  (gemeinsam mit #4132)

#: Vorgabe fuer `mandant` beim Buchen: der gepruefte Mandant des laufenden Aufrufs. None heisst dagegen unbekannt.
AUS_KONTEXT = object()


def verzeichnis() -> Path:
    return Path(os.getenv("KOSTENBUCH_DIR") or "/var/lib/api-ai/kostenbuch")


def aufruferverzeichnis() -> Path:
    return Path(os.getenv("AUFRUFER_LOG_DIR") or "/var/lib/api-ai/aufrufer")


def _zahl(x, ganz: bool = False):
    try:
        v = float(x or 0)
    except (TypeError, ValueError):
        return 0
    if v != v or v < 0:
        return 0
    return int(v) if ganz else round(v, 8)


def buchen(*, anbieter: str, art: str, modell: Optional[str] = None, anzahl: int = 1,
           tokens_ein: int = 0, tokens_aus: int = 0, zeichen: int = 0, minuten: float = 0.0,
           credits: float = 0.0, usd: float = 0.0, gegenwert_usd: float = 0.0,
           genauigkeit: str = "gezaehlt", aufrufer: Optional[str] = None,
           pfad: Optional[str] = None, jetzt: Optional[datetime] = None,
           ergebnis: Optional[str] = None, vorab: bool = False, konto: Optional[str] = None,
           mandant=AUS_KONTEXT) -> None:
    """Eine Zeile ins Kostenbuch. Aufrufer und Pfad kommen aus dem Kontext des
    laufenden Aufrufs, sofern nicht ausdruecklich genannt.

    #5143: `ergebnis` (ok | kontingent | fehler | ... ; fehlt = ok), `vorab` (abgewiesen ohne
    Anbieteraufruf) und `konto` nur, wenn genannt. Ohne Kennung (quelle=ip) steht
    `aufrufer=unbekannt` mit `adresse` und `ua`; `dienst` aus X-Dienst nur mit Dienst-JWT.
    #6925: `mandant` nennt nur, wer spaeter bucht als er leistet, mit dem Wert aus der Auftragsakte. Fehlt er dort,
    bleibt die Zeile ohne Mandant: Der laufende Aufruf gehoert vielleicht einem anderen."""
    try:
        k = KONTEXT.get() or {}
        t = (jetzt or datetime.now(WIEN)).astimezone(WIEN)
        ohne_kennung = not aufrufer and k.get("quelle") == "ip"
        zeile = {
            "ts": t.isoformat(timespec="seconds"),
            "pfad": pfad or k.get("pfad"),
            "aufrufer": "unbekannt" if ohne_kennung else normalisieren(aufrufer or k.get("aufrufer")),
            "quelle": k.get("quelle") if not aufrufer else (k.get("quelle") or "angabe"),
            "tenant": _mandant_aus(k) if mandant is AUS_KONTEXT else mandant,   # #4135: nur aus geprueftem JWT
            "anbieter": str(anbieter)[:40],
            "art": art if art in ARTEN else "geld",
            "modell": (str(modell)[:80] if modell else None),
            "anzahl": _zahl(anzahl, ganz=True),
            "tokens_ein": _zahl(tokens_ein, ganz=True),
            "tokens_aus": _zahl(tokens_aus, ganz=True),
            "zeichen": _zahl(zeichen, ganz=True),
            "minuten": _zahl(minuten),
            "credits": _zahl(credits),
            "usd": _zahl(usd),
            "gegenwert_usd": _zahl(gegenwert_usd),
            "genauigkeit": genauigkeit if genauigkeit in GENAUIGKEITEN else "gezaehlt",
        }
        if mandant is AUS_KONTEXT and "kosten_mandant" in k:
            zeile["tenant_quelle"] = "kosten_kopf"
        elif mandant is AUS_KONTEXT and not k.get("tenant") and zeile["tenant"]:
            zeile["tenant_quelle"] = "besitzer"                       # #7947
        if ohne_kennung:
            zeile["adresse"] = str(k.get("aufrufer") or "?")[:64]
            zeile["ua"] = str(k.get("ua") or "")[:60]
        if k.get("dienst"):
            zeile["dienst"] = str(k["dienst"])[:40]
        if ergebnis:
            zeile["ergebnis"] = str(ergebnis)[:30]
        if vorab:
            zeile["vorab"] = True
        if konto:
            zeile["konto"] = str(konto)[:120]
        d = verzeichnis()
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"{t:%Y-%m-%d}.jsonl", "a", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.write(json.dumps(zeile, ensure_ascii=False) + "\n")
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
    except Exception as e:                                    # noqa: BLE001
        logger.warning("Kostenbuch: nicht gebucht (%s)", type(e).__name__)


#: #6929: Nur hier darf ein Dienst den Mandanten der Leistung nennen, je mit genau diesem Recht (Vorlesen und Diktat
#: im Portal). Das Recht allein genuegt nicht: ai:transcribe gilt auch fuer Abschrift und Radio-Schnitt.
#: #7223: dazu die Kette mit ai:text (content-api: Protokoll eines Mitschnitts fuer den Mandanten des Menschen).
KOSTEN_KOPF_ROUTEN = {("POST", "/ai/tts/sprechen"): "ai:tts:sprechen", ("POST", "/ai/transcribe"): "ai:transcribe",
                      ("POST", "/ai/kette"): "ai:text"}
_FEHLT = object()


def kosten_mandant(methode: str, pfad: str, dienst: Optional[dict], kopf: Optional[str]):
    """Wert fuer KONTEXT["kosten_mandant"]: der genannte Mandant, None bei ungueltiger Form, `_FEHLT`, wenn der Kopf
    hier nicht zaehlt (fehlt, kein gepruefter Dienst, andere Route oder anderes Recht)."""
    recht = KOSTEN_KOPF_ROUTEN.get(((methode or "").upper(), pfad))
    if kopf is None or not recht or not isinstance(dienst, dict) or dienst.get("recht") != recht:
        return _FEHLT
    return kopf if _MANDANT_RE.fullmatch(kopf) else None


def _mandant_aus(k: dict) -> Optional[str]:
    """#6929: Nennt ein Dienst mit Recht der Route den Mandanten, fuer den er arbeitet, gilt der (None, wenn der Kopf
    ungueltig war). Sonst der Mandant aus dem geprueften JWT, und erst wenn der fehlt, der des Besitzers (#7947)."""
    if "kosten_mandant" in k:
        return k["kosten_mandant"]
    return k.get("tenant") or k.get("besitzer_mandant")


def besitzer_mandant(claims: Optional[dict]) -> Optional[str]:
    """#7947 (Cloud 41122, AuthAPI 43003b75): Mandant fuer die BUCHUNG eines geprueften Agenten-JWT ohne `tenant`.

    Traegt das Token den signierten Claim `betreiber: true` und die Konto-ID des Besitzers (`owner_id`),
    gehoert die Leistung dem Betreiber dieser api-ai (`verarbeitung.betreiber()`, am Kern arkturian). Die auth-api
    setzt `betreiber` beim Praegen aus dem Mandanten des Agenten bzw. seines Besitzers (betreiber.agent_betreiber);
    ohne gefundenes Konto setzt sie ihn ebenfalls auf true (fail-closed fuer den Chat) und laesst `owner_id` leer,
    auch wenn `owner_email` steht; deshalb ist `owner_id` hier Pflicht.
    Sonst None: ohne Zuordnung, nie geraten. Nur fuers Kostenbuch -- `aufruf.mandant()`, `mandant_wege` und Rechte
    sehen den Wert nie (eigenes Kontextfeld `besitzer_mandant`)."""
    if not isinstance(claims, dict) or claims.get("type") != "agent":
        return None
    if str(claims.get("tenant") or "").strip() or claims.get("betreiber") is not True:
        return None
    besitzer = claims.get("owner_id")
    if not (isinstance(besitzer, str) and besitzer.strip()):
        return None          # ReviewCodex 41141 M1: eine Adresse allein belegt kein Konto (owner_id=null bei Fehltreffer)
    from ai.services import verarbeitung
    m = verarbeitung.betreiber()
    return m if _MANDANT_RE.fullmatch(m) else None


# --- Einordnung -------------------------------------------------------------

def normalisieren(aufrufer: Optional[str]) -> str:
    a = str(aufrufer or "").strip()[:64]
    if a.startswith("agent:"):
        a = a[len("agent:"):]
    return a or "unbekannt"


#: Aufrufer, deren Arbeit zum Kleinhirn/Mini-Hirn der cloud-api gehoert.
_KLEINHIRN = {"cloud-api-jev", "cloud-api-kleinhirn", "Cloud", "Cloud-time", "CloudV2-time"}

#: Feste Schluessel der Wege (Vertrag mit CloudV2, #4127); die Anzeigenamen setzt das Portal.
#: `postfach_auswertung` ist reserviert (heute ordnet kein Dienst Mails per KI ein, Comm 26.11.).
WEGE = ("tts", "stt", "verarbeitung", "prompt_agent", "conversation", "postfach_auswertung",
        "bild_video", "kleinhirn", "jev_decisions", "realtime", "text_direkt", "rest")


def weg(pfad: Optional[str], aufrufer: Optional[str]) -> str:
    """Weg eines Aufrufs aus Pfad und Aufrufer. Aufrufer vor Pfad, weil Alex nach
    Diensten fragt (Prompt Agent, Conversation), die mehrere Pfade nutzen."""
    p = str(pfad or "")
    a = normalisieren(aufrufer)
    if a == "service:issue-api" and p.startswith(("/ai/verarbeitung", "/ai/deepseek", "/ai/claude")):
        return "prompt_agent"
    if a == "service:conversation-api":
        return "conversation"
    if a in _KLEINHIRN:
        return "kleinhirn"
    if p.startswith("/ai/transcribe"):
        return "stt"
    if p.startswith(("/ai/tts", "/ai/generate_speech", "/ai/narrate", "/ai/genmusic", "/ai/music",
                     "/ai/gensfx", "/ai/sfx", "/ai/audio")):
        return "tts"
    if p.startswith(("/ai/kette", "/ai/verarbeitung")):
        return "verarbeitung"
    if p.startswith(("/ai/genimage", "/ai/genvideo", "/ai/gen3d", "/ai/image", "/ai/video")):
        return "bild_video"
    if p.startswith(("/ai/jev", "/ai/decisions")):
        return "jev_decisions"
    if p.startswith("/ai/realtime"):
        return "realtime"
    if p.startswith(("/ai/chatgpt", "/ai/gemini", "/ai/claude", "/ai/deepseek", "/ai/subq", "/ai/m3", "/ai/grok",
                     "/ai/openai", "/ai/agy", "/ai/extern")):
        return "text_direkt"
    return "rest"


#: Keine Last, kein Geld: Meldungen von Google und Statusaufrufe.
_OHNE_LAST = ("/ai/gemini/gcp-budget-webhook", "/ai/gemini/cost-status", "/ai/realtime/session/heartbeat",
              "/ai/status/")

#: Alle Zaehler rechnen in USD; EUR nur mit Kurs als Feld (das Portal rechnet nicht um).
WAEHRUNG = "USD"


# --- Lesen ------------------------------------------------------------------

def _tage(von: date, bis: date) -> List[date]:
    return [von + timedelta(days=i) for i in range((bis - von).days + 1)]


def _jsonl(pfad: Path) -> Iterable[dict]:
    try:
        with open(pfad, encoding="utf-8") as f:
            for zeile in f:
                try:
                    d = json.loads(zeile)
                except ValueError:
                    continue
                if isinstance(d, dict):
                    yield d
    except FileNotFoundError:
        return


#: #5143: Praefix der Aufrufer ohne Kennung (frueher 'ANONYM'): unbekannt@<Quell-Adresse>.
UNBEKANNT = "unbekannt@"


def _aufrufer_aus_protokoll(d: dict) -> str:
    """Ohne Kennung (quelle=ip): 'unbekannt@<adresse>', nie einem Agenten zugerechnet."""
    if d.get("quelle") == "ip":
        return UNBEKANNT + str(d.get("caller") or "?")[:64]
    return normalisieren(d.get("caller"))


def _aufrufer_aus_buch(d: dict) -> str:
    """Wie _aufrufer_aus_protokoll fuer Kostenbuch-Zeilen; alte Zeilen tragen die Adresse
    noch im Feld `aufrufer`, neue (#5143) in `adresse`."""
    if d.get("quelle") == "ip":
        return UNBEKANNT + str(d.get("adresse") or d.get("aufrufer") or "?")[:64]
    return normalisieren(d.get("aufrufer"))


def _stunde(ts) -> Optional[str]:
    """Stundenbeginn in UTC mit Z aus einem ISO-Zeitstempel mit Zone; ohne Zone None."""
    try:
        t = datetime.fromisoformat(str(ts))
    except (TypeError, ValueError):
        return None
    if t.tzinfo is None:
        return None
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:00:00Z")


def _erster_tag(verz: Path) -> Optional[date]:
    try:
        namen = sorted(p.name[:10] for p in verz.glob("*.jsonl"))
        return date.fromisoformat(namen[0]) if namen else None
    except (OSError, ValueError):
        return None


_MENGEN = ("buchungen", "stueck", "tokens_ein", "tokens_aus", "zeichen", "minuten", "credits",
           "betrag", "gegenwert_usd")


def _null() -> dict:
    return {k: 0 for k in _MENGEN}


def _runden(m: dict) -> dict:
    out = {}
    for k, v in m.items():
        out[k] = round(v, 6) if isinstance(v, float) else v
    return out


def _env_zahl(name: str, vorgabe: Optional[float] = None) -> Optional[float]:
    roh = (os.getenv(name) or "").strip()
    if not roh:
        return vorgabe
    try:
        return float(roh)
    except ValueError:
        return vorgabe


def deckel(anbieter: str) -> Optional[dict]:
    """Bekannte Grenzen je Topf, aus derselben Umgebung wie die Zaehler."""
    tabelle = {
        "typesafe_jev": ("JEV_DAILY_MAX_USD", 2.0, "tag", "USD"),
        "openai_decisions": ("DECISIONS_DAILY_MAX_USD", 2.0, "tag", "USD"),
        "openai_text": ("OPENAI_TEXT_DAILY_MAX_USD", None, "tag", "USD"),
        "deepseek": ("DEEPSEEK_MONTHLY_BUDGET_EUR", 25.0, "monat", "EUR"),
        "subq": ("SUBQ_MONTHLY_BUDGET_EUR", 10.0, "monat", "EUR"),
        "minimax": ("MINIMAX_MONTHLY_BUDGET_EUR", 25.0, "monat", "EUR"),
        "openai_bild": ("OPENAI_MONTHLY_BUDGET_EUR", 50.0, "monat", "EUR"),
        "openai_realtime": ("OPENAI_REALTIME_MONTHLY_BUDGET_EUR", None, "monat", "EUR"),
        "elevenlabs": ("ELEVENLABS_MONTHLY_CHAR_CAP", 10000.0, "monat", "zeichen"),
        "agy": ("KETTE_AGY_TAG_MAX", 500.0, "tag", "aufrufe"),
    }
    if anbieter not in tabelle:
        return None
    env, vorgabe, zeitraum, einheit = tabelle[anbieter]
    wert = _env_zahl(env, vorgabe)
    if wert is None:
        return None
    return {"wert": wert, "einheit": einheit, "zeitraum": zeitraum}


def bericht(von: date, bis: date, gruppe: str = "weg", takt: Optional[str] = None,
            anbieter: Optional[str] = None, mandant: Optional[str] = None) -> dict:
    """Bericht ueber [von, bis] (Wiener Kalendertage, beide einschliesslich).

    `zeilen`: je Gruppe (weg | aufrufer | anbieter | tag), Anbieter und Art eine
    Zeile mit Mengen aus dem Kostenbuch. Geld steht nur in Zeilen mit art=geld
    (`betrag` + `waehrung`); Abo-Zeilen tragen nur Mengen, nie eine Mischsumme.
    `aufrufe`: je Gruppe die Aufrufe aus dem Aufruferprotokoll (ok und alle),
    auch die ohne Buchung (Fehler, Abo-Aufrufe ohne Tokenangabe).
    `takt=tag` haengt an jede Zeile die Tagesreihe, `takt=stunde` (#5143, Login) die
    Stundenreihe mit `stunde` = Stundenbeginn in UTC.
    #5143: `gruppe=aufrufer_modell` trennt je Aufrufer nach Modell; `anbieter` filtert die
    Zeilen (nicht `aufrufe`: das Aufruferprotokoll kennt keinen Anbieter). Jede Zeile traegt
    `ergebnisse` (fehlt `ergebnis` in der Buchung: ok) und `vorab` (abgewiesen ohne
    Anbieteraufruf). Ohne Kennung: 'unbekannt@<adresse>'.
    #6925: `gruppe=mandant` trennt nach dem Mandanten aus dem geprueften JWT. Buchungen ohne Mandant stehen als
    eigene Zeile `mandant: None` und werden nie verteilt. `aufrufe` ist dabei leer (das Aufruferprotokoll fuehrt
    keinen Mandanten, die Zahl steht in `buchungen`). `mandant` filtert auf genau einen. Dann steht in der Antwort
    nichts, was die ganze Instanz betrifft oder von anderen Mandanten abhaengt: keine `aufrufe`, `monatszaehler`,
    `deckel` und kein Anfang des Kostenbuchs. Leer ist kein Filter, sondern ein Fehler; nur None heisst ungefiltert."""
    if gruppe not in GRUPPEN:
        raise ValueError(f"gruppe muss eine von {', '.join(GRUPPEN)} sein")
    if takt not in (None, "") and takt not in TAKTE:
        raise ValueError(f"takt muss eine von {', '.join(TAKTE)} sein")
    anbieter = (anbieter or "").strip() or None
    if mandant is not None and not _MANDANT_RE.fullmatch(mandant):
        raise ValueError("mandant ist leer oder ungueltig")
    ohne_aufrufe = gruppe in ("anbieter", "mandant") or mandant is not None
    if bis < von:
        raise ValueError("bis liegt vor von")
    if (bis - von).days + 1 > MAX_TAGE:
        raise ValueError(f"hoechstens {MAX_TAGE} Tage")
    mit_reihe = takt in TAKTE
    # Vor dem Lesen: Was danach gebucht wird, liegt hinter dieser Grenze. Eine Buchung nimmt ihren
    # Zeitstempel kurz vor dem Schreiben; der Puffer deckt Schreiber, die gerade dazwischen sind.
    stand = datetime.now(WIEN)
    grenze = stand - timedelta(seconds=_SCHREIB_PUFFER_S)
    je_stunde = takt == "stunde"
    reihe_feld = "stunde" if je_stunde else "tag"

    def schluessel(tag: str, pfad, aufrufer, anbieter, wessen=None) -> Optional[str]:
        if gruppe == "tag":
            return tag
        if gruppe in ("aufrufer", "aufrufer_modell"):
            return aufrufer
        if gruppe == "anbieter":
            return anbieter or "(ohne Buchung)"
        if gruppe == "mandant":
            return wessen
        return weg(pfad, aufrufer)

    zeilen: Dict[tuple, dict] = {}
    aufrufe: Dict[str, dict] = {}
    toepfe: Dict[str, dict] = {}
    erfasst_bis: Optional[str] = None

    for t in _tage(von, bis):
        tag = t.isoformat()
        for d in _jsonl(aufruferverzeichnis() / f"{tag}.jsonl"):
            pfad = str(d.get("pfad") or "")
            if pfad.startswith(_OHNE_LAST) or ohne_aufrufe:
                continue
            rk = (_stunde(d.get("ts")) if je_stunde else tag) or tag
            k = schluessel(tag, pfad, _aufrufer_aus_protokoll(d), None)
            z = aufrufe.setdefault(k, {"schluessel": k, "aufrufe": 0, "aufrufe_ok": 0, "_reihe": {}})
            ok = 0
            try:
                ok = 1 if 200 <= int(d.get("status") or 0) < 300 else 0
            except (TypeError, ValueError):
                pass
            z["aufrufe"] += 1
            z["aufrufe_ok"] += ok
            r = z["_reihe"].setdefault(rk, [0, 0])
            r[0] += 1
            r[1] += ok
        for d in _jsonl(verzeichnis() / f"{tag}.jsonl"):
            a = _aufrufer_aus_buch(d)
            art = d.get("art") if d.get("art") in ARTEN else "geld"
            mit_betrag = art in ("geld", "kunde_geld")
            anb = str(d.get("anbieter") or "?")
            wessen = str(d.get("tenant") or "").strip() or None
            if (anbieter and anb != anbieter) or (mandant and wessen != mandant):
                continue
            k = schluessel(tag, d.get("pfad"), a, anb, wessen)
            mod = str(d.get("modell") or "?") if gruppe == "aufrufer_modell" else None
            z = zeilen.setdefault((k, mod, anb, art), {**_null(), "_geschaetzt": False, "_reihe": {},
                                                        "_ergebnisse": {}, "_vorab": 0})
            erg = str(d.get("ergebnis") or "ok")
            z["_ergebnisse"][erg] = z["_ergebnisse"].get(erg, 0) + 1
            if d.get("vorab"):
                z["_vorab"] += 1
            m = {"buchungen": 1, "stueck": _zahl(d.get("anzahl"), ganz=True) or 1,
                 "tokens_ein": _zahl(d.get("tokens_ein"), ganz=True),
                 "tokens_aus": _zahl(d.get("tokens_aus"), ganz=True),
                 "zeichen": _zahl(d.get("zeichen"), ganz=True), "minuten": _zahl(d.get("minuten")),
                 "credits": _zahl(d.get("credits")),
                 "betrag": _zahl(d.get("usd")) if mit_betrag else 0.0,
                 "gegenwert_usd": _zahl(d.get("gegenwert_usd"))}
            for f, v in m.items():
                z[f] += v
            if mit_reihe:
                rk = (_stunde(d.get("ts")) if je_stunde else tag) or tag
                r = z["_reihe"].setdefault(rk, _null())
                for f, v in m.items():
                    r[f] += v
            if d.get("genauigkeit") == "geschaetzt":
                z["_geschaetzt"] = True
            if art == "geld":
                tp = toepfe.setdefault(anb, {"anbieter": anb, "betrag": 0.0, "waehrung": WAEHRUNG})
                tp["betrag"] += m["betrag"]
            ts = d.get("ts")
            if isinstance(ts, str) and (erfasst_bis is None or ts > erfasst_bis):
                erfasst_bis = ts

    feld = {"weg": "weg", "aufrufer": "aufrufer", "anbieter": "anbieter_gruppe", "tag": "tag",
            "aufrufer_modell": "aufrufer", "mandant": "mandant"}[gruppe]
    aus = []
    for (k, mod, anb, art), z in sorted(zeilen.items(),
                                         key=lambda kv: (-kv[1]["betrag"], tuple(str(x) for x in kv[0]))):
        zeile = {feld: k, "anbieter": anb, "art": art,
                 **_runden({f: z[f] for f in _MENGEN if f not in ("betrag", "gegenwert_usd")}),
                 "genauigkeit": "geschaetzt" if z["_geschaetzt"] else "gezaehlt"}
        if feld == "anbieter_gruppe":
            zeile.pop("anbieter_gruppe")
        if gruppe == "aufrufer_modell":
            zeile["modell"] = mod
        zeile["ergebnisse"] = dict(sorted(z["_ergebnisse"].items()))
        zeile["vorab"] = z["_vorab"]
        if art in ("geld", "kunde_geld"):
            zeile.update(betrag=round(z["betrag"], 6), waehrung=WAEHRUNG)
            if art == "kunde_geld":
                zeile["zahlt"] = "kunde"      # nie in summe/toepfe des Betreibers
        else:
            # API-Gegenwert eines Abo-Wegs: nie bezahlt, nie mit Geld summieren.
            zeile["gegenwert_usd"] = round(z["gegenwert_usd"], 4)
        if mit_reihe:
            zeile["reihe"] = [{reihe_feld: tg, **_runden(v if art in ("geld", "kunde_geld")
                                                    else {f: x for f, x in v.items() if f != "betrag"})}
                              for tg, v in sorted(z["_reihe"].items())]
        aus.append(zeile)

    aufruf_aus = []
    for k, z in sorted(aufrufe.items(), key=lambda kv: -kv[1]["aufrufe"]):
        e = {feld: k, "aufrufe": z["aufrufe"], "aufrufe_ok": z["aufrufe_ok"]}
        if mit_reihe:
            e["reihe"] = [{reihe_feld: tg, "aufrufe": v[0], "aufrufe_ok": v[1]}
                          for tg, v in sorted(z["_reihe"].items())]
        aufruf_aus.append(e)

    topf_aus = []
    for anb, tp in sorted(toepfe.items(), key=lambda kv: -kv[1]["betrag"]):
        e = {**tp, "betrag": round(tp["betrag"], 6)}
        dk = deckel(anb) if mandant is None else None
        if dk:
            e["deckel"] = dk
        topf_aus.append(e)
    summe = round(sum(tp["betrag"] for tp in toepfe.values()), 6)

    gesamt_aufrufe = sum(z["aufrufe"] for z in aufrufe.values()) or 0
    anonym = (sum(z["aufrufe"] for k, z in aufrufe.items() if str(k).startswith(UNBEKANNT))
              if gruppe in ("aufrufer", "aufrufer_modell") else None)
    luecken = []
    start = _erster_tag(verzeichnis()) if mandant is None else None
    if mandant is not None:
        luecken.append({"art": "nur_ein_mandant",
                        "text": "Nur Buchungen mit geprueftem Mandanten. Aufrufe ohne JWT fehlen hier, die Kosten koennen "
                                "hoeher sein. Grenzen und Zaehler der Instanz und der Beginn des Kostenbuchs stehen nur "
                                "im Bericht ohne Filter."})
    elif start is None or start > von:
        luecken.append({"art": "vor_kostenbuch",
                        "bis": (start - timedelta(days=1)).isoformat() if start else bis.isoformat(),
                        "text": "Vor dem Start des Kostenbuchs (#4127) gibt es nur Aufrufe, keine Mengen und "
                                "kein Geld je Aufruf. Siehe monatszaehler und den Bericht an #4127."})
    a_start = _erster_tag(aufruferverzeichnis()) if mandant is None else von
    if a_start is None or a_start > von:
        luecken.append({"art": "vor_aufruferprotokoll",
                        "bis": (a_start - timedelta(days=1)).isoformat() if a_start else bis.isoformat(),
                        "text": "Vor dem 30.10.2026 gibt es kein Aufruferprotokoll."})
    if anonym:
        luecken.append({"art": "ohne_kennung", "text": "Aufrufe ohne Kennung (unbekannt@<adresse>), keinem Agenten zugerechnet.",
                        "anteil_aufrufe": round(anonym / gesamt_aufrufe, 4) if gesamt_aufrufe else None})
    if gruppe == "mandant" and mandant is None:
        ohne = sum(z["betrag"] for (k, _, _, art), z in zeilen.items() if k is None and art == "geld")
        if any(k is None for k, *_ in zeilen):
            luecken.append({"art": "ohne_mandant", "betrag": round(ohne, 6), "waehrung": WAEHRUNG,
                            "anteil_betrag": round(ohne / summe, 4) if summe else None,
                            "text": "Buchungen ohne geprueften Mandanten (Aufrufe ohne JWT), keinem Kunden zugerechnet. "
                                    "Die Kosten eines Mandanten koennen deshalb hoeher sein."})
    luecken.append({"art": "an_aiapi_vorbei", "anteil": None,
                    "text": "Dienste mit eigenem Schluessel und die Abos der Agenten (Claude, Codex) stehen hier "
                            "nicht. Kling und die gesperrte Google-API werden nicht gebucht."})
    luecken.append({"art": "geschaetzt", "anteil": None,
                    "text": "CapSolver je Flow-Erzeugung (0,3 Cent) ist geschaetzt; die Zeilen tragen "
                            "genauigkeit=geschaetzt."})
    return {
        "von": von.isoformat(), "bis": bis.isoformat(), "gruppe": gruppe, "takt": takt if mit_reihe else None,
        "anbieter": anbieter, "mandant": mandant,
        "stand": stand.isoformat(timespec="seconds"),
        "erfasst_bis": erfasst_bis,
        # #5143 (Login): Grenze zum Nachholen ohne Doppelzaehlung. Jede Buchung mit ts vor diesem
        # Zeitpunkt steht in dieser Antwort; eine Stunde ist vollstaendig, wenn sie davor endet.
        # `erfasst_bis` bleibt die juengste gelesene Buchung (Vertrag CloudV2).
        "erfasst_bis_utc": grenze.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kostenbuch_seit": start.isoformat() if start else None,
        "zeilen": aus,
        "aufrufe": aufruf_aus,
        "toepfe": topf_aus,
        "summe": {"betrag": summe, "waehrung": WAEHRUNG, "eur": round(summe / EUR_USD, 6),
                  "kurs_usd_je_eur": EUR_USD},
        "monatszaehler": [] if mandant else monatszaehler(von, bis),
        "luecken": luecken,
    }


#: Monatszaehler je Anbieter: Datei-Praefix -> (anbieter, art)
_MONATSZAEHLER = {
    "openai_usage": ("openai_bild", "geld"),
    "openai_realtime_usage": ("openai_realtime", "geld"),
    "deepseek_usage": ("deepseek", "geld"),
    "minimax_usage": ("minimax", "geld"),
    "elevenlabs_usage": ("elevenlabs", "abo"),
    "codex_usage": ("codex", "abo"),
    "gemini_cli_usage": ("agy", "abo"),
    "claude_usage": ("claude_cli", "abo"),
}


def _daten_dir() -> Path:
    return Path(os.getenv("VERBRAUCH_BASIS_DIR") or "/var/lib/api-ai")


def monatszaehler(von: date, bis: date) -> List[dict]:
    """Die Monatssummen der bestehenden Zaehler fuer die Monate, die der Zeitraum
    beruehrt. Ganze Monate, nicht auf den Zeitraum gekuerzt (`monat` sagt es)."""
    monate = sorted({f"{t:%Y-%m}" for t in _tage(von, bis)})
    out = []
    for m in monate:
        for praefix, (anbieter, art) in _MONATSZAEHLER.items():
            p = _daten_dir() / f"{praefix}_{m}.json"
            try:
                d = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            usd = _zahl(d.get("total_cost_usd"))
            out.append({
                "monat": m, "anbieter": anbieter, "art": art,
                "anfragen": d.get("request_count") or d.get("tts_calls"),
                "tokens_ein": d.get("total_input_tokens"), "tokens_aus": d.get("total_output_tokens"),
                "zeichen": d.get("chars_total"),
                **({"betrag": usd, "waehrung": WAEHRUNG} if art == "geld" else {"gegenwert_usd": usd}),
            })
    return out
