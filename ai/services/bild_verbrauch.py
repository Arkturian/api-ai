"""Bilder je Aufrufer (Auftrag Alex 13.11.2026 ueber CloudV2).

Das Info-Fenster eines Agenten zeigt Tokens (cloud-api) und Bilder (hier)
je Zeitraum. Bis hierher kannte api-ai nur eine Monatssumme ohne Aufrufer
(`openai_cost_tracker`). Diese Datei fuehrt je Erzeugung eine Zeile:
wer, wann, Modell, Weg (Abo oder bezahlt), Kosten.

Ablage: JSONL je Monat unter VERBRAUCH_DIR (Vorgabe
/var/lib/api-ai/verbrauch), `bilder_<YYYY-MM>.jsonl`. Eine Zeile ist
weit unter PIPE_BUF; mehrere Worker haengen mit O_APPEND an, dazu eine
flock-Sperre.

Wer zaehlt: das GEPRUEFTE JWT (Agent -> Name, Mensch -> Mail). Ohne JWT
der Kopf X-Agent-Name, den das MCP-Gateway aus dem geprueften JWT setzt.
Direkt gesetzt ist er ein freies Textfeld; die Zeile sagt deshalb
`quelle` (jwt | header | intern | keine). Nur Etikett, nie Recht.
"""
from __future__ import annotations

import fcntl
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional, Tuple
from zoneinfo import ZoneInfo

from ai.services import kostenbuch as _kb

logger = logging.getLogger(__name__)

WIEN = ZoneInfo("Europe/Vienna")
UNBEKANNT = "(unbekannt)"
INTERN = "(intern)"


def verzeichnis() -> Path:
    return Path(os.getenv("VERBRAUCH_DIR") or "/var/lib/api-ai/verbrauch")


# --- Wer ruft? ------------------------------------------------------------

def _claims_geprueft(authorization: Optional[str]) -> Optional[dict]:
    """Claims eines JWT nach agentos_jwt (#3155): Signatur, Aussteller,
    Token-Klasse und Widerruf. Abgelehnt oder kein Bearer: None. Ist die
    Pruefung gerade unmoeglich (auth-api nie erreicht), kommt 503."""
    from fastapi import HTTPException
    from ai.services import jwt_pruefung as jp
    try:
        return jp.pruefen(authorization)
    except HTTPException as e:
        if e.status_code == 401:
            return None
        raise


def _claims_etikett(authorization: Optional[str]) -> Optional[dict]:
    """Nur fuers Etikett: nie eine Ausnahme, ein Ausfall heisst unbekannt."""
    try:
        return _claims_geprueft(authorization)
    except Exception:
        return None


def name_aus_claims(claims: dict) -> Optional[str]:
    sub = str(claims.get("sub") or "").strip()
    if sub.startswith("agent:"):
        return sub[len("agent:"):][:64] or None
    mail = str(claims.get("email") or "").strip().lower()
    return mail[:128] or None


def aufrufer(authorization: Optional[str], x_agent_name: Optional[str]) -> Tuple[str, str]:
    """(name, quelle). Das gepruefte JWT gewinnt gegen den Kopf."""
    claims = _claims_etikett(authorization)
    if claims:
        n = name_aus_claims(claims)
        if n:
            return n, "jwt"
    if isinstance(x_agent_name, str) and x_agent_name.strip():
        n = x_agent_name.strip()
        if n.startswith("agent:"):
            n = n[len("agent:"):]
        return n[:64], "header"
    return UNBEKANNT, "keine"


# --- Schreiben ------------------------------------------------------------

def buchen(*, agent: str, quelle: str, art: str = "bild", anzahl: int = 1,
           model: Optional[str], routed_via: Optional[str], kosten_usd: Optional[float],
           storage_id=None, request_id: Optional[str] = None,
           jetzt: Optional[float] = None, mandant=_kb.AUS_KONTEXT,
           credits: Optional[float] = None) -> None:
    """Eine Erzeugung festhalten. Ein Fehler hier darf nie den Aufruf
    treffen: das Bild ist schon erzeugt und bezahlt.

    #6925: `mandant` und `credits` aus der Auftragsakte, wenn erst eine spaetere
    Statusabfrage bucht (Flow-Video). `mandant=None` heisst dort unbekannt und
    bleibt es: Wer den Stand abfragt, muss nicht der Auftraggeber sein."""
    try:
        t = jetzt if jetzt is not None else time.time()
        abo = routed_via == "subscription"
        zeile = {
            "ts": datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds"),
            "agent": agent, "quelle": quelle, "art": art, "anzahl": int(anzahl),
            "model": model, "routed_via": routed_via,
            "kosten_usd": 0.0 if abo else (round(float(kosten_usd), 6) if kosten_usd is not None else None),
            "storage_id": storage_id, "request_id": request_id,
        }
        d = verzeichnis()
        d.mkdir(parents=True, exist_ok=True)
        pfad = d / f"bilder_{datetime.fromtimestamp(t, WIEN):%Y-%m}.jsonl"
        with open(pfad, "a", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.write(json.dumps(zeile, ensure_ascii=False) + "\n")
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
    except Exception as e:
        logger.warning("Bildverbrauch nicht gebucht: %s", type(e).__name__)
    _kostenbuch(agent=agent, art=art, anzahl=anzahl, model=model, routed_via=routed_via,
                kosten_usd=kosten_usd, mandant=mandant, credits=credits)


#: CapSolver je Flow-Erzeugung, ungefaehr (Baustein Bild/Video: rund 0,3 Cent).
CAPSOLVER_USD_JE_ERZEUGUNG = 0.003


def _kostenbuch(*, agent, art, anzahl, model, routed_via, kosten_usd, mandant=_kb.AUS_KONTEXT, credits=None) -> None:
    """#4127: dieselbe Erzeugung ins Kostenbuch, nach Topf getrennt."""
    wer = agent if agent and agent != UNBEKANNT else None
    n = int(anzahl or 1)
    if routed_via == "subscription":
        _kb.buchen(anbieter="codex", art="abo", modell=model, anzahl=n, aufrufer=wer)
    elif routed_via == "google-flow":
        _kb.buchen(anbieter="google_flow", art="abo", modell=model, anzahl=n, aufrufer=wer,
                   credits=credits or 0, mandant=mandant)            # Bilder kosten keine Credits
        _kb.buchen(anbieter="capsolver", art="geld", modell="captcha", anzahl=n, aufrufer=wer,
                   usd=CAPSOLVER_USD_JE_ERZEUGUNG * n, genauigkeit="geschaetzt", mandant=mandant)
    elif str(model or "").startswith("gpt-image"):
        # Nur OpenAI hier: MiniMax bucht sein Zaehler selbst (sonst doppelt).
        _kb.buchen(anbieter="openai_bild", art="geld", modell=model, anzahl=n, aufrufer=wer,
                   usd=float(kosten_usd or 0.0),
                   genauigkeit="gezaehlt" if kosten_usd is not None else "geschaetzt")


# --- Lesen ----------------------------------------------------------------

def _zeilen() -> Iterable[dict]:
    d = verzeichnis()
    if not d.is_dir():
        return
    for p in sorted(d.glob("bilder_*.jsonl")):
        try:
            with open(p, encoding="utf-8") as f:
                for z in f:
                    z = z.strip()
                    if not z:
                        continue
                    try:
                        yield json.loads(z)
                    except ValueError:
                        continue
        except OSError:
            continue


def _zeit(ts: str) -> Optional[datetime]:
    try:
        t = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    except (ValueError, AttributeError):
        return None


def bericht(agent: Optional[str] = None, von: Optional[datetime] = None,
            bis: Optional[datetime] = None) -> dict:
    """Summen je Wiener Tag, Agent und Art im Bereich [von, bis).

    `seit` ist die erste Zeile ueberhaupt (unabhaengig vom Filter): erst ab
    da wird gezaehlt, das Portal soll nicht „seit Beginn“ behaupten."""
    seit = None
    gruppen: dict = {}
    for z in _zeilen():
        t = _zeit(z.get("ts") or "")
        if t is None:
            continue
        if seit is None or t < seit:
            seit = t
        if agent and z.get("agent") != agent:
            continue
        if von and t < von:
            continue
        if bis and t >= bis:
            continue
        schluessel = (t.astimezone(WIEN).date().isoformat(), z.get("agent") or UNBEKANNT, z.get("art") or "bild")
        g = gruppen.setdefault(schluessel, {"anzahl": 0, "abo": 0, "bezahlt": 0, "kosten_usd": 0.0,
                                            "kosten_unbekannt": 0})
        n = int(z.get("anzahl") or 1)
        g["anzahl"] += n
        if z.get("routed_via") == "subscription":
            g["abo"] += n
        else:
            g["bezahlt"] += n
            if z.get("kosten_usd") is None:
                g["kosten_unbekannt"] += n
            else:
                g["kosten_usd"] += float(z["kosten_usd"])
    zeilen = []
    for (tag, a, art), g in sorted(gruppen.items()):
        zeile = {"t": tag, "agent": a, "art": art, "anzahl": g["anzahl"], "abo": g["abo"],
                 "bezahlt": g["bezahlt"], "kosten_usd": round(g["kosten_usd"], 4)}
        if g["kosten_unbekannt"]:
            zeile["kosten_unbekannt"] = g["kosten_unbekannt"]
        zeilen.append(zeile)
    return {"seit": seit.isoformat(timespec="seconds") if seit else None, "zeilen": zeilen}
