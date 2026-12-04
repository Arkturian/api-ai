"""#4990: Rueckfall innerhalb von agy, wenn eine Modellgruppe ihr Kontingent erschoepft hat.

Anlass: Das Gemini-Kontingent des agy-Kontos war leer (03.12.2026, #4972), Claude im selben
agy-Abo frei. Ohne Rueckfall standen alle Aufrufer, die ueber agy laufen.

Konfiguration (Drop-in, wie KI_KETTE und KI_VERARBEITUNG):

    AGY_RUECKFALL={"gemini": ["claude-sonnet-5-5-{effort}"], "vorgabe": ["claude-sonnet-5-5-low"]}

- Schluessel ist die Gruppe des angefragten Modells: `gemini`, `claude`, sonst der Anfang des
  Namens; `vorgabe`, wenn der Aufrufer kein Modell nennt.
- Wert ist eine geordnete Liste von agy-Modellen. `{effort}` uebernimmt die Stufe des
  angefragten Modells (low, medium, high; xhigh wird high), ohne Stufe `low`.
- Ohne AGY_RUECKFALL gibt es keinen Rueckfall: alles bleibt wie vorher.

#5044 (Cloud 15bc6390): Ein Ziel darf auch `codex` oder `codex:<modell>` sein, also der Weg
ueber das ChatGPT-Abo (/ai/chatgpt ohne Werkzeuge; ohne Modell die Vorgabe der Instanz).
Untergrenze je Gruppe:

    AGY_RUECKFALL_UNTERGRENZE={"claude": 0.25}

Ein Rueckfallziel einer Gruppe mit Untergrenze laeuft nur, solange ihr Wochenrest
(agy_fuellstand) bekannt und mindestens so hoch ist. Unbekannt heisst: nicht nehmen.
Die Kette (/ai/kette mit einem spaeteren Weg) nimmt den Rueckfall gar nicht, sie geht
in ihrer Reihenfolge weiter (OHNE_RUECKFALL).

Merker: Meldet agy fuer eine Gruppe `kontingent`, steht sie bis `resets_at` (aus der Meldung,
sonst RUECKFALL_OHNE_BIS_S) in VERBRAUCH_DIR/agy_gruppen.json. Solange laeuft gleich der
Rueckfall, danach wieder das angefragte Modell.
"""
from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import tempfile
import time
from contextvars import ContextVar
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger("api-ai.agy_rueckfall")

ENV = "AGY_RUECKFALL"
OHNE_BIS_ENV = "AGY_RUECKFALL_OHNE_BIS_S"
OHNE_BIS_VORGABE_S = 3600
# Zweitpruefung N1: hoechstens so lange vermerken (gegen ein falsch gelesenes "Resets in"),
# und alle PROBE_S einmal das angefragte Modell versuchen (Kontowechsel, fruehere Rueckkehr).
HOECHSTENS_ENV = "AGY_RUECKFALL_HOECHSTENS_S"
HOECHSTENS_VORGABE_S = 8 * 86400
PROBE_ENV = "AGY_RUECKFALL_PROBE_S"
PROBE_VORGABE_S = 1800
_EFFORTS = ("low", "medium", "high")
_SLUG = re.compile(r"[a-z0-9][a-z0-9.-]{1,79}")
UNTERGRENZE_ENV = "AGY_RUECKFALL_UNTERGRENZE"
CODEX = "codex"
# Gesetzt von kette.laufen, solange nach agy noch ein eigener Weg der Kette folgt.
OHNE_RUECKFALL: ContextVar[bool] = ContextVar("agy_ohne_rueckfall", default=False)


def _gueltig(ziel: str) -> bool:
    z = ziel.strip().lower()
    if z == CODEX:
        return True
    if z.startswith(CODEX + ":"):
        return bool(_SLUG.fullmatch(z[len(CODEX) + 1:]))
    return bool(_SLUG.fullmatch(z.replace("{effort}", "low")))


def ist_codex(ziel: str) -> bool:
    z = (ziel or "").strip().lower()
    return z == CODEX or z.startswith(CODEX + ":")


def codex_modell(ziel: str) -> Optional[str]:
    """`codex:<modell>` -> Modell; `codex` -> None (Vorgabe der Instanz, #4852)."""
    z = (ziel or "").strip()
    if ":" not in z:
        return None
    return z.split(":", 1)[1].strip() or None


def gruppe(modell: Optional[str]) -> str:
    m = (modell or "").strip().lower()
    if not m:
        return "vorgabe"
    if m.startswith("gemini") or "gemini" in m:
        return "gemini"
    if m.startswith("claude") or "claude" in m:
        return "claude"
    return re.split(r"[-\s(]", m, 1)[0] or "vorgabe"


def effort(modell: Optional[str], prompt_effort: Optional[str] = None) -> str:
    m = (modell or "").strip().lower()
    for e in ("xhigh", "high", "medium", "low"):
        if m.endswith("-" + e) or m.endswith("(" + e + ")"):
            return "high" if e == "xhigh" else e
    p = (prompt_effort or "").strip().lower()
    if p in ("xhigh", "max", "ultra"):
        return "high"
    return p if p in _EFFORTS else "low"


def plan() -> dict:
    """AGY_RUECKFALL gelesen. Kaputt oder leer: {} (kein Rueckfall), laut im Journal."""
    roh = (os.getenv(ENV) or "").strip()
    if not roh:
        return {}
    try:
        d = json.loads(roh)
    except ValueError:
        logger.error("%s ist kein gueltiges JSON, kein Rueckfall", ENV)
        return {}
    if not isinstance(d, dict):
        logger.error("%s ist kein Objekt, kein Rueckfall", ENV)
        return {}
    out = {}
    for k, v in d.items():
        liste = [v] if isinstance(v, str) else v
        if not isinstance(liste, list):
            continue
        gut = [x.strip() for x in liste if isinstance(x, str) and _gueltig(x)]
        if gut:
            out[str(k).strip().lower()] = gut
    return out


def ziele(modell: Optional[str], prompt_effort: Optional[str] = None) -> List[str]:
    """Rueckfallmodelle fuer dieses Modell, in Reihenfolge; nie das angefragte selbst.
    Leer, solange die Kette mit einem spaeteren Weg laeuft (OHNE_RUECKFALL)."""
    if OHNE_RUECKFALL.get():
        return []
    g = gruppe(modell)
    e = effort(modell, prompt_effort)
    selbst = (modell or "").strip().lower()
    return [z.replace("{effort}", e) for z in plan().get(g, []) if z.replace("{effort}", e).lower() != selbst]


# ------------------------------------------------------------------ Untergrenze (#5044)

def untergrenzen() -> dict:
    """AGY_RUECKFALL_UNTERGRENZE gelesen: {gruppe: anteil 0..1}. Kaputt: {} und laut im Journal.
    Kaputte Einzelwerte fallen weg (dann gilt fuer die Gruppe keine Grenze, laut im Journal)."""
    roh = (os.getenv(UNTERGRENZE_ENV) or "").strip()
    if not roh:
        return {}
    try:
        d = json.loads(roh)
    except ValueError:
        logger.error("%s ist kein gueltiges JSON, keine Untergrenze", UNTERGRENZE_ENV)
        return {}
    if not isinstance(d, dict):
        logger.error("%s ist kein Objekt, keine Untergrenze", UNTERGRENZE_ENV)
        return {}
    out = {}
    for k, v in d.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (0.0 <= float(v) <= 1.0):
            logger.error("%s: Wert fuer %s ungueltig (%r), keine Grenze fuer diese Gruppe", UNTERGRENZE_ENV, k, v)
            continue
        out[str(k).strip().lower()] = float(v)
    return out


async def unter_grenze(ziel: str) -> Optional[dict]:
    """None, wenn das Ziel laufen darf; sonst {gruppe, grenze, wochenrest} (wochenrest None =
    unbekannt). codex hat keine Grenze hier, sein Kontingent prueft ki_wege."""
    if ist_codex(ziel):
        return None
    g = gruppe(ziel)
    grenze = untergrenzen().get(g)
    if grenze is None:
        return None
    from ai.services import agy_fuellstand
    rest = await agy_fuellstand.wochenrest(g)
    if rest is not None and rest >= grenze:
        return None
    return {"gruppe": g, "grenze": grenze, "wochenrest": rest}


# ------------------------------------------------------------------ Merker

def _pfad() -> Path:
    return Path(os.getenv("VERBRAUCH_DIR") or "/var/lib/api-ai/verbrauch") / "agy_gruppen.json"


def _lesen() -> dict:
    try:
        d = json.loads(_pfad().read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def erschoepft_bis(modell: Optional[str]) -> Optional[str]:
    """ISO-Zeit, bis zu der die Gruppe dieses Modells erschoepft ist; None, wenn frei."""
    e = _lesen().get(gruppe(modell))
    if not isinstance(e, dict):
        return None
    try:
        bis = datetime.fromisoformat(str(e.get("bis")))
    except (TypeError, ValueError):
        return None
    if bis.tzinfo is None:
        bis = bis.astimezone()
    return bis.isoformat() if bis > datetime.now().astimezone() else None


def _sek(env: str, vorgabe: int, mindestens: int = 60) -> int:
    try:
        return max(mindestens, int(os.getenv(env) or vorgabe))
    except ValueError:
        return vorgabe


def _aendern(aenderung) -> object:
    """Lesen-Aendern-Schreiben unter Sperre. `aenderung(d)` aendert d und gibt ein Ergebnis zurueck.
    Scheitert das Schreiben, gilt das Ergebnis trotzdem (der Merker ist nur eine Abkuerzung)."""
    p = _pfad()
    tmp = None
    erg = None
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(p.parent / ".agy_gruppen.lock", os.O_RDWR | os.O_CREAT, 0o600)
        with os.fdopen(fd, "r+") as sperre:
            fcntl.flock(sperre, fcntl.LOCK_EX)
            d = _lesen()
            erg = aenderung(d)
            wfd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".agy_gruppen.")
            with os.fdopen(wfd, "w") as f:
                json.dump(d, f)
            os.replace(tmp, p)
            tmp = None
    except OSError as e:
        # Ohne Merker laeuft jeder Aufruf erst gegen die leere Gruppe: langsamer, nicht falsch.
        logger.warning("agy_rueckfall: Merker nicht geschrieben (%s)", type(e).__name__)
    finally:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    return erg


def vermerken(modell: Optional[str], bis: Optional[str]) -> str:
    """Gruppe bis `bis` (sonst jetzt + Vorgabe, hoechstens HOECHSTENS_S) als erschoepft
    vermerken; die naechste Probe des angefragten Modells in PROBE_S. Gibt das bis zurueck."""
    jetzt = datetime.now().astimezone().replace(microsecond=0)
    grenze = jetzt + timedelta(seconds=_sek(HOECHSTENS_ENV, HOECHSTENS_VORGABE_S))
    try:
        ziel = datetime.fromisoformat(bis) if bis else None
        if ziel is not None and ziel.tzinfo is None:
            ziel = ziel.astimezone()
    except ValueError:
        ziel = None
    if ziel is None:
        ziel = jetzt + timedelta(seconds=_sek(OHNE_BIS_ENV, OHNE_BIS_VORGABE_S))
    ziel = min(ziel, grenze)
    eintrag = {"bis": ziel.isoformat(), "seit": jetzt.isoformat(),
               "probe_ab": (jetzt + timedelta(seconds=_sek(PROBE_ENV, PROBE_VORGABE_S))).isoformat()}

    def setzen(d):
        d[gruppe(modell)] = eintrag
    _aendern(setzen)
    return ziel.isoformat()


def probe_jetzt(modell: Optional[str]) -> bool:
    """True fuer genau einen Aufrufer je PROBE_S: Er versucht das angefragte Modell, obwohl die
    Gruppe vermerkt ist. Die naechste Probe wird dabei sofort weitergeschoben."""
    g = gruppe(modell)

    def pruefen(d):
        e = d.get(g)
        if not isinstance(e, dict):
            return False
        try:
            ab = datetime.fromisoformat(str(e.get("probe_ab")))
        except (TypeError, ValueError):
            ab = None
        jetzt = datetime.now().astimezone()
        if ab is not None and (ab if ab.tzinfo else ab.astimezone()) > jetzt:
            return False
        e["probe_ab"] = (jetzt.replace(microsecond=0) + timedelta(seconds=_sek(PROBE_ENV, PROBE_VORGABE_S))).isoformat()
        return True
    return bool(_aendern(pruefen))


def freigeben(modell: Optional[str]) -> bool:
    """Das angefragte Modell lief wieder: Vermerk der Gruppe loeschen. True, wenn einer stand."""
    g = gruppe(modell)

    def loeschen(d):
        return d.pop(g, None) is not None
    war = bool(_aendern(loeschen))
    if war:
        logger.warning("agy modell_rueckfall beendet: gruppe=%s wieder frei", g)
    return war


def stand() -> dict:
    """Fuer /ai/wege: konfigurierte Rueckfaelle und erschoepfte Gruppen."""
    jetzt = datetime.now().astimezone()
    gruppen = {}
    for g, e in _lesen().items():
        try:
            bis = datetime.fromisoformat(str((e or {}).get("bis")))
            if (bis if bis.tzinfo else bis.astimezone()) > jetzt:
                gruppen[g] = {"erschoepft_bis": bis.isoformat()}
        except (TypeError, ValueError):
            continue
    from ai.services import agy_fuellstand
    return {"rueckfall": plan(), "gruppen_erschoepft": gruppen, "untergrenze": untergrenzen(),
            "fuellstand": agy_fuellstand.stand()}
