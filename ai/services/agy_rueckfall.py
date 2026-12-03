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
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger("api-ai.agy_rueckfall")

ENV = "AGY_RUECKFALL"
OHNE_BIS_ENV = "AGY_RUECKFALL_OHNE_BIS_S"
OHNE_BIS_VORGABE_S = 3600
_EFFORTS = ("low", "medium", "high")
_SLUG = re.compile(r"[a-z0-9][a-z0-9.-]{1,79}")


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
        gut = [x.strip() for x in liste if isinstance(x, str) and _SLUG.fullmatch(x.strip().replace("{effort}", "low"))]
        if gut:
            out[str(k).strip().lower()] = gut
    return out


def ziele(modell: Optional[str], prompt_effort: Optional[str] = None) -> List[str]:
    """Rueckfallmodelle fuer dieses Modell, in Reihenfolge; nie das angefragte selbst."""
    g = gruppe(modell)
    e = effort(modell, prompt_effort)
    selbst = (modell or "").strip().lower()
    return [z.replace("{effort}", e) for z in plan().get(g, []) if z.replace("{effort}", e).lower() != selbst]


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


def vermerken(modell: Optional[str], bis: Optional[str]) -> str:
    """Gruppe bis `bis` (sonst jetzt + Vorgabe) als erschoepft vermerken. Gibt das bis zurueck."""
    if not bis:
        try:
            sek = max(60, int(os.getenv(OHNE_BIS_ENV) or OHNE_BIS_VORGABE_S))
        except ValueError:
            sek = OHNE_BIS_VORGABE_S
        bis = (datetime.now().astimezone().replace(microsecond=0) + timedelta(seconds=sek)).isoformat()
    p = _pfad()
    tmp = None
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(p.parent / ".agy_gruppen.lock", os.O_RDWR | os.O_CREAT, 0o600)
        with os.fdopen(fd, "r+") as sperre:
            fcntl.flock(sperre, fcntl.LOCK_EX)
            d = _lesen()
            d[gruppe(modell)] = {"bis": bis, "seit": datetime.now().astimezone().isoformat(timespec="seconds")}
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
    return bis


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
    return {"rueckfall": plan(), "gruppen_erschoepft": gruppen}
