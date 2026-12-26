#!/usr/bin/env python3
"""#8682: Taegliche Probe der Abo-Wege der Kette, die laenger niemand gebraucht hat.

Ein hinterer Weg der Kette (am Kern Claude) laeuft nur, wenn die Wege davor leer sind. Laeuft
seine Anmeldung ab, merkt es sonst erst der, der ihn braucht. Darum bekommt jeder Weg ohne
Erfolg in den letzten 24 Stunden einen kurzen Aufruf ueber `/ai/kette` mit `nur_wege`, also
auf dem Pfad, den auch die Dienste nehmen. Wege mit frischem Erfolg kosten nichts.

Welche Wege die Instanz fuehrt, sagt sie selbst: 403 `weg_nicht_freigegeben`, ohne Modellaufruf.
Der bezahlte Weg `openai_schluessel` wird nie probiert.

Exit 0: jeder Weg antwortet oder hat nur sein Kontingent verbraucht. Exit 1: mindestens ein Weg
nicht; die Unit scheitert, und `OnFailure` meldet es. Ausgegeben werden nur feste Codes.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

WEGE = ("agy", "codex", "claude")
FRISCH = timedelta(hours=24)
BUDGET_S = 45


def zuletzt_gut(weg: str, jetzt: datetime) -> bool:
    """Letzter gebuchter Ausgang war ein Erfolg und ist juenger als 24 h."""
    pfad = Path(os.getenv("VERBRAUCH_DIR") or "/var/lib/api-ai/verbrauch") / f"ki_weg_{weg}.json"
    try:
        a = json.loads(pfad.read_text())
        return a["art"] == "ok" and jetzt - datetime.fromisoformat(a["letzter_erfolg"]) < FRISCH
    except (OSError, ValueError, KeyError, TypeError):
        return False                       # unbekannt heisst: probieren


def rufen(weg: str) -> tuple[int, dict]:
    basis = os.getenv("API_AI_URL") or "http://127.0.0.1:8000"
    kopf = {"Content-Type": "application/json", "X-Agent-Name": "api-ai-wegprobe"}
    if os.getenv("API_ACCESS_KEY"):
        kopf["X-API-KEY"] = os.environ["API_ACCESS_KEY"]
    rumpf = {"prompt": "Antworte nur mit OK.", "wege": [{"weg": weg}], "nur_wege": True, "budget_s": BUDGET_S}
    anfrage = urllib.request.Request(f"{basis}/ai/kette", json.dumps(rumpf).encode(), kopf)
    try:
        with urllib.request.urlopen(anfrage, timeout=BUDGET_S + 10) as r:
            return r.status, {}
    except urllib.error.HTTPError as e:
        try:
            d = json.loads(e.read()).get("detail")
        except (ValueError, AttributeError):
            d = None
        return e.code, d if isinstance(d, dict) else {}
    except OSError as e:
        return 0, {"error": type(e).__name__}


def urteil(status: int, detail: dict) -> tuple[Optional[bool], str]:
    """(True gut | False melden | None Weg gehoert nicht zur Kette, Kurztext)."""
    code = str(detail.get("error") or "ohne_code")
    if status == 200:
        return True, "antwortet"
    if (status, code) in ((403, "weg_nicht_freigegeben"), (503, "kette_aus")):
        return None, "nicht in KI_KETTE"
    if (status, code) == (429, "kontingent"):
        return True, "Kontingent leer, Anmeldung gilt"
    if (status, code) == (503, "cli_fehlt"):
        return False, "nicht angemeldet oder CLI fehlt"
    return False, f"antwortet nicht (HTTP {status}, {code})"


def main() -> int:
    jetzt, schlecht = datetime.now().astimezone(), []
    for weg in WEGE:
        if zuletzt_gut(weg, jetzt):
            print(f"kette-wege: {weg} hatte in den letzten 24 h Erfolg")
            continue
        gut, text = urteil(*rufen(weg))
        print(f"kette-wege: {weg} {text}")
        if gut is False:
            schlecht.append(weg)
    if schlecht:
        print(f"kette-wege: FEHLER, Ersatzweg {', '.join(schlecht)} faellt aus. Zustaendig: AiApi, "
              "Hilfe in docs/INSTANZ.md (#8682)", file=sys.stderr)
    return 1 if schlecht else 0


if __name__ == "__main__":
    sys.exit(main())
