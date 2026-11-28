"""Rechenprozess für die Abschrift (Projekt 32, A9): legt die Wörter aufs Signal.

whisper-1 gibt Wortzeiten, die bei Fülllauten 300–400 ms lang sind und Stille mit
einschließen („schneidet zu viel weg“, Alex 28.11.). Der Forced Aligner
wav2vec2-large-xlsr-53-german (Apache-2.0, Revision 4b8a0295) misst die hörbare
Spanne: Hoaxilla 28.11. „äh“ 60–240 ms, saubere Schnitte 6 von 11 statt 3 von 11,
alle Nachbarwörter heil.

Läuft in TON_PYTHON (torch, transformers). Eingabe: Ton und die zusammengeführten
Wörter der Abschrift. Ausgabe als letzte Zeile auf stdout:
{"woerter": [{"i", "start_ms", "ende_ms"} | null …], "ausgerichtet", "behalten", "abweichend",
 "gruppen", "sekunden"}
`null` heißt: whisper-Zeit behalten (keine ausrichtbaren Zeichen, z. B. „40.“, oder die
Ausrichtung lag mehr als ABWEICHUNG_MS neben der whisper-Spanne). Kein Text im Log.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

GRUPPE_MS = 30_000          # Länge eines Ausrichtungsabschnitts (Emissionen ~1500 Rahmen)
RAND_MS = 300               # Ton vor dem ersten und nach dem letzten Wort einer Gruppe
ABWEICHUNG_MS = 1_500       # weiter daneben: whisper behalten, die Ausrichtung ist verrutscht


def gruppen(woerter: list[dict], gruppe_ms: int = GRUPPE_MS) -> list[list[int]]:
    """Indizes in Gruppen von höchstens gruppe_ms; getrennt an der größten Lücke der
    zweiten Gruppenhälfte, damit kein Wort an einer Abschnittsgrenze zerschnitten wird."""
    out: list[list[int]] = []
    cur: list[int] = []
    for i, w in enumerate(woerter):
        if cur and w["ende_ms"] - woerter[cur[0]]["start_ms"] > gruppe_ms:
            h = len(cur) // 2
            if len(cur) >= 2:
                j = max(range(h, len(cur)), key=lambda k: (woerter[cur[k + 1]]["start_ms"] if k + 1 < len(cur)
                                                            else w["start_ms"]) - woerter[cur[k]]["ende_ms"])
            else:
                j = 0
            out.append(cur[:j + 1])
            cur = cur[j + 1:]
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def ausschnitt(woerter: list[dict], g: list[int], dauer_ms: int) -> tuple[int, int]:
    """[von_ms, bis_ms] einer Gruppe: RAND_MS, aber höchstens bis zur Mitte der Lücke zum Nachbarn."""
    a, b = woerter[g[0]], woerter[g[-1]]
    links = woerter[g[0] - 1]["ende_ms"] if g[0] > 0 else 0
    rechts = woerter[g[-1] + 1]["start_ms"] if g[-1] + 1 < len(woerter) else dauer_ms
    von = max(0, a["start_ms"] - RAND_MS, (links + a["start_ms"]) // 2 if g[0] > 0 else 0)
    bis = min(dauer_ms, b["ende_ms"] + RAND_MS, (b["ende_ms"] + rechts) // 2 if g[-1] + 1 < len(woerter) else dauer_ms)
    return von, max(bis, von + 200)


def plausibel(w: dict, s: int, e: int) -> bool:
    return e > s and abs(s - w["start_ms"]) <= ABWEICHUNG_MS and abs(e - w["ende_ms"]) <= ABWEICHUNG_MS


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ein", required=True)
    ap.add_argument("--woerter", required=True, help="JSON-Datei: Liste {wort, start_ms, ende_ms}")
    ap.add_argument("--modelle", required=True)
    a = ap.parse_args()
    os.environ["TON_MODELLE"] = a.modelle
    t0 = time.time()
    with contextlib.redirect_stdout(sys.stderr):      # Bibliotheken schreiben Warnungen auf stdout
        import torch
        torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "4")))
        from radio_ton import SR, lesen
        from ton import ausrichten as al
        woerter = json.loads(Path(a.woerter).read_text(encoding="utf-8"))
        x = lesen(a.ein)
        dauer_ms = int(len(x) * 1000 // SR)
        modell = al.laden()
        neu: list = [None] * len(woerter)
        abweichend = 0
        gs = gruppen(woerter)
        for g in gs:
            von, bis = ausschnitt(woerter, g, dauer_ms)
            spans = al.ausrichten(x[von * SR // 1000:bis * SR // 1000], [woerter[i]["wort"] for i in g], modell)
            for i, sp in zip(g, spans):
                if sp is None:
                    continue
                s, e = von + sp["von_ms"], von + sp["bis_ms"]
                if plausibel(woerter[i], s, e):
                    neu[i] = {"i": i, "start_ms": s, "ende_ms": e}
                else:
                    abweichend += 1
    n = sum(1 for v in neu if v)
    print(json.dumps({"woerter": neu, "ausgerichtet": n, "behalten": len(woerter) - n, "abweichend": abweichend,
                      "gruppen": len(gs), "sekunden": round(time.time() - t0, 1)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
