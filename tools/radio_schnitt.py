"""Schnitt einer Radiosendung (Projekt 32, Paket A7, Vertrag radio-schnitt-v2 Abschnitt 5).

Läuft wie tools/radio_fassung.py in FASSUNG_PYTHON (numpy, torch). Der Dienst hat
die Anker schon gegen die Abschrift geprüft und jede Grenze in Samples übersetzt;
hier wird nur noch im Ton gesucht, geprüft und geschnitten:

    python radio_schnitt.py --ton TON --auftraege A.json --aus SCHNITT.wav \
        --einstellungen '{"schwelle_db": -45, "blende_ms": 20, "ziel_lufs": -23}'

Eine Grenze im Auftrag ist eine von:
- {"modus": "fest", "punkt": s}               Sabrinas Grenze (hand: true), exakt, muss still sein
- {"modus": "naechste", "punkt": s, "max": m} Analyse-Grenze, höchstens m Samples zur nächsten Stille
- {"modus": "suche", "lo": a, "hi": b, "nominal": s}  Wortrand: stillste Stelle in [a, b]

Ein `kuerzen` ohne Hand-Grenze ist {"modus": "stille", "lo": a, "hi": b, "ziel": z}:
die längste Stille in der Lücke behält z Samples, je zur Hälfte an beiden Rändern.
Mit Hand-Grenze {"modus": "hand_von", "punkt": p, "laenge": L}: entfernt [p, p + L).

Exit 0: Datei geschrieben, Bericht auf stdout. Exit 4: Schnittfehler nach Vertrag
(kein_stiller_schnitt, grenze_nicht_still, ueberlappung) mit `eintraege`, keine Datei.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import radio_fassung as rf  # noqa: E402

FENSTER_S = 0.010
PEGEL_S = 1.5


class Rms:
    """RMS in dBFS über 10-ms-Fenster, zentriert auf jedes Sample (über die Summenspur)."""

    def __init__(self, mono: np.ndarray, sr: int):
        self.sr, self.n = sr, len(mono)
        self.halb = max(1, int(FENSTER_S * sr) // 2)
        self.cum = np.concatenate([[0.0], np.cumsum(mono.astype(np.float64) ** 2)])

    def db(self, punkte) -> np.ndarray:
        p = np.asarray(punkte, dtype=np.int64)
        a = np.clip(p - self.halb, 0, self.n)
        b = np.clip(p + self.halb, 0, self.n)
        laenge = np.maximum(b - a, 1)
        leistung = (self.cum[b] - self.cum[a]) / laenge
        return 10 * np.log10(np.maximum(leistung, 1e-12))


def _raster(lo: int, hi: int, sr: int) -> np.ndarray:
    """1-ms-Raster über [lo, hi]; leer, wenn hi < lo (nie ein Kandidat außerhalb)."""
    schritt = max(1, sr // 1000)
    lo = max(0, lo)
    if hi < lo:
        return np.zeros(0, dtype=np.int64)
    k = np.arange(lo, hi + 1, schritt, dtype=np.int64)
    return k if k[-1] == hi else np.append(k, np.int64(hi))


def _still_mit_blende(rms: Rms, kand: np.ndarray, schwelle: float, blende: int) -> np.ndarray:
    """Je Kandidat: liegt die ganze Blende (± blende Samples) unter der Schwelle?
    Geprüft in 10-ms-Fenstern im Abstand von 1 ms über [p − blende, p + blende]."""
    schritt = max(1, rms.sr // 1000)
    versatz = np.arange(-blende, blende + 1, schritt, dtype=np.int64)
    d = rms.db((kand[:, None] + versatz[None, :]).ravel()).reshape(len(kand), len(versatz))
    return d.max(axis=1) < schwelle


def grenze(g: dict, rms: Rms, schwelle: float, blende: int = 0) -> tuple[int | None, float | None, int, str | None]:
    """→ (sample, stille_db, verschoben, fehler).

    Vertrag v2 (Story 28.11. 12:08): gewählt wird die stille Stelle, die der angegebenen
    Grenze am nächsten liegt, nicht die stillste; sonst trifft der Schnitt den
    Verschluss eines Plosivs im Nachbarwort. Still heißt: die ganze Blende liegt
    unter der Schwelle. Bei gleichem Abstand gewinnt die Seite außerhalb des Worts."""
    if g["modus"] == "fest":
        p = int(g["punkt"])
        d = float(rms.db([p])[0])
        ok = bool(_still_mit_blende(rms, np.array([p], dtype=np.int64), schwelle, blende)[0])
        return (p, d, 0, None) if ok else (None, d, 0, "grenze_nicht_still")
    if g["modus"] == "naechste":
        p, m = int(g["punkt"]), int(g["max"])
        kand = _raster(max(0, p - m), min(rms.n, p + m), rms.sr)
        nominal, aussen = p, 0
    elif g["modus"] == "suche":
        kand = _raster(int(g["lo"]), int(g["hi"]), rms.sr)
        nominal, aussen = int(g["nominal"]), int(g.get("aussen", 0))
    else:
        raise ValueError(g["modus"])
    if kand.size == 0:
        return None, None, 0, "kein_stiller_schnitt"
    ok = _still_mit_blende(rms, kand, schwelle, blende)
    still = np.nonzero(ok)[0]
    if still.size == 0:
        return None, float(rms.db(kand).min()), 0, "kein_stiller_schnitt"
    abstand = np.abs(kand[still] - nominal).astype(np.float64)
    if aussen:                                       # −1: außen ist links, +1: rechts
        abstand -= 0.5 * (np.sign(kand[still] - nominal) == aussen)
    k = still[np.argmin(abstand)]
    return int(kand[k]), float(rms.db([kand[k]])[0]), int(kand[k] - nominal), None


def stille_luecke(a: dict, rms: Rms, schwelle: float) -> tuple[tuple | None, str | None]:
    """kuerzen ohne Hand: längste Stille in [lo, hi], behält `ziel` Samples."""
    kand = _raster(int(a["lo"]), int(a["hi"]), rms.sr)
    if kand.size == 0:
        return None, "kein_stiller_schnitt"
    still = rms.db(kand) < schwelle
    best, start, laenge = (0, 0), None, 0
    for k, s in enumerate(still):
        if s and start is None:
            start = k
        if (not s or k == len(still) - 1) and start is not None:
            ende = k if s else k - 1
            if ende - start > best[1] - best[0]:
                best = (start, ende)
            start = None
    s0, s1 = int(kand[best[0]]), int(kand[best[1]])
    ziel = int(a["ziel"])
    if s1 - s0 <= ziel:
        return None, "kein_stiller_schnitt"
    return (s0 + ziel // 2, s1 - (ziel - ziel // 2)), None


def pegel(rms: Rms, mono: np.ndarray, von: int, bis: int, schwelle: float) -> float | None:
    """Sprechpegel (RMS der Abschnitte über der Schwelle + 15 dB) in [von, bis)."""
    von, bis = max(0, von), min(len(mono), bis)
    if bis - von < rms.halb * 2:
        return None
    x = mono[von:bis].astype(np.float64)
    schritt = rms.halb * 2
    k = (len(x) // schritt) * schritt
    if k == 0:
        return None
    fen = 10 * np.log10(np.maximum((x[:k].reshape(-1, schritt) ** 2).mean(axis=1), 1e-12))
    aktiv = fen[fen > schwelle + 15]
    if aktiv.size == 0:
        return None
    return round(10 * math.log10(np.mean(10 ** (aktiv / 10))), 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ton", required=True)
    ap.add_argument("--auftraege", required=True)
    ap.add_argument("--aus", required=True)
    ap.add_argument("--einstellungen", default="{}")
    arg = ap.parse_args()
    e = json.loads(arg.einstellungen)
    schwelle = float(e.get("schwelle_db", -40.0))
    auftraege = json.loads(Path(arg.auftraege).read_text(encoding="utf-8"))
    sr, kanaele = rf.probe(Path(arg.ton))
    x = rf.lesen(Path(arg.ton), sr, kanaele)
    n = x.shape[1]
    mono = x.mean(axis=0)
    rms = Rms(mono, sr)
    blende = max(1, int(float(e.get("blende_ms", 20)) * sr / 1000))

    fehler, schnitte = [], []
    for a in auftraege:
        eid = a["eintrag_id"]
        if a["art"] == "kuerzen" and a.get("stille"):
            iv, f = stille_luecke(a["stille"], rms, schwelle)
            if f:
                fehler.append({"eintrag_id": eid, "grund": f, "schwelle_db": schwelle})
                continue
            punkte = [{"sample": p, "stille_db": round(float(rms.db([p])[0]), 1), "verschoben_samples": 0} for p in iv]
            if not _still_mit_blende(rms, np.array(iv, dtype=np.int64), schwelle, blende).all():
                fehler.append({"eintrag_id": eid, "grund": "kein_stiller_schnitt", "schwelle_db": schwelle})
                continue
            schnitte.append({"eintrag_id": eid, "start": iv[0], "ende": iv[1], "punkte": punkte})
            continue
        if a["art"] == "kuerzen" and a.get("hand_von"):
            hv = a["hand_von"]
            p0, p1 = int(hv["punkt"]), int(hv["punkt"]) + int(hv["laenge"])
            if p1 > int(hv["luecke_ende"]):
                fehler.append({"eintrag_id": eid, "grund": "anker_ausserhalb_luecke", "sample": p1})
                continue
            punkte, schlecht = [], None
            for p in (p0, p1):
                d = float(rms.db([p])[0])
                punkte.append({"sample": p, "stille_db": round(d, 1), "verschoben_samples": 0})
                if not _still_mit_blende(rms, np.array([p], dtype=np.int64), schwelle, blende)[0]:
                    schlecht = {"eintrag_id": eid, "grund": "grenze_nicht_still", "sample": p,
                                "pegel_db": round(d, 1), "schwelle_db": schwelle}
            if schlecht:
                fehler.append(schlecht)
                continue
            schnitte.append({"eintrag_id": eid, "start": p0, "ende": p1, "punkte": punkte})
            continue
        punkte, ok = [], True
        for seite in ("von", "bis"):
            s, d, versch, f = grenze(a[seite], rms, schwelle, blende)
            if f:
                eintrag = {"eintrag_id": eid, "grund": f, "seite": seite, "schwelle_db": schwelle}
                if f == "grenze_nicht_still":
                    eintrag.update(sample=int(a[seite]["punkt"]), pegel_db=round(d, 1))
                fehler.append(eintrag)
                ok = False
                break
            punkte.append({"sample": s, "stille_db": round(d, 1), "verschoben_samples": versch})
        if ok:
            if punkte[1]["sample"] <= punkte[0]["sample"]:
                fehler.append({"eintrag_id": eid, "grund": "kein_stiller_schnitt", "schwelle_db": schwelle})
                continue
            if a.get("wort") and a.get("abdeckung_min"):
                w0, w1 = int(a["wort"][0]), int(a["wort"][1])
                ueber = max(0, min(w1, punkte[1]["sample"]) - max(w0, punkte[0]["sample"]))
                deck = ueber / max(1, w1 - w0)
                if deck < float(a["abdeckung_min"]):
                    fehler.append({"eintrag_id": eid, "grund": "kein_stiller_schnitt", "schwelle_db": schwelle,
                                   "abdeckung": round(deck, 2), "abdeckung_min": a["abdeckung_min"],
                                   "hinweis": "Stille nur mitten im Wort: ein Schnitt dort ließe Reste hörbar"})
                    continue
            schnitte.append({"eintrag_id": eid, "start": punkte[0]["sample"], "ende": punkte[1]["sample"],
                             "punkte": punkte})

    schnitte.sort(key=lambda c: c["start"])
    for v, w in zip(schnitte, schnitte[1:]):
        if w["start"] < v["ende"] + 2 * blende:
            fehler.append({"eintrag_id": v["eintrag_id"], "grund": "ueberlappung", "mit": w["eintrag_id"]})
    if fehler:
        codes = sorted({f["grund"] for f in fehler})
        print(json.dumps({"error": codes[0] if len(codes) == 1 else "schnitt_fehler", "codes": codes,
                          "eintraege": fehler}, ensure_ascii=False))
        return 4

    # Rendern: behaltene Stücke, Blende aus/ein innerhalb der behaltenen Ränder
    stuecke, pos = [], 0
    for c in schnitte:
        stuecke.append((pos, c["start"]))
        pos = c["ende"]
    stuecke.append((pos, n))
    teile = []
    rampe_ein = np.linspace(0.0, 1.0, blende, dtype=np.float32)
    for k, (a, b) in enumerate(stuecke):
        t = x[:, a:b].copy()
        if k > 0 and t.shape[1]:
            m = min(blende, t.shape[1])
            t[:, :m] *= rampe_ein[:m]
        if k < len(stuecke) - 1 and t.shape[1]:
            m = min(blende, t.shape[1])
            t[:, -m:] *= rampe_ein[::-1][-m:] if m < blende else rampe_ein[::-1]
        teile.append(t)
    y = np.concatenate(teile, axis=1) if teile else x[:, :0]
    entfernt = sum(c["ende"] - c["start"] for c in schnitte)
    soll = n - entfernt

    ziel = e.get("ziel_lufs", -23.0)
    ist = rf.lufs(y, sr)
    if ziel is not None and ist is not None:
        y = (y * 10 ** ((float(ziel) - ist) / 20)).astype(np.float32)
    begrenzt = False
    max_peak = float(e.get("max_peak_db", -1.0))
    if rf.spitze_db(y) > max_peak:
        y = rf.ffmpeg_filter(y, sr, f"alimiter=limit={10 ** (max_peak / 20):.6f}:level=false:attack=5:release=50:latency=1")
        begrenzt = True

    # Messung je Schnittstelle (Pegel aus dem Ton vor dem Schnitt, Sprechpegel je 1,5 s)
    p_s = int(PEGEL_S * sr)
    messung = []
    for c in schnitte:
        vor = pegel(rms, mono, c["start"] - p_s, c["start"], schwelle)
        nach = pegel(rms, mono, c["ende"], c["ende"] + p_s, schwelle)
        for q in c["punkte"]:
            messung.append({"eintrag_id": c["eintrag_id"], **q, "pegel_vor_db": vor, "pegel_nach_db": nach})
    spruenge = [abs(m["pegel_vor_db"] - m["pegel_nach_db"]) for m in messung
                if m["pegel_vor_db"] is not None and m["pegel_nach_db"] is not None]
    if y.shape[1] != soll:
        print(json.dumps({"error": "schnitt_laenge_falsch", "soll": soll, "ist": int(y.shape[1])}))
        return 5
    rf.schreiben(Path(arg.aus), y, sr)
    print(json.dumps({
        "samples_quelle": n, "samples": int(y.shape[1]), "sample_rate": sr, "kanaele": kanaele,
        "dauer_s": round(y.shape[1] / sr, 3), "entfernt": {c["eintrag_id"]: [c["start"], c["ende"]] for c in schnitte},
        "messung": {"schwelle_db": schwelle, "anzahl": len(messung), "schnittstellen": messung,
                    "groesster_sprung_db": round(max(spruenge), 1) if spruenge else None},
        "lufs": rf.lufs(y, sr), "lufs_vor_ausgleich": ist, "ffmpeg": rf.lufs_ffmpeg(y, sr),
        "begrenzer": begrenzt, "blende_samples": blende,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
