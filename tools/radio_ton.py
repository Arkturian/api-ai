"""Tonanalyse einer Sendung (Projekt 32, Paket N3): Brouhaha und DNSMOS.

Läuft in TON_PYTHON (/opt/api-ai/ton-venv: torch, pyannote.audio, onnxruntime),
nicht im Dienst. Alex 28.11.: die Netze laufen in api-ai selbst, steuerbar je
Installation; Brouhaha (47 MB) und DNSMOS (1 MB) brauchen keinen eigenen Rechner.

    python radio_ton.py --ein DATEI --modelle DIR [--abschnitt_s 10]

Ausgabe (JSON auf stdout), nur Werte und ganze Millisekunden, kein Audio:
- `sprache`: Sprachbereiche [[von_ms, bis_ms], …] nach Brouhaha (vad ≥ 0,78)
- `abschnitte`: je Abschnitt von `abschnitt_s` Sekunden
  `{von_ms, bis_ms, pegel_db, sprachanteil, snr_db, c50_db, dnsmos}`;
  SNR und C50 sind der Median über die Sprachrahmen, `dnsmos` ({sig, bak, ovrl})
  nur, wenn der Abschnitt zu mindestens 50 % Sprache ist (Story 28.11.: DNSMOS
  auf Musik ist sinnlos, das Intro darf nie als „Ton unbrauchbar“ erscheinen).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ton import brouhaha, dnsmos  # noqa: E402

SR = 16000
MIN_SPRACHE_DNSMOS = 0.5


def lesen(pfad: str) -> np.ndarray:
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", pfad, "-ac", "1", "-ar", str(SR), "-f", "f32le",
                        "-acodec", "pcm_f32le", "-"], capture_output=True)
    if r.returncode != 0 or not r.stdout:
        raise SystemExit(json.dumps({"error": "audio_unlesbar"}))
    return np.frombuffer(r.stdout, dtype="<f4").copy()


def sprachbereiche(raster: list[dict]) -> list[list[int]]:
    out: list[list[int]] = []
    for z in raster:
        if not z["sprache"]:
            continue
        if out and z["von_ms"] <= out[-1][1]:
            out[-1][1] = z["bis_ms"]
        else:
            out.append([z["von_ms"], z["bis_ms"]])
    return out


def abschnitte(x: np.ndarray, raster: list[dict], fenster: list[dict], abschnitt_ms: int) -> list[dict]:
    dauer = len(x) * 1000 // SR
    out = []
    for a in range(0, dauer, abschnitt_ms):
        b = min(a + abschnitt_ms, dauer)
        seg = x[a * SR // 1000: b * SR // 1000]
        zellen = [z for z in raster if a <= z["von_ms"] < b]
        sp = [z for z in zellen if z["sprache"]]
        anteil = len(sp) / len(zellen) if zellen else 0.0
        e = {"von_ms": a, "bis_ms": b,
             "pegel_db": round(float(20 * np.log10(np.sqrt(np.mean(seg.astype(np.float64) ** 2)) + 1e-12)), 1),
             "sprachanteil": round(anteil, 3),
             "snr_db": round(float(np.median([z["snr_db"] for z in sp])), 1) if sp else None,
             "c50_db": round(float(np.median([z["c50_db"] for z in sp])), 1) if sp else None,
             "dnsmos": None}
        if anteil >= MIN_SPRACHE_DNSMOS:
            f = next((w for w in fenster if w["von_ms"] == a), None)
            if f:
                e["dnsmos"] = {k: f[k] for k in ("sig", "bak", "ovrl")}
        out.append(e)
    return out


def vergleichen(x: np.ndarray, ref: np.ndarray, abschnitt_ms: int) -> list[dict]:
    """Je Abschnitt Pegelunterschied (dB, x gegen ref) und Korrelation der Wellenform.
    Für die Gegenprobe in Nicht-Sprache: dort darf die Fassung den Ton nicht verändern."""
    n = min(len(x), len(ref))
    out = []
    for a in range(0, n * 1000 // SR, abschnitt_ms):
        i, j = a * SR // 1000, min(n, (a + abschnitt_ms) * SR // 1000)
        u, v = x[i:j].astype(np.float64), ref[i:j].astype(np.float64)
        eu, ev = float(np.sqrt(np.mean(u * u))), float(np.sqrt(np.mean(v * v)))
        korr = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))) if eu > 1e-6 and ev > 1e-6 else None
        out.append({"von_ms": a, "pegel_diff_db": round(20 * float(np.log10((eu + 1e-12) / (ev + 1e-12))), 2),
                    "korrelation": round(korr, 4) if korr is not None else None})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ein", required=True)
    ap.add_argument("--modelle", default=os.getenv("TON_MODELLE"))
    ap.add_argument("--abschnitt_s", type=float, default=10.0)
    ap.add_argument("--vergleich", help="Referenz (Original) für Pegel und Korrelation je Abschnitt")
    arg = ap.parse_args()
    if arg.modelle:
        os.environ["TON_MODELLE"] = arg.modelle
    x = lesen(arg.ein)
    import contextlib
    # pyannote schreibt Versionswarnungen auf stdout; stdout trägt nur das Ergebnis
    with contextlib.redirect_stdout(sys.stderr):
        t0 = time.monotonic()
        daten, start, schritt = brouhaha.rahmen(x)
        raster = brouhaha.verdichten(daten, start, schritt, len(x) * 1000 // SR)
        t1 = time.monotonic()
        fenster = dnsmos.bewerten(x, schritt_s=arg.abschnitt_s)
        t2 = time.monotonic()
    ab_ms = int(arg.abschnitt_s * 1000)
    abschn = abschnitte(x, raster, fenster, ab_ms)
    if arg.vergleich:
        ref = lesen(arg.vergleich)
        for e, v in zip(abschn, vergleichen(x, ref, ab_ms)):
            e["vergleich"] = {"pegel_diff_db": v["pegel_diff_db"], "korrelation": v["korrelation"]}
        del ref
    print(json.dumps({
        "dauer_ms": len(x) * 1000 // SR, "abschnitt_ms": ab_ms,
        "schwelle_sprache": brouhaha.SCHWELLE_SPRACHE, "min_sprache_dnsmos": MIN_SPRACHE_DNSMOS,
        "sprache": sprachbereiche(raster), "zusammenfassung": brouhaha.zusammenfassen(raster),
        "abschnitte": abschn,
        "laufzeit_ms": {"brouhaha": int((t1 - t0) * 1000), "dnsmos": int((t2 - t1) * 1000)},
        "geraet": str(brouhaha.geraet()),
        "modelle": {"brouhaha": "marianne-m/brouhaha-vad@9132cbe models/best", "dnsmos": "DNS-Challenge sig_bak_ovr.onnx"},
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
