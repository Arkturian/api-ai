"""Brouhaha (Lavechin, Métais u. a., MIT): je Rahmen Sprachwahrscheinlichkeit, SNR (dB)
und Hall C50 (dB). Gewichte aus dem Autoren-Repo (models/best, fester Stand), nicht
vom gesperrten Hugging-Face-Eintrag. Auf studio MPS, sonst CPU.

Ausgabe auf ein 100-ms-Raster verdichtet: Werte und ganze Millisekunden, kein Audio.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np

SR = 16000
SCHWELLE_SPRACHE = 0.78          # onset/offset der Brouhaha-Pipeline (default_parameters)
RASTER_MS = 100

_lock = threading.Lock()
_inferenz = None


def modell_pfad() -> Path:
    return Path(os.getenv("TON_MODELLE", "modelle/gewichte")) / "brouhaha" / "best.ckpt"


def geraet():
    import torch
    if os.getenv("TON_GERAET"):
        return torch.device(os.environ["TON_GERAET"])
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def laden():
    global _inferenz
    with _lock:
        if _inferenz is None:
            from pyannote.audio import Model
            from brouhaha.inference import BrouhahaInference
            m = Model.from_pretrained(str(modell_pfad()), strict=False)
            m.to(geraet())
            _inferenz = BrouhahaInference(m)
        return _inferenz


def rahmen(x: np.ndarray, inferenz=None) -> tuple[np.ndarray, float, float]:
    """→ (daten [n, 3] = vad, snr, c50; Start des ersten Rahmens in s; Schritt in s)."""
    import torch
    inf = inferenz or laden()
    swf = inf({"waveform": torch.from_numpy(x[np.newaxis, :].astype("float32")), "sample_rate": SR})
    fenster = swf.sliding_window
    return np.asarray(swf.data, dtype=np.float32), float(fenster.start + fenster.duration / 2), float(fenster.step)


def verdichten(daten: np.ndarray, start_s: float, schritt_s: float, dauer_ms: int,
               raster_ms: int = RASTER_MS) -> list[dict]:
    """Rahmenwerte auf ein festes Raster: je Zelle Mittel von vad, snr, c50 über die
    Rahmen, deren Mitte in der Zelle liegt; `sprache` = vad ≥ Schwelle."""
    mitte_ms = (start_s + np.arange(len(daten)) * schritt_s) * 1000
    out = []
    for a in range(0, max(dauer_ms, 1), raster_ms):
        sel = (mitte_ms >= a) & (mitte_ms < a + raster_ms)
        if not sel.any():
            continue
        v, s, c = daten[sel].mean(axis=0)
        out.append({"von_ms": int(a), "bis_ms": int(min(a + raster_ms, dauer_ms)),
                    "vad": round(float(v), 3), "sprache": bool(v >= SCHWELLE_SPRACHE),
                    "snr_db": round(float(s), 1), "c50_db": round(float(c), 1)})
    return out


def zusammenfassen(raster: list[dict]) -> dict:
    """Mittelwerte über die Sprachzellen (SNR und C50 sind nur in Sprache sinnvoll)."""
    sp = [r for r in raster if r["sprache"]]
    if not sp:
        return {"sprachanteil": 0.0, "snr_db": None, "c50_db": None}
    return {"sprachanteil": round(len(sp) / len(raster), 3),
            "snr_db": round(float(np.median([r["snr_db"] for r in sp])), 1),
            "c50_db": round(float(np.median([r["c50_db"] for r in sp])), 1)}
