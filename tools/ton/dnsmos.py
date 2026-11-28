"""DNSMOS P.835 (Microsoft DNS Challenge, CC-BY 4.0): SIG, BAK, OVRL in Fenstern von 9,01 s.

Rechenweg wie `DNSMOS/dnsmos_local.py` (Schrittweite 1 s, nicht personalisierte
Polynome). Kurze Abschnitte werden wie dort durch Wiederholen verlängert.
Läuft auf der CPU (onnxruntime), auch als Rückfall auf arkserver.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np

SR = 16000
EINGABE_S = 9.01
_P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
_P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
_P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])

_lock = threading.Lock()
_sitzung = None


def modell_pfad() -> Path:
    return Path(os.getenv("TON_MODELLE", "modelle/gewichte")) / "dnsmos" / "sig_bak_ovr.onnx"


def laden():
    global _sitzung
    with _lock:
        if _sitzung is None:
            import onnxruntime as ort
            opt = ort.SessionOptions()
            opt.intra_op_num_threads = int(os.getenv("TON_CPU_THREADS", "4"))
            _sitzung = ort.InferenceSession(str(modell_pfad()), opt, providers=["CPUExecutionProvider"])
        return _sitzung


def bewerten(x: np.ndarray, sitzung=None, schritt_s: float = 1.0) -> list[dict]:
    """→ je Fenster {von_ms, bis_ms, sig, bak, ovrl} (Fenster 9,01 s, Schritt `schritt_s`;
    1 s wie im Original, 10 s für ganze Sendungen)."""
    s = sitzung or laden()
    laenge = int(EINGABE_S * SR)
    a = x
    while len(a) < laenge:
        a = np.append(a, a)
    hop = int(schritt_s * SR)
    out = []
    for anf in range(0, max(1, len(a) - laenge + 1), hop):
        if anf >= len(x):
            break
        seg = a[anf: anf + laenge].astype("float32")
        if len(seg) < laenge:
            break
        sig, bak, ovr = s.run(None, {"input_1": seg[np.newaxis, :]})[0][0]
        out.append({"von_ms": anf * 1000 // SR, "bis_ms": min(len(x), anf + laenge) * 1000 // SR,
                    "sig": round(float(_P_SIG(sig)), 3), "bak": round(float(_P_BAK(bak)), 3),
                    "ovrl": round(float(_P_OVR(ovr)), 3)})
    return out
