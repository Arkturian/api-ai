"""Forced Aligner: legt bekannte Wörter (aus der Abschrift) aufs Signal.

Modell wav2vec2-large-xlsr-53-german (jonatasgrosman, Apache-2.0), CTC. Emissionen
auf MPS bzw. CPU, der Viterbi-Abgleich (`torchaudio.functional.forced_align`) auf
der CPU. Eingabe sind die Wörter, Ausgabe je Wort Anfang und Ende in ganzen
Millisekunden relativ zum Abschnitt, oder `null`, wenn das Wort keine
ausrichtbaren Zeichen hat. Kein Text im Log.
"""
from __future__ import annotations

import os
import threading
import unicodedata
from pathlib import Path
from typing import Optional

import numpy as np

SR = 16000
_lock = threading.Lock()
_modell = None


def modell_pfad() -> Path:
    return Path(os.getenv("TON_MODELLE", "modelle/gewichte")) / "aligner" / "wav2vec2-large-xlsr-53-german"


def laden():
    global _modell
    with _lock:
        if _modell is None:
            import torch
            from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
            from .brouhaha import geraet
            p = Wav2Vec2Processor.from_pretrained(str(modell_pfad()))
            m = Wav2Vec2ForCTC.from_pretrained(str(modell_pfad())).eval().to(geraet())
            torch.set_grad_enabled(False)
            _modell = (p, m)
        return _modell


def _norm(w: str, vokabular: dict) -> str:
    w = unicodedata.normalize("NFC", w.lower())
    return "".join(c for c in w if c in vokabular)


def ausrichten(x: np.ndarray, woerter: list[str], modell=None) -> list[Optional[dict]]:
    import torch
    import torchaudio.functional as F
    proc, m = modell or laden()
    vok = proc.tokenizer.get_vocab()
    trenner = vok.get("|")
    blank = proc.tokenizer.pad_token_id
    eingabe = proc(x, sampling_rate=SR, return_tensors="pt").input_values.to(next(m.parameters()).device)
    with torch.inference_mode():
        logits = m(eingabe).logits
    em = torch.log_softmax(logits.float(), dim=-1).cpu()
    rahmen_s = len(x) / SR / em.shape[1]
    tok, zuord = [], []
    for k, w in enumerate(woerter):
        n = _norm(w, vok)
        if not n:
            continue
        if tok and trenner is not None:
            tok.append(trenner)
            zuord.append(None)
        for c in n:
            tok.append(vok[c])
            zuord.append(k)
    if not tok or len(tok) > em.shape[1]:
        return [None] * len(woerter)
    ziele = torch.tensor([tok], dtype=torch.int32)
    pfad, werte = F.forced_align(em, ziele, blank=blank)
    spans = F.merge_tokens(pfad[0], werte[0].exp(), blank=blank)    # eine Spanne je Zielzeichen, in Reihenfolge
    spannen: dict = {}
    for ti, sp in enumerate(spans):
        k = zuord[ti] if ti < len(zuord) else None
        if k is None:
            continue
        a, b = spannen.get(k, (sp.start, sp.end))
        spannen[k] = (min(a, sp.start), max(b, sp.end))
    return [{"von_ms": int(round(spannen[k][0] * rahmen_s * 1000)),
             "bis_ms": int(round(spannen[k][1] * rahmen_s * 1000))} if k in spannen else None
            for k in range(len(woerter))]
