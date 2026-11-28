"""Fassung einer Radiosendung (Projekt 32, Paket A6, Vertrag radio-schnitt-v2).

Läuft als eigener Prozess in /opt/api-ai/fassung-venv (numpy, torch, DeepFilterNet),
nicht im Dienst: api-ai selbst hat kein numpy. Aufruf:

    python radio_fassung.py --ein QUELLE --segmente SEG.json --aus FASSUNG.wav \
        --einstellungen '{"ziel_lufs": -23}' [--modell DIR]

Schreibt eine neue Datei mit gleicher Samplezahl, Abtastrate und Kanalzahl wie
die Quelle und gibt einen Bericht als JSON auf stdout aus. Exit 3, wenn der
Versatz gegen die Quelle an einer Messstelle mehr als ±1 Sample beträgt: dann
ist die Fassung verworfen (Datei gelöscht), denn die Wortanker der Abschrift
gelten nur für die Zeitachse der Quelle.

Kette (jede Stufe abschaltbar):
1. Entrauschen mit DeepFilterNet 3 (48 kHz, Verzögerung ausgeglichen), Stärke
   je Sprecher als Mischung trocken/nass (0 … 1).
2. Lautheit je Sprecher: integrierte Lautheit nach ITU-R BS.1770 über die
   Segmente des Sprechers, Verstärkung auf den Wert des Sprechers mit der
   meisten Sprechzeit, höchstens ±12 dB, 50 ms Übergänge.
3. Kompressor und De-Esser (ffmpeg acompressor, deesser: ohne Vorausschau).
4. Gesamtlautheit auf `ziel_lufs` (Vorgabe −23, EBU R128), danach Begrenzer
   (alimiter mit Laufzeitausgleich) nur, wenn der Spitzenwert über `max_peak_db`
   (Vorgabe −1 dBFS) liegt.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

VERSATZ_MAX = 1
UEBERGANG_S = 0.05
UEBERGANG_ENTRAUSCHEN_S = 0.2     # Übergang Sprache ↔ Musik/Atmo beim Entrauschen
SPRECHPAUSE_S = 4.0               # kürzere Lücken zwischen Sprache werden mit entrauscht
MAX_GAIN_DB = 12.0
# Feste Filter: die Anfrage wählt nur an/aus, nie den Filtertext (sonst ffmpeg-Einschleusung).
KOMPRESSOR = "acompressor=threshold=-20dB:ratio=2.5:attack=10:release=150:makeup=1"
DEESSER = "deesser=i=0.3:m=0.5:f=0.5"


# ── Ein- und Ausgabe ─────────────────────────────────────────────────────────

def _lauf(cmd: list[str], eingabe: bytes | None = None) -> bytes:
    r = subprocess.run(cmd, input=eingabe, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"{Path(cmd[0]).name}: {r.stderr.decode('utf-8', 'replace')[-400:]}")
    return r.stdout


def probe(pfad: Path) -> tuple[int, int]:
    out = _lauf(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                 "stream=sample_rate,channels", "-of", "json", str(pfad)])
    s = json.loads(out)["streams"][0]
    return int(s["sample_rate"]), int(s["channels"])


def lesen(pfad: Path, sr: int, kanaele: int) -> np.ndarray:
    """→ float32 [kanaele, samples] in der Abtastrate der Quelle."""
    roh = _lauf(["ffmpeg", "-v", "error", "-i", str(pfad), "-f", "f32le", "-acodec", "pcm_f32le",
                 "-ar", str(sr), "-ac", str(kanaele), "-"])
    return np.frombuffer(roh, dtype="<f4").reshape(-1, kanaele).T.copy()


def ffmpeg_filter(x: np.ndarray, sr: int, filt: str) -> np.ndarray:
    """Wendet einen ffmpeg-Filter auf float32 an und gibt gleich viele Samples zurück
    (fehlende hinten mit 0, überzählige weg; der Versatztest deckt eine Verschiebung auf)."""
    k, n = x.shape
    roh = _lauf(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", str(k), "-i", "-",
                 "-af", filt, "-f", "f32le", "-acodec", "pcm_f32le", "-"],
                eingabe=np.ascontiguousarray(x.T).astype("<f4").tobytes())
    y = np.frombuffer(roh, dtype="<f4").reshape(-1, k).T
    return _passend(y, n)


def _passend(y: np.ndarray, n: int) -> np.ndarray:
    if y.shape[1] >= n:
        return np.ascontiguousarray(y[:, :n])
    return np.concatenate([y, np.zeros((y.shape[0], n - y.shape[1]), dtype=y.dtype)], axis=1)


def schreiben(pfad: Path, x: np.ndarray, sr: int) -> None:
    import soundfile as sf
    sf.write(str(pfad), np.clip(x, -1.0, 1.0).T, sr, subtype="PCM_24")


# ── Lautheit nach ITU-R BS.1770-4 ────────────────────────────────────────────

def _k_koeffizienten(sr: int):
    """Die beiden Biquads der K-Gewichtung für beliebige Abtastraten (pyloudnorm-Herleitung)."""
    # Hochregal
    f0, g, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / sr)
    vh = 10 ** (g / 20)
    vb = vh ** 0.4996667741545416
    a0 = 1 + k / q + k * k
    b1 = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0]
    a1 = [1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    # Hochpass
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / sr)
    a0 = 1 + k / q + k * k
    b2 = [1.0, -2.0, 1.0]
    a2 = [1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    return (b1, a1), (b2, a2)


def k_gewichtet(x: np.ndarray, sr: int) -> np.ndarray:
    import torch
    import torchaudio.functional as F
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64))
    for b, a in _k_koeffizienten(sr):
        t = F.lfilter(t, torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64), clamp=False)
    return t.numpy()


def bloecke(xk: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Mittlere Leistung je 400-ms-Block (75 % Überlappung), summiert über Kanäle; und Blockanfänge."""
    n = xk.shape[1]
    lang, schritt = int(0.4 * sr), int(0.1 * sr)
    if n < lang:
        return np.zeros(0), np.zeros(0, dtype=np.int64)
    quad = np.cumsum(np.concatenate([np.zeros((xk.shape[0], 1)), xk * xk], axis=1), axis=1)
    anf = np.arange(0, n - lang + 1, schritt, dtype=np.int64)
    leistung = ((quad[:, anf + lang] - quad[:, anf]) / lang).sum(axis=0)
    return leistung, anf


def integriert(leistung: np.ndarray) -> float | None:
    """Integrierte Lautheit (LUFS) aus Blockleistungen mit absolutem und relativem Gate."""
    if leistung.size == 0:
        return None
    lk = -0.691 + 10 * np.log10(np.maximum(leistung, 1e-20))
    p = leistung[lk > -70]
    if p.size == 0:
        return None
    rel = -0.691 + 10 * math.log10(p.mean()) - 10
    p = leistung[(lk > -70) & (lk > rel)]
    return None if p.size == 0 else round(-0.691 + 10 * math.log10(p.mean()), 2)


def lufs(x: np.ndarray, sr: int) -> float | None:
    return integriert(bloecke(k_gewichtet(x, sr), sr)[0])


def lufs_ffmpeg(x: np.ndarray, sr: int) -> dict:
    """Gegenmessung mit ffmpeg ebur128 (eigenes Werkzeug, nicht meine Formel)."""
    import re
    k = x.shape[0]
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-f", "f32le", "-ar", str(sr), "-ac", str(k), "-i", "-",
                        "-af", "ebur128=peak=true", "-f", "null", "-"],
                       input=np.ascontiguousarray(x.T).astype("<f4").tobytes(), capture_output=True)
    t = r.stderr.decode("utf-8", "replace")
    t = t[t.rfind("Summary:"):]
    i = re.search(r"I:\s+(-?[\d.]+) LUFS", t)
    p = re.search(r"Peak:\s+(-?[\d.]+|-inf) dBFS", t)
    return {"lufs": float(i.group(1)) if i else None,
            "true_peak_db": (float(p.group(1)) if p and p.group(1) != "-inf" else None)}


def spitze_db(x: np.ndarray) -> float:
    m = float(np.max(np.abs(x))) if x.size else 0.0
    return round(20 * math.log10(m), 2) if m > 0 else -120.0


# ── Hüllkurven je Sprecher ───────────────────────────────────────────────────

def huelle(segmente: list[dict], werte: dict, n: int, sr: int, sonst: float,
           uebergang_s: float = None) -> np.ndarray:
    """Stückweise konstanter Wert je Sprecher, `sonst` außerhalb, weiche Übergänge (Vorgabe 50 ms)."""
    h = np.full(n, sonst, dtype=np.float32)
    for s in segmente:
        a, b = int(s["von_ms"] * sr / 1000), int(s["bis_ms"] * sr / 1000)
        if s["sprecher"] in werte and b > a:
            h[max(0, a):min(n, b)] = werte[s["sprecher"]]
    lang = max(1, int((UEBERGANG_S if uebergang_s is None else uebergang_s) * sr))
    kern = np.ones(lang, dtype=np.float64) / lang
    glatt = np.convolve(np.pad(h.astype(np.float64), (lang // 2, lang - 1 - lang // 2), mode="edge"), kern, "valid")
    return glatt.astype(np.float32)


def sprachbereiche(segmente: list[dict], pause_s: float = None) -> list[dict]:
    """Segmente, deren Lücke höchstens `pause_s` ist, werden überbrückt (die Lücke erbt den
    Sprecher davor). Für die Entrauschmaske, nicht für die Lautheit je Sprecher."""
    pause_ms = (SPRECHPAUSE_S if pause_s is None else pause_s) * 1000
    out: list[dict] = []
    for sg in sorted(segmente, key=lambda s: s["von_ms"]):
        if out and sg["von_ms"] - out[-1]["bis_ms"] <= pause_ms:
            out[-1]["bis_ms"] = max(out[-1]["bis_ms"], sg["von_ms"])
            out.append(dict(sg))
        else:
            out.append(dict(sg))
    return out


def sprecher_gain(xk: np.ndarray, sr: int, segmente: list[dict]) -> tuple[dict, dict]:
    """Lautheit je Sprecher (Blöcke ganz in seinen Segmenten) und Verstärkung in dB
    auf den Sprecher mit der meisten Sprechzeit."""
    leistung, anf = bloecke(xk, sr)
    lang = int(0.4 * sr)
    zeit: dict = {}
    marke = np.zeros(xk.shape[1], dtype=np.int32)
    ids = {}
    for s in segmente:
        i = ids.setdefault(s["sprecher"], len(ids) + 1)
        a, b = int(s["von_ms"] * sr / 1000), int(s["bis_ms"] * sr / 1000)
        marke[max(0, a):max(0, b)] = i
        zeit[s["sprecher"]] = zeit.get(s["sprecher"], 0) + max(0, s["bis_ms"] - s["von_ms"])
    laut = {}
    for name, i in ids.items():
        drin = (marke[anf] == i) & (marke[np.minimum(anf + lang - 1, len(marke) - 1)] == i)
        laut[name] = integriert(leistung[drin])
    gemessen = {k: v for k, v in laut.items() if v is not None}
    if not gemessen:
        return laut, {}
    bezug = max(gemessen, key=lambda k: zeit.get(k, 0))
    gain = {k: round(max(-MAX_GAIN_DB, min(MAX_GAIN_DB, gemessen[bezug] - v)), 2) for k, v in gemessen.items()}
    return laut, gain


# ── Versatz ──────────────────────────────────────────────────────────────────

def versatz(a: np.ndarray, b: np.ndarray, sr: int, stellen: int = 7, breite_s: float = 2.0,
            max_s: float = 0.05) -> list[int]:
    """Versatz von b gegen a in Samples an mehreren Stellen (Kreuzkorrelation per FFT).
    Stellen ohne Signal (unter −50 dBFS RMS) werden übersprungen und weiter gesucht."""
    n = min(len(a), len(b))
    w, m = int(breite_s * sr), int(max_s * sr)
    werte = []
    kandidaten = [int((k + 1) * n / (stellen * 3 + 1)) for k in range(stellen * 3)]
    for mitte in kandidaten:
        if len(werte) >= stellen:
            break
        s, e = mitte - w // 2, mitte + w // 2
        if s - m < 0 or e + m > n:
            continue
        ref = a[s:e].astype(np.float64)
        if np.sqrt(np.mean(ref * ref)) < 10 ** (-50 / 20):
            continue
        such = b[s - m:e + m].astype(np.float64)
        lang = 1 << int(math.ceil(math.log2(len(such) + len(ref))))
        korr = np.fft.irfft(np.fft.rfft(such, lang) * np.conj(np.fft.rfft(ref, lang)), lang)[:2 * m + 1]
        werte.append(int(np.argmax(korr)) - m)
    return werte


# ── Stufen ───────────────────────────────────────────────────────────────────

def entrauschen(x: np.ndarray, sr: int, modell: str | None, atten_lim_db: float | None) -> np.ndarray:
    import torch
    import torchaudio.functional as F
    from df.enhance import enhance, init_df
    m, zustand, _ = init_df(model_base_dir=modell, log_level="ERROR", log_file=None)
    df_sr = zustand.sr()
    t = torch.from_numpy(np.ascontiguousarray(x))
    if sr != df_sr:
        t = F.resample(t, sr, df_sr)
    teile = []
    stueck = df_sr * 600                      # 10-min-Stücke halten den Speicher klein
    ueber = df_sr * 2
    for a in range(0, t.shape[1], stueck):
        lo, hi = max(0, a - ueber), min(t.shape[1], a + stueck + ueber)
        y = enhance(m, zustand, t[:, lo:hi].contiguous(), pad=True, atten_lim_db=atten_lim_db)
        teile.append(y[:, a - lo:a - lo + min(stueck, t.shape[1] - a)])
    y = torch.cat(teile, dim=1)
    if sr != df_sr:
        y = F.resample(y, df_sr, sr)
    return _passend(y.numpy().astype(np.float32), x.shape[1])


def flicken(fassung: np.ndarray, original: np.ndarray, bereiche_ms: list, gain_db: float, sr: int,
            uebergang_s: float = 0.2) -> np.ndarray:
    """N5 Gegenprobe: Bereiche der Fassung durch das Original ersetzen (mit der Gesamtverstärkung
    der Sendung), weiche Übergänge. Gleiche Länge, keine Verschiebung."""
    n = fassung.shape[1]
    h = np.zeros(n, dtype=np.float32)
    for a, b in bereiche_ms:
        h[max(0, int(a * sr / 1000)):min(n, int(b * sr / 1000))] = 1.0
    lang = max(1, int(uebergang_s * sr))
    kern = np.ones(lang, dtype=np.float64) / lang
    h = np.convolve(np.pad(h.astype(np.float64), (lang // 2, lang - 1 - lang // 2), mode="edge"), kern,
                    "valid").astype(np.float32)
    o = _passend(original, n) * np.float32(10 ** (gain_db / 20))
    return (fassung * (1 - h) + o * h).astype(np.float32)


def main_flicken(arg) -> int:
    sr, k = probe(Path(arg.fassung))
    f = lesen(Path(arg.fassung), sr, k)
    o = lesen(Path(arg.ein), sr, k)
    auftrag = json.loads(arg.flicken)
    y = flicken(f, o, auftrag["bereiche"], float(auftrag["gain_db"]), sr)
    v = versatz(o.mean(axis=0), y.mean(axis=0), sr)
    ok = y.shape[1] == f.shape[1] and all(abs(x) <= VERSATZ_MAX for x in v)
    if ok:
        schreiben(Path(arg.aus), y, sr)
    print(json.dumps({"samples": int(y.shape[1]), "versatz_samples": v, "verworfen": not ok,
                      "nachher": {"lufs": lufs(y, sr), "ffmpeg": lufs_ffmpeg(y, sr)}}))
    return 0 if ok else 3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ein", required=True)
    ap.add_argument("--segmente")
    ap.add_argument("--aus", required=True)
    ap.add_argument("--einstellungen", default="{}")
    ap.add_argument("--modell", default=os.getenv("DFN_MODELL_DIR"))
    ap.add_argument("--flicken", help="N5: JSON {bereiche: [[von_ms, bis_ms]], gain_db}; --fassung nötig")
    ap.add_argument("--fassung")
    arg = ap.parse_args()
    if arg.flicken:
        return main_flicken(arg)
    e = json.loads(arg.einstellungen)
    segmente = json.loads(Path(arg.segmente).read_text(encoding="utf-8"))
    ein, aus = Path(arg.ein), Path(arg.aus)

    sr, kanaele = probe(ein)
    x0 = lesen(ein, sr, kanaele)
    n = x0.shape[1]
    bericht: dict = {"samples": n, "sample_rate": sr, "kanaele": kanaele, "stufen": []}
    bericht["vorher"] = {"lufs": lufs(x0, sr), "spitze_db": spitze_db(x0), "ffmpeg": lufs_ffmpeg(x0, sr)}
    x = x0

    en = e.get("entrauschen", {"an": True})
    if en and en.get("an", True):
        staerke = {k: float(max(0.0, min(1.0, v))) for k, v in (en.get("staerke") or {}).items()}
        vorgabe = float(max(0.0, min(1.0, en.get("staerke_vorgabe", 1.0))))
        nur_sprache = bool(en.get("nur_sprache", True))
        stufe = {"stufe": "entrauschen", "werkzeug": "DeepFilterNet3", "atten_lim_db": en.get("atten_lim_db"),
                 "staerke_vorgabe": vorgabe, "staerke": staerke, "nur_sprache": nur_sprache}
        if nur_sprache and not segmente:
            stufe["uebersprungen"] = "keine_sprachsegmente"     # nichts Bekanntes zu entrauschen
        else:
            nass = entrauschen(x, sr, arg.modell, en.get("atten_lim_db"))
            if nur_sprache:
                # #4289: DeepFilterNet hält Musik für Störung (Hoaxilla-Intro 0–24 s: −20 → −59 dBFS).
                # Nur in Sprechersegmenten der Abschrift, außerhalb bleibt der Ton trocken.
                # Sprechpausen bis SPRECHPAUSE_S zählen mit (sonst bleibt dort das Rauschen stehen);
                # Musikbetten und Jingles sind länger und bleiben trocken.
                werte = {sg["sprecher"]: staerke.get(sg["sprecher"], vorgabe) for sg in segmente}
                h = huelle(sprachbereiche(segmente), werte, n, sr, 0.0, UEBERGANG_ENTRAUSCHEN_S)
                stufe["sprachanteil"] = round(float((h > 0.5).mean()), 3)
                stufe["uebergang_s"] = UEBERGANG_ENTRAUSCHEN_S
            else:
                h = huelle(segmente, staerke, n, sr, vorgabe) if staerke else None
            x = (nass if h is None else x * (1 - h) + nass * h).astype(np.float32)
            del nass
        bericht["stufen"].append(stufe)

    hand = {k: float(v) for k, v in (e.get("lautstaerke_db") or {}).items()}
    if (e.get("lautheit_je_sprecher", True) or hand) and segmente:
        laut, gain = (sprecher_gain(k_gewichtet(x, sr), sr, segmente) if e.get("lautheit_je_sprecher", True)
                      else ({}, {}))
        gesamt = {k: round(gain.get(k, 0.0) + hand.get(k, 0.0), 2) for k in set(gain) | set(hand)}
        if gesamt:
            faktor = {k: 10 ** (v / 20) for k, v in gesamt.items()}
            x = (x * huelle(segmente, faktor, n, sr, 1.0)).astype(np.float32)
        bericht["stufen"].append({"stufe": "lautheit_je_sprecher", "lufs_vorher": laut, "gain_db": gain,
                                  "lautstaerke_db": hand, "gesamt_db": gesamt,
                                  "uebergang_s": UEBERGANG_S, "max_gain_db": MAX_GAIN_DB})

    kette = []
    if e.get("kompressor", True):
        kette.append(KOMPRESSOR)
    if e.get("deesser", True):
        kette.append(DEESSER)
    if kette:
        x = ffmpeg_filter(x, sr, ",".join(kette))
        bericht["stufen"].append({"stufe": "dynamik", "ffmpeg": ",".join(kette)})

    ziel = float(e.get("ziel_lufs", -23.0))
    max_peak = float(e.get("max_peak_db", -1.0))
    ist = lufs(x, sr)
    if ist is not None:
        x = (x * 10 ** ((ziel - ist) / 20)).astype(np.float32)
    begrenzt = False
    if spitze_db(x) > max_peak:
        lim = 10 ** (max_peak / 20)
        x = ffmpeg_filter(x, sr, f"alimiter=limit={lim:.6f}:level=false:attack=5:release=50:latency=1")
        begrenzt = True
    bericht["stufen"].append({"stufe": "gesamtlautheit", "ziel_lufs": ziel, "lufs_davor": ist,
                              "max_peak_db": max_peak, "begrenzer": begrenzt})

    a, b = x0.mean(axis=0), x.mean(axis=0)
    bericht["versatz_samples"] = versatz(a, b, sr)
    bericht["nachher"] = {"lufs": lufs(x, sr), "spitze_db": spitze_db(x), "ffmpeg": lufs_ffmpeg(x, sr)}
    bericht["samples_fassung"] = x.shape[1]
    ok = bool(bericht["versatz_samples"]) and all(abs(v) <= VERSATZ_MAX for v in bericht["versatz_samples"]) \
        and x.shape[1] == n
    bericht["verworfen"] = not ok
    if ok:
        schreiben(aus, x, sr)
    print(json.dumps(bericht, ensure_ascii=False))
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
