"""Gegenprobe der Fassung (Projekt 32, N5): wird ein Abschnitt durch die Fassung schlechter
als im Original, bleibt er dort unbearbeitet und wird gemeldet.

Reines Python (der Dienst hat kein numpy); die Messwerte kommen aus tools/radio_ton.py:
- In Sprache (Original ≥ 50 % Sprache, beide mit DNSMOS): OVRL der Fassung mehr als
  GEGEN_OVRL_DELTA unter dem Original → `sprachqualitaet`.
- In Nicht-Sprache (Musik, Jingles, Atmo): die Fassung soll den Ton dort nicht verändern.
  Korrelation mit dem Original unter GEGEN_KORR_MIN → `veraendert`; Pegelunterschied mehr als
  GEGEN_PEGEL_DB neben dem üblichen Unterschied der Sendung (Median, Gesamtverstärkung) → `pegel`.

Kalibriert 28.11. an Hoaxilla: die alte Fassung -01 (Intro ausgelöscht) fällt durch, -02 nicht.
"""
from __future__ import annotations

from typing import Optional

# Abstand nach beiden Seiten (Hoaxilla 28.11.): -01 zerstört bis Korrelation 0,44, -02 hält ≥ 0,907;
# OVRL fällt bei -02 höchstens um 0,275.
GEGEN_OVRL_DELTA = 0.4
GEGEN_KORR_MIN = 0.8
GEGEN_PEGEL_DB = 6.0
MIN_SPRACHE = 0.5


def _median(werte: list) -> float:
    v = sorted(werte)
    if not v:
        return 0.0
    m = len(v) // 2
    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2


class RasterUngleich(ValueError):
    """Original und Fassung haben nicht dasselbe Abschnittsraster (Story-Codex 28.11.)."""


def pruefen(original: list[dict], fassung: list[dict]) -> dict:
    """original, fassung: `abschnitte` aus radio_ton (die Fassung mit `vergleich`).
    Verglichen wird nur bei identischem Raster [von_ms, bis_ms), sonst RasterUngleich: ein
    30-s-Original gegen 10-s-Fassung nahm vorher 30 s zurück, obwohl nur 10 s schlecht waren.
    → {schlechter: [{von_ms, bis_ms, grund, vorher, nachher}], pegel_ref_db, geprueft}"""
    ko = [(e["von_ms"], e["bis_ms"]) for e in original]
    kf = [(e["von_ms"], e["bis_ms"]) for e in fassung]
    if not ko or ko != kf:
        raise RasterUngleich("raster_ungleich")
    nach = {e["von_ms"]: e for e in fassung}
    diffs = [e["vergleich"]["pegel_diff_db"] for e in fassung if e.get("vergleich")]
    ref = _median(diffs)
    schlecht = []
    geprueft = 0
    for o in original:
        f = nach.get(o["von_ms"])
        if f is None:
            continue
        geprueft += 1
        if o.get("sprachanteil", 0) >= MIN_SPRACHE:
            vo, vf = (o.get("dnsmos") or {}).get("ovrl"), (f.get("dnsmos") or {}).get("ovrl")
            if vo is not None and vf is not None and vf < vo - GEGEN_OVRL_DELTA:
                schlecht.append({"von_ms": o["von_ms"], "bis_ms": o["bis_ms"], "grund": "sprachqualitaet",
                                 "vorher": {"ovrl": vo}, "nachher": {"ovrl": vf}})
            continue
        v = f.get("vergleich") or {}
        korr, pd = v.get("korrelation"), v.get("pegel_diff_db")
        grund: Optional[str] = None
        if korr is not None and korr < GEGEN_KORR_MIN:
            grund = "veraendert"
        elif pd is not None and abs(pd - ref) > GEGEN_PEGEL_DB:
            grund = "pegel"
        if grund:
            schlecht.append({"von_ms": o["von_ms"], "bis_ms": o["bis_ms"], "grund": grund,
                             "vorher": {"pegel_db": o.get("pegel_db")},
                             "nachher": {"pegel_db": f.get("pegel_db"), "korrelation": korr,
                                         "pegel_diff_db": pd}})
    return {"schlechter": schlecht, "pegel_ref_db": round(ref, 2), "geprueft": geprueft}


def bereiche(schlechter: list[dict]) -> list[list[int]]:
    """Zusammenhängende Bereiche [[von_ms, bis_ms], …] zum Zurücknehmen."""
    out: list[list[int]] = []
    for s in sorted(schlechter, key=lambda x: x["von_ms"]):
        if out and s["von_ms"] <= out[-1][1]:
            out[-1][1] = max(out[-1][1], s["bis_ms"])
        else:
            out.append([s["von_ms"], s["bis_ms"]])
    return out
