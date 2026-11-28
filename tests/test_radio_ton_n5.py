"""Projekt 32, Paket N5: Tonqualität als Markierung und Gegenprobe der Fassung.

Ziel: Markierung `tonqualitaet` (Stufe 2) nur in Sprache mit Wörtern, ausgelöst von DNSMOS
OVRL < 2,0 oder Hall C50 < 30 dB, mit Begründung in einfachen Worten; Gegenprobe meldet
Abschnitte, die durch die Fassung schlechter werden (Sprache: OVRL fällt > 0,3; Nicht-Sprache:
Korrelation < 0,9 oder Pegel > 6 dB neben dem üblichen Unterschied).
Gegenfälle: Musikbett mit Ansage, Abschnitt ohne Wörter, Brouhaha-SNR allein, Gesamtverstärkung."""
import pytest

from ai.services import ton_gegenprobe as tg
from ai.services import vorschlaege as vs


def _w(i, wort, s, e):
    return {"i": i, "wort": wort, "start_ms": s, "ende_ms": e, "sprecher": "S1", "sicher": True}


WOERTER = [_w(k, f"w{k}", k * 1000, k * 1000 + 800) for k in range(60)]      # ein Wort je Sekunde


def _ab(von, sprache=1.0, ovrl=3.2, snr=35.0, c50=58.0, pegel=-22.0, vgl=None):
    e = {"von_ms": von, "bis_ms": von + 10000, "pegel_db": pegel, "sprachanteil": sprache,
         "snr_db": snr if sprache > 0 else None, "c50_db": c50 if sprache > 0 else None,
         "dnsmos": {"sig": 3.5, "bak": 3.5, "ovrl": ovrl} if sprache >= 0.5 else None}
    if vgl:
        e["vergleich"] = {"pegel_diff_db": vgl[0], "korrelation": vgl[1]}
    return e


def test_markierung_hall_und_rauschen_mit_begruendung():
    ab = [_ab(0), _ab(10000, c50=-3.0, ovrl=1.1), _ab(20000, c50=-2.0, ovrl=1.2), _ab(30000, snr=8.0, ovrl=1.9),
          _ab(40000)]
    e = vs.tonqualitaet_eintraege(ab, WOERTER, [])
    assert [(x["von"]["word_index"], x["bis"]["word_index"], x["gruende"]) for x in e] == \
        [(10, 39, ["hall", "rauschen"])]                                    # 10–40 s zusammengelegt
    assert e[0]["begruendung"] == "Starker Hall und starkes Rauschen im Hintergrund, Sprache schwer verständlich"
    assert e[0]["art"] == "markierung" and e[0]["werte"] == {"snr_db": 8.0, "c50_db": -3.0, "ovrl": 1.1}


def test_keine_markierung_fuer_musik_stille_und_snr_allein():
    ab = [_ab(0, sprache=0.6, ovrl=1.1, snr=10.0),          # Ansage über Musikbett (Hoaxilla 480 s)
          _ab(10000, sprache=0.0),                           # reine Musik
          _ab(20000, snr=8.8, ovrl=2.5),                     # Brouhaha-SNR allein (Hoaxilla 690 s)
          _ab(30000, ovrl=2.19)]                             # schwächster saubere Sprachabschnitt
    assert vs.tonqualitaet_eintraege(ab, WOERTER, []) == []
    wenige = [w for w in WOERTER if not 10000 <= w["start_ms"] < 20000 or w["start_ms"] < 13000]   # 3 Wörter
    assert vs.tonqualitaet_eintraege([_ab(10000, ovrl=1.1)], wenige, []) == []


def test_ovrl_allein_heisst_tonqualitaet():
    e = vs.tonqualitaet_eintraege([_ab(0, ovrl=1.5)], WOERTER, [])
    assert e[0]["gruende"] == ["qualitaet"] and e[0]["begruendung"].startswith("Verzerrter oder dumpfer Ton")


def test_gegenprobe_lehnt_ausgeloeschtes_intro_ab():
    """Hoaxilla -01: Intro (Musik) 12 dB leiser und zerlegt, Sprache besser als im Original."""
    o = [_ab(0, sprache=0.0, pegel=-16.7), _ab(10000, sprache=0.2, pegel=-16.7), _ab(20000, ovrl=2.7),
         _ab(30000, ovrl=3.2)]
    f = [_ab(0, sprache=0.0, pegel=-29.2, vgl=(-12.5, 0.30)), _ab(10000, sprache=0.3, pegel=-28.6, vgl=(-11.9, 0.41)),
         _ab(20000, ovrl=3.4, vgl=(-0.3, 0.7)), _ab(30000, ovrl=3.4, vgl=(1.2, 0.8))]
    erg = tg.pruefen(o, f)
    assert [(s["von_ms"], s["grund"]) for s in erg["schlechter"]] == [(0, "veraendert"), (10000, "veraendert")]
    assert tg.bereiche(erg["schlechter"]) == [[0, 20000]]


def test_gegenprobe_laesst_gute_fassung_durch():
    """Hoaxilla -02: Intro unverändert (nur Gesamtverstärkung), Sprache etwas besser."""
    o = [_ab(0, sprache=0.0), _ab(10000, sprache=0.0), _ab(20000, ovrl=2.7)] + [_ab(k * 10000, ovrl=3.1) for k in range(3, 9)]
    # Gesamtverstärkung +7 dB (leises Original auf −23 LUFS gehoben): kein Pegelfehler
    f = [_ab(0, sprache=0.0, vgl=(7.0, 0.99)), _ab(10000, sprache=0.0, vgl=(7.1, 0.99)), _ab(20000, ovrl=2.6, vgl=(7.0, 0.8))] \
        + [_ab(k * 10000, ovrl=3.3, vgl=(7.0, 0.7)) for k in range(3, 9)]
    erg = tg.pruefen(o, f)
    assert erg["schlechter"] == [] and erg["pegel_ref_db"] == 7.0


def test_gegenprobe_sprache_und_pegel():
    o = [_ab(0, ovrl=3.2), _ab(10000, sprache=0.0), _ab(20000, sprache=0.0), _ab(30000, sprache=0.0)]
    f = [_ab(0, ovrl=2.7, vgl=(0, 0.6)), _ab(10000, sprache=0.0, vgl=(-7.5, 0.95)), _ab(20000, sprache=0.0, vgl=(0, 0.95)),
         _ab(30000, sprache=0.0, vgl=(0, 0.95))]
    erg = tg.pruefen(o, f)
    assert [(s["von_ms"], s["grund"]) for s in erg["schlechter"]] == [(0, "sprachqualitaet"), (10000, "pegel")]



def test_gegenprobe_grenzwerte_wie_hoaxilla_02():
    """-02 hält Korrelation 0,907 in Nicht-Sprache und verliert höchstens 0,275 OVRL: kein Fehlalarm."""
    o = [_ab(0, sprache=0.0), _ab(10000, ovrl=3.2)]
    f = [_ab(0, sprache=0.0, vgl=(0.0, 0.907)), _ab(10000, ovrl=2.925, vgl=(0.0, 0.7))]
    assert tg.pruefen(o, f)["schlechter"] == []



def test_gegenprobe_nur_bei_gleichem_raster():
    """Story-Codex 28.11.: Original 1×30 s gegen Fassung 3×10 s nahm [0, 30000) zurück, obwohl nur
    die ersten 10 s schlecht waren. Jetzt: ungleiches Raster oder Lücke → RasterUngleich."""
    o30 = [dict(_ab(0, sprache=0.0), bis_ms=30000)]
    f10 = [_ab(0, sprache=0.0, vgl=(-12, 0.3)), _ab(10000, sprache=0.0, vgl=(0, 0.99)), _ab(20000, sprache=0.0, vgl=(0, 0.99))]
    with pytest.raises(tg.RasterUngleich):
        tg.pruefen(o30, f10)
    o10 = [_ab(0, sprache=0.0), _ab(10000, sprache=0.0), _ab(20000, sprache=0.0)]
    with pytest.raises(tg.RasterUngleich):
        tg.pruefen(o10, [f10[0], f10[2]])                  # Lücke in der Fassung
    with pytest.raises(tg.RasterUngleich):
        tg.pruefen([], [])
    assert tg.bereiche(tg.pruefen(o10, f10)["schlechter"]) == [[0, 10000]]
