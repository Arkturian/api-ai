"""A6: Rechenteil tools/radio_fassung.py. Braucht numpy und torchaudio (FASSUNG_PYTHON);
im Dienst-venv übersprungen, laufen mit /opt/api-ai/fassung-venv/bin/python -m pytest."""
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torchaudio")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import radio_fassung as rf  # noqa: E402


def _sinus(sr, db=-20.0, s=10.0, f=997.0):
    t = np.arange(int(sr * s)) / sr
    return (10 ** (db / 20) * np.sin(2 * np.pi * f * t)).astype(np.float32)[None, :]


@pytest.mark.parametrize("sr", [48000, 44100, 22050])
def test_lufs_normwert_und_gegenmessung(sr):
    x = _sinus(sr)                       # BS.1770: 997 Hz, −20 dBFS, mono → −23,0 LUFS
    assert abs(rf.lufs(x, sr) - (-23.0)) <= 0.05
    assert abs(rf.lufs(np.vstack([x, x]), sr) - rf.lufs_ffmpeg(np.vstack([x, x]), sr)["lufs"]) <= 0.1


def test_versatz_erkennt_verschiebung():
    sr = 22050
    rng = np.random.default_rng(1)
    a = rng.standard_normal(sr * 20).astype(np.float32) * 0.1
    assert set(rf.versatz(a, a, sr)) == {0}
    b = np.concatenate([np.zeros(5, dtype=np.float32), a[:-5]])
    assert set(rf.versatz(a, b, sr)) == {5}


def test_filter_behalten_die_laenge():
    sr = 22050
    x = np.vstack([_sinus(sr, s=3.0)[0], _sinus(sr, s=3.0, f=300)[0]])
    for f in (rf.KOMPRESSOR + "," + rf.DEESSER, "alimiter=limit=0.5:level=false:latency=1"):
        y = rf.ffmpeg_filter(x, sr, f)
        assert y.shape == x.shape
        assert set(rf.versatz(x.mean(axis=0), y.mean(axis=0), sr, stellen=3)) <= {-1, 0, 1}
    kurz = rf.ffmpeg_filter(x, sr, "atrim=end_sample=1000")      # ein Filter, der kürzt: wird aufgefüllt
    assert kurz.shape == x.shape and not kurz[:, 1000:].any()


def test_huelle_je_sprecher():
    h = rf.huelle([{"sprecher": "S1", "von_ms": 0, "bis_ms": 1000}, {"sprecher": "S2", "von_ms": 1000, "bis_ms": 2000}],
                  {"S1": 2.0, "S2": 0.5}, 3 * 1000, 1000, 1.0)
    assert h[500] == pytest.approx(2.0) and h[1500] == pytest.approx(0.5) and h[2500] == pytest.approx(1.0)
    assert 0.5 < h[1000] < 2.0          # Übergang statt Sprung


def test_entrauschen_nur_in_sprache(tmp_path, monkeypatch):
    """#4289: DeepFilterNet löschte das Musik-Intro aus (−20 → −59 dBFS). Mit nur_sprache wirkt es nur
    in den Sprechersegmenten; außerhalb bleibt der Ton (bis auf die Gesamtverstärkung) unverändert."""
    import json as _json
    import soundfile as sf
    sr = 16000
    x = (0.1 * np.random.default_rng(7).standard_normal(sr * 6)).astype(np.float32)   # aperiodisch („Musik“)
    ein = tmp_path / "ein.wav"
    sf.write(str(ein), np.vstack([x, x]).T, sr, subtype="FLOAT")
    seg = tmp_path / "seg.json"
    seg.write_text(_json.dumps([{"sprecher": "S1", "von_ms": 3000, "bis_ms": 6000}]))
    monkeypatch.setattr(rf, "entrauschen", lambda x, sr, modell, lim: 0.1 * x)      # „nass“ = 20 dB leiser
    aus = tmp_path / "aus.wav"
    einst = {"lautheit_je_sprecher": False, "kompressor": False, "deesser": False, "ziel_lufs": -23}
    monkeypatch.setattr(sys, "argv", ["rf", "--ein", str(ein), "--segmente", str(seg), "--aus", str(aus),
                                      "--einstellungen", _json.dumps(einst)])
    try:
        rf.main()
    except SystemExit:
        pass
    y, _ = sf.read(str(aus), always_2d=True)
    y = y.mean(axis=1)
    musik = np.sqrt(np.mean(y[: int(2.5 * sr)] ** 2))
    sprache = np.sqrt(np.mean(y[int(3.5 * sr):] ** 2))
    assert 0.08 < sprache / musik < 0.12                     # nur der Sprachbereich ist „entrauscht“
    # Form der Musik unverändert: Korrelation mit dem Original
    assert np.corrcoef(y[: int(2.5 * sr)], x[: int(2.5 * sr)])[0, 1] > 0.999


def test_sprachbereiche_ueberbruecken_kurze_pausen():
    seg = [{"sprecher": "S1", "von_ms": 0, "bis_ms": 1000}, {"sprecher": "S2", "von_ms": 3000, "bis_ms": 4000},
           {"sprecher": "S1", "von_ms": 20000, "bis_ms": 21000}]
    b = rf.sprachbereiche(seg, pause_s=4.0)
    assert [(x["von_ms"], x["bis_ms"]) for x in b] == [(0, 3000), (3000, 4000), (20000, 21000)]
    h = rf.huelle(b, {"S1": 1.0, "S2": 1.0}, 22000, 1000, 0.0, 0.0)
    assert h[2000] == 1.0 and h[10000] == 0.0                # Sprechpause entrauscht, langes Bett nicht


def test_flicken_setzt_bereich_auf_original_zurueck():
    """N5: ein verschlechterter Abschnitt wird durch das Original (mit Gesamtverstärkung) ersetzt,
    weich übergeblendet; Länge gleich, außerhalb bleibt die Fassung."""
    sr = 1000
    rng = np.random.default_rng(3)
    o = (0.1 * rng.standard_normal((2, 10 * sr))).astype(np.float32)
    f = (0.5 * o).astype(np.float32)
    f[:, 2000:4000] = 0.0                                   # „ausgelöscht“
    y = rf.flicken(f, o, [[2000, 4000]], gain_db=-6.0206, sr=sr, uebergang_s=0.1)
    assert y.shape == f.shape
    assert np.allclose(y[:, 2200:3800], 0.5 * o[:, 2200:3800], atol=1e-5)    # Original × Gesamtverstärkung
    assert np.allclose(y[:, :1900], f[:, :1900]) and np.allclose(y[:, 4100:], f[:, 4100:])
