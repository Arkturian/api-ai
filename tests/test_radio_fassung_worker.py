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
