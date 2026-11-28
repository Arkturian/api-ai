"""N3: Rechenteil tools/radio_ton.py (TON_PYTHON, --noconftest)."""
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pyannote.audio")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import radio_ton as rt  # noqa: E402


def _zelle(a, sprache, snr=30.0, c50=50.0):
    return {"von_ms": a, "bis_ms": a + 100, "vad": 0.9 if sprache else 0.1, "sprache": sprache,
            "snr_db": snr, "c50_db": c50}


def test_sprachbereiche_zusammengefasst():
    r = [_zelle(0, True), _zelle(100, True), _zelle(200, False), _zelle(300, True)]
    assert rt.sprachbereiche(r) == [[0, 200], [300, 400]]


def test_dnsmos_nur_mit_genug_sprache():
    """Story 28.11.: DNSMOS auf Musik ist sinnlos, das Intro darf nie als „Ton unbrauchbar“ erscheinen."""
    x = np.zeros(20 * 16000, dtype=np.float32)
    raster = [_zelle(a, a >= 10000) for a in range(0, 20000, 100)]        # 0–10 s Musik, 10–20 s Sprache
    fenster = [{"von_ms": 0, "sig": 1.1, "bak": 1.1, "ovrl": 1.1}, {"von_ms": 10000, "sig": 3.5, "bak": 4, "ovrl": 3.2}]
    ab = rt.abschnitte(x, raster, fenster, 10000)
    assert ab[0]["dnsmos"] is None and ab[0]["snr_db"] is None and ab[0]["sprachanteil"] == 0.0
    assert ab[1]["dnsmos"] == {"sig": 3.5, "bak": 4, "ovrl": 3.2} and ab[1]["sprachanteil"] == 1.0


def test_dnsmos_fenster_alle_zehn_sekunden():
    import ton.dnsmos as dn

    class S:
        def run(self, _o, eingabe):
            assert eingabe["input_1"].shape == (1, int(9.01 * 16000))
            return [[[3.0, 3.0, 3.0]]]
    f = dn.bewerten(np.zeros(35 * 16000, dtype=np.float32), sitzung=S(), schritt_s=10)
    assert [w["von_ms"] for w in f] == [0, 10000, 20000]                  # 30 s + 9,01 > 35 s: kein viertes
