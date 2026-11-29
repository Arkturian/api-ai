"""A7: Rechenteil tools/radio_schnitt.py. Braucht numpy/torchaudio (FASSUNG_PYTHON):
/opt/api-ai/fassung-venv/bin/python -m pytest --noconftest tests/test_radio_schnitt_worker.py"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torchaudio")
sf = pytest.importorskip("soundfile")
SKRIPT = Path(__file__).resolve().parents[1] / "tools" / "radio_schnitt.py"
SR = 22050


def _ton(pfad, abschnitte, sr=SR):
    """abschnitte: [(ms_von, ms_bis, pegel_db or None)], Rauschen als „Wort“, sonst Stille."""
    n = int(max(b for _, b, _ in abschnitte) * sr / 1000)
    x = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(3)
    for a, b, db in abschnitte:
        if db is None:
            continue
        i, j = int(a * sr / 1000), int(b * sr / 1000)
        x[i:j] = rng.standard_normal(j - i).astype(np.float32) * 10 ** (db / 20)
    sf.write(str(pfad), np.vstack([x, x]).T, sr, subtype="PCM_24")
    return n


def _lauf(tmp, auftraege, **einst):
    a = tmp / "a.json"
    a.write_text(json.dumps(auftraege))
    r = subprocess.run([sys.executable, str(SKRIPT), "--ton", str(tmp / "t.wav"), "--auftraege", str(a),
                        "--aus", str(tmp / "o.wav"), "--einstellungen", json.dumps(einst)],
                       capture_output=True, text=True)
    return r.returncode, json.loads(r.stdout.strip().splitlines()[-1]), r.stderr


def s(ms):
    return int(ms * SR / 1000)


def test_raus_wort_schnitt_in_stille_und_laenge(tmp_path):
    # Wort A 0–500, Stille 500–800, „wir“ 800–1100, Stille 1100–1400, Wort B 1400–2000
    n = _ton(tmp_path / "t.wav", [(0, 500, -20), (500, 800, None), (800, 1100, -20), (1100, 1400, None),
                                  (1400, 2000, -20)])
    auf = [{"eintrag_id": "e-1", "art": "raus",
            "von": {"modus": "suche", "lo": s(650), "hi": s(950), "nominal": s(820), "aussen": -1},
            "bis": {"modus": "suche", "lo": s(950), "hi": s(1300), "nominal": s(1080), "aussen": 1}}]
    rc, b, err = _lauf(tmp_path, auf, ziel_lufs=None)
    assert rc == 0, (b, err)
    st, en = b["entfernt"]["e-1"]
    assert s(500) + s(20) <= st <= s(800) - s(20) and s(1100) + s(20) <= en <= s(1400) - s(20)
    assert b["samples"] == n - (en - st) == sf.info(str(tmp_path / "o.wav")).frames
    assert all(m["stille_db"] < -40 for m in b["messung"]["schnittstellen"])
    # nächste stille Stelle zum Wortrand: Blende (20 ms) plus halbes Messfenster (5 ms) vor dem Wort
    assert abs(st - (s(800) - s(25))) <= s(2)


def test_plosiv_verschluss_im_nachbarwort_wird_nicht_getroffen(tmp_path):
    # Pause 1000–1100 vor dem Wort „Akte“ 1100–1600 mit Verschluss (Stille) 1180–1260
    _ton(tmp_path / "t.wav", [(0, 1000, -20), (1000, 1100, None), (1100, 1180, -20), (1180, 1260, None),
                              (1260, 1600, -20), (1600, 1900, None), (1900, 2500, -20)])
    auf = [{"eintrag_id": "e-p", "art": "raus",
            "von": {"modus": "suche", "lo": s(900), "hi": s(1300), "nominal": s(1110), "aussen": -1},
            "bis": {"modus": "suche", "lo": s(1350), "hi": s(1800), "nominal": s(1600), "aussen": 1}}]
    rc, b, _ = _lauf(tmp_path, auf, ziel_lufs=None)
    assert rc == 0
    st = b["entfernt"]["e-p"][0]
    assert s(1000) <= st <= s(1100), st          # in der Pause davor, nicht bei 1180–1260


def test_hand_grenze_im_ton_ist_fehler(tmp_path):
    _ton(tmp_path / "t.wav", [(0, 1000, -20), (1000, 1500, None), (1500, 2000, -20)])
    auf = [{"eintrag_id": "e-h", "art": "raus", "von": {"modus": "fest", "punkt": s(900)},
            "bis": {"modus": "fest", "punkt": s(1200)}}]
    rc, b, _ = _lauf(tmp_path, auf)
    assert rc == 4 and b["error"] == "grenze_nicht_still"
    assert b["eintraege"][0]["eintrag_id"] == "e-h" and b["eintraege"][0]["sample"] == s(900)
    assert not (tmp_path / "o.wav").exists()


def test_kein_stiller_schnitt_und_zu_kurze_stille(tmp_path):
    # nur 15 ms Stille: die 20-ms-Blende passt nicht hinein
    _ton(tmp_path / "t.wav", [(0, 1000, -20), (1000, 1015, None), (1015, 2000, -20)])
    auf = [{"eintrag_id": "e-k", "art": "raus",
            "von": {"modus": "suche", "lo": s(800), "hi": s(1200), "nominal": s(1000), "aussen": -1},
            "bis": {"modus": "suche", "lo": s(1500), "hi": s(1900), "nominal": s(1700), "aussen": 1}}]
    rc, b, _ = _lauf(tmp_path, auf)
    assert rc == 4 and b["error"] == "kein_stiller_schnitt" and b["eintraege"][0]["seite"] == "von"


def test_kuerzen_behaelt_ziel_und_ueberlappung(tmp_path):
    n = _ton(tmp_path / "t.wav", [(0, 1000, -20), (1000, 2600, None), (2600, 3500, -20)])
    auf = [{"eintrag_id": "e-z", "art": "kuerzen", "stille": {"lo": s(800), "hi": s(2800), "ziel": s(400)}}]
    rc, b, _ = _lauf(tmp_path, auf, ziel_lufs=None)
    assert rc == 0
    st, en = b["entfernt"]["e-z"]
    # 1,6 s Stille, 0,4 s bleiben; die Stille misst je Rand ein halbes Fenster (5 ms) kürzer
    assert abs((en - st) - (s(1600) - s(400))) <= s(12)
    assert b["samples"] == n - (en - st)
    auf.append({"eintrag_id": "e-y", "art": "raus", "von": {"modus": "fest", "punkt": s(1500)},
                "bis": {"modus": "fest", "punkt": s(1700)}})
    rc, b, _ = _lauf(tmp_path, auf)
    assert rc == 4 and b["error"] == "ueberlappung"


def test_teilschnitt_mitten_im_wort_wird_abgelehnt(tmp_path):
    """Hoaxilla 28.11.: Stille nur mitten im „ähm“ (kurze Delle) → Schnitt erfasste 39 % des Worts
    und nahm den Anfang von „ja“ mit. Unter 70 % Abdeckung: kein Schnitt, Eintrag bleibt offen."""
    # „Und“ 0–500, „ähm“ 500–900 mit Delle 650–720, „ja“ 900–1300, alles ohne Pause
    _ton(tmp_path / "t.wav", [(0, 650, -20), (650, 720, None), (720, 1300, -20), (1300, 1600, None)])
    auf = [{"eintrag_id": "e-t", "art": "raus", "wort": [s(500), s(900)], "abdeckung_min": 0.7,
            "von": {"modus": "suche", "lo": s(500), "hi": s(700), "nominal": s(500), "aussen": -1},
            "bis": {"modus": "suche", "lo": s(700), "hi": s(900), "nominal": s(900), "aussen": 1}}]
    rc, b, _ = _lauf(tmp_path, auf, ziel_lufs=None, blende_ms=5)
    assert rc == 4 and b["eintraege"][0]["grund"] == "kein_stiller_schnitt" and b["eintraege"][0]["abdeckung"] < 0.7
    auf[0].pop("abdeckung_min")                    # ohne Mindestabdeckung wäre es geschnitten worden
    assert _lauf(tmp_path, auf, ziel_lufs=None, blende_ms=5)[0] == 0


def test_raster_leer_und_mit_rand():
    sys.path.insert(0, str(SKRIPT.parent))
    import radio_schnitt as rs
    assert rs._raster(100, 99, SR).size == 0
    k = rs._raster(100, 160, 22050)
    assert k[0] == 100 and k[-1] == 160 and (k >= 100).all() and (k <= 160).all()


def test_eigener_schnitt_exakt_auf_das_sample(tmp_path):
    """S8: Aufträge aus eigenen Schnitten (fest/fest) entfernen genau [von, bis), drei auf einmal;
    eine Grenze im Ton nennt Seite, Sample und Pegel."""
    n = _ton(tmp_path / "t.wav", [(0, 500, -20), (500, 900, None), (900, 1400, -20), (1400, 1900, None),
                                  (1900, 2400, -20), (2400, 2900, None), (2900, 3200, -20)])
    grenzen = {"m-" + "a" * 32: (s(560), s(840) + 1), "m-" + "b" * 32: (s(1460), s(1837)),
               "m-" + "c" * 32: (s(2433), s(2871))}
    auf = [{"eintrag_id": k, "art": "raus", "ursprung": "manuell", "von": {"modus": "fest", "punkt": a},
            "bis": {"modus": "fest", "punkt": b}} for k, (a, b) in grenzen.items()]
    rc, b, err = _lauf(tmp_path, auf, ziel_lufs=None)
    assert rc == 0, (b, err)
    assert {k: tuple(v) for k, v in b["entfernt"].items()} == grenzen
    assert b["samples"] == n - sum(e - a for a, e in grenzen.values()) == sf.info(str(tmp_path / "o.wav")).frames
    auf[1]["bis"]["punkt"] = s(1950)
    rc, b, _ = _lauf(tmp_path, auf)
    f = b["eintraege"][0]
    assert rc == 4 and b["error"] == "grenze_nicht_still"
    assert (f["eintrag_id"], f["seite"], f["sample"]) == ("m-" + "b" * 32, "bis", s(1950)) and f["pegel_db"] > -40
