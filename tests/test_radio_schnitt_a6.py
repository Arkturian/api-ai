"""Projekt 32, Paket A6: Fassung (Entrauschen, Lautheit je Sprecher), Vertrag radio-schnitt-v2.

Ziel: Fassung neben dem Original mit gleicher Samplezahl und Abtastrate, Versatz
höchstens ±1 Sample, Original bytegleich, Herkunft mit allen Einstellungen.
Gegenfälle: andere Quelle als die der Abschrift, Versatz zu groß, falsche Länge,
eingeschleuster Filtertext, fehlende Rechenumgebung.
"""
import asyncio
import json
import subprocess
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai.routes import abschrift_routes as ar
from ai.services import dienst_jwt as dj


def _w(i, wort, s, e, sprecher):
    return {"i": i, "wort": wort, "start_ms": s, "ende_ms": e, "sprecher": sprecher, "sicher": True}


def test_sprecher_segmente():
    w = [_w(0, "a", 0, 500, "S1"), _w(1, "b", 1000, 1500, "S1"),       # Lücke 0,5 s: ein Segment
         _w(2, "c", 1600, 1900, "S2"), _w(3, "d", 5000, 5400, "S2"),    # Lücke 3,1 s: neues Segment
         _w(4, "e", 5500, 5600, None), _w(5, "f", 5700, 6000, "S1")]
    assert ar.sprecher_segmente(w) == [{"sprecher": "S1", "von_ms": 0, "bis_ms": 1500},
                                       {"sprecher": "S2", "von_ms": 1600, "bis_ms": 1900},
                                       {"sprecher": "S2", "von_ms": 5000, "bis_ms": 5400},
                                       {"sprecher": "S1", "von_ms": 5700, "bis_ms": 6000}]


def test_recht_fuer_fassung():
    assert dj.recht_fuer("POST", "/ai/audio/fassung") == "ai:transcribe"
    assert dj.recht_fuer("GET", "/ai/audio/fassung/rs-f-1/datei") == "ai:transcribe"


def test_filtertext_laesst_sich_nicht_einschleusen():
    with pytest.raises(Exception):
        ar.FassungEinstellungen(kompressor_filter="amovie=/etc/passwd")
    with pytest.raises(Exception):
        ar.FassungEinstellungen(ziel_lufs=0)


# ── Lauf mit Ersatz-Arbeiter ─────────────────────────────────────────────────

def _ton(pfad: Path, sekunden=2.0, sr=22050):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=f=440:d={sekunden}:r={sr}",
                    "-ac", "2", str(pfad)], check=True)


@pytest.fixture
def umgebung(tmp_path, monkeypatch):
    from ai.services import narrate_jobs as nj
    monkeypatch.setenv("NARRATE_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(ar, "_aufrufer", lambda *a, **k: "test")
    monkeypatch.setattr(ar, "FASSUNG_PYTHON", "/bin/true")
    monkeypatch.setattr(ar, "TON_PYTHON", "/gibt/es/nicht")      # Gegenprobe hier nicht (eigener Test)
    quelle = tmp_path / "q.wav"
    _ton(quelle)
    sha = ar._sha_datei(quelle)
    abschrift = {"quelle": {"storage_id": 5, "sha256": sha, "samples": 44100, "sample_rate": 22050, "dauer_s": 2.0},
                 "abschrift_fp": "sha256:" + "a" * 64, "abschrift_storage_id": 99,
                 "woerter": [_w(0, "a", 0, 900, "S1"), _w(1, "b", 1000, 1900, "S2")], "unsicher": []}
    nj.reservieren("rs-abschrift-06", "h", kind=ar.KIND)
    nj.abschliessen("rs-abschrift-06", abschrift)

    async def holen(url, ziel):
        ziel.write_bytes(quelle.read_bytes())
        return quelle.stat().st_size, ar._sha_datei(quelle)
    monkeypatch.setattr(ar, "_quelle_holen", holen)

    async def kein_storage(**kw):
        raise RuntimeError("kein storage im test")
    import ai.clients.storage_client as sc
    monkeypatch.setattr(sc, "save_file_and_record", kein_storage)
    stand = {"rc": 0, "samples": 44100, "gesehen": None}

    async def arbeiter(q, segmente, aus, einstellungen, frist_s, puls=None):
        stand["gesehen"] = {"segmente": segmente, "einstellungen": einstellungen}
        aus.write_bytes(q.read_bytes())
        return stand["rc"], {"samples": 44100, "samples_fassung": stand["samples"], "sample_rate": 22050,
                             "kanaele": 2, "versatz_samples": [0, 0, 1], "stufen": [{"stufe": "entrauschen"}],
                             "vorher": {"lufs": -19.0}, "nachher": {"lufs": -23.0}}, ""
    monkeypatch.setattr(ar, "_arbeiter", arbeiter)
    a = FastAPI()
    a.include_router(ar.router, prefix="/ai")
    with TestClient(a) as c:
        yield c, stand


def _warten(c, rid):
    import time
    for _ in range(100):
        d = c.get(f"/ai/audio/fassung/{rid}").json()
        if d["status"] != "laeuft":
            return d
        time.sleep(0.05)
    return d


def _rumpf(rid, **kw):
    d = {"request_id": rid, "abschrift_storage_id": 99, "abschrift_fp": "sha256:" + "a" * 64}
    d.update(kw)
    return d


def test_fassung_ende_zu_ende(umgebung):
    c, stand = umgebung
    r = c.post("/ai/audio/fassung", json=_rumpf("rs-fassung-01", einstellungen={"ziel_lufs": -24}))
    assert r.status_code == 202, r.text
    d = _warten(c, "rs-fassung-01")
    assert d["status"] == "fertig", d
    e = d["ergebnis"]
    assert e["samples"] == 44100 and e["sample_rate"] == 22050 and e["versatz_samples"] == [0, 0, 1]
    q = e["quelle"]
    assert q["sha256_abschrift"] == q["sha256_geladen"] == q["sha256_nach_rechnen"]
    assert e["herkunft"]["einstellungen"]["ziel_lufs"] == -24 and e["herkunft"]["segmente"] == 2
    assert stand["gesehen"]["segmente"][0] == {"sprecher": "S1", "von_ms": 0, "bis_ms": 900}
    datei = c.get("/ai/audio/fassung/rs-fassung-01/datei")
    assert datei.status_code == 200 and e["fassung_sha256"] == __import__("hashlib").sha256(datei.content).hexdigest()
    assert len(c.get("/ai/audio/fassung/rs-fassung-01/peaks").content) == 2 * e["peaks"]["werte"]


def test_versatz_zu_gross_wird_verworfen(umgebung):
    c, stand = umgebung
    stand["rc"] = 3
    c.post("/ai/audio/fassung", json=_rumpf("rs-fassung-02"))
    d = _warten(c, "rs-fassung-02")
    assert d["status"] == "fehler" and d["fehler"]["error"] == "versatz_zu_gross"
    assert c.get("/ai/audio/fassung/rs-fassung-02/datei").status_code == 404


def test_falsche_laenge_wird_verworfen(umgebung):
    c, stand = umgebung
    stand["samples"] = 44099
    c.post("/ai/audio/fassung", json=_rumpf("rs-fassung-03"))
    assert _warten(c, "rs-fassung-03")["fehler"]["error"] == "fassung_laenge_falsch"


def test_andere_quelle_als_die_der_abschrift(umgebung, monkeypatch):
    c, _ = umgebung

    async def fremd(url, ziel):
        ziel.write_bytes(b"anders")
        return 6, "f" * 64
    monkeypatch.setattr(ar, "_quelle_holen", fremd)
    c.post("/ai/audio/fassung", json=_rumpf("rs-fassung-04"))
    assert _warten(c, "rs-fassung-04")["fehler"]["error"] == "quelle_passt_nicht"


def test_ohne_rechenumgebung_503(umgebung, monkeypatch):
    c, _ = umgebung
    monkeypatch.setattr(ar, "FASSUNG_PYTHON", "/gibt/es/nicht")
    r = c.post("/ai/audio/fassung", json=_rumpf("rs-fassung-05"))
    assert r.status_code == 503 and r.json()["detail"]["error"] == "fassung_nicht_eingerichtet"


def test_arbeiter_puls_und_frist(tmp_path, monkeypatch):
    """Echter Unterprozess: Puls während des Laufs, Frist beendet ihn mit 504."""
    skript = tmp_path / "lang.py"
    skript.write_text("import time,sys; time.sleep(float(sys.argv[sys.argv.index('--ein')+1]))\n")
    monkeypatch.setattr(ar, "_FASSUNG_SKRIPT", skript)
    monkeypatch.setattr(ar, "FASSUNG_PYTHON", "python3")
    import ai.routes.abschrift_routes as m
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as e:
        asyncio.run(m._arbeiter(Path("5"), [], tmp_path / "a.wav", {}, frist_s=0.5))
    assert e.value.status_code == 504



def test_gegenprobe_nimmt_zurueck_und_meldet(umgebung, monkeypatch):
    """N5: verschlechterte Abschnitte werden durch das Original ersetzt (Gesamtverstärkung) und gemeldet."""
    c, stand = umgebung
    monkeypatch.setattr(ar, "TON_PYTHON", "/bin/true")
    monkeypatch.delenv("TON_MODUS", raising=False)

    async def gewichte():
        return None
    monkeypatch.setattr(ar, "_ton_gewichte_sichern", gewichte)
    laeufe = []

    async def ton_rechnen(datei, vergleich=None, frist_s=0):
        laeufe.append(vergleich is not None)
        if vergleich is None:
            return {"abschnitt_ms": 1000, "abschnitte": [{"von_ms": 0, "bis_ms": 1000, "sprachanteil": 0.0, "pegel_db": -16.0, "dnsmos": None},
                                   {"von_ms": 1000, "bis_ms": 2000, "sprachanteil": 1.0, "pegel_db": -22.0,
                                    "dnsmos": {"ovrl": 3.2}}]}
        return {"abschnitte": [{"von_ms": 0, "bis_ms": 1000, "sprachanteil": 0.0, "pegel_db": -29.0, "dnsmos": None,
                                "vergleich": {"pegel_diff_db": -12.0, "korrelation": 0.3}},
                               {"von_ms": 1000, "bis_ms": 2000, "sprachanteil": 1.0, "pegel_db": -22.0,
                                "dnsmos": {"ovrl": 3.3}, "vergleich": {"pegel_diff_db": 0.5, "korrelation": 0.7}}]}
    monkeypatch.setattr(ar, "_ton_rechnen", ton_rechnen)
    gesehen = {}
    echt = asyncio.create_subprocess_exec

    async def exec_(*args, **kw):
        if "--flicken" not in args:
            return await echt(*args, **kw)
        gesehen["auftrag"] = json.loads(args[args.index("--flicken") + 1])
        gesehen["ziel"] = args[args.index("--aus") + 1]
        _ton(Path(gesehen["ziel"]), sekunden=2.0)                 # gültiges WAV, anderer Inhalt als die Fassung
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=880:d=2:r=22050", "-ac", "2",
                        gesehen["ziel"]], check=True)
        gesehen["sha"] = ar._sha_datei(Path(gesehen["ziel"]))

        class P:
            returncode = 0

            async def communicate(self):
                return json.dumps({"samples": 44100, "versatz_samples": [0, 0], "nachher": {"lufs": -23.0}}).encode(), b""
        return P()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", exec_)
    c.post("/ai/audio/fassung", json=_rumpf("rs-fassung-06"))
    d = _warten(c, "rs-fassung-06")
    assert d["status"] == "fertig", d.get("fehler")
    g = d["ergebnis"]["gegenprobe"]
    assert g["zurueckgenommen"] == [[0, 1000]] and g["schlechter"][0]["grund"] == "veraendert"
    assert gesehen["auftrag"] == {"bereiche": [[0, 1000]], "gain_db": -5.75}       # Median der Pegelunterschiede
    assert laeufe == [False, True]                                                  # Original, dann Fassung mit Vergleich
    assert gesehen["ziel"].endswith("fassung_gegenprobe.wav") and d["ergebnis"]["versatz_samples"] == [0, 0]
    assert d["ergebnis"]["fassung_sha256"] == gesehen["sha"]                     # die zurückgesetzte Datei gilt



def test_ton_ergebnis_nur_mit_passendem_raster(umgebung):
    """Eine 30-s-Analyse des Originals wird für Gegenprobe und Markierung nicht genommen."""
    from ai.services import narrate_jobs as nj
    fp = "sha256:" + "a" * 64
    nj.reservieren("rs-ton-30", "h", kind="ton")
    nj.abschliessen("rs-ton-30", {"ton": "original", "abschrift_storage_id": 99, "abschrift_fp": fp,
                                  "abschnitt_ms": 30000, "abschnitte": []})
    assert ar._ton_ergebnis(99, fp) is None
    nj.reservieren("rs-ton-10", "h", kind="ton")
    nj.abschliessen("rs-ton-10", {"ton": "original", "abschrift_storage_id": 99, "abschrift_fp": fp,
                                  "abschnitt_ms": 10000, "abschnitte": []})
    assert ar._ton_ergebnis(99, fp)[0] == "rs-ton-10"
