"""Projekt 32, Paket A2: Abschrift langer Sendungen (Vertrag radio-schnitt-v1, Beitrag 6630).

Ziel: Wörter aus Stücken ohne Lücke und ohne Doppel an den Nähten,
Fingerprint nach Testvektor, Peaks-Anzahl nach Vertrag, request_id-Regeln.
Gegenfälle: ohne confirm_api_billing 403; gleiche request_id mit anderem
Rumpf 409; erneuerte quelle_url startet keinen zweiten Lauf.
"""
import asyncio
import math
import struct
import subprocess
import wave
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai.services import abschrift_lang as al
from ai.routes import abschrift_routes as ar


@pytest.fixture(autouse=True)
def _ohne_aligner(monkeypatch):
    """Der echte Aligner (TON_PYTHON, 1,2 GB) läuft in keinem Test; A9-Tests ersetzen ihn gezielt."""
    monkeypatch.setenv("ABSCHRIFT_AUSRICHTEN", "0")


# ── Fingerprint ──────────────────────────────────────────────────────────────

def test_fingerprint_testvektor():
    w = [{"i": 0, "wort": "Guten", "start_ms": 420, "ende_ms": 710},
         {"i": 1, "wort": "Morgen", "start_ms": 730, "ende_ms": 1180}]
    assert al.fingerprint(w) == "sha256:4e812defa248a72b18f00643f23082127e595d1e28bf4e73add6d6fc5369136a"


def test_fingerprint_nfc():
    zerlegt = "Mädchen"       # a + kombinierendes Trema
    fertig = "Mädchen"
    a = al.fingerprint([{"i": 0, "wort": zerlegt, "start_ms": 0, "ende_ms": 10}])
    b = al.fingerprint([{"i": 0, "wort": fertig, "start_ms": 0, "ende_ms": 10}])
    assert a == b


# ── Peaks ────────────────────────────────────────────────────────────────────

def test_peaks_anzahl_vertragsbeispiel():
    assert al.peaks_anzahl(172871040, 48000) == 180074


def test_peaks_letztes_teilfenster_und_werte():
    sr = 48000
    n = int(12.345 * sr)                     # letztes Fenster unvollständig
    pcm = bytearray()
    for i in range(n):
        pcm += struct.pack("<h", int(16000 * math.sin(2 * math.pi * 440 * i / sr)))
    daten, werte = al.peaks(bytes(pcm), sr)
    assert werte == math.ceil(n * 50 / sr) == 618
    assert len(daten) == 2 * werte
    lo, hi = struct.unpack("bb", daten[0:2])
    assert -63 <= lo <= -60 and 60 <= hi <= 63           # 16000/256 = 62,5
    lo, hi = struct.unpack("bb", daten[-2:])                # Teilfenster mit Inhalt
    assert lo < 0 < hi


def test_int8_grenzen():
    assert al._int8(-32768) == -128 and al._int8(32767) == 127 and al._int8(-255) == 0


# ── Stücke und Nähte ─────────────────────────────────────────────────────────

def test_stuecke_decken_ab_und_ueberlappen():
    st = al.stuecke(3_600_000, 1_320_000, 30_000)
    assert st[0][0] == 0 and st[-1][1] == 3_600_000
    for (a, b), (c, d) in zip(st, st[1:]):
        assert c == b - 30_000 and b - a <= 1_320_000
    assert al.stuecke(600_000, 1_320_000, 30_000) == [(0, 600_000)]


def _w(text, s, e):
    return {"word": text, "start": s, "end": e}


def test_naht_ohne_doppel_und_ohne_luecke():
    # Stück 0: 0–100 s, Stück 1: 70–170 s, Überlappung 70–100, Naht bei 85 s.
    t0 = {"von_ms": 0, "bis_ms": 100_000,
          "words": [_w("eins", 80.0, 80.5), _w("zwei", 84.0, 84.6), _w("drei", 86.0, 86.4), _w("vier", 99.0, 99.8)]}
    t1 = {"von_ms": 70_000, "bis_ms": 170_000,
          "words": [_w("eins", 10.0, 10.5), _w("zwei", 14.0, 14.6), _w("drei", 16.0, 16.4),
                    _w("vier", 29.0, 29.8), _w("fünf", 40.0, 40.5)]}
    w = al.woerter_zusammenfuehren([t0, t1])
    assert [x["wort"] for x in w] == ["eins", "zwei", "drei", "vier", "fünf"]
    assert [x["i"] for x in w] == list(range(5))
    assert all(a["ende_ms"] <= b["start_ms"] for a, b in zip(w, w[1:]))
    assert w[2]["start_ms"] == 86_000          # „drei" kommt aus Stück 1 (nach der Naht)


def test_monoton_und_unsicher_markiert():
    t = {"von_ms": 0, "bis_ms": 10_000,
         "words": [_w("a", 1.0, 1.5), _w("b", 1.4, 1.9), _w("c", 2.0, 2.0)]}
    w = al.woerter_zusammenfuehren([t])
    assert w[1]["start_ms"] == 1500 and w[1]["sicher"] is False
    assert w[2]["sicher"] is False


# ── Sprecher ─────────────────────────────────────────────────────────────────

def test_sprecher_und_ueberlappung():
    w = al.woerter_zusammenfuehren([{"von_ms": 0, "bis_ms": 20_000, "words": [
        _w("Hallo", 0.5, 1.0), _w("Gast", 5.0, 5.5), _w("zugleich", 9.2, 9.8)]}])
    seg = al.segmente_aus_diarize([{"von_ms": 0, "bis_ms": 20_000, "segments": [
        {"speaker": "B", "start": 0.0, "end": 4.0},
        {"speaker": "A", "start": 4.5, "end": 10.0},
        {"speaker": "B", "start": 9.0, "end": 12.0}]}])
    w, sprecher, unsicher = al.sprecher_zuordnen(w, seg)
    assert [s["id"] for s in sprecher] == ["S1", "S2"]        # Reihenfolge des Auftretens
    assert w[0]["sprecher"] == "S1" and w[1]["sprecher"] == "S2"
    assert {"von_ms": 9000, "bis_ms": 10000, "grund": "ueberlappung"} in unsicher
    assert w[2]["sicher"] is False and w[0]["sicher"] is True


# ── Anfrage-Identität ────────────────────────────────────────────────────────

def test_anfrage_hash_ohne_signierte_adresse():
    a = {"request_id": "rs-0000001", "quelle_storage_id": 5, "quelle_url": "https://x/1?sig=a", "sprache": "de"}
    b = dict(a, quelle_url="https://x/1?sig=b")
    c = dict(a, quelle_storage_id=6)
    assert al.anfrage_hash(a) == al.anfrage_hash(b)
    assert al.anfrage_hash(a) != al.anfrage_hash(c)


# ── Route ────────────────────────────────────────────────────────────────────

@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("NARRATE_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(ar, "_aufrufer", lambda *a, **k: "test")
    gestartet = []

    async def lauf_ersatz(rid, req, url):
        gestartet.append((rid, url))
    monkeypatch.setattr(ar, "_lauf", lauf_ersatz)
    a = FastAPI()
    a.include_router(ar.router, prefix="/ai")
    a.state.gestartet = gestartet
    return a


def _rumpf(**kw):
    d = {"request_id": "rs-test-0001", "quelle_storage_id": 42, "quelle_url": "https://s/42?sig=1",
         "confirm_api_billing": True}
    d.update(kw)
    return d


def test_ohne_billing_403(app):
    r = TestClient(app).post("/ai/audio/abschrift", json=_rumpf(confirm_api_billing=False))
    assert r.status_code == 403 and r.json()["detail"]["error"] == "billing_noetig"
    assert app.state.gestartet == []


def test_erneuerte_adresse_derselbe_job_anderer_rumpf_409(app):
    c = TestClient(app)
    r1 = c.post("/ai/audio/abschrift", json=_rumpf())
    assert r1.status_code == 202 and r1.json()["job_id"] == "rs-test-0001"
    r2 = c.post("/ai/audio/abschrift", json=_rumpf(quelle_url="https://s/42?sig=2"))
    assert r2.status_code == 200 and r2.json()["wiederholt"] is True
    assert len(app.state.gestartet) == 1                     # keine zweite Buchung
    r3 = c.post("/ai/audio/abschrift", json=_rumpf(quelle_storage_id=43))
    assert r3.status_code == 409 and r3.json()["detail"]["error"] == "request_id_konflikt"


def test_neuanlauf_nur_vor_dem_anbieter(app):
    from ai.services import narrate_jobs as nj
    c = TestClient(app)
    c.post("/ai/audio/abschrift", json=_rumpf())
    nj.stufe("rs-test-0001", "laden")
    nj.scheitern("rs-test-0001", 502, {"error": "quelle_nicht_lesbar"})
    r = c.post("/ai/audio/abschrift", json=_rumpf(quelle_url="https://s/42?sig=3"))
    assert r.status_code == 202 and len(app.state.gestartet) == 2
    nj.stufe("rs-test-0001", "anbieter")
    nj.scheitern("rs-test-0001", 500, {"error": "x"})
    r = c.post("/ai/audio/abschrift", json=_rumpf())
    assert r.status_code == 200 and r.json()["status"] == "fehler"
    assert r.json()["neuanlauf_moeglich"] is False and len(app.state.gestartet) == 2


# ── Lauf mit Ersatz-Anbieter ─────────────────────────────────────────────────

def _ton_wav(pfad: Path, sekunden=3.0, sr=48000):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=f=440:d={sekunden}:r={sr}",
                    "-ac", "2", str(pfad)], check=True)


def test_lauf_ende_zu_ende(tmp_path, monkeypatch):
    from ai.services import narrate_jobs as nj
    monkeypatch.setenv("NARRATE_JOBS_DIR", str(tmp_path / "jobs"))
    quelle = tmp_path / "q.wav"
    _ton_wav(quelle)

    async def holen(url, ziel):
        ziel.write_bytes(quelle.read_bytes())
        return quelle.stat().st_size, "abc"

    async def woerter(mp3, sprache, vorgabe, minuten):
        assert vorgabe == al.FUELL_VORGABE
        return [_w("Guten", 0.42, 0.71), _w("Morgen", 0.73, 1.18)]

    async def diarize(mp3, sprache, namen, refs, minuten):
        return [{"speaker": "A", "start": 0.0, "end": 2.0}]

    async def speichern(rid, erg, peaks):
        erg["abschrift_storage_id"] = 7
    monkeypatch.setattr(ar, "_quelle_holen", holen)
    monkeypatch.setattr(ar, "_whisper_woerter", woerter)
    monkeypatch.setattr(ar, "_diarize", diarize)
    monkeypatch.setattr(ar, "_referenzen_aus", lambda mp3, segs, **kw: ([], []))
    monkeypatch.setattr(ar, "_speichern", speichern)
    rid = "rs-lauf-0001"
    nj.reservieren(rid, "h", kind=ar.KIND)
    req = ar.AbschriftAnfrage(request_id=rid, quelle_storage_id=1, confirm_api_billing=True)
    asyncio.run(ar._lauf(rid, req, "https://s/1"))
    d = nj.lesen(rid)
    assert d["state"] == "done", d.get("error")
    e = d["result"]
    assert e["vertrag"] == "radio-schnitt-v2"
    assert e["quelle"]["samples"] == 144000 and e["quelle"]["sample_rate"] == 48000 and e["quelle"]["kanaele"] == 2
    assert e["peaks"]["werte"] == 150
    assert e["abschrift_fp"] == "sha256:4e812defa248a72b18f00643f23082127e595d1e28bf4e73add6d6fc5369136a"
    assert [w["sprecher"] for w in e["woerter"]] == ["S1", "S1"]
    assert ar._peaks_pfad(rid).stat().st_size == 300


def test_sprecher_ueber_stuecke_abgeglichen():
    # Langtest 28.11.: ein Erzähler bekam pro Stück ein neues Etikett (S1, dann S3).
    # Stück 0: A erzählt bis 80 s, B (Gast) bis 100 s. Stück 1 (ab 70 s) nennt
    # dieselben Menschen „X" (Erzähler) und „Y" (Gast); beide kommen in der Überlappung vor.
    teile = [
        {"von_ms": 0, "bis_ms": 100_000, "segments": [
            {"speaker": "A", "start": 0.0, "end": 80.0},
            {"speaker": "B", "start": 80.0, "end": 100.0}]},
        {"von_ms": 70_000, "bis_ms": 170_000, "segments": [
            {"speaker": "X", "start": 0.0, "end": 10.0},
            {"speaker": "Y", "start": 10.0, "end": 30.0},
            {"speaker": "X", "start": 30.0, "end": 100.0}]},
    ]
    seg = al.segmente_aus_diarize(teile)
    w = al.woerter_zusammenfuehren([{"von_ms": 0, "bis_ms": 170_000, "words": [
        _w("eins", 10.0, 10.5), _w("gast", 90.0, 90.5), _w("weiter", 150.0, 150.5)]}])
    w, sprecher, _ = al.sprecher_zuordnen(w, seg)
    assert [s["id"] for s in sprecher] == ["S1", "S2"]          # nur zwei Menschen
    assert [x["sprecher"] for x in w] == ["S1", "S2", "S1"]


def test_sprechername_ueber_praefix():
    seg = al.segmente_aus_diarize([{"von_ms": 0, "bis_ms": 10_000, "segments": [
        {"speaker": "Sabrina", "start": 0.0, "end": 5.0}]}])
    w = al.woerter_zusammenfuehren([{"von_ms": 0, "bis_ms": 10_000, "words": [_w("Hallo", 1.0, 1.5)]}])
    _, sprecher, _ = al.sprecher_zuordnen(w, seg, {"Sabrina": "Sabrina"})
    assert sprecher == [{"id": "S1", "name": "Sabrina"}]


# ── #4278: Splitter und bekannte Sprecher (Hoaxilla 28.11.: 17 statt ~2–5) ──

def test_splitter_gehen_an_den_naechsten_echten_sprecher():
    teile = [{"von_ms": 0, "bis_ms": 600_000, "segments": [
        {"speaker": "A", "start": 0.0, "end": 200.0},
        {"speaker": "K", "start": 200.0, "end": 201.0},          # 1 s Splitter, näher an A
        {"speaker": "D", "start": 205.0, "end": 400.0},
        {"speaker": "@", "start": 399.0, "end": 402.5}]}]      # 3,5 s Splitter in D hinein
    seg = al.segmente_aus_diarize(teile)
    assert [s["sprecher"] for s in seg] == ["0:A", "0:A", "0:D", "0:D"]


def test_echter_kurzer_gast_bleibt():
    # 20-s-Stück: 2 % sind 0,4 s, ein 3-s-Gast ist kein Splitter
    seg = al.segmente_aus_diarize([{"von_ms": 0, "bis_ms": 20_000, "segments": [
        {"speaker": "A", "start": 0.0, "end": 15.0}, {"speaker": "B", "start": 15.0, "end": 18.0}]}])
    assert {s["sprecher"] for s in seg} == {"0:A", "0:B"}


def test_bekannte_etiketten_gelten_direkt():
    # Stück 1 lief mit Referenzen A, D; Überlappung sagt nichts (nur A spricht dort),
    # trotzdem ist das „D“ von Stück 1 das „D“ von Stück 0.
    teile = [{"von_ms": 0, "bis_ms": 100_000, "segments": [
                 {"speaker": "D", "start": 0.0, "end": 40.0}, {"speaker": "A", "start": 40.0, "end": 100.0}]},
             {"von_ms": 70_000, "bis_ms": 170_000, "bekannt": ["A", "D"], "segments": [
                 {"speaker": "A", "start": 0.0, "end": 40.0}, {"speaker": "D", "start": 40.0, "end": 100.0}]}]
    seg = al.segmente_aus_diarize(teile)
    assert {s["sprecher"] for s in seg} == {"0:A", "0:D"}
    assert seg[-1]["sprecher"] == "0:D"


def test_referenzen_nach_sprechzeit_ohne_splitter(monkeypatch):
    import ai.routes.audio_ai_routes as aar
    monkeypatch.setattr(aar, "_ausschnitt_wav", lambda mp3, a, b: b"wav")
    segs = [{"speaker": "J", "start": 0.0, "end": 4.0},            # Splitter, erstes Auftreten
            {"speaker": "A", "start": 5.0, "end": 60.0},
            {"speaker": "D", "start": 60.0, "end": 90.0}, {"speaker": "D", "start": 95.0, "end": 200.0}]
    namen, refs = ar._referenzen_aus(b"mp3", segs, min_gesamt_ms=20_000)
    assert namen == ["D", "A"] and len(refs) == 2
    assert ar._referenzen_aus(b"mp3", segs)[0] == ["D", "A", "J"]       # benannte Wege ohne Mindestzeit


def test_splitter_vor_einem_sprecher_geht_nach_vorn():
    seg = al.segmente_aus_diarize([{"von_ms": 0, "bis_ms": 600_000, "segments": [
        {"speaker": "A", "start": 0.0, "end": 200.0},
        {"speaker": "K", "start": 300.0, "end": 301.0},          # 99 s nach A, 1 s vor D
        {"speaker": "D", "start": 302.0, "end": 500.0}]}])
    assert [s["sprecher"] for s in seg] == ["0:A", "0:D", "0:D"]


def test_lauf_gibt_referenznamen_an_die_folgestuecke(tmp_path, monkeypatch):
    import json as _json
    from ai.services import narrate_jobs as nj
    monkeypatch.setenv("NARRATE_JOBS_DIR", str(tmp_path / "jobs"))
    quelle = tmp_path / "q.wav"
    _ton_wav(quelle)

    async def holen(url, ziel):
        ziel.write_bytes(quelle.read_bytes())
        return quelle.stat().st_size, "abc"

    async def woerter(mp3, sprache, vorgabe, minuten):
        return [_w("Hallo", 0.1, 0.4)]
    gesehen = []

    async def diarize(mp3, sprache, namen, refs, minuten):
        gesehen.append(list(namen))
        return [{"speaker": "A", "start": 0.0, "end": 1.0}]

    async def speichern(rid, erg, peaks):
        erg["abschrift_storage_id"] = 7
    monkeypatch.setattr(al, "stuecke", lambda dauer: [(0, 2000), (1500, 3000)])
    monkeypatch.setattr(ar, "_quelle_holen", holen)
    monkeypatch.setattr(ar, "_whisper_woerter", woerter)
    monkeypatch.setattr(ar, "_diarize", diarize)
    monkeypatch.setattr(ar, "_referenzen_aus", lambda mp3, segs, **kw: (["A"], ["data:x"]))
    monkeypatch.setattr(ar, "_speichern", speichern)
    rid = "rs-lauf-0002"
    nj.reservieren(rid, "h", kind=ar.KIND)
    asyncio.run(ar._lauf(rid, ar.AbschriftAnfrage(request_id=rid, quelle_storage_id=1, confirm_api_billing=True),
                         "https://s/1"))
    assert nj.lesen(rid)["state"] == "done"
    assert gesehen == [[], ["A"]]
    roh = _json.loads(ar._roh_pfad(rid).read_text())["sprecher"]
    assert "bekannt" not in roh[0] and roh[1]["bekannt"] == ["A"]


def test_lauf_ruft_parallel(tmp_path, monkeypatch):
    """Drei Stücke: alle Wort-Durchläufe und die Sprecher von Stück 1 gleichzeitig,
    danach die Sprecher von Stück 2 und 3 gleichzeitig, mit den Referenzen."""
    from ai.services import narrate_jobs as nj
    monkeypatch.setenv("NARRATE_JOBS_DIR", str(tmp_path / "jobs"))
    quelle = tmp_path / "q.wav"
    _ton_wav(quelle)

    async def holen(url, ziel):
        ziel.write_bytes(quelle.read_bytes())
        return quelle.stat().st_size, "abc"
    stand = {"jetzt": 0, "max": 0, "diarize_rest_max": 0, "diarize_rest": 0}

    async def zaehlen(dauer=0.1):
        stand["jetzt"] += 1
        stand["max"] = max(stand["max"], stand["jetzt"])
        await asyncio.sleep(dauer)
        stand["jetzt"] -= 1

    async def woerter(mp3, sprache, vorgabe, minuten):
        await zaehlen()
        return [_w("Hallo", 0.1, 0.4)]
    namen_gesehen = []

    async def diarize(mp3, sprache, namen, refs, minuten):
        namen_gesehen.append(list(namen))
        if namen:
            stand["diarize_rest"] += 1
            stand["diarize_rest_max"] = max(stand["diarize_rest_max"], stand["diarize_rest"])
        await zaehlen()
        if namen:
            stand["diarize_rest"] -= 1
        return [{"speaker": "A", "start": 0.0, "end": 0.5}]

    async def speichern(rid, erg, peaks):
        erg["abschrift_storage_id"] = 7
    monkeypatch.setattr(al, "stuecke", lambda dauer: [(0, 1200), (1000, 2200), (2000, 3000)])
    monkeypatch.setattr(al, "wort_fenster", lambda dauer: [(0, 1200), (1000, 2200), (2000, 3000)])
    monkeypatch.setattr(ar, "_quelle_holen", holen)
    monkeypatch.setattr(ar, "_whisper_woerter", woerter)
    monkeypatch.setattr(ar, "_diarize", diarize)
    monkeypatch.setattr(ar, "_referenzen_aus", lambda mp3, segs, **kw: (["A"], ["data:x"]))
    monkeypatch.setattr(ar, "_speichern", speichern)
    rid = "rs-lauf-0003"
    nj.reservieren(rid, "h", kind=ar.KIND)
    asyncio.run(ar._lauf(rid, ar.AbschriftAnfrage(request_id=rid, quelle_storage_id=1, confirm_api_billing=True),
                         "https://s/1"))
    assert nj.lesen(rid)["state"] == "done", nj.lesen(rid).get("error")
    assert stand["max"] >= 4                       # 3× Wörter + Sprecher Stück 1
    assert stand["diarize_rest_max"] == 2          # Sprecher Stück 2 und 3 zugleich
    assert namen_gesehen[0] == [] and namen_gesehen[1:] == [["A"], ["A"]]



def test_wort_fenster_kurz_und_alle_mit_vorgabe(tmp_path, monkeypatch):
    """A9: whisper-1 schrieb in 22-min-Stücken nach ~5 min kein „äh“ mehr. Der Wort-Durchlauf
    läuft in 30-s-Fenstern, jedes mit Vorgabe, höchstens WORT_PARALLEL zugleich; die Sprecher
    bleiben bei den langen Stücken. Wörter in den Überlappungen weder doppelt noch verloren."""
    from ai.services import narrate_jobs as nj
    monkeypatch.setenv("NARRATE_JOBS_DIR", str(tmp_path / "jobs"))
    quelle = tmp_path / "q.wav"
    _ton_wav(quelle, sekunden=70)
    fenster = al.wort_fenster(70_000)
    assert fenster == [(0, 30_000), (26_000, 56_000), (52_000, 70_000)]
    assert al.wort_fenster(20_000) == [(0, 20_000)]
    gesprochen = [("äh", 1.0), ("eins", 27.0), ("zwei", 28.5), ("drei", 40.0), ("ähm", 53.0), ("vier", 55.0), ("fünf", 65.0)]

    async def holen(url, ziel):
        ziel.write_bytes(quelle.read_bytes())
        return quelle.stat().st_size, "abc"
    aufrufe, stand = [], {"jetzt": 0, "max": 0}

    async def woerter(mp3, sprache, vorgabe, minuten):
        von, bis = (int(x) for x in mp3.decode().split("-"))
        aufrufe.append((vorgabe, round(minuten * 60)))
        stand["jetzt"] += 1
        stand["max"] = max(stand["max"], stand["jetzt"])
        await asyncio.sleep(0.05)
        stand["jetzt"] -= 1
        return [_w(t, s - von / 1000, s - von / 1000 + 0.4) for t, s in gesprochen
                if von / 1000 <= s and s + 0.4 <= bis / 1000]
    diar = []

    async def diarize(mp3, sprache, namen, refs, minuten):
        diar.append(minuten)
        return [{"speaker": "A", "start": 0.0, "end": 70.0}]

    async def speichern(rid, erg, peaks):
        erg["abschrift_storage_id"] = 7
    monkeypatch.setattr(al, "WORT_PARALLEL", 2)
    monkeypatch.setattr(ar, "_stueck_mp3", lambda pfad, von, bis: f"{von}-{bis}".encode())
    monkeypatch.setattr(al, "fenster_loecher", lambda *a, **k: [])     # hier nur das Raster
    monkeypatch.setattr(ar, "_quelle_holen", holen)
    monkeypatch.setattr(ar, "_whisper_woerter", woerter)
    monkeypatch.setattr(ar, "_diarize", diarize)
    monkeypatch.setattr(ar, "_referenzen_aus", lambda mp3, segs, **kw: ([], []))
    monkeypatch.setattr(ar, "_speichern", speichern)
    rid = "rs-lauf-a9-1"
    nj.reservieren(rid, "h", kind=ar.KIND)
    asyncio.run(ar._lauf(rid, ar.AbschriftAnfrage(request_id=rid, quelle_storage_id=1, confirm_api_billing=True),
                         "https://s/1"))
    d = nj.lesen(rid)
    assert d["state"] == "done", d.get("error")
    assert aufrufe == [(al.FUELL_VORGABE, 30), (al.FUELL_VORGABE, 30), (al.FUELL_VORGABE, 18)]
    assert stand["max"] == 2 and len(diar) == 1
    assert [(x["wort"], x["start_ms"]) for x in d["result"]["woerter"]] == [(t, int(s * 1000)) for t, s in gesprochen]
    assert d["result"]["herkunft"]["wort_fenster"] == {"ms": 30_000, "ueberlapp_ms": 4_000, "anzahl": 3, "nachgeholt": []}



# ── A9: Wortzeiten aufs Signal ───────────────────────────────────────────────

def test_ausrichtung_anwenden_behaelt_whisper_bei_none_und_bleibt_monoton():
    w = [{"i": 0, "wort": "Und", "start_ms": 1000, "ende_ms": 1400, "sicher": True},
         {"i": 1, "wort": "äh", "start_ms": 1400, "ende_ms": 1800, "sicher": True},
         {"i": 2, "wort": "40.", "start_ms": 1800, "ende_ms": 1800, "sicher": False},
         {"i": 3, "wort": "ja", "start_ms": 1900, "ende_ms": 2200, "sicher": True}]
    neu = [{"i": 0, "start_ms": 1010, "ende_ms": 1200}, {"i": 1, "start_ms": 1430, "ende_ms": 1560}, None,
           {"i": 3, "start_ms": 1700, "ende_ms": 1950}]
    out, n = al.ausrichtung_anwenden(w, neu)
    assert n == 3
    assert [(x["start_ms"], x["ende_ms"], x["sicher"]) for x in out] == [
        (1010, 1200, True), (1430, 1560, True), (1800, 1800, False), (1800, 1950, False)]
    with pytest.raises(ValueError):
        al.ausrichtung_anwenden(w, neu[:2])


def test_ausrichten_gruppen_trennen_an_der_groessten_luecke():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import radio_ausrichten as ra
    # 20 Wörter je 1 s, große Lücke nach Wort 12 (bei 13–16 s)
    w = [{"wort": f"w{i}", "start_ms": i * 1000 + (3000 if i > 12 else 0), "ende_ms": i * 1000 + 800 + (3000 if i > 12 else 0)}
         for i in range(40)]
    g = ra.gruppen(w, gruppe_ms=20_000)
    assert [i for gr in g for i in gr] == list(range(40))           # jedes Wort genau einmal, in Reihenfolge
    assert g[0][-1] == 12                                            # Schnitt an der großen Lücke
    assert all(w[gr[-1]]["ende_ms"] - w[gr[0]]["start_ms"] <= 20_000 for gr in g)
    von, bis = ra.ausschnitt(w, g[1], 60_000)
    assert von == (w[12]["ende_ms"] + w[13]["start_ms"]) // 2 or von == w[13]["start_ms"] - ra.RAND_MS
    assert von >= w[12]["ende_ms"] and bis <= w[g[1][-1] + 1]["start_ms"]
    assert ra.plausibel(w[0], 50, 700) and not ra.plausibel(w[0], 2000, 2500) and not ra.plausibel(w[0], 300, 300)


def test_lauf_mit_aligner_und_ohne(tmp_path, monkeypatch):
    """Die Abschrift übernimmt die Aligner-Zeiten und nennt sie in herkunft.ausrichtung;
    scheitert der Aligner, bleiben die whisper-Zeiten und der Grund steht dort."""
    from ai.services import narrate_jobs as nj
    monkeypatch.setenv("NARRATE_JOBS_DIR", str(tmp_path / "jobs"))
    quelle = tmp_path / "q.wav"
    _ton_wav(quelle)

    async def holen(url, ziel):
        ziel.write_bytes(quelle.read_bytes())
        return quelle.stat().st_size, "abc"

    async def woerter(mp3, sprache, vorgabe, minuten):
        return [_w("Und", 0.40, 0.80), _w("äh", 0.80, 1.20), _w("ja", 1.20, 1.60)]

    async def diarize(mp3, sprache, namen, refs, minuten):
        return [{"speaker": "A", "start": 0.0, "end": 2.0}]

    async def speichern(rid, erg, peaks):
        erg["abschrift_storage_id"] = 7
    for k, v in {"_quelle_holen": holen, "_whisper_woerter": woerter, "_diarize": diarize,
                 "_speichern": speichern, "_referenzen_aus": lambda mp3, segs, **kw: ([], [])}.items():
        monkeypatch.setattr(ar, k, v)
    gesehen = {}

    async def ausrichten_gut(q, ws, dauer_ms):
        gesehen["pfad"], gesehen["n"] = q, len(ws)
        neu, n = al.ausrichtung_anwenden(ws, [None, {"start_ms": 870, "ende_ms": 1010}, None])
        return neu, {"modell": "x", "ausgerichtet": n, "behalten": 2}

    async def ausrichten_kaputt(q, ws, dauer_ms):
        return ws, {"nicht_gelaufen": "rechenfehler"}
    for rid, fn, aeh, info in (("rs-a9-mit", ausrichten_gut, (870, 1010), {"modell": "x", "ausgerichtet": 1, "behalten": 2}),
                               ("rs-a9-ohne", ausrichten_kaputt, (800, 1200), {"nicht_gelaufen": "rechenfehler"})):
        monkeypatch.setattr(ar, "_ausrichten", fn)
        nj.reservieren(rid, "h", kind=ar.KIND)
        asyncio.run(ar._lauf(rid, ar.AbschriftAnfrage(request_id=rid, quelle_storage_id=1, confirm_api_billing=True),
                             "https://s/1"))
        d = nj.lesen(rid)
        assert d["state"] == "done", d.get("error")
        w = d["result"]["woerter"]
        assert (w[1]["start_ms"], w[1]["ende_ms"]) == aeh
        assert d["result"]["herkunft"]["ausrichtung"] == info
    assert gesehen["n"] == 3 and Path(gesehen["pfad"]).name


def test_ausrichten_faellt_zurueck_ohne_ton(monkeypatch):
    w = [{"i": 0, "wort": "ja", "start_ms": 0, "ende_ms": 300, "sicher": True}]
    monkeypatch.setenv("ABSCHRIFT_AUSRICHTEN", "1")
    monkeypatch.setenv("TON_MODUS", "aus")
    assert asyncio.run(ar._ausrichten(Path("/x"), w, 1000)) == (w, {"nicht_gelaufen": "ton_aus"})
    monkeypatch.setenv("TON_MODUS", "bei_bedarf")
    monkeypatch.setattr(ar, "TON_PYTHON", "/gibt/es/nicht")
    assert asyncio.run(ar._ausrichten(Path("/x"), w, 1000))[1] == {"nicht_gelaufen": "ton_nicht_eingerichtet"}
    monkeypatch.setenv("ABSCHRIFT_AUSRICHTEN", "0")
    assert asyncio.run(ar._ausrichten(Path("/x"), w, 1000))[1] == {"nicht_gelaufen": "abgeschaltet"}



def test_fenster_loecher_nur_bei_stimme_ohne_wort():
    """Hoaxilla 29.11.: whisper-1 brach im Fenster 364–394 s nach 17 Wörtern ab."""
    laut = bytes([0x90, 0x70]) * 1500          # 30 s, jedes 20-ms-Paar bei −112/112: Stimme
    still = bytes(2 * 1500)
    w = [{"word": "a", "start": 2.5, "end": 2.8}, {"word": "b", "start": 3.0, "end": 9.0}]
    assert al.fenster_loecher(w, 0, 30_000, laut) == [(9_000, 28_000)]
    assert al.fenster_loecher(w, 0, 30_000, still) == []                # Stille ist kein Loch
    dicht = [{"word": "x", "start": t / 10, "end": t / 10 + 0.3} for t in range(0, 300, 25)]
    assert al.fenster_loecher(dicht, 0, 30_000, laut) == []
    assert al.fenster_loecher([], 0, 6_000, laut) == []                 # zu kurz nach den Rändern
    # verschachtelt: ein späteres Wort endet vor dem vorigen; das Loch beginnt erst nach dem längeren
    verschachtelt = [{"word": "a", "start": 2.0, "end": 20.0}, {"word": "b", "start": 3.0, "end": 3.5}]
    assert al.fenster_loecher(verschachtelt, 0, 30_000, laut) == [(20_000, 28_000)]


def test_abgebrochenes_fenster_wird_halbiert_nachgeholt(tmp_path, monkeypatch):
    from ai.services import narrate_jobs as nj
    monkeypatch.setenv("NARRATE_JOBS_DIR", str(tmp_path / "jobs"))
    quelle = tmp_path / "q.wav"
    _ton_wav(quelle, sekunden=30)

    async def holen(url, ziel):
        ziel.write_bytes(quelle.read_bytes())
        return quelle.stat().st_size, "abc"
    aufrufe = []

    async def woerter(mp3, sprache, vorgabe, minuten):
        von, bis = (int(x) for x in mp3.decode().split("-"))
        aufrufe.append((von, bis))
        if (von, bis) == (0, 30_000):                       # ganzes Fenster bricht nach 3 s ab
            return [_w("eins", 1.0, 1.4), _w("zwei", 2.0, 2.4)]
        # Hälften liefern alle 0,5 s ein Wort (relativ zum Teilstück)
        return [_w(f"w{t}", (t - von) / 1000, (t - von) / 1000 + 0.3) for t in range(von, bis - 300, 500)]

    async def diarize(mp3, sprache, namen, refs, minuten):
        return [{"speaker": "A", "start": 0.0, "end": 30.0}]

    async def speichern(rid, erg, peaks):
        erg["abschrift_storage_id"] = 7
    monkeypatch.setattr(ar, "_stueck_mp3", lambda pfad, von, bis: f"{von}-{bis}".encode())
    for k, v in {"_quelle_holen": holen, "_whisper_woerter": woerter, "_diarize": diarize,
                 "_speichern": speichern, "_referenzen_aus": lambda mp3, segs, **kw: ([], [])}.items():
        monkeypatch.setattr(ar, k, v)
    rid = "rs-a9-loch"
    nj.reservieren(rid, "h", kind=ar.KIND)
    asyncio.run(ar._lauf(rid, ar.AbschriftAnfrage(request_id=rid, quelle_storage_id=1, confirm_api_billing=True),
                         "https://s/1"))
    d = nj.lesen(rid)
    assert d["state"] == "done", d.get("error")
    assert sorted(aufrufe) == [(0, 17_000), (0, 30_000), (13_000, 30_000)]
    nh = d["result"]["herkunft"]["wort_fenster"]["nachgeholt"]
    assert nh == [{"von_ms": 0, "bis_ms": 30_000, "vorher": 2, "nachher": len(d["result"]["woerter"]), "uebernommen": True}]
    st = [w["start_ms"] for w in d["result"]["woerter"]]
    assert st == sorted(set(st)) and st[0] == 0 and st[-1] >= 29_000 and len(st) == 60   # ohne Doppel an der Naht
