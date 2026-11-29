"""Projekt 32, Paket A7: POST /ai/audio/schnitt mit Ankerprüfung (Vertrag radio-schnitt-v2, Abschnitt 5).

Ziel: Anker gegen Abschrift und Vorschlagsliste prüfen und in Suchaufträge in Samples
übersetzen; alle Ankerfehler synchron als 422, nichts still verschoben; Schnittfehler
aus dem Ton als 422 im Job; Länge = Quelle − Σ entfernt. Dazu Range für /datei.
Gegenfälle: veraltetes Wort, nicht benachbarte Lücke, Versatz außerhalb, unbekannter
Eintrag, veraltete Liste, andere Quelle, fehlender Ton.
"""
import hashlib
import json
import time

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from ai.routes import abschrift_routes as ar
from ai.services import schnitt as sn

SR = 1000          # 1 Sample je ms: Rechnung im Kopf nachvollziehbar


def _w(i, wort, s, e):
    return {"i": i, "wort": wort, "start_ms": s, "ende_ms": e, "sprecher": "S1", "sicher": True}


WOERTER = [_w(0, "Heute", 0, 400), _w(1, "wir", 600, 800), _w(2, "wir", 900, 1100), _w(3, "Frage", 1300, 1700),
           _w(4, "Also", 3300, 3600)]
ABSCHRIFT = {"quelle": {"storage_id": 5, "sha256": "c" * 64, "samples": 4000, "sample_rate": SR, "dauer_s": 4.0},
             "abschrift_fp": "sha256:" + "a" * 64, "abschrift_storage_id": 99, "woerter": WOERTER, "unsicher": []}
VORSCHLAEGE = {"abschrift_fp": "sha256:" + "a" * 64, "eintraege": [
    {"id": "e-w", "art": "raus", "filter": "wiederholung"},
    {"id": "e-p", "art": "kuerzen", "filter": "pause", "luecke_ms": 1600, "ziel_ms": 400,
     "anker": {"nach_word_index": 3, "vor_word_index": 4, "expected_nach": "Frage", "expected_vor": "Also"}},
    {"id": "e-a", "art": "raus", "filter": "aeh"}]}


def _wr(i):
    return {"word_index": i, "expected_word": WOERTER[i]["wort"]}


def test_wortrand_wird_suchfenster_200ms_bis_wortmitte():
    a = sn.pruefen([{"eintrag_id": "e-w", "art_wirksam": "raus", "von": _wr(1), "bis": _wr(1)}], ABSCHRIFT, VORSCHLAEGE)
    von, bis = a[0]["von"], a[0]["bis"]
    assert von == {"modus": "suche", "lo": 400, "hi": 700, "nominal": 600, "aussen": -1}   # 600−200 (Heute endet 400), Mitte(„wir“)=700
    assert bis == {"modus": "suche", "lo": 700, "hi": 900, "nominal": 800, "aussen": 1}    # Mitte, 900 = Start des nächsten Worts


def test_suchfenster_nie_ins_behaltene_nachbarwort():
    """Hoaxilla 28.11.: bis zur Wortmitte schnitt „ihr“ an; ein „Und“ ohne Länge fiel ganz weg."""
    eng = dict(ABSCHRIFT, woerter=[_w(0, "so", 0, 100), _w(1, "ja", 150, 400), _w(2, "gut", 450, 600),
                                   _w(3, "Und", 1000, 1000), _w(4, "ähm", 1120, 1380), _w(5, "ihr", 1400, 1480)])
    a = sn.Pruefung(eng, VORSCHLAEGE)
    assert a._grenze("e", {"word_index": 1, "expected_word": "ja"}, "von")["lo"] == 100       # Ende von „so“
    assert a._grenze("e", {"word_index": 1, "expected_word": "ja"}, "bis")["hi"] == 450       # Start von „gut“
    g = a._grenze("e", {"word_index": 4, "expected_word": "ähm"}, "von")
    assert g["lo"] == 1080 and g["hi"] == 1250                                                # Und ohne Länge: 80 ms Schutz
    assert a._grenze("e", {"word_index": 4, "expected_word": "ähm"}, "bis")["hi"] == 1400


def test_wortschnitt_traegt_mindestabdeckung():
    a = sn.pruefen([{"eintrag_id": "e-w", "art_wirksam": "raus", "von": _wr(1), "bis": _wr(2)}], ABSCHRIFT, VORSCHLAEGE)
    assert a[0]["wort"] == [600, 1100] and a[0]["abdeckung_min"] == 0.7


def test_grenzfall_story_codex_harte_grenzen():
    """Story-Codex 28.11.: „und“ [500,500], „äh“ [520,740], „ja“ [720,900] lieferte [520,630]
    und [630,740]; zulässig sind frühestens 580 (Und + 80 ms Schutz) und spätestens 720 (ja)."""
    f = dict(ABSCHRIFT, woerter=[_w(0, "und", 500, 500), _w(1, "äh", 520, 740), _w(2, "ja", 720, 900)])
    a = sn.Pruefung(f, VORSCHLAEGE)
    von = a._grenze("e", {"word_index": 1, "expected_word": "äh"}, "von")
    bis = a._grenze("e", {"word_index": 1, "expected_word": "äh"}, "bis")
    assert (von["lo"], von["hi"]) == (580, 630) and (bis["lo"], bis["hi"]) == (630, 720)
    assert von["lo"] > von["nominal"] and bis["hi"] < bis["nominal"]          # Wortrand liegt außerhalb: egal


def test_kein_raum_zwischen_den_nachbarn_ist_422():
    eng = dict(ABSCHRIFT, woerter=[_w(0, "und", 500, 500), _w(1, "äh", 560, 580), _w(2, "ja", 590, 900)])
    with pytest.raises(HTTPException) as e:
        sn.pruefen([{"eintrag_id": "e-a", "art_wirksam": "raus", "von": {"word_index": 1, "expected_word": "äh"},
                     "bis": {"word_index": 1, "expected_word": "äh"}}], eng, VORSCHLAEGE)
    d = e.value.detail
    assert e.value.status_code == 422 and d["error"] == "kein_stiller_schnitt"
    assert d["eintraege"][0]["seite"] == "von" and d["eintraege"][0]["lo"] > d["eintraege"][0]["hi"]


def test_kuerzen_ohne_und_mit_hand():
    a = sn.pruefen([{"eintrag_id": "e-p", "art_wirksam": "kuerzen", "ziel_ms": 400,
                     "anker": VORSCHLAEGE["eintraege"][1]["anker"]}], ABSCHRIFT, VORSCHLAEGE)
    assert a[0]["stille"] == {"lo": 1500, "hi": 3450, "ziel": 400}
    von = {**VORSCHLAEGE["eintraege"][1]["anker"], "versatz_samples": 150, "hand": True}
    a = sn.pruefen([{"eintrag_id": "e-p", "art_wirksam": "kuerzen", "ziel_ms": 400,
                     "anker": VORSCHLAEGE["eintraege"][1]["anker"], "von": von}], ABSCHRIFT, VORSCHLAEGE)
    assert a[0]["hand_von"] == {"punkt": 1850, "laenge": 1200, "luecke_ende": 3300}        # Vertragsbeispiel


def test_lueckenpunkt_hand_und_analyse():
    g = {"nach_word_index": 1, "vor_word_index": 2, "expected_nach": "wir", "expected_vor": "wir",
         "versatz_samples": 30}
    a = sn.pruefen([{"eintrag_id": "e-a", "art_wirksam": "raus", "von": {**g, "hand": False},
                     "bis": {**g, "versatz_samples": 90, "hand": True}}], ABSCHRIFT, VORSCHLAEGE)
    assert a[0]["von"] == {"modus": "naechste", "punkt": 830, "max": 50}
    assert a[0]["bis"] == {"modus": "fest", "punkt": 890}


def test_alle_ankerfehler_auf_einmal():
    with pytest.raises(HTTPException) as e:
        sn.pruefen([
            {"eintrag_id": "e-w", "art_wirksam": "raus", "von": {"word_index": 1, "expected_word": "Wir"}, "bis": _wr(1)},
            {"eintrag_id": "e-a", "art_wirksam": "raus",
             "von": {"nach_word_index": 1, "vor_word_index": 3, "expected_nach": "wir", "expected_vor": "Frage",
                     "versatz_samples": 0, "hand": False}, "bis": _wr(2)},
            {"eintrag_id": "e-p", "art_wirksam": "kuerzen", "ziel_ms": 400,
             "anker": VORSCHLAEGE["eintraege"][1]["anker"],
             "von": {**VORSCHLAEGE["eintraege"][1]["anker"], "versatz_samples": 1601, "hand": True}},
            {"eintrag_id": "e-x", "art_wirksam": "raus", "von": _wr(0), "bis": _wr(0)}], ABSCHRIFT, VORSCHLAEGE)
    d = e.value.detail
    assert e.value.status_code == 422 and d["error"] == "anker_fehler"
    assert {(f["eintrag_id"], f["grund"]) for f in d["eintraege"]} == {
        ("e-w", "anker_veraltet"), ("e-a", "anker_nicht_benachbart"), ("e-p", "anker_ausserhalb_luecke"),
        ("e-x", "eintrag_unbekannt")}
    falsch = [f for f in d["eintraege"] if f["grund"] == "anker_veraltet"][0]
    assert falsch["erwartet"] == "Wir" and falsch["gefunden"] == "wir"


def test_anfang_der_aufnahme_als_luecke():
    a = sn.Pruefung(ABSCHRIFT, VORSCHLAEGE)
    assert a._lueckenpunkt("e", {"nach_word_index": None, "vor_word_index": 0, "expected_vor": "Heute",
                                 "versatz_samples": 0, "hand": True}) == {"modus": "fest", "punkt": 0}


# ── Route ────────────────────────────────────────────────────────────────────

@pytest.fixture
def umgebung(tmp_path, monkeypatch):
    from ai.services import narrate_jobs as nj
    monkeypatch.setenv("NARRATE_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(ar, "_aufrufer", lambda *a, **k: "test")
    monkeypatch.setattr(ar, "FASSUNG_PYTHON", "/bin/true")
    nj.reservieren("rs-abschrift-07", "h", kind=ar.KIND)
    nj.abschliessen("rs-abschrift-07", ABSCHRIFT)
    vbytes = json.dumps(VORSCHLAEGE).encode()
    nj.reservieren("rs-vorschlag-07", "h", kind=ar.KIND_V)
    nj.abschliessen("rs-vorschlag-07", {"vorschlaege_storage_id": 77})
    ar._vorschlaege_pfad("rs-vorschlag-07").write_bytes(vbytes)
    # Fassung als Ton
    nj.reservieren("rs-fassung-07", "h", kind=ar.KIND_F)
    nj.abschliessen("rs-fassung-07", {"abschrift_storage_id": 99, "abschrift_fp": ABSCHRIFT["abschrift_fp"],
                                      "quelle": {"sha256_geladen": "c" * 64}})
    ar._fassung_pfad("rs-fassung-07").write_bytes(b"RIFF" + bytes(2000))
    stand = {"rc": 0, "auftraege": None}

    async def rechnen(ton, auftraege, aus, einst, frist_s, puls=None):
        stand["auftraege"], stand["ton"], stand["einst"] = auftraege, ton, einst
        if stand["rc"] == 4:
            return 4, {"error": "kein_stiller_schnitt", "eintraege": [{"eintrag_id": "e-w", "grund": "kein_stiller_schnitt"}]}, ""
        aus.write_bytes(b"RIFF" + bytes(500))
        return 0, {"samples_quelle": 4000, "samples": stand.get("samples", 4000 - 300), "sample_rate": SR, "kanaele": 2,
                   "dauer_s": 3.7, "entfernt": {"e-w": [575, 875]}, "lufs": -23.0, "ffmpeg": {"lufs": -23.0},
                   "messung": {"schwelle_db": -40, "anzahl": 2, "schnittstellen": []}}, ""
    monkeypatch.setattr(ar, "_schnitt_rechnen", rechnen)
    monkeypatch.setattr(ar, "_pcm_mono", lambda p, sr: bytes(2 * 4000))

    async def kein_storage(**kw):
        raise RuntimeError("kein storage im test")
    import ai.clients.storage_client as sc
    monkeypatch.setattr(sc, "save_file_and_record", kein_storage)
    a = FastAPI()
    a.include_router(ar.router, prefix="/ai")
    with TestClient(a) as c:
        yield c, stand, vbytes


def _rumpf(vbytes, rid="rs-schnitt-01", **kw):
    d = {"request_id": rid, "quelle_storage_id": 5, "quelle_sha256": "c" * 64, "abschrift_storage_id": 99,
         "abschrift_fp": ABSCHRIFT["abschrift_fp"], "vorschlaege_storage_id": 77,
         "vorschlaege_fp": "sha256:" + hashlib.sha256(vbytes).hexdigest(), "ton": "rs-fassung-07",
         "eintraege": [{"eintrag_id": "e-w", "art_wirksam": "raus", "von": _wr(1), "bis": _wr(1)}]}
    d.update(kw)
    return d


def _warten(c, rid):
    for _ in range(100):
        d = c.get(f"/ai/audio/schnitt/{rid}").json()
        if d["status"] != "laeuft":
            return d
        time.sleep(0.05)
    return d


def test_schnitt_ende_zu_ende(umgebung):
    c, stand, vb = umgebung
    r = c.post("/ai/audio/schnitt", json=_rumpf(vb))
    assert r.status_code == 202, r.text
    d = _warten(c, "rs-schnitt-01")
    assert d["status"] == "fertig", d
    e = d["ergebnis"]
    assert e["angewandt"] == ["e-w"] and e["entfernt"] == {"e-w": [575, 875]} and e["samples"] == 3700
    assert e["ton"] == "rs-fassung-07" and str(stand["ton"]).endswith("rs-fassung-07.fassung.wav")
    assert stand["einst"]["schwelle_db"] == -40.0 and stand["auftraege"][0]["von"]["modus"] == "suche"
    # Range auf /datei
    voll = c.get("/ai/audio/schnitt/rs-schnitt-01/datei")
    teil = c.get("/ai/audio/schnitt/rs-schnitt-01/datei", headers={"Range": "bytes=0-63"})
    assert voll.status_code == 200 and voll.headers["accept-ranges"] == "bytes"
    assert teil.status_code == 206 and teil.content == voll.content[:64]
    assert teil.headers["content-range"] == f"bytes 0-63/{len(voll.content)}"
    ende = c.get("/ai/audio/schnitt/rs-schnitt-01/datei", headers={"Range": "bytes=-10"})
    assert ende.status_code == 206 and ende.content == voll.content[-10:]
    assert c.get("/ai/audio/schnitt/rs-schnitt-01/datei", headers={"Range": "bytes=99999-"}).status_code == 416


def test_ankerfehler_synchron_ohne_job(umgebung):
    c, stand, vb = umgebung
    r = c.post("/ai/audio/schnitt", json=_rumpf(vb, rid="rs-schnitt-02", eintraege=[
        {"eintrag_id": "e-w", "art_wirksam": "raus", "von": {"word_index": 1, "expected_word": "uns"}, "bis": _wr(1)}]))
    assert r.status_code == 422 and r.json()["detail"]["error"] == "anker_veraltet"
    assert c.get("/ai/audio/schnitt/rs-schnitt-02").status_code == 404 and stand["auftraege"] is None


def test_stillefehler_im_job_als_422(umgebung):
    c, stand, vb = umgebung
    stand["rc"] = 4
    c.post("/ai/audio/schnitt", json=_rumpf(vb, rid="rs-schnitt-03"))
    d = _warten(c, "rs-schnitt-03")
    assert d["status"] == "fehler" and d["fehler"]["error"] == "kein_stiller_schnitt"
    assert d["fehler"]["eintraege"][0]["eintrag_id"] == "e-w"


def test_laenge_muss_stimmen(umgebung):
    c, stand, vb = umgebung
    stand["samples"] = 3701
    c.post("/ai/audio/schnitt", json=_rumpf(vb, rid="rs-schnitt-04"))
    assert _warten(c, "rs-schnitt-04")["fehler"]["error"] == "schnitt_laenge_falsch"


@pytest.mark.parametrize("aenderung,status,code", [
    ({"ton": None}, 422, "ton_fehlt"),
    ({"ton": "rs-gibtsnicht"}, 422, "ton_unbekannt"),
    ({"vorschlaege_fp": "sha256:" + "0" * 64}, 422, "vorschlaege_veraltet"),
    ({"quelle_sha256": "f" * 64}, 409, "quelle_geaendert"),
    ({"quelle_sha256": "f" * 64, "ton": "original"}, 409, "quelle_geaendert"),
    ({"abschrift_fp": "sha256:" + "b" * 64}, 422, "anker_veraltet"),
    ({"format": "mp3"}, 422, "format_ungueltig"),
])
def test_bindungsfehler(umgebung, aenderung, status, code):
    c, _, vb = umgebung
    r = c.post("/ai/audio/schnitt", json=_rumpf(vb, rid="rs-schnitt-05", **aenderung))
    assert r.status_code == status and r.json()["detail"]["error"] == code, r.text


def test_lautstaerke_db_je_sprecher():
    e = ar.FassungEinstellungen(lautstaerke_db={"S1": 3.5, "S2": -12})
    assert e.model_dump()["lautstaerke_db"] == {"S1": 3.5, "S2": -12.0}
    for falsch in ({"S1": 12.5}, {"Sabrina": 1.0}):
        with pytest.raises(Exception):
            ar.FassungEinstellungen(lautstaerke_db=falsch)


def test_recht_fuer_schnitt():
    from ai.services import dienst_jwt as dj
    assert dj.recht_fuer("POST", "/ai/audio/schnitt") == "ai:transcribe"
    assert dj.recht_fuer("GET", "/ai/audio/schnitt/rs-1/datei") == "ai:transcribe"


# ── S8: eigene Schnitte ohne Vorschlag ──────────────────────────────────────

M1, M2 = "m-" + "0123456789abcdef" * 2, "m-" + "f" * 32


def _m(eid=M1, von=1150, bis=1250, **kw):
    return {"eintrag_id": eid, "ursprung": "manuell", "art_wirksam": "raus",
            "von": {"sample": von, "hand": True}, "bis": {"sample": bis, "hand": True}, **kw}


def test_eigener_schnitt_wird_fester_auftrag():
    a = sn.pruefen([_m(), _m(M2, 0, 4000)], ABSCHRIFT, VORSCHLAEGE)
    assert a[0] == {"eintrag_id": M1, "art": "raus", "ursprung": "manuell",
                    "von": {"modus": "fest", "punkt": 1150}, "bis": {"modus": "fest", "punkt": 1250}}
    assert a[1]["von"]["punkt"] == 0 and a[1]["bis"]["punkt"] == 4000        # Ränder der Quelle erlaubt


@pytest.mark.parametrize("eintrag,feld", [
    (_m(eid="m-" + "A" * 32), "eintrag_id"),
    (_m(eid="e-w"), "eintrag_id"),                                          # Vorschlags-ID als eigener Schnitt
    (_m(eid="m-" + "a" * 31), "eintrag_id"),
    (_m(von=1250, bis=1250), "bis"),
    (_m(von=1300, bis=1200), "bis"),
    (_m(bis=4001), "bis"),
    (_m(von=-1), "von"),
    ({**_m(), "von": {"sample": 1150}}, "von"),                              # hand fehlt
    ({**_m(), "von": {"sample": 1150, "hand": False}}, "von"),
    ({**_m(), "bis": {"sample": 1250.0, "hand": True}}, "bis"),
    ({**_m(), "bis": {"sample": True, "hand": True}}, "bis"),
    ({**_m(), "von": _wr(1)}, "von"),                                         # Wortanker gilt hier nicht
])
def test_eigener_schnitt_ungueltig(eintrag, feld):
    with pytest.raises(HTTPException) as e:
        sn.pruefen([eintrag], ABSCHRIFT, VORSCHLAEGE)
    f = e.value.detail["eintraege"][0]
    assert e.value.status_code == 422 and f["grund"] == "manuell_ungueltig" and f["feld"] == feld, f


def test_eigener_schnitt_nur_raus_und_ursprung_geprueft():
    with pytest.raises(HTTPException) as e:
        sn.pruefen([_m(art_wirksam="kuerzen"), {"eintrag_id": "e-w", "ursprung": "ki", "art_wirksam": "raus",
                                                 "von": _wr(1), "bis": _wr(1)}], ABSCHRIFT, VORSCHLAEGE)
    assert e.value.detail["codes"] == ["art_ungueltig", "ursprung_ungueltig"]
    # unbekannte Vorschlags-ID bleibt Fehler, auch mit ursprung "vorschlag"
    with pytest.raises(HTTPException) as e:
        sn.pruefen([{"eintrag_id": "e-x", "ursprung": "vorschlag", "art_wirksam": "raus"}], ABSCHRIFT, VORSCHLAEGE)
    assert e.value.detail["error"] == "eintrag_unbekannt"
    # doppelte eigene ID
    with pytest.raises(HTTPException) as e:
        sn.pruefen([_m(), _m(von=2000, bis=2100)], ABSCHRIFT, VORSCHLAEGE)
    assert e.value.detail["error"] == "doppelt"


def test_eigener_schnitt_neben_vorschlag_ueber_die_route(umgebung):
    c, stand, vb = umgebung
    r = c.post("/ai/audio/schnitt", json=_rumpf(vb, rid="rs-schnitt-s8", eintraege=[
        {"eintrag_id": "e-w", "art_wirksam": "raus", "von": _wr(1), "bis": _wr(1)}, _m(von=2000, bis=3000)]))
    assert r.status_code == 202, r.text
    assert _warten(c, "rs-schnitt-s8")["status"] == "fertig"
    assert [a["eintrag_id"] for a in stand["auftraege"]] == ["e-w", M1]
    assert stand["auftraege"][1]["von"] == {"modus": "fest", "punkt": 2000}
    r = c.post("/ai/audio/schnitt", json=_rumpf(vb, rid="rs-schnitt-s8b", eintraege=[_m(von=3000, bis=2000)]))
    assert r.status_code == 422 and r.json()["detail"]["eintraege"][0]["grund"] == "manuell_ungueltig"
