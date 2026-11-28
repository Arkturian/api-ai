"""Projekt 32, Paket A5: inhaltliche Markierungen (Vertrag radio-schnitt-v2, Beitrag 6630).

Ziel: Sinnabschnitte im Code, ein Modellaufruf über die Abos, Prüfung der Antwort im
Code, Markierungen `wiederholung_inhalt` (mit `verweis` auf die erste Stelle) und
`abschweifung` (mit `thema`, `verweis` auf die Rückkehr oder null), Jev-Sicherheit,
Lauf im Hintergrund. Gegenfälle: Verweis auf einen späteren Abschnitt, Rückkehr vor
dem Ende, Grenze in `unsicher`, Kunden-Mandant, bezahlter Anbieter, Modellfehler,
ungültige Antwort, Jev-Fehler.
"""
import asyncio
import json
import time

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from ai.services import vorschlaege as vs
from ai.routes import abschrift_routes as ar


def _w(i, wort, s, e, sprecher="S1", sicher=True):
    return {"i": i, "wort": wort, "start_ms": s, "ende_ms": e, "sprecher": sprecher, "sicher": sicher}


def _sendung():
    """Vier Abschnitte: S1 (0–20 s), S2 (20–40 s), S1 (40–60 s), S2 (60–80 s), je 10 Wörter."""
    w, i = [], 0
    for blk, spr in enumerate(("S1", "S2", "S1", "S2")):
        for k in range(10):
            s = blk * 20_000 + k * 2000
            w.append(_w(i, f"w{i}", s, s + 1500, spr))
            i += 1
    return w


def test_abschnitte_bei_sprecherwechsel_und_pause():
    teile = vs.abschnitte(_sendung())
    assert [(a["nr"], a["von_i"], a["bis_i"], a["sprecher"]) for a in teile] == \
        [(1, 0, 9, "S1"), (2, 10, 19, "S2"), (3, 20, 29, "S1"), (4, 30, 39, "S2")]
    # ein Sprecher, eine lange Pause nach 16 s: neuer Abschnitt
    w = [_w(k, "x", k * 2000, k * 2000 + 1500) for k in range(9)] + [_w(9, "y", 30_000, 30_500)]
    assert [(a["von_i"], a["bis_i"]) for a in vs.abschnitte(w)] == [(0, 8), (9, 9)]
    # kurze Pause in einem jungen Abschnitt: kein Schnitt
    w = [_w(0, "a", 0, 500), _w(1, "b", 3000, 3500)]
    assert len(vs.abschnitte(w)) == 1


def _daten():
    return {"abschnitte": [{"nr": 1, "thema": "Schule", "kernaussage": "Kinder brauchen Zeit."}],
            "wiederholungen": [{"abschnitt": 3, "wie_abschnitt": 1, "ergaenzt": ""},
                               {"abschnitt": 1, "wie_abschnitt": 3, "ergaenzt": ""},     # Verweis nach vorn
                               {"abschnitt": 9, "wie_abschnitt": 1, "ergaenzt": ""}],    # unbekannt
            "abschweifungen": [{"von_abschnitt": 2, "bis_abschnitt": 2, "bezug": "Schule", "aktuell": "Urlaub",
                                "rueckkehr_abschnitt": 3},
                               {"von_abschnitt": 3, "bis_abschnitt": 4, "bezug": "Schule", "aktuell": "Sport",
                                "rueckkehr_abschnitt": None},
                               {"von_abschnitt": 2, "bis_abschnitt": 3, "bezug": "a", "aktuell": "b",
                                "rueckkehr_abschnitt": 3}]}                                # Rückkehr im Bereich


def test_markierungen_aus_geprueften_antworten():
    w = _sendung()
    teile = vs.abschnitte(w)
    e = vs.semantik_eintraege(_daten(), teile, w, {("w", 0): 0.8, ("a", 1): 0.6})
    assert [(x["filter"], x["von"]["word_index"], x["bis"]["word_index"]) for x in e] == \
        [("wiederholung_inhalt", 20, 29), ("abschweifung", 10, 19), ("abschweifung", 20, 39)]
    wh, ab1, ab2 = e
    assert wh["art"] == "markierung" and wh["verweis"] == {"von": {"word_index": 0, "expected_word": "w0"},
                                                          "bis": {"word_index": 9, "expected_word": "w9"}}
    assert wh["sicherheit"] == 0.8 and "Kinder brauchen Zeit." in wh["begruendung"]
    assert ab1["verweis"]["von"]["word_index"] == 20 and ab1["thema"] == {"bezug": "Schule", "aktuell": "Urlaub"}
    assert ab1["sicherheit"] is None and ab2["verweis"] is None and ab2["sicherheit"] == 0.6
    assert wh["von_s"] == 40.0 and wh["bis_s"] == 59.5


def test_keine_grenze_in_unsicher():
    w = _sendung()
    w[20]["sicher"] = False                                     # Anfang von A3 unsicher → rückt auf 21
    unsicher = [{"von_ms": 0, "bis_ms": 20_000, "grund": "ueberlappung"}]    # A1 ganz unsicher
    e = vs.semantik_eintraege(_daten(), vs.abschnitte(w), w, {}, unsicher)
    assert ("wiederholung_inhalt" in [x["filter"] for x in e]) is False      # Verweis auf A1 hat keine Grenze
    ab = [x for x in e if x["filter"] == "abschweifung"]
    assert ab[0]["verweis"]["von"]["word_index"] == 21 and ab[1]["von"]["word_index"] == 21


def test_markierung_bleibt_beim_zusammenlegen_und_id_haengt_am_verweis():
    w = _sendung()
    teile = vs.abschnitte(w)
    sem = vs.semantik_eintraege(_daten(), teile, w)
    abschrift = {"quelle": {"sha256": "q" * 64}, "abschrift_fp": "sha256:" + "a" * 64, "woerter": w, "unsicher": []}
    liste = vs.erzeugen(abschrift, bytes(2 * 4000), 1, {"wiederholung": True, "pause": False}, semantik=sem)
    m = [x for x in liste["eintraege"] if x["art"] == "markierung"]
    assert len(m) == 3 and all(x["id"].startswith("e-") for x in m)
    anders = dict(sem[0], verweis={"von": sem[0]["von"], "bis": sem[0]["bis"]})
    assert vs.eintrag_id("q" * 64, "sha256:" + "a" * 64, anders) != m[[x["filter"] for x in m].index("wiederholung_inhalt")]["id"]


def test_jev_fragen_je_markierung():
    w = _sendung()
    teile = vs.abschnitte(w)
    f = vs.semantik_jev(_daten(), teile)
    assert [(k, umk) for k, _b, umk in f] == [(("w", 0), True), (("w", 1), True), (("a", 0), False),
                                              (("a", 1), False), (("a", 2), False)]
    assert all(list(b["questions"].values())[0]["type"] == "noul" for _k, b, _u in f)


# ── _semantik: Tore und Fehler ───────────────────────────────────────────────

def _abschrift():
    return {"quelle": {"sha256": "q" * 64}, "abschrift_fp": "sha256:" + "a" * 64, "woerter": _sendung(), "unsicher": []}


@pytest.fixture
def modell(monkeypatch):
    from ai.services import kette as k
    aufrufe = []
    antwort = {"text": json.dumps(_daten())}

    class Out:
        def __init__(self, t):
            self.response = t

    async def laufen(rufen, wahl, budget, nur, fs, fr, reihe=None):
        aufrufe.append({"wahl": wahl, "reihe": reihe})
        if isinstance(antwort["text"], Exception):
            raise antwort["text"]
        return {"out": Out(antwort["text"]), "weg": "agy", "model": "m", "versucht": []}
    monkeypatch.setattr(k, "laufen", laufen)
    monkeypatch.setenv("KI_VERARBEITUNG", "hydrogen")

    async def jev(anfragen):
        return {("w", 0): 0.9}
    monkeypatch.setattr(ar, "_jev_noul", jev)
    return aufrufe, antwort


def test_semantik_laeuft_ueber_die_rolle(modell):
    aufrufe, _ = modell
    e, info = asyncio.run(ar._semantik(_abschrift(), "kurz halten", {"wiederholung_inhalt": True, "abschweifung": False}))
    assert [x["filter"] for x in e] == ["wiederholung_inhalt"] and e[0]["sicherheit"] == 0.9
    assert aufrufe == [{"wahl": {"agy": {"model": "gemini-4-hydrogen-low"}}, "reihe": ["agy"]}]
    assert info["modell"] == "agy:m" and info["abschnitte"] == 4 and info["markierungen"] == 1
    assert info["vom_modell"] == {"wiederholungen": 3, "abschweifungen": 3}


def test_kunde_und_bezahlter_anbieter_laufen_nicht(modell, monkeypatch):
    from ai.services import aufruf
    aufrufe, _ = modell
    marke = aufruf.KONTEXT.set({"tenant": "kunde1"})
    try:
        e, info = asyncio.run(ar._semantik(_abschrift(), None, {"wiederholung_inhalt": True}))
    finally:
        aufruf.KONTEXT.reset(marke)
    assert e == [] and info["nicht_gelaufen"] == "kunden_mandant"
    monkeypatch.setenv("KI_VERARBEITUNG", "openai")
    e, info = asyncio.run(ar._semantik(_abschrift(), None, {"wiederholung_inhalt": True}))
    assert e == [] and info["nicht_gelaufen"] == "nur_abo" and aufrufe == []


def test_modellfehler_und_ungueltige_antwort(modell):
    _, antwort = modell
    antwort["text"] = HTTPException(status_code=429, detail={"error": "kontingent"})
    e, info = asyncio.run(ar._semantik(_abschrift(), None, {"abschweifung": True}))
    assert e == [] and info["nicht_gelaufen"] == "kontingent"
    antwort["text"] = '{"abschnitte": []}'
    e, info = asyncio.run(ar._semantik(_abschrift(), None, {"abschweifung": True}))
    assert e == [] and info["nicht_gelaufen"].startswith("antwort_ungueltig:pflichtfelder_fehlen")


def test_jev_noul_umkehren_und_fehler(monkeypatch):
    from ai.services import jev_service as js
    from ai.services import verarbeitung as v
    monkeypatch.setattr(v, "urteil_pruefen", lambda: None)
    monkeypatch.setattr(js, "schluessel", lambda: "x")
    monkeypatch.setattr(js, "budget_pruefen", lambda kennung=None: None)
    monkeypatch.setattr(js, "buchen", lambda *a, **k: None)
    antworten = iter([TimeoutError(), (200, {"answers": {"neu": {"noul": 0.2}}, "usage": {}}, {}),
                      (200, {"answers": {"weg": {"noul": 0.7}}, "usage": {}}, {})])

    async def aufrufen(body, **kw):
        a = next(antworten)
        if isinstance(a, Exception):
            raise a
        return a
    monkeypatch.setattr(js, "aufrufen", aufrufen)
    b = {"state": "s", "questions": {"q": {"type": "noul", "instructions": "?"}}}
    r = asyncio.run(ar._jev_noul([(("w", 0), b, True), (("w", 1), b, True), (("a", 0), b, False)]))
    assert r == {("w", 1): 0.8, ("a", 0): 0.7}


# ── Route im Hintergrund ─────────────────────────────────────────────────────

@pytest.fixture
def client(tmp_path, monkeypatch, modell):
    from ai.services import narrate_jobs as nj
    monkeypatch.setenv("NARRATE_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(ar, "_aufrufer", lambda *a, **k: "test")

    async def kein_storage(**kw):
        raise RuntimeError("kein storage im test")
    import ai.clients.storage_client as sc
    monkeypatch.setattr(sc, "save_file_and_record", kein_storage)
    abschrift = dict(_abschrift(), abschrift_storage_id=99)
    nj.reservieren("rs-abschrift-05", "h", kind=ar.KIND)
    nj.abschliessen("rs-abschrift-05", abschrift)
    ar._peaks_pfad("rs-abschrift-05").write_bytes(bytes(2 * 4000))
    a = FastAPI()
    a.include_router(ar.router, prefix="/ai")
    with TestClient(a) as c:
        yield c


def test_route_rechnet_markierungen_im_hintergrund(client):
    rumpf = {"request_id": "rs-vorschlag-a5", "abschrift_storage_id": 99, "abschrift_fp": "sha256:" + "a" * 64,
             "filter": {"wiederholung": False, "pause": False, "wiederholung_inhalt": True, "abschweifung": True}}
    r = client.post("/ai/audio/vorschlaege", json=rumpf)
    assert r.status_code == 202, r.text
    for _ in range(50):
        d = client.get("/ai/audio/vorschlaege/rs-vorschlag-a5").json()
        if d.get("status") == "fertig":
            break
        time.sleep(0.05)
    assert d["status"] == "fertig", d
    datei = json.loads(client.get("/ai/audio/vorschlaege/rs-vorschlag-a5/datei").content)
    assert sorted({e["filter"] for e in datei["eintraege"]}) == ["abschweifung", "wiederholung_inhalt"]
    assert all(e["art"] == "markierung" for e in datei["eintraege"])
    assert datei["semantik"]["modell"] == "agy:m" and datei["nicht_gebaut"] == []
    roh = json.loads(ar._vorschlaege_pfad("rs-vorschlag-a5").with_suffix(".semantik.json").read_text())
    assert roh["weg"] == "agy" and json.loads(roh["text"])["wiederholungen"]


def test_abschnittsnummer_wie_im_prompt():
    """Hoaxilla-Messung 28.11.: das Modell antwortete mit "A48" statt 48, die Markierung fiel weg."""
    w = _sendung()
    d = {"abschnitte": [], "wiederholungen": [{"abschnitt": "A3", "wie_abschnitt": "A1", "ergaenzt": ""}],
         "abschweifungen": [{"von_abschnitt": "A2", "bis_abschnitt": "2", "bezug": "x", "aktuell": "y",
                             "rueckkehr_abschnitt": "A3"}]}
    teile = vs.abschnitte(w)
    assert [x["filter"] for x in vs.semantik_eintraege(d, teile, w)] == ["wiederholung_inhalt", "abschweifung"]
    assert len(vs.semantik_jev(d, teile)) == 2
