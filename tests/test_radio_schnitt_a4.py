"""Projekt 32, Paket A4: äh und Füllwörter (Vertrag radio-schnitt-v2, Beitrag 6630).

Ziel: „äh“ aus der Abschrift mit Sicherheit nach Stimmenergie; Füllwörter aus einer
ohne Code ergänzbaren Liste, eingeordnet je Stelle über Jev; bei Jev-Fehler kein
Vorschlag. Gegenfälle: „äh“ ohne Ton bekommt wenig Sicherheit, Jev unter 0,5 kein
Eintrag, fehlendes Urteil kein Eintrag.
"""
import asyncio
import json

from ai.services import vorschlaege as vs
from ai.routes import abschrift_routes as ar


def _w(i, wort, s, e, sicher=True):
    return {"i": i, "wort": wort, "start_ms": s, "ende_ms": e, "sprecher": "S1", "sicher": sicher}


def _peaks(dauer_ms, laut=(), pegel=60):
    n = dauer_ms // 20
    out = bytearray(2 * n)
    for k in range(n):
        if any(a <= k * 20 < b for a, b in laut):
            out[2 * k], out[2 * k + 1] = (-pegel) & 0xFF, pegel
    return bytes(out)


def test_aeh_sicherheit_nach_stimme():
    w = [_w(0, "Also,", 0, 300), _w(1, "äh,", 400, 700), _w(2, "Ähm", 1000, 1300), _w(3, "gut", 1400, 1700)]
    peaks = _peaks(2000, laut=((0, 300), (400, 700), (1400, 1700)))     # „Ähm“ ohne Ton
    e = vs.aeh(w, [], peaks)
    assert [(x["von"]["word_index"], x["sicherheit"]) for x in e] == [(1, 1.0), (2, 0.0)]
    assert all(x["art"] == "raus" and x["filter"] == "aeh" for x in e)


def test_aeh_nie_an_unsicherer_wortzeit():
    """Vertrag Abschnitt 2 (Story-Codex 29.11.): „Ähm“ mit sicher: false, Index 3332 in
    rs-hoaxilla-0003, ließ die Editor-Projektion mit 422 scheitern. Kein Eintrag."""
    w = [_w(0, "passiert", 0, 300), _w(1, "Ähm", 400, 800, sicher=False), _w(2, "äh", 900, 1200), _w(3, "wir", 1300, 1500)]
    e = vs.aeh(w, [], _peaks(2000, laut=((0, 1500),)))
    assert [x["von"]["word_index"] for x in e] == [2]


def test_fuellwortliste_ergaenzbar_ohne_code(tmp_path, monkeypatch):
    datei = tmp_path / "fw.json"
    datei.write_text(json.dumps({"de": ["Gell", "Im  Endeffekt"]}), encoding="utf-8")
    monkeypatch.setenv("FUELLWOERTER_DATEI", str(datei))
    liste = vs.fuellwortliste("de", ["wohl"])
    assert "sozusagen" in liste and "gell" in liste and "im endeffekt" in liste and "wohl" in liste
    assert len(liste) == len(set(liste))


def test_kandidaten_auch_mehrwortig_mit_kontext():
    w = [_w(0, "Das", 0, 100), _w(1, "ist", 100, 200), _w(2, "im", 200, 300), _w(3, "Grunde", 300, 400),
         _w(4, "sozusagen", 400, 600), _w(5, "gut.", 600, 700)]
    k = vs.fuellwort_kandidaten(w, ["im grunde", "sozusagen"], [])
    assert [(c["von"]["i"], c["bis"]["i"], c["text"]) for c in k] == [(2, 3, "im grunde"), (4, 4, "sozusagen")]
    assert "»im Grunde«" in k[0]["kontext"]


def test_fuellwort_nur_mit_urteil_und_ueber_schwelle():
    w = [_w(0, "halt", 0, 100), _w(1, "eben", 200, 300), _w(2, "quasi", 400, 500)]
    k = vs.fuellwort_kandidaten(w, ["halt", "eben", "quasi"], [])
    e = vs.fuellwort_eintraege(k, {0: 0.9, 1: 0.3})                     # 2: kein Urteil (Jev-Fehler)
    assert [(x["von"]["word_index"], x["sicherheit"]) for x in e] == [(0, 0.9)]


def test_jev_anfragen_gebuendelt():
    k = [{"text": "ja", "kontext": f"satz {i} »ja«"} for i in range(10)]
    b = vs.jev_anfragen(k, je_aufruf=8)
    assert len(b) == 2 and set(b[1]["questions"]) == {"s8", "s9"}
    assert b[0]["state"].startswith("[0] satz 0") and all(q["type"] == "noul" for q in b[0]["questions"].values())


def test_also_aeh_wird_ein_eintrag_mit_teilen():
    w = [_w(0, "Gut.", 0, 300), _w(1, "Also", 400, 600), _w(2, "äh", 650, 900), _w(3, "weiter", 1000, 1300)]
    peaks = _peaks(1400, laut=((0, 300), (400, 900), (1000, 1300)))
    k = vs.fuellwort_kandidaten(w, ["also"], [])
    abschrift = {"quelle": {"sha256": "q" * 64}, "abschrift_fp": "sha256:" + "a" * 64, "woerter": w, "unsicher": []}
    liste = vs.erzeugen(abschrift, peaks, 1, {"aeh": True, "fuellwort": True, "pause": False, "wiederholung": True},
                        fuellwort_urteile={0: 0.8}, fuellwort_kandidaten_liste=k)
    e = liste["eintraege"]
    assert len(e) == 1 and e[0]["von"]["word_index"] == 1 and e[0]["bis"]["word_index"] == 2
    assert [t["filter"] for t in e[0]["teile"]] == ["fuellwort", "aeh"]


def test_jev_fehler_ergibt_keine_urteile(monkeypatch):
    from ai.services import jev_service as js
    from ai.services import verarbeitung as v
    monkeypatch.setattr(v, "urteil_pruefen", lambda: None)
    monkeypatch.setattr(js, "schluessel", lambda: "x")
    monkeypatch.setattr(js, "budget_pruefen", lambda kennung=None: None)
    gebucht = []
    monkeypatch.setattr(js, "buchen", lambda *a, **k: gebucht.append(a))

    async def weg(body, **kw):
        raise TimeoutError()
    monkeypatch.setattr(js, "aufrufen", weg)
    k = [{"text": "ja", "kontext": "»ja«"}] * 3
    urteile, fehler = asyncio.run(ar._jev_urteile(k))
    assert urteile == {} and fehler == 1

    async def gut(body, **kw):
        return 200, {"model": "jev-1", "usage": {"input_tokens": 10, "output_tokens": 1},
                     "answers": {"s0": {"type": "noul", "noul": 0.9}, "s2": {"type": "noul", "noul": 0.2}}}, {}
    monkeypatch.setattr(js, "aufrufen", gut)
    urteile, fehler = asyncio.run(ar._jev_urteile(k))
    assert urteile == {0: 0.9, 2: 0.2} and fehler == 0 and gebucht
