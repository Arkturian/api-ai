"""#5143: Jeder agy-Versuch ins Kostenbuch, auch ein abgelehnter; Aufrufer ohne Kennung benannt.

Alex, 05.12.2026: nachvollziehen, wer das Gemini-Kontingent verbraucht. Bis hierher buchte nur der
erfolgreiche Lauf; abgelehnte Laeufe (kontingent, 502) und Abweisungen ohne Google-Aufruf
(Tagesdeckel, vermerkt) fehlten, Aufrufer ohne Kennung hiessen in /ai/kosten nur ANONYM.

Am echten Aufrufpfad (REST) mit der agy-Attrappe aus #4990, ohne Konto und Netz."""
import json
from datetime import datetime, timedelta

import pytest

from ai.services import agy_rueckfall as ar
from ai.services import ki_wege as kw
from ai.services import kostenbuch as kb
from tests.test_4990_agy_rueckfall import RUECKFALL, agy, client, umgebung  # noqa: F401  (Fixtures)

SCHLUESSEL = "dienst"


@pytest.fixture(autouse=True)
def buch(monkeypatch, tmp_path, umgebung):  # noqa: F811
    monkeypatch.setenv("KOSTENBUCH_DIR", str(tmp_path / "kostenbuch"))
    monkeypatch.setenv("AUFRUFER_LOG_DIR", str(tmp_path / "aufrufer"))
    monkeypatch.setenv("COST_TRACKER_DATA_DIR", str(tmp_path / "tracker"))
    from ai.services.gemini_cli_cost_tracker import gemini_cli_cost_tracker as tr
    monkeypatch.setattr(tr, "data_dir", tmp_path / "tracker")
    return tmp_path


def _agy_zeilen(tmp_path):
    out = []
    for p in sorted((tmp_path / "kostenbuch").glob("*.jsonl")):
        out += [json.loads(z) for z in p.read_text().splitlines()]
    return [z for z in out if z["anbieter"] == "agy"]


def _gemini(client, modell="gemini-4-hydrogen-low", **kopf):  # noqa: F811
    return client.post("/ai/gemini", json={"prompt": "x", "model": modell},
                       headers={"X-Agent-Name": "Tester", **kopf})


# --- Laeufe ------------------------------------------------------------------

def test_abgelehnter_lauf_wird_gebucht(client, agy, buch):  # noqa: F811
    r = _gemini(client)
    assert r.status_code == 502 and r.json()["detail"]["error"] == "kontingent", r.text
    z = _agy_zeilen(buch)
    assert len(z) == 1, z
    assert z[0]["ergebnis"] == "kontingent" and z[0]["modell"] == "gemini-4-hydrogen-low"
    assert z[0]["aufrufer"] == "Tester" and z[0]["pfad"] == "/ai/gemini" and "vorab" not in z[0]


def test_erfolg_traegt_ergebnis_ok(client, agy, buch):  # noqa: F811
    agy.gemini_leer = False
    assert _gemini(client).status_code == 200
    z = _agy_zeilen(buch)
    assert [(x["ergebnis"], x["tokens_ein"], x["tokens_aus"]) for x in z] == [("ok", 10, 2)]


def test_kaputter_lauf_ist_fehler(client, agy, buch):  # noqa: F811
    agy.gemini_leer = False
    agy.gemini_kaputt = True
    assert _gemini(client).status_code >= 500
    assert [x["ergebnis"] for x in _agy_zeilen(buch)] == ["fehler"]


def test_rueckfall_bucht_jeden_versuch(client, agy, buch, monkeypatch):  # noqa: F811
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    assert _gemini(client).status_code == 200
    z = _agy_zeilen(buch)
    assert [(x["modell"], x["ergebnis"]) for x in z] == [
        ("gemini-4-hydrogen-low", "kontingent"), ("claude-sonnet-5-5-low", "ok")]


def test_vermerkt_wird_vorab_gebucht(client, agy, buch, monkeypatch):  # noqa: F811
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    _gemini(client)
    agy.modelle.clear()
    assert _gemini(client).status_code == 200
    assert agy.modelle == ["claude-sonnet-5-5-low"]          # Gemini nicht gefragt ...
    z = _agy_zeilen(buch)[2:]
    assert [(x["modell"], x["ergebnis"], x.get("vorab")) for x in z] == [
        ("gemini-4-hydrogen-low", "vermerkt", True), ("claude-sonnet-5-5-low", "ok", None)]


def test_tagesdeckel_hydrogen_wird_gebucht(client, agy, buch, monkeypatch):  # noqa: F811
    agy.gemini_leer = False
    monkeypatch.setenv("CLAUDE_ROUTE", "hydrogen")
    monkeypatch.setenv(kw.CLAUDE_HYDROGEN_MAX_ENV, "1")
    assert client.post("/ai/claude", json={"prompt": "x"}).status_code == 200
    r = client.post("/ai/claude", json={"prompt": "x"})
    assert r.status_code == 429, r.text
    z = _agy_zeilen(buch)
    assert [(x["ergebnis"], x.get("vorab")) for x in z] == [("ok", None), ("tagesdeckel", True)]
    assert z[1]["pfad"] == "/ai/claude"


def test_kette_ueberspringt_gesperrtes_agy_mit_buchung(client, agy, buch, monkeypatch):  # noqa: F811
    monkeypatch.setenv("KI_VERARBEITUNG", json.dumps({"anbieter": "hydrogen", "modell": "gemini-4-hydrogen-low"}))
    kw.ausgang("agy", "kontingent", (datetime.now().astimezone() + timedelta(days=4)).isoformat())
    r = client.post("/ai/verarbeitung", json={"prompt": "Ordne ein: Login kaputt"})
    assert r.status_code == 429 and agy.modelle == [], r.text
    assert [(x["ergebnis"], x.get("vorab")) for x in _agy_zeilen(buch)] == [("vermerkt", True)]


def test_eingabefehler_ist_kein_agy_aufruf(client, agy, buch):  # noqa: F811
    """Vor dem Start abgewiesen (lokaler Pfad von aussen): kein Lauf, keine Buchung."""
    r = client.post("/ai/gemini", json={"prompt": "x", "image_paths": ["/etc/hostname"]})
    assert 400 <= r.status_code < 500 and agy.modelle == [], r.text
    assert _agy_zeilen(buch) == []


# --- Aufrufer ohne Kennung ---------------------------------------------------------

def test_ohne_kennung_mit_adresse_und_ua(client, agy, buch):  # noqa: F811
    agy.gemini_leer = False
    r = client.post("/ai/gemini", json={"prompt": "x", "model": "gemini-4-hydrogen-low"},
                    headers={"User-Agent": "axios/1.13.5"})
    assert r.status_code == 200, r.text
    z = _agy_zeilen(buch)[0]
    assert z["aufrufer"] == "unbekannt" and z["adresse"] == "testclient" and z["ua"] == "axios/1.13.5"
    b = client.get("/ai/kosten?gruppe=aufrufer", headers={"X-API-KEY": SCHLUESSEL}).json()
    assert {x["aufrufer"] for x in b["zeilen"]} == {"unbekannt@testclient"}
    assert {x["aufrufer"] for x in b["aufrufe"]} == {"unbekannt@testclient"}
    assert any(l["art"] == "ohne_kennung" for l in b["luecken"])
    assert "ANONYM" not in json.dumps(b)


def test_x_dienst_ohne_dienst_jwt_wird_nicht_gebucht(client, agy, buch):  # noqa: F811
    agy.gemini_leer = False
    _gemini(client, **{"X-Dienst": "sprechstile"})
    assert "dienst" not in _agy_zeilen(buch)[0]


def test_x_dienst_mit_dienst_jwt_im_kontext(buch):
    from ai.services import agy_buchung
    marke = kb.KONTEXT.set({"pfad": "/ai/gemini", "aufrufer": "service:cloud-api", "quelle": "jwt",
                            "jwt_typ": "service", "dienst": "sprechstile"})
    try:
        agy_buchung.lauf("gemini-4-hydrogen-low", "ok")
    finally:
        kb.KONTEXT.reset(marke)
    z = _agy_zeilen(buch)[0]
    assert z["aufrufer"] == "service:cloud-api" and z["dienst"] == "sprechstile"


def test_konto_ist_die_anmeldung(buch, monkeypatch):
    from ai.services import agy_buchung
    monkeypatch.setenv("AGY_RUN_AS_USER", "apiai-agy")
    agy_buchung.vorab("gemini-4-hydrogen-low", "untergrenze")
    assert _agy_zeilen(buch)[0]["konto"] == "login:apiai-agy"


# --- Bericht -------------------------------------------------------------------

def test_bericht_je_aufrufer_und_modell_je_stunde(client, agy, buch, monkeypatch):  # noqa: F811
    monkeypatch.setenv(ar.ENV, RUECKFALL)
    _gemini(client)
    _gemini(client)
    client.post("/ai/deepseek", json={"prompt": "x"}, headers={"X-Agent-Name": "Tester"})
    kb.buchen(anbieter="deepseek", art="geld", usd=0.01, aufrufer="Tester")
    r = client.get("/ai/kosten?gruppe=aufrufer_modell&anbieter=agy&takt=stunde",
                   headers={"X-API-KEY": SCHLUESSEL})
    assert r.status_code == 200, r.text
    b = r.json()
    assert {x["anbieter"] for x in b["zeilen"]} == {"agy"}
    zeilen = {x["modell"]: x for x in b["zeilen"]}
    g, c = zeilen["gemini-4-hydrogen-low"], zeilen["claude-sonnet-5-5-low"]
    assert g["aufrufer"] == "Tester" and g["stueck"] == 2
    assert g["ergebnisse"] == {"kontingent": 1, "vermerkt": 1} and g["vorab"] == 1
    assert c["ergebnisse"] == {"ok": 2} and c["vorab"] == 0 and c["tokens_ein"] == 20
    assert g["reihe"][0]["stunde"].endswith(":00:00Z")
    assert b["erfasst_bis_utc"].endswith("Z") and b["takt"] == "stunde" and b["anbieter"] == "agy"


def test_bericht_ungueltiger_takt_422(client):  # noqa: F811
    r = client.get("/ai/kosten?takt=minute", headers={"X-API-KEY": SCHLUESSEL})
    assert r.status_code == 422


def test_bericht_ohne_recht_401(client):  # noqa: F811
    assert client.get("/ai/kosten?anbieter=agy").status_code in (401, 403)
