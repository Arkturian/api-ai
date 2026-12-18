"""Projekt 39 N19: agy fuer private Konten sperren.

Der echte Fehler: agy legt jede Unterhaltung im Klartext in seinem eigenen Ordner ab
(/var/lib/apiai-agy/.gemini/antigravity-cli: conversations, brain, log), geloescht erst nach
rund 15 min (agy-verlauf-aufraeumen). Ein Auftrag eines privaten Kontos lag dort also im
Klartext. Die Vision-Bruecke legte das Bild vorher noch in /tmp/vision-privat-* ab.

Jetzt: 403 `privat_weg_nicht_verfuegbar` am einzigen Eingang (gemini_endpoint) und vorn in der
Vision-Bruecke, vor jeder Ablage. In der Kette gilt agy dann als fehlend, sie geht weiter.
Am echten REST-Pfad, ohne Zugangsdaten; agy ist eine Attrappe, die jeden Start zaehlt.
"""
import asyncio
import glob

import pytest
from fastapi.testclient import TestClient

import main
from ai.routes import text_ai_routes as t
from ai.services import aufruf, jwt_pruefung
from ai.services import kette as k

INHABERIN = "inhaberin@example.org"
PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


@pytest.fixture
def agy(monkeypatch):
    """Zaehlt jeden agy-Lauf (_gemini_einmal ist der einzige Start von agy)."""
    laeufe = []

    async def einmal(prompt, model=None, api_key=None, request=None):
        laeufe.append(prompt)
        return t.AIResponse(response="ok", model="agy-test")
    monkeypatch.setattr(t, "_gemini_einmal", einmal)
    tokens = {
        "tok-privat": {"type": "agent", "sub": "agent:PrivatAgent", "agent_name": "PrivatAgent",
                       "owner_email": INHABERIN, "privat": True},
        "tok-offen": {"type": "agent", "sub": "agent:OffenAgent", "agent_name": "OffenAgent",
                      "owner_email": "betrieb@example.org", "privat": False},
    }

    def pruefen(a):
        return tokens.get(a.split(" ", 1)[1]) if a else None
    monkeypatch.setattr(jwt_pruefung, "pruefen", pruefen)
    monkeypatch.setattr(jwt_pruefung, "claims_oder_none", pruefen)
    return laeufe


def _post(pfad, token, body):
    return TestClient(main.app).post(pfad, headers={"Authorization": f"Bearer {token}"}, json=body)


def test_privates_konto_bekommt_403_und_agy_startet_nicht(agy):
    r = _post("/ai/gemini", "tok-privat", {"prompt": "Geheimer Auftrag 4711"})
    assert r.status_code == 403, r.text
    assert r.json()["detail"]["error"] == "privat_weg_nicht_verfuegbar"
    assert agy == []


def test_offenes_konto_nutzt_agy_wie_bisher(agy):
    """Gegenprobe: fuer alle anderen aendert sich nichts."""
    r = _post("/ai/gemini", "tok-offen", {"prompt": "hallo"})
    assert r.status_code == 200, r.text
    assert len(agy) == 1


def test_vision_bruecke_sperrt_vor_der_bildkopie(agy, monkeypatch):
    vorher = set(glob.glob("/tmp/vision-privat-*"))
    hochgeladen = []
    import httpx

    async def post(self, url, *a, **kw):
        hochgeladen.append(str(url))
        raise AssertionError("keine Ablage fuer ein privates Konto")
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    r = _post("/ai/gemini/vision", "tok-privat", {"prompt": {"text": "Was ist das?", "images": [PNG]}})
    assert r.status_code == 403, r.text
    assert agy == [] and hochgeladen == []
    assert set(glob.glob("/tmp/vision-privat-*")) == vorher


def test_kette_ueberspringt_agy_fuer_ein_privates_konto(agy):
    """Am alten Stand rot: der 403 galt als Fehler der Anfrage und brach die ganze Kette ab."""
    from ai.services.privat_auftrag import Auftrag
    marke = aufruf.KONTEXT.set({"pfad": "/ai/kette", "aufrufer": "test",
                                "privat": Auftrag(True, INHABERIN, "claim")})
    gerufen = []

    async def rufen(weg, modell, effort):
        gerufen.append(weg)
        if weg == "agy":
            return await t.gemini_endpoint(t.Prompt(prompt="x"), model=modell)
        return t.AIResponse(response="ok", model="codex-test")
    try:
        erg = asyncio.run(k.laufen(rufen, {}, 30, False, t.CLI_FRIST.set, t.CLI_FRIST.reset,
                                   reihe=["agy", "codex"]))
    finally:
        aufruf.KONTEXT.reset(marke)
    assert gerufen == ["agy", "codex"] and agy == []
    assert erg["weg"] == "codex"
    assert erg["versucht"][0] == {"weg": "agy", "code": "fehlt"}
