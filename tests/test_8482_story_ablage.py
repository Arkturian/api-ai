"""#8482: Private Story-Aufnahmen werden beim Hochladen an `story:film` gebunden.

Ziel: Der Bereich kommt allein aus dem geprueften Dienst-JWT (Recht
`ai:ablage:story:film` neben `ai:tts:narrate`, AuthAPI 45603). Gegenfaelle: Wer die
Angaben von Story nur nachmacht (Sammlung, link_id, save_options, Kopf), bekommt nie
eine Bindung. Alles ueber die echte Route; ElevenLabs und Storage sind Attrappen.
"""
import types

import httpx
import pytest

from ai.services import dienst_jwt as dj
from ai.services import narrate_jobs as nj
from ai.services.narration_service import NarrationService
from tests.test_3958_dienst_jwt import FREMD, _kopf, _token, client, netz  # noqa: F401  (Fixtures)

STORY = "service:story-api"
NARRATE, ABLAGE = "ai:tts:narrate", "ai:ablage:story:film"
BEREICH = "story:film"
SCHLUESSEL_KOPF = {"X-API-KEY": "instanz-schluessel-nie-ausgeben"}
RID = "story-" + "a" * 64


@pytest.fixture
def ablage(monkeypatch, tmp_path):
    st = types.SimpleNamespace(uploads=[], gesprochen=0, status=200, binden=True)

    async def post(self, url, *a, **kw):
        assert str(url).endswith("/storage/upload"), url
        daten = dict(kw.get("data") or {})
        st.uploads.append({"data": daten, "headers": dict(kw.get("headers") or {})})
        return httpx.Response(st.status, request=httpx.Request("POST", str(url)), json={
            "id": 4711, "grant_scope": daten.get("grant_scope") if st.binden else None})

    async def tts(self, text, request, alignment_roh=None):
        st.gesprochen += 1
        return b"ID3", None

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(NarrationService, "_generate_tts", tts)
    monkeypatch.setenv("STORAGE_API_KEY", "test-schluessel")
    monkeypatch.setenv("VERBRAUCH_DIR", str(tmp_path / "verbrauch"))
    monkeypatch.setenv("KOSTENBUCH_DIR", str(tmp_path / "kb"))
    monkeypatch.setenv("AUFRUFER_LOG_DIR", str(tmp_path / "auf"))
    return st


def _rumpf(rid=RID, **optionen):
    """Genau die Form, die story-api schickt (audio_production.provider_request)."""
    return {"text": "Mira trat durch das Tor.", "character": {"name": "Mira", "voice_id": "v"},
            "config": {"preprocessing": False}, "request_id": rid, "collection_id": "story-narration",
            "save_options": {"is_public": False, "link_id": rid, **optionen}}


def _story(**kw):
    return _kopf(_token(**{"sub": STORY, "permissions": [NARRATE, ABLAGE], "aud": "service:api-ai", **kw}))


def _senden(client, kopf, rumpf=None):  # noqa: F811
    return client.post("/ai/tts/narrate", headers=kopf, json=rumpf or _rumpf())


def _ungebunden(ablage, r):
    assert r.status_code == 200, r.text
    daten = ablage.uploads[-1]["data"]
    assert "grant_scope" not in daten and "reuse_existing" not in daten, daten
    assert r.json()["grant_scope"] is None and r.json()["audio_id"] == 4711


# --- Ziel -----------------------------------------------------------------------

def test_story_mit_ablage_recht_wird_gebunden(client, ablage):  # noqa: F811
    r = _senden(client, _story())
    assert r.status_code == 200, r.text
    d = ablage.uploads[0]["data"]
    assert d["grant_scope"] == BEREICH and d["is_public"] == "false" and d["reuse_existing"] == "false"
    assert d["link_id"] == RID and d["collection_id"] == "story-narration" and "owner_email" not in d
    assert r.json()["grant_scope"] == BEREICH and r.json()["saved"] is True


# --- Gegenfaelle: dieselben Angaben, kein Nachweis ---------------------------------

@pytest.mark.parametrize("name,kopf", [
    ("nur Schluessel", {}),
    ("Kopf nennt Story", {"X-Agent-Name": "story-api"}),
    ("Kopf nennt Dienst", {"X-Agent-Name": STORY, "X-Dienst": "story-api"}),
])
def test_ohne_ausweis_keine_bindung(client, ablage, name, kopf):  # noqa: F811
    _ungebunden(ablage, _senden(client, {**SCHLUESSEL_KOPF, **kopf}))


@pytest.mark.parametrize("typ", ["agent", "access"])
def test_agent_oder_mensch_mit_denselben_rechten_keine_bindung(client, ablage, typ):  # noqa: F811
    kopf = _kopf(_token(typ=typ, sub="agent:Story", permissions=[NARRATE, ABLAGE], privat=False))
    _ungebunden(ablage, _senden(client, {**SCHLUESSEL_KOPF, **kopf}))


def test_anderer_dienst_ohne_ablage_recht_keine_bindung(client, ablage):  # noqa: F811
    _ungebunden(ablage, _senden(client, _story(sub="service:tschepp-redaktion", permissions=[NARRATE])))


@pytest.mark.parametrize("recht", ["ai:ablage:*", "ai:*", "ai:ablage:story", "ai:ablage:story:film2",
                                   "ai:ablage:cloud-session:AiApi", "AI:ABLAGE:STORY:FILM", ABLAGE + " "])
def test_nur_das_woertliche_recht_zaehlt(client, ablage, recht):  # noqa: F811
    _ungebunden(ablage, _senden(client, _story(permissions=[NARRATE, recht])))


@pytest.mark.parametrize("optionen", [{"grant_scope": BEREICH}, {"scope": BEREICH, "reuse_existing": True}])
def test_anfrage_kann_keinen_bereich_nennen(client, ablage, optionen):  # noqa: F811
    _ungebunden(ablage, _senden(client, SCHLUESSEL_KOPF, _rumpf(**optionen)))


def test_anfrage_kann_den_bereich_nicht_umlenken(client, ablage):  # noqa: F811
    r = _senden(client, _story(), _rumpf(grant_scope="cloud-session:AiApi", reuse_existing=True))
    d = ablage.uploads[0]["data"]
    assert r.status_code == 200 and d["grant_scope"] == BEREICH and d["reuse_existing"] == "false"


@pytest.mark.parametrize("oeffentlich", [True, "true", None, 0, "no"])
def test_nur_ausdruecklich_private_aufnahmen(client, ablage, oeffentlich):  # noqa: F811
    _ungebunden(ablage, _senden(client, _story(), _rumpf(is_public=oeffentlich)))


def test_ohne_angabe_ist_die_aufnahme_oeffentlich_und_ungebunden(client, ablage):  # noqa: F811
    rumpf = _rumpf()
    del rumpf["save_options"]["is_public"]
    _ungebunden(ablage, _senden(client, _story(), rumpf))
    assert ablage.uploads[0]["data"]["is_public"] == "true"


@pytest.mark.parametrize("wert", [False, None, "false", "true", 1, BEREICH])
def test_stimmproben_schalten_die_bindung_ab(client, ablage, wert):  # noqa: F811
    rumpf = {**_rumpf(bind_scope=wert), "collection_id": "story-voice-samples"}
    _ungebunden(ablage, _senden(client, _story(), rumpf))
    assert ablage.uploads[0]["data"]["is_public"] == "false"


def test_der_schalter_schaltet_nie_ein(client, ablage):  # noqa: F811
    assert _senden(client, _story(), _rumpf(bind_scope=True)).json()["grant_scope"] == BEREICH
    _ungebunden(ablage, _senden(client, SCHLUESSEL_KOPF, _rumpf(rid="story-" + "c" * 64, bind_scope=True)))
    _ungebunden(ablage, _senden(client, _story(permissions=[NARRATE]), _rumpf(rid="story-" + "d" * 64, bind_scope=True)))


def test_mehrdeutige_rechte_binden_nicht(client, ablage, monkeypatch):  # noqa: F811
    monkeypatch.setitem(dj.ABLAGE_BEREICHE, "ai:ablage:probe:b", "probe:b")
    _ungebunden(ablage, _senden(client, _story(permissions=[NARRATE, ABLAGE, "ai:ablage:probe:b"])))


# --- Abweisung vor dem Sprechen ------------------------------------------------------

@pytest.mark.parametrize("kw,status,fehler", [
    ({"key": FREMD}, 401, None),
    ({"tenant": "edera"}, 403, "dienst_mandant_nicht_freigegeben"),
    ({"permissions": [ABLAGE]}, 403, "dienst_recht_fehlt"),
    ({"aud": "service:storage-api"}, 401, None),
])
def test_ungueltiger_ausweis_wird_abgewiesen(client, ablage, kw, status, fehler):  # noqa: F811
    r = _senden(client, _story(**kw))
    assert r.status_code == status, r.text
    assert fehler is None or r.json()["detail"]["error"] == fehler
    assert ablage.gesprochen == 0 and ablage.uploads == []


def test_ablage_recht_oeffnet_keine_route():
    assert ABLAGE not in dj.DIENST_RECHTE
    assert dj.ABLAGE_BEREICHE == {ABLAGE: BEREICH}


# --- Nach dem Speichern ------------------------------------------------------------------

def test_fehlende_bestaetigung_verwirft_die_aufnahme_nicht(client, ablage, caplog):  # noqa: F811
    ablage.binden = False
    r = _senden(client, _story())
    assert r.status_code == 200 and r.json()["audio_id"] == 4711 and r.json()["grant_scope"] is None
    assert "nicht an story:film gebunden" in caplog.text


def test_wiederholung_bindet_nie_nachtraeglich(client, ablage):  # noqa: F811
    """Fremder Aufrufer zuerst, Story danach mit derselben Kennung: Story bekommt die alte
    Datei als ungebunden gemeldet, es wird weder neu gesprochen noch hochgeladen."""
    _ungebunden(ablage, _senden(client, SCHLUESSEL_KOPF))
    r = _senden(client, _story())
    assert r.status_code == 200 and r.json()["replayed"] is True and r.json()["grant_scope"] is None
    assert ablage.gesprochen == 1 and len(ablage.uploads) == 1


def test_fehler_beim_speichern_laedt_nicht_noch_einmal_hoch(client, ablage):  # noqa: F811
    ablage.status = 500
    assert _senden(client, _story()).status_code >= 500
    assert nj.lesen(RID)["failed_stage"] == "save"
    ablage.status = 200
    r = _senden(client, _story())
    assert r.status_code == 409 and r.json()["detail"]["error"] == "narration_failed_after_tts"
    assert ablage.gesprochen == 1 and len(ablage.uploads) == 1


def test_bindung_haftet_nicht_am_naechsten_aufruf(client, ablage):  # noqa: F811
    assert _senden(client, _story()).json()["grant_scope"] == BEREICH
    _ungebunden(ablage, _senden(client, SCHLUESSEL_KOPF, _rumpf(rid="story-" + "b" * 64)))
