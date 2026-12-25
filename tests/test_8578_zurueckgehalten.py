"""#8578: Haelt der Storage eine frisch erzeugte Datei zurueck, sagt AiApi es dem Aufrufer.

Anlass (25.12.2026): Der Flow-Clip 144561 meldete `completed` mit Link, der Link antwortete 403.
Der Storage hatte ihn nach der Missbrauchspruefung auf `held` gesetzt."""
import asyncio

import httpx
import pytest

from ai.routes import flow_routes as fr
from ai.routes import kling_routes as kr
from tests.test_flow_routes import BildUpstream, bup, client, up  # noqa: F401  (Fixtures)

JOB = "j1-user:1-bot:google-flow"
HELD = {"is_public": False, "abuse_status": "held", "public_pending": False}
FERTIG = {"jobid": JOB, "status": "completed",
          "response": {"media": [{"mediaGenerationId": "m1", "videoUrl": "https://video.example/a.mp4"}]}}


def _storage_antwortet(upstream, *antworten):
    """Die Uploads bekommen der Reihe nach diese Angaben zusaetzlich zur ID."""
    alt, rest = upstream.handler, list(antworten)

    def handler(req):
        r = alt(req)
        if str(req.url).endswith("/storage/upload"):
            return httpx.Response(200, json={**r.json(), **rest.pop(0)})
        return r
    upstream.handler = handler


def _clip(up, client, **rumpf):  # noqa: F811
    r = client.post("/ai/genvideo/flow", json={"prompt": "x", "confirm_api_billing": True, **rumpf})
    assert r.status_code == 200
    up.job = FERTIG
    return client.get(f"/ai/genvideo/flow/status/{JOB}").json()["clips"][0]


@pytest.mark.parametrize("stand,wort", [("held", "zurueckgehalten"), ("hit", "zurueckgehalten"),
                                        ("pending", "steht aus"), ("failed", "steht aus")])
def test_video_nicht_oeffentlich(up, client, stand, wort):  # noqa: F811
    _storage_antwortet(up, {"is_public": False, "abuse_status": stand})
    clip = _clip(up, client)
    assert clip["storage_object_id"] == 901
    assert clip["public"] is False and clip["abuse_status"] == stand and wort in clip["hint"]


def test_auch_beim_zweiten_abfragen_ohne_neuen_upload(up, client):  # noqa: F811
    _storage_antwortet(up, HELD)
    erster = _clip(up, client)
    zweiter = client.get(f"/ai/genvideo/flow/status/{JOB}").json()["clips"][0]
    assert zweiter["public"] is False and zweiter == erster and up.uploads == 1


@pytest.mark.parametrize("antwort", [{"is_public": True, "abuse_status": "clear"}, {}])
def test_oeffentlich_bleibt_wie_bisher(up, client, antwort):  # noqa: F811
    _storage_antwortet(up, antwort)
    clip = _clip(up, client)
    assert not {"public", "abuse_status", "hint"} & set(clip)


def test_gewollt_privat_ist_nicht_zurueckgehalten(up, client):  # noqa: F811
    _storage_antwortet(up, {"is_public": False, "abuse_status": None, "grant_scope": "cloud-session:Story"})
    clip = _clip(up, client, private=True)
    assert clip["private"] is True and "public" not in clip and "abuse_status" not in clip


def test_kein_wert_und_keine_kategorie(up, client):  # noqa: F811
    _storage_antwortet(up, {**HELD, "metadata_json": {"abuse_check": {"kategorie": "gewalt_missbrauch", "p": 0.64}}})
    assert "gewalt" not in str(_clip(up, client)) and "0.64" not in str(_clip(up, client))


def test_bild(bup, client):  # noqa: F811
    _storage_antwortet(bup, HELD, {"is_public": True, "abuse_status": "clear"})
    a, b = client.post("/ai/genimage/flow", json={"prompt": "x", "count": 2, "confirm_api_billing": True}).json()["images"]
    assert a["public"] is False and a["abuse_status"] == "held" and "public" not in b


@pytest.mark.parametrize("klein,gross,erwartet", [(HELD, {"is_public": True, "abuse_status": "clear"}, None),
                                                  ({"is_public": True, "abuse_status": "clear"}, HELD, "held")])
def test_hochskaliertes_bild_zaehlt(bup, client, klein, gross, erwartet):  # noqa: F811
    import base64
    alt = bup.handler

    def handler(req):
        if str(req.url).endswith("/images/upscale"):
            return httpx.Response(200, json={"encodedImage": base64.b64encode(b"\xff\xd8\xffgross").decode()})
        return alt(req)
    bup.handler = handler
    _storage_antwortet(bup, klein, gross, klein, gross)
    a = client.post("/ai/genimage/flow", json={"prompt": "x", "upscale": "4k", "confirm_api_billing": True}).json()["images"][0]
    assert a["upscaled"] == "4k" and a.get("abuse_status") == erwartet and ("hint" in a) == bool(erwartet)


@pytest.mark.parametrize("antwort,erwartet", [(HELD, "held"), ({"is_public": True, "abuse_status": "clear"}, None)])
def test_kling(monkeypatch, antwort, erwartet):
    def handler(req):
        if req.method == "GET":
            return httpx.Response(200, content=b"mp4")
        return httpx.Response(200, json={"id": 5, **antwort})
    echt = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **k: echt(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(kr, "storage_api_key", lambda: "k")
    out = asyncio.run(kr._save_video_to_storage("https://kling.example/a.mp4", None, None))
    assert out["storage_object_id"] == 5 and out.get("abuse_status") == erwartet
    assert out.get("public") is (False if erwartet else None)
