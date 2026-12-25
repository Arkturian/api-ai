"""#8575: Higgsfield verbraucht Credits und braucht die Bestaetigung wie jeder bezahlte Weg.

Vorher lief `/ai/genvideo` mit der Vorgabe ohne `confirm_api_billing` los."""
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai.routes import image_ai_routes as img
from ai.routes import video_ai_routes as vid
from ai.services.cost_tracker import cost_tracker

VIDEO = ["higgsfield-ai/dop/standard", "higgsfield-ai/dop/preview", "kling-video/v2.1/pro/image-to-video",
         "bytedance/seedance/v1/pro/image-to-video", "irgendein/neues-modell"]
BILD = ["higgsfield", "higgsfield-soul", "higgsfield-reve", "reve"]


@pytest.fixture
def anbieter(monkeypatch):
    """Zaehlt, was beim Anbieter ankaeme. Der Zaehler fuer den Monatsdeckel ist frei."""
    rufe = []

    class Client:
        async def submit_video_generation(self, **k):
            rufe.append(k["model"])
            return SimpleNamespace(request_id="r1")

        async def generate_video(self, **k):
            rufe.append(k["model"])
            return SimpleNamespace(status=vid.HiggsFieldStatus.COMPLETED, result_url="u", request_id="r1", error=None)

        async def get_status(self, rid):
            return SimpleNamespace(status=vid.HiggsFieldStatus.QUEUED, result_url=None, error=None)

        async def cancel_request(self, rid):
            return True

    async def bild(**k):
        rufe.append(k["model"])
        return {"image_url": "u", "storage_object_id": 1}

    async def sichern(**k):
        return 7, "https://storage/7"
    monkeypatch.setattr(vid, "get_client", lambda: Client())
    monkeypatch.setattr(vid, "download_and_save_video", sichern)
    monkeypatch.setattr(img, "generate_with_higgsfield", bild)
    monkeypatch.setattr(cost_tracker, "should_block_request", lambda: False)
    return rufe


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(vid.router, prefix="/ai")
    app.include_router(img.router, prefix="/ai")
    return TestClient(app)


def _abgelehnt(r, weg):
    d = r.json()["detail"]
    assert r.status_code == 403 and d["error"] == "api_billing_confirmation_required"
    assert d["endpoint"] == weg and "Higgsfield" in d["hint"]


@pytest.mark.parametrize("model", VIDEO)
@pytest.mark.parametrize("feld", [{}, {"confirm_api_billing": False}, {"confirm_api_billing": None}])
def test_video_ohne_bestaetigung(anbieter, client, model, feld):
    _abgelehnt(client.post("/ai/genvideo", json={"image_url": "https://x/a.png", "prompt": "p", "model": model, **feld}),
               "higgsfield-video")
    assert anbieter == []


def test_video_vorgabemodell_ohne_bestaetigung(anbieter, client):
    _abgelehnt(client.post("/ai/genvideo", json={"image_url": "https://x/a.png", "prompt": "p"}), "higgsfield-video")
    assert anbieter == []


@pytest.mark.parametrize("warten,stand", [(True, "completed"), (False, "queued")])
def test_video_mit_bestaetigung(anbieter, client, warten, stand):
    r = client.post("/ai/genvideo", json={"image_url": "https://x/a.png", "prompt": "p", "wait_for_result": warten,
                                          "confirm_api_billing": True})
    assert r.status_code == 200 and r.json()["status"] == stand and anbieter == ["higgsfield-ai/dop/standard"]


@pytest.mark.parametrize("model", BILD)
def test_bild_ohne_bestaetigung(anbieter, client, model):
    _abgelehnt(client.post("/ai/genimage", json={"prompt": "p", "model": model}), "higgsfield-image")
    assert anbieter == []


def test_bild_mit_bestaetigung(anbieter, client):
    r = client.post("/ai/genimage", json={"prompt": "p", "model": "higgsfield", "confirm_api_billing": True})
    assert r.status_code == 200 and len(anbieter) == 1


def test_deckel_sperrt_auch_bestaetigte(anbieter, client, monkeypatch):
    monkeypatch.setattr(cost_tracker, "should_block_request", lambda: True)
    r = client.post("/ai/genvideo", json={"image_url": "https://x/a.png", "prompt": "p", "confirm_api_billing": True})
    assert r.status_code == 429 and anbieter == []


def test_minimax_nennt_weiter_seinen_topf(anbieter, client):
    r = client.post("/ai/genvideo", json={"image_url": "https://x/a.png", "prompt": "p", "model": "minimax-hailuo-pro"})
    assert r.status_code == 403 and r.json()["detail"]["provider"] == "minimax"


def test_stand_und_abbruch_bleiben_frei(anbieter, client):
    assert client.get("/ai/genvideo/status/r1").status_code == 200
    assert client.post("/ai/genvideo/cancel/r1").status_code == 200
