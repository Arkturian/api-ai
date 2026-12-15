"""/ai/genvideo/flow (Google Flow ueber useapi.net, 14.11.2026)."""
import asyncio
import contextlib
import json
import subprocess
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai.routes import flow_routes as fr


class Upstream:
    def __init__(self):
        self.aufrufe = []
        self.job = {"jobid": "j1-user:1-bot:google-flow", "status": "created"}
        self.uploads = 0

    def handler(self, req: httpx.Request):
        self.aufrufe.append((req.method, str(req.url)))
        u = str(req.url)
        if req.method == "POST" and u.endswith("/videos"):
            self.gesendet = json.loads(req.content)
            return httpx.Response(201, json=self.job)
        if req.method == "GET" and "/jobs/" in u:
            return httpx.Response(200, json=self.job)
        if req.method == "GET" and u.startswith("https://video.example/"):
            return httpx.Response(200, content=b"\x00mp4")
        if req.method == "POST" and u.endswith("/storage/upload"):
            self.uploads += 1
            return httpx.Response(200, json={"id": 900 + self.uploads})
        return httpx.Response(404, json={"error": "unerwartet", "url": u})


@pytest.fixture
def up(monkeypatch, tmp_path):
    u = Upstream()
    monkeypatch.setenv("USEAPI_TOKEN", "test-token")
    monkeypatch.setenv("FLOW_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("VERBRAUCH_DIR", str(tmp_path / "verbrauch"))
    monkeypatch.setattr(fr, "_client", lambda timeout=60.0: httpx.AsyncClient(
        transport=httpx.MockTransport(u.handler)))
    import ai.clients.storage_client as sc
    monkeypatch.setattr(sc, "storage_api_key", lambda: "k")
    u.tmp = tmp_path
    return u


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(fr.router, prefix="/ai")
    return TestClient(app)


def _verbrauch(tmp_path):
    zeilen = []
    for p in (tmp_path / "verbrauch").glob("bilder_*.jsonl"):
        zeilen += [json.loads(z) for z in p.read_text().splitlines() if z.strip()]
    return zeilen


def test_ohne_freigabe_403_und_kein_aufruf(up, client):
    r = client.post("/ai/genvideo/flow", json={"prompt": "x"})
    assert r.status_code == 403
    assert r.json()["detail"]["error"] == "api_billing_confirmation_required"
    assert up.aufrufe == []


def test_falsche_dauer_vor_jedem_aufruf(up, client):
    r = client.post("/ai/genvideo/flow", json={"prompt": "x", "duration": 10, "confirm_api_billing": True})
    assert r.status_code == 422
    assert r.json()["detail"]["allowed"] == [4, 6, 8]
    r = client.post("/ai/genvideo/flow", json={"prompt": "x", "model": "veo-3.1-quality", "duration": 6,
                                               "confirm_api_billing": True})
    assert r.status_code == 422
    r = client.post("/ai/genvideo/flow", json={"prompt": "x", "resolution": "360p", "confirm_api_billing": True})
    assert r.status_code == 422
    assert up.aufrufe == []


def test_ohne_token_503(up, client, monkeypatch):
    monkeypatch.delenv("USEAPI_TOKEN")
    r = client.post("/ai/genvideo/flow", json={"prompt": "x", "confirm_api_billing": True})
    assert r.status_code == 503
    assert up.aufrufe == []


def test_max_credits_bremst(up, client):
    r = client.post("/ai/genvideo/flow", json={"prompt": "x", "model": "veo-3.1-quality",
                                               "max_credits": 20, "confirm_api_billing": True})
    assert r.status_code == 422
    assert r.json()["detail"]["estimated_credits"] == 24
    assert up.aufrufe == []


def test_auftrag_geht_async_mit_hochformat(up, client):
    r = client.post("/ai/genvideo/flow", headers={"X-Agent-Name": "3DTischler"},
                    json={"prompt": "Katze", "aspect_ratio": "9:16", "duration": 6, "confirm_api_billing": True})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["job_id"] == up.job["jobid"]
    assert b["estimated_credits"] == 5 and b["runs_as"] == "veo-3.1-lite"
    assert up.gesendet == {"prompt": "Katze", "model": "veo-3.1-fast", "aspectRatio": "portrait",
                           "duration": 6, "resolution": "720p", "count": 1, "async": True}
    akte = fr._lesen(up.job["jobid"])
    assert akte["agent"] == "3DTischler" and akte["quelle"] == "header"


def _fertig(up, url="https://video.example/a.mp4"):
    m = {"mediaGenerationId": "m1"}
    if url:
        m["videoUrl"] = url
    up.job = {"jobid": up.job["jobid"], "status": "completed", "request": {"model": "veo-3.1-fast"},
              "response": {"media": [m], "remainingCredits": 990}}


def test_status_sichert_und_bucht_genau_einmal(up, client):
    client.post("/ai/genvideo/flow", json={"prompt": "x", "confirm_api_billing": True})
    _fertig(up)
    jid = up.job["jobid"]
    a = client.get(f"/ai/genvideo/flow/status/{jid}").json()
    b = client.get(f"/ai/genvideo/flow/status/{jid}").json()
    assert up.uploads == 1
    assert a["clips"][0]["storage_object_id"] == 901 == b["clips"][0]["storage_object_id"]
    assert a["clips"][0]["storage_url"].endswith("/storage/media/901")
    assert a["remaining_credits"] == 990
    z = _verbrauch(up.tmp)
    assert len(z) == 1 and z[0]["art"] == "video" and z[0]["routed_via"] == "google-flow"


@pytest.mark.parametrize("auftrag,altakte,erwartet", [("edera", False, "edera"), (None, False, None), ("edera", True, None)])
def test_6925_spaete_buchung_traegt_den_mandanten_des_auftrags(up, client, monkeypatch, tmp_path, auftrag, altakte,
                                                               erwartet):
    """Gebucht wird erst bei der Statusabfrage, und die kennt keinen Mandanten."""
    from ai.services import aufruf
    monkeypatch.setenv("KOSTENBUCH_DIR", str(tmp_path / "kb"))
    marke = aufruf.KONTEXT.set({"tenant": auftrag})
    try:
        r = asyncio.run(fr.flow_video(fr.FlowVideoRequest(prompt="x", model="omni-flash-1.2", duration=6,
                                                          confirm_api_billing=True), None, "EDERA"))
    finally:
        aufruf.KONTEXT.reset(marke)
    _fertig(up)
    if altakte:                                              # vor #4132 ohne das Feld
        akte = fr._lesen(r["job_id"])
        del akte["mandant"]
        fr._schreiben(r["job_id"], akte)
    marke = aufruf.KONTEXT.set({"tenant": "user-b"})         # ein anderer fragt den Stand ab
    try:
        asyncio.run(fr.flow_status(r["job_id"]))
    finally:
        aufruf.KONTEXT.reset(marke)
    z = [json.loads(x) for p in (tmp_path / "kb").glob("*.jsonl") for x in p.read_text().splitlines()]
    assert {(x["anbieter"], x["tenant"], x["credits"]) for x in z} == {("google_flow", erwartet, 18), ("capsolver", erwartet, 0)}


def test_fehlender_link_wird_spaeter_gesichert(up, client):
    client.post("/ai/genvideo/flow", json={"prompt": "x", "confirm_api_billing": True})
    jid = up.job["jobid"]
    _fertig(up, url=None)
    a = client.get(f"/ai/genvideo/flow/status/{jid}").json()
    assert up.uploads == 0 and "hint" in a
    _fertig(up)
    b = client.get(f"/ai/genvideo/flow/status/{jid}").json()
    assert up.uploads == 1 and b["clips"][0]["storage_object_id"] == 901
    assert len(_verbrauch(up.tmp)) == 1


def test_gleichzeitige_abfragen_verklemmen_nicht_und_sichern_einmal(up, monkeypatch):
    jid = up.job["jobid"]
    _fertig(up)
    zaehler = {"n": 0}

    async def langsam(url, c, l, name, **ablage):  # 6701/I21: konto= kommt mit
        zaehler["n"] += 1
        await asyncio.sleep(0.8)
        return {"storage_object_id": 7, "storage_url": "u"}

    monkeypatch.setattr(fr, "_video_sichern", langsam)

    async def beide():
        return await asyncio.wait_for(asyncio.gather(
            fr._abschliessen(jid, up.job, sichern=True, collection_id=None, link_id=None),
            fr._abschliessen(jid, up.job, sichern=True, collection_id=None, link_id=None)), 10)

    # In einem Faden: ein blockierendes flock haelt die Ereignisschleife an,
    # dann greift auch wait_for nicht mehr — der Test soll scheitern, nicht haengen.
    import threading
    fehler = []
    t = threading.Thread(target=lambda: fehler.append(None) if asyncio.run(beide()) else None, daemon=True)
    t.start()
    t.join(10)
    assert not t.is_alive(), "Verklemmung: zweite Abfrage blockiert die Ereignisschleife"
    assert zaehler["n"] == 1
    assert len(_verbrauch(up.tmp)) == 1


def test_fehlgeschlagen_bucht_nicht(up, client):
    jid = up.job["jobid"]
    up.job = {"jobid": jid, "status": "failed", "error": "policy", "code": 400}
    r = client.get(f"/ai/genvideo/flow/status/{jid}").json()
    assert r["status"] == "failed" and r["error"] == "policy"
    assert _verbrauch(up.tmp) == []


def test_flow_fehler_596_sagt_neu_verknuepfen(up, client, monkeypatch):
    def h(req):
        return httpx.Response(596, json={"error": "session"})
    monkeypatch.setattr(fr, "_client", lambda timeout=60.0: httpx.AsyncClient(transport=httpx.MockTransport(h)))
    r = client.post("/ai/genvideo/flow", json={"prompt": "x", "confirm_api_billing": True})
    assert r.status_code == 502
    assert "neu" in r.json()["detail"]["hint"]


def test_konto_kuerzt_adresse(up, client, monkeypatch):
    def h(req):
        if str(req.url).endswith("/accounts"):
            return httpx.Response(200, json={"alex@gmail.com": {"health": "ok", "secret": "x"}})
        return httpx.Response(200, json={})
    monkeypatch.setattr(fr, "_client", lambda timeout=60.0: httpx.AsyncClient(transport=httpx.MockTransport(h)))
    from ai import auth_guard as ag
    client.app.dependency_overrides[ag.angemeldet] = lambda: "test"
    b = client.get("/ai/genvideo/flow/account").json()
    assert b["accounts"] == [{"account": "a***@gmail.com", "health": "ok"}]
    assert "alex@" not in json.dumps(b)


def test_credits_schaetzung():
    assert fr.credits_schaetzung("omni-flash-1.2", 15, "720p", 1) == 60
    assert fr.credits_schaetzung("omni-flash-1.2", 8, "360p", 1) == 8
    # seit 05.12.2026 eingestellt, laufen als Nachfolger
    assert fr.credits_schaetzung("veo-3.1-fast", 8, "720p", 2) == 10
    assert fr.credits_schaetzung("veo-3.1-quality", 8, "720p", 1) == 24
    assert fr.credits_schaetzung("omni-flash", 10, "360p", 1) == 10


# --- Bilder -------------------------------------------------------------------

class BildUpstream(Upstream):
    def handler(self, req):
        u = str(req.url)
        self.aufrufe.append((req.method, u))
        if req.method == "POST" and u.endswith("/images"):
            self.gesendet = json.loads(req.content)
            import base64
            return httpx.Response(200, json={"jobId": "ji1", "media": [
                {"image": {"generatedImage": {"mediaGenerationId": "g1", "seed": 5,
                                              "fifeUrl": "https://img.example/a.png"}}},
                {"image": {"generatedImage": {"mediaGenerationId": "g2", "seed": 6,
                                              "encodedImage": base64.b64encode(b"PNG").decode()}}}]})
        if req.method == "GET" and u.startswith("https://img.example/"):
            return httpx.Response(200, content=b"PNG", headers={"content-type": "image/jpeg"})
        if req.method == "POST" and u.endswith("/storage/upload"):
            self.uploads += 1
            self.typen = getattr(self, "typen", []) + [req.content.split(b"Content-Type: ")[1][:10]]
            return httpx.Response(200, json={"id": 700 + self.uploads})
        return httpx.Response(404)


@pytest.fixture
def bup(monkeypatch, tmp_path):
    u = BildUpstream()
    monkeypatch.setenv("USEAPI_TOKEN", "t")
    monkeypatch.setenv("FLOW_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("VERBRAUCH_DIR", str(tmp_path / "verbrauch"))
    monkeypatch.setattr(fr, "_client", lambda timeout=60.0: httpx.AsyncClient(
        transport=httpx.MockTransport(u.handler)))
    import ai.clients.storage_client as sc
    monkeypatch.setattr(sc, "storage_api_key", lambda: "k")
    u.tmp = tmp_path
    return u


def test_bild_ohne_freigabe_und_falsche_werte_ohne_aufruf(bup, client):
    assert client.post("/ai/genimage/flow", json={"prompt": "x"}).status_code == 403
    assert client.post("/ai/genimage/flow", json={"prompt": "x", "model": "imagen-4",
                                                   "confirm_api_billing": True}).status_code == 422
    assert client.post("/ai/genimage/flow", json={"prompt": "x", "aspect_ratio": "auto",
                                                   "confirm_api_billing": True}).status_code == 422
    assert bup.aufrufe == []


def test_bild_count_eins_gesendet_und_beide_formen_gesichert(bup, client):
    r = client.post("/ai/genimage/flow", headers={"X-Agent-Name": "Story"},
                    json={"prompt": "Haus", "aspect_ratio": "16:9", "confirm_api_billing": True})
    assert r.status_code == 200, r.text
    assert bup.gesendet == {"prompt": "Haus", "model": "nano-banana-3", "aspectRatio": "16:9", "count": 1}
    b = r.json()
    assert [i["storage_object_id"] for i in b["images"]] == [701, 702]
    assert b["image_url"].endswith("/storage/media/701") and b["routed_via"] == "google-flow"
    assert bup.typen[0].startswith(b"image/jpeg")
    z = _verbrauch(bup.tmp)
    assert len(z) == 2 and {x["agent"] for x in z} == {"Story"} and z[0]["art"] == "bild"


def test_bild_hochskaliert_und_faellt_sonst_auf_1k_zurueck(bup, client, monkeypatch):
    import base64
    alt = bup.handler
    zaehler = {"n": 0}

    def h(req):
        if str(req.url).endswith("/images/upscale"):
            zaehler["n"] += 1
            if json.loads(req.content)["mediaGenerationId"] == "g2":
                return httpx.Response(503, json={"error": "weg"})
            assert json.loads(req.content)["resolution"] == "4k"
            return httpx.Response(200, json={"encodedImage": base64.b64encode(b"JPG4K").decode()})
        return alt(req)
    monkeypatch.setattr(fr, "_client", lambda timeout=60.0: httpx.AsyncClient(transport=httpx.MockTransport(h)))
    r = client.post("/ai/genimage/flow", json={"prompt": "x", "count": 2, "upscale": "4k", "confirm_api_billing": True})
    b = r.json()
    assert zaehler["n"] == 2
    a, z = b["images"]
    assert a["upscaled"] == "4k" and a["original_storage_object_id"] == 701 and a["storage_object_id"] == 702
    assert b["image_url"].endswith("/storage/media/702")
    assert "upscale_error" in z and z["storage_object_id"] == 703
    assert [x["storage_id"] for x in _verbrauch(bup.tmp)] == [702, 703]


def test_bild_falscher_upscale_ohne_aufruf(bup, client):
    r = client.post("/ai/genimage/flow", json={"prompt": "x", "upscale": "8k", "confirm_api_billing": True})
    assert r.status_code == 422 and bup.aufrufe == []


# --- Nano Banana 3 (#5976, Alex 10.12.2026) -------------------------------------

def _bild(client, **felder):
    return client.post("/ai/genimage/flow", json={"prompt": "x", "confirm_api_billing": True, **felder})


def test_nb3_vorgabe_mit_aufloesung_und_denkstufe_gesendet(bup, client):
    r = _bild(client, resolution="2K", thinking_level="high")
    assert r.status_code == 200, r.text
    assert bup.gesendet == {"prompt": "x", "model": "nano-banana-3", "aspectRatio": "1:1", "count": 1,
                            "resolution": "2k", "thinkingLevel": "high"}
    assert r.json()["model"] == "nano-banana-3" and "hinweis" not in r.json()


@pytest.mark.parametrize("felder,fehler", [
    ({"model": "nano-banana-2", "resolution": "2k"}, "option_only_for_model"),
    ({"model": "nano-banana-pro", "thinking_level": "low"}, "option_only_for_model"),
    ({"resolution": "4k"}, "invalid_resolution"),
    ({"thinking_level": "max"}, "invalid_thinking_level"),
    ({"upscale": "16k"}, "invalid_upscale"),
    ({"upscale": "8k"}, "upscale_8k_requires"),
    ({"upscale": "8k", "resolution": "1k"}, "upscale_8k_requires"),
    ({"model": "nano-banana-2", "upscale": "8k"}, "upscale_8k_requires"),
])
def test_nb3_optionen_ungueltig_ohne_aufruf(bup, client, felder, fehler):
    r = _bild(client, **felder)
    assert r.status_code == 422 and r.json()["detail"]["error"] == fehler
    assert bup.aufrufe == []


def test_referenzen_14_bei_nb3_sonst_10(bup, client, monkeypatch):
    zaehler = {"n": 0}

    async def hoch(wert):
        zaehler["n"] += 1
        return f"m{wert}"
    monkeypatch.setattr(fr, "_bild_hochladen", hoch)
    vierzehn = [str(i) for i in range(1, 15)]
    r = _bild(client, model="nano-banana-2", reference_images=vierzehn[:11])
    assert r.status_code == 422 and r.json()["detail"]["max"] == 10 and zaehler["n"] == 0
    r = _bild(client, reference_images=vierzehn + ["15"])
    assert r.status_code == 422 and r.json()["detail"]["max"] == 14 and zaehler["n"] == 0
    r = _bild(client, reference_images=vierzehn)
    assert r.status_code == 200, r.text
    assert bup.gesendet["reference_14"] == "m14" and zaehler["n"] == 14


def test_8k_aus_nb3_in_2k(bup, client, monkeypatch):
    import base64
    alt = bup.handler
    stufen = []

    def h(req):
        if str(req.url).endswith("/images/upscale"):
            stufen.append(json.loads(req.content)["resolution"])
            return httpx.Response(200, json={"encodedImage": base64.b64encode(b"JPG8K").decode()})
        return alt(req)
    monkeypatch.setattr(fr, "_client", lambda timeout=60.0: httpx.AsyncClient(transport=httpx.MockTransport(h)))
    r = _bild(client, resolution="2k", upscale="8k")
    assert r.status_code == 200, r.text
    assert stufen == ["8k", "8k"] and r.json()["images"][0]["upscaled"] == "8k"


def test_modell_rohwert_je_bild_und_hinweis_bei_pro(bup, client, monkeypatch):
    alt = bup.handler

    def h(req):
        if req.method == "POST" and str(req.url).endswith("/images"):
            bup.gesendet = json.loads(req.content)
            return httpx.Response(200, json={"jobId": "ji2", "media": [
                {"image": {"generatedImage": {"mediaGenerationId": "g1", "modelNameType": "HARBOR_SEAL",
                                              "fifeUrl": "https://img.example/a.png"}}}]})
        return alt(req)
    monkeypatch.setattr(fr, "_client", lambda timeout=60.0: httpx.AsyncClient(transport=httpx.MockTransport(h)))
    b = _bild(client, model="nano-banana-pro").json()
    assert b["model"] == "nano-banana-pro" and "22.12.2026" in b["hinweis"]
    assert b["images"][0]["model_name_type"] == "HARBOR_SEAL"


# --- Vertrauliche Ergebnisse (EDERA-EDWARD, 17.11.2026) ------------------------

def _formular(req: httpx.Request) -> dict:
    """Textfelder aus dem multipart-Upload (ohne die Datei)."""
    import re as _re
    felder = {}
    for name, wert in _re.findall(rb'name="([^"]+)"\r\n\r\n([^\r]*)\r\n', req.content):
        felder[name.decode()] = wert.decode()
    return felder


def _mit_formular(u):
    alt = u.handler
    u.formulare = []

    def h(req):
        if req.method == "POST" and str(req.url).endswith("/storage/upload"):
            f = _formular(req)
            u.formulare.append(f)
            r = alt(req)
            d = r.json()
            if f.get("grant_scope"):
                d["grant_scope"] = f["grant_scope"]
            return httpx.Response(200, json=d)
        return alt(req)
    return h


def _als_jwt_agent(monkeypatch, name="EDERA-EDWARD"):
    from ai.services import bild_verbrauch as bv
    monkeypatch.setattr(bv, "aufrufer", lambda a, x: (name, "jwt"))


def test_video_privat_bindet_an_den_angemeldeten_agenten(up, client, monkeypatch):
    h = _mit_formular(up)
    monkeypatch.setattr(fr, "_client", lambda timeout=60.0: httpx.AsyncClient(
        transport=httpx.MockTransport(h)))
    _als_jwt_agent(monkeypatch)
    r = client.post("/ai/genvideo/flow", json={"prompt": "x", "private": True, "confirm_api_billing": True})
    assert r.status_code == 200, r.text
    assert "private" not in up.gesendet  # geht nicht an Google
    _fertig(up)
    b = client.get(f"/ai/genvideo/flow/status/{up.job['jobid']}").json()
    f = up.formulare[0]
    assert f["is_public"] == "false" and f["private"] == "true"
    assert f["grant_scope"] == "cloud-session:EDERA-EDWARD"
    assert b["clips"][0]["private"] is True and b["clips"][0]["grant_scope"] == "cloud-session:EDERA-EDWARD"


def test_video_ohne_private_bleibt_oeffentlich_und_ungebunden(up, client, monkeypatch):
    h = _mit_formular(up)
    monkeypatch.setattr(fr, "_client", lambda timeout=60.0: httpx.AsyncClient(
        transport=httpx.MockTransport(h)))
    _als_jwt_agent(monkeypatch)
    client.post("/ai/genvideo/flow", json={"prompt": "x", "confirm_api_billing": True})
    _fertig(up)
    b = client.get(f"/ai/genvideo/flow/status/{up.job['jobid']}").json()
    f = up.formulare[0]
    assert f["is_public"] == "true" and "private" not in f and "grant_scope" not in f
    assert "private" not in b["clips"][0]


def test_bild_privat_auch_beim_hochskalieren_und_nur_mit_jwt_gebunden(bup, client, monkeypatch):
    import base64
    alt = bup.handler

    def mit_upscale(req):
        if str(req.url).endswith("/images/upscale"):
            return httpx.Response(200, json={"encodedImage": base64.b64encode(b"JPG").decode()})
        return alt(req)
    bup.handler = mit_upscale
    h = _mit_formular(bup)
    monkeypatch.setattr(fr, "_client", lambda timeout=60.0: httpx.AsyncClient(
        transport=httpx.MockTransport(h)))
    # Nur Kopfzeile, kein JWT: privat ja, Bindung nein (Kopf ist faelschbar).
    r = client.post("/ai/genimage/flow", headers={"X-Agent-Name": "EDERA-EDWARD"},
                    json={"prompt": "x", "private": True, "upscale": "4k", "confirm_api_billing": True})
    assert r.status_code == 200, r.text
    assert len(bup.formulare) == 4  # 2 Bilder (Mock liefert zwei) + 2 Hochskalierte
    assert all(f["private"] == "true" and f["is_public"] == "false" for f in bup.formulare)
    assert all("grant_scope" not in f for f in bup.formulare)
    assert all(i["private"] is True and "hint" in i for i in r.json()["images"])


def test_scope_fuer_wie_storage_mcp():
    assert fr.scope_fuer("EDERA-EDWARD") == "cloud-session:EDERA-EDWARD"
    assert fr.scope_fuer("Ä b") == "cloud-session-x:" + "Ä b".encode().hex()
    assert fr.privat_ablage(True, "A", "header") == {"privat": True, "grant_scope": None}
    assert fr.privat_ablage(False, "A", "jwt") == {}


# --- #6724: fifeUrl 403 -> Adresse ueber /assets, sonst 502 statt 200 ohne Bild ---

class Fife403(BildUpstream):
    """Google sperrt die fifeUrl (15.12.2026), /assets liefert eine neue Adresse."""
    assets_ok = True

    def handler(self, req):
        u = str(req.url)
        if req.method == "POST" and u.endswith("/images"):
            self.aufrufe.append((req.method, u))
            return httpx.Response(200, json={"jobId": "ji6724", "media": [
                {"image": {"generatedImage": {"mediaGenerationId": "g/1", "seed": 5,
                                              "fifeUrl": "https://lh3.example/asb/geheim"}}}]})
        if req.method == "GET" and u.startswith("https://lh3.example/"):
            self.aufrufe.append((req.method, u))
            return httpx.Response(403, text="<html>Error 403</html>")
        if req.method == "GET" and "/assets/" in u:
            self.aufrufe.append((req.method, u))
            if not self.assets_ok:
                return httpx.Response(503, json={"error": "noch nicht"})
            return httpx.Response(200, json={"url": "https://flow-content.example/x.jpg",
                                             "mediaGenerationId": "g/1"})
        if req.method == "GET" and u.startswith("https://flow-content.example/"):
            self.aufrufe.append((req.method, u))
            return httpx.Response(200, content=b"JPG", headers={"content-type": "image/jpeg"})
        return super().handler(req)


@pytest.fixture
def f403(monkeypatch, tmp_path):
    u = Fife403()
    monkeypatch.setenv("USEAPI_TOKEN", "t")
    monkeypatch.setenv("FLOW_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("VERBRAUCH_DIR", str(tmp_path / "verbrauch"))
    monkeypatch.setattr(fr, "_client", lambda timeout=60.0: httpx.AsyncClient(
        transport=httpx.MockTransport(u.handler)))
    import ai.clients.storage_client as sc
    monkeypatch.setattr(sc, "storage_api_key", lambda: "k")
    u.tmp = tmp_path
    return u


def test_6724_fife_403_holt_adresse_ueber_assets(f403, client, caplog):
    import logging
    caplog.set_level(logging.WARNING, logger="ai.routes.flow_routes")
    r = client.post("/ai/genimage/flow", json={"prompt": "Haus", "confirm_api_billing": True})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["storage_object_id"] == 701 and b["image_url"].endswith("/storage/media/701")
    assert ("GET", "https://api.useapi.net/v1/google-flow/assets/g%2F1") in f403.aufrufe
    log = caplog.text
    assert "403" in log and "lh3.example" in log and "geheim" not in log


def test_6724_ohne_bytes_502_statt_200_ohne_adresse(f403, client, caplog):
    import logging
    caplog.set_level(logging.WARNING, logger="ai.routes.flow_routes")
    f403.assets_ok = False
    r = client.post("/ai/genimage/flow", json={"prompt": "Haus", "confirm_api_billing": True})
    assert r.status_code == 502, r.text
    d = r.json()["detail"]
    assert d["error"] == "flow_save_failed" and d["retryable"] is True
    assert d["job_id"] == "ji6724" and d["media_generation_ids"] == ["g/1"]
    assert d["save_status"] == 403 and d["save_host"] == "lh3.example"
    assert f403.uploads == 0
    assert "geheim" not in caplog.text and "geheim" not in r.text


# --- #6805: Dateiendung und Typ folgen dem Inhalt ---

JPEG, PNG = b"\xff\xd8\xff\xe0rest", b"\x89PNG\r\n\x1a\nrest"
WEBP = b"RIFF\x10\x00\x00\x00WEBPrest"


def _bild_upload(monkeypatch, up, client, inhalt, kopf=None):
    """Ein Bild ueber die Route erzeugen; gibt den Kopf des Datei-Teils beim Storage zurueck."""
    import base64
    teile = []

    def h(req):
        u = str(req.url)
        if u.endswith("/images"):
            bild = {"mediaGenerationId": "g1", "seed": 5}
            bild.update({"fifeUrl": "https://img.example/a"} if kopf
                        else {"encodedImage": base64.b64encode(inhalt).decode()})
            return httpx.Response(200, json={"jobId": "j", "media": [{"image": {"generatedImage": bild}}]})
        if u.startswith("https://img.example/"):
            return httpx.Response(200, content=inhalt, headers={"content-type": kopf})
        teile.append(req.content.split(b'name="file"')[1].split(b"\r\n\r\n")[0].decode())
        return httpx.Response(200, json={"id": 9})
    monkeypatch.setattr(fr, "_client", lambda timeout=60.0: httpx.AsyncClient(transport=httpx.MockTransport(h)))
    r = client.post("/ai/genimage/flow", json={"prompt": "Haus", "confirm_api_billing": True})
    assert r.status_code == 200, r.text
    return teile[0]


@pytest.mark.parametrize("inhalt,kopf,endung,typ", [
    (JPEG, "image/jpeg", ".jpg", "image/jpeg"),
    (JPEG, "application/octet-stream", ".jpg", "image/jpeg"),
    (JPEG, None, ".jpg", "image/jpeg"),
    (WEBP, "image/webp", ".webp", "image/webp"),
    (PNG, "image/png", ".png", "image/png"),
])
def test_6805_endung_und_typ_folgen_dem_inhalt(monkeypatch, bup, client, inhalt, kopf, endung, typ):
    teil = _bild_upload(monkeypatch, bup, client, inhalt, kopf)
    assert f'{endung}"' in teil and f"Content-Type: {typ}" in teil, teil


def test_6805_video_und_unbekanntes_behalten_den_namen():
    assert fr._name_passend("flow_0_1.mp4", fr._bild_typ(b"\x00\x00\x00\x18ftypmp42", "video/mp4")) == "flow_0_1.mp4"
    assert fr._name_passend("flow_nano-banana-2.1_0.png", "application/octet-stream") == "flow_nano-banana-2.1_0.png"


# --- Video bearbeiten (#6886) ---------------------------------------------------

def _mp4(pfad, sekunden, masse="64x36", extra=()):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=red:s={masse}:r=24:d={sekunden}",
                    *extra, "-pix_fmt", "yuv420p", str(pfad)], check=True)
    return pfad.read_bytes()


class Film:
    """Quelle des Aufrufers: merkt sich die Adressen und liefert `inhalt`."""
    def __init__(self, inhalt, typ="video/mp4"):
        self.inhalt, self.typ, self.adressen = inhalt, typ, []

    @contextlib.asynccontextmanager
    async def oeffne(self, c, url, mit_schluessel=True, **k):
        assert mit_schluessel is False
        self.adressen.append(url)

        async def teile(_n):
            yield self.inhalt
        yield SimpleNamespace(headers={"content-type": self.typ}, aiter_bytes=teile)


@pytest.fixture
def vup(up, monkeypatch, tmp_path):
    """Flow nimmt ein Video an; die Quelle ist ein echtes MP4 von 5 s im Querformat."""
    from ai.clients import storage_abruf as sa
    up.film = Film(_mp4(tmp_path / "quelle.mp4", 5))
    monkeypatch.setattr(sa, "oeffne", lambda *a, **k: up.film.oeffne(*a, **k))
    alt = up.handler

    def h(req):
        if req.method == "POST" and str(req.url).endswith("/assets"):
            up.aufrufe.append((req.method, str(req.url)))
            up.hochgeladen = (req.headers["content-type"], bytes(req.content))
            return httpx.Response(200, json={"mediaGenerationId": {"mediaGenerationId": "user:1-video:abc"}})
        return alt(req)
    monkeypatch.setattr(fr, "_client", lambda timeout=60.0: httpx.AsyncClient(transport=httpx.MockTransport(h)))
    return up


def _bearbeite(client, **k):
    return client.post("/ai/genvideo/flow", json={"prompt": "Studiolicht", "reference_video": "4711",
                                                  "confirm_api_billing": True, **k})


def test_video_bearbeiten_sendet_den_film_und_keine_dauer(vup, client):
    r = _bearbeite(client, resolution="360p", private=True)
    assert r.status_code == 200, r.text
    assert vup.gesendet == {"prompt": "Studiolicht", "model": "omni-flash-1.2", "aspectRatio": "landscape",
                            "resolution": "360p", "count": 1, "async": True, "referenceVideo_1": "user:1-video:abc",
                            "startFrameIndex_1": 0, "endFrameIndex_1": 120}
    assert vup.hochgeladen == ("video/mp4", vup.film.inhalt)
    assert vup.film.adressen[0].endswith("/storage/media/4711")            # kein variant: das Original
    assert r.json()["estimated_credits"] == 5 and r.json()["edit_seconds"] == 5 and "warning" not in r.json()
    assert fr._lesen(vup.job["jobid"])["private"] is True


def test_video_ausschnitt_in_bildern_und_credits_dafuer(vup, client):
    r = _bearbeite(client, video_start_s=1, video_end_s=4.5)
    assert r.status_code == 200, r.text
    assert (vup.gesendet["startFrameIndex_1"], vup.gesendet["endFrameIndex_1"]) == (24, 108)
    assert r.json()["estimated_credits"] == 12                              # 3,5 s -> 4 s zu 3 Credits


@pytest.mark.parametrize("masse,extra,seite", [("36x64", (), "portrait"), ("64x36", (), "landscape")])
def test_video_seite_kommt_aus_dem_film(vup, client, tmp_path, masse, extra, seite):
    vup.film.inhalt = _mp4(tmp_path / "x.mp4", 3, masse, extra)
    assert _bearbeite(client).status_code == 200 and vup.gesendet["aspectRatio"] == seite
    assert _bearbeite(client, aspect_ratio="9:16").status_code == 200 and vup.gesendet["aspectRatio"] == "portrait"


@pytest.mark.parametrize("felder,fehler", [
    ({"model": "veo-3.1-lite"}, "model_without_video_input"), ({"model": "omni-flash"}, "model_without_video_input"),
    ({"duration": 5}, "not_with_reference_video"), ({"start_image": "1"}, "not_with_reference_video"),
    ({"video_start_s": 3, "video_end_s": 3}, "video_range_invalid")])
def test_video_unvertraegliches_vor_jedem_abruf(vup, client, felder, fehler):
    r = _bearbeite(client, **felder)
    assert r.status_code == 422 and r.json()["detail"]["error"] == fehler
    assert vup.aufrufe == [] and vup.film.adressen == []


def test_video_ausschnitt_ohne_video_422(vup, client):
    r = client.post("/ai/genvideo/flow", json={"prompt": "x", "video_end_s": 4, "confirm_api_billing": True})
    assert r.status_code == 422 and r.json()["detail"]["error"] == "video_range_requires_reference_video"
    assert vup.aufrufe == []


@pytest.mark.parametrize("felder,status,fehler", [
    ({"video_start_s": 2.1}, 422, "video_range_invalid"), ({"video_start_s": 9}, 422, "video_range_invalid"),
    ({"max_credits": 14}, 422, "over_max_credits")])
def test_video_abgelehnt_bevor_der_film_hinausgeht(vup, client, felder, status, fehler):
    """Gemessen und gerechnet wird vor dem Hochladen: Danach laege der Film schon bei Google."""
    r = _bearbeite(client, **felder)
    assert r.status_code == status and r.json()["detail"]["error"] == fehler
    assert len(vup.film.adressen) == 1 and vup.aufrufe == []


def test_video_ohne_freigabe_wird_nicht_einmal_geladen(vup, client):
    assert _bearbeite(client, confirm_api_billing=False).status_code == 403
    assert vup.film.adressen == [] and vup.aufrufe == []


@pytest.mark.parametrize("inhalt,typ,fehler", [(b"kein film", "video/mp4", "video_unreadable"),
                                               (None, "video/quicktime", "video_type_not_supported"),
                                               (b"\x89PNG", "image/png", "video_type_not_supported")])
def test_video_falsche_datei_geht_nie_hinaus(vup, client, inhalt, typ, fehler):
    vup.film.typ, vup.film.inhalt = typ, inhalt or vup.film.inhalt
    r = _bearbeite(client)
    assert r.status_code == 422 and r.json()["detail"]["error"] == fehler and vup.aufrufe == []


def test_video_zu_gross(vup, client, monkeypatch):
    monkeypatch.setattr(fr, "VIDEO_MAX_MB", 0)
    r = _bearbeite(client)
    assert r.status_code == 422 and r.json()["detail"]["error"] == "video_too_large" and vup.aufrufe == []


@pytest.mark.parametrize("dauer,von,bis,erwartet", [
    (15.02, 0, None, (0, 360)), (15.02, 0, 15.02, (0, 360)), (60, 0, 15, (0, 360)), (60, 5, 15, (120, 360)),
    (10, 2, 99, (48, 240)), (10, 0, None, (0, 240)), (3.04, 0, None, (0, 72)), (5, 0, 3.04, (0, 73)), (5, 2, 5, (48, 120)),
    (15.1, 0, None, None), (20, 0, 15.04, None), (60, 0, None, None), (60, 20, 30, None), (10, 9.5, None, None),
    (10, 12, None, None), (10, 0, 2.95, None), (2, 0, None, None)])
def test_ausschnitt_grenzen(dauer, von, bis, erwartet):
    """Flow zaehlt nur bis Bild 360: Alles muss in den ersten 15 s liegen."""
    if erwartet is None:
        with pytest.raises(fr.HTTPException) as e:
            fr._ausschnitt(dauer, von, bis)
        assert e.value.status_code == 422
    else:
        assert fr._ausschnitt(dauer, von, bis) == erwartet


@pytest.mark.parametrize("felder,bilder,credits", [
    ({"video_end_s": 3}, (0, 72), 9), ({"video_end_s": 3.04}, (0, 73), 12), ({"video_end_s": 3.06}, (0, 73), 12),
    ({"video_start_s": 1, "video_end_s": 4.04}, (24, 97), 12), ({"video_start_s": 1.02, "video_end_s": 4}, (24, 96), 9)])
def test_video_kosten_folgen_den_gesendeten_bildern(vup, client, felder, bilder, credits):
    """ReviewCodex 32754/M2: Derselbe Auftrag (zwei Enden, gleiches Bild) kostete geschaetzt verschieden viel."""
    r = _bearbeite(client, max_credits=credits, **felder)
    assert r.status_code == 200 and r.json()["estimated_credits"] == credits
    assert (vup.gesendet["startFrameIndex_1"], vup.gesendet["endFrameIndex_1"]) == bilder
    vup.aufrufe.clear()
    assert _bearbeite(client, max_credits=credits - 1, **felder).status_code == 422 and vup.aufrufe == []


@pytest.mark.parametrize("ende,credits,hinweis", [(10, 10, False), (10.05, 12, True), (15, 20, True)])
def test_video_tarifsprung_bei_zehn_sekunden(vup, client, tmp_path, ende, credits, hinweis):
    vup.film.inhalt = _mp4(tmp_path / "lang.mp4", 16)
    r = _bearbeite(client, resolution="360p", video_end_s=ende)
    assert r.status_code == 200 and r.json()["estimated_credits"] == credits and ("warning" in r.json()) is hinweis


def test_video_messung_gescheitert_geht_nicht_hinaus(vup, client, monkeypatch):
    """ReviewCodex 32754/M1: rc 9 mit brauchbarem JSON galt als gemessen."""
    echt = fr.subprocess.run

    def lauf(befehl, **k):
        r = echt(befehl, **k)
        assert json.loads(r.stdout)["streams"]
        return subprocess.CompletedProcess(befehl, 9, r.stdout, "geheim aus der Datei")
    monkeypatch.setattr(fr.subprocess, "run", lauf)
    r = _bearbeite(client)
    assert r.status_code == 422 and "geheim" not in r.text and vup.aufrufe == []


@pytest.mark.parametrize("art", ["mov", "mkv", "nur ton", "titelbild", "abgeschnitten"])
def test_video_kein_mp4_mit_bildspur(vup, client, tmp_path, monkeypatch, art):
    """Gemeldet wird immer video/mp4. Was kein MP4 ist, liest auch ffprobe nicht."""
    quelle, ziel = tmp_path / "q.mp4", tmp_path / {"mov": "x.mov", "mkv": "x.mkv"}.get(art, "x.mp4")
    inhalt = _mp4(quelle, 2)
    ton = ["-f", "lavfi", "-i", "sine=d=2", "-c:a", "aac"]
    if art in ("mov", "mkv"):
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(quelle), "-c", "copy", str(ziel)], check=True)
        monkeypatch.setattr(fr.subprocess, "run", lambda *a, **k: pytest.fail("ffprobe auf fremdem Container"))
    elif art == "nur ton":
        subprocess.run(["ffmpeg", "-v", "error", *ton, str(ziel)], check=True)
    elif art == "titelbild":
        bild = tmp_path / "b.png"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(quelle), "-frames:v", "1", str(bild)], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(bild), *ton, "-map", "0", "-map", "1", "-c:v", "copy",
                        "-disposition:v:0", "attached_pic", str(ziel)], check=True)
    else:
        ziel.write_bytes(inhalt[:40])
    vup.film.inhalt = ziel.read_bytes()
    r = _bearbeite(client)
    assert r.status_code == 422 and r.json()["detail"]["error"] == "video_unreadable" and vup.aufrufe == []


def _mdat(b):
    """Stelle und Laenge des Bilddaten-Kastens."""
    i = b.index(b"mdat") - 4
    return i, int.from_bytes(b[i:i + 4], "big")


def _kasten(inhalt):
    return (len(inhalt) + 8).to_bytes(4, "big") + b"mdat" + inhalt


@pytest.mark.parametrize("schaden", [
    None, "ohne Bilddaten", "nur der Kopf", "halbe Bilddaten", "letztes Byte fehlt", "leerer Kasten", "kuerzerer Kasten"])
def test_video_bilddaten_muessen_da_sein(vup, client, tmp_path, schaden):
    """ReviewCodex 32796: Mit vorangestelltem Verzeichnis (+faststart) sah ein abgeschnittener Film ganz aus."""
    ganz = _mp4(tmp_path / "fs.mp4", 5, extra=("-movflags", "+faststart"))
    i, n = _mdat(ganz)
    assert ganz.index(b"moov") < i
    vup.film.inhalt = {None: ganz, "ohne Bilddaten": ganz[:i], "nur der Kopf": ganz[:i + 8],
                       "halbe Bilddaten": ganz[:i + n // 2], "letztes Byte fehlt": ganz[:-1],
                       "leerer Kasten": ganz[:i] + _kasten(b""),
                       "kuerzerer Kasten": ganz[:i] + _kasten(ganz[i + 8:i + n // 2])}[schaden]
    r = _bearbeite(client)
    if schaden is None:
        assert r.status_code == 200 and vup.hochgeladen[1] == ganz
    else:
        assert r.status_code == 422 and r.json()["detail"]["error"] == "video_unreadable" and vup.aufrufe == []


@pytest.mark.parametrize("fehlt", [1, 5, 40])
@pytest.mark.parametrize("laenge", ["bis Dateiende", "passend"])
def test_video_angeschnittenes_letztes_bild(vup, client, tmp_path, laenge, fehlt):
    """ReviewCodex 32816: Der Kasten passt, alle 120 Pakete zaehlen mit, rc ist 0. Nur stderr nennt den Schaden."""
    ganz = _mp4(tmp_path / "fs.mp4", 5, extra=("-movflags", "+faststart"))
    i, n = _mdat(ganz)
    bilder = ganz[i + 8:i + n - fehlt]
    kopf = b"\0\0\0\0mdat" if laenge == "bis Dateiende" else _kasten(bilder)[:8]
    vup.film.inhalt = ganz[:i] + kopf + bilder
    r = _bearbeite(client)
    assert r.status_code == 422 and r.json()["detail"]["error"] == "video_unreadable" and vup.aufrufe == []
    vup.film.inhalt = ganz[:i] + (b"\0\0\0\0mdat" if laenge == "bis Dateiende" else ganz[i:i + 8]) + ganz[i + 8:]
    assert _bearbeite(client).status_code == 200                            # dieselbe Form, unbeschaedigt


@pytest.mark.parametrize("art", ["Schnitt ohne Neukodierung", "andere Bildrate", "fragmentiert"])
def test_video_gewoehnliche_dateien(vup, client, tmp_path, art):
    """Schnittlisten und andere Bildraten sind in Ordnung. Fragmentierte MP4 nennen keine Bildzahl, also kein Beleg."""
    quelle, ziel = tmp_path / "q.mp4", tmp_path / "z.mp4"
    _mp4(quelle, 6, extra=("-bf", "2", "-g", "48"))
    wie = {"Schnitt ohne Neukodierung": ["-ss", "1.3", "-i", str(quelle), "-t", "4", "-c", "copy"],
           "andere Bildrate": ["-i", str(quelle), "-r", "30000/1001"],
           "fragmentiert": ["-i", str(quelle), "-c", "copy", "-movflags", "frag_keyframe+empty_moov"]}[art]
    subprocess.run(["ffmpeg", "-v", "error", *wie, str(ziel)], check=True)
    vup.film.inhalt = ziel.read_bytes()
    r = _bearbeite(client)
    assert r.status_code == (422 if art == "fragmentiert" else 200), r.text


def test_video_hinweis_dass_der_ganze_film_hinausgeht():
    """ReviewCodex 32754/H1: steht am Feld, also vor dem Aufruf."""
    felder = fr.FlowVideoRequest.model_fields
    assert "ganze Film" in felder["reference_video"].description and "private=true" in felder["reference_video"].description
    assert all("ganze Film" in felder[n].description for n in ("video_start_s", "video_end_s"))


def test_video_ueber_zehn_sekunden_mit_hinweis(vup, client, tmp_path):
    vup.film.inhalt = _mp4(tmp_path / "lang.mp4", 12)
    r = _bearbeite(client, resolution="360p")
    assert r.status_code == 200 and "10 s" in r.json()["warning"] and r.json()["estimated_credits"] == 14
