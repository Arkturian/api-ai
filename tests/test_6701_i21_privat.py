"""6701/I21 (Projekt 39 „Private Kanäle“): KI-Ablagen privater Konten absichern.

Vorher wusste die api-ai bei keinem Aufruf, ob er von einem privaten Konto kam.
Ergebnisse lagen oeffentlich und unter Alex' Namen im Storage (owner_email-Vorgabe),
Auftragsdateien hielten Antworten und Abschriften im Klartext, das Journal Prompt-
Anfaenge, und aufraeumen() lief nie (#4410).

Geprueft ohne Zugangsdaten: storage-api, auth-api und Anbieter sind Attrappen.
Die Tests holen die neuen Module erst im Test, damit sie am alten Stand an der
Behauptung scheitern und nicht schon beim Sammeln.
"""
import asyncio
import json
import logging
import os
import time
import types
from contextlib import asynccontextmanager

import httpx
import pytest
from fastapi.testclient import TestClient

import main
from ai.services import aufruf
from ai.services import jwt_pruefung

INHABERIN = "inhaberin@example.org"
GEHEIM = "Vertraulicher Satz der Inhaberin 4711"


# --- Attrappen ---------------------------------------------------------------

class _Antwort(httpx.Response):
    pass


@pytest.fixture
def storage(monkeypatch):
    """Faengt jeden POST an /storage/upload; liefert encrypted wie verlangt."""
    st = types.SimpleNamespace(uploads=[], status=200, encrypted_antwort=None)
    echt_post = httpx.AsyncClient.post

    async def post(self, url, *a, **kw):
        if "/storage/upload" not in str(url):
            return await echt_post(self, url, *a, **kw)
        daten = dict(kw.get("data") or {})
        koepfe = dict(kw.get("headers") or {})
        st.uploads.append({"url": str(url), "data": daten, "headers": koepfe})
        enc = st.encrypted_antwort if st.encrypted_antwort is not None else daten.get("encrypted") == "true"
        req = httpx.Request("POST", str(url))
        return httpx.Response(st.status, json={"id": 4242, "encrypted": enc, "object_key": "k",
                                               "original_filename": "f", "file_url": "https://s/4242",
                                               "grant_scope": daten.get("grant_scope")}, request=req)

    @asynccontextmanager
    async def stream(self, method, url, *a, **kw):
        req = httpx.Request(method, str(url))

        class _R:
            headers = {"content-type": "video/mp4"}
            status_code = 200

            def raise_for_status(self):
                return None

            async def aiter_bytes(self, n=65536):
                yield b"\x00\x00\x00\x18ftypmp42"

        yield _R()

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(httpx.AsyncClient, "stream", stream)
    monkeypatch.setenv("STORAGE_API_KEY", "test-schluessel")
    monkeypatch.setenv("STORAGE_KI_ABLAGE_SCHLUESSEL", "ki-ablage-test")
    return st


def _auftrag(privat=True, inhaber=INHABERIN, grund="claim"):
    try:
        from ai.services.privat_auftrag import Auftrag
        return Auftrag(privat, inhaber, grund)
    except ImportError:  # alter Stand: ein Platzhalter, den niemand liest
        return types.SimpleNamespace(privat=privat, inhaber=inhaber, grund=grund)


@pytest.fixture
def privat_kontext():
    marke = aufruf.KONTEXT.set({"pfad": "/ai/test", "aufrufer": "test", "privat": _auftrag()})
    yield
    aufruf.KONTEXT.reset(marke)


def _verschluesselt_fuer_inhaberin(upload):
    d, h = upload["data"], upload["headers"]
    assert d.get("encrypted") == "true", d
    assert d.get("private") == "true", d
    assert d.get("is_public") == "false", d
    assert "owner_email" not in d, d
    assert h.get("X-On-Behalf-Of") == INHABERIN, h
    assert h.get("X-API-KEY") == "ki-ablage-test", "eigener Schluessel mit Profil ki-ablage"
    assert d.get("reuse_existing") == "false", d
    # Positivliste des Profils ki-ablage (storage-api 7dcaf86)
    erlaubt = {"context", "original_filename", "is_public", "private", "encrypted", "reuse_existing",
               "ai_mode", "grant_scope"}
    assert set(d) <= erlaubt, set(d) - erlaubt
    assert set(h) == {"X-API-KEY", "X-On-Behalf-Of"}, h


# --- 1-6: die sechs Ablagewege ----------------------------------------------

def test_weg_storage_client(storage, privat_kontext):
    from ai.clients import storage_client
    asyncio.run(storage_client.save_file_and_record(b"\x89PNG..", "bild.png", is_public=True))
    assert len(storage.uploads) == 1
    _verschluesselt_fuer_inhaberin(storage.uploads[0])


def test_weg_flow_spaet_aus_der_akte(storage, tmp_path, monkeypatch):
    """Das Video wird erst bei der Statusabfrage gesichert, ohne Aufrufkontext:
    Inhaberin und Status kommen aus der Akte des Auftrags."""
    from ai.routes import flow_routes as fr
    monkeypatch.setenv("FLOW_JOBS_DIR", str(tmp_path / "flow"))
    akte = {"agent": "PrivatAgent", "quelle": "jwt", "private": False,
            "konto": {"privat": True, "inhaber": INHABERIN, "grund": "claim"}}
    fr._schreiben("job-privat-1", akte)
    job = {"status": "completed", "response": {"media": [{"mediaGenerationId": "m1",
                                                           "videoUrl": "https://flow.example/v.mp4"}]}}
    monkeypatch.setattr("ai.services.bild_verbrauch.buchen", lambda **kw: None)
    out = asyncio.run(fr._abschliessen("job-privat-1", job, sichern=True, collection_id=None, link_id=None))
    assert out["gesichert"]["m1"]["storage_object_id"] == 4242, out
    _verschluesselt_fuer_inhaberin(storage.uploads[0])


def test_weg_kling_statusabfrage(storage, tmp_path, monkeypatch):
    """Kling sichert bei GET /status; gezaehlt wird, wer den Auftrag erteilt hat."""
    from ai.routes import kling_routes as kr
    monkeypatch.setenv("PRIVAT_AKTEN_DIR", str(tmp_path / "akten"))
    try:
        from ai.services import privat_auftrag as pa
        pa.merken("kling", "task-privat-1", _auftrag())
    except ImportError:
        pass

    async def kling_call(method, path, payload=None):
        return {"task_status": "succeed",
                "task_result": {"videos": [{"url": "https://kling.example/v.mp4"}]}}
    monkeypatch.setattr(kr, "_kling_call", kling_call)
    r = TestClient(main.app).get("/ai/genvideo/kling/status/task-privat-1?save_to_storage=true")
    assert r.status_code == 200, r.text
    assert len(storage.uploads) == 1
    _verschluesselt_fuer_inhaberin(storage.uploads[0])


def test_weg_hunyuan3d(storage, privat_kontext):
    from ai.routes import hunyuan3d_routes as hr
    out = asyncio.run(hr._save_files_to_storage([{"Url": "https://tc.example/m.glb", "Type": "glb"}], None, None))
    assert out[0]["storage_object_id"] == 4242, out
    _verschluesselt_fuer_inhaberin(storage.uploads[0])


def test_weg_narration(storage, privat_kontext):
    from ai.services.narration_service import NarrationRequest, NarrationService
    req = NarrationRequest.model_validate({"text": "x", "character": {"name": "Erzaehler", "voice_id": "v1"},
                                           "save_options": {"is_public": True}})
    asyncio.run(NarrationService._save_audio(NarrationService.__new__(NarrationService), b"ID3", req))
    _verschluesselt_fuer_inhaberin(storage.uploads[0])


def _jwt(monkeypatch, tokens):
    def pruefen(a):
        if not a:
            return None
        return tokens.get(a.split(" ", 1)[1])
    monkeypatch.setattr(jwt_pruefung, "pruefen", pruefen)
    monkeypatch.setattr(jwt_pruefung, "claims_oder_none", pruefen)


def test_weg_vision_bruecke_legt_nichts_ab(storage, monkeypatch, tmp_path):
    """Die Vision-Bruecke lud Bilder eine Stunde oeffentlich hoch. Bei privat geht
    das Bild nur als lokale Datei an gemini und ist danach weg."""
    from ai.routes import text_ai_routes as tr
    _jwt(monkeypatch, {"tok-privat": {"type": "agent", "sub": "agent:PrivatAgent", "agent_name": "PrivatAgent",
                                      "owner_email": INHABERIN, "privat": True}})
    gesehen = {}

    async def gemini(prompt, model=None, api_key=None, request=None):
        pfade = list(prompt.image_paths or [])
        gesehen["pfade"] = pfade
        gesehen["da"] = [os.path.exists(p) for p in pfade]
        return {"response": "ok", "model": "gemini", "provider": "gemini"}
    monkeypatch.setattr(tr, "gemini_endpoint", gemini)
    png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    r = TestClient(main.app).post("/ai/gemini/vision", headers={"Authorization": "Bearer tok-privat"},
                                  json={"prompt": {"text": "Was ist das?", "images": [png]}})
    assert r.status_code == 200, r.text
    assert storage.uploads == []
    assert gesehen["pfade"] and all(p.startswith("/tmp/vision-privat-") for p in gesehen["pfade"])
    assert all(gesehen["da"])
    assert not any(os.path.exists(p) for p in gesehen["pfade"])


# --- Ablage scheitert lieber, als offen abzulegen ----------------------------

def test_storage_meldet_unverschluesselt_502(storage, privat_kontext):
    from fastapi import HTTPException
    from ai.clients import storage_client
    storage.encrypted_antwort = False
    with pytest.raises(HTTPException) as e:
        asyncio.run(storage_client.save_file_and_record(b"x", "a.png"))
    assert e.value.status_code == 502 and e.value.detail["error"] == "privat_ablage_unverschluesselt"


def test_storage_lehnt_ab_503(storage, privat_kontext):
    from fastapi import HTTPException
    from ai.clients import storage_client
    storage.status = 403
    with pytest.raises(HTTPException) as e:
        asyncio.run(storage_client.save_file_and_record(b"x", "a.png"))
    assert e.value.status_code == 503 and e.value.detail["error"] == "privat_ablage_abgelehnt"


def test_privat_ohne_inhaberin_legt_nichts_ab(storage):
    from fastapi import HTTPException
    from ai.clients import storage_client
    marke = aufruf.KONTEXT.set({"privat": _auftrag(inhaber=None, grund="unbekannt")})
    try:
        with pytest.raises(HTTPException) as e:
            asyncio.run(storage_client.save_file_and_record(b"x", "a.png"))
    finally:
        aufruf.KONTEXT.reset(marke)
    assert e.value.status_code == 503 and e.value.detail["error"] == "privat_ablage_ohne_inhaber"
    assert storage.uploads == []


def test_ohne_ki_ablage_schluessel_nichts_abgelegt(storage, privat_kontext, monkeypatch):
    from fastapi import HTTPException
    from ai.clients import storage_client
    monkeypatch.delenv("STORAGE_KI_ABLAGE_SCHLUESSEL")
    with pytest.raises(HTTPException) as e:
        asyncio.run(storage_client.save_file_and_record(b"x", "a.png"))
    assert e.value.status_code == 503 and e.value.detail["error"] == "privat_ablage_schluessel_fehlt"
    assert storage.uploads == []


def test_grant_nur_an_agent_der_inhaberin(storage):
    """storage-api prueft nicht, ob der Agent der Inhaberin gehoert; das tut api-ai."""
    from ai.clients import storage_client
    from ai.services.privat_auftrag import Auftrag
    marke = aufruf.KONTEXT.set({"privat": Auftrag(True, INHABERIN, "claim", "IhrAgent")})
    try:
        asyncio.run(storage_client.save_file_and_record(b"x", "a.png", grant_scope="cloud-session:IhrAgent"))
        asyncio.run(storage_client.save_file_and_record(b"x", "b.png", grant_scope="cloud-session:FremderAgent"))
    finally:
        aufruf.KONTEXT.reset(marke)
    assert storage.uploads[0]["data"].get("grant_scope") == "cloud-session:IhrAgent"
    assert "grant_scope" not in storage.uploads[1]["data"]


def test_offenes_konto_bleibt_wie_bisher(storage):
    """Gegenprobe: ohne privaten Auftrag aendert sich an der Ablage nichts."""
    from ai.clients import storage_client
    asyncio.run(storage_client.save_file_and_record(b"x", "a.png"))
    d, h = storage.uploads[0]["data"], storage.uploads[0]["headers"]
    assert "encrypted" not in d and "X-On-Behalf-Of" not in h
    assert d.get("owner_email")


# --- Dienst-JWT mit X-Auftrag-Mensch: fail-closed ------------------------------

@pytest.fixture
def auth_api(monkeypatch):
    """Attrappe der Auskunft GET /api/v1/auth/users/privat."""
    st = types.SimpleNamespace(status=404, privat=False, fragen=[])
    echt_get = httpx.AsyncClient.get

    async def get(self, url, *a, **kw):
        if "/api/v1/auth/users/privat" not in str(url):
            return await echt_get(self, url, *a, **kw)
        st.fragen.append(dict(kw.get("params") or {}))
        return httpx.Response(st.status, json={"privat": st.privat}, request=httpx.Request("GET", str(url)))

    async def token(*a, **kw):
        return "dienst-token"
    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    monkeypatch.setenv("API_AI_DIENST_TOKEN_URL", "https://auth.example/api/v1/oauth/token")
    monkeypatch.setattr("ai.services.tresor._dienst_token", token)
    try:
        from ai.services import privat_auftrag as pa
        pa.setzen_fuer_tests(None)  # frischer Zwischenspeicher
    except ImportError:
        pass
    _jwt(monkeypatch, {"tok-dienst": {"type": "service", "sub": "service:testdienst", "permissions": []}})
    _schalter(monkeypatch, "an")
    return st


def _schalter(monkeypatch, wert):
    """Schnappschuss der api-ai mit funktion.private_konten (Config, wie storage-api N1)."""
    import tempfile
    d = tempfile.mkdtemp()
    p = os.path.join(d, "schnappschuss-api-ai.json")
    with open(p, "w") as f:
        json.dump({"format": 1, "dienst": "api-ai", "werte": {"funktion.private_konten": wert}}, f)
    monkeypatch.setenv("AGENTOS_CONFIG_DATEI", p)


def test_dienst_jwt_unbekannter_mensch_gilt_als_privat_403(auth_api, monkeypatch, tmp_path):
    monkeypatch.setenv("AUFRUFER_LOG_DIR", str(tmp_path / "aufrufer"))
    auth_api.status = 404
    r = TestClient(main.app).post("/ai/audio/abschrift",
                                  headers={"Authorization": "Bearer tok-dienst", "X-Auftrag-Mensch": "wer@example.org"},
                                  json={})
    assert r.status_code == 403, r.text
    assert r.json()["detail"]["error"] == "privat_weg_nicht_verfuegbar"
    assert auth_api.fragen == [{"email": "wer@example.org"}]


def test_dienst_jwt_auth_api_weg_gilt_als_privat_403(auth_api, monkeypatch, tmp_path):
    monkeypatch.setenv("AUFRUFER_LOG_DIR", str(tmp_path / "aufrufer"))
    auth_api.status = 503
    r = TestClient(main.app).post("/ai/audio/abschrift",
                                  headers={"Authorization": "Bearer tok-dienst", "X-Auftrag-Mensch": "wer@example.org"},
                                  json={})
    assert r.status_code == 403, r.text


def test_dienst_jwt_offener_mensch_kommt_durch(auth_api, monkeypatch, tmp_path):
    """Gegenprobe: Auskunft „nicht privat“ -> der Weg prueft wie bisher den Rumpf (422)."""
    monkeypatch.setenv("AUFRUFER_LOG_DIR", str(tmp_path / "aufrufer"))
    auth_api.status, auth_api.privat = 200, False
    r = TestClient(main.app).post("/ai/audio/abschrift",
                                  headers={"Authorization": "Bearer tok-dienst", "X-Auftrag-Mensch": "wer@example.org"},
                                  json={})
    assert r.status_code == 422, r.text


def test_schalter_aus_keine_auskunft_kein_fail_closed(auth_api, monkeypatch, tmp_path):
    """Instanz ohne private Konten (funktion.private_konten=aus, alle Kundeninstanzen):
    keine Auskunft, keine 403/503 aus fail-closed (AuthAPI 2860b2f08993)."""
    monkeypatch.setenv("AUFRUFER_LOG_DIR", str(tmp_path / "aufrufer"))
    _schalter(monkeypatch, "aus")
    auth_api.status = 503
    r = TestClient(main.app).post("/ai/audio/abschrift",
                                  headers={"Authorization": "Bearer tok-dienst", "X-Auftrag-Mensch": "wer@example.org"},
                                  json={})
    assert r.status_code == 422, r.text
    assert auth_api.fragen == []


def test_schalter_aus_claim_privat_gilt_trotzdem(monkeypatch):
    from ai.services.privat_auftrag import Ermittler

    async def nie(art, wert):
        raise AssertionError("keine Auskunft bei Schalter aus")
    e = Ermittler(nie, schalter=lambda: False)
    a = asyncio.run(e.ermitteln({"type": "agent", "agent_name": "A", "owner_email": INHABERIN, "privat": True}, None))
    assert a.privat is True and a.inhaber == INHABERIN
    assert asyncio.run(e.ermitteln({"type": "user", "email": "x@example.org"}, None)).privat is False
    assert asyncio.run(e.ermitteln({"type": "service"}, "x@example.org")).privat is False


def test_schalter_fehlt_heisst_pruefen(monkeypatch, tmp_path):
    from ai.services import privat_auftrag as pa
    monkeypatch.setenv("AGENTOS_CONFIG_DATEI", str(tmp_path / "gibt-es-nicht.json"))
    assert pa.schalter_pruefen() is True


def test_ermittler_regeln():
    from ai.services.privat_auftrag import Ermittler, StatusUnbekannt

    antworten = {("email", "offen@example.org"): False, ("agent", "AlterAgent"): True}

    async def abfrage(art, wert):
        if (art, wert) in antworten:
            return antworten[(art, wert)]
        raise StatusUnbekannt("404")
    e = Ermittler(abfrage, schalter=lambda: True)
    lauf = lambda c, m=None: asyncio.run(e.ermitteln(c, m))
    assert lauf(None).privat is False                                          # kein Token
    assert lauf({"type": "service"}).privat is False                           # Dienst ohne Mensch
    assert lauf({"type": "service"}, "offen@example.org").privat is False
    a = lauf({"type": "service"}, "unbekannt@example.org")
    assert a.privat is True and a.inhaber == "unbekannt@example.org" and a.grund == "unbekannt"
    a = lauf({"type": "agent", "agent_name": "A", "owner_email": INHABERIN, "privat": True})
    assert a.privat and a.inhaber == INHABERIN and a.grund == "claim"
    assert lauf({"type": "agent", "agent_name": "AlterAgent", "owner_email": INHABERIN}).privat is True
    assert lauf({"type": "user", "email": "offen@example.org"}).privat is False  # alter Token, Auskunft
    assert lauf({"type": "user", "email": "x@example.org", "privat": False}).privat is False
    assert lauf({"type": "user"}).privat is True                                # nichts feststellbar


# --- Kein Klartext auf dem Rechner -------------------------------------------

@pytest.fixture
def jobs(monkeypatch, tmp_path):
    monkeypatch.setenv("NARRATE_JOBS_DIR", str(tmp_path / "jobs"))
    from ai.services import narrate_jobs as nj
    return nj


def test_auftragsdatei_ohne_ergebnis_und_wiederholung_410(jobs, privat_kontext):
    from fastapi import HTTPException
    nj = jobs
    assert nj.vorab("privat-auftrag-1", "chatgpt", {"prompt": GEHEIM}) is None
    nj.abschliessen("privat-auftrag-1", {"response": GEHEIM})
    roh = (nj.jobs_dir() / "privat-auftrag-1.json").read_text()
    assert GEHEIM not in roh and '"result"' not in roh
    with pytest.raises(HTTPException) as e:
        nj.vorab("privat-auftrag-1", "chatgpt", {"prompt": GEHEIM})
    assert e.value.status_code == 410 and e.value.detail["error"] == "privat_ohne_wiederholung"


def test_nebendatei_bei_privat_nicht_geschrieben(jobs, privat_kontext):
    jobs.nebendatei_schreiben("privat-auftrag-2", "alignment", {"characters": list(GEHEIM)})
    assert jobs.nebendatei_lesen("privat-auftrag-2", "alignment") is None


def test_journal_ohne_inhalt(privat_kontext, caplog):
    from ai.services import privat_journal
    h = logging.StreamHandler()
    logging.getLogger().addHandler(h)
    try:
        privat_journal.installieren()
        caplog.handler.addFilter(privat_journal.PrivatFilter())
        with caplog.at_level(logging.INFO):
            logging.getLogger("api-ai.test").info("Prompt: %s", GEHEIM)
            try:
                raise ValueError(GEHEIM)
            except ValueError:
                logging.getLogger("api-ai.test").exception("kaputt: %s", GEHEIM)
    finally:
        logging.getLogger().removeHandler(h)
    assert GEHEIM not in caplog.text
    assert "[privat]" in caplog.text


def test_devlog_ohne_feststellbares_konto_nicht_gespeichert(monkeypatch, tmp_path):
    from ai.routes import realtime_routes as rr
    _schalter(monkeypatch, "an")
    monkeypatch.setattr(rr, "DEVLOG_ROOT", str(tmp_path / "devlogs"))
    monkeypatch.setattr(rr, "_pruefe_devlog_einwilligung", lambda c: None)
    grant = types.SimpleNamespace(sub="u-1", tenant_id="t", profile_id="p")
    body = rr.DevlogUpsertRequest.model_validate({"voice_session_id": "vs-1", "transcript": [{"text": GEHEIM}]}) \
        if hasattr(rr.DevlogUpsertRequest, "model_validate") else None
    out = asyncio.run(rr.realtime_devlog_upsert(body, grant))
    assert out.get("gespeichert") is False
    assert not (tmp_path / "devlogs").exists() or not any((tmp_path / "devlogs").rglob("*.json"))


# --- aufraeumen() im Takt (ersetzt #4410) ------------------------------------

def test_aufraeumen_laesst_nur_steuerfelder(jobs):
    nj = jobs
    nj.jobs_dir().mkdir(parents=True)
    alt = time.time() - (nj.TTL_DAYS + 1) * 86400
    haupt = nj.jobs_dir() / "radio-1.json"
    haupt.write_text(json.dumps({"request_id": "radio-1", "kind": "vorschlaege", "state": "done",
                                 "payload_hash": "h", "result": {"t": GEHEIM}, "text": GEHEIM,
                                 "eintraege": [GEHEIM], "semantik": GEHEIM,
                                 "error": {"detail": GEHEIM}}))
    neben = nj.jobs_dir() / "radio-1.vorschlaege.semantik.json"
    neben.write_text(json.dumps({"semantik": GEHEIM}))
    wav = nj.jobs_dir() / "radio-1.fassung.wav"
    wav.write_bytes(b"RIFF")
    anders = nj.jobs_dir() / "radio-1.2.json"  # andere Kennung mit Punkt, jung: bleibt
    anders.write_text(json.dumps({"request_id": "radio-1.2", "state": "done", "result": {"x": 1}}))
    for p in (haupt, neben, wav):
        os.utime(p, (alt, alt))
    assert nj.aufraeumen() == 1
    roh = haupt.read_text()
    assert GEHEIM not in roh
    d = json.loads(roh)
    assert d["tombstone"] is True and d["request_id"] == "radio-1" and d["payload_hash"] == "h"
    assert not neben.exists() and not wav.exists()
    assert anders.exists()


def test_takt_laeuft_und_raeumt(jobs, monkeypatch, tmp_path):
    """Der Takt wird beim Start angestossen und fuehrt aufraeumen() aus."""
    from ai.services import aufraeum_takt as at
    monkeypatch.setenv("API_STATE_DIR", str(tmp_path / "staat"))
    monkeypatch.setenv("PRIVAT_AKTEN_DIR", str(tmp_path / "akten"))
    monkeypatch.setenv("CLI_HOME", str(tmp_path / "home"))
    vision = tmp_path / "staat" / "vision-alex"
    vision.mkdir(parents=True)
    alt_bild = vision / "alt.png"
    alt_bild.write_bytes(b"x")
    os.utime(alt_bild, (time.time() - 7200, time.time() - 7200))
    jung_bild = vision / "jung.png"
    jung_bild.write_bytes(b"x")
    nj = jobs
    nj.jobs_dir().mkdir(parents=True)
    p = nj.jobs_dir() / "alt-auftrag.json"
    p.write_text(json.dumps({"request_id": "alt-auftrag", "state": "done", "result": {"r": GEHEIM}}))
    os.utime(p, (time.time() - 40 * 86400,) * 2)

    async def kurz():
        aufgabe = asyncio.ensure_future(at.schleife(erster_lauf_s=0, takt_s=3600))
        for _ in range(100):
            await asyncio.sleep(0.02)
            if "tombstone" in p.read_text():
                break
        aufgabe.cancel()
    asyncio.run(kurz())
    assert GEHEIM not in p.read_text()
    assert not alt_bild.exists() and jung_bild.exists()


def test_takt_haelt_sperre(monkeypatch, tmp_path):
    import fcntl
    from ai.services import aufraeum_takt as at
    monkeypatch.setenv("API_STATE_DIR", str(tmp_path))
    with open(tmp_path / ".aufraeumen.lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert at.gesperrt_durchgang() is None


def test_start_stoesst_takt_an(monkeypatch):
    from ai.services import aufraeum_takt as at
    gestartet = []

    async def schleife(*a, **k):
        gestartet.append(True)
    monkeypatch.setattr(at, "schleife", schleife)
    monkeypatch.setenv("AUFRAEUMEN_TAKT", "an")
    with TestClient(main.app):
        pass
    assert gestartet == [True]
