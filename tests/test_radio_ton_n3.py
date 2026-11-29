"""Projekt 32, Paket N3: Tonanalyse (Brouhaha, DNSMOS) in api-ai, steuerbar je Installation.

Ziel: TON_MODUS aus → 503; bei_bedarf lädt fehlende Gewichte aus fester Quelle und prüft
SHA-256 (falsche Prüfsumme: nichts abgelegt, 503); geladen ohne Gewichte → 503; Lauf
gibt nur Werte und ms zurück. Gegenfälle: unbekannter Ton, Fassung einer anderen Abschrift."""
import asyncio
import hashlib
import json
import time

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from ai.routes import abschrift_routes as ar


def test_ton_modus_vorgabe_und_unbekannt(monkeypatch):
    monkeypatch.delenv("TON_MODUS", raising=False)
    assert ar.ton_modus() == "bei_bedarf"
    monkeypatch.setenv("TON_MODUS", "Geladen")
    assert ar.ton_modus() == "geladen"
    monkeypatch.setenv("TON_MODUS", "immer")
    assert ar.ton_modus() == "aus"                       # Unbekanntes schaltet ab, nicht an


def _schnappschuss(pfad, werte, dienst="api-ai", fmt=1):
    pfad.write_text(json.dumps({"format": fmt, "dienst": dienst, "werte": werte}), encoding="utf-8")


def test_ton_modus_aus_config_schnappschuss(monkeypatch, tmp_path):
    """#4270/#4291: ton.modus aus dem Schnappschuss geht vor TON_MODUS; ohne Eintrag,
    ohne Datei oder mit kaputter Datei gilt der bisherige Weg."""
    import os
    from ai.services import config_schnappschuss as cs
    p = tmp_path / "schnappschuss-api-ai.json"
    monkeypatch.setenv("AGENTOS_CONFIG_DATEI", str(p))
    monkeypatch.setenv("TON_MODUS", "geladen")
    assert ar.ton_modus() == "geladen"                   # keine Datei: Umgebung
    _schnappschuss(p, {"jev.default_engine": "x"})
    assert ar.ton_modus() == "geladen"                   # Datei ohne Eintrag: Umgebung
    _schnappschuss(p, {"ton.modus": "aus"})
    os.utime(p, ns=(1, 1_000_000_001))
    assert ar.ton_modus() == "aus"                       # Eintrag geht vor
    assert cs.herkunft("ton.modus") == "config"
    p.write_text("{kaputt", encoding="utf-8")
    os.utime(p, ns=(1, 2_000_000_002))
    assert ar.ton_modus() == "aus"                       # kaputt: letzter guter Stand bleibt
    _schnappschuss(p, {"ton.modus": "bei_bedarf"}, dienst="cloud-api")
    os.utime(p, ns=(1, 3_000_000_003))
    assert ar.ton_modus() == "aus"                       # fremder Dienst wird verworfen
    p.unlink()
    assert ar.ton_modus() == "geladen"                   # Datei weg: wieder Umgebung
    monkeypatch.delenv("TON_MODUS")
    assert ar.ton_modus() == "bei_bedarf"


class _Antwort:
    def __init__(self, daten, status=200):
        self.daten, self.status_code = daten, status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def aiter_bytes(self, n):
        yield self.daten


class _Client:
    def __init__(self, inhalte):
        self.inhalte = inhalte

    def __init_subclass__(cls):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def stream(self, methode, url):
        return _Antwort(self.inhalte[url])


def _quellen(monkeypatch, tmp_path, inhalte_falsch=False):
    a, b = b"brouhaha-gewichte", b"dnsmos-gewichte"
    monkeypatch.setattr(ar, "TON_GEWICHTE", {
        "brouhaha/best.ckpt": ("https://q/b", hashlib.sha256(a).hexdigest()),
        "dnsmos/sig_bak_ovr.onnx": ("https://q/d", hashlib.sha256(b).hexdigest())})
    inhalte = {"https://q/b": a, "https://q/d": b"falsch" if inhalte_falsch else b}
    import httpx
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: _Client(inhalte))
    monkeypatch.setenv("TON_MODELLE", str(tmp_path / "modelle"))


def test_bei_bedarf_laedt_und_prueft(monkeypatch, tmp_path):
    _quellen(monkeypatch, tmp_path)
    monkeypatch.setenv("TON_MODUS", "bei_bedarf")
    asyncio.run(ar._ton_gewichte_sichern())
    assert (tmp_path / "modelle" / "brouhaha" / "best.ckpt").read_bytes() == b"brouhaha-gewichte"
    assert ar._ton_fehlend() == []


def test_falsche_pruefsumme_legt_nichts_ab(monkeypatch, tmp_path):
    _quellen(monkeypatch, tmp_path, inhalte_falsch=True)
    monkeypatch.setenv("TON_MODUS", "bei_bedarf")
    with pytest.raises(HTTPException) as e:
        asyncio.run(ar._ton_gewichte_sichern())
    assert e.value.status_code == 503 and e.value.detail["error"] == "ton_modell_pruefsumme"
    assert not (tmp_path / "modelle" / "dnsmos" / "sig_bak_ovr.onnx").exists()
    assert not list((tmp_path / "modelle" / "dnsmos").glob("*.teil"))


def test_geladen_laedt_nie_nach(monkeypatch, tmp_path):
    _quellen(monkeypatch, tmp_path)
    monkeypatch.setenv("TON_MODUS", "geladen")
    with pytest.raises(HTTPException) as e:
        asyncio.run(ar._ton_gewichte_sichern())
    assert e.value.detail["error"] == "ton_modelle_fehlen" and len(e.value.detail["fehlend"]) == 2


# ── Route ────────────────────────────────────────────────────────────────────

ABSCHRIFT = {"quelle": {"storage_id": 5, "sha256": "c" * 64, "samples": 1000, "sample_rate": 1000, "dauer_s": 1.0},
             "abschrift_fp": "sha256:" + "a" * 64, "abschrift_storage_id": 99, "woerter": [], "unsicher": []}


@pytest.fixture
def client(tmp_path, monkeypatch):
    from ai.services import narrate_jobs as nj
    monkeypatch.setenv("NARRATE_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(ar, "_aufrufer", lambda *a, **k: "test")
    monkeypatch.setattr(ar, "TON_PYTHON", "/bin/true")
    monkeypatch.delenv("TON_MODUS", raising=False)
    nj.reservieren("rs-abschrift-n3", "h", kind=ar.KIND)
    nj.abschliessen("rs-abschrift-n3", ABSCHRIFT)
    nj.reservieren("rs-fassung-n3", "h", kind=ar.KIND_F)
    nj.abschliessen("rs-fassung-n3", {"abschrift_storage_id": 99})
    ar._fassung_pfad("rs-fassung-n3").write_bytes(b"RIFF")
    nj.reservieren("rs-fassung-fremd", "h", kind=ar.KIND_F)
    nj.abschliessen("rs-fassung-fremd", {"abschrift_storage_id": 98})
    ar._fassung_pfad("rs-fassung-fremd").write_bytes(b"RIFF")

    async def gewichte():
        return None
    monkeypatch.setattr(ar, "_ton_gewichte_sichern", gewichte)
    gesehen = {}

    class Proc:
        returncode = 0

        async def communicate(self):
            return (b"Model was trained with pyannote.audio 0.0.1\n" +
                    json.dumps({"dauer_ms": 1000, "abschnitte": [{"von_ms": 0, "bis_ms": 1000, "pegel_db": -20.0,
                                                                  "sprachanteil": 1.0, "snr_db": 30.0, "c50_db": 50.0,
                                                                  "dnsmos": {"sig": 3.0, "bak": 3.0, "ovrl": 3.0}}],
                                "sprache": [[0, 1000]]}).encode(), b"")

        def kill(self):
            pass

    async def exec_(*args, **kw):
        gesehen["args"] = args
        return Proc()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", exec_)
    a = FastAPI()
    a.include_router(ar.router, prefix="/ai")
    with TestClient(a) as c:
        yield c, gesehen


def _rumpf(rid, **kw):
    d = {"request_id": rid, "abschrift_storage_id": 99, "abschrift_fp": "sha256:" + "a" * 64, "ton": "rs-fassung-n3"}
    d.update(kw)
    return d


def test_ton_lauf_auf_fassung(client):
    c, gesehen = client
    r = c.post("/ai/audio/ton", json=_rumpf("rs-ton-01"))
    assert r.status_code == 202, r.text
    for _ in range(100):
        d = c.get("/ai/audio/ton/rs-ton-01").json()
        if d["status"] != "laeuft":
            break
        time.sleep(0.05)
    assert d["status"] == "fertig", d
    e = d["ergebnis"]
    assert e["abschnitte"][0]["dnsmos"]["ovrl"] == 3.0 and e["ton"] == "rs-fassung-n3"
    assert str(gesehen["args"][-5]).endswith("rs-fassung-n3.fassung.wav")


@pytest.mark.parametrize("aenderung,status,code", [
    ({"ton": None}, 422, "ton_fehlt"),
    ({"ton": "rs-gibtsnicht"}, 422, "ton_unbekannt"),
    ({"ton": "rs-fassung-fremd"}, 422, "fassung_andere_abschrift"),
    ({"abschrift_fp": "sha256:" + "b" * 64}, 422, "abschrift_veraltet"),
])
def test_ton_bindungsfehler(client, aenderung, status, code):
    c, _ = client
    r = c.post("/ai/audio/ton", json=_rumpf("rs-ton-02", **aenderung))
    assert r.status_code == status and r.json()["detail"]["error"] == code, r.text


def test_ton_aus_503(client, monkeypatch):
    c, _ = client
    monkeypatch.setenv("TON_MODUS", "aus")
    r = c.post("/ai/audio/ton", json=_rumpf("rs-ton-03"))
    assert r.status_code == 503 and r.json()["detail"]["error"] == "ton_aus"


def test_recht_fuer_ton():
    from ai.services import dienst_jwt as dj
    assert dj.recht_fuer("POST", "/ai/audio/ton") == "ai:transcribe"


def test_ton_aus_per_config_gibt_503(client, monkeypatch, tmp_path):
    c, _ = client
    p = tmp_path / "s.json"
    monkeypatch.setenv("AGENTOS_CONFIG_DATEI", str(p))
    monkeypatch.setenv("TON_MODUS", "bei_bedarf")
    _schnappschuss(p, {"ton.modus": "aus"})
    r = c.post("/ai/audio/ton", json=_rumpf("rs-ton-04"))
    assert r.status_code == 503, r.text
    assert r.json()["detail"] == {"error": "ton_aus", "hinweis": "ton.modus dieser Installation ist aus",
                                  "quelle": "config"}
