"""#4135 (Plan 6567 A1.4 Teil 2): Urteile eines Kunden-Mandanten mit seinem eigenen Schluessel.

Conversation 17550: Der Schluessel kommt aus dem Dienstweg des aufrufenden Dienstes
(`X-Dienst: conversation`), ohne X-Dienst wird abgesagt statt geraten. Ein Budget je Mandant
(dieselben Zaehler wie /ai/verarbeitung). Schluessel, Zaehler und TypeSafe des Betreibers
bleiben unberuehrt. Am echten Aufrufpfad (REST), ohne Zugangsdaten.
"""
import asyncio
import json
import subprocess
from datetime import datetime

import httpx
import pytest
from fastapi.testclient import TestClient

import main
from ai.services import dienstweg
from ai.services import jev_service as js
from ai.services import jwt_pruefung
from ai.services import openai_text as ot
from ai.services import tresor
from ai.services import verarbeitung as v

FRAGE = {"state": "Kunde: Danke, passt so.",
         "questions": {"erledigt": {"type": "noul", "instructions": "Ist das Anliegen erledigt?"}}}


@pytest.fixture(autouse=True)
def umgebung(monkeypatch, tmp_path):
    def verboten(*a, **kw):
        raise AssertionError("CLI gestartet")

    async def verboten_async(*a, **kw):
        raise AssertionError("CLI gestartet")
    monkeypatch.setattr(subprocess, "Popen", verboten)
    monkeypatch.setattr(subprocess, "run", verboten)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", verboten_async)
    for n in ("API_ACCESS_KEY", v.BETREIBER_ENV, "JEV_DEFAULT_ENGINE", "MANDANT_WEGE",
              "API_AI_DIENST_CLIENT_ID", "API_AI_DIENST_SECRET", "API_AI_DIENST_TOKEN_URL", "TRESOR_URL"):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-kern-schluessel")
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-kern")
    monkeypatch.setenv("REALTIME_GRANT_SERVICE_KEY", "dienst")
    monkeypatch.setenv(v.MANDANTEN_DIR_ENV, str(tmp_path / "mandanten"))
    monkeypatch.setenv("KOSTENBUCH_DIR", str(tmp_path / "kb"))
    monkeypatch.setenv("AUFRUFER_LOG_DIR", str(tmp_path / "auf"))
    monkeypatch.setenv("VERBRAUCH_DIR", str(tmp_path / "verbrauch"))
    monkeypatch.setenv("DECISIONS_USAGE_DIR", str(tmp_path / "decisions"))
    monkeypatch.setenv("JEV_USAGE_DIR", str(tmp_path / "jev"))
    monkeypatch.setenv("MANDANT_WEGE_DIR", str(tmp_path / "mw"))
    tokens = {"Bearer lesser": {"sub": "service:conversation-api-lesser", "type": "service", "tenant": "lesser"},
              "Bearer lesser-agent": {"sub": "r_cubic", "type": "agent", "tenant": "lesser"},
              "Bearer ark": {"sub": "agent:AiApi", "type": "agent", "tenant": "arkturian"}}
    monkeypatch.setattr(jwt_pruefung, "claims_oder_none", lambda a: tokens.get(a))
    return tmp_path


@pytest.fixture
def welt(monkeypatch, umgebung):
    """Zugangsregister, Tresor und OpenAI Decisions nachgestellt; TypeSafe darf nie laufen."""
    dienstweg.leeren()
    w = {"weg": dienstweg.Weg(weg="api", anbieter="openai", modell="gpt-6-luna", zugang="z_1",
                              tresor_verweis="lesser-openai", quelle="mandant"),
         "register": [], "tresor": [], "upstream": [], "status": 200}

    async def aufloesen(mandant, dienst, mensch=None):
        w["register"].append((mandant, dienst, mensch))
        if isinstance(w["weg"], str):
            raise dienstweg.nicht_nutzbar(w["weg"], mandant, dienst)
        return w["weg"]
    monkeypatch.setattr(dienstweg, "aufloesen", aufloesen)

    async def tresor_lesen(verweis, mandant, zweck, aufrufer, anbieter):
        w["tresor"].append((verweis, mandant, zweck, anbieter))
        return "sk-kunde-lesser"
    monkeypatch.setattr(tresor, "lesen", tresor_lesen)

    class _A:
        headers = {}

        def __init__(self, status):
            self.status_code = status
            self.text = ""

        def json(self):
            if self.status_code != 200:
                return {"error": {"message": "Inhalt des Kunden: Danke, passt so."}}
            return {"model": "gpt-6-luna",
                    "answers": [{"name": "erledigt", "type": "predicate", "probability": 0.93}],
                    "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 0}}}

    async def post(self, url, json=None, headers=None, **kw):
        w["upstream"].append((url, (headers or {}).get("Authorization")))
        return _A(w["status"])
    monkeypatch.setattr(httpx.AsyncClient, "post", post)

    async def nie(*a, **kw):
        raise AssertionError("TypeSafe des Betreibers gerufen")
    monkeypatch.setattr(js, "aufrufen", nie)
    return w


def zuweisen(tmp_path, inhalt):
    d = tmp_path / "mandanten"
    d.mkdir(exist_ok=True)
    (d / "lesser.json").write_text(json.dumps(inhalt))


KUNDE = {"urteil": "openai", "deckel": {"tag_usd": 0.5, "monat_usd": 5.0}}


@pytest.fixture
def client():
    return TestClient(main.app, raise_server_exceptions=False)


def jev(client, token="Bearer lesser", dienst="conversation", body=None):
    h = {"Authorization": token}
    if dienst:
        h["X-Dienst"] = dienst
    return client.post("/ai/jev", json=body or FRAGE, headers=h)


def kb_zeilen(tmp_path):
    return [json.loads(z) for p in (tmp_path / "kb").glob("*.jsonl") for z in p.read_text().splitlines()]


def test_kunde_urteilt_mit_seinem_schluessel_und_seinem_budget(client, welt, umgebung):
    zuweisen(umgebung, KUNDE)
    r = jev(client)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["engine"] == "openai" and d["answers"]["erledigt"]["noul"] == 0.93
    assert d["konto"] == {"mandant": "lesser", "art": "schluessel_des_mandanten"}
    assert welt["register"] == [("lesser", "conversation", None)]
    assert welt["tresor"] == [("lesser-openai", "lesser", "urteil", "openai")]
    assert welt["upstream"] == [("https://api.openai.com/v1/decisions", "Bearer sk-kunde-lesser")]
    tag = datetime.now(ot.WIEN).date().isoformat()
    z = json.loads((umgebung / "verbrauch" / "mandanten" / "lesser" / f"openai_text_{tag}.json").read_text())
    assert z["usd"] > 0 and z["erfolg"] == 1                       # dasselbe Budget wie /ai/verarbeitung
    assert not list((umgebung / "decisions").glob("decisions_usage_*.json"))   # Zaehler des Betreibers
    k = [x for x in kb_zeilen(umgebung) if x["anbieter"] == "decisions_kunde"]
    assert len(k) == 1 and k[0]["art"] == "kunde_geld" and k[0]["tenant"] == "lesser"
    assert "sk-kunde" not in json.dumps(kb_zeilen(umgebung))


def test_ohne_x_dienst_absage_statt_raten(client, welt, umgebung):
    zuweisen(umgebung, KUNDE)
    r = jev(client, dienst=None)
    assert r.status_code == 422 and r.json()["detail"]["error"] == "urteil_dienst_fehlt"
    assert welt["register"] == welt["tresor"] == welt["upstream"] == []


def test_x_dienst_nur_mit_dienst_jwt(client, welt, umgebung):
    zuweisen(umgebung, KUNDE)
    r = jev(client, token="Bearer lesser-agent")
    assert r.status_code == 403 and r.json()["detail"]["error"] == "urteil_nur_fuer_dienste"
    assert welt["upstream"] == []


def test_unbekannter_dienst(client, welt, umgebung):
    zuweisen(umgebung, KUNDE)
    r = jev(client, dienst="bild")
    assert r.status_code == 422 and r.json()["detail"]["error"] == "dienst_ungueltig"
    assert welt["register"] == []


def test_pool_weg_nie_ueber_schluessel_des_betreibers(client, welt, umgebung):
    zuweisen(umgebung, KUNDE)
    welt["weg"] = dienstweg.Weg(weg="pool", anbieter=None, modell=None, zugang=None, tresor_verweis=None,
                                quelle="mandant", pool="alle")
    r = jev(client)
    assert r.status_code == 503 and r.json()["detail"]["error"] == "urteil_pool_ohne_schluessel"
    assert welt["upstream"] == []


def test_gesperrter_dienstweg_mit_grund(client, welt, umgebung):
    zuweisen(umgebung, KUNDE)
    welt["weg"] = "ohne_schluessel"
    r = jev(client)
    assert r.status_code == 403 and r.json()["detail"]["grund"] == "ohne_schluessel"
    assert welt["upstream"] == []


def test_tagesdeckel_gilt_gemeinsam_mit_der_verarbeitung(client, welt, umgebung):
    zuweisen(umgebung, KUNDE)
    d = umgebung / "verbrauch" / "mandanten" / "lesser"
    d.mkdir(parents=True)
    tag = datetime.now(ot.WIEN).date().isoformat()
    (d / f"openai_text_{tag}.json").write_text(json.dumps({"usd": 0.5, "anfragen": 3}))   # von /ai/verarbeitung
    r = jev(client)
    assert r.status_code == 429 and r.json()["detail"]["grund"] == "tagesgrenze"
    assert welt["upstream"] == []


def test_monatsdeckel(client, welt, umgebung):
    zuweisen(umgebung, KUNDE)
    d = umgebung / "verbrauch" / "mandanten" / "lesser"
    d.mkdir(parents=True)
    monat = datetime.now(ot.WIEN).strftime("%Y-%m")
    (d / f"openai_text_{monat}-01.json").write_text(json.dumps({"usd": 5.0}))
    r = jev(client)
    assert r.status_code == 429 and welt["upstream"] == []


def test_upstream_fehler_storniert_und_verraet_keinen_inhalt(client, welt, umgebung):
    zuweisen(umgebung, KUNDE)
    welt["status"] = 400
    r = jev(client)
    assert r.status_code == 400 and r.json()["detail"]["error"] == "decisions_upstream_error"
    assert "Danke" not in r.text
    tag = datetime.now(ot.WIEN).date().isoformat()
    z = json.loads((umgebung / "verbrauch" / "mandanten" / "lesser" / f"openai_text_{tag}.json").read_text())
    assert z["usd"] == 0 and z["anfragen"] == 0 and z["fehler"] == 1


def test_decisions_route_ebenso(client, welt, umgebung):
    zuweisen(umgebung, KUNDE)
    r = client.post("/ai/decisions", headers={"Authorization": "Bearer lesser", "X-Dienst": "conversation"},
                    json={"input": "x", "questions": [{"name": "a", "type": "predicate", "instructions": "ja?"}]})
    assert r.status_code == 200, r.text
    assert r.json()["konto"]["mandant"] == "lesser"
    assert welt["upstream"] == [("https://api.openai.com/v1/decisions", "Bearer sk-kunde-lesser")]


@pytest.mark.parametrize("inhalt,fehler", [
    (None, "urteil_nicht_zugewiesen"),
    ({"urteil": "keine", "deckel": {"tag_usd": 0.5, "monat_usd": 5.0}}, "urteil_keine"),
])
def test_bisherige_sperren_bleiben(client, welt, umgebung, inhalt, fehler):
    if inhalt is not None:
        zuweisen(umgebung, inhalt)
    r = jev(client)
    assert r.status_code == 503 and r.json()["detail"]["error"] == fehler
    assert welt["register"] == welt["upstream"] == []


def test_urteil_stand_zeigt_den_weg_des_mandanten(client, welt, umgebung):
    zuweisen(umgebung, KUNDE)
    r = client.get("/ai/urteil/stand?mandant=lesser", headers={"X-API-KEY": "dienst"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["zugelassen"] is True and d["engine"] == "openai" and d["konto"] == "schluessel_des_mandanten"
    assert welt["upstream"] == [] and welt["tresor"] == []
