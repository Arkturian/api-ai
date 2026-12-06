"""#5190: Zielgruppe fuer Dienst-JWTs.

AuthAPI (Kommentar 19566): `client_credentials` mit `audience=service:api-ai` gibt ein
Token mit `aud=service:api-ai` und nur den `ai:`-Rechten. Die api-ai nimmt es an, weist
jede andere `aud` ab und nimmt ein Dienst-JWT ohne `aud` nur bis zum Ende der
Uebergangszeit (DIENST_JWT_OHNE_AUD_BIS) an. Geprueft am REST-Pfad /ai/chatgpt
(Recht `ai:chatgpt`) und an /ai/jev (Etikett im Aufruferprotokoll).
"""
import json
from datetime import datetime, timezone

import pytest

from ai.services import jwt_pruefung as jp
from tests.test_3958_dienst_jwt import _kopf, _token, chatgpt, client, netz  # noqa: F401

CLOUD = "service:cloud-api"


def _ziel(**extra):
    return _token(sub=CLOUD, permissions=["ai:chatgpt", "ai:text"], aud="service:api-ai", **extra)


def _ohne(**extra):
    return _token(sub=CLOUD, permissions=["ai:chatgpt", "ai:text"], **extra)


@pytest.fixture
def uebergang_offen(monkeypatch):
    monkeypatch.delenv("DIENST_JWT_OHNE_AUD_BIS", raising=False)
    monkeypatch.setattr(jp, "_jetzt", lambda: datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc), raising=False)


@pytest.fixture
def uebergang_vorbei(monkeypatch):
    monkeypatch.delenv("DIENST_JWT_OHNE_AUD_BIS", raising=False)
    monkeypatch.setattr(jp, "_jetzt", lambda: datetime(2027, 3, 1, 0, 0, tzinfo=timezone.utc), raising=False)


# --- Token mit Zielgruppe der api-ai ---------------------------------------------

def test_aud_api_ai_gilt_an_der_api_ai(client, chatgpt, uebergang_offen):
    r = client.post("/ai/chatgpt", headers=_kopf(_ziel()), json={"prompt": "hi"})
    assert r.status_code == 200, r.text
    assert len(chatgpt) == 1


def test_aud_api_ai_gilt_auch_nach_der_uebergangszeit(client, chatgpt, uebergang_vorbei):
    r = client.post("/ai/chatgpt", headers=_kopf(_ziel()), json={"prompt": "hi"})
    assert r.status_code == 200, r.text


def test_aud_api_ai_ohne_recht_der_route_bleibt_403(client, chatgpt, uebergang_offen):
    t = _token(sub=CLOUD, permissions=["ai:text"], aud="service:api-ai")
    r = client.post("/ai/chatgpt", headers=_kopf(t), json={"prompt": "hi"})
    assert r.status_code == 403 and r.json()["detail"]["error"] == "dienst_recht_fehlt"
    assert chatgpt == []


# --- fremde Zielgruppe -------------------------------------------------------------

@pytest.mark.parametrize("aud", ["service:project-api", "api-ai", "ai-api", ["service:storage-api"]])
def test_fremde_aud_wird_abgewiesen(client, chatgpt, uebergang_offen, aud):
    t = _token(sub=CLOUD, permissions=["ai:chatgpt"], aud=aud)
    r = client.post("/ai/chatgpt", headers=_kopf(t), json={"prompt": "hi"})
    assert r.status_code == 401, r.text
    assert r.json()["detail"]["reason"] == "aud_mismatch"
    assert chatgpt == []


def test_agenten_jwt_mit_aud_api_ai_bleibt_abgewiesen(client, uebergang_offen):
    """Die Zielgruppe gilt nur fuer Dienst-JWTs; ein Agenten-Token mit aud bleibt 401."""
    from fastapi import HTTPException
    t = _token(typ="agent", sub="agent:Cloud", permissions=[], aud="service:api-ai")
    with pytest.raises(HTTPException) as e:
        jp.pruefen(f"Bearer {t}")
    assert e.value.status_code == 401 and e.value.detail["reason"] == "aud_mismatch"


# --- ohne Zielgruppe: Uebergangszeit ---------------------------------------------

def test_ohne_aud_in_der_uebergangszeit_unveraendert(client, chatgpt, uebergang_offen):
    r = client.post("/ai/chatgpt", headers=_kopf(_ohne()), json={"prompt": "hi"})
    assert r.status_code == 200, r.text


def test_ohne_aud_nach_der_uebergangszeit_401(client, chatgpt, uebergang_vorbei):
    r = client.post("/ai/chatgpt", headers=_kopf(_ohne()), json={"prompt": "hi"})
    assert r.status_code == 401, r.text
    assert r.json()["detail"]["reason"] == "aud_fehlt"
    assert chatgpt == []


def test_ende_aus_der_umgebung(client, chatgpt, monkeypatch):
    monkeypatch.setenv("DIENST_JWT_OHNE_AUD_BIS", "2026-12-01T00:00:00Z")
    monkeypatch.setattr(jp, "_jetzt", lambda: datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc), raising=False)
    r = client.post("/ai/chatgpt", headers=_kopf(_ohne()), json={"prompt": "hi"})
    assert r.status_code == 401 and r.json()["detail"]["reason"] == "aud_fehlt"


def test_kaputtes_ende_gilt_als_vorgabe_nie_unbegrenzt(monkeypatch):
    monkeypatch.setenv("DIENST_JWT_OHNE_AUD_BIS", "bald")
    assert jp.ohne_aud_ende() == datetime(2027, 3, 1, tzinfo=timezone.utc)


def test_agenten_jwt_ohne_aud_nach_der_uebergangszeit_unberuehrt(client, uebergang_vorbei, monkeypatch):
    """Die Uebergangszeit betrifft nur type=service, nicht Agenten (MCP-Gateway, Bots)."""
    t = _token(typ="agent", sub="agent:Cloud", permissions=[])
    claims = jp.pruefen(f"Bearer {t}")
    assert claims["sub"] == "agent:Cloud"


# --- Messung vor dem Ende: Aufruferprotokoll -------------------------------------

def test_aufruferprotokoll_nennt_die_zielgruppe(client, chatgpt, uebergang_offen, monkeypatch, tmp_path):
    monkeypatch.setenv("AUFRUFER_LOG_DIR", str(tmp_path / "aufrufer"))
    client.post("/ai/chatgpt", headers=_kopf(_ziel()), json={"prompt": "hi"})
    client.post("/ai/chatgpt", headers=_kopf(_ohne()), json={"prompt": "hi"})
    zeilen = [json.loads(z) for d in (tmp_path / "aufrufer").glob("*.jsonl") for z in d.read_text().splitlines()]
    assert [(z["caller"], z.get("aud")) for z in zeilen] == [(CLOUD, "service:api-ai"), (CLOUD, "ohne")]
