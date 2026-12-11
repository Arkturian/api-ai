"""#6129: OpenAI-kompatibler Durchreicher zu SubQ fuer codex-Agenten.

Am echten REST-Pfad; ersetzt sind nur der Transport zu SubQ und die JWT-Pruefung.
"""
import json
import re

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai.routes import subq_routes
from ai.services import bild_verbrauch as bv
from ai.services import subq_text as sq

SCHLUESSEL = "subq-test-schluessel-nie-ausgeben"
GUT = {"Authorization": "Bearer gut", "X-Confirm-Api-Billing": "true"}

CHAT_JSON = {"id": "c1", "object": "chat.completion", "model": "subq-savant-1.4",
             "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hallo"},
                          "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 1000, "completion_tokens": 2000, "total_tokens": 3000}}


def _sse(*objekte, done=True) -> bytes:
    teile = [b"data: " + json.dumps(o).encode() + b"\n\n" for o in objekte]
    if done:
        teile.append(b"data: [DONE]\n\n")
    return b"".join(teile)


CHAT_STROM = _sse(
    {"id": "c1", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hal"}}]},
    {"id": "c1", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "t1", "type": "function",
                                                                   "function": {"name": "f", "arguments": "{}"}}]}}]},
    {"id": "c1", "choices": [], "usage": {"prompt_tokens": 400, "completion_tokens": 600, "total_tokens": 1000}})

RESP_STROM = _sse(
    {"type": "response.output_text.delta", "delta": "Hal"},
    {"type": "response.completed", "response": {"id": "r1", "usage": {"input_tokens": 500, "output_tokens": 700}}},
    done=False)


class SubQ:
    def __init__(self):
        self.anfragen = []
        self.antwort = httpx.Response(200, json=CHAT_JSON)

    def handler(self, req: httpx.Request):
        assert req.headers["authorization"] == f"Bearer {SCHLUESSEL}"
        self.anfragen.append((str(req.url), json.loads(req.content)))
        return self.antwort


@pytest.fixture
def subq(monkeypatch, tmp_path):
    s = SubQ()
    monkeypatch.setenv("SUBQ_API_KEY", SCHLUESSEL)
    monkeypatch.delenv("SUBQ_MONTHLY_BUDGET_EUR", raising=False)
    monkeypatch.delenv("SUBQ_BASE_URL", raising=False)
    monkeypatch.setenv("VERBRAUCH_DIR", str(tmp_path / "verbrauch"))
    monkeypatch.setenv("KOSTENBUCH_DIR", str(tmp_path / "kostenbuch"))
    monkeypatch.setattr(sq, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(s.handler)))
    monkeypatch.setattr(bv, "_claims_geprueft", lambda a: {
        "Bearer gut": {"type": "agent", "sub": "agent:Tester", "permissions": ["ai:subq"]},
        "Bearer ohne": {"type": "agent", "sub": "agent:Ohne", "permissions": ["ai:text"]},
        "Bearer mensch": {"type": "user", "sub": "u-1", "email": "gast@example.org"},
        "Bearer dienst": {"type": "service", "sub": "service:x", "aud": "service:api-ai"},
    }.get(a))
    s.tmp = tmp_path
    return s


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(subq_routes.router, prefix="/ai")
    return TestClient(app)


def _stand():
    return sq.stand()


def _buch(tmp):
    zeilen = []
    for p in (tmp / "kostenbuch").glob("*.jsonl"):
        zeilen += [json.loads(z) for z in p.read_text().splitlines() if z.strip()]
    return [z for z in zeilen if z.get("anbieter") == "subq"]


def test_ohne_anmeldung_401_openai_form(subq, client):
    r = client.post("/ai/subq/v1/chat/completions", headers={"X-Confirm-Api-Billing": "true"},
                    json={"messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 401 and r.json()["error"]["type"] == "authentication_error"
    assert subq.anfragen == []


def test_ohne_freigabe_403(subq, client):
    r = client.post("/ai/subq/v1/chat/completions", headers={"Authorization": "Bearer gut"},
                    json={"messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 403 and r.json()["error"]["code"] == "api_billing_confirmation_required"
    assert subq.anfragen == []


def test_chat_ohne_strom_unveraendert_und_gebucht(subq, client):
    r = client.post("/ai/subq/v1/chat/completions", headers=GUT,
                    json={"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function",
                          "function": {"name": "f", "parameters": {"type": "object"}}}]})
    assert r.status_code == 200 and r.json() == CHAT_JSON
    url, rumpf = subq.anfragen[0]
    assert url == "https://api.subq.ai/v1/chat/completions"
    assert rumpf["model"] == "subq-savant-1.4" and rumpf["max_tokens"] == 16000 and rumpf["tools"]
    assert _stand()["monat_usd"] == pytest.approx((1000 * 0.10 + 2000 * 0.50) / 1e6, abs=1e-6)
    b = _buch(subq.tmp)
    assert len(b) == 1 and b[0]["aufrufer"] == "Tester" and b[0]["tokens_aus"] == 2000


def test_chat_strom_durchgereicht_mit_nutzung(subq, client):
    subq.antwort = httpx.Response(200, content=CHAT_STROM, headers={"content-type": "text/event-stream"})
    with client.stream("POST", "/ai/subq/v1/chat/completions", headers=GUT,
                       json={"stream": True, "max_completion_tokens": 500,
                             "messages": [{"role": "user", "content": "x"}]}) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        roh = b"".join(r.iter_raw())
    assert roh == CHAT_STROM
    rumpf = subq.anfragen[0][1]
    assert rumpf["stream_options"] == {"include_usage": True}
    assert rumpf["max_tokens"] == 500 and "max_completion_tokens" not in rumpf
    assert _stand()["monat_usd"] == pytest.approx((400 * 0.10 + 600 * 0.50) / 1e6, abs=1e-6)
    assert _stand()["monat_erfolg"] == 1


def test_responses_strom_nutzung_aus_completed(subq, client):
    subq.antwort = httpx.Response(200, content=RESP_STROM, headers={"content-type": "text/event-stream"})
    with client.stream("POST", "/ai/subq/v1/responses", headers=GUT,
                       json={"stream": True, "input": "x"}) as r:
        roh = b"".join(r.iter_raw())
    assert roh == RESP_STROM
    url, rumpf = subq.anfragen[0]
    assert url == "https://api.subq.ai/v1/responses" and rumpf["max_output_tokens"] == 16000
    assert "stream_options" not in rumpf
    assert _stand()["monat_usd"] == pytest.approx((500 * 0.10 + 700 * 0.50) / 1e6, abs=1e-6)


def test_strom_ohne_nutzung_behaelt_hoechstbetrag(subq, client):
    subq.antwort = httpx.Response(200, content=_sse({"id": "c1", "choices": []}),
                                  headers={"content-type": "text/event-stream"})
    with client.stream("POST", "/ai/subq/v1/chat/completions", headers=GUT,
                       json={"stream": True, "max_tokens": 100, "messages": [{"role": "user", "content": "x"}]}) as r:
        b"".join(r.iter_raw())
    s = _stand()
    assert s["monat_usd"] > 0 and s["monat_fehler"] == 1


@pytest.mark.parametrize("rumpf,code", [
    ({"model": "gpt-6", "messages": []}, "model_not_allowed"),
    ({"temperature": 0.2, "messages": []}, "temperature_fixed"),
    ({"max_tokens": 64001, "messages": []}, "max_tokens_too_large"),
    ({"max_tokens": True, "messages": []}, "invalid_max_tokens"),
])
def test_ungueltig_422_ohne_aufruf(subq, client, rumpf, code):
    r = client.post("/ai/subq/v1/chat/completions", headers=GUT, json=rumpf)
    assert r.status_code == 422 and r.json()["error"]["code"] == code
    assert subq.anfragen == []


@pytest.mark.parametrize("status,code,erwartet", [
    (402, "insufficient_credits", 429), (429, "rate_limit_exceeded", 429),
    (401, "invalid_api_key", 502), (400, "context_length_exceeded", 400)])
def test_abgelehnt_storniert_ohne_anbietertext(subq, client, status, code, erwartet):
    subq.antwort = httpx.Response(status, json={"error": {"message": f"geheim {SCHLUESSEL}", "code": code}})
    r = client.post("/ai/subq/v1/chat/completions", headers=GUT, json={"messages": []})
    assert r.status_code == erwartet and "geheim" not in r.text and SCHLUESSEL not in r.text
    s = _stand()
    assert s["monat_usd"] == 0 and s["monat_anfragen"] == 0


def test_deckel_429_vor_dem_aufruf(subq, client, monkeypatch):
    monkeypatch.setenv("SUBQ_MONTHLY_BUDGET_EUR", "0.0001")
    r = client.post("/ai/subq/v1/chat/completions", headers=GUT, json={"messages": []})
    assert r.status_code == 429 and "error" in r.json()
    assert subq.anfragen == []


def test_ohne_schluessel_403(subq, client, monkeypatch):
    monkeypatch.delenv("SUBQ_API_KEY")
    r = client.post("/ai/subq/v1/chat/completions", headers=GUT, json={"messages": []})
    assert r.status_code == 403 and r.json()["error"]["code"] == "provider_not_configured"


def test_models(subq, client):
    assert client.get("/ai/subq/v1/models").status_code == 401
    m = client.get("/ai/subq/v1/models", headers=GUT).json()["data"][0]
    assert m["id"] == "subq-savant-1.4" and m["context_window"] == 4_000_000 and m["max_output_tokens"] == 64000


@pytest.mark.parametrize("bearer,code", [("Bearer mensch", "agent_jwt_required"),
                                         ("Bearer dienst", "agent_jwt_required"),
                                         ("Bearer ohne", "permission_missing")])
def test_nur_agent_mit_recht(subq, client, bearer, code):
    """Cloud-Security 8b068356 (M2) und Cloud-worker ac3cf0eb: nur Agenten-JWT mit ai:subq."""
    r = client.post("/ai/subq/v1/responses", headers={"Authorization": bearer, "X-Confirm-Api-Billing": "true"},
                    json={"input": "x"})
    assert r.status_code == 403 and r.json()["error"]["code"] == code and subq.anfragen == []


def test_jwt_entscheidet_auch_mit_schluessel(subq, client, monkeypatch):
    """Das MCP schickt JWT und Schluessel: ein Agent ohne Recht kommt nicht ueber den Schluessel durch."""
    monkeypatch.setenv("API_ACCESS_KEY", "instanz-k")
    r = client.post("/ai/subq/v1/responses", headers={"Authorization": "Bearer ohne", "X-API-KEY": "instanz-k",
                                                       "X-Confirm-Api-Billing": "true"}, json={"input": "x"})
    assert r.status_code == 403 and subq.anfragen == []


def test_instanzschluessel_geht(subq, client, monkeypatch):
    monkeypatch.setenv("API_ACCESS_KEY", "instanz-k")
    r = client.post("/ai/subq/v1/chat/completions", headers={"X-API-KEY": "instanz-k", "X-Confirm-Api-Billing": "true"},
                    json={"messages": []})
    assert r.status_code == 200
    assert _buch(subq.tmp)[0]["aufrufer"] == "instanz"


def test_ungueltiges_jwt_kein_rueckfall_auf_schluessel(subq, client, monkeypatch):
    """Cloud-Security 2006fd91: abgelaufenes JWT plus gueltiger Schluessel bleibt 401."""
    monkeypatch.setenv("API_ACCESS_KEY", "instanz-k")
    r = client.post("/ai/subq/v1/responses", headers={"Authorization": "Bearer abgelaufen", "X-API-KEY": "instanz-k",
                                                       "X-Confirm-Api-Billing": "true"}, json={"input": "x"})
    assert r.status_code == 401 and subq.anfragen == []


# --- Namensraeume (codex 0.177 schickt MCP-Werkzeuge als type=namespace; Cloud-worker d27cbe61, #5981/27271) ---

LANG_NS = "mcp__" + "sehr_langer_server_name_" * 3
NS_TOOLS = [
    {"type": "function", "name": "exec_command", "parameters": {"type": "object"}},
    {"type": "namespace", "name": "mcp__cloud", "description": "Server cloud",
     "tools": [{"type": "function", "name": "send_message", "description": "IACP senden",
                "parameters": {"type": "object", "properties": {"to_session": {"type": "string"}}}},
               {"type": "function", "name": "inbox", "parameters": {"type": "object"}}]},
    {"type": "namespace", "name": LANG_NS, "tools": [{"type": "function", "name": "werkzeug.mit.punkt",
                                                     "parameters": {"type": "object"}}]},
]
NS_INPUT = [
    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "x"}]},
    {"type": "function_call", "call_id": "c0", "namespace": "mcp__cloud", "name": "inbox", "arguments": "{}"},
    {"type": "function_call_output", "call_id": "c0", "output": "leer"},
]
AUFRUF_FLACH = {"type": "function_call", "id": "fc1", "call_id": "c1", "name": "mcp__cloud__send_message",
                "arguments": "{\"to_session\":\"Cloud-worker\"}", "status": "completed"}
AUFRUF_NS = {**{k: v for k, v in AUFRUF_FLACH.items() if k != "name"},
             "namespace": "mcp__cloud", "name": "send_message"}
EINFACH = {"type": "function_call", "id": "fc2", "call_id": "c2", "name": "exec_command", "arguments": "{}"}


def _ns_rumpf(**extra):
    return {"input": NS_INPUT, "tools": NS_TOOLS,
            "tool_choice": {"type": "function", "namespace": "mcp__cloud", "name": "send_message"}, **extra}


def test_namensraum_hinweg_flach(subq, client, monkeypatch):
    monkeypatch.delenv("SUBQ_NAMENSRAUM_FLACH", raising=False)
    subq.antwort = httpx.Response(200, json={"id": "r1", "output": [], "usage": {"input_tokens": 1, "output_tokens": 1}})
    r = client.post("/ai/subq/v1/responses", headers=GUT, json=_ns_rumpf())
    assert r.status_code == 200
    rumpf = subq.anfragen[0][1]
    assert all(t["type"] == "function" for t in rumpf["tools"])
    namen = [t["name"] for t in rumpf["tools"]]
    assert namen[:3] == ["exec_command", "mcp__cloud__send_message", "mcp__cloud__inbox"]
    lang = namen[3]
    assert len(lang) <= 64 and re.match(r"^[A-Za-z0-9_-]+$", lang)
    gesendet = rumpf["tools"][1]
    assert gesendet["description"] == "IACP senden" and gesendet["parameters"] == NS_TOOLS[1]["tools"][0]["parameters"]
    assert rumpf["input"][1] == {"type": "function_call", "call_id": "c0", "name": "mcp__cloud__inbox", "arguments": "{}"}
    assert rumpf["input"][2] == NS_INPUT[2]
    assert rumpf["tool_choice"] == {"type": "function", "name": "mcp__cloud__send_message"}


def test_namensraum_rueckweg_ohne_strom(subq, client):
    subq.antwort = httpx.Response(200, json={"id": "r1", "output": [AUFRUF_FLACH, EINFACH],
                                             "usage": {"input_tokens": 10, "output_tokens": 5}})
    r = client.post("/ai/subq/v1/responses", headers=GUT, json=_ns_rumpf())
    assert r.status_code == 200
    assert r.json()["output"] == [AUFRUF_NS, EINFACH]
    assert _buch(subq.tmp)[0]["tokens_ein"] == 10


def test_namensraum_rueckweg_strom(subq, client):
    delta = {"type": "response.function_call_arguments.delta", "item_id": "fc1", "delta": "{}"}
    text = {"type": "response.output_text.delta", "delta": "Hal"}
    strom = _sse(
        {"type": "response.output_item.added", "output_index": 0, "item": {**AUFRUF_FLACH, "arguments": ""}},
        delta, text,
        {"type": "response.output_item.done", "output_index": 0, "item": AUFRUF_FLACH},
        {"type": "response.completed", "response": {"id": "r1", "output": [AUFRUF_FLACH, EINFACH],
                                                    "usage": {"input_tokens": 500, "output_tokens": 700}}},
        done=False)
    subq.antwort = httpx.Response(200, content=strom, headers={"content-type": "text/event-stream"})
    with client.stream("POST", "/ai/subq/v1/responses", headers=GUT, json=_ns_rumpf(stream=True)) as r:
        roh = b"".join(r.iter_raw())
    bloecke = [b for b in roh.split(b"\n\n") if b]
    ereignisse = [json.loads(b[len(b"data: "):]) for b in bloecke]
    assert ereignisse[0]["item"] == {**AUFRUF_NS, "arguments": ""}
    assert bloecke[1] == b"data: " + json.dumps(delta).encode() and bloecke[2] == b"data: " + json.dumps(text).encode()
    assert ereignisse[3]["item"] == AUFRUF_NS
    assert ereignisse[4]["response"]["output"] == [AUFRUF_NS, EINFACH]
    assert _stand()["monat_usd"] == pytest.approx((500 * 0.10 + 700 * 0.50) / 1e6, abs=1e-6)


def test_namensraum_schalter_aus_unveraendert(subq, client, monkeypatch):
    monkeypatch.setenv("SUBQ_NAMENSRAUM_FLACH", "aus")
    subq.antwort = httpx.Response(200, json={"id": "r1", "output": [AUFRUF_FLACH],
                                             "usage": {"input_tokens": 1, "output_tokens": 1}})
    r = client.post("/ai/subq/v1/responses", headers=GUT, json=_ns_rumpf())
    rumpf = subq.anfragen[0][1]
    assert rumpf["tools"] == NS_TOOLS and rumpf["input"] == NS_INPUT
    assert r.json()["output"] == [AUFRUF_FLACH]
