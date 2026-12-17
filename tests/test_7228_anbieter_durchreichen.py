"""#7228: Anthropic-kompatibler Durchreicher zu DeepSeek/MiniMax/Z.ai fuer Claude-Code-Agenten.

Am echten REST-Pfad (main.app, mit Schluesseltor und Mandanten-Middleware); ersetzt sind
nur der Transport zum Anbieter, die JWT-Pruefung und der Kostenzaehler.
"""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

import main
from ai.services import anbieter_durchreichen as ad
from ai.services import bild_verbrauch as bv

SCHLUESSEL = "deepseek-test-schluessel-nie-ausgeben"
GUT = {"Authorization": "Bearer gut", "x-api-key": "gut", "X-Confirm-Api-Billing": "true",
       "anthropic-version": "2023-06-01"}
RUMPF = {"model": "deepseek-v4-pro", "max_tokens": 1000,
         "messages": [{"role": "user", "content": "Hallo"}],
         "tools": [{"name": "Read", "input_schema": {"type": "object"}}]}

ANTWORT = {"id": "m1", "type": "message", "role": "assistant", "model": "deepseek-v4-pro",
           "content": [{"type": "text", "text": "Hallo"}], "stop_reason": "end_turn",
           "usage": {"input_tokens": 100, "output_tokens": 50, "cache_read_input_tokens": 900}}


def _sse(*ereignisse) -> bytes:
    return b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in ereignisse)


STROM = _sse(
    {"type": "message_start", "message": {"id": "m1", "usage": {"input_tokens": 300, "output_tokens": 1,
                                                                "cache_read_input_tokens": 700}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t1", "name": "Read",
                                                                  "input": {}}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{\"a\":1}"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 80}},
    {"type": "message_stop"})


class Zaehler:
    """Attrappe mit der Schnittstelle der Kostenzaehler (DeepSeek, MiniMax)."""

    def __init__(self, data_dir):
        self.gebucht = []
        self.sperre = False
        self.data_dir = data_dir
        self.monthly_budget_eur = 25.0
        self.stand = 0.0

    def should_block_request(self):
        return self.sperre

    def kosten_usd(self, model, ein, aus):
        return (ein * 0.27 + aus * 1.10) / 1_000_000

    def stand_eur(self):
        return self.stand

    def track_text(self, model, input_tokens, output_tokens, genauigkeit="gezaehlt", ergebnis=None):
        from ai.services import aufruf
        self.stand += self.kosten_usd(model, input_tokens, output_tokens) / 1.05
        self.gebucht.append((model, input_tokens, output_tokens, (aufruf.KONTEXT.get() or {}).get("aufrufer")))
        self.arten = getattr(self, "arten", []) + [(genauigkeit, ergebnis)]


class Anbieter:
    def __init__(self):
        self.anfragen = []
        self.antwort = httpx.Response(200, json=ANTWORT)

    def handler(self, req: httpx.Request):
        self.anfragen.append((str(req.url), dict(req.headers), json.loads(req.content)))
        return self.antwort


@pytest.fixture
def welt(monkeypatch, tmp_path):
    a, z = Anbieter(), Zaehler(tmp_path)
    monkeypatch.setenv("DEEPSEEK_API_KEY", SCHLUESSEL)
    monkeypatch.delenv("DEEPSEEK_ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("ZAI_API_KEY", raising=False)
    monkeypatch.setenv("MANDANT_WEGE", "an")
    monkeypatch.setenv("BETREIBER_MANDANT", "arkturian")
    monkeypatch.setattr(ad, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(a.handler)))
    monkeypatch.setitem(ad.ANBIETER, "deepseek", ad.Anbieter(
        "deepseek", "DEEPSEEK_ANTHROPIC_BASE_URL", "https://api.deepseek.com/anthropic", "DEEPSEEK_API_KEY",
        {"deepseek-v4-pro": "deepseek-v4-pro"}, lambda: z))
    claims = {
        "Bearer gut": {"type": "agent", "sub": "agent:Tester", "tenant": "arkturian",
                       "permissions": ["ai:anbieter:deepseek", "ai:anbieter:zai"]},
        "Bearer ohne": {"type": "agent", "sub": "agent:Ohne", "tenant": "arkturian", "permissions": ["ai:subq"]},
        "Bearer mensch": {"type": "user", "sub": "u-1", "tenant": "arkturian"},
        "Bearer dienst": {"type": "service", "sub": "service:x", "aud": "service:api-ai"},
    }
    monkeypatch.setattr(bv, "_claims_geprueft", lambda h: claims.get(h))
    from ai.services import jwt_pruefung as jp
    monkeypatch.setattr(jp, "claims_oder_none", lambda h: claims.get(h))
    a.zaehler = z
    return a


@pytest.fixture
def client():
    return TestClient(main.app, raise_server_exceptions=False)


def _post(client, kopf=GUT, rumpf=RUMPF, anbieter="deepseek"):
    return client.post(f"/ai/anbieter/{anbieter}/v1/messages", headers=kopf, json=rumpf)


def test_ohne_jwt_401_und_kein_aufruf(welt, client):
    r = _post(client, kopf={"X-Confirm-Api-Billing": "true"})
    assert r.status_code == 401 and r.json()["type"] == "error"
    assert r.json()["error"]["code"] == "unauthorized"
    assert welt.anfragen == []


def test_jwt_nur_in_x_api_key_reicht_nicht(welt, client):
    """Sonst ginge der Aufruf an der Mandantenpruefung vorbei, die nur Authorization liest."""
    r = _post(client, kopf={"x-api-key": "gut", "X-Confirm-Api-Billing": "true"})
    assert r.status_code == 401
    assert welt.anfragen == []


@pytest.mark.parametrize("kopf,code", [("Bearer ohne", "permission_missing"),
                                       ("Bearer mensch", "agent_jwt_required"),
                                       ("Bearer dienst", "agent_jwt_required")])
def test_ohne_recht_oder_falscher_typ_403(welt, client, kopf, code):
    r = _post(client, kopf={**GUT, "Authorization": kopf})
    assert (r.status_code, r.json()["error"]["code"]) == (403, code)
    assert welt.anfragen == []


def test_ungueltiges_jwt_401(welt, client):
    assert _post(client, kopf={**GUT, "Authorization": "Bearer kaputt"}).status_code == 401


def test_ohne_freigabekopf_403(welt, client):
    kopf = {k: v for k, v in GUT.items() if k != "X-Confirm-Api-Billing"}
    r = _post(client, kopf=kopf)
    assert (r.status_code, r.json()["error"]["code"]) == (403, "api_billing_confirmation_required")
    assert welt.anfragen == []


def test_durchreichen_mit_eigenem_schluessel_ohne_ausweis(welt, client):
    r = _post(client, kopf={**GUT, "X-Agent-Name": "Fremder"})
    assert r.status_code == 200, r.text
    assert r.json() == ANTWORT
    url, koepfe, rumpf = welt.anfragen[0]
    assert url == "https://api.deepseek.com/anthropic/v1/messages"
    assert koepfe["authorization"] == f"Bearer {SCHLUESSEL}"
    assert "gut" not in json.dumps(koepfe)               # der Ausweis des Agenten geht nie hinaus
    assert "x-api-key" not in koepfe
    assert rumpf == RUMPF                                # Rumpf unveraendert
    assert SCHLUESSEL not in r.text
    # Cache-Lesungen zaehlen vorsichtig zur Eingabe, gebucht auf den Agenten
    assert welt.zaehler.gebucht == [("deepseek-v4-pro", 1000, 50, "Tester")]


def test_strom_unveraendert_und_nutzung_aus_start_und_delta(welt, client):
    welt.antwort = httpx.Response(200, content=STROM, headers={"content-type": "text/event-stream"})
    r = _post(client, rumpf={**RUMPF, "stream": True})
    assert r.status_code == 200
    assert r.content == STROM
    assert welt.zaehler.gebucht == [("deepseek-v4-pro", 1000, 80, "Tester")]


def test_max_tokens_fehlt_wird_gesetzt(welt, client):
    rumpf = {k: v for k, v in RUMPF.items() if k != "max_tokens"}
    assert _post(client, rumpf=rumpf).status_code == 200
    assert welt.anfragen[0][2]["max_tokens"] == ad.VORGABE_AUSGABE_TOKENS


def test_fremdes_modell_400(welt, client):
    r = _post(client, rumpf={**RUMPF, "model": "claude-opus-5-5"})
    assert (r.status_code, r.json()["error"]["code"]) == (400, "model_not_allowed")
    assert welt.anfragen == []


def test_deckel_erreicht_429_ohne_aufruf(welt, client):
    welt.zaehler.sperre = True
    r = _post(client)
    assert (r.status_code, r.json()["error"]["code"]) == (429, "monatsdeckel")
    assert welt.anfragen == []


def test_zai_ohne_schluessel_gesperrt(welt, client):
    r = _post(client, anbieter="zai", rumpf={**RUMPF, "model": "glm-5.2"})
    assert (r.status_code, r.json()["error"]["code"]) == (403, "provider_not_configured")


def test_zai_mit_schluessel_ohne_zaehler_gesperrt(welt, client, monkeypatch):
    monkeypatch.setenv("ZAI_API_KEY", "z")
    r = _post(client, anbieter="zai", rumpf={**RUMPF, "model": "glm-5.2"})
    assert (r.status_code, r.json()["error"]["code"]) == (403, "provider_not_configured")
    assert welt.anfragen == []


def test_unbekannter_anbieter_404_erst_nach_anmeldung(welt, client):
    assert _post(client, kopf={"X-Confirm-Api-Billing": "true"}, anbieter="openai").status_code == 401
    r = _post(client, kopf={**GUT, "Authorization": "Bearer gut"}, anbieter="openai")
    assert r.status_code == 403   # Recht ai:anbieter:openai fehlt


def test_anbieterfehler_ohne_anbietertext(welt, client):
    welt.antwort = httpx.Response(401, json={"error": {"type": "authentication_error",
                                                       "message": "key sk-geheim invalid"}})
    r = _post(client)
    assert r.status_code == 502 and "sk-geheim" not in r.text
    assert r.json()["error"]["code"] == "provider_key_rejected"


def test_kunde_ohne_freigabe_abgewiesen(welt, client, monkeypatch):
    """Ein fremder Mandant laeuft durch die Middleware mandant_wege (Dienst conversation)."""
    from ai.services import mandant_wege as mw
    from ai.services import aufruf as af
    seen = {}

    async def urteil(pfad, mandant, mensch):
        seen["dienst"] = mw.dienst_fuer(pfad)
        from fastapi import HTTPException
        return HTTPException(status_code=403, detail={"error": "dienstweg_nicht_nutzbar",
                                                      "grund": "pool_dienst_nicht_freigegeben"})

    monkeypatch.setattr(mw, "urteil", urteil)
    monkeypatch.setattr(af, "mandant", lambda: "weissc3")
    r = _post(client)
    assert r.status_code == 403
    assert seen["dienst"] == "conversation"
    assert welt.anfragen == []


def test_count_tokens_ohne_buchung(welt, client):
    welt.antwort = httpx.Response(200, json={"input_tokens": 42})
    r = client.post("/ai/anbieter/deepseek/v1/messages/count_tokens", headers=GUT, json=RUMPF)
    assert r.status_code == 200 and r.json() == {"input_tokens": 42}
    assert welt.anfragen[0][0].endswith("/v1/messages/count_tokens")
    assert welt.zaehler.gebucht == []


def test_sse_leser_ueber_stueckgrenzen():
    leser = ad.SseFilter("deepseek")
    aus = b"".join(leser.futter(STROM[i:i + 7]) for i in range(0, len(STROM), 7)) + leser.rest()
    assert aus == STROM
    assert ad.tokens(leser.usage) == (1000, 80) and leser.fertig


# --- Zweitpruefung ReviewCodex 35968: Reservierung, Abbruch, Fehlertext ------------------

def _reservierungen(z):
    import glob
    d = {}
    for p in glob.glob(str(z.data_dir / "deepseek_reservierungen_*.json")):
        d.update(json.loads(open(p).read()))
    return d


def test_rest_reicht_nicht_429_ohne_aufruf(welt, client):
    welt.zaehler.stand = 25.0 - 0.0005          # Hoechstbetrag fuer 1000 Ausgabetokens ~0,001 EUR
    r = _post(client)
    assert (r.status_code, r.json()["error"]["code"]) == (429, "monatsdeckel")
    assert welt.anfragen == [] and welt.zaehler.gebucht == []


def test_buchung_geschaetzt_und_reservierung_frei(welt, client):
    assert _post(client).status_code == 200
    assert welt.zaehler.arten == [("geschaetzt", None)]
    assert _reservierungen(welt.zaehler) == {}


def test_strom_ohne_message_stop_bucht_hoechstbetrag_als_fehler(welt, client):
    welt.antwort = httpx.Response(200, content=STROM.split(b"event: message_delta")[0])
    r = _post(client, rumpf={**RUMPF, "stream": True})
    assert r.status_code == 200
    (modell, ein, aus, wer), = welt.zaehler.gebucht
    assert aus == RUMPF["max_tokens"] and ein > 0 and wer == "Tester"
    assert welt.zaehler.arten == [("geschaetzt", "fehler")]
    assert _reservierungen(welt.zaehler) == {}


def test_ablehnung_4xx_gibt_frei_ohne_buchung(welt, client):
    welt.antwort = httpx.Response(400, json={"error": {"type": "invalid_request_error", "message": "x"}})
    assert _post(client).status_code == 400
    assert welt.zaehler.gebucht == [] and _reservierungen(welt.zaehler) == {}


def test_5xx_bucht_hoechstbetrag(welt, client):
    welt.antwort = httpx.Response(500, json={"error": {"type": "api_error", "message": "x"}})
    assert _post(client).status_code == 502
    assert welt.zaehler.arten == [("geschaetzt", "fehler")]


def test_buchung_scheitert_reservierung_bleibt(welt, client, monkeypatch):
    def kaputt(*a, **k):
        raise RuntimeError("zaehler")
    monkeypatch.setattr(welt.zaehler, "track_text", kaputt)
    assert _post(client).status_code == 200
    (eintrag,) = _reservierungen(welt.zaehler).values()
    assert eintrag["haengt"] is True
    # Die haengende Reservierung zaehlt weiter: passt der naechste Aufruf nur ohne sie, kommt 429.
    welt.zaehler.stand = 25.0 - 1.5 * eintrag["usd"] / 1.05
    r = _post(client)
    assert (r.status_code, r.json()["error"]["code"]) == (429, "monatsdeckel")


def test_freie_fehlerart_geht_nicht_hinaus(welt, client):
    welt.antwort = httpx.Response(400, json={"error": {"type": "DIAGNOSE_frei", "message": "geheim"}})
    r = _post(client)
    assert r.status_code == 400 and "DIAGNOSE_frei" not in r.text and "geheim" not in r.text
    assert r.json()["error"]["type"] == "api_error"


def test_fehlerereignis_ueber_stueckgrenzen_ersetzt():
    roh = _sse({"type": "message_start", "message": {"usage": {"input_tokens": 3}}},
               {"type": "error", "error": {"type": "overloaded_error", "message": "MARKER"}})
    f = ad.SseFilter("deepseek")
    aus = b"".join(f.futter(roh[i:i + 5]) for i in range(0, len(roh), 5)) + f.rest()
    assert b"MARKER" not in aus and b"overloaded_error" in aus and f.fehler
    assert aus.startswith(roh.split(b"event: error")[0])


# --- Zweitpruefung ReviewCodex 36001 ------------------------------------------------------

def test_nicht_gespeichert_reservierung_bleibt(welt, client, monkeypatch):
    """Meldet der Zaehler, dass die Monatsdatei den Betrag nicht traegt, bleibt die Reservierung."""
    monkeypatch.setattr(welt.zaehler, "track_text", lambda *a, **k: False)
    assert _post(client).status_code == 200
    (eintrag,) = _reservierungen(welt.zaehler).values()
    assert eintrag["haengt"] is True


def test_echter_zaehler_meldet_schreibfehler(tmp_path, monkeypatch):
    from ai.services import kostenbuch
    from ai.services.deepseek_cost_tracker import DeepSeekCostTracker
    import threading
    monkeypatch.setattr(kostenbuch, "buchen", lambda **k: None)
    z = object.__new__(DeepSeekCostTracker)
    z.master_url, z.shared_secret, z.data_dir = "", "", tmp_path
    z.monthly_budget_eur, z.block_on_budget_exceeded = 25.0, True
    z._data_lock = threading.Lock()
    z._reset_monthly_data()
    z._check_thresholds = lambda: None
    assert z.track_text("deepseek-v4-pro", 100, 100) is True
    import os as _os
    def kaputt(*a, **k):
        raise OSError("voll")
    monkeypatch.setattr(_os, "replace", kaputt)
    assert z.track_text("deepseek-v4-pro", 100, 100) is False


def test_eingabe_obergrenze_in_bytes():
    rumpf = {**RUMPF, "messages": [{"role": "user", "content": "早上好" * 100}]}
    _, _, _, n = ad.vorbereiten(ad.ANBIETER["deepseek"], rumpf)
    assert n >= 900                                  # 300 CJK-Zeichen = 900 Bytes
    assert ad.__name__ and n == len(json.dumps(rumpf, ensure_ascii=False).encode())


def test_fehlendes_recht_nennt_klaren_satz(welt, client):
    """Cloud 447d27c4: ruhende Agenten scheitern beim ersten Aufruf mit einem klaren Satz."""
    r = _post(client, kopf={**GUT, "Authorization": "Bearer ohne"})
    assert r.status_code == 403
    assert r.json()["error"]["message"].startswith("Dieser Agent braucht eine Freigabe für DeepSeek")
    r = _post(client, kopf={**GUT, "Authorization": "Bearer ohne"}, anbieter="minimax",
              rumpf={**RUMPF, "model": "MiniMax-M3"})
    assert r.json()["error"]["message"].startswith("Dieser Agent braucht eine Freigabe für MiniMax")
    assert welt.anfragen == []
