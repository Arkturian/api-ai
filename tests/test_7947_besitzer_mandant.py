"""#7947: Ein gepruefter Agentenausweis ohne `tenant` bucht auf den Betreiber, wenn das Token den signierten
Claim `betreiber: true` und einen Besitzer traegt (Cloud 41122, AuthAPI 43003b75). Nur die Buchung, nie der Zugang.

Anlass: `agent:cloud-api-jev-studio` und `-tommy` haben bewusst keinen Mandanten (#4190 b), ihre Jev-Urteile standen
im Kostenbuch ohne Mandant und machten die Kundenkosten unvollstaendig (#7945).
"""
import json

import pytest

from ai.services import kostenbuch as kb
from ai.services import mandant_wege as mw
from tests.test_3958_dienst_jwt import _kopf, _token, _transcribe, client, netz, whisper  # noqa: F401  (Fixtures)

BESITZER = {"owner_id": "u-alex", "owner_email": "besitzer@example.org"}


def _agent(**claims):
    basis = {"typ": "agent", "sub": "agent:cloud-api-jev-studio", "tenant": None, "permissions": []}
    basis.update(claims)
    return _token(**basis)


def _buchungen(tmp_path):
    return [json.loads(z) for p in (tmp_path / "kb").glob("*.jsonl") for z in p.read_text().splitlines()]


@pytest.fixture
def buch(monkeypatch, tmp_path):
    monkeypatch.setenv("KOSTENBUCH_DIR", str(tmp_path / "kb"))
    monkeypatch.delenv("BETREIBER_MANDANT", raising=False)
    return tmp_path


def _stt(client, token):
    r = _transcribe(client, {**_kopf(token), "X-API-KEY": "instanz-schluessel-nie-ausgeben"})
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("claims,erwartet", [
    ({"betreiber": True, **BESITZER}, ("arkturian", "besitzer")),
    ({"betreiber": True, "owner_id": "u-alex"}, ("arkturian", "besitzer")),
    # M1 (ReviewCodex 41141): Konto nicht gefunden, auth-api praegt owner_id=null, owner_email gesetzt, betreiber=true
    ({"betreiber": True, "owner_id": None, "owner_email": "besitzer@example.org"}, (None, None)),
    ({"betreiber": True}, (None, None)),                          # ohne Besitzer: auth-api setzt dann auch true
    ({"betreiber": False, **BESITZER}, (None, None)),             # Besitzer nicht beim Betreiber
    ({**BESITZER}, (None, None)),                                 # Claim fehlt (aelteres Token)
    ({"betreiber": "true", **BESITZER}, (None, None)),            # nur der echte Wahrheitswert zaehlt
    ({"betreiber": True, "tenant": "team-test", **BESITZER}, ("team-test", None)),   # Mandant im Token gewinnt
])
def test_agent_ohne_mandant_bucht_auf_den_betreiber(client, whisper, buch, claims, erwartet):
    _stt(client, _agent(**claims))
    z = [x for x in _buchungen(buch) if x["anbieter"] == "openai_stt"]
    assert [(x["tenant"], x.get("tenant_quelle")) for x in z] == [erwartet]


def test_auf_einer_kundeninstanz_ihr_eigener_mandant(client, whisper, buch, monkeypatch):
    """Dort zahlen die Schluessel der Instanz; `verarbeitung.betreiber()` ist ihr eigener Mandant."""
    monkeypatch.setenv("BETREIBER_MANDANT", "lesser")
    _stt(client, _agent(betreiber=True, **BESITZER))
    assert [(x["tenant"], x.get("tenant_quelle")) for x in _buchungen(buch) if x["anbieter"] == "openai_stt"] == \
        [("lesser", "besitzer")]


def test_nur_die_buchung_nie_der_zugang(client, whisper, buch, monkeypatch):
    """`mandant_wege` und alles, was `aufruf.mandant()` liest, sehen weiter keinen Mandanten."""
    gesehen = []
    echt = mw.pruefen

    async def spion(pfad, mandant, *a, **kw):
        gesehen.append(mandant)
        return await echt(pfad, mandant, *a, **kw)
    monkeypatch.setattr(mw, "pruefen", spion)
    _stt(client, _agent(betreiber=True, **BESITZER))
    assert gesehen == [None]
    assert {x["tenant"] for x in _buchungen(buch) if x["anbieter"] == "openai_stt"} == {"arkturian"}


def test_dienstausweis_ohne_mandant_bleibt_ohne(client, whisper, buch):
    """Die Regel gilt nur fuer Agenten; ein Dienst ohne `tenant` bekommt keinen geschenkt."""
    tok = _token(sub="service:ohne-mandant", tenant=None, permissions=["ai:transcribe"], betreiber=True, **BESITZER)
    r = _transcribe(client, _kopf(tok))
    assert r.status_code in (200, 403), r.text
    assert all(x["tenant"] != "arkturian" for x in _buchungen(buch))


def test_kosten_kopf_geht_vor():
    k = {"kosten_mandant": "user-a1b2", "tenant": None, "besitzer_mandant": "arkturian"}
    assert kb._mandant_aus(k) == "user-a1b2"
    assert kb._mandant_aus({"tenant": "edera", "besitzer_mandant": "arkturian"}) == "edera"
    assert kb._mandant_aus({"tenant": None, "besitzer_mandant": "arkturian"}) == "arkturian"


@pytest.mark.parametrize("claims", [None, {}, {"type": "user", "betreiber": True, **BESITZER},
                                    {"type": "agent", "betreiber": True, "owner_id": "  ", "owner_email": ""},
                                    {"type": "agent", "betreiber": True, "owner_id": 7},
                                    {"type": "agent", "betreiber": True, "owner_email": "besitzer@example.org"}])
def test_besitzer_mandant_ohne_zuordnung(claims):
    assert kb.besitzer_mandant(claims) is None


def test_ungueltiger_betreiber_mandant_wird_nicht_gebucht(monkeypatch):
    monkeypatch.setenv("BETREIBER_MANDANT", "Kein Mandant!")
    assert kb.besitzer_mandant({"type": "agent", "betreiber": True, **BESITZER}) is None
