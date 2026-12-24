"""#8453: Belegen nur laufende Aufrufe das Budget, nennt der 429 Sekunden statt
Mitternacht. Die Grenze selbst bleibt gleich hart (siehe test_3693)."""
import asyncio
import json
from datetime import datetime, timedelta

import pytest
from fastapi import HTTPException

from ai.routes import decisions_routes as d
from ai.services import decisions_service as s

KENNUNG = "service:storage-api"


@pytest.fixture(autouse=True)
def umgebung(monkeypatch, tmp_path):
    monkeypatch.setenv("DECISIONS_USAGE_DIR", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-nur-fuer-tests")
    monkeypatch.setenv("DECISIONS_DAILY_MAX_USD", "2")
    monkeypatch.setenv("DECISIONS_DAILY_MAX_REQUESTS", "50000")
    monkeypatch.setenv("DECISIONS_CALLER_LIMITS", json.dumps({KENNUNG: {"requests": 2000, "usd": 0.25}}))
    for n in ("DECISIONS_MAX_ZEICHEN", "DECISIONS_PRICE_PER_1M_INPUT_USD"):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setattr(s, "aufrufen", lambda *a, **k: asyncio.sleep(0, (200, {"usage": {"input_tokens": 1200}})))


def rumpf(zeichen: int = 1000) -> dict:
    return {"model": "gpt-6-luna", "input": "a" * zeichen,
            "questions": [{"name": "q", "type": "predicate", "instructions": "x"}]}


def absage(zeichen: int = 1000) -> HTTPException:
    with pytest.raises(HTTPException) as e:
        asyncio.run(d.ausfuehren(rumpf(zeichen), KENNUNG, versuche=1))
    assert e.value.status_code == 429
    return e.value


def ist_gleich_wieder_frei(e: HTTPException) -> bool:
    rest = datetime.fromisoformat(e.detail["resets_at"]) - datetime.now().astimezone()
    if e.detail["error"] == "decisions_budget_reserved":
        assert 1 <= int(e.headers["Retry-After"]) <= 5 and timedelta(0) < rest <= timedelta(seconds=5)
        return True
    assert e.detail["resets_at"] == s.rueckstellung()
    return False


def test_belegt_durch_laufende_aufrufe_der_kennung_heisst_gleich_wieder():
    s.reservieren(KENNUNG, 0.25)
    e = absage()
    assert ist_gleich_wieder_frei(e)
    assert e.detail["caller"] == KENNUNG and e.detail["cost_usd_today"] == 0
    s.abrechnen(KENNUNG, 0.25, 1, {"input_tokens": 1200}, 0.00012)
    assert asyncio.run(d.ausfuehren(rumpf(), KENNUNG, versuche=1))["cost_usd"] > 0


def test_belegt_auf_dem_ganzen_host_heisst_gleich_wieder():
    s.reservieren("andere", 2.0)
    e = absage()
    assert ist_gleich_wieder_frei(e) and "caller" not in e.detail


def test_belegte_anfragezahl_heisst_gleich_wieder(monkeypatch):
    monkeypatch.setenv("DECISIONS_CALLER_LIMITS", json.dumps({KENNUNG: {"requests": 1, "usd": 0}}))
    s.reservieren(KENNUNG, 0.0)
    assert ist_gleich_wieder_frei(absage())


def test_wirklich_verbraucht_bleibt_bis_mitternacht():
    s.buchen(KENNUNG, 1, {"input_tokens": 0}, 0.25)
    e = absage()
    assert not ist_gleich_wieder_frei(e) and e.detail["error"] == "decisions_caller_budget_exceeded"


def test_passt_auch_ohne_reservierungen_nicht_bleibt_bis_mitternacht():
    """0,24 $ gebucht, der Aufruf braucht 0,02 $: Warten auf laufende Aufrufe hilft nicht."""
    s.buchen(KENNUNG, 1, {"input_tokens": 0}, 0.24)
    s.reservieren(KENNUNG, 0.005)
    e = absage(200_000)
    assert not ist_gleich_wieder_frei(e) and e.detail["error"] == "decisions_caller_budget_exceeded"


def test_verbrauchte_anfragen_bleiben_bis_mitternacht(monkeypatch):
    monkeypatch.setenv("DECISIONS_CALLER_LIMITS", json.dumps({KENNUNG: {"requests": 1, "usd": 0}}))
    s.buchen(KENNUNG, 1, {"input_tokens": 0}, 0.0)
    assert not ist_gleich_wieder_frei(absage())


@pytest.mark.parametrize("gebucht,grenze,zeichen", [
    (0.25, {"requests": 2000, "usd": 0.25}, 1000),       # Betrag verbraucht
    (0.24, {"requests": 2000, "usd": 0.25}, 200_000),    # Rest zu klein fuer den Aufruf
    (0.0, {"requests": 1, "usd": 0}, 1000)])             # Anfragezahl verbraucht
def test_belegter_host_verdeckt_die_eigene_feste_grenze_nicht(monkeypatch, gebucht, grenze, zeichen):
    """ReviewCodex M1: Der Host ist nur belegt, die eigene Grenze aber fest zu."""
    monkeypatch.setenv("DECISIONS_CALLER_LIMITS", json.dumps({KENNUNG: grenze}))
    s.buchen(KENNUNG, 1, {"input_tokens": 0}, gebucht)
    s.reservieren("andere", 2.0 - gebucht)
    vorher = s._lesen()
    e = absage(zeichen)
    assert not ist_gleich_wieder_frei(e) and e.detail["error"] == "decisions_caller_budget_exceeded"
    assert e.detail["caller"] == KENNUNG and s._lesen() == vorher


def test_voller_host_geht_vor_belegter_kennung():
    s.reservieren(KENNUNG, 0.25)
    s.buchen("andere", 1, {"input_tokens": 0}, 2.0)
    e = absage()
    assert not ist_gleich_wieder_frei(e) and e.detail["error"] == "decisions_daily_budget_exceeded"


def test_beide_nur_belegt_heisst_gleich_wieder():
    s.reservieren(KENNUNG, 0.25)
    s.reservieren("andere", 1.75)
    assert ist_gleich_wieder_frei(absage())
