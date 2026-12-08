"""#5474, nur ueber REST und ohne Anbieter: der Vertrag von /ai/tts/sprechen.

Laeuft auf jedem Stand (importiert nur `main`), damit die Gegenprobe gegen den
Commit davor das Verhalten zeigt und nicht nur ein fehlendes Modul.
"""
import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("API_ACCESS_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-nicht-echt")
    return TestClient(main.app, raise_server_exceptions=False)


def test_ohne_modell_kommt_die_kostenfrage_nicht_422(client):
    r = client.post("/ai/tts/sprechen", json={"text": "Test", "voice": "marin"})
    assert r.status_code == 403, r.text
    d = r.json()["detail"]
    assert d["error"] == "api_billing_confirmation_required" and d["model"] == "gpt-realtime-2.1-mini"


def test_alter_name_nennt_den_nachfolger(client):
    r = client.post("/ai/tts/sprechen", json={"text": "Test", "model": "tts-1", "voice": "nova",
                                              "instructions": "ruhig"})
    assert r.status_code == 403, r.text
    assert r.json()["detail"]["model"] == "gpt-realtime-2.1-mini"


def test_stand_ohne_kosten(client):
    r = client.get("/ai/tts/sprechen/stand")
    assert r.status_code == 200, r.text
    assert r.json()["vorgabe"] == "gpt-realtime-2.1-mini"
