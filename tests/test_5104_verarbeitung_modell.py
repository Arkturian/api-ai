"""#5104: Modell des Claude-Wegs der Verarbeitung aus der Config-API.

hafner will Sonnet fuer die Vorlese-Zusammenfassung. Der Kundenlauf schreibt KI_VERARBEITUNG nur
als Wort (`claude`); ein JSON mit `modell` kommt dort nicht an. Config liefert das Modell als
Parameter `ki.verarbeitung_modell` (Wahl haiku | sonnet) im Schnappschuss der api-ai.
Am echten Aufrufpfad (REST), die CLI startet nie.
"""
import json

import pytest

from ai.services import verarbeitung as v
from tests.test_4783_claude_weg import auf, client, umgebung  # noqa: F401  (Fixtures)


@pytest.fixture
def schnappschuss(monkeypatch, tmp_path):
    def setzen(werte):
        p = tmp_path / "schnappschuss-api-ai.json"
        p.write_text(json.dumps({"format": 1, "dienst": "api-ai", "werte": werte}))
        monkeypatch.setenv("AGENTOS_CONFIG_DATEI", str(p))
    return setzen


def _verarbeiten(client):
    return client.post("/ai/verarbeitung", json={"prompt": "Fasse zusammen: Text"})


def test_sonnet_aus_config(client, auf, monkeypatch, schnappschuss):
    monkeypatch.setenv(v.ENV, "claude")
    schnappschuss({"ki.verarbeitung_modell": "sonnet"})
    r = _verarbeiten(client)
    assert r.status_code == 200, r.text
    assert auf.liste == [("claude", "sonnet")]
    s = v.stand()
    assert (s["modell"], s["modell_aus_config"]) == ("sonnet", True)


def test_config_geht_vor_der_umgebung(client, auf, monkeypatch, schnappschuss):
    monkeypatch.setenv(v.ENV, '{"anbieter": "claude", "modell": "haiku"}')
    schnappschuss({"ki.verarbeitung_modell": "sonnet"})
    assert _verarbeiten(client).status_code == 200
    assert auf.liste == [("claude", "sonnet")]


@pytest.mark.parametrize("wert", ["opus", "claude-opus-5-5", "", 3, None])
def test_anderer_wert_gilt_nicht(client, auf, monkeypatch, schnappschuss, wert):
    """Kein Opus ueber den Schnappschuss; ein kaputter Wert faellt auf die Vorgabe, nie auf 503."""
    monkeypatch.setenv(v.ENV, "claude")
    schnappschuss({"ki.verarbeitung_modell": wert})
    assert _verarbeiten(client).status_code == 200
    assert auf.liste == [("claude", "haiku")]


def test_ohne_eintrag_bleibt_haiku(client, auf, monkeypatch, schnappschuss):
    monkeypatch.setenv(v.ENV, "claude")
    schnappschuss({"ki.claude_tagesgrenze": "40"})
    assert _verarbeiten(client).status_code == 200
    assert auf.liste == [("claude", "haiku")]


def test_gilt_nur_fuer_den_claude_weg(client, auf, monkeypatch, schnappschuss):
    monkeypatch.setenv(v.ENV, "codex")
    schnappschuss({"ki.verarbeitung_modell": "sonnet"})
    assert _verarbeiten(client).status_code == 200
    assert [w for w, _ in auf.liste] == ["codex"] and auf.liste[0][1] != "sonnet"
