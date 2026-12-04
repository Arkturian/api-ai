"""Gemeinsame Vorbedingungen für die Produktfinder-Tests.

Seit dem Kundenschnitt (2026-08-27) trägt der Kern **keine** Marken-
und Kategorienliste mehr; beide kommen zur Laufzeit aus der
Kunden-API. Tests, die Werkzeugschema oder Markenprüfung untersuchen,
brauchen deshalb eine Quelle — sonst prüfen sie den fail-closed-Pfad
statt des Verhaltens, das sie beschreiben.

Die Werte hier sind **Testdaten**, keine Kundendaten im Kern: Sie
liegen unter `tests/`, nicht unter `ai/`, und der Leak-Wächter schaut
ausdrücklich nur in `ai/`.
"""

import os

import pytest

os.environ.setdefault("OPENAI_API_KEY", "x")
# Der ElevenLabs-Zaehler schreibt Monatsdateien; im Testbaum nie nach
# /var/lib/api-ai (nicht beschreibbar, und es waere der Produktionsstand).
import tempfile as _tempfile
os.environ.setdefault("ELEVENLABS_COST_TRACKER_DATA_DIR", _tempfile.mkdtemp(prefix="eleven-usage-"))
os.environ.setdefault("ELEVENLABS_BLOCK_BEYOND_INCLUDED", "false")
# Die echte CLI-Erhebung der cloud-api (#5740) liegt auf arkserver unter
# /var/lib/cloud-api; Tests duerfen den Produktionsstand nie mitlesen.
os.environ.setdefault("CLI_MODELS_PATH", "/nonexistent/cli-models.json")

TEST_MARKEN = ["O'Neal", "ONE Industries", "Kini Red Bull"]
TEST_KATEGORIEN = ["helmets-mx", "jerseys-offroad", "gloves", "goggles",
                   "boots-mx", "protection-mx"]


@pytest.fixture(autouse=True)
def _kundendaten(monkeypatch, request):
    """Liefert Marken und Kategorien, ohne die Kunden-API zu rufen.

    Tests, die ausdrücklich den Fall „nicht beschaffbar" prüfen wollen,
    heben das mit `@pytest.mark.ohne_kundendaten` auf.
    """
    from ai.routes import realtime_routes as rr
    rr._marken_cache["werte"] = None
    rr._kategorien_cache["werte"] = None
    if request.node.get_closest_marker("ohne_kundendaten"):
        yield
    else:
        monkeypatch.setattr(rr, "_oneal_marken", lambda: list(TEST_MARKEN))
        monkeypatch.setattr(rr, "_oneal_kategorien",
                            lambda: list(TEST_KATEGORIEN))
        yield
    rr._marken_cache["werte"] = None
    rr._kategorien_cache["werte"] = None


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "kern_tor_echt: echte Hintergrund-Auswertung der Kern-Tor-Beobachtung (#1184)",
    )
    config.addinivalue_line(
        "markers",
        "ohne_kundendaten: prueft den fail-closed-Pfad ohne Marken/Kategorien",
    )
    config.addinivalue_line(
        "markers",
        "ziel_echt: echte Ziel-Sperre (#2744) statt Durchreichen; DNS setzt der Test selbst",
    )
    config.addinivalue_line(
        "markers",
        "abo_echt: echte Abo-Pruefung des Bildwegs (#5127) statt 'Abo vorhanden'; CODEX_HOME setzt der Test",
    )


@pytest.fixture(autouse=True)
def _kein_echter_codex_katalog():
    """Seit 30.10. setzt /ai/chatgpt ohne Modellangabe gpt-6.1-terra ein und
    prueft dessen Effort gegen den Katalog. Tests sollen dafuer nie die
    echte `codex debug models` starten: leerer Katalog im Cache (= nicht
    blocken). Tests, die den Katalog pruefen, setzen den Cache selbst."""
    import time as _time
    from ai.routes import text_ai_routes as _t
    alt = dict(_t._codex_katalog_cache)
    _t._codex_katalog_cache.update({"at": _time.monotonic(), "katalog": {}})
    yield
    _t._codex_katalog_cache.clear()
    _t._codex_katalog_cache.update(alt)


@pytest.fixture(autouse=True)
def _ziel_sperre_durchreichen(request, monkeypatch):
    """Die Ziel-Sperre (#2744) loest DNS auf und verbindet mit der IP. Tests,
    die den Schluessel-Weg pruefen, schauen auf `request.url.host` und haben
    kein Netz: fuer sie reicht die Sperre die Adresse unveraendert durch.
    Tests mit `@pytest.mark.ziel_echt` pruefen die echte Sperre."""
    if request.node.get_closest_marker("ziel_echt"):
        yield
        return
    from ai.clients import storage_abruf as _sa
    monkeypatch.setattr(_sa, "ziel_pruefen", lambda url: (url, {}, {}))
    yield


@pytest.fixture(autouse=True)
def _abo_vorhanden(request, monkeypatch):
    """#5127: route=auto nimmt den Abo-Weg nur mit ChatGPT-Anmeldung in CODEX_HOME. Ob der
    Testrechner eine hat, darf kein Ergebnis aendern: Vorgabe „Abo vorhanden“ wie bisher.
    Tests mit `@pytest.mark.abo_echt` pruefen die echte Regel."""
    if request.node.get_closest_marker("abo_echt"):
        yield
        return
    from ai.services import codex_imagegen as _ci
    monkeypatch.setattr(_ci, "abo_verfuegbar", lambda: True)
    yield


@pytest.fixture(autouse=True)
def _verbrauch_in_tmp(monkeypatch, tmp_path):
    """Der Bildverbrauch (13.11.2026) schreibt nach VERBRAUCH_DIR. Kein Test
    darf in /var/lib/api-ai/verbrauch landen und echte Zahlen verfaelschen."""
    monkeypatch.setenv("VERBRAUCH_DIR", str(tmp_path / "verbrauch"))


@pytest.fixture(autouse=True)
def _kern_tor_still(request, monkeypatch):
    """Die Beobachtung laeuft neben der Anfrage und wuerde in Tests JWKS holen."""
    if request.node.get_closest_marker("kern_tor_echt"):
        return
    from ai.services import kern_tor
    monkeypatch.setattr(kern_tor, "_starten", lambda anfrage: None)


@pytest.fixture(autouse=True)
def _agentos_jwt_in_tmp(monkeypatch, tmp_path):
    """#3155: der Widerrufsstand gehoert nie nach /var/lib, und jeder Test
    beginnt mit frischen Pruefern."""
    monkeypatch.setenv("AGENTOS_JWT_STATE_DIR", str(tmp_path / "agentos_jwt"))
    from ai.services import jwt_pruefung as jp
    jp._zuruecksetzen()
    yield
    jp._zuruecksetzen()


@pytest.fixture(autouse=True)
def _extern_zugang_in_tmp(monkeypatch, tmp_path):
    """#3656: Die echte Zugangsdatei des Kerns liest kein Test. Ohne Datei ist
    /ai/extern/hydrogen aus, wie auf jeder Instanz."""
    monkeypatch.setenv("EXTERN_ZUGANG_DATEI", str(tmp_path / "extern_zugang.json"))


@pytest.fixture(autouse=True)
def _kein_echter_config_schnappschuss(monkeypatch, tmp_path):
    """Seit #4270 liest die api-ai Werte wie ton.modus aus dem Schnappschuss der
    Config-API. Kein Test darf den echten unter /var/lib/api-ai lesen."""
    monkeypatch.setenv("AGENTOS_CONFIG_DATEI", str(tmp_path / "kein-schnappschuss.json"))


@pytest.fixture(autouse=True)
def _kein_aufraeum_takt_auf_echten_daten(monkeypatch, tmp_path):
    """6701/I21: Der Start eines TestClient stoesst den Aufraeum-Takt an. Kein Test
    darf ihn gegen /var/lib/api-ai laufen lassen: aus, Akten in tmp.
    Tests des Takts schalten ihn selbst an."""
    monkeypatch.setenv("AUFRAEUMEN_TAKT", "aus")
    monkeypatch.setenv("PRIVAT_AKTEN_DIR", str(tmp_path / "privat-akten"))
