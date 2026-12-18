"""#7521 (Projekt 39/I28): Abo-Bilder privater Konten hinterlassen nichts im Codex-Heim.

Der echte Fehler: `codex exec` lief im Bildweg ohne `--ephemeral`. codex legte je
Auftrag eine Sitzungsdatei mit Auftragstext und Bild im Text-Home ab (80 Dateien,
421 MB, 16.11.-11.12.), niemand raeumte sie weg. Gemessen am 18.12.2026 18:09Z am
Kern: mit `--ephemeral` keine Sitzungsdatei und keine Aenderung an
thread_history_1.sqlite, das Bild kam trotzdem; ohne die Option eine neue Datei
unter sessions/ und rund 2 MB mehr in der Datenbank.

Erst die Sperre (Schritt 1): Fuer private Konten startet der Abo-Bildweg codex
gar nicht, 403 `privat_weg_nicht_verfuegbar`. Getestet am echten REST-Pfad, ohne
Zugangsdaten; codex und der Storage sind Attrappen.
"""
import types

import pytest
from fastapi.testclient import TestClient

import main
from ai.services import jwt_pruefung

INHABERIN = "inhaberin@example.org"


@pytest.fixture
def codex(monkeypatch):
    """Zaehlt jeden codex-Start; liefert keine Pfadzeile (danach 502, nie ein Bild)."""
    from ai.routes import text_ai_routes as t
    laeufe = []

    def fake_run(cmd, env=None, timeout=None, cwd=None, input=None, phasen=None):
        laeufe.append(list(cmd))
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(t, "_run_cli_with_pgid", fake_run)
    tokens = {
        "tok-privat": {"type": "agent", "sub": "agent:PrivatAgent", "agent_name": "PrivatAgent",
                       "owner_email": INHABERIN, "privat": True},
        "tok-offen": {"type": "agent", "sub": "agent:OffenAgent", "agent_name": "OffenAgent",
                      "owner_email": "betrieb@example.org", "privat": False},
    }

    def pruefen(a):
        return tokens.get(a.split(" ", 1)[1]) if a else None
    monkeypatch.setattr(jwt_pruefung, "pruefen", pruefen)
    monkeypatch.setattr(jwt_pruefung, "claims_oder_none", pruefen)
    return laeufe


def _bild(token, **rumpf):
    body = {"prompt": "ein kleiner blauer Kreis", "width": 1024, "height": 1024, **rumpf}
    return TestClient(main.app).post("/ai/genimage", headers={"Authorization": f"Bearer {token}"}, json=body)


@pytest.mark.parametrize("rumpf", [{"route": "subscription"}, {"model": "codex-imagegen"}, {}])
def test_privates_konto_startet_codex_nicht(codex, rumpf):
    r = _bild("tok-privat", **rumpf)
    assert r.status_code == 403, r.text
    assert r.json()["detail"]["error"] == "privat_weg_nicht_verfuegbar"
    assert codex == [], "codex darf fuer ein privates Konto nicht starten"


def test_offenes_konto_nimmt_den_abo_weg_wie_bisher(codex):
    """Gegenprobe: fuer alle anderen aendert sich nichts, codex startet."""
    r = _bild("tok-offen", route="subscription")
    assert len(codex) == 1, r.text
    assert r.status_code == 502, r.text   # Attrappe ohne Pfadzeile
