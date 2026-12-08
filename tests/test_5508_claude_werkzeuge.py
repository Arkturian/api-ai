"""#5508: Der Claude-Weg laeuft ohne eingebaute Werkzeuge und ohne fremde MCP-Server.

Vorher startete `claude -p` mit cwd=/ und ohne Sperre; Read/Glob/Grep brauchen in -p keine Freigabe. Am Kern las
ein Prompt so /etc/hostname (Probe 08.12.). Geprueft wird am Routenpfad /ai/claude und am Kettenpfad (direkt=True),
der CLI-Aufruf selbst ist gefangen.
"""
import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
from ai.routes import text_ai_routes as t


class Fang:
    def __init__(self):
        self.cmd = None

    def __call__(self, cmd, env=None, **k):
        self.cmd = list(cmd)
        return SimpleNamespace(returncode=0, stdout='{"is_error": false, "result": "ok", "usage": {}}', stderr="")


@pytest.fixture
def fang(monkeypatch, tmp_path):
    f = Fang()
    monkeypatch.setattr(t, "_run_cli_with_pgid", f)
    monkeypatch.setattr(t, "_download_storage_images", lambda _p: [])
    monkeypatch.setenv("CLI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("CLAUDE_ROUTE", raising=False)
    monkeypatch.delenv("API_ACCESS_KEY", raising=False)
    return f


def _werkzeuge_aus(cmd):
    i = cmd.index("--tools")
    return cmd[i + 1] == "" and "--strict-mcp-config" in cmd


def test_route_claude_ohne_eingebaute_werkzeuge(fang):
    r = TestClient(main.app, raise_server_exceptions=False).post("/ai/claude", json={"prompt": "x"})
    assert fang.cmd is not None, r.text
    assert fang.cmd[:2] == ["claude", "-p"]
    assert _werkzeuge_aus(fang.cmd), fang.cmd
    assert fang.cmd.count("--strict-mcp-config") == 1


def test_kettenpfad_ohne_eingebaute_werkzeuge(fang):
    try:
        asyncio.run(t._claude_mit_rechten(t.Prompt(prompt="x"), "haiku", direkt=True))
    except HTTPException:
        pass
    assert fang.cmd is not None and _werkzeuge_aus(fang.cmd), fang.cmd
    assert fang.cmd[fang.cmd.index("--model") + 1] == "haiku"


def test_bilder_im_claude_weg_422_ohne_aufruf(fang, monkeypatch, tmp_path):
    monkeypatch.setattr(t, "_darf_lokale_pfade", lambda r: True)
    wurzel = tmp_path / "disk"
    wurzel.mkdir()
    bild = wurzel / "beleg.jpg"
    bild.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 64)
    monkeypatch.setenv("VISION_LOKALE_WURZELN", str(wurzel))
    r = TestClient(main.app, raise_server_exceptions=False).post(
        "/ai/claude", json={"prompt": "Was steht auf dem Beleg?", "image_paths": [str(bild)]})
    assert r.status_code == 422, r.text
    assert r.json()["detail"]["error"] == "claude_ohne_bilder"
    assert fang.cmd is None
