"""#7521 / Paket 6701/N17: Das erzeugte Abo-Bild bleibt nicht im Klartext liegen.

Der echte Fehler: Nach dem Hochladen loeschte codex_imagegen das Bild unter
<CODEX_HOME>/generated_images mit `Path.unlink()` und verschluckte den Fehler. Im
Dienstmodus (am Kern) darf apiai dort nicht schreiben (generated_images 2750
alex:apiai-cli, gemessen 18.12.), das Loeschen scheiterte also jedes Mal still,
und das Bild lag bis zum naechsten Aufraeumen des Wrappers (2 h) da. Scheiterte
Einpassen oder Ablage, galt dasselbe schon ausserhalb des Dienstmodus.

Jetzt loescht im Dienstmodus der Wrapper als CLI-Benutzer (`bild-entfernen`), immer,
auch wenn die Ablage scheitert. Attrappen fuer codex und Storage, keine Zugangsdaten.
"""
import asyncio
import base64
import json
import os
import re
import subprocess
import types
from pathlib import Path

import pytest
from fastapi import HTTPException

REPO = Path(__file__).resolve().parents[1]
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")


def _antwort(pfad):
    nachricht = json.dumps({"path": str(pfad)})
    return json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": nachricht}}) + "\n"


@pytest.fixture
def abo(monkeypatch, tmp_path):
    """codex-Attrappe legt ein Bild unter generated_images ab; Storage-Attrappe zaehlt."""
    from ai.routes import text_ai_routes as t
    from ai.clients import storage_client
    haupt = tmp_path / "codex"
    haupt.mkdir()
    (haupt / "auth.json").write_text("{}")
    monkeypatch.setenv("CODEX_HOME", str(haupt))
    monkeypatch.delenv("CODEX_TEXT_HOME", raising=False)
    monkeypatch.delenv("CODEX_RUN_AS_USER", raising=False)
    monkeypatch.delenv("API_AI_CLI_WRAPPER_DIR", raising=False)
    st = types.SimpleNamespace(bilder=[], ablage_scheitert=False, home=None)

    def fake_run(cmd, env=None, timeout=None, cwd=None, input=None, phasen=None):
        home = Path(env["CODEX_HOME"])
        st.home = home
        d = home / "generated_images" / "01a2b3c4-thread"
        d.mkdir(parents=True, exist_ok=True)
        bild = d / "exec-1.png"
        bild.write_bytes(PNG)
        st.bilder.append(bild)
        return types.SimpleNamespace(returncode=0, stdout=_antwort(bild), stderr="")

    async def ablage(**kw):
        if st.ablage_scheitert:
            raise HTTPException(status_code=502, detail={"error": "storage_down"})
        return types.SimpleNamespace(id=4242, file_url="https://s/4242")
    monkeypatch.setattr(t, "_run_cli_with_pgid", fake_run)
    monkeypatch.setattr(storage_client, "save_file_and_record", ablage)
    return st


def _auftrag():
    from ai.services import codex_imagegen as ci
    return asyncio.run(ci.generate_with_codex_imagegen(prompt="ein Kreis", collection_id="c", link_id=None))


def test_bild_ist_nach_dem_auftrag_weg(abo):
    r = _auftrag()
    assert r["id"] == 4242
    assert not abo.bilder[0].exists()


def test_bild_ist_auch_weg_wenn_die_ablage_scheitert(abo):
    """Am alten Stand rot: das unlink stand erst nach der Ablage."""
    abo.ablage_scheitert = True
    with pytest.raises(HTTPException):
        _auftrag()
    assert not abo.bilder[0].exists()


def test_dienstmodus_loescht_ueber_den_wrapper(abo, monkeypatch, tmp_path):
    """Am alten Stand rot: apiai versuchte unlink selbst (am Kern ohne Recht, still)."""
    monkeypatch.setenv("API_AI_CLI_WRAPPER_DIR", str(tmp_path / "libexec"))
    monkeypatch.setenv("CODEX_RUN_AS_USER", "alex")
    monkeypatch.setenv("CODEX_TEXT_HOME", str(tmp_path / "codex-text"))
    (tmp_path / "codex-text").mkdir()
    monkeypatch.setenv("API_AI_CLI_ARBEIT", str(tmp_path / "arbeit"))
    monkeypatch.setenv("API_AI_CLI_EINGANG", str(tmp_path / "eingang"))
    from ai.services import cli_dienst
    monkeypatch.setattr(cli_dienst, "codex_konfig", lambda *a, **k: (None, None))
    aufrufe = []
    echt = subprocess.run

    def run(cmd, *a, **kw):
        if isinstance(cmd, list) and "bild-entfernen" in cmd:
            aufrufe.append(list(cmd))
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")
        return echt(cmd, *a, **kw)
    monkeypatch.setattr(subprocess, "run", run)
    abo.ablage_scheitert = True
    with pytest.raises(HTTPException):
        _auftrag()
    assert aufrufe == [["sudo", "-n", "-u", "alex", str(tmp_path / "libexec" / "codex-als-alex"),
                        "bild-entfernen", str(abo.bilder[0].parent)]]   # seit #7529 der Lauf-Ordner


# --- Wrapper: bild-entfernen ------------------------------------------------

def _funktion(datei, fn):
    s = (REPO / "deploy" / "apiai" / datei).read_text()
    m = re.search(rf"^{fn}\(\) \{{\n.*?^\}}\n", s, re.S | re.M)
    assert m, f"{fn} fehlt in {datei}"
    return m.group(0)


def test_beide_wrapper_entfernen_mit_derselben_funktion():
    assert _funktion("codex-als-alex", "bild_entfernen") == _funktion("codex-als-dienst", "bild_entfernen")


@pytest.fixture
def wrapper(tmp_path):
    from test_7521_abo_bild_privat import _wrapper_kopie
    p, text, haupt = _wrapper_kopie(tmp_path)
    (text / "generated_images" / "01a2-thread").mkdir(parents=True)
    return p, text, haupt


def _weg(p, *args):
    return subprocess.run([str(p), "bild-entfernen", *args], capture_output=True, text=True)


def test_wrapper_entfernt_genau_das_bild(wrapper):
    p, text, _ = wrapper
    bild = text / "generated_images" / "01a2-thread" / "exec-1.png"
    nachbar = text / "generated_images" / "01a2-thread" / "exec-2.png"
    bild.write_bytes(PNG)
    nachbar.write_bytes(PNG)
    r = _weg(p, str(bild))
    assert r.returncode == 0, r.stderr
    assert not bild.exists() and nachbar.exists()
    assert _weg(p, str(bild)).returncode == 0      # schon weg: nichts zu tun


@pytest.mark.parametrize("art", ["sitzung", "haupt", "punkte", "verweis", "zwei_pfade", "ordner"])
def test_wrapper_entfernt_nichts_ausserhalb(wrapper, art):
    p, text, haupt = wrapper
    ziel = {"sitzung": text / "sessions" / "r.jsonl", "haupt": haupt / "generated_images" / "x" / "a.png",
            "punkte": text / "sessions" / "s.png", "verweis": haupt / "geheim.png",
            "zwei_pfade": text / "generated_images" / "01a2-thread" / "a.png",
            "ordner": text / "generated_images" / "01a2-thread" / "unter" / "a.png"}[art]
    ziel.parent.mkdir(parents=True, exist_ok=True)
    ziel.write_bytes(PNG)
    if art == "punkte":
        arg = str(text / "generated_images" / "01a2-thread" / ".." / ".." / "sessions" / "s.png")
        r = _weg(p, arg)
    elif art == "verweis":
        link = text / "generated_images" / "01a2-thread" / "link.png"
        link.symlink_to(ziel)
        r = _weg(p, str(link))
        assert link.is_symlink()
    elif art == "zwei_pfade":
        r = _weg(p, str(ziel), str(ziel))
    else:
        r = _weg(p, str(ziel))
    assert r.returncode == 64, (art, r.returncode, r.stderr)
    assert ziel.exists()


# --- Ganzer Weg fuer ein privates Konto (Abnahme N17) ------------------------

from test_6701_i21_privat import INHABERIN, _verschluesselt_fuer_inhaberin, storage  # noqa: F401,E402


def test_privater_auftrag_verschluesselt_bei_der_inhaberin_und_nichts_bleibt(storage, monkeypatch, tmp_path):
    """REST /ai/genimage, Abo-Weg, privates Konto: codex mit --ephemeral, Ablage
    verschluesselt im Namen der Inhaberin, danach liegt im Codex-Heim nichts mehr.
    Am Stand mit Sperre (113e7c8) rot: 403 privat_weg_nicht_verfuegbar."""
    from fastapi.testclient import TestClient
    import main
    from ai.routes import text_ai_routes as t
    from ai.services import jwt_pruefung
    haupt = tmp_path / "codex"
    haupt.mkdir()
    (haupt / "auth.json").write_text("{}")
    monkeypatch.setenv("CODEX_HOME", str(haupt))
    monkeypatch.delenv("CODEX_TEXT_HOME", raising=False)
    monkeypatch.delenv("CODEX_RUN_AS_USER", raising=False)
    monkeypatch.delenv("API_AI_CLI_WRAPPER_DIR", raising=False)
    laeufe, homes = [], []

    def fake_run(cmd, env=None, timeout=None, cwd=None, input=None, phasen=None):
        laeufe.append(list(cmd))
        home = Path(env["CODEX_HOME"])
        homes.append(home)
        d = home / "generated_images" / "01a2-thread"
        d.mkdir(parents=True, exist_ok=True)
        (d / "exec-1.png").write_bytes(gross)
        return types.SimpleNamespace(returncode=0, stdout=_antwort(d / "exec-1.png"), stderr="")
    monkeypatch.setattr(t, "_run_cli_with_pgid", fake_run)
    import io
    from PIL import Image
    puffer = io.BytesIO()
    Image.new("RGB", (1024, 1024), "white").save(puffer, "PNG")
    gross = puffer.getvalue()
    tok = {"type": "agent", "sub": "agent:PrivatAgent", "agent_name": "PrivatAgent",
           "owner_email": INHABERIN, "privat": True}
    monkeypatch.setattr(jwt_pruefung, "pruefen", lambda a: tok if a else None)
    monkeypatch.setattr(jwt_pruefung, "claims_oder_none", lambda a: tok if a else None)
    r = TestClient(main.app).post("/ai/genimage", headers={"Authorization": "Bearer tok"},
                                  json={"prompt": "ein Kreis", "route": "subscription"})
    assert r.status_code == 200, r.text
    assert len(laeufe) == 1 and "--ephemeral" in laeufe[0]
    assert len(storage.uploads) == 1
    _verschluesselt_fuer_inhaberin(storage.uploads[0])
    reste = [p for p in homes[0].rglob("*") if p.is_file() and p.name != "auth.json"]
    assert reste == [], reste
