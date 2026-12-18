"""#7529 (Projekt 39/I28, Nachpruefung zu #7521): Bilder abgebrochener Abo-Auftraege.

Der echte Fehler: Das finally mit dem Entfernen begann erst, nachdem der Bildpfad gelesen und
geprueft war. Bei Zeitablauf, fehlender Pfadzeile oder einem Fehler von codex blieb das schon
erzeugte Bild unter generated_images liegen, ein zweites Bild immer. Es verschwand erst mit dem
`aufraeumen` des Wrappers, nach 2 h und nur beim naechsten Textaufruf.

Jetzt entfernt ein finally um den ganzen Aufruf den Ordner genau dieses Laufs. Er heisst wie die
Lauf-Kennung (thread_id aus `thread.started`, am echten CLI gemessen 18.12.). Ein gleichzeitiger
Auftrag behaelt seinen Ordner. Der Takt stoesst zusaetzlich das Aufraeumen des Wrappers an.
"""
import asyncio
import base64
import json
import os
import subprocess
import time
import types
from pathlib import Path

import pytest
from fastapi import HTTPException

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
LAUF = "01a28a58-114d-7122-ac57-a8df2d0be035"
ANDERER = "01a28a58-a8b0-71c3-9964-b3cfa2f3ced4"


def test_phasen_merken_die_lauf_kennung():
    from ai.routes.text_ai_routes import _jsonl_phasen
    zeilen = [(0.5, json.dumps({"type": "thread.started", "thread_id": LAUF})),
              (1.0, json.dumps({"type": "turn.started"}))]
    assert _jsonl_phasen(zeilen)["lauf"] == LAUF
    for boese in ("../x", "abc", "01A2/../..", 7):
        z = [(0.1, json.dumps({"type": "thread.started", "thread_id": boese}))]
        assert "lauf" not in _jsonl_phasen(z)


def _antwort(pfad):
    return json.dumps({"type": "item.completed",
                       "item": {"type": "agent_message", "text": json.dumps({"path": str(pfad)})}}) + "\n"


@pytest.fixture
def abo(monkeypatch, tmp_path):
    from ai.routes import text_ai_routes as t
    from ai.clients import storage_client
    haupt = tmp_path / "codex"
    haupt.mkdir()
    (haupt / "auth.json").write_text("{}")
    monkeypatch.setenv("CODEX_HOME", str(haupt))
    for v in ("CODEX_TEXT_HOME", "CODEX_RUN_AS_USER", "API_AI_CLI_WRAPPER_DIR"):
        monkeypatch.delenv(v, raising=False)
    st = types.SimpleNamespace(fall="ok", home=None)

    def fake_run(cmd, env=None, timeout=None, cwd=None, input=None, phasen=None):
        home = Path(env["CODEX_HOME"])
        st.home = home
        d = home / "generated_images" / LAUF
        d.mkdir(parents=True, exist_ok=True)
        (d / "exec-1.png").write_bytes(PNG)
        phasen["lauf"] = LAUF                      # wie _mit_phasen_warten, auch vor dem Zeitablauf
        if st.fall == "zeit":
            raise subprocess.TimeoutExpired(cmd, timeout)
        if st.fall == "ohne_pfad":
            return types.SimpleNamespace(returncode=0, stdout=_antwort("")[:0] + json.dumps(
                {"type": "item.completed", "item": {"type": "agent_message", "text": "kein Pfad"}}) + "\n", stderr="")
        if st.fall == "fehler":
            return types.SimpleNamespace(returncode=1, stdout=json.dumps(
                {"type": "turn.failed", "error": {"message": "kaputt"}}) + "\n", stderr="")
        if st.fall == "zwei":
            (d / "exec-2.png").write_bytes(PNG)
        return types.SimpleNamespace(returncode=0, stdout=_antwort(d / "exec-1.png"), stderr="")

    async def ablage(**kw):
        return types.SimpleNamespace(id=4242, file_url="https://s/4242")
    monkeypatch.setattr(t, "_run_cli_with_pgid", fake_run)
    monkeypatch.setattr(storage_client, "save_file_and_record", ablage)
    return st


def _auftrag():
    from ai.services import codex_imagegen as ci
    return asyncio.run(ci.generate_with_codex_imagegen(prompt="ein Kreis", collection_id="c", link_id=None))


@pytest.mark.parametrize("fall,status", [("zeit", 504), ("ohne_pfad", 502), ("fehler", 502), ("zwei", None)])
def test_lauf_ordner_ist_nach_jedem_ausgang_weg(abo, fall, status):
    abo.fall = fall
    if status:
        with pytest.raises(HTTPException) as e:
            _auftrag()
        assert e.value.status_code == status
    else:
        assert _auftrag()["id"] == 4242
    assert not (abo.home / "generated_images" / LAUF).exists()


def test_gleichzeitiger_auftrag_behaelt_seinen_ordner(abo, tmp_path):
    """Ein anderer Lauf legt gerade sein Bild ab; unser Lauf scheitert. Nur unser Ordner geht."""
    anderer = tmp_path / "codex-text" / "generated_images" / ANDERER
    anderer.mkdir(parents=True)
    (anderer / "exec-9.png").write_bytes(PNG)
    abo.fall = "zeit"
    with pytest.raises(HTTPException):
        _auftrag()
    assert abo.home == tmp_path / "codex-text"
    assert (anderer / "exec-9.png").exists()
    assert not (abo.home / "generated_images" / LAUF).exists()


def test_dienstmodus_entfernt_den_lauf_ordner_ueber_den_wrapper(abo, monkeypatch, tmp_path):
    monkeypatch.setenv("API_AI_CLI_WRAPPER_DIR", str(tmp_path / "libexec"))
    monkeypatch.setenv("CODEX_RUN_AS_USER", "alex")
    monkeypatch.setenv("CODEX_TEXT_HOME", str(tmp_path / "codex-text"))
    monkeypatch.setenv("API_AI_CLI_ARBEIT", str(tmp_path / "arbeit"))
    monkeypatch.setenv("API_AI_CLI_EINGANG", str(tmp_path / "eingang"))
    (tmp_path / "codex-text").mkdir()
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
    abo.fall = "zeit"
    with pytest.raises(HTTPException):
        _auftrag()
    assert aufrufe == [["sudo", "-n", "-u", "alex", str(tmp_path / "libexec" / "codex-als-alex"),
                        "bild-entfernen", str(tmp_path / "codex-text" / "generated_images" / LAUF)]]


# --- Wrapper ------------------------------------------------------------------------------------

@pytest.fixture
def wrapper(tmp_path):
    from test_7521_abo_bild_privat import _wrapper_kopie
    p, text, haupt = _wrapper_kopie(tmp_path)
    (text / "generated_images").mkdir(parents=True)
    return p, text, haupt


def _w(p, *args):
    return subprocess.run([str(p), *args], capture_output=True, text=True)


def test_wrapper_entfernt_den_ganzen_lauf_ordner(wrapper):
    p, text, _ = wrapper
    lauf = text / "generated_images" / LAUF
    lauf.mkdir()
    (lauf / "exec-1.png").write_bytes(PNG)
    (lauf / "exec-2.png").write_bytes(PNG)
    anderer = text / "generated_images" / ANDERER
    anderer.mkdir()
    (anderer / "exec-9.png").write_bytes(PNG)
    r = _w(p, "bild-entfernen", str(lauf))
    assert r.returncode == 0, r.stderr
    assert not lauf.exists() and (anderer / "exec-9.png").exists()


@pytest.mark.parametrize("art", ["unterordner", "verweis_drin", "zweiter_name", "wurzel", "haupt"])
def test_wrapper_lehnt_fremdes_im_lauf_ordner_ab(wrapper, art):
    p, text, haupt = wrapper
    lauf = text / "generated_images" / LAUF
    lauf.mkdir()
    bild = lauf / "exec-1.png"
    bild.write_bytes(PNG)
    ziel = lauf
    if art == "unterordner":
        (lauf / "tief").mkdir()
    elif art == "verweis_drin":
        (lauf / "link").symlink_to(haupt / "auth.json")
    elif art == "zweiter_name":
        os.link(bild, text / "zweitname.png")
    elif art == "wurzel":
        ziel = text / "generated_images"
    else:
        ziel = haupt
    r = _w(p, "bild-entfernen", str(ziel))
    assert r.returncode == 64, (art, r.stderr)
    assert bild.exists() and (haupt / "auth.json").exists()


def test_wrapper_aufraeumen_fuer_den_takt(wrapper):
    p, text, _ = wrapper
    alt = text / "generated_images" / LAUF / "exec-1.png"
    alt.parent.mkdir()
    alt.write_bytes(PNG)
    t = time.time() - 3 * 3600
    os.utime(alt, (t, t))
    r = _w(p, "aufraeumen")
    assert r.returncode == 0 and "START" not in r.stdout, r.stderr
    assert not alt.exists()
    assert _w(p, "aufraeumen", "x").returncode == 64


def test_beide_wrapper_haben_dieselbe_funktion():
    from test_7521_n17_bild_weg import _funktion
    assert _funktion("codex-als-alex", "bild_entfernen") == _funktion("codex-als-dienst", "bild_entfernen")


def test_takt_stoesst_das_aufraeumen_des_wrappers_an(monkeypatch, tmp_path):
    from ai.services import aufraeum_takt as at
    monkeypatch.setenv("API_AI_CLI_WRAPPER_DIR", str(tmp_path / "libexec"))
    monkeypatch.setenv("CODEX_RUN_AS_USER", "alex")
    monkeypatch.delenv("API_AI_CODEX_KONTEN", raising=False)
    aufrufe = []

    def run(cmd, *a, **kw):
        aufrufe.append(list(cmd))
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(subprocess, "run", run)
    assert at.codex_heim_aufraeumen() == 1
    assert aufrufe == [["sudo", "-n", "-u", "alex", str(tmp_path / "libexec" / "codex-als-alex"), "aufraeumen"]]
    monkeypatch.delenv("API_AI_CLI_WRAPPER_DIR")
    assert at.codex_heim_aufraeumen() == 0 and len(aufrufe) == 1
