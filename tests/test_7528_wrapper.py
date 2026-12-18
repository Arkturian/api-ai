"""#7528: Der Kundenlauf setzt die Wrapper vor dem Neustart der api-ai.

Der echte Fehler: Mit #151 ruft die api-ai `codex-als-dienst <konto> bild-entfernen <pfad>`. Die Wrapper unter
/usr/local/libexec/api-ai setzte im Kundenlauf aber nur `dienstbenutzer.py einrichten`, als letzter, opt-in
Schritt nach dem Neustart (API_AI_BENUTZER, Vorgabe aus). Auf einer Box im Dienstmodus (neoit) blieb der alte
Wrapper, er lehnte den neuen Befehl ab, und `pruefen` war rot (Wrapper ungleich Vorlage).

`dienstbenutzer.py wrapper` setzt nur die vorhandenen Wrapper neu und nur im Dienstmodus. Attrappen-Box aus
test_6832, kein echter Dienst.
"""
import subprocess

import pytest

from test_6832_dienstbenutzer import REPO, UNIT, _box, baum, db  # noqa: F401


@pytest.fixture
def box(tmp_path, monkeypatch):
    return _box(tmp_path / "box", monkeypatch)


@pytest.fixture
def im_dienst(box):
    box.d.einrichten()
    box.d.umschalten("verschieben")
    return box


def _wrapper(b, name):
    return b.w / "usr/local/libexec/api-ai" / name


def test_alter_wrapper_wird_durch_den_dieses_stands_ersetzt(im_dienst):
    b = im_dienst
    _wrapper(b, "codex-als-dienst").write_bytes(b"#!/bin/bash\n# alter Stand ohne bild-entfernen\n")
    assert not all(p[0] for p in b.d.pruefen())          # so stand neoit nach einem Lauf ohne Wrapper
    assert b.d.wrapper_setzen() == ["codex-als-dienst"]
    neu = _wrapper(b, "codex-als-dienst")
    assert neu.read_bytes() == (REPO / "deploy/apiai/codex-als-dienst").read_bytes()
    assert b"bild-entfernen)" in neu.read_bytes()
    assert neu.stat().st_mode & 0o777 == 0o755
    assert all(p[0] for p in b.d.pruefen())


def test_agy_wrapper_nur_wenn_er_schon_liegt(im_dienst):
    b = im_dienst
    assert not _wrapper(b, "agy-als-dienst").exists()
    b.d.wrapper_setzen()
    assert not _wrapper(b, "agy-als-dienst").exists(), "wrapper legt nichts an, was einrichten anlegt"


def test_ohne_dienstmodus_aendert_sich_nichts(box):
    box.d.einrichten()                                  # Wrapper liegen, die Unit laeuft aber noch als root
    _wrapper(box, "codex-als-dienst").write_bytes(b"alt")
    vorher = baum(box.w)
    with pytest.raises(db.Abgelehnt):
        box.d.wrapper_setzen()
    assert baum(box.w) == vorher


def test_fehlender_codex_wrapper_im_dienstmodus_ist_ein_fehler(im_dienst):
    b = im_dienst
    _wrapper(b, "codex-als-dienst").unlink()
    with pytest.raises(db.Gescheitert):
        b.d.wrapper_setzen()
    assert not _wrapper(b, "codex-als-dienst").exists()


def test_befehlszeile_kennt_den_schritt():
    a = db._argumente(["wrapper", "--unit", UNIT, "--app", "/opt/agentos/api-ai"])
    assert a.schritt == "wrapper"


# --- Rueckweg: der neue Wrapper vertraegt den alten Code ------------------------------------------

ALTE_AUFRUFE = [  # was api-ai 840f561 an codex-als-dienst gibt (cli_dienst.codex_befehl / codex_konfig)
    ["haupt", "text", "exec", "--json", "--ephemeral", "--skip-git-repo-check", "-s", "read-only", "-"],
    ["haupt", "konfig"],
]


@pytest.mark.parametrize("args", ALTE_AUFRUFE)
def test_neuer_wrapper_nimmt_die_aufrufe_des_alten_codes(tmp_path, args):
    """Geht update_one zurueck, bleibt der neue Wrapper stehen. Er muss den alten Code weiter bedienen."""
    s = (REPO / "deploy/apiai/codex-als-dienst").read_text()
    konten = tmp_path / "konten"
    (konten / "haupt").mkdir(parents=True)
    for alt, neu in (("exec env -i", "echo START env -i"),):
        assert s.count(alt) >= 1
        s = s.replace(alt, neu)
    import re
    s, n = re.subn(r"^KONTEN=.*$", f"KONTEN={konten}", s, count=1, flags=re.M)
    assert n == 1
    p = tmp_path / "codex-als-dienst"
    p.write_text(s)
    p.chmod(0o755)
    r = subprocess.run([str(p), *args], input="x", capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
