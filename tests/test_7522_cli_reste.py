"""#7522 (Projekt 39/I28): Bildkopien im CLI-Eingang blieben nach einem Abbruch liegen.

Der echte Fehler: Im Dienstmodus kopieren `bilder_fuer_codex_benutzer` und
`_agy_bilder_uebergeben` Bilder nach `/var/lib/api-ai-cli/eingang`, Arbeitsordner
entstehen unter `arbeit/`. Nach einem harten Abbruch blieb die Kopie liegen; am Kern
lagen am 18.12. noch 16 JPG vom 22.11., obwohl der Takt seit 02.12. taeglich lief,
denn er kannte diese Ordner nicht.

Ein Durchgang nimmt jetzt weg, was dort aelter als 1 h ist, Dateien wie Ordner.
Was ein laufender Auftrag gerade braucht, ist juenger: Die laengste Laufzeit eines
CLI-Aufrufs ist 600 s (agentisch) bzw. 420 s (Abo-Bild am Kern) plus 60 s Warten auf
einen Platz.
"""
import os
import time

import pytest


@pytest.fixture
def dienst(monkeypatch, tmp_path):
    wurzel = tmp_path / "api-ai-cli"
    eingang, arbeit = wurzel / "eingang", wurzel / "arbeit"
    eingang.mkdir(parents=True)
    arbeit.mkdir()
    monkeypatch.setenv("API_AI_CLI_WRAPPER_DIR", str(tmp_path / "libexec"))
    monkeypatch.setenv("API_AI_CLI_EINGANG", str(eingang))
    monkeypatch.setenv("API_AI_CLI_ARBEIT", str(arbeit))
    monkeypatch.setenv("API_STATE_DIR", str(tmp_path / "staat"))
    monkeypatch.setenv("CLI_HOME", str(tmp_path / "home"))
    return eingang, arbeit


def _alt(p, sekunden):
    t = time.time() - sekunden
    os.utime(p, (t, t))
    return p


def test_alte_kopie_im_eingang_ist_nach_einem_durchgang_weg(dienst):
    from ai.services import aufraeum_takt as at
    eingang, _ = dienst
    alt = eingang / "ailoc_alt.jpg"
    alt.write_bytes(b"\xff\xd8")
    _alt(alt, 30 * 86400)
    at.durchgang(auftraege=lambda: 0)
    assert not alt.exists()


def test_alter_arbeitsordner_ist_weg_samt_inhalt(dienst):
    from ai.services import aufraeum_takt as at
    _, arbeit = dienst
    d = arbeit / "codex-imagegen-abgebrochen"
    d.mkdir()
    ref = d / "referenz.png"
    ref.write_bytes(b"\x89PNG")
    _alt(ref, 2 * 3600)
    _alt(d, 2 * 3600)
    at.durchgang(auftraege=lambda: 0)
    assert not d.exists()


def test_laufender_auftrag_behaelt_seine_dateien(dienst):
    """Laenger als jeder Aufruf laeuft (15 min > 600 s + 60 s), aber juenger als 1 h."""
    from ai.services import aufraeum_takt as at
    eingang, arbeit = dienst
    kopie = eingang / "ailoc_laeuft.jpg"
    kopie.write_bytes(b"\xff\xd8")
    _alt(kopie, 15 * 60)
    d = arbeit / "codex-imagegen-laeuft"
    d.mkdir()
    (d / "referenz.png").write_bytes(b"\x89PNG")
    _alt(d, 2 * 3600)   # Ordner alt, Inhalt frisch: bleibt
    at.durchgang(auftraege=lambda: 0)
    assert kopie.exists() and d.exists()
    assert at.VISION_MAX_ALTER_S > 600 + 60 and at.VISION_MAX_ALTER_S > 420 + 60


def test_verweise_werden_nicht_verfolgt(dienst, tmp_path):
    from ai.services import aufraeum_takt as at
    eingang, _ = dienst
    draussen = tmp_path / "draussen"
    draussen.mkdir()
    fremd = draussen / "fremd.jpg"
    fremd.write_bytes(b"x")
    _alt(fremd, 30 * 86400)
    link = eingang / "link"
    link.symlink_to(draussen)
    at.durchgang(auftraege=lambda: 0)
    assert fremd.exists()


def test_ohne_dienstmodus_keine_cli_ordner(monkeypatch):
    from ai.services import aufraeum_takt as at
    monkeypatch.delenv("API_AI_CLI_WRAPPER_DIR", raising=False)
    assert at.cli_ordner() == []
