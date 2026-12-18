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
    monkeypatch.delenv("CODEX_RUN_AS_USER", raising=False)   # #7529: kein echter Wrapper-Aufruf im Test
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


# --- ReviewCodex 37930: Wurzeln, Lesefehler ---------------------------------

@pytest.mark.parametrize("welcher", ["eingang", "arbeit"])
def test_wurzel_als_verweis_wird_nicht_betreten(dienst, tmp_path, caplog, welcher):
    from ai.services import aufraeum_takt as at
    wurzel = dict(zip(("eingang", "arbeit"), dienst))[welcher]
    ziel = tmp_path / "aufbewahrt"
    ziel.mkdir()
    behalten = ziel / "behalten.jpg"
    behalten.write_bytes(b"x")
    _alt(behalten, 2 * 3600)
    wurzel.rmdir()
    wurzel.symlink_to(ziel, target_is_directory=True)
    with caplog.at_level("WARNING", logger="api-ai.aufraeumen"):
        at.durchgang(auftraege=lambda: 0)
    assert behalten.exists()
    # Cloud-release 37933: gemeldet, nicht still ausgelassen, ohne Pfad
    assert [r.getMessage() for r in caplog.records if "Verweis" in r.getMessage()] == [
        "aufraeumen: CLI-Ordner ist ein Verweis, nicht betreten"]
    assert all(str(ziel) not in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("name", ["EINGANG", "ARBEIT"])
def test_keine_wurzel_ausserhalb_eines_absoluten_unterordners(dienst, monkeypatch, name):
    from pathlib import Path
    from ai.services import aufraeum_takt as at
    monkeypatch.setenv("API_AI_CLI_" + name, "/")
    assert all(p.is_absolute() and p != Path("/") for p in at.cli_ordner())
    assert len(at.cli_ordner()) == 1


@pytest.mark.parametrize("fehler", ["lstat", "scandir"])
def test_lesefehler_laesst_den_ordner_stehen(dienst, monkeypatch, caplog, fehler):
    """Ein einmaliger Lesefehler darf einen alten Ordner mit frischer Datei nicht wegnehmen."""
    from pathlib import Path
    from ai.services import aufraeum_takt as at
    _, arbeit = dienst
    alt = arbeit / "codex-imagegen-alt"
    alt.mkdir()
    frisch = alt / "referenz.png"
    frisch.write_bytes(b"x")
    _alt(frisch, 15)
    _alt(alt, 2 * 3600)
    echt = getattr(os, fehler)
    ziel = frisch if fehler == "lstat" else alt
    versuche = []

    def einmal(p, *a, **kw):
        if not versuche and isinstance(p, (str, Path)) and Path(p) == ziel:
            versuche.append(p)
            raise OSError("Lesefehler")
        return echt(p, *a, **kw)
    monkeypatch.setattr(os, fehler, einmal)
    with caplog.at_level("WARNING", logger="api-ai.aufraeumen"):
        at.durchgang(auftraege=lambda: 0)
    assert versuche and frisch.exists()
    hinweise = [r.getMessage() for r in caplog.records if "nicht lesbar" in r.getMessage()]
    assert hinweise == ["aufraeumen: Eintrag nicht lesbar, bleibt bis zum naechsten Durchgang (OSError)"]
    assert all(str(alt) not in r.getMessage() and "referenz" not in r.getMessage() for r in caplog.records)


def test_unlesbare_wurzel_bricht_den_durchgang_nicht_ab(dienst, monkeypatch, caplog):
    """Cloud-release 37933: ein Fehler bei iterdir an der Wurzel brach den ganzen Durchgang ab."""
    from pathlib import Path
    from ai.services import aufraeum_takt as at
    eingang, arbeit = dienst
    alt = arbeit / "codex-imagegen-alt"
    alt.mkdir()
    _alt(alt, 2 * 3600)
    echt = Path.iterdir

    def iterdir(self):
        if self == eingang:
            raise PermissionError("nein")
        return echt(self)
    monkeypatch.setattr(Path, "iterdir", iterdir)
    with caplog.at_level("WARNING", logger="api-ai.aufraeumen"):
        ergebnis = at.durchgang(auftraege=lambda: 0)
    assert ergebnis["cli_reste"] == 1 and not alt.exists()
    assert "aufraeumen: CLI-Ordner nicht lesbar (PermissionError)" in [r.getMessage() for r in caplog.records]


def test_loeschfehler_nennt_keinen_namen(dienst, monkeypatch, caplog):
    """Cloud-release 37933: p.name aus der Warnung."""
    from ai.services import aufraeum_takt as at
    eingang, _ = dienst
    alt = eingang / "ailoc_geheimname.jpg"
    alt.write_bytes(b"x")
    _alt(alt, 30 * 86400)

    def unlink(self, *a, **kw):
        raise PermissionError("nein")
    from pathlib import Path
    monkeypatch.setattr(Path, "unlink", unlink)
    with caplog.at_level("WARNING", logger="api-ai.aufraeumen"):
        at.durchgang(auftraege=lambda: 0)
    meldungen = [r.getMessage() for r in caplog.records]
    assert "aufraeumen: Eintrag nicht geloescht (PermissionError)" in meldungen
    assert not any("geheimname" in m for m in meldungen)
