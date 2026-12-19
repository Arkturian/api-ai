"""#7537: Vorschautexte bei agy und die Kennwort-Gegenprobe der CLI-Heime.

Der echte Fehler: agy legt zu jeder Unterhaltung Titel und Vorschau in
cache/conversation_metadata.json ab (am Kern 6790 Eintraege seit 22.11., bis 497 Zeichen).
agy-verlauf-aufraeumen.sh kannte cache/ nicht. Gemessen 18.12. am echten CLI: agy startet ohne
die Datei wie vorher und legt sie neu an; ein Auftrag mit Kennwort landete in brain/,
conversations/ und conversation_summaries.db.

Das Skript laeuft hier echt, in tmp_path, mit pgrep als Attrappe. Die Gegenprobe
(tools/kanarie_cli_heime.py) laeuft mit einer Attrappe fuer sudo/CLIs.
"""
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SKRIPT = REPO / "deploy/apiai/agy-verlauf-aufraeumen.sh"
sys.path.insert(0, str(REPO / "tools"))


def _heim(tmp_path, agy_laeuft):
    h = tmp_path / "agy" / ".gemini" / "antigravity-cli"
    (h / "cache").mkdir(parents=True)
    (h / "cache" / "conversation_metadata.json").write_text('{"x": {"summary": {"Preview": "Auftrag"}}}')
    (h / "cache" / "last_conversations.json").write_text("[]")
    (h / "cache" / "default_project_id.txt").write_text("p")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "pgrep").write_text(f"#!/bin/sh\nexit {0 if agy_laeuft else 1}\n")
    (bin_ / "pgrep").chmod(0o755)
    env = {**os.environ, "AGY_HOME": str(tmp_path / "agy"), "PATH": f"{bin_}:{os.environ['PATH']}"}
    r = subprocess.run(["bash", str(SKRIPT)], env=env, capture_output=True, text=True)
    return h, r


def test_vorschauen_im_cache_sind_nach_einem_lauf_weg(tmp_path):
    """Am alten Stand rot: cache/ war dem Skript unbekannt."""
    h, r = _heim(tmp_path, agy_laeuft=False)
    assert r.returncode == 0, r.stderr
    assert not (h / "cache" / "conversation_metadata.json").exists()
    assert not (h / "cache" / "last_conversations.json").exists()
    assert (h / "cache" / "default_project_id.txt").exists(), "nur die beiden Dateien mit Inhalten"


def test_laeuft_agy_bleibt_der_cache_stehen(tmp_path):
    h, r = _heim(tmp_path, agy_laeuft=True)
    assert r.returncode == 0, r.stderr
    assert (h / "cache" / "conversation_metadata.json").exists()


# --- Kennwort-Gegenprobe ---------------------------------------------------------------------------

import kanarie_cli_heime as kh  # noqa: E402


def _heime(tmp_path):
    heime = {n: str(tmp_path / n) for n in ("agy", "codex")}
    for h in heime.values():
        os.makedirs(h)
    return heime


def test_pflanzen_gibt_das_kennwort_nur_ueber_stdin(tmp_path):
    aufrufe = []

    def lauf(cmd, **kw):
        aufrufe.append((list(cmd), kw.get("input")))
        aus = f"{tmp_path}/arbeit/kanarie-abc\n" if "mktemp" in cmd else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=aus, stderr="")
    datei = tmp_path / "kennwort"
    ergebnis = kh.pflanzen(lauf=lauf, kennwort_datei=str(datei), arbeit=str(tmp_path / "arbeit"),
                           heime=_heime(tmp_path))
    kennwort = json.loads(datei.read_text())["kennwort"]
    assert stat.S_IMODE(datei.stat().st_mode) == 0o600
    assert {n: e["rc"] for n, e in ergebnis.items()} == {"agy": 0, "codex": 0}
    cli = [(c, i) for c, i in aufrufe if any("als-" in t for t in c)]
    assert [c[4] for c, _ in cli] == [f"{kh.LIBEXEC}/agy-als-dienst", f"{kh.LIBEXEC}/codex-als-alex"]
    assert all(kennwort in i for _, i in cli)
    assert not any(kennwort in t for c, _ in aufrufe for t in c), "nie als Argument (sudo schreibt argv ins Journal)"
    codex = cli[1][0]
    assert "--ephemeral" in codex and codex[codex.index("-C") + 1] == f"{tmp_path}/arbeit/kanarie-abc"
    assert ["sudo", "-n", "-u", "apiai", "rm", "-rf", "--", f"{tmp_path}/arbeit/kanarie-abc"] in [c for c, _ in aufrufe]


GUT = {"agy": {"rc": 0, "grund": None, "abgelegt": 6}, "codex": {"rc": 0, "grund": None, "abgelegt": 0}}


def _gepflanzt(tmp_path, kennwort="KANARIEabc123", vor_s=3600, laeufe=GUT):
    datei = tmp_path / "kennwort"
    datei.write_text(json.dumps({"kennwort": kennwort, "gepflanzt": time.time() - vor_s, "laeufe": laeufe}))
    return datei


def test_pruefen_findet_das_kennwort_und_nennt_nur_pfade(tmp_path, capsys):
    agy, codex = tmp_path / "agy", tmp_path / "codex"
    (agy / ".gemini" / "cache").mkdir(parents=True)
    (agy / ".gemini" / "cache" / "conversation_metadata.json").write_text('{"Preview": "Probe KANARIEabc123 Text"}')
    codex.mkdir()
    (codex / "sauber.txt").write_text("nichts")
    stand = tmp_path / "stand.json"
    rc = kh.pruefen(heime={"agy": str(agy), "codex": str(codex)}, kennwort_datei=str(_gepflanzt(tmp_path)),
                    stand=str(stand))
    assert rc == 1
    bericht = json.loads(stand.read_text())
    assert bericht["ergebnis"] == "fund" and bericht["pfade"] == {"agy": [".gemini/cache/conversation_metadata.json"],
                                                                  "codex": []}
    assert "Probe" not in capsys.readouterr().out, "nie Inhalte"
    assert not (tmp_path / "kennwort").exists()


def test_pruefen_sauber_und_verweise_werden_nicht_verfolgt(tmp_path):
    agy, draussen = tmp_path / "agy", tmp_path / "draussen"
    agy.mkdir()
    draussen.mkdir()
    (draussen / "x").write_text("KANARIEabc123")
    (agy / "link").symlink_to(draussen / "x")
    (agy / "ordnerlink").symlink_to(draussen, target_is_directory=True)
    stand = tmp_path / "stand.json"
    assert kh.pruefen(heime={"agy": str(agy)}, kennwort_datei=str(_gepflanzt(tmp_path)), stand=str(stand)) == 0
    assert json.loads(stand.read_text())["ergebnis"] == "sauber"


def test_pruefen_zu_frueh_oder_ohne_pflanzen(tmp_path):
    assert kh.pruefen(heime={}, kennwort_datei=str(tmp_path / "fehlt"), stand=str(tmp_path / "s")) == 2
    assert kh.pruefen(heime={}, kennwort_datei=str(_gepflanzt(tmp_path, vor_s=60)), stand=str(tmp_path / "s")) == 2


def test_kennwort_ueber_eine_stueckgrenze(tmp_path, monkeypatch):
    agy = tmp_path / "agy"
    agy.mkdir()
    kennwort = "KANARIEabc123"
    (agy / "gross.bin").write_bytes(b"x" * ((1 << 20) - 5) + kennwort.encode())
    assert kh.suchen(kennwort, {"agy": str(agy)}) == {"agy": ["gross.bin"]}


def test_pipe_haelt_die_suche_nicht_fest(tmp_path, monkeypatch):
    """Cloud-release 37933: Wird zwischen Pruefung und Oeffnen aus einer Datei eine Pipe (oder steht
    die Pruefung daneben), darf open() nicht blockieren. Nachgestellt: isfile luegt fuer die Pipe.
    Am alten Stand haengt die Suche (rot), neu laeuft sie durch."""
    import threading
    agy = tmp_path / "agy"
    agy.mkdir()
    os.mkfifo(agy / "pipe")
    (agy / "treffer.txt").write_text("KANARIEabc123")
    echt = os.path.isfile
    monkeypatch.setattr(os.path, "isfile", lambda p: True if str(p).endswith("pipe") else echt(p))
    ergebnis = {}
    t = threading.Thread(target=lambda: ergebnis.update(kh.suchen("KANARIEabc123", {"agy": str(agy)})), daemon=True)
    t.start()
    t.join(timeout=5)
    if t.is_alive():
        os.open(agy / "pipe", os.O_WRONLY | os.O_NONBLOCK)    # loest den haengenden Leser
        pytest.fail("Suche blieb an der Pipe haengen")
    assert ergebnis == {"agy": ["treffer.txt"]}


# --- Cloud-Security 38813: „sauber“ nur, wenn vorher etwas da war, und ein Befund erreicht jemanden ---------

def _agy_lauf(tmp_path, heime, rc, legt_ab, stderr=""):
    def lauf(cmd, **kw):
        if "mktemp" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{tmp_path}/arbeit/kanarie-abc\n", stderr="")
        if any("agy-als" in t for t in cmd):
            if legt_ab:
                Path(heime["agy"], "brain.txt").write_text(kw["input"])
            return subprocess.CompletedProcess(cmd, rc, stdout="", stderr=stderr)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    return lauf


def _ein_tag(tmp_path, heime, lauf):
    """pflanzen, Aufraeumen, pruefen 30 min spaeter."""
    datei, stand = tmp_path / "kennwort", tmp_path / "stand.json"
    kh.pflanzen(lauf=lauf, kennwort_datei=str(datei), arbeit=str(tmp_path / "arbeit"), heime=heime)
    Path(heime["agy"], "brain.txt").unlink(missing_ok=True)
    rc = kh.pruefen(heime=heime, kennwort_datei=str(datei), stand=str(stand), uhr=lambda: time.time() + 1800)
    return rc, json.loads(stand.read_text())


def test_gescheitert_und_nichts_abgelegt_ist_nicht_belegt(tmp_path, capsys):
    """Der echte Fall vom 19.12.: agy endete mit 3, gemeldet wurde „sauber“."""
    heime = _heime(tmp_path)
    lauf = _agy_lauf(tmp_path, heime, 3, False, stderr="Individual quota reached GEHEIMTEXT")
    rc, b = _ein_tag(tmp_path, heime, lauf)
    assert (rc, b["ergebnis"], b["ohne_beleg"]) == (0, "nicht_belegt", {"agy": 1})
    assert b["laeufe"]["agy"] == {"rc": 3, "grund": "kontingent", "abgelegt": 0}
    assert "GEHEIMTEXT" not in json.dumps(b) + capsys.readouterr().out, "nie Text der CLI"


def test_gescheitert_aber_abgelegt_belegt_die_probe(tmp_path):
    """Im Kontingent legt agy die Unterhaltung trotzdem an (18.12.: 6 Dateien)."""
    heime = _heime(tmp_path)
    rc, b = _ein_tag(tmp_path, heime, _agy_lauf(tmp_path, heime, 3, True))
    assert (rc, b["ergebnis"], b["ohne_beleg"], b["laeufe"]["agy"]["abgelegt"]) == (0, "sauber", {}, 1)


def test_mehrere_laeufe_ohne_beleg_werden_gemeldet_und_ein_beleg_setzt_zurueck(tmp_path):
    heime = _heime(tmp_path)
    ohne, mit = _agy_lauf(tmp_path, heime, 1, False), _agy_lauf(tmp_path, heime, 0, True)
    assert [_ein_tag(tmp_path, heime, ohne)[0] for _ in range(4)] == [0, 0, 3, 3]
    assert _ein_tag(tmp_path, heime, mit)[0] == 0
    assert _ein_tag(tmp_path, heime, ohne)[1]["ohne_beleg"] == {"agy": 1}


@pytest.mark.parametrize("laeufe,offen", [
    (None, {"agy": 1, "codex": 1}),                                         # pflanzen brach vorher ab
    ({**GUT, "codex": {"rc": 1, "grund": "anmeldung", "abgelegt": 0}}, {"codex": 1}),
])
def test_fehlender_oder_gescheiterter_lauf_gilt_nicht_als_sauber(tmp_path, laeufe, offen):
    stand = tmp_path / "stand.json"
    assert kh.pruefen(heime=_heime(tmp_path), kennwort_datei=str(_gepflanzt(tmp_path, laeufe=laeufe)), stand=str(stand)) == 0
    b = json.loads(stand.read_text())
    assert (b["ergebnis"], b["ohne_beleg"]) == ("nicht_belegt", offen)


@pytest.mark.parametrize("name", ["pflanzen", "pruefen"])
def test_ein_scheitern_der_unit_wird_gemeldet(name):
    text = (REPO / f"deploy/apiai/kanarie-cli-heime-{name}.service").read_text()
    assert "OnFailure=dienst-gescheitert-melden@%n.service" in text.split("[Service]")[0]
