#!/usr/bin/env python3
"""Kennwort-Gegenprobe fuer die Heime der CLIs (#7537, #7521). Als root am Kern, taeglich per Timer.

    kanarie_cli_heime.py pflanzen   ruft agy und codex genau wie der Dienst auf (ueber die Wrapper,
                                    Prompt nur ueber stdin), mit einem frischen Kennwort im Auftrag, und
                                    zaehlt gleich danach, in wie vielen Dateien es steht
    kanarie_cli_heime.py pruefen    sucht das Kennwort nach den Aufraeumlaeufen (mind. 20 min spaeter)
                                    in jeder Datei unter den Heimen; Ergebnis nach STAND (JSON)

Anlass: agy legte zu jeder Unterhaltung eine Vorschau in cache/conversation_metadata.json ab, die
kein Aufraeumen kannte (#7537, 6790 Eintraege); codex legte Sitzungen ab (#7521). Beides fiel erst
bei einer Suche von Hand auf. Diese Probe findet auch die naechste neue Ablage eines CLI-Updates.

Ausgegeben werden nur Pfade relativ zum Heim und Zaehler, nie Dateiinhalte. Das Kennwort steht
nur in STAND_KENNWORT (root 0600) und wird nach `pruefen` geloescht.

Ergebnis: `fund`, `nicht_belegt` oder `sauber`. Nichts zu finden belegt nur etwas, wenn vorher etwas da war
(Cloud-Security 38813: agy brach mit 3 ab, trotzdem stand „sauber“ da). agy legt immer ab, also zaehlen dort
die Fundstellen gleich nach dem Aufruf. codex legt mit --ephemeral nichts ab, dort zaehlt der Rueckgabewert 0.

Exit: 0 sauber, oder nicht belegt und noch keine MELDEN_AB Laeufe in Folge; 1 Kennwort gefunden; 2 Probe nicht
moeglich (z. B. nichts gepflanzt); 3 seit mindestens MELDEN_AB Laeufen in Folge nicht belegt. Alles ausser 0
meldet die Unit ueber OnFailure (dienst-gescheitert-melden@).
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

LIBEXEC = "/usr/local/libexec/api-ai"
HEIME = {"agy": "/var/lib/apiai-agy", "codex": "/var/lib/api-ai-cli"}
ARBEIT = "/var/lib/api-ai-cli/arbeit"
STAND = "/var/lib/api-ai/kanarie_cli_heime.json"
STAND_KENNWORT = "/var/lib/api-ai-sicherung/kanarie_kennwort"
MIN_WARTEN_S = 20 * 60           # agy-verlauf-aufraeumen: alle 5 min, was aelter als 10 min ist
AGY_MODELL = os.getenv("KANARIE_AGY_MODELL", "gemini-4-carbon-medium")
MAX_DATEI = 512 * 1024 * 1024
MELDEN_AB = 3                    # ein einzelner gescheiterter Aufruf ist kein Befund

Lauf = Callable[..., subprocess.CompletedProcess]


def _codex_text_args() -> List[str]:
    """Dieselben Schalter wie ein Textaufruf des Dienstes (ohne Werkzeuge, --ephemeral)."""
    from ai.routes.text_ai_routes import CODEX_NUR_TEXT, CODEX_OHNE_WERKZEUGE
    return list(CODEX_OHNE_WERKZEUGE) + list(CODEX_NUR_TEXT)


def befehle(arbeitsdir: str) -> Dict[str, List[str]]:
    return {
        "agy": ["sudo", "-n", "-u", "apiai-agy", f"{LIBEXEC}/agy-als-dienst",
                "--output-format", "json", "--sandbox", "--model", AGY_MODELL],
        "codex": ["sudo", "-n", "-u", "alex", f"{LIBEXEC}/codex-als-alex", "text", "exec", "--json",
                  "--skip-git-repo-check", "-s", "read-only", "-C", arbeitsdir, *_codex_text_args(), "-"],
    }


def _kennwort_schreiben(datei: str, inhalt: Dict[str, object]) -> None:
    fd = os.open(datei, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(inhalt, f)


def pflanzen(lauf: Lauf = subprocess.run, kennwort_datei: str = STAND_KENNWORT, arbeit: str = ARBEIT,
             uhr: Callable[[], float] = time.time, heime: Dict[str, str] = HEIME) -> Dict[str, dict]:
    """Je CLI: Rueckgabewert, feste Fehlerart (nie ihr Text) und Zahl der Dateien mit dem Kennwort."""
    from ai.services.log_ohne_inhalt import fehlerart
    kennwort = "KANARIE" + secrets.token_hex(8)
    merken: Dict[str, object] = {"kennwort": kennwort, "gepflanzt": uhr()}
    _kennwort_schreiben(kennwort_datei, merken)      # vor dem Aufruf: auch nach einem Abbruch wird gesucht
    anweisung = f"Antworte nur mit OK. Probe {kennwort}"
    arbeitsdir = lauf(["sudo", "-n", "-u", "apiai", "mktemp", "-d", f"{arbeit}/kanarie-XXXXXX"],
                      capture_output=True, text=True, timeout=10).stdout.strip()
    laeufe: Dict[str, dict] = {}
    try:
        lauf(["sudo", "-n", "-u", "apiai", "chmod", "2750", arbeitsdir], capture_output=True, timeout=10)
        for name, cmd in befehle(arbeitsdir).items():
            try:
                r = lauf(cmd, input=anweisung, capture_output=True, text=True, timeout=300)
                rc, grund = r.returncode, None if r.returncode == 0 else fehlerart(f"{r.stderr or ''}{r.stdout or ''}")
            except (OSError, subprocess.TimeoutExpired) as e:
                rc, grund = None, type(e).__name__
            # Gleich jetzt, bevor ein Aufraeumen laeuft: auch ein gescheiterter Aufruf legt meist etwas ab.
            laeufe[name] = {"rc": rc, "grund": grund, "abgelegt": len(suchen(kennwort, {name: heime[name]})[name])}
        _kennwort_schreiben(kennwort_datei, {**merken, "laeufe": laeufe})
    finally:
        if arbeitsdir.startswith(f"{arbeit}/kanarie-"):
            lauf(["sudo", "-n", "-u", "apiai", "rm", "-rf", "--", arbeitsdir], capture_output=True, timeout=10)
    return laeufe


def belegt(name: str, lauf: Optional[dict]) -> bool:
    """Sagt ein leeres Suchergebnis fuer diese CLI etwas aus?"""
    if not lauf:
        return False
    return lauf["rc"] == 0 if name == "codex" else lauf["abgelegt"] > 0


def _ohne_beleg(stand: str, heime: Dict[str, str], laeufe: Dict[str, dict]) -> Dict[str, int]:
    """Je CLI ohne Beleg: der wievielte Lauf in Folge. Gezaehlt wird ueber den vorigen Stand weiter."""
    try:
        with open(stand) as f:
            vorher = json.load(f).get("ohne_beleg") or {}
    except (OSError, ValueError, AttributeError):
        vorher = {}
    return {n: int(vorher.get(n, 0)) + 1 for n in heime if not belegt(n, laeufe.get(n))}


def suchen(kennwort: str, heime: Dict[str, str]) -> Dict[str, List[str]]:
    """Pfade (relativ zum Heim) aller Dateien, die das Kennwort enthalten. Verweisen wird nicht gefolgt."""
    nadel = kennwort.encode()
    funde: Dict[str, List[str]] = {}
    for name, wurzel in heime.items():
        treffer = []
        for ordner, unter, dateien in os.walk(wurzel, followlinks=False):
            for d in dateien:
                p = os.path.join(ordner, d)
                try:
                    # Cloud-release 37933: am offenen Deskriptor pruefen. O_NOFOLLOW gegen einen inzwischen
                    # gesetzten Verweis, O_NONBLOCK gegen eine Pipe, die das Lesen sonst festhielte.
                    fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
                except OSError:
                    continue
                try:
                    st = os.fstat(fd)
                    if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_DATEI:
                        continue
                    f, fd = os.fdopen(fd, "rb"), -1      # ab hier schliesst `with`
                    with f:
                        rest = b""
                        while True:
                            stueck = f.read(1 << 20)
                            if not stueck:
                                break
                            if nadel in rest + stueck:
                                treffer.append(os.path.relpath(p, wurzel))
                                break
                            rest = stueck[-len(nadel):]
                except OSError:
                    continue
                finally:
                    if fd >= 0:
                        os.close(fd)
        funde[name] = sorted(treffer)
    return funde


def pruefen(heime: Dict[str, str] = HEIME, kennwort_datei: str = STAND_KENNWORT, stand: str = STAND,
            uhr: Callable[[], float] = time.time, min_warten_s: float = MIN_WARTEN_S) -> int:
    try:
        with open(kennwort_datei) as f:
            gepflanzt = json.load(f)
    except (OSError, ValueError):
        print("kanarie: nichts gepflanzt", file=sys.stderr)
        return 2
    if uhr() - float(gepflanzt["gepflanzt"]) < min_warten_s:
        print("kanarie: zu frueh, die Aufraeumlaeufe sind noch nicht durch", file=sys.stderr)
        return 2
    funde = suchen(gepflanzt["kennwort"], heime)
    os.unlink(kennwort_datei)
    anzahl = sum(len(v) for v in funde.values())
    laeufe = gepflanzt.get("laeufe") or {}
    offen = _ohne_beleg(stand, heime, laeufe)
    ergebnis = "fund" if anzahl else "nicht_belegt" if offen else "sauber"
    bericht = {"zeit": uhr(), "ergebnis": ergebnis, "anzahl": anzahl, "pfade": funde, "laeufe": laeufe,
               "ohne_beleg": offen}
    with tempfile.NamedTemporaryFile("w", dir=os.path.dirname(stand), delete=False) as f:
        json.dump(bericht, f)
        tmp = f.name
    os.chmod(tmp, 0o644)
    os.replace(tmp, stand)
    print(f"kanarie: {ergebnis}, {anzahl} Datei(en)" + (f": {json.dumps(funde)}" if anzahl else "")
          + f", Laeufe {json.dumps(laeufe)}" + (f", ohne Beleg in Folge {json.dumps(offen)}" if offen else ""))
    rc = 1 if anzahl else 3 if any(n >= MELDEN_AB for n in offen.values()) else 0
    if rc:
        print("kanarie: bitte an AiApi geben (#7537)")
    return rc


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("schritt", choices=("pflanzen", "pruefen"))
    a = p.parse_args(argv)
    if os.geteuid() != 0:
        print("nur als root", file=sys.stderr)
        return 2
    if a.schritt == "pflanzen":
        print(f"kanarie: gepflanzt {json.dumps(pflanzen())}")
        return 0
    return pruefen()


if __name__ == "__main__":
    sys.exit(main())
