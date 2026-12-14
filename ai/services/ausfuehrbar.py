"""Welche Dienstwege fuehrt api-ai fuer Kunden-Mandanten auf dieser Instanz aus? (#4571, I8)

GET /ai/wege/ausfuehrbar?dienst=<dienst> liefert je Wegart, ob api-ai sie hier ausfuehrt.
cloud-api (`GET /api/dienstwege/optionen`) verschneidet das mit Pool-Mitgliedschaft,
Zugang und Schluessel und zeigt dem Menschen je Option `verfuegbar` oder `gesperrt` mit Grund.

Die Antwort entsteht aus denselben Quellen, mit denen api-ai prueft, nie aus einer eigenen
Anzeige-Liste:
- `mandant_wege.urteil` (alle POST /ai/* ausser /ai/verarbeitung): nur `weg: pool`,
  mit Tagesdeckel `mandant_wege.pool_deckel`; jeder andere Weg 503 `weg_nicht_auf_dem_kern`.
- `verarbeitung.mandant_weg` (/ai/verarbeitung, Dienste `VERARBEITUNG_DIENSTE`): `pool`
  (dann gilt KI_VERARBEITUNG) und `api` mit einem Anbieter aus `KUNDEN_ANBIETER`.

Ein Weg, den die Antwort nicht nennt, fuehrt api-ai nicht aus (der Aufrufer sperrt ihn).
"""
from __future__ import annotations

from typing import Optional

from ai.services import mandant_wege, verarbeitung

#: Wegarten des Zugangsregisters (cloud-api `wegarten`), die api-ai kennt.
WEGARTEN = ("pool", "api", "abo", "lokal", "knoten")


def dienste() -> tuple:
    """Alle Dienste, die api-ai fuer Kunden-Mandanten prueft, in fester Reihenfolge."""
    gesehen: list = []
    for _, d in mandant_wege.DIENST_JE_PFAD:
        if d not in gesehen:
            gesehen.append(d)
    for d in verarbeitung.VERARBEITUNG_DIENSTE:
        if d not in gesehen:
            gesehen.append(d)
    return tuple(gesehen)


def _nicht(weg: str, grund: str) -> dict:
    return {"weg": weg, "status": "nicht_ausfuehrbar", "grund": grund}


def ausfuehrbar(dienst: str) -> Optional[dict]:
    """None: unbekannter Dienst. Sonst {dienst, wege: [...]} fuer alle WEGARTEN."""
    if dienst not in dienste():
        return None
    ueber_verarbeitung = dienst in verarbeitung.VERARBEITUNG_DIENSTE
    wege = []
    for weg in WEGARTEN:
        if weg == "pool":
            # #6584: nur Pools, die diesen Dienst tragen; ein Pool mit Pfad-Umfang steht unter `umfang`
            pools, umfang = [], {}
            for name, u in mandant_wege.betreiber_freigaben().items():
                if u is None or dienst in u:
                    pools.append(name)
                elif any(x.startswith("/") and mandant_wege.dienst_fuer(x) == dienst for x in u):
                    pools.append(name)
                    umfang[name] = [x for x in u if x.startswith("/") and mandant_wege.dienst_fuer(x) == dienst]
            eintrag = {"weg": "pool", "status": "ausfuehrbar", "pools": pools}
            if umfang:
                eintrag["umfang"] = umfang
            if not ueber_verarbeitung:
                eintrag["deckel_tag"] = mandant_wege.pool_deckel(dienst)
            wege.append(eintrag)
        elif weg == "api" and ueber_verarbeitung and verarbeitung.KUNDEN_ANBIETER:
            wege.append({"weg": "api", "status": "ausfuehrbar", "anbieter": list(verarbeitung.KUNDEN_ANBIETER),
                         "bedingung": "tresor_verweis_und_deckel_des_mandanten",
                         "pfad": "/ai/verarbeitung"})
        else:
            wege.append(_nicht(weg, "weg_nicht_auf_dem_kern"))
    return {"dienst": dienst, "wege": wege}
