"""Namensraeume der Responses-API fuer SubQ flach machen und zurueckuebersetzen (#6129).

codex (ab 0.177) schickt MCP-Werkzeuge gruppiert:
``{"type": "namespace", "name": "mcp__cloud", "tools": [{"type": "function", "name": "send_message", …}]}``.
SubQ uebergeht solche Eintraege still, das Modell sieht dann kein MCP-Werkzeug.
Auf dem Rueckweg fuehrt codex einen Aufruf nur aus, wenn ``function_call`` das
Feld ``namespace`` traegt (Cloud-worker, #5981 Kommentar 27271).

Dieses Modul hat keinen Zustand und kein Ein-/Ausgabe. Die Zuordnung
flacher Name -> (Namensraum, Name) entsteht je Anfrage aus deren ``tools``:
- Anfrage: ``tools`` flach, ``input`` (Aufrufe mit ``namespace``) flach, ``tool_choice`` flach;
- Antwort: Aufrufe, deren Name in der Zuordnung steht, bekommen wieder ``namespace`` und ``name``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

SCHALTER_ENV = "SUBQ_NAMENSRAUM_FLACH"
# Grenze der OpenAI-Werkzeugnamen; SubQ ist OpenAI-kompatibel.
MAX_NAME = 64
_GUELTIG = re.compile(r"^[A-Za-z0-9_-]+$")
# Ausgabe-Items, die einen Werkzeugaufruf mit Namen tragen
AUFRUF_TYPEN = ("function_call", "custom_tool_call")

# flacher Name -> (Namensraum, Name)
Zuordnung = Dict[str, Tuple[str, str]]


def eingeschaltet() -> bool:
    """Vorgabe an; nur ``aus``/``0``/``false``/``nein`` schaltet ab."""
    wert = (os.getenv(SCHALTER_ENV) or "an").strip().lower()
    return wert not in ("aus", "0", "false", "nein", "off")


def _roh_name(ns: str, name: str) -> str:
    return f"{ns}__{name}"


def _kurzname(ns: str, name: str) -> str:
    voll = _roh_name(ns, name)
    zeichen = hashlib.sha256(voll.encode("utf-8")).hexdigest()[:10]
    anfang = re.sub(r"[^A-Za-z0-9_-]", "_", voll)[: MAX_NAME - len(zeichen) - 1]
    return f"{anfang}_{zeichen}"


def flacher_name(ns: str, name: str, belegt: Optional[set] = None) -> str:
    """``<ns>__<name>``; zu lang, ungueltig oder schon belegt -> Kurzname mit Hash."""
    voll = _roh_name(ns, name)
    if len(voll) <= MAX_NAME and _GUELTIG.match(voll) and not (belegt and voll in belegt):
        return voll
    return _kurzname(ns, name)


def _tools_flach(tools: List[Any]) -> Tuple[List[Any], Zuordnung]:
    einfache = {t.get("name") for t in tools if isinstance(t, dict) and t.get("type") != "namespace"}
    belegt = {n for n in einfache if isinstance(n, str)}
    neu: List[Any] = []
    zuordnung: Zuordnung = {}
    for t in tools:
        if not (isinstance(t, dict) and t.get("type") == "namespace"):
            neu.append(t)
            continue
        ns = str(t.get("name") or "")
        for unter in t.get("tools") or []:
            if not isinstance(unter, dict) or not unter.get("name"):
                continue
            name = str(unter["name"])
            flach = flacher_name(ns, name, belegt)
            eintrag = dict(unter)
            eintrag["name"] = flach
            neu.append(eintrag)
            belegt.add(flach)
            zuordnung[flach] = (ns, name)
    return neu, zuordnung


def _aufruf_flach(item: Any, zurueck: Dict[Tuple[str, str], str]) -> Any:
    if not (isinstance(item, dict) and item.get("type") in AUFRUF_TYPEN and item.get("namespace")):
        return item
    ns, name = str(item["namespace"]), str(item.get("name") or "")
    neu = {k: v for k, v in item.items() if k != "namespace"}
    neu["name"] = zurueck.get((ns, name)) or flacher_name(ns, name)
    return neu


def _wahl_flach(wahl: Any, zurueck: Dict[Tuple[str, str], str]) -> Any:
    if not isinstance(wahl, dict):
        return wahl
    if wahl.get("namespace") and wahl.get("name"):
        ns, name = str(wahl["namespace"]), str(wahl["name"])
        neu = {k: v for k, v in wahl.items() if k != "namespace"}
        neu["type"] = "function" if wahl.get("type") in (None, "namespace") else wahl["type"]
        neu["name"] = zurueck.get((ns, name)) or flacher_name(ns, name)
        return neu
    if wahl.get("type") == "allowed_tools" and isinstance(wahl.get("tools"), list):
        neu = dict(wahl)
        neu["tools"] = [_wahl_flach(t, zurueck) for t in wahl["tools"]]
        return neu
    return wahl


def anfrage_flach(rumpf: Dict[str, Any]) -> Tuple[Dict[str, Any], Zuordnung]:
    """Flacht ``tools``, ``input`` und ``tool_choice`` ab. Ohne Namensraeume: Rumpf unveraendert, leere Zuordnung."""
    tools = rumpf.get("tools")
    hat_ns_tools = isinstance(tools, list) and any(
        isinstance(t, dict) and t.get("type") == "namespace" for t in tools)
    eingabe = rumpf.get("input")
    hat_ns_input = isinstance(eingabe, list) and any(
        isinstance(i, dict) and i.get("type") in AUFRUF_TYPEN and i.get("namespace") for i in eingabe)
    wahl = rumpf.get("tool_choice")
    hat_ns_wahl = isinstance(wahl, dict) and (bool(wahl.get("namespace")) or wahl.get("type") == "allowed_tools")
    if not (hat_ns_tools or hat_ns_input or hat_ns_wahl):
        return rumpf, {}
    neu = dict(rumpf)
    zuordnung: Zuordnung = {}
    if hat_ns_tools:
        neu["tools"], zuordnung = _tools_flach(tools)
    zurueck = {v: k for k, v in zuordnung.items()}
    if hat_ns_input:
        neu["input"] = [_aufruf_flach(i, zurueck) for i in eingabe]
    if hat_ns_wahl:
        neu["tool_choice"] = _wahl_flach(wahl, zurueck)
    return neu, zuordnung


def _item_zurueck(item: Any, zuordnung: Zuordnung) -> Tuple[Any, bool]:
    if not (isinstance(item, dict) and item.get("type") in AUFRUF_TYPEN):
        return item, False
    ziel = zuordnung.get(item.get("name"))
    if not ziel or item.get("namespace"):
        return item, False
    neu = dict(item)
    neu["namespace"], neu["name"] = ziel
    return neu, True


def _ausgabe_zurueck(ausgabe: Any, zuordnung: Zuordnung) -> Tuple[Any, bool]:
    if not isinstance(ausgabe, list):
        return ausgabe, False
    geaendert = False
    neu = []
    for item in ausgabe:
        i, g = _item_zurueck(item, zuordnung)
        neu.append(i)
        geaendert = geaendert or g
    return (neu, True) if geaendert else (ausgabe, False)


def antwort_zurueck(daten: Any, zuordnung: Zuordnung) -> Any:
    """Antwort ohne Strom: ``output[]`` zuruecknehmen."""
    if not zuordnung or not isinstance(daten, dict):
        return daten
    ausgabe, geaendert = _ausgabe_zurueck(daten.get("output"), zuordnung)
    if not geaendert:
        return daten
    neu = dict(daten)
    neu["output"] = ausgabe
    return neu


def ereignis_zurueck(daten: Any, zuordnung: Zuordnung) -> Tuple[Any, bool]:
    """Ein SSE-Ereignis: ``item`` und ``response.output[]`` zuruecknehmen. Liefert (daten, geaendert)."""
    if not zuordnung or not isinstance(daten, dict):
        return daten, False
    geaendert = False
    neu = daten
    if "item" in daten:
        item, g = _item_zurueck(daten["item"], zuordnung)
        if g:
            neu = dict(neu)
            neu["item"] = item
            geaendert = True
    antwort = daten.get("response")
    if isinstance(antwort, dict):
        ausgabe, g = _ausgabe_zurueck(antwort.get("output"), zuordnung)
        if g:
            neu = dict(neu)
            r = dict(antwort)
            r["output"] = ausgabe
            neu["response"] = r
            geaendert = True
    return neu, geaendert


class SseUmschreiber:
    """Schreibt einen SSE-Strom ereignisweise um. Unberuehrte Ereignisse bleiben Byte fuer Byte gleich."""

    def __init__(self, zuordnung: Zuordnung):
        self.zuordnung = zuordnung
        self.puffer = b""

    def _ereignis(self, roh: bytes) -> bytes:
        zeilen = roh.split(b"\n")
        geaendert = False
        neu = []
        for zeile in zeilen:
            if zeile.startswith(b"data:"):
                inhalt = zeile[5:].strip()
                if inhalt and inhalt != b"[DONE]":
                    try:
                        daten = json.loads(inhalt)
                    except ValueError:
                        daten = None
                    if daten is not None:
                        d, g = ereignis_zurueck(daten, self.zuordnung)
                        if g:
                            zeile = b"data: " + json.dumps(d, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                            geaendert = True
            neu.append(zeile)
        return b"\n".join(neu) if geaendert else roh

    def futter(self, stueck: bytes) -> bytes:
        """Nimmt Bytes an und gibt alle vollstaendigen Ereignisse (mit Trenner) zurueck."""
        self.puffer += stueck
        aus = []
        while b"\n\n" in self.puffer:
            ereignis, self.puffer = self.puffer.split(b"\n\n", 1)
            aus.append(self._ereignis(ereignis) + b"\n\n")
        return b"".join(aus)

    def rest(self) -> bytes:
        """Unvollstaendiger Rest am Stromende, unveraendert."""
        r, self.puffer = self.puffer, b""
        return r
