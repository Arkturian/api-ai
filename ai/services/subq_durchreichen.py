"""OpenAI-kompatibler Durchreicher zu SubQ fuer Agenten (#6129, Cloud ac08793a).

Ein codex-Agent haengt mit `model_provider` (base_url `…/ai/subq/v1`) an der
api-ai. Der SubQ-Schluessel bleibt hier (Projekt 62: Kundenagenten halten keine
Anbieterschluessel). Es gelten dieselben Grenzen wie bei `/ai/subq`
(subq_text): Monatsdeckel, Reservierung des Hoechstbetrags vor dem Aufruf,
Berichtigung danach, Buchung im Kostenbuch.

Der Rumpf geht nach der Pruefung unveraendert an SubQ, ebenso die Antwort
(auch als SSE-Strom). Eingegriffen wird nur an drei Stellen:
- fehlt die Ausgabegrenze, setzt sie der Dienst (sonst ist der Hoechstbetrag offen);
- bei Chat mit Strom fordert er die Nutzung im letzten Stueck an (`include_usage`);
- Fehler von SubQ gehen ohne Anbietertext zurueck, nur Status und `code`;
- bei Responses werden Werkzeug-Namensraeume (codex: MCP-Werkzeuge) flach gemacht
  und in der Antwort zurueckuebersetzt (subq_namensraum, Schalter SUBQ_NAMENSRAUM_FLACH).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, Optional, Tuple

import httpx
from fastapi import HTTPException

from ai.services import subq_namensraum as nr
from ai.services import subq_text as sq

logger = logging.getLogger(__name__)

ARTEN = {"chat": "/chat/completions", "responses": "/responses"}
# Feld der Ausgabegrenze je Art
GRENZFELD = {"chat": "max_tokens", "responses": "max_output_tokens"}


def openai_fehler(status: int, code: str, nachricht: str, typ: str = "subq_error") -> HTTPException:
    """Fehler in OpenAI-Form, damit codex ihn lesen kann."""
    return HTTPException(status_code=status, detail={"error": {"message": nachricht, "type": typ, "code": code}})


@dataclass
class Vorbereitet:
    art: str
    rumpf: Dict[str, Any]
    modell: str
    strom: bool
    reservierung: Any


def vorbereiten(art: str, rumpf: Any) -> Tuple[Dict[str, Any], str, bool, float]:
    """Prueft den Rumpf und setzt die Ausgabegrenze. Liefert (rumpf, modell, strom, hoechstbetrag)."""
    if not isinstance(rumpf, dict):
        raise openai_fehler(422, "invalid_body", "JSON-Objekt erwartet")
    modell = str(rumpf.get("model") or sq.VORGABE_MODELL).strip()
    if modell not in sq.PREISE:
        raise openai_fehler(422, "model_not_allowed",
                            f"Modell nicht freigegeben, erlaubt: {', '.join(sorted(sq.PREISE))}")
    rumpf = dict(rumpf)
    rumpf["model"] = modell
    if "temperature" in rumpf and rumpf["temperature"] not in (None, 1, 1.0):
        raise openai_fehler(422, "temperature_fixed", "SubQ Savant laeuft nur mit temperature 1")
    feld = GRENZFELD[art]
    if art == "chat" and rumpf.get("max_completion_tokens") is not None and rumpf.get("max_tokens") is None:
        # SubQ verlangt max_tokens (Doku), codex kann das neuere Feld schicken.
        rumpf["max_tokens"] = rumpf.pop("max_completion_tokens")
    grenze = rumpf.get(feld)
    if grenze is None:
        grenze = sq.VORGABE_AUSGABE_TOKENS
        rumpf[feld] = grenze
    if not isinstance(grenze, int) or isinstance(grenze, bool) or grenze < 1:
        raise openai_fehler(422, "invalid_max_tokens", f"{feld} muss eine ganze Zahl >= 1 sein")
    if grenze > sq.MAX_AUSGABE_TOKENS:
        raise openai_fehler(422, "max_tokens_too_large", f"{feld} hoechstens {sq.MAX_AUSGABE_TOKENS}")
    strom = bool(rumpf.get("stream"))
    if art == "chat" and strom:
        so = dict(rumpf.get("stream_options") or {})
        so["include_usage"] = True
        rumpf["stream_options"] = so
    zeichen = len(json.dumps(rumpf, ensure_ascii=False))
    if zeichen > sq.MAX_EINGABE_ZEICHEN:
        raise openai_fehler(422, "input_too_large", f"Anfrage hoechstens {sq.MAX_EINGABE_ZEICHEN} Zeichen")
    return rumpf, modell, strom, sq.hoechstbetrag(modell, zeichen, grenze)


def nutzung_kosten(art: str, modell: str, usage: Dict[str, Any]) -> Tuple[float, int, int]:
    """(usd, tokens_ein, tokens_aus) aus der Nutzung von Chat bzw. Responses."""
    if art == "chat":
        ein, aus = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
    else:
        ein, aus = int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)
    preis_ein, preis_aus = sq.PREISE[modell]
    return (ein * preis_ein + aus * preis_aus) / 1_000_000.0, ein, aus


def nutzung_aus_ereignis(art: str, daten: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Nutzung aus einem SSE-Ereignis, sonst None."""
    if art == "chat":
        u = daten.get("usage")
        return u if isinstance(u, dict) else None
    if daten.get("type") in ("response.completed", "response.incomplete"):
        u = (daten.get("response") or {}).get("usage")
        return u if isinstance(u, dict) else None
    return None


class SseLeser:
    """Liest die Nutzung mit, ohne den Strom zu veraendern."""

    def __init__(self, art: str):
        self.art = art
        self.puffer = b""
        self.usage: Optional[Dict[str, Any]] = None

    def futter(self, stueck: bytes) -> None:
        self.puffer += stueck
        while b"\n\n" in self.puffer:
            ereignis, self.puffer = self.puffer.split(b"\n\n", 1)
            for zeile in ereignis.split(b"\n"):
                if not zeile.startswith(b"data:"):
                    continue
                inhalt = zeile[5:].strip()
                if not inhalt or inhalt == b"[DONE]":
                    continue
                try:
                    daten = json.loads(inhalt)
                except ValueError:
                    continue
                if isinstance(daten, dict):
                    u = nutzung_aus_ereignis(self.art, daten)
                    if u:
                        self.usage = u


def _buchen(modell: str, usd: float, ein: int, aus: int, aufrufer: Optional[str], ergebnis: str) -> None:
    from ai.services import kostenbuch as kb
    kb.buchen(anbieter="subq", art="geld", modell=modell, usd=usd, tokens_ein=ein, tokens_aus=aus,
              genauigkeit="geschaetzt", aufrufer=aufrufer, ergebnis=ergebnis)


def _fehler_aus_antwort(status: int, roh: bytes) -> HTTPException:
    try:
        f = json.loads(roh).get("error") or {}
    except (ValueError, AttributeError):
        f = {}
    code = str(f.get("code") or "")[:60] if isinstance(f, dict) else ""
    logger.warning("subq-durchreichen: SubQ %s code=%s", status, code or "-")
    if status in (402, 429):
        return openai_fehler(429, code or "rate_limited",
                             "SubQ: Guthaben erschoepft" if status == 402 else "SubQ: Ratenbegrenzung")
    if status in (401, 403):
        return openai_fehler(502, "subq_key_rejected", f"SubQ hat den Schluessel abgelehnt ({status})")
    if status in (400, 404, 413, 422):
        return openai_fehler(status, code or "invalid_request", f"SubQ hat die Anfrage abgelehnt ({code or status})")
    return openai_fehler(502, code or "upstream_error", f"SubQ nicht verfuegbar ({status})")


async def senden(art: str, rumpf_roh: Any, aufrufer: Optional[str]):
    """Fuehrt den Aufruf aus. Liefert (status, json) ohne Strom bzw. (status, async-iterator) mit Strom."""
    import asyncio
    zuordnung: nr.Zuordnung = {}
    if art == "responses" and isinstance(rumpf_roh, dict) and nr.eingeschaltet():
        rumpf_roh, zuordnung = nr.anfrage_flach(rumpf_roh)
        if zuordnung:
            logger.info("subq-durchreichen: %d Werkzeuge aus Namensraeumen flach", len(zuordnung))
    rumpf, modell, strom, hoechst = vorbereiten(art, rumpf_roh)
    key = sq.schluessel()
    if not key:
        raise openai_fehler(403, "provider_not_configured", "SubQ ist auf dieser Instanz nicht eingerichtet")
    try:
        r = await asyncio.to_thread(sq.reservieren, hoechst)
    except HTTPException as e:
        d = e.detail if isinstance(e.detail, dict) else {}
        raise openai_fehler(e.status_code, str(d.get("grund") or d.get("error") or "kontingent"),
                            "SubQ: Monatsdeckel erreicht" if e.status_code == 429 else "SubQ: Deckel ungueltig")
    client = sq._client()
    try:
        anfrage = client.build_request("POST", f"{sq.basis_url()}{ARTEN[art]}", json=rumpf,
                                       headers={"Authorization": f"Bearer {key}"})
        antwort = await client.send(anfrage, stream=True)
    except httpx.TimeoutException:
        await client.aclose()
        await asyncio.to_thread(sq.behalten, r)
        raise openai_fehler(504, "timeout", "SubQ: Zeitueberschreitung")
    except httpx.HTTPError as exc:
        await client.aclose()
        await asyncio.to_thread(sq.stornieren if isinstance(exc, httpx.ConnectError) else sq.behalten, r)
        raise openai_fehler(502, "network_error", "SubQ: Netzfehler")

    if antwort.status_code != 200:
        roh = await antwort.aread()
        await antwort.aclose()
        await client.aclose()
        await asyncio.to_thread(sq.behalten if antwort.status_code >= 500 else sq.stornieren, r)
        raise _fehler_aus_antwort(antwort.status_code, roh)

    if not strom:
        try:
            roh = await antwort.aread()
        finally:
            await antwort.aclose()
            await client.aclose()
        try:
            daten = json.loads(roh)
            usage = daten.get("usage") if isinstance(daten, dict) else None
        except ValueError:
            daten, usage = None, None
        if not isinstance(usage, dict):
            await asyncio.to_thread(sq.behalten, r)
            _buchen(modell, r.usd, 0, 0, aufrufer, "fehler")
            if daten is None:
                raise openai_fehler(502, "unreadable_response", "SubQ: Antwort unlesbar")
            return 200, nr.antwort_zurueck(daten, zuordnung)
        usd, ein, aus = nutzung_kosten(art, modell, usage)
        await asyncio.to_thread(sq.abrechnen, r, usd)
        _buchen(modell, usd, ein, aus, aufrufer, "ok")
        return 200, nr.antwort_zurueck(daten, zuordnung)

    leser = SseLeser(art)
    umschreiber = nr.SseUmschreiber(zuordnung) if zuordnung else None

    async def strom_geben() -> AsyncIterator[bytes]:
        try:
            async for stueck in antwort.aiter_bytes():
                leser.futter(stueck)
                if umschreiber is None:
                    yield stueck
                    continue
                fertig = umschreiber.futter(stueck)
                if fertig:
                    yield fertig
            if umschreiber is not None:
                rest = umschreiber.rest()
                if rest:
                    yield rest
        finally:
            await antwort.aclose()
            await client.aclose()
            # Synchron: bei Abbruch durch den Client laeuft kein to_thread mehr zuverlaessig.
            if leser.usage:
                usd, ein, aus = nutzung_kosten(art, modell, leser.usage)
                sq.abrechnen(r, usd)
                _buchen(modell, usd, ein, aus, aufrufer, "ok")
            else:
                sq.behalten(r)   # Ende ohne Nutzung: Hoechstbetrag bleibt gebucht
                _buchen(modell, r.usd, 0, 0, aufrufer, "fehler")

    return 200, strom_geben()
