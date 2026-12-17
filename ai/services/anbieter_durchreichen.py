"""Anthropic-kompatibler Durchreicher fuer Agenten auf fremden Modellen (#7228).

Bruder von `/ai/subq/v1` (#6129): Ein Claude-Code-Agent, der ueber DeepSeek, MiniMax
oder Z.ai laeuft, setzt `ANTHROPIC_BASE_URL` auf `<api-ai>/ai/anbieter/<anbieter>` und
weist sich mit seinem eigenen Agenten-JWT aus (`apiKeyHelper`). Der Schluessel des
Anbieters bleibt hier (Projekt 62: Agenten halten keine Anbieterschluessel).

Es gilt der Monatsdeckel, den auch `/ai/deepseek` bzw. `/ai/m3` nutzen (derselbe
Kostenzaehler je Anbieter, `*_MONTHLY_BUDGET_EUR`). Ein Anbieter ohne Zaehler oder
ohne Schluessel laeuft nicht (fail-closed).

Der Rumpf geht nach der Pruefung unveraendert weiter, die Antwort auch (auch als
SSE-Strom, mit Werkzeugaufrufen). Eingegriffen wird nur an drei Stellen:
- fehlt `max_tokens`, setzt der Dienst eine Grenze;
- der Ausweis des Agenten geht nie zum Anbieter, nur dessen eigener Schluessel;
- Fehler des Anbieters gehen ohne seinen Text zurueck, nur Status und Art.

Gerechnet wird vorsichtig: Cache-Lesungen und -Schreibungen zaehlen zum vollen
Eingabepreis, bis ein Cache-Preis an der Quelle geprueft ist.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Dict, Optional, Tuple

import httpx
from fastapi import HTTPException

logger = logging.getLogger(__name__)

VORGABE_AUSGABE_TOKENS = 16000
MAX_AUSGABE_TOKENS = 128000
MAX_EINGABE_ZEICHEN = 4_000_000
TIMEOUT_S = 600.0


@dataclass(frozen=True)
class Anbieter:
    name: str
    basis_env: str
    basis_vorgabe: str
    key_env: str
    #: Modellname, wie der Agent ihn schickt -> Name im Kostenzaehler
    modelle: Dict[str, str]
    #: liefert den Kostenzaehler des Anbieters oder None (dann gesperrt)
    zaehler: Callable[[], Any]


def _deepseek():
    from ai.services.deepseek_cost_tracker import deepseek_cost_tracker
    return deepseek_cost_tracker


def _minimax():
    from ai.services.minimax_cost_tracker import minimax_cost_tracker
    return minimax_cost_tracker


def _kein_zaehler():
    return None


ANBIETER: Dict[str, Anbieter] = {
    "deepseek": Anbieter("deepseek", "DEEPSEEK_ANTHROPIC_BASE_URL", "https://api.deepseek.com/anthropic",
                         "DEEPSEEK_API_KEY",
                         {"deepseek-v4-pro": "deepseek-v4-pro", "deepseek-v4-flash": "deepseek-v4-flash"}, _deepseek),
    "minimax": Anbieter("minimax", "MINIMAX_ANTHROPIC_BASE_URL", "https://api.minimax.io/anthropic",
                        "MINIMAX_MULTIMODAL_API_KEY", {"MiniMax-M3": "minimax-m3"}, _minimax),
    # Z.ai: weder Schluessel noch Preis in der api-ai (17.12.2026); bleibt gesperrt, bis beides da ist.
    "zai": Anbieter("zai", "ZAI_ANTHROPIC_BASE_URL", "https://api.z.ai/api/anthropic",
                    "ZAI_API_KEY", {"glm-5.2": "glm-5.2"}, _kein_zaehler),
}

FEHLERART = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
             404: "not_found_error", 413: "request_too_large", 422: "invalid_request_error",
             429: "rate_limit_error", 500: "api_error", 502: "api_error", 503: "api_error",
             504: "api_error", 529: "overloaded_error"}


def fehler(status: int, nachricht: str, art: Optional[str] = None, code: Optional[str] = None) -> HTTPException:
    """Fehler in Anthropic-Form, damit Claude Code ihn lesen kann."""
    e: Dict[str, Any] = {"type": art or FEHLERART.get(status, "api_error"), "message": nachricht}
    if code:
        e["code"] = code
    return HTTPException(status_code=status, detail={"type": "error", "error": e})


def anbieter(name: str) -> Anbieter:
    a = ANBIETER.get(name)
    if a is None:
        raise fehler(404, f"Unbekannter Anbieter, erlaubt: {', '.join(sorted(ANBIETER))}", code="anbieter_unbekannt")
    return a


def _client() -> httpx.AsyncClient:
    """Ohne Umleitungen und ohne Proxy aus der Umgebung; Tests ersetzen den Transport."""
    return httpx.AsyncClient(timeout=TIMEOUT_S, follow_redirects=False, trust_env=False)


def basis_url(a: Anbieter) -> str:
    return (os.getenv(a.basis_env) or a.basis_vorgabe).rstrip("/")


def schluessel(a: Anbieter) -> Optional[str]:
    return (os.getenv(a.key_env) or "").strip() or None


def zaehler_pruefen(a: Anbieter):
    """Kostenzaehler des Anbieters; ohne Zaehler 403, bei erreichtem Deckel 429. Fail-closed."""
    z = a.zaehler()
    if z is None:
        raise fehler(403, f"{a.name} ist ueber diesen Weg nicht eingerichtet (kein Kostenzaehler)",
                     code="provider_not_configured")
    try:
        gesperrt = bool(z.should_block_request())
    except Exception as e:                                          # noqa: BLE001
        logger.warning("anbieter-durchreichen: Deckel %s unlesbar (%s)", a.name, type(e).__name__)
        raise fehler(503, f"{a.name}: Deckel nicht lesbar", code="deckel_unlesbar")
    if gesperrt:
        raise fehler(429, f"{a.name}: Monatsdeckel erreicht", code="monatsdeckel")
    return z


def vorbereiten(a: Anbieter, rumpf: Any) -> Tuple[Dict[str, Any], str, bool]:
    """Prueft den Rumpf und setzt die Ausgabegrenze. Liefert (rumpf, modell, strom)."""
    if not isinstance(rumpf, dict):
        raise fehler(400, "JSON-Objekt erwartet", code="invalid_body")
    modell = str(rumpf.get("model") or "").strip()
    if modell not in a.modelle:
        raise fehler(400, f"Modell nicht freigegeben, erlaubt: {', '.join(sorted(a.modelle))}",
                     code="model_not_allowed")
    rumpf = dict(rumpf)
    grenze = rumpf.get("max_tokens")
    if grenze is None:
        grenze = VORGABE_AUSGABE_TOKENS
        rumpf["max_tokens"] = grenze
    if not isinstance(grenze, int) or isinstance(grenze, bool) or grenze < 1:
        raise fehler(400, "max_tokens muss eine ganze Zahl >= 1 sein", code="invalid_max_tokens")
    if grenze > MAX_AUSGABE_TOKENS:
        raise fehler(400, f"max_tokens hoechstens {MAX_AUSGABE_TOKENS}", code="max_tokens_too_large")
    if len(json.dumps(rumpf, ensure_ascii=False)) > MAX_EINGABE_ZEICHEN:
        raise fehler(413, f"Anfrage hoechstens {MAX_EINGABE_ZEICHEN} Zeichen", code="input_too_large")
    return rumpf, modell, bool(rumpf.get("stream"))


def tokens(usage: Dict[str, Any]) -> Tuple[int, int]:
    """(ein, aus); Cache-Tokens zaehlen zur Eingabe (vorsichtig, voller Preis)."""
    def n(k):
        v = usage.get(k)
        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else 0
    ein = n("input_tokens") + n("cache_read_input_tokens") + n("cache_creation_input_tokens")
    return ein, n("output_tokens")


class SseLeser:
    """Liest die Nutzung mit, ohne den Strom zu veraendern. Anthropic verteilt sie:
    `message_start.message.usage` (Eingabe) und `message_delta.usage` (Ausgabe, kumuliert;
    manche Anbieter nennen dort auch die Eingabe). Es gilt je Feld der groesste Wert."""

    def __init__(self):
        self.puffer = b""
        self.usage: Dict[str, int] = {}
        self.fertig = False

    def _merken(self, u: Any) -> None:
        if isinstance(u, dict):
            for k, v in u.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    self.usage[k] = max(int(v), self.usage.get(k, 0))

    def futter(self, stueck: bytes) -> None:
        self.puffer += stueck.replace(b"\r\n", b"\n")
        while b"\n\n" in self.puffer:
            ereignis, self.puffer = self.puffer.split(b"\n\n", 1)
            for zeile in ereignis.split(b"\n"):
                if not zeile.startswith(b"data:"):
                    continue
                try:
                    daten = json.loads(zeile[5:].strip() or b"null")
                except ValueError:
                    continue
                if not isinstance(daten, dict):
                    continue
                typ = daten.get("type")
                if typ == "message_start":
                    self._merken((daten.get("message") or {}).get("usage"))
                elif typ == "message_delta":
                    self._merken(daten.get("usage"))
                elif typ == "message_stop":
                    self.fertig = True


def _fehler_aus_antwort(a: Anbieter, status: int, roh: bytes) -> HTTPException:
    try:
        f = json.loads(roh).get("error") or {}
        art = str(f.get("type") or "")[:60] if isinstance(f, dict) else ""
    except (ValueError, AttributeError):
        art = ""
    logger.warning("anbieter-durchreichen: %s %s type=%s", a.name, status, art or "-")
    if status in (401, 403):
        return fehler(502, f"{a.name} hat den Schluessel abgelehnt ({status})", "api_error", "provider_key_rejected")
    if status == 402:
        return fehler(429, f"{a.name}: Guthaben erschoepft", code="guthaben")
    if status in (400, 404, 413, 422, 429, 529):
        return fehler(status, f"{a.name} hat die Anfrage abgelehnt ({art or status})", art or None)
    return fehler(502, f"{a.name} nicht verfuegbar ({status})", "api_error", "upstream_error")


def _koepfe(key: str, eingang: Dict[str, str]) -> Dict[str, str]:
    """Nur der Schluessel des Anbieters und die Anthropic-Koepfe; der Ausweis des Agenten nie."""
    k = {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
         "anthropic-version": eingang.get("anthropic-version") or "2023-06-01"}
    if eingang.get("anthropic-beta"):
        k["anthropic-beta"] = eingang["anthropic-beta"]
    return k


def _buchen(z: Any, modell_zaehler: str, ein: int, aus: int, kontext: Optional[dict]) -> None:
    """Bucht ueber den Zaehler des Anbieters (Deckel und Kostenbuch), im Kontext des Aufrufs,
    damit Aufrufer und Mandant im Kostenbuch stehen, auch wenn der Strom spaeter endet."""
    from ai.services import aufruf
    marke = aufruf.KONTEXT.set(dict(kontext)) if kontext is not None else None
    try:
        z.track_text(modell_zaehler, ein, aus)
    except Exception as e:                                          # noqa: BLE001
        logger.error("anbieter-durchreichen: Buchung gescheitert (%s)", type(e).__name__)
    finally:
        if marke is not None:
            aufruf.KONTEXT.reset(marke)


def _fehlbuchung(a: Anbieter, modell: str, kontext: Optional[dict]) -> None:
    from ai.services import aufruf
    from ai.services import kostenbuch as kb
    marke = aufruf.KONTEXT.set(dict(kontext)) if kontext is not None else None
    try:
        kb.buchen(anbieter=a.name, art="geld", modell=modell, usd=0.0, genauigkeit="geschaetzt", ergebnis="fehler")
    finally:
        if marke is not None:
            aufruf.KONTEXT.reset(marke)


async def zaehlen(name: str, rumpf: Any, eingang: Dict[str, str]):
    """`/v1/messages/count_tokens`: ohne Buchung durchgereicht. (status, json)."""
    a = anbieter(name)
    key = schluessel(a)
    if not key:
        raise fehler(403, f"{a.name} ist auf dieser Instanz nicht eingerichtet", code="provider_not_configured")
    if not isinstance(rumpf, dict) or str(rumpf.get("model") or "") not in a.modelle:
        raise fehler(400, "Modell nicht freigegeben", code="model_not_allowed")
    async with _client() as client:
        try:
            r = await client.post(f"{basis_url(a)}/v1/messages/count_tokens", json=rumpf, headers=_koepfe(key, eingang))
        except httpx.HTTPError:
            raise fehler(502, f"{a.name}: Netzfehler", code="network_error")
    if r.status_code != 200:
        raise _fehler_aus_antwort(a, r.status_code, r.content)
    try:
        return 200, r.json()
    except ValueError:
        raise fehler(502, f"{a.name}: Antwort unlesbar", code="unreadable_response")


async def senden(name: str, rumpf_roh: Any, eingang: Dict[str, str], aufrufer: Optional[str] = None):
    """Fuehrt `/v1/messages` aus. (status, json) ohne Strom bzw. (status, async-iterator) mit Strom."""
    from ai.services import aufruf
    a = anbieter(name)
    key = schluessel(a)
    if not key:
        raise fehler(403, f"{a.name} ist auf dieser Instanz nicht eingerichtet", code="provider_not_configured")
    z = zaehler_pruefen(a)
    rumpf, modell, strom = vorbereiten(a, rumpf_roh)
    modell_zaehler = a.modelle[modell]
    kontext = aufruf.KONTEXT.get()
    kontext = dict(kontext) if isinstance(kontext, dict) else {}
    if aufrufer:
        # Gebucht wird auf den geprueften Agenten, nicht auf einen frei waehlbaren X-Agent-Name.
        kontext.update(aufrufer=aufrufer, quelle="jwt")
    client = _client()
    try:
        anfrage = client.build_request("POST", f"{basis_url(a)}/v1/messages", json=rumpf, headers=_koepfe(key, eingang))
        antwort = await client.send(anfrage, stream=True)
    except httpx.TimeoutException:
        await client.aclose()
        _fehlbuchung(a, modell, kontext)
        raise fehler(504, f"{a.name}: Zeitueberschreitung", code="timeout")
    except httpx.HTTPError:
        await client.aclose()
        raise fehler(502, f"{a.name}: Netzfehler", code="network_error")

    if antwort.status_code != 200:
        roh = await antwort.aread()
        await antwort.aclose()
        await client.aclose()
        raise _fehler_aus_antwort(a, antwort.status_code, roh)

    if not strom:
        try:
            roh = await antwort.aread()
        finally:
            await antwort.aclose()
            await client.aclose()
        try:
            daten = json.loads(roh)
        except ValueError:
            _fehlbuchung(a, modell, kontext)
            raise fehler(502, f"{a.name}: Antwort unlesbar", code="unreadable_response")
        usage = daten.get("usage") if isinstance(daten, dict) else None
        if isinstance(usage, dict):
            ein, aus = tokens(usage)
            _buchen(z, modell_zaehler, ein, aus, kontext)
        else:
            _fehlbuchung(a, modell, kontext)
        return 200, daten

    leser = SseLeser()

    async def strom_geben() -> AsyncIterator[bytes]:
        try:
            async for stueck in antwort.aiter_bytes():
                leser.futter(stueck)
                yield stueck
        finally:
            await antwort.aclose()
            await client.aclose()
            # Synchron: bei Abbruch durch den Client laeuft kein to_thread mehr zuverlaessig.
            ein, aus = tokens(leser.usage)
            if ein or aus:
                _buchen(z, modell_zaehler, ein, aus, kontext)
            else:
                _fehlbuchung(a, modell, kontext)

    return 200, strom_geben()


__all__ = ["ANBIETER", "anbieter", "fehler", "senden", "zaehlen", "SseLeser", "tokens"]
