"""Anthropic-kompatibler Durchreicher fuer Agenten auf fremden Modellen (#7228).

Bruder von `/ai/subq/v1` (#6129): Ein Claude-Code-Agent, der ueber DeepSeek, MiniMax
oder Z.ai laeuft, setzt `ANTHROPIC_BASE_URL` auf `<api-ai>/ai/anbieter/<anbieter>` und
weist sich mit seinem eigenen Agenten-JWT aus (`apiKeyHelper`). Der Schluessel des
Anbieters bleibt hier (Projekt 62: Agenten halten keine Anbieterschluessel).

Es gilt der Monatsdeckel, den auch `/ai/deepseek` bzw. `/ai/m3` nutzen (derselbe
Kostenzaehler je Anbieter, `*_MONTHLY_BUDGET_EUR`), mit Reservierung des Hoechstbetrags
vor dem Aufruf (anbieter_deckel). Ein Anbieter ohne Zaehler oder ohne Schluessel laeuft
nicht (fail-closed).

Der Rumpf geht nach der Pruefung unveraendert weiter, die Antwort auch (auch als
SSE-Strom, mit Werkzeugaufrufen). Eingegriffen wird nur an drei Stellen:
- fehlt `max_tokens`, setzt der Dienst eine Grenze;
- der Ausweis des Agenten geht nie zum Anbieter, nur dessen eigener Schluessel;
- Fehler des Anbieters gehen ohne seinen Text zurueck, nur Status und bekannte Art,
  auch Fehlerereignisse mitten im Strom (ReviewCodex M3).

Gerechnet wird vorsichtig: Cache-Lesungen und -Schreibungen zaehlen zum vollen
Eingabepreis, bis ein Cache-Preis an der Quelle geprueft ist; jede Buchung ist darum
`geschaetzt`. Ein Strom zaehlt nur mit `message_stop` als vollstaendig, sonst wird der
reservierte Hoechstbetrag als `fehler` gebucht (ReviewCodex M2).
"""
from __future__ import annotations

import json
import logging
import os
import contextlib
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


def zaehler(a: Anbieter):
    """Kostenzaehler des Anbieters; ohne Zaehler 403 (fail-closed)."""
    z = a.zaehler()
    if z is None:
        raise fehler(403, f"{a.name} ist ueber diesen Weg nicht eingerichtet (kein Kostenzaehler)",
                     code="provider_not_configured")
    return z


def vorbereiten(a: Anbieter, rumpf: Any) -> Tuple[Dict[str, Any], str, bool, int]:
    """Prueft den Rumpf und setzt die Ausgabegrenze. Liefert (rumpf, modell, strom, bytes_utf8)."""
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
    text = json.dumps(rumpf, ensure_ascii=False)
    if len(text) > MAX_EINGABE_ZEICHEN:
        raise fehler(413, f"Anfrage hoechstens {MAX_EINGABE_ZEICHEN} Zeichen", code="input_too_large")
    return rumpf, modell, bool(rumpf.get("stream")), len(text.encode("utf-8"))


def vollstaendig(usage: Any) -> bool:
    """Beide Pflichtzaehler ausdruecklich gemeldet (auch 0); fehlt einer, ist der Ausgang offen."""
    if not isinstance(usage, dict):
        return False
    return all(isinstance(usage.get(k), int) and not isinstance(usage.get(k), bool) and usage[k] >= 0
               for k in ("input_tokens", "output_tokens"))


def tokens(usage: Dict[str, Any]) -> Tuple[int, int]:
    """(ein, aus); Cache-Tokens zaehlen zur Eingabe (vorsichtig, voller Preis)."""
    def n(k):
        v = usage.get(k)
        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else 0
    ein = n("input_tokens") + n("cache_read_input_tokens") + n("cache_creation_input_tokens")
    return ein, n("output_tokens")


def _art(roh: Any) -> str:
    """Nur bekannte Fehlerarten; ein freier Wert des Anbieters geht weder hinaus noch ins Protokoll."""
    return roh if isinstance(roh, str) and roh in BEKANNTE_ARTEN else "api_error"


BEKANNTE_ARTEN = frozenset(FEHLERART.values())


class SseFilter:
    """Gibt den Strom ereignisweise weiter und liest die Nutzung mit. Normale Ereignisse
    bleiben Byte fuer Byte gleich; ein Fehlerereignis des Anbieters wird durch ein eigenes
    ohne seinen Text ersetzt, auch ueber Stueckgrenzen hinweg. Anthropic verteilt die
    Nutzung auf `message_start.message.usage` und `message_delta.usage` (kumuliert); je
    Feld gilt der groesste Wert. Vollstaendig ist der Strom erst mit `message_stop`."""

    def __init__(self, anbieter: str):
        self.anbieter = anbieter
        self.puffer = b""
        self.usage: Dict[str, int] = {}
        self.fertig = False
        self.fehler = False

    def _merken(self, u: Any) -> None:
        if isinstance(u, dict):
            for k, v in u.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    self.usage[k] = max(int(v), self.usage.get(k, 0))

    def _ereignis(self, roh: bytes) -> bytes:
        ersetzt, art = False, "api_error"
        for zeile in roh.replace(b"\r\n", b"\n").split(b"\n"):
            if zeile.startswith(b"event:") and zeile[6:].strip() == b"error":
                ersetzt = True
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
            elif typ == "error":
                ersetzt = True
                art = _art((daten.get("error") or {}).get("type") if isinstance(daten.get("error"), dict) else None)
        if not ersetzt:
            return roh
        self.fehler = True
        logger.warning("anbieter-durchreichen: %s Fehler im Strom type=%s", self.anbieter, art)
        eigen = {"type": "error", "error": {"type": art, "message": f"{self.anbieter}: Fehler im Strom"}}
        return b"event: error\ndata: " + json.dumps(eigen).encode() + b"\n\n"

    def futter(self, stueck: bytes) -> bytes:
        self.puffer += stueck
        aus = []
        while True:
            i = self.puffer.find(b"\n\n")
            j = self.puffer.find(b"\r\n\r\n")
            if i < 0 and j < 0:
                break
            if j >= 0 and (i < 0 or j < i):
                ende = j + 4
            else:
                ende = i + 2
            ereignis, self.puffer = self.puffer[:ende], self.puffer[ende:]
            aus.append(self._ereignis(ereignis))
        return b"".join(aus)

    def rest(self) -> bytes:
        r, self.puffer = self.puffer, b""
        return self._ereignis(r) if r.strip() else r


def _fehler_aus_antwort(a: Anbieter, status: int, roh: bytes) -> HTTPException:
    try:
        f = json.loads(roh).get("error") or {}
        art = _art(f.get("type")) if isinstance(f, dict) else "api_error"
    except (ValueError, AttributeError):
        art = "api_error"
    logger.warning("anbieter-durchreichen: %s %s type=%s", a.name, status, art)
    if status in (401, 403):
        return fehler(502, f"{a.name} hat den Schluessel abgelehnt ({status})", "api_error", "provider_key_rejected")
    if status == 402:
        return fehler(429, f"{a.name}: Guthaben erschoepft", code="guthaben")
    if status in (400, 404, 413, 422, 429, 529):
        return fehler(status, f"{a.name} hat die Anfrage abgelehnt ({art})", art)
    return fehler(502, f"{a.name} nicht verfuegbar ({status})", "api_error", "upstream_error")


def _sicher_abgelehnt(status: int) -> bool:
    """Bei 4xx hat der Anbieter nichts geleistet; 5xx und Zeitueberschreitung bleiben offen."""
    return 400 <= status < 500


def _koepfe(key: str, eingang: Dict[str, str]) -> Dict[str, str]:
    """Nur der Schluessel des Anbieters und die Anthropic-Koepfe; der Ausweis des Agenten nie."""
    k = {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
         "anthropic-version": eingang.get("anthropic-version") or "2023-06-01"}
    if eingang.get("anthropic-beta"):
        k["anthropic-beta"] = eingang["anthropic-beta"]
    return k


def _kontext(kontext: Dict[str, Any]):
    """Setzt den Kontext des Aufrufs fuer die Buchung, auch wenn der Strom spaeter endet."""
    @contextlib.contextmanager
    def setzen():
        from ai.services import aufruf
        marke = aufruf.KONTEXT.set(dict(kontext))
        try:
            yield
        finally:
            aufruf.KONTEXT.reset(marke)
    return setzen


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


async def _schliessen(antwort: Optional[httpx.Response], client: httpx.AsyncClient) -> None:
    for c in ((antwort.aclose,) if antwort is not None else ()) + (client.aclose,):
        try:
            await c()
        except BaseException as e:                                   # noqa: BLE001
            if not isinstance(e, Exception):
                raise
            logger.debug("anbieter-durchreichen: Schliessen (%s)", type(e).__name__)


async def senden(name: str, rumpf_roh: Any, eingang: Dict[str, str], aufrufer: Optional[str] = None):
    """Fuehrt `/v1/messages` aus. (status, json) ohne Strom bzw. (status, async-iterator) mit Strom."""
    from ai.services import anbieter_deckel as dk
    from ai.services import aufruf
    a = anbieter(name)
    key = schluessel(a)
    if not key:
        raise fehler(403, f"{a.name} ist auf dieser Instanz nicht eingerichtet", code="provider_not_configured")
    z = zaehler(a)
    rumpf, modell, strom, groesse = vorbereiten(a, rumpf_roh)
    kontext = aufruf.KONTEXT.get()
    kontext = dict(kontext) if isinstance(kontext, dict) else {}
    if aufrufer:
        # Gebucht wird auf den geprueften Agenten, nicht auf einen frei waehlbaren X-Agent-Name.
        kontext.update(aufrufer=aufrufer, quelle="jwt")
    setzen = _kontext(kontext)
    r = dk.reservieren(z, a.name, a.modelle[modell], dk.eingabe_schaetzen(groesse), rumpf["max_tokens"], fehler)

    def offen(ergebnis: str = "fehler") -> None:
        dk.abschliessen(z, r, None, None, ergebnis=ergebnis, kontext_setzen=setzen)

    client = _client()
    try:
        anfrage = client.build_request("POST", f"{basis_url(a)}/v1/messages", json=rumpf, headers=_koepfe(key, eingang))
        antwort = await client.send(anfrage, stream=True)
    except httpx.ConnectError:
        dk.freigeben(z, r)
        await _schliessen(None, client)
        raise fehler(502, f"{a.name}: Netzfehler", code="network_error")
    except httpx.TimeoutException:
        offen()
        await _schliessen(None, client)
        raise fehler(504, f"{a.name}: Zeitueberschreitung", code="timeout")
    except httpx.HTTPError:
        offen()
        await _schliessen(None, client)
        raise fehler(502, f"{a.name}: Netzfehler", code="network_error")
    except BaseException:
        offen()
        raise

    if antwort.status_code != 200:
        # Zuerst abschliessen, synchron; jedes await danach kann ein Abbruch unterbrechen.
        if _sicher_abgelehnt(antwort.status_code):
            dk.freigeben(z, r)
        else:
            offen()
        try:
            roh = await antwort.aread()
        except httpx.HTTPError:
            roh = b""
        finally:
            await _schliessen(antwort, client)
        raise _fehler_aus_antwort(a, antwort.status_code, roh)

    if not strom:
        try:
            roh = await antwort.aread()
        except httpx.HTTPError:
            offen()
            await _schliessen(antwort, client)
            raise fehler(502, f"{a.name}: Antwort abgebrochen", code="upstream_error")
        except BaseException:
            offen()
            raise
        try:
            daten = json.loads(roh)
        except ValueError:
            daten = None
        usage = daten.get("usage") if isinstance(daten, dict) else None
        # Zuerst abschliessen, synchron, dann schliessen (ReviewCodex 36001 M2).
        if vollstaendig(usage):
            ein, aus = tokens(usage)
            dk.abschliessen(z, r, ein, aus, ergebnis="ok", kontext_setzen=setzen)
        else:
            offen()
        await _schliessen(antwort, client)
        if not isinstance(daten, dict):
            raise fehler(502, f"{a.name}: Antwort unlesbar", code="unreadable_response")
        return 200, daten

    filt = SseFilter(a.name)

    async def strom_geben() -> AsyncIterator[bytes]:
        try:
            async for stueck in antwort.aiter_bytes():
                fertig = filt.futter(stueck)
                if fertig:
                    yield fertig
            rest = filt.rest()
            if rest:
                yield rest
        finally:
            # Zuerst abrechnen, synchron: ein Abbruch kann jedes await im finally unterbrechen.
            if filt.fertig and not filt.fehler and vollstaendig(filt.usage):
                ein, aus = tokens(filt.usage)
                dk.abschliessen(z, r, ein, aus, ergebnis="ok", kontext_setzen=setzen)
            else:
                offen()
            await _schliessen(antwort, client)

    return 200, strom_geben()
