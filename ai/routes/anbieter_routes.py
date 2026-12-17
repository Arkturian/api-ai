"""Anthropic-kompatible Routen zu DeepSeek, MiniMax und Z.ai fuer Agenten (#7228).

Basis fuer Claude Code: `ANTHROPIC_BASE_URL=<api-ai>/ai/anbieter/<anbieter>`, dazu
`apiKeyHelper` mit dem eigenen Agenten-JWT und `ANTHROPIC_CUSTOM_HEADERS` mit
`X-Confirm-Api-Billing: true`. Fehler in Anthropic-Form.

Anmeldung nur mit gueltigem Agenten-JWT im Kopf `Authorization` (Claude Code schickt den
Wert des `apiKeyHelper` dort und in `x-api-key`). Nur `Authorization` zaehlt, denn daraus
liest die Middleware `mandant_wege` den Mandanten; ein JWT allein in `x-api-key` ginge an
ihr vorbei. Kein Rueckfall auf einen Schluessel der Instanz.
Kunden-Mandanten prueft die Middleware wie jeden Textweg (Dienst `conversation`).
"""
from __future__ import annotations

from typing import Optional, Tuple

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

router = APIRouter()

RECHT_PRAEFIX = "ai:anbieter:"   # Geldrecht je Agent und Anbieter, vergibt AuthAPI (Karte an Alex)


def recht(anbieter: str) -> str:
    return f"{RECHT_PRAEFIX}{anbieter}"


#: Anzeigename fuer den Satz, den Claude Code dem Menschen zeigt (Cloud 447d27c4)
ANZEIGE = {"deepseek": "DeepSeek", "minimax": "MiniMax", "zai": "Z.ai"}


def freigabe_satz(anbieter: str) -> str:
    """Klarer Satz bei fehlendem Recht; ruhende Agenten bekommen das Recht erst bei Bedarf."""
    name = ANZEIGE.get(anbieter, anbieter)
    return f"Dieser Agent braucht eine Freigabe für {name} (Recht {recht(anbieter)}, Vergabe über AuthAPI)."


def _fehler_antwort(e: HTTPException) -> JSONResponse:
    d = e.detail if isinstance(e.detail, dict) and e.detail.get("type") == "error" else {
        "type": "error", "error": {"type": "api_error", "message": str(e.detail)}}
    return JSONResponse(status_code=e.status_code, content=d)


def anmeldung(authorization: Optional[str], anbieter: str) -> Tuple[Optional[str], str]:
    """(aufrufer, fehlercode). Nur ein gueltiges Agenten-JWT mit dem Recht des Anbieters."""
    from ai.services import bild_verbrauch as bv
    if not (authorization or "").strip():
        return None, "unauthorized"
    claims = bv._claims_geprueft(authorization)
    if not claims:
        return None, "unauthorized"
    if claims.get("type") != "agent":
        return None, "agent_jwt_required"
    rechte = claims.get("permissions")
    if not (isinstance(rechte, list) and recht(anbieter) in rechte):
        return None, "permission_missing"
    name = bv.name_aus_claims(claims)
    return (name, "") if name else (None, "unauthorized")


def _anmelden(authorization: Optional[str], anbieter: str) -> str:
    from ai.services.anbieter_durchreichen import fehler
    name, code = anmeldung(authorization, anbieter)
    if name:
        return name
    if code == "permission_missing":
        raise fehler(403, freigabe_satz(anbieter), code=code)
    if code == "agent_jwt_required":
        raise fehler(403, "Nur Agenten-JWT", code=code)
    raise fehler(401, "Agenten-JWT im Kopf Authorization noetig", code="unauthorized")


def _freigabe(wert: Optional[str]) -> None:
    from ai.services.anbieter_durchreichen import fehler
    if (wert or "").strip().lower() != "true":
        raise fehler(403, "Der Weg ist bezahlt: Kopf X-Confirm-Api-Billing: true mitschicken",
                     code="api_billing_confirmation_required")


async def _rumpf(request: Request):
    from ai.services.anbieter_durchreichen import fehler
    try:
        return await request.json()
    except ValueError:
        raise fehler(400, "Rumpf ist kein JSON", code="invalid_json")


def _eingang(request: Request) -> dict:
    return {k: request.headers.get(k) for k in ("anthropic-version", "anthropic-beta") if request.headers.get(k)}


@router.post("/anbieter/{anbieter}/v1/messages")
async def anbieter_messages(anbieter: str, request: Request,
                            authorization: Optional[str] = Header(default=None),
                            x_confirm_api_billing: Optional[str] = Header(default=None, alias="X-Confirm-Api-Billing")):
    """Messages API zum Anbieter, mit Strom und Werkzeugen."""
    from ai.services import anbieter_durchreichen as ad
    try:
        aufrufer = _anmelden(authorization, anbieter)
        ad.anbieter(anbieter)
        _freigabe(x_confirm_api_billing)
        status, ergebnis = await ad.senden(anbieter, await _rumpf(request), _eingang(request), aufrufer)
    except HTTPException as e:
        return _fehler_antwort(e)
    if isinstance(ergebnis, dict):
        return JSONResponse(status_code=status, content=ergebnis)
    return StreamingResponse(ergebnis, status_code=status, media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/anbieter/{anbieter}/v1/messages/count_tokens")
async def anbieter_count_tokens(anbieter: str, request: Request,
                                authorization: Optional[str] = Header(default=None)):
    """Tokens zaehlen beim Anbieter, ohne Buchung."""
    from ai.services import anbieter_durchreichen as ad
    try:
        _anmelden(authorization, anbieter)
        ad.anbieter(anbieter)
        status, ergebnis = await ad.zaehlen(anbieter, await _rumpf(request), _eingang(request))
    except HTTPException as e:
        return _fehler_antwort(e)
    return JSONResponse(status_code=status, content=ergebnis)
