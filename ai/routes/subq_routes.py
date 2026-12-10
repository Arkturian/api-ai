"""OpenAI-kompatible Routen zu SubQ fuer Agenten (#6129).

Basis fuer codex: `base_url = <api-ai>/ai/subq/v1`, `wire_api = chat|responses`.
Anmeldung: gepruefte Agenten-/Menschen-JWT (Bearer) oder Betreiber-/Instanzschluessel.
Pflicht: Kopf `X-Confirm-Api-Billing: true` (codex: `http_headers`). Fehler in OpenAI-Form.
"""
from __future__ import annotations

from typing import Optional, Tuple

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

router = APIRouter()


def _fehler_antwort(e: HTTPException) -> JSONResponse:
    d = e.detail if isinstance(e.detail, dict) and "error" in e.detail else {
        "error": {"message": str(e.detail), "type": "subq_error", "code": "error"}}
    return JSONResponse(status_code=e.status_code, content=d)


RECHT = "ai:subq"   # #6129 (Cloud-worker ac3cf0eb): Geldrecht je Agent, vergibt AuthAPI mit Karte an Alex


def anmeldung(authorization: Optional[str], x_api_key: Optional[str]) -> Tuple[Optional[str], str]:
    """(aufrufer, fehlercode). Ein gueltiges JWT entscheidet allein, auch wenn ein
    Schluessel mitkommt (das MCP schickt beides): nur `type=agent` mit dem Recht
    `ai:subq`. Menschen- und Dienst-JWTs nie (Cloud-Security 8b068356 M2). Ohne
    gueltiges JWT gilt der Betreiber- bzw. Instanzschluessel."""
    from ai import auth_guard as ag
    from ai.services import bild_verbrauch as bv
    claims = bv._claims_geprueft(authorization) if authorization else None
    if claims:
        if claims.get("type") != "agent":
            return None, "agent_jwt_required"
        rechte = claims.get("permissions")
        if not (isinstance(rechte, list) and RECHT in rechte):
            return None, "permission_missing"
        name = bv.name_aus_claims(claims)
        return (name, "") if name else (None, "unauthorized")
    if (authorization or "").strip():
        # Ungueltiges oder abgelaufenes JWT: kein Rueckfall auf einen mitgeschickten Schluessel
        # (Cloud-Security 2006fd91), sonst kaeme ein Agent ohne gueltige Kennung ueber den des MCP durch.
        return None, "unauthorized"
    if x_api_key:
        try:
            return ag.betreiber_oder_instanz(x_api_key), ""
        except HTTPException:
            return None, "unauthorized"
    return None, "unauthorized"


def aufrufer_pruefen(authorization: Optional[str], x_api_key: Optional[str]) -> Optional[str]:
    return anmeldung(authorization, x_api_key)[0]


def _anmelden(authorization: Optional[str], x_api_key: Optional[str]) -> str:
    """Aufrufer fuers Kostenbuch. Ohne Anmeldung 401, ohne Recht 403, in OpenAI-Form."""
    from ai.services.subq_durchreichen import openai_fehler
    name, code = anmeldung(authorization, x_api_key)
    if name:
        return name
    if code == "permission_missing":
        raise openai_fehler(403, code, f"Recht {RECHT} fehlt (Vergabe ueber AuthAPI)", typ="permission_error")
    if code == "agent_jwt_required":
        raise openai_fehler(403, code, "Nur Agenten-JWT oder Schluessel der Instanz", typ="permission_error")
    raise openai_fehler(401, "unauthorized", "Agenten-JWT (Bearer) oder Schluessel der Instanz noetig",
                        typ="authentication_error")


def _freigabe(wert: Optional[str]) -> None:
    from ai.services.subq_durchreichen import openai_fehler
    if (wert or "").strip().lower() != "true":
        raise openai_fehler(403, "api_billing_confirmation_required",
                            "SubQ ist bezahlt: Kopf X-Confirm-Api-Billing: true mitschicken")


async def _durchreichen(art: str, request: Request, authorization, x_api_key, freigabe):
    from ai.services import subq_durchreichen as sd
    try:
        aufrufer = _anmelden(authorization, x_api_key)
        _freigabe(freigabe)
        try:
            rumpf = await request.json()
        except ValueError:
            raise sd.openai_fehler(422, "invalid_json", "Rumpf ist kein JSON")
        status, ergebnis = await sd.senden(art, rumpf, aufrufer)
    except HTTPException as e:
        return _fehler_antwort(e)
    if isinstance(ergebnis, dict):
        return JSONResponse(status_code=status, content=ergebnis)
    return StreamingResponse(ergebnis, status_code=status, media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/subq/v1/chat/completions")
async def subq_chat(request: Request, authorization: Optional[str] = Header(default=None),
                    x_api_key: Optional[str] = Header(default=None, alias="X-API-KEY"),
                    x_confirm_api_billing: Optional[str] = Header(default=None, alias="X-Confirm-Api-Billing")):
    """Chat Completions zu SubQ, mit Strom und Werkzeugen."""
    return await _durchreichen("chat", request, authorization, x_api_key, x_confirm_api_billing)


@router.post("/subq/v1/responses")
async def subq_responses(request: Request, authorization: Optional[str] = Header(default=None),
                         x_api_key: Optional[str] = Header(default=None, alias="X-API-KEY"),
                         x_confirm_api_billing: Optional[str] = Header(default=None, alias="X-Confirm-Api-Billing")):
    """Responses API zu SubQ, mit Strom und Werkzeugen."""
    return await _durchreichen("responses", request, authorization, x_api_key, x_confirm_api_billing)


@router.get("/subq/v1/models")
async def subq_models(authorization: Optional[str] = Header(default=None),
                      x_api_key: Optional[str] = Header(default=None, alias="X-API-KEY")):
    from ai.services import subq_text as sq
    try:
        _anmelden(authorization, x_api_key)
    except HTTPException as e:
        return _fehler_antwort(e)
    return {"object": "list", "data": [{"id": m, "object": "model", "owned_by": "subq",
                                        "context_window": sq.KONTEXT[m], "max_output_tokens": sq.MAX_AUSGABE_TOKENS}
                                       for m in sorted(sq.PREISE)]}
