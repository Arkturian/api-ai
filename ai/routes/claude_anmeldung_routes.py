"""#4794: Anmeldung des Claude-Textwegs mit `claude setup-token` (Entwurf: Issue 4794, Kommentar 17964).

POST   /ai/wege/claude/anmeldung                 Vorgang starten -> {vorgang, zustand, link, frist_bis}
POST   /ai/wege/claude/anmeldung/{vorgang}/code  Code des Inhabers -> {zustand: angemeldet}
GET    /ai/wege/claude/anmeldung                 Stand des Vorgangs und des Wegs
DELETE /ai/wege/claude/anmeldung                 abmelden (Tokendatei loeschen)

Nur mit dem X-API-KEY der Instanz bzw. des Betreibers. Wer im Portal darf (Inhaber, Admin),
prueft die cloud-api der Instanz, die diese Routen durchreicht. Kein Token in einer Antwort.
"""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ai import auth_guard as _ag
from ai.services import claude_anmeldung as ca

router = APIRouter()
_KOPF = {"Cache-Control": "no-store"}


class Code(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str = Field(min_length=1, max_length=1024)


def _fehler(e: ca.AnmeldungFehler) -> HTTPException:
    return HTTPException(status_code=e.status, detail={"error": e.code, **e.extra})


def _weg() -> dict:
    from ai.services import ki_wege
    return ki_wege.claude()


@router.post("/wege/claude/anmeldung", dependencies=[Depends(_ag.betreiber_oder_instanz)])
async def anmeldung_starten():
    try:
        s = await asyncio.to_thread(ca.starten)
    except ca.AnmeldungFehler as e:
        raise _fehler(e)
    return JSONResponse(s, headers=_KOPF)


@router.post("/wege/claude/anmeldung/{vorgang}/code", dependencies=[Depends(_ag.betreiber_oder_instanz)])
async def anmeldung_code(vorgang: str, body: Code):
    try:
        s = await asyncio.to_thread(ca.code_geben, vorgang, body.code)
    except ca.AnmeldungFehler as e:
        raise _fehler(e)
    return JSONResponse({**s, "weg": await asyncio.to_thread(_weg)}, headers=_KOPF)


@router.get("/wege/claude/anmeldung", dependencies=[Depends(_ag.betreiber_oder_instanz)])
async def anmeldung_stand():
    s = await asyncio.to_thread(ca.stand)
    return JSONResponse({**s, "weg": await asyncio.to_thread(_weg)}, headers=_KOPF)


@router.delete("/wege/claude/anmeldung", dependencies=[Depends(_ag.betreiber_oder_instanz)])
async def anmeldung_loeschen():
    def los():
        ca.vorgang_beenden()
        return ca.abmelden()
    lag = await asyncio.to_thread(los)
    return JSONResponse({"abgemeldet": lag, "weg": await asyncio.to_thread(_weg),
                         "hinweis": "Die Tokendatei ist geloescht. Widerrufen im Konto selbst geht nur auf "
                                    "claude.ai durch den Inhaber."}, headers=_KOPF)
