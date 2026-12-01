"""GET /ai/wege/ausfuehrbar (#4571, Projekt 29 I8): welche Dienstwege api-ai fuer
Kunden-Mandanten auf dieser Instanz ausfuehrt. Fachlogik in ai/services/ausfuehrbar.py.

Wer darf: ein Dienst-JWT mit `ai:wege:lesen` (cloud-api fuer `GET /api/dienstwege/optionen`),
sonst der Schluessel des Betreibers oder der Instanz. Ohne beides 401.
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Header, HTTPException, Query, Request

from ai import auth_guard as _ag
from ai.services import ausfuehrbar as _af
from ai.services import dienst_jwt as _dj

router = APIRouter()


@router.get("/wege/ausfuehrbar")
def wege_ausfuehrbar(request: Request, dienst: str = Query(..., min_length=1, max_length=40),
                     x_api_key: Optional[str] = Header(default=None, alias="X-API-KEY")):
    erg = getattr(request.state, "dienst", None)
    if not (isinstance(erg, dict) and erg.get("recht") == _dj.RECHT_WEGE):
        _ag.betreiber_oder_instanz(x_api_key)          # 401/503, nie ohne Ausweis
    antwort = _af.ausfuehrbar(dienst)
    if antwort is None:
        raise HTTPException(status_code=422, detail={"error": "dienst_unbekannt", "dienst": dienst[:40],
                                                     "bekannt": list(_af.dienste())})
    return antwort
