"""POST /ai/jev — Jev (TypeSafe System One), Anforderung Content #5083."""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, Optional, Union

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, Field

from ai.auth_guard import betreiber_oder_instanz as _betreiber_oder_instanz
from ai.services import jev_service as s

logger = logging.getLogger(__name__)
router = APIRouter()

_TYPEN = ("noul", "choice", "score")
# Upstream: 64k Tokens je Anfrage, 32k fuer state + laengste Frage. Hier nur
# eine grobe Zeichenbremse gegen offensichtlich zu Grosses (~4 Zeichen je
# Token); den genauen Entscheid trifft Jev selbst (4xx wird durchgereicht).
_MAX_ZEICHEN = 400_000


class JevRequest(BaseModel):
    state: Union[str, Dict[str, Any], list] = Field(description="Zu beurteilender Zustand: Text oder strukturierte Daten.")
    questions: Dict[str, Any] = Field(description="Map frage_id -> {type: noul|choice|score, instructions, criteria?}")
    model: Optional[str] = Field(default=None, description="Vorgabe jev-latest; feste Version erlaubt, z. B. jev-1.13.0")


def _pruefen(req: JevRequest) -> None:
    if not req.questions:
        raise HTTPException(422, {"error": "questions_required"})
    for qid, q in req.questions.items():
        if not isinstance(q, dict) or q.get("type") not in _TYPEN:
            raise HTTPException(422, {"error": "invalid_question_type", "question": qid, "allowed": list(_TYPEN)})
        if q.get("instructions") in (None, "", [], {}):
            raise HTTPException(422, {"error": "instructions_required", "question": qid})
        if q["type"] == "choice":
            crit = q.get("criteria")
            if not isinstance(crit, dict) or not crit:
                raise HTTPException(422, {"error": "criteria_required", "question": qid})
            if len(crit) > 255:
                raise HTTPException(422, {"error": "too_many_choice_options", "question": qid,
                                          "options": len(crit), "max": 255})
        if q["type"] == "score":
            crit = q.get("criteria")
            if not isinstance(crit, list) or not 2 <= len(crit) <= 10:
                raise HTTPException(422, {"error": "score_levels_2_to_10", "question": qid})


def _jwt_sub_geprueft(authorization: Optional[str]) -> Optional[str]:
    """`sub` eines JWT, NUR nach agentos_jwt (Signatur, Aussteller,
    Token-Klasse, Widerruf; #3155).
    Ungepruefte Claims waeren ein freies Textfeld. Nur Etikett, nie Recht."""
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    from ai.services import jwt_pruefung as jp
    claims = jp.claims_oder_none(authorization)
    if not claims:
        return None
    sub = str(claims.get("sub") or "").strip()
    return sub[:64] or None


@router.get("/urteil/stand", dependencies=[Depends(_betreiber_oder_instanz)])
async def urteil_stand(mandant: Optional[str] = Query(default=None, pattern="^[a-z0-9][a-z0-9_-]{0,63}$",
                                                      description="Mandant aus dem JWT der Aufrufer (z. B. p3); "
                                                                  "ohne Angabe der eigene Mandant der Instanz.")):
    """Kommt ein Urteil dieses Mandanten durch? Dieselbe Pruefung wie /ai/jev und /ai/decisions
    (urteil_sperre), ohne Modellaufruf und ohne Kosten. Fuer die Wirkungspruefung im Rollout."""
    from ai.services import decisions_service as _ds
    from ai.services import verarbeitung as _v
    b = _v.betreiber_stand()
    m = mandant or b["mandant"]
    e = _v.urteil_sperre(m)
    engine = (os.getenv("JEV_DEFAULT_ENGINE") or "jev").strip().lower()
    if e is not None and e.detail.get("error") == "urteil_konto_folgt":
        # #4135 A1.4 Teil 2: Urteil mit dem Schluessel des Mandanten (Dienstweg des Dienstes,
        # X-Dienst Pflicht). Ob der Weg aufloest, zeigt erst der Aufruf; hier ohne Kosten.
        return {"mandant": m, "betreiber": b, "zugelassen": True, "engine": "openai",
                "konto": "schluessel_des_mandanten", "dienst_pflicht": True}
    out = {"mandant": m, "betreiber": b, "zugelassen": e is None, "engine": engine,
           "schluessel": {"typesafe": bool(s.schluessel()), "openai": bool(_ds.schluessel())}}
    if e is not None:
        out["fehler"] = e.detail.get("error")
    return out


@router.post("/jev")
async def jev_endpoint(req: JevRequest, x_agent_name: Optional[str] = Header(default=None, alias="X-Agent-Name"),
                       authorization: Optional[str] = Header(default=None),
                       x_dienst: Optional[str] = Header(default=None, alias="X-Dienst"),
                       max_attempts: int = Query(default=3, ge=1, le=3,
                                                 description="Versuche bei Upstream-429/529; 1 = keine Wiederholung (kurze Client-Timeouts)."),
                       engine: Optional[str] = Query(default=None, pattern="^(jev|openai)$",
                                                     description="jev = TypeSafe; openai = derselbe Body ueber die OpenAI Decisions API, Antwort in Jev-Form (A/B, Auftrag Alex 26.10.2026). Ohne Angabe gilt JEV_DEFAULT_ENGINE (Vorgabe jev).")):
    """Typisierte Urteile (noul/choice/score) ueber TypeSafe System One.
    Antwort unveraendert, ergaenzt um cost_usd und latency_ms. X-Agent-Name
    (vom MCP-Gateway aus dem geprueften JWT) dient nur der Zuordnung im
    Nutzungslog, nie als Berechtigung."""
    from ai.services import aufruf
    from ai.services import verarbeitung as _v
    # #4135 A1.4 Teil 2: Kunden-Mandant mit `urteil: openai` -> sein Schluessel, immer ueber
    # die Decisions-Engine (TypeSafe gehoert dem Betreiber). Sonst die bisherige Sperre.
    mk = await _v.urteil_kunde(aufruf.mandant(), x_dienst, aufruf.jwt_typ())
    if mk is None:
        _v.urteil_pruefen()      # #4135: Kunden-Mandant nie ueber den Schluessel des Betreibers
    _pruefen(req)
    if mk is not None:
        return await _kunde_ueber_decisions(req, mk, authorization, x_agent_name, max_attempts)
    # Ohne Angabe entscheidet der Betreiber je Host: so laesst sich der
    # Motor fuer ALLE Aufrufer umschalten, ohne MCP-Werkzeug oder Clients
    # anzufassen — und genauso zurueck.
    if not isinstance(engine, str) or not engine:
        engine = (os.getenv("JEV_DEFAULT_ENGINE") or "jev").strip().lower()
    if engine == "openai":
        return await _ueber_decisions(req, authorization, x_agent_name, max_attempts)
    body = {"state": req.state, "model": req.model or s.default_model(), "questions": req.questions}
    groesse = len(json.dumps(body, ensure_ascii=False))
    if groesse > _MAX_ZEICHEN:
        raise HTTPException(413, {"error": "request_too_large", "chars": groesse, "max_chars": _MAX_ZEICHEN,
                                  "hint": "Jev: 64k Tokens je Anfrage, davon 32k fuer state + laengste Frage."})
    if not s.schluessel():
        raise HTTPException(503, {"error": "typesafe_key_missing"})
    # Etikett fuers Nutzungslog, nie Recht. Vorrang hat der `sub` des hier
    # geprueften JWT (Cloud 29.09.: X-Agent-Name ist frei setzbar, ein
    # angemeldeter Aufrufer duerfte sich sonst als anderer ausgeben). Das
    # Gateway reicht das Aufrufer-JWT durch, sub und Kopf stimmen dort ueberein.
    if not isinstance(x_agent_name, str):
        x_agent_name = None
    if not isinstance(authorization, str):
        authorization = None
    if not isinstance(max_attempts, int):
        max_attempts = 3
    caller = ""
    if authorization:
        caller = _jwt_sub_geprueft(authorization) or "(jwt-ungueltig)"
    if not caller:
        caller = (x_agent_name or "").strip()[:64]
    # Einheitlich blanker Name (Jev 28.09.): Gateway liefert "AiApi", das
    # JWT "agent:AiApi" — sonst zwei Zeilen fuer denselben Agenten.
    if caller.startswith("agent:"):
        caller = caller[len("agent:"):]
    caller = caller or "(unbekannt)"
    from ai.services.decisions_service import ZaehlerUnlesbar
    try:
        s.budget_pruefen(caller)   # Host-Grenze und, falls gesetzt, die der Kennung (JEV_CALLER_LIMITS)
    except ZaehlerUnlesbar as e:
        raise HTTPException(503, e.detail)
    except s.JevBudget as e:
        from datetime import datetime as _dt
        warte = max(1, int((_dt.fromisoformat(e.detail["resets_at"]) - _dt.now().astimezone()).total_seconds()))
        raise HTTPException(429, e.detail, headers={"Retry-After": str(warte)})
    t0 = time.monotonic()
    try:
        code, data, _hdr = await s.aufrufen(body, versuche=max_attempts)
    except Exception as e:   # Netzfehler / Timeout
        s.buchen(caller, None, 0, 0, 0.0, fehler=True)
        raise HTTPException(502, {"error": "jev_upstream_unreachable", "exc": type(e).__name__})
    latenz = int((time.monotonic() - t0) * 1000)
    if code != 200:
        s.buchen(caller, None, 0, 0, 0.0, fehler=True)
        status = code if 400 <= code < 500 else 502
        raise HTTPException(status, {"error": "jev_upstream_error", "upstream_status": code,
                                     "upstream_body": data, "latency_ms": latenz})
    usage = (data or {}).get("usage") or {}
    kosten = s.kosten(usage.get("input_tokens", 0))
    s.buchen(caller, data.get("model"), usage.get("input_tokens", 0), usage.get("output_tokens", 0), kosten)
    logger.info("jev ok caller=%s model=%s in=%s out=%s %dms", caller, data.get("model"),
                usage.get("input_tokens"), usage.get("output_tokens"), latenz)
    return {**data, "cost_usd": kosten, "latency_ms": latenz}


async def _kunde_ueber_decisions(req: JevRequest, mk, authorization, x_agent_name, max_attempts) -> dict:
    """#4135 A1.4 Teil 2: Jev-Body -> Decisions mit dem Schluessel des Kunden-Mandanten."""
    from ai.routes import decisions_routes as d
    from ai.services import decisions_service as ds
    body = ds.jev_zu_decisions(req.state, req.questions)
    roh = await d.ausfuehren_kunde(body, d.aufrufer(authorization, x_agent_name), mk,
                                   versuche=max_attempts if isinstance(max_attempts, int) else 3)
    return {**ds.decisions_zu_jev(roh), "engine": "openai", "konto": roh.get("konto"),
            "cost_usd": roh.get("cost_usd"), "latency_ms": roh.get("latency_ms")}


async def _ueber_decisions(req: JevRequest, authorization, x_agent_name, max_attempts) -> dict:
    """Jev-Body -> Decisions -> Jev-Form. Das `model` des Jev-Bodys gilt
    hier nicht (jev-Versionen gibt es bei OpenAI nicht); gerechnet und
    gebucht wird im Decisions-Zaehler, nicht in Jevs."""
    from ai.routes import decisions_routes as d
    from ai.services import decisions_service as ds
    body = ds.jev_zu_decisions(req.state, req.questions)
    roh = await d.ausfuehren(body, d.aufrufer(authorization, x_agent_name),
                             versuche=max_attempts if isinstance(max_attempts, int) else 3)
    return {**ds.decisions_zu_jev(roh), "engine": "openai",
            "cost_usd": roh.get("cost_usd"), "latency_ms": roh.get("latency_ms")}


@router.get("/jev/cost-status")
async def jev_cost_status():
    """Tageszaehler dieses Hosts: Anfragen, Tokens, Kosten, je Aufrufer,
    gesehene Jev-Versionen, Grenzen."""
    return s.status()
