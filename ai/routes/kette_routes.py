"""#3658: POST /ai/kette — Text ueber die Abos in der Reihenfolge aus KI_KETTE.

#5694: dazu der bezahlte Weg `openai_schluessel`, nur wenn KI_KETTE ihn nennt.

Ohne KI_KETTE antwortet der Pfad 503 `kette_aus`, und zwar in der Middleware
`_kette_tor` (main.py) vor dem Lesen des Rumpfs. So startet er auf aiserver und
den Kundeninstanzen nie einen Modellaufruf. Vertrag: #3658 (11327, 11330, 11331).
"""
from __future__ import annotations

import logging
from typing import List, Literal, Optional

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai.routes import text_ai_routes as t
from ai.services import kette as k
from ai.services import openai_text as ot
from ai.services.verarbeitung import CLAUDE_MODELLE

logger = logging.getLogger("api-ai.kette")
router = APIRouter()

PROMPT_MAX = 200000
SYSTEM_MAX = 20000


def claude_modell_erlaubt(modell: str) -> bool:
    """#5440: Im Claude-Weg gelten dieselben Stufen wie bei /ai/verarbeitung (haiku, sonnet).
    Opus nie, auch nicht in einem Namen, der zugleich ein erlaubtes Wort enthaelt: Der Weg
    laeuft ueber das Abo der Instanz, das auch ihre Agenten tragen (#4783)."""
    m = modell.lower()
    return "opus" not in m and any(w in m for w in CLAUDE_MODELLE)


class WegWahl(BaseModel):
    model_config = ConfigDict(extra="forbid")
    weg: Literal["agy", "codex", "claude", "openai_schluessel"]
    model: Optional[str] = Field(default=None, max_length=64)
    effort: Optional[str] = Field(default=None, max_length=16)


class KetteRumpf(BaseModel):
    """Nur Text. Bilder, Werkzeuge, Persona und Verlauf gibt es hier nicht (422)."""
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=1, max_length=PROMPT_MAX)
    system: Optional[str] = Field(default=None, max_length=SYSTEM_MAX)
    wege: Optional[List[WegWahl]] = None
    budget_s: float = Field(default=k.BUDGET_VORGABE_S, ge=5)   # Obergrenze: k.budget_hoechstens()
    nur_erster_weg: bool = False
    # #7223: Nur die Wege aus `wege`, in dieser Reihenfolge, kein Rueckfall auf die uebrige Kette.
    # So legt ein Aufrufer fest, welcher Anbieter den Text bekommt (Gespraechsdaten, #7176).
    nur_wege: bool = False
    # Angenommen, wirken auf den Abo-Wegen aber nicht (11330): Antwort sagt es.
    # max_tokens wirkt nur auf openai_schluessel, dort bis k.OPENAI_MAX_AUSGABE (#5694).
    max_tokens: Optional[int] = Field(default=None, ge=1, le=100000)
    temperature: Optional[float] = Field(default=None, ge=0, le=2)

    @model_validator(mode="after")
    def _wege_pruefen(self):
        hoechstens = k.budget_hoechstens()
        if not self.budget_s <= hoechstens:
            raise ValueError(f"budget_s hoechstens {hoechstens:g} s ({k.BUDGET_HOECHSTENS_ENV})")
        namen = [w.weg for w in (self.wege or [])]
        if self.nur_wege and not namen:
            raise ValueError("nur_wege braucht mindestens einen Weg in wege")
        if len(namen) != len(set(namen)):
            raise ValueError("jeder Weg hoechstens einmal")
        for w in self.wege or []:
            if w.weg == "claude" and w.model and not claude_modell_erlaubt(w.model):
                raise ValueError("claude laeuft in der Kette nur mit Haiku oder Sonnet")
            if w.weg == k.OPENAI_WEG:
                # #5694: bezahlt, darum nur die Modelle mit Preis; vor jedem Aufruf geprueft.
                if w.model and w.model.strip() not in ot.PREISE:
                    raise ValueError(f"openai_schluessel nur mit {', '.join(sorted(ot.PREISE))}")
                if w.effort and w.effort.strip().lower() not in ot.EFFORTS:
                    raise ValueError(f"openai_schluessel: effort nur {', '.join(ot.EFFORTS)}")
        return self


async def _openai_schluessel(prompt: str, system: Optional[str], modell: str, effort: Optional[str],
                             max_tokens: Optional[int]) -> t.AIResponse:
    """#5694: Schluessel und Tagesgrenze der Instanz, Grenzen der Kette statt der von /ai/openai.
    Die Zeitgrenze ist der Rest der Kettenfrist (CLI_FRIST), nicht die feste von openai_text."""
    r = await ot.aufrufen(prompt, system, modell, effort, max_tokens,
                          max_ausgabe=k.OPENAI_MAX_AUSGABE, vorgabe_ausgabe=k.OPENAI_MAX_AUSGABE,
                          max_eingabe=PROMPT_MAX + SYSTEM_MAX,
                          timeout_s=t._frist_rest(k.budget_hoechstens()))
    return t.AIResponse(response=r["text"], model=r["model"], tokens_used=r["tokens"],
                        finish_reason=r["finish_reason"], thinking_tokens=r["thinking"],
                        effort_applied=None if effort else r["effort"])


def rufer(prompt: str, system: Optional[str], max_tokens: Optional[int] = None):
    """Ruft einen Weg der Kette mit diesem Prompt. Auch fuer /ai/verarbeitung (#4095)."""
    async def rufen(weg: str, modell: str, effort: Optional[str]):
        if weg == k.OPENAI_WEG:
            return await _openai_schluessel(prompt, system, modell, effort, max_tokens)
        if weg == "agy":
            p = t.Prompt(prompt=prompt, system=system, effort=effort)
            return await t.gemini_endpoint(p, model=modell, api_key="placeholder")
        if weg == "codex":
            p = t.Prompt(prompt=prompt, system=system, effort=effort, tools=False)
            return await t.chatgpt_endpoint(p, model=modell, api_key="placeholder", request=None, x_api_key=None)
        p = t.Prompt(prompt=prompt, system=system, effort=effort)
        return await t._claude_mit_rechten(p, modell, direkt=True)
    return rufen


def _aufrufer(authorization: Optional[str], x_agent_name: Optional[str]) -> str:
    """Wer ruft? Nur Etikett fuers Journal, nie Recht (Codepilot 26.11.2026:
    Dienste wie service:codepilot-api und service:project-api sollen im Journal
    zuordenbar sein). Wie /ai/jev: geprueftes JWT vor dem Kopf des Gateways;
    ein vorgelegtes, aber ungueltiges JWT faellt nicht auf den Kopf zurueck."""
    if not isinstance(authorization, str):
        authorization = None
    if not isinstance(x_agent_name, str):
        x_agent_name = None
    wer = ""
    if authorization and authorization.lower().startswith("bearer "):
        from ai.services import jwt_pruefung as jp
        claims = jp.claims_oder_none(authorization)
        wer = str((claims or {}).get("sub") or "").strip()[:64] or "(jwt-ungueltig)"
    if not wer:
        wer = (x_agent_name or "").strip()[:64]
    if wer.startswith("agent:"):
        wer = wer[len("agent:"):]
    return wer or "(unbekannt)"


@router.post("/kette")
async def kette_endpoint(body: KetteRumpf,
                         authorization: Optional[str] = Header(default=None),
                         x_agent_name: Optional[str] = Header(default=None, alias="X-Agent-Name")):
    aufrufer = _aufrufer(authorization, x_agent_name)
    wahl = {w.weg: w.model_dump() for w in (body.wege or [])}
    reihe = None
    if body.nur_wege:
        # #7223: Jeder genannte Weg muss in KI_KETTE stehen. Kein Ersatz durch einen anderen
        # Anbieter: Der Aufrufer hat genau diese verlangt.
        frei = k.kette()
        fehlt = [w.weg for w in body.wege if w.weg not in frei]
        if fehlt:
            logger.info("kette: caller=%s status=403 nur_wege %s nicht in %s", aufrufer, ",".join(fehlt), k.KETTE_ENV)
            raise HTTPException(status_code=403, detail={
                "error": "weg_nicht_freigegeben", "weg": fehlt[0], "wege": fehlt,
                "hint": f"Diese Instanz fuehrt {', '.join(fehlt)} nicht in {k.KETTE_ENV}."})
        reihe = [w.weg for w in body.wege]
    if k.OPENAI_WEG in wahl and k.OPENAI_WEG not in k.kette():
        # #5694: Ein bezahlter Weg laeuft nur, wenn die Instanz ihn nennt. Kein Rueckfall auf
        # die uebrigen Wege: Der Aufrufer hat ausdruecklich diesen verlangt.
        logger.info("kette: caller=%s status=403 %s nicht in %s", aufrufer, k.OPENAI_WEG, k.KETTE_ENV)
        raise HTTPException(status_code=403, detail={
            "error": "weg_nicht_freigegeben", "weg": k.OPENAI_WEG,
            "hint": f"Diese Instanz fuehrt {k.OPENAI_WEG} nicht in {k.KETTE_ENV}."})

    rufen = rufer(body.prompt, body.system, body.max_tokens)
    try:
        erg = await k.laufen(rufen, wahl, body.budget_s, body.nur_erster_weg,
                             t.CLI_FRIST.set, t.CLI_FRIST.reset, reihe=reihe,
                             ohne_rueckfall=body.nur_wege)
    except HTTPException as e:
        logger.info("kette: caller=%s status=%s", aufrufer, e.status_code)
        raise
    out = erg["out"]
    antwort = out.model_dump() if hasattr(out, "model_dump") else dict(out)
    antwort.update(routed_to=erg["weg"], model=erg["model"], versucht=erg["versucht"])
    nicht = [n for n in ("max_tokens", "temperature") if getattr(body, n) is not None
             and not (n == "max_tokens" and erg["weg"] == k.OPENAI_WEG)]
    if nicht:
        antwort["nicht_angewendet"] = nicht
    logger.info("kette: caller=%s routed_to=%s model=%s versucht=%s", aufrufer, erg["weg"], erg["model"],
                ",".join(f"{v['weg']}:{v['code']}" for v in erg["versucht"]))
    return antwort
