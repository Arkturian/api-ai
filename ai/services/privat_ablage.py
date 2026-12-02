"""Ablage im Storage fuer Auftraege privater Konten (Projekt 39, Paket 6701/I21).

Eine Stelle fuer alle sechs Wege, die die api-ai in die storage-api schreibt
(storage_client, flow, kling, hunyuan3d, Vision-Bruecke, narration_service).

Bei privat:
  * `encrypted=true`, `private=true`, `is_public=false`, kein `owner_email`
    (die storage-api lehnt owner_email bei verschluesselt ab);
  * `X-On-Behalf-Of: <Inhaberin>`: Das Objekt gehoert ihr, nicht dem Konto des
    api-ai-Schluessels. api-ai selbst liest es danach nicht mehr;
  * eigener Storage-Schluessel mit Profil `ki-ablage` (STORAGE_KI_ABLAGE_SCHLUESSEL):
    darf nur verschluesselt im Auftrag hochladen, nichts lesen. Fehlt er: 503;
  * `grant_scope` bleibt nur, wenn er genau den Agenten nennt, dessen geprueftes
    JWT die Inhaberin als owner_email traegt (storage-api prueft das nicht);
  * ohne Inhaberin wird nichts abgelegt (503 privat_ablage_ohne_inhaber);
  * die Antwort muss `encrypted: true` tragen, sonst 502.
Eine Ablehnung der storage-api kommt als 503 privat_ablage_abgelehnt, nie als
Rueckfall auf eine Ablage im Klartext.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

from fastapi import HTTPException

from ai.services import aufruf as _aufruf
from ai.services.privat_auftrag import Auftrag

logger = logging.getLogger("api-ai.privat")

_ERLAUBT = ("context", "original_filename", "ai_mode")


def auftrag_oder_kontext(auftrag: Optional[Auftrag]) -> Auftrag:
    return auftrag if auftrag is not None else _aufruf.privat()


def vorbereiten(form: Dict[str, Any], koepfe: Dict[str, str], auftrag: Optional[Auftrag] = None) -> bool:
    """Passt Formular und Koepfe eines Uploads an. True, wenn der Auftrag privat ist."""
    a = auftrag_oder_kontext(auftrag)
    if not a.privat:
        return False
    if not a.inhaber:
        raise HTTPException(status_code=503, detail={
            "error": "privat_ablage_ohne_inhaber",
            "hint": "Der Auftrag gilt als privat, aber keine Inhaberin ist bekannt. Nichts wurde abgelegt."})
    schluessel = (os.getenv("STORAGE_KI_ABLAGE_SCHLUESSEL") or "").strip()
    if not schluessel:
        raise HTTPException(status_code=503, detail={
            "error": "privat_ablage_schluessel_fehlt",
            "hint": "Fuer private Konten fehlt der Storage-Schluessel `ki-ablage`. Nichts wurde abgelegt."})
    scope = form.get("grant_scope")
    if scope and scope not in _scopes_des_agenten(a.agent):
        logger.info("privat_ablage: grant_scope ohne passenden Agenten verworfen")
        scope = None
    # Positivliste des Profils ki-ablage (storage-api 7dcaf86): alles andere
    # (owner_email, collection_id, link_id, analyze, ttl_hours …) faellt weg.
    behalten = {k: form[k] for k in _ERLAUBT if k in form}
    form.clear()
    form.update(behalten)
    if scope:
        form["grant_scope"] = scope
    form["encrypted"] = "true"
    form["private"] = "true"
    form["is_public"] = "false"
    form["reuse_existing"] = "false"  # Pflicht: sonst koennte ein altes Objekt zurueckkommen
    for k in list(koepfe):
        if k.lower() not in ("x-api-key",):
            koepfe.pop(k)  # keine Herkunft, kein Fokus: das Objekt gehoert der Inhaberin
    koepfe["X-API-KEY"] = schluessel
    koepfe["X-On-Behalf-Of"] = a.inhaber
    return True


def _scopes_des_agenten(agent: Optional[str]) -> tuple:
    if not agent:
        return ()
    return (f"cloud-session:{agent}", f"cloud-session-x:{agent.encode('utf-8').hex()}")


def antwort_pruefen(resp, privat: bool) -> None:
    """Vor raise_for_status aufrufen. Bei privat: Ablehnung als 503, Klartext als 502."""
    if not privat:
        return
    if resp.status_code >= 400:
        code = None
        try:
            d = resp.json().get("detail")
            code = d.get("code") if isinstance(d, dict) else None
        except Exception:
            code = None
        logger.warning("privat_ablage abgelehnt status=%s code=%s", resp.status_code, code)
        raise HTTPException(status_code=503, detail={
            "error": "privat_ablage_abgelehnt", "storage_status": resp.status_code, "storage_code": code,
            "hint": "Die storage-api hat die verschluesselte Ablage abgelehnt. Nichts wurde im Klartext abgelegt."})
    try:
        verschluesselt = bool(resp.json().get("encrypted"))
    except Exception:
        verschluesselt = False
    if not verschluesselt:
        logger.error("privat_ablage: Antwort ohne encrypted=true")
        raise HTTPException(status_code=502, detail={
            "error": "privat_ablage_unverschluesselt",
            "hint": "Die storage-api meldet die Ablage nicht als verschluesselt."})
