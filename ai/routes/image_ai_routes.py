"""
Image AI Routes
===============

Endpoints for image generation and processing:
- Image generation (Higgsfield, Gemini, DALL-E)
- Image upscaling
- Depth map generation
"""

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field, model_validator
from typing import List, Optional
import logging
import os
import re

from ai.clients.storage_client import GrantNichtGebunden, storage_api_key
from ai.provider_config import provider_missing

logger = logging.getLogger(__name__)
router = APIRouter()


# Request/Response Models
class ImageGenRequest(BaseModel):
    # request_id: dauerhafter Status + Idempotenz nach dem narrate-Muster
    # (Story, Issue #1817): ein Bild aus dem Stil-Editor war nur
    # browserlokal gegen Doppelaufrufe geschuetzt — zweiter Browser oder
    # Reload nach Absturz konnte dieselbe Einstellung zweimal bezahlen.
    # Replay liefert Storage-ID und URL ohne Anbieteraufruf.
    request_id: Optional[str] = None
    prompt: str
    negative_prompt: Optional[str] = None
    width: Optional[int] = 1024
    height: Optional[int] = 1024
    aspect_ratio: Optional[str] = Field(default="1:1", description="Aspect ratio (1:1, 16:9, 9:16, 1:4, 4:1, 1:8, 8:1)")
    image_size: Optional[str] = Field(default=None, description="Resolution: 1K, 2K, 4K (Nano Banana 2 only)")
    model: Optional[str] = Field(
        default="gpt-image",
        description=(
            "Model. SUBSCRIPTION (0 EUR, codex image_gen, no size control, "
            "transparent ok): codex-imagegen (aliases gpt-image-2-abo, imagegen). "
            "WORKING (OpenAI key set, pay-as-you-go -> needs "
            "confirm_api_billing=true): gpt-image (default) = always OpenAI's "
            "newest image model, read from /v1/models (11.11.2026: "
            "gpt-image-2.6-sunburst; detail work, up to 4K, "
            "background=transparent ok). gpt-image-fast = newest fast tier "
            "(-flare/-mini). Every other gpt-image-* name, including retired "
            "and pinned ones, resolves to the newest model of its tier; "
            "actual_model in the response names the model that ran. dall-e-3. "
            "MiniMax (payg): minimax-image-01. "
            "DISABLED (Google key removed 2026-05-30 after the GCP cost "
            "incident, calls fail fast with 503): nano-banana-2, "
            "nano-banana-pro, imagen-4."
        )
    )
    collection_id: Optional[str] = Field(default="ai-generated-images", description="Storage collection")
    link_id: Optional[str] = Field(default=None, description="Link ID for related objects")
    # MiniMax API-billed (pay-as-you-go). The MiniMax dispatch branch
    # enforces this via `_check_minimax_billing_gate` — default deny.
    # Higgsfield spends account credits and needs it too (#8575).
    confirm_api_billing: Optional[bool] = Field(default=False, description=(
        "Required true for EVERY paid image: OpenAI gpt-image via the API (route=api, large sizes, "
        "references under route=auto, route=auto without a ChatGPT subscription on this instance), MiniMax and Higgsfield. "
        "Without it: 403 api_billing_confirmation_required. Not needed on the subscription path (#5127)."))
    # Weiche zwischen Abo (codex image_gen, keine Rechnung) und bezahltem
    # Pfad. auto (Vorgabe): kleine Groessen (<= 1536 Kante, <= 1024x1536
    # Pixel, keine Referenzbilder) laufen ueber das Abo und werden auf die
    # verlangte Groesse eingepasst; Antwort traegt routed_via, model,
    # model_requested. subscription: Abo erzwingen. api: bezahlt erzwingen.
    route: Optional[str] = Field(default="auto", description="auto | subscription | api")
    # Vertrauliche Ablage des Ergebnisses (3DNerd, 12.10.): Produktbilder
    # aus Kunden-Screenshots duerfen nicht anonym abrufbar sein. true ->
    # Storage legt das Bild mit private_media ab (nur Eigentuemer/Admin),
    # false/fehlend -> wie bisher oeffentlich.
    private: Optional[bool] = Field(default=False, description="true = Ergebnis vertraulich ablegen (anonym 403)")
    # Bindung an einen Scope beim Ablegen (cloud-api/3DNerd, 11.10.): Das
    # Ergebnis gehoert dem Upload-Konto von api-ai; ueber den Scope kann
    # der signierende Dienst (cloud-api) es fuer genau den Menschen lesbar
    # machen, der es bestellt hat. Form wie im Storage: <art>:<id>.
    grant_scope: Optional[str] = Field(default=None, description="Storage-Scope <art>:<id>, an den das Ergebnis gebunden wird")
    ttl_hours: Optional[int] = Field(default=None, ge=1, le=8760, description="Ergebnis nach N Stunden im Storage loeschen (Vorgabe: dauerhaft)")
    # OpenAI gpt-image-* quality knob. Default null → server picks "auto"
    # (which itself auto-scales by resolution). Set to "low" / "medium" /
    # "high" if you explicitly want OpenAI's quality tier (high consistently
    # >180s for 2048², 4K may exceed the 300s upstream timeout).
    quality: Optional[str] = Field(default=None, description="OpenAI gpt-image-* quality: low/medium/high/auto. Null = server picks 'auto'.")
    # OpenAI gpt-image-* background control. "transparent" yields a PNG with a
    # real alpha channel (output_format is already png on this path); only the
    # gpt-image family accepts it — ignored for other providers.
    background: Optional[str] = Field(default=None, description="OpenAI gpt-image-*: transparent | opaque | auto (default auto). transparent = PNG with alpha.")
    # Reference images for style-transfer / image-to-image. Currently only
    # supported by the OpenAI gpt-image-* family (routed via /v1/images/edits
    # multipart). HTTP(S) URLs allowed, fetched WITHOUT the storage key (#2659):
    # public files and signed URLs work. Max 16 references
    # (OpenAI hard limit). dall-e-3 does NOT support edits — rejected at
    # dispatch. Non-OpenAI models reject too with a 400 pointing at gpt-image-*.
    reference_image_urls: Optional[List[str]] = Field(
        default=None,
        description=(
            "Reference images as visual style/composition anchors. Only "
            "supported with the OpenAI gpt-image-* family — "
            "switches dispatch to OpenAI /v1/images/edits. Max 16 URLs."
        ),
    )
    # Statt Adressen: Storage-IDs (#2744). api-ai baut daraus die eigene
    # Storage-Adresse und holt sie ohne Schluessel wie jede Referenz:
    # oeffentliche Dateien gehen, private nur ueber eine signierte Adresse.
    reference_storage_ids: Optional[List[int]] = Field(
        default=None,
        description=(
            "Reference images as storage object IDs instead of URLs. Merged "
            "after reference_image_urls; same limits. PUBLIC files only: "
            "api-ai fetches without the service key (#2659), and assets_share "
            "to the agent AiApi does not grant the service. For private files "
            "pass a signed URL from assets_download in reference_image_urls."
        ),
    )

    @model_validator(mode="after")
    def _storage_ids_als_adressen(self):
        ids = self.reference_storage_ids or []
        if ids:
            basis = os.getenv("STORAGE_API_URL", "https://api-storage.arkturian.com").rstrip("/")
            adressen = [f"{basis}/storage/media/{int(i)}?variant=full" for i in ids]
            self.reference_image_urls = list(self.reference_image_urls or []) + adressen
            self.reference_storage_ids = None
        return self


class ImageResponse(BaseModel):
    image_url: str
    storage_object_id: Optional[int] = None
    model: str
    width: int
    height: int


class UpscaleRequest(BaseModel):
    image_url: str
    scale_factor: Optional[int] = 4
    model: Optional[str] = "real-esrgan"


class DepthRequest(BaseModel):
    image_url: str
    model: Optional[str] = "depth-anything"


def get_api_key():
    return "placeholder"


# Model mapping: user-friendly names to provider-specific IDs
MODEL_MAPPING = {
    # Higgsfield Models
    "higgsfield": "higgsfield-ai/soul/standard",
    "higgsfield-soul": "higgsfield-ai/soul/standard",
    "higgsfield-reve": "reve/text-to-image",
    "reve": "reve/text-to-image",

    # Gemini Image Models
    "nano-banana-2": "gemini-3.1-flash-image-preview",
    "nano-banana": "gemini-3.1-flash-image-preview",  # alias -> Nano Banana 2
    "nano-banana-pro": "gemini-3-pro-image-preview",
    "gemini": "gemini-3.1-flash-image-preview",
    "gemini-3.1-flash-image-preview": "gemini-3.1-flash-image-preview",
    "gemini-3-pro-image-preview": "gemini-3-pro-image-preview",

    # Imagen 4
    "imagen-4": "imagen-4.0-generate-001",
    "imagen-4.0-generate-001": "imagen-4.0-generate-001",

    # MiniMax Image-01 (pay-as-you-go, gated via confirm_api_billing)
    "minimax-image-01": "image-01",
    "minimax-image": "image-01",
    "image-01": "image-01",

    # OpenAI GPT Image family (pay-as-you-go, gated via confirm_api_billing)
    # Abo-Pfad: codex-CLI mit eingebautem image_gen, 0 EUR je Bild, keine
    # Pixelgroesse vorgebbar (ai/services/codex_imagegen.py).
    "codex-imagegen": "codex-imagegen",
    "gpt-image-2-abo": "codex-imagegen",
    "imagegen": "codex-imagegen",
    # gpt-image-* steht hier bewusst nicht mehr (#2699, Alex 11.11.2026):
    # Jeder Name, auch abgeschaltete wie gpt-image-1.5 oder gpt-image-2,
    # wird beim Aufruf auf das aktuelle OpenAI-Modell seiner Stufe
    # aufgeloest (ai/services/openai_bildmodell_katalog.py). Die Antwort
    # nennt das echte Modell in actual_model.

    # Others
    "dall-e-3": "dall-e-3",
}


def is_higgsfield_model(model: str) -> bool:
    """Check if model should use Higgsfield provider"""
    higgsfield_prefixes = ["higgsfield", "reve"]
    return any(model.startswith(p) for p in higgsfield_prefixes)


def is_gemini_model(model: str) -> bool:
    """Check if model should use Gemini/Google provider"""
    gemini_prefixes = ["gemini", "imagen", "nano-banana"]
    return any(model.startswith(p) for p in gemini_prefixes)


def is_minimax_model(model: str) -> bool:
    """Check if model should use MiniMax provider."""
    minimax_prefixes = ["minimax-image", "image-01"]
    return any(model.startswith(p) for p in minimax_prefixes)


# Kein fest verdrahtetes Modell mehr (Alex, 11.11.2026): jeder gpt-image-Name
# wird erst beim Aufruf auf das aktuelle Modell seiner Stufe aufgeloest,
# siehe ai/services/openai_bildmodell_katalog.py.
OPENAI_BILD_VORGABE = "gpt-image"

# Groessenregeln der 2.6-Familie (OpenAI-Leitfaden, gelesen 11.11.2026, und
# am selben Tag gegen die Validierung der API gehalten): Kanten Vielfache
# von 16, keine Kante ueber 3840, Seitenverhaeltnis 1:3 bis 3:1, Pixelzahl
# 655 360 bis 8 294 400. 3840x3840 weist die API mit "pixel budget" ab.
# Gilt fuer 2.6 und jede spaetere Version, bis OpenAI etwas anderes sagt;
# eine strengere API weist dann mit 400 ab, statt still zu verkleinern.
_FREIE_GROESSE_AB_VERSION = (2, 6)


def freie_groesse_zulaessig(model: str, width: Optional[int], height: Optional[int]) -> bool:
    """Darf (width, height) bei diesem Modell genau so an OpenAI gehen?"""
    from ai.services.openai_bildmodell_katalog import version_von
    version = version_von(model)
    if not version or version < _FREIE_GROESSE_AB_VERSION or not width or not height:
        return False
    w, h = int(width), int(height)
    if w % 16 or h % 16 or max(w, h) > 3840:
        return False
    if max(w, h) > 3 * min(w, h):
        return False
    return 655_360 <= w * h <= 8_294_400


def is_openai_image_model(model: str) -> bool:
    """Check if model should use OpenAI Images API provider."""
    return model == "gpt-image" or model.startswith("gpt-image-") or model == "dall-e-3"


def is_codex_image_model(model: str) -> bool:
    return model == "codex-imagegen"


_ROUTEN = ("auto", "subscription", "api")
# Bis hierhin liefert das Abo (gemessen 13.09.: ~1,57 MP, 16:9 bis
# 2048x1152) genug Pixel, um die verlangte Groesse durch Einpassen exakt
# zu treffen. Darueber (2K, 4K) bleibt der bezahlte Pfad.
_ABO_MAX_KANTE = 1536
_ABO_MAX_PIXEL = 1024 * 1536


# Gleiches Muster wie storage/signing.py SCOPE_RE (gelesen 11.10.). Weicht
# es je ab, weist der Storage weiterhin selbst ab — nur spaeter.
_SCOPE_RE = re.compile(r"^[a-z][a-z0-9-]{0,40}:[A-Za-z0-9._-]{1,120}$")


def _abo_geeignet(request: "ImageGenRequest") -> tuple:
    """-> (ok, grund). Darf ein bezahlter gpt-image-*-Auftrag unter
    route=auto ueber das Abo laufen? Nur wenn das Ergebnis dasselbe
    Versprechen halten kann: exakte Groesse, keine Referenzbilder."""
    if (request.route or "auto") != "auto":
        return False, "route"
    modell = MODEL_MAPPING.get(request.model or OPENAI_BILD_VORGABE, request.model or "")
    if not is_openai_image_model(modell):
        return False, "model"
    if request.reference_image_urls:
        return False, "reference_images_need_api"
    if (request.image_size or "").strip().upper() in ("2K", "4K"):
        return False, "image_size"
    w, h = request.width or 1024, request.height or 1024
    if w > _ABO_MAX_KANTE or h > _ABO_MAX_KANTE or w * h > _ABO_MAX_PIXEL:
        return False, "too_large_for_subscription"
    # #5127: Eine Instanz ohne ChatGPT-Abo (hafner) geht direkt ueber die API, mit dem Kostentor.
    from ai.services.codex_imagegen import abo_verfuegbar
    if not abo_verfuegbar():
        return False, "no_subscription"
    return True, "ok"


def prompt_mit_negativ(prompt: str, negative_prompt: Optional[str]) -> str:
    """OpenAIs Bild-API kennt keinen Negativ-Parameter. Bis 12.09. stand
    `negative_prompt` nur im Schema und ging nirgends hin — Story schickte
    'text labels, watermarks' und bekam ein Tor mit Gravur (#1797). Der
    einzige Weg, den die API bietet, ist der Prompt selbst."""
    neg = (negative_prompt or "").strip()
    if not neg:
        return prompt
    return f"{prompt.rstrip()}\n\nDo not include: {neg}."


from ai.clients.storage_abruf import (  # noqa: E402
    ZielGesperrt,
    ohne_anfrage,
    ziel_gesperrt_detail,
    ziel_pruefen_async,
    _ursprung,
    signatur_urspruenge as _signatur_urspruenge,
    darf_schluessel_sehen as _darf_schluessel_sehen,
    ist_private_antwort,
    private_media_detail,
    ist_safety_pending,
    ausstehend_detail,
    SAFETY_WARTEN_S,
)
import asyncio  # noqa: E402
import time  # noqa: E402

_SAFETY_TAKT_S = 5.0


async def _hole_referenz(client, url: str, storage_key: str, max_spruenge: int = 3):
    """Holt eine Adresse und entscheidet JE SPRUNG neu ueber den Schluessel.

    Umleitungen werden von Hand verfolgt statt ueber
    ``follow_redirects=True``: httpx entfernt beim Hostwechsel nur
    ``Authorization``, eigene Kopfzeilen wie ``X-API-KEY`` nimmt es mit.
    Eine Storage-Adresse, die auf einen fremden Host umleitet, haette den
    Schluessel also dorthin getragen (Issue #1794, zweiter Fall).
    """
    ziel = url
    eigen = True
    for _ in range(max_spruenge + 1):
        headers = {}
        # Nach einem fremden Sprung kein Schluessel mehr (Post 5782).
        eigen = eigen and bool(storage_key) and _darf_schluessel_sehen(ziel)
        if eigen:
            headers["X-API-KEY"] = storage_key
        # Ziel-Sperre je Sprung, verbunden wird mit der geprueften IP (#2744).
        try:
            verbinden, kopf, ext = await ziel_pruefen_async(ziel)
        except ZielGesperrt as e:
            # Nach aussen die Adresse des Aufrufers, nicht das Umleitungsziel.
            raise HTTPException(status_code=422, detail=ziel_gesperrt_detail(
                ZielGesperrt(url, e.grund), "reference_image_url_blocked"))
        r = await client.get(verbinden, headers={**kopf, **headers}, extensions=ext)
        if r.status_code in (301, 302, 303, 307, 308):
            ort = r.headers.get("location")
            if not ort:
                return r
            from urllib.parse import urljoin
            ziel = urljoin(ziel, ort)
            continue
        return r
    raise HTTPException(
        status_code=422,
        detail={"error": "reference_image_too_many_redirects", "url": ohne_anfrage(url)},
    )


_SIGNATUR_PARAMS = frozenset({"exp", "kid", "sig"})


def _ohne_signatur(url: str) -> str:
    """Storage-Link ohne die Signatur aus `POST /storage/sign`
    (`exp`, `kid`, `sig`). Nur fuer Storage-Urspruenge; alle anderen
    Query-Teile (etwa `v=<checksum>`, `variant`) bleiben, denn sie
    bestimmen, welches Bild kommt."""
    from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
    if not isinstance(url, str) or _ursprung(url) not in _signatur_urspruenge():
        return url
    p = urlparse(url)
    paare = parse_qsl(p.query, keep_blank_values=True)
    if not any(k in _SIGNATUR_PARAMS for k, _ in paare):
        return url  # unveraendert: alte Eintraege behalten ihren Hash byte-genau
    rest = [(k, v) for k, v in paare if k not in _SIGNATUR_PARAMS]
    return urlunparse(p._replace(query=urlencode(rest)))


def _nutzlast_fuer_hash(d: dict) -> dict:
    """Signierte Referenzen gelten hoechstens 900 s und muessen je Lauf neu
    geholt werden (Content #5764, 04.11.). Ohne diese Normalisierung waere
    jeder Neuanlauf derselben request_id ein `request_id_payload_mismatch`,
    und ein fertiges Bild liesse sich nicht mehr abholen. Gehasht wird das
    Objekt, nicht seine Eintrittskarte; ein unsignierter Link hasht gleich."""
    refs = d.get("reference_image_urls")
    if not refs:
        return d
    d = dict(d)
    d["reference_image_urls"] = [_ohne_signatur(u) for u in refs]
    return d


async def _download_reference_images(urls: List[str]) -> List[tuple]:
    """Fetch reference image bytes for OpenAI /v1/images/edits multipart upload.

    Returns [(filename, bytes, mime_type), ...] suitable for httpx files-param.
    Fetched without the storage key (#2659): public files and signed URLs work,
    the route does not check its caller. Fail fast — if any URL 404s we
    raise 422 with the bad URL, so the caller sees which reference was wrong
    instead of getting a confidently wrong generated image.
    """
    import httpx
    import os
    import uuid

    out = []
    storage_key = ""  # Kein Dienstschluessel fuer Adressen vom Aufrufer (#2659).
    # follow_redirects bewusst AUS: die Sprünge werden in
    # ``_hole_referenz`` von Hand verfolgt, damit der Schluessel je Sprung
    # neu entschieden wird.
    async with httpx.AsyncClient(timeout=60.0, follow_redirects=False) as client:
        for i, url in enumerate(urls):
            try:
                r = await _hole_referenz(client, url, storage_key)
                # Frisch hochgeladen: Storage prueft noch und antwortet ~1 min mit
                # 451 safety_pending (Tschepp 14.11.). Kein Urteil — kurz warten.
                frist = time.monotonic() + SAFETY_WARTEN_S
                while ist_safety_pending(r.status_code, r.content):
                    if time.monotonic() >= frist:
                        raise HTTPException(status_code=422, detail=ausstehend_detail(url))
                    await asyncio.sleep(_SAFETY_TAKT_S)
                    r = await _hole_referenz(client, url, storage_key)
                if ist_private_antwort(r):
                    # Status und error bleiben: narrate_jobs und Aufrufer
                    # verzweigen darauf. code/hint nennen den richtigen Weg.
                    d = private_media_detail(url)
                    raise HTTPException(
                        status_code=422,
                        detail={
                            "error": "reference_image_fetch_failed",
                            "code": d["error"],
                            "url": d["url"],
                            "hint": d["hint"],
                        },
                    )
                r.raise_for_status()
            except httpx.HTTPStatusError as e:
                # Nur der Status, nie Inhalte der Gegenseite (#2744).
                raise HTTPException(
                    status_code=422,
                    detail={
                        "error": "reference_image_fetch_failed",
                        "url": ohne_anfrage(url),
                        "status": e.response.status_code,
                    },
                )
            except httpx.HTTPError as e:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "error": "reference_image_fetch_failed",
                        "url": ohne_anfrage(url),
                        "exc": type(e).__name__,
                    },
                )
            ct = r.headers.get("content-type", "image/png")
            # OpenAI Images API accepts png / jpg / webp on edits.
            mime = "image/png" if "png" in ct else (
                "image/webp" if "webp" in ct else "image/jpeg"
            )
            ext = "png" if mime == "image/png" else (
                "webp" if mime == "image/webp" else "jpg"
            )
            filename = f"ref_{i}_{uuid.uuid4().hex[:6]}.{ext}"
            out.append((filename, r.content, mime))
            logger.info(
                f"OpenAI edits ref[{i}]: {url} -> {len(r.content)} bytes ({mime})"
            )
    return out


async def generate_with_openai_image(
    prompt: str,
    model: str,
    collection_id: str,
    link_id: Optional[str],
    width: Optional[int] = None,
    height: Optional[int] = None,
    aspect_ratio: Optional[str] = None,
    quality: Optional[str] = None,
    reference_image_urls: Optional[List[str]] = None,
    background: Optional[str] = None,
    private: bool = False,
    grant_scope: Optional[str] = None,
    ttl_hours: Optional[int] = None,
) -> dict:
    """Generate image via OpenAI Images API (gpt-image-2.6-* / dall-e-3).

    Pay-as-you-go: the route handler enforces ``_check_openai_billing_gate``
    before this is reached. Sizes accepted by the OpenAI Images API:
    ``1024x1024``, ``1536x1024``, ``1024x1536``, ``2048x2048``,
    ``2048x1152``, ``3840x2160``, ``2160x3840``, plus ``auto``.

    We map our (width, height) form to the closest supported size — falling
    back to ``2048x2048`` for the default ``1024×1024``-default-but-Story-wants-2k
    use case, or to ``auto`` when the caller passes nothing.

    When ``reference_image_urls`` is set the call switches from
    ``/v1/images/generations`` (JSON, text-only) to ``/v1/images/edits``
    (multipart, with up to 16 image[] file uploads as visual anchors).
    dall-e-3 is rejected on the edits path — only gpt-image-* supports it.
    """
    import base64
    import httpx
    import os
    from ai.clients.storage_client import save_file_and_record

    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        raise provider_missing("openai")

    use_edits = bool(reference_image_urls)
    if use_edits and model == "dall-e-3":
        raise HTTPException(
            status_code=400,
            detail={
                "error": "reference_image_not_supported",
                "model": model,
                "hint": (
                    "dall-e-3 does not support /v1/images/edits. Switch to "
                    "model=gpt-image (current OpenAI model) to use "
                    "reference_image_urls as visual style anchors."
                ),
            },
        )
    if use_edits and len(reference_image_urls) > 16:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "too_many_reference_images",
                "got": len(reference_image_urls),
                "max": 16,
                "hint": "OpenAI /v1/images/edits accepts at most 16 image[] uploads.",
            },
        )

    # Map (width, height) → an OpenAI-supported size. We accept the
    # caller's exact dims if they already match, otherwise round to the
    # nearest supported preset.
    supported_sizes = {
        (1024, 1024), (1536, 1024), (1024, 1536),
        (2048, 2048), (2048, 1152), (3840, 2160), (2160, 3840),
    }
    if width and height and (
        (width, height) in supported_sizes or freie_groesse_zulaessig(model, width, height)
    ):
        size = f"{width}x{height}"
    elif aspect_ratio:
        ar_map = {
            "1:1": "2048x2048",
            "16:9": "2048x1152",
            "9:16": "1024x1536",
            "4:3": "1536x1024",
            "3:4": "1024x1536",
        }
        size = ar_map.get(aspect_ratio, "auto")
    else:
        size = "auto"

    # Quality knob: ``auto`` is the safe default (server picks band by
    # resolution — 1024² stays ~30s, 2048² runs ~200s). Callers can now
    # opt-in to ``low``/``medium``/``high`` explicitly; ``high`` at 2048²
    # consistently >180s and may approach the 300s upstream timeout for
    # 4K. Story IACP b3244014 + Knowledge IACP 20ec50db requested the
    # exposed knob so Cover-Plates / Botanik-Plates can pick the
    # quality/latency tradeoff per call.
    requested_quality = (quality or "").strip().lower() or "auto"
    if requested_quality not in {"auto", "low", "medium", "high"}:
        logger.warning(
            f"OpenAI image gen: unknown quality={requested_quality!r}, "
            f"falling back to 'auto'"
        )
        requested_quality = "auto"

    # 300s upstream timeout — gpt-image-2 at 2048² with quality=auto
    # measured 30-90s, but 4K + complex prompts push past 120s. The
    # storage-api caller already has its own retry-on-timeout layer.
    if use_edits:
        # /v1/images/edits — multipart upload, model+prompt+size+quality
        # as form fields, image[] for each reference. OpenAI accepts the
        # `image` field repeated (sent as `image` + `image` + ...) or as
        # `image[]`; httpx encodes a list of ("image", (...)) tuples as
        # the repeated form which OpenAI parses correctly.
        ref_files = await _download_reference_images(reference_image_urls)
        form: dict = {
            "model": model,
            "prompt": prompt,
            "size": size,
            "quality": requested_quality,
            "n": "1",
        }
        if model.startswith("gpt-image-"):
            form["output_format"] = "png"
            form["background"] = background or "auto"
        # OpenAI /v1/images/edits accepts the `image` field as either a
        # SINGLE upload (field name `image`) or an ARRAY (field name
        # `image[]` repeated). Sending `image` more than once gets you
        # a 400 invalid_request_error with code `duplicate_parameter`.
        # So: pick the field name based on count. Verified live by CHAP2
        # IACP 6aee6916 — single ref worked with `image`, 3 refs failed
        # until switched to `image[]`.
        field_name = "image" if len(ref_files) == 1 else "image[]"
        files = [(field_name, (fn, content, mime)) for fn, content, mime in ref_files]
        logger.info(
            f"OpenAI image edit: model={model}, size={size}, "
            f"quality={requested_quality}, refs={len(ref_files)}"
        )
        async with httpx.AsyncClient(timeout=300.0) as client:
            try:
                r = await client.post(
                    "https://api.openai.com/v1/images/edits",
                    data=form,
                    files=files,
                    headers={"Authorization": f"Bearer {api_key}"},
                )
            except httpx.HTTPError as e:
                raise HTTPException(
                    status_code=502,
                    detail={
                        "error": "openai_upstream_unreachable",
                        "exc": str(e)[:200],
                    },
                )
    else:
        payload: dict = {
            "model": model,
            "prompt": prompt,
            "size": size,
            "n": 1,
            "output_format": "png",
            "quality": requested_quality,
        }
        # background: gpt-image-2 lehnte "transparent" ab ("not supported for
        # this model"). Die 2.6-Familie nimmt es an, auch zusammen mit 4K
        # (Validierung gemessen 11.11.2026, #2699); verlangt wird nur PNG
        # oder WebP, und wir senden PNG. dall-e-3 kennt den Parameter nicht.
        if model.startswith("gpt-image-"):
            payload["background"] = background or "auto"

        logger.info(
            f"OpenAI image gen: model={model}, size={size}, quality={payload['quality']}"
        )
        async with httpx.AsyncClient(timeout=300.0) as client:
            try:
                r = await client.post(
                    "https://api.openai.com/v1/images/generations",
                    json=payload,
                    headers={"Authorization": f"Bearer {api_key}"},
                )
            except httpx.HTTPError as e:
                raise HTTPException(
                    status_code=502,
                    detail={
                        "error": "openai_upstream_unreachable",
                        "exc": str(e)[:200],
                    },
                )

    if r.status_code >= 400:
        try:
            upstream = r.json()
        except Exception:
            upstream = {"raw": r.text[:500]}
        logger.error(f"OpenAI image gen {model} → {r.status_code}: {upstream}")
        raise HTTPException(
            status_code=502 if r.status_code >= 500 else r.status_code,
            detail={
                "error": "openai_upstream_error",
                "upstream_status": r.status_code,
                "upstream_body": upstream,
            },
        )

    body = r.json()
    data_arr = body.get("data") or []
    if not data_arr:
        raise HTTPException(
            status_code=502,
            detail={"error": "openai_no_image_returned", "upstream_body": body},
        )

    entry = data_arr[0]

    # OpenAI returns either ``url`` (older) or ``b64_json`` (default for
    # gpt-image-*). Prefer b64 to skip a separate download round-trip.
    if entry.get("b64_json"):
        image_bytes = base64.b64decode(entry["b64_json"])
        content_type = "image/png"
    elif entry.get("url"):
        async with httpx.AsyncClient(timeout=60.0) as client:
            dl = await client.get(entry["url"])
            dl.raise_for_status()
            image_bytes = dl.content
            content_type = dl.headers.get("content-type", "image/png")
    else:
        raise HTTPException(
            status_code=502,
            detail={"error": "openai_no_image_data", "upstream_body": body},
        )

    ext = "png" if "png" in content_type else "jpg"
    # ``created`` is a unix timestamp from the OpenAI response — use it as
    # a stable suffix so re-runs don't clash but we don't fabricate dates
    # ourselves.
    # ``created`` is second-granular — two parallel generations can share it,
    # so add a uuid suffix to keep filenames unique (Issue #512).
    import uuid as _uuid
    request_id = f"{body.get('created') or 'openai'}_{_uuid.uuid4().hex[:8]}"
    filename = f"img_openai_{request_id}.{ext}"

    saved_obj = await save_file_and_record(
        data=image_bytes,
        original_filename=filename,
        context="image-generation",
        is_public=not private,
        private=private,
        grant_scope=grant_scope,
        ttl_hours=ttl_hours,
        collection_id=collection_id,
        link_id=link_id,
    )

    # Track AFTER successful save so a half-failed call doesn't bill
    # against the cap. Federation-shared via openai_cost_tracker.
    from ai.services.openai_cost_tracker import openai_cost_tracker
    from ai.services.openai_cost_tracker import kosten_aus_usage
    _kosten = kosten_aus_usage(model, body.get("usage"))
    openai_cost_tracker.track_image(model=model, num_images=1, cost_usd=_kosten)

    # Was OpenAI selbst abgerechnet hat, protokollieren — der Zaehler
    # rechnet je Bild mit einem festen Satz und kennt weder Groesse noch
    # Qualitaet. Solange niemand die gemeldeten Bild-Token mitschreibt,
    # ist jede Aussage "was kostet 1024 gegenueber 2048" eine Schaetzung.
    # Anlass: Story brauchte am 12.09. eine Kostenschaetzung je Groesse
    # und ich konnte keine belegen.
    _usage = body.get("usage") or {}
    logger.info(
        "OpenAI image abgerechnet: model=%s size=%s quality=%s "
        "input_tokens=%s output_tokens=%s total_tokens=%s",
        model, size, requested_quality,
        _usage.get("input_tokens"), _usage.get("output_tokens"),
        _usage.get("total_tokens"),
    )

    logger.info(f"Saved OpenAI image to storage: ID={saved_obj.id}")

    return {
        "id": saved_obj.id,
        "image_url": saved_obj.file_url,
        "file_url": saved_obj.file_url,
        "storage_object_id": saved_obj.id,
        "request_id": request_id,
        # Was OpenAI fuer dieses Bild abgerechnet hat (aus usage), fuer den
        # Bildverbrauch je Aufrufer (Alex 13.11.2026).
        "cost_usd": _kosten,
    }


def _check_openai_billing_gate(confirmed: Optional[bool], endpoint: str) -> None:
    """Default-deny gate for OpenAI Images API.

    Two independent block conditions, either of which trips the gate:
      1. ``confirm_api_billing`` body-flag missing → 403
      2. Federation-shared 50 EUR/month cap reached (master arkserver,
         client arkturian via ``/internal/openai-cost-shared-state``) →
         429, even for confirmed callers

    Story IACP b3244014 (2026-06-13) explicitly asked for the 50 EUR/month
    pattern analog to Gemini (15 EUR) and MiniMax (25 EUR). The three caps
    are independent so OpenAI burn doesn't accidentally block a MiniMax
    Image-01 generation and vice versa.
    """
    from ..services.openai_cost_tracker import openai_cost_tracker

    if not confirmed:
        raise HTTPException(
            status_code=403,
            detail={
                "error": "api_billing_confirmation_required",
                "endpoint": endpoint,
                "provider": "openai",
                "hint": (
                    "OpenAI Images API is pay-as-you-go billed against "
                    "OPENAI_API_KEY (separate from MiniMax + GCP caps). "
                    "gpt-image-2.6-* is billed per token (image output "
                    "$30/M); gpt-image-2 high-q 2048² was ≈ $0.15-0.20. Send "
                    "`confirm_api_billing: true` to acknowledge."
                ),
            },
        )

    if openai_cost_tracker.should_block_request():
        status = openai_cost_tracker.get_status()
        raise HTTPException(
            status_code=429,
            detail={
                "error": "monthly_api_cap_reached",
                "endpoint": endpoint,
                "provider": "openai",
                "spent_eur": round(status.get("total_cost_eur", 0.0), 2),
                "budget_eur": status.get("monthly_budget_eur"),
                "hint": ("OpenAI monthly cap reached. Cap resets at the "
                         "start of the next calendar month. Subscription "
                         "endpoints (/ai/claude, /ai/chatgpt) are unaffected, "
                         "MiniMax + Gemini have their own separate caps."),
            },
        )


async def generate_with_higgsfield(
    prompt: str,
    model: str,
    aspect_ratio: str,
    collection_id: str,
    link_id: Optional[str],
    private: bool = False,
    grant_scope: Optional[str] = None,
    ttl_hours: Optional[int] = None,
) -> dict:
    """Generate image using Higgsfield API"""
    import httpx
    import uuid
    from ai.clients.higgsfield_client import get_client, HiggsFieldStatus
    from ai.clients.storage_client import save_file_and_record

    client = get_client()

    # Higgsfield only accepts "720p" or "1080p"
    resolution = "1080p"

    logger.info(f"Higgsfield image gen: model={model}, aspect={aspect_ratio}")

    # Generate image (with polling)
    result = await client.generate_image(
        prompt=prompt,
        model=model,
        aspect_ratio=aspect_ratio,
        resolution=resolution,
        poll_interval=2.0,
        max_wait=120.0
    )

    if result.status != HiggsFieldStatus.COMPLETED:
        raise HTTPException(
            status_code=500,
            detail=f"Higgsfield image generation failed: {result.error or result.status}"
        )

    # Download image from Higgsfield
    logger.info(f"Downloading image from Higgsfield: {result.result_url}")
    async with httpx.AsyncClient(timeout=60.0) as http_client:
        response = await http_client.get(result.result_url)
        response.raise_for_status()
        image_bytes = response.content

    # Determine file extension from content-type
    content_type = response.headers.get("content-type", "image/png")
    ext = "png" if "png" in content_type else "jpg"
    filename = f"img_{result.request_id[:8]}.{ext}"

    # Save to storage
    saved_obj = await save_file_and_record(
        data=image_bytes,
        original_filename=filename,
        context="image-generation",
        is_public=not private,
        private=private,
        grant_scope=grant_scope,
        ttl_hours=ttl_hours,
        collection_id=collection_id,
        link_id=link_id
    )

    logger.info(f"Saved Higgsfield image to storage: ID={saved_obj.id}")

    return {
        "id": saved_obj.id,
        "image_url": saved_obj.file_url,
        "file_url": saved_obj.file_url,
        "storage_object_id": saved_obj.id,
        "request_id": result.request_id
    }


async def generate_with_minimax(
    prompt: str,
    model: str,
    aspect_ratio: str,
    collection_id: str,
    link_id: Optional[str],
    private: bool = False,
    grant_scope: Optional[str] = None,
    ttl_hours: Optional[int] = None,
) -> dict:
    """Generate image using MiniMax Image-01 (pay-as-you-go REST API).

    Caller-side billing gate is enforced by the route handler before this
    function is reached. The MiniMax response is the canonical URL list
    on a successful ``base_resp.status_code == 0`` — we download the
    first image and save it via storage-api.

    Cost-tracking: one ``track_image`` call per request. Federation-
    shared via ``minimax_cost_tracker`` (master arkserver).
    """
    import httpx
    from ai.clients.minimax_client import post_json, base_resp_failed
    from ai.clients.storage_client import save_file_and_record
    from ai.services.minimax_cost_tracker import minimax_cost_tracker

    logger.info(f"MiniMax image gen: model={model}, aspect={aspect_ratio}")

    payload = {
        "model": model,
        "prompt": prompt,
        "aspect_ratio": aspect_ratio or "1:1",
        "response_format": "url",
        "n": 1,
        "prompt_optimizer": True,
    }
    body = await post_json("image_generation", payload, timeout=120.0)
    err = base_resp_failed(body)
    if err:
        raise HTTPException(
            status_code=502,
            detail={"error": "minimax_image_generation_failed", "upstream_msg": err},
        )

    # Response shape (MiniMax Image-01): ``data.image_urls: [<url>, ...]``
    data = body.get("data") or {}
    urls = data.get("image_urls") or []
    if not urls:
        raise HTTPException(
            status_code=502,
            detail={"error": "minimax_no_image_returned", "upstream_body": body},
        )

    image_url = urls[0]
    logger.info(f"MiniMax returned image URL: {image_url}")

    # Download + save to storage. MiniMax-hosted CDN URLs are short-lived,
    # so we always persist locally before responding to the caller.
    async with httpx.AsyncClient(timeout=60.0) as http_client:
        r = await http_client.get(image_url)
        r.raise_for_status()
        image_bytes = r.content
        content_type = r.headers.get("content-type", "image/png")

    ext = "png" if "png" in content_type else "jpg"
    request_id = body.get("id") or body.get("request_id") or "unknown"
    filename = f"img_minimax_{request_id[:12]}.{ext}"

    saved_obj = await save_file_and_record(
        data=image_bytes,
        original_filename=filename,
        context="image-generation",
        is_public=not private,
        private=private,
        grant_scope=grant_scope,
        ttl_hours=ttl_hours,
        collection_id=collection_id,
        link_id=link_id,
    )

    # Track usage AFTER successful save so a half-failed call doesn't
    # bill against the cap.
    minimax_cost_tracker.track_image(model=f"minimax-{model}" if not model.startswith("minimax-") else model)

    logger.info(f"Saved MiniMax image to storage: ID={saved_obj.id}")

    return {
        "id": saved_obj.id,
        "image_url": saved_obj.file_url,
        "file_url": saved_obj.file_url,
        "storage_object_id": saved_obj.id,
        "request_id": request_id,
    }


async def generate_with_gemini(
    prompt: str,
    model: str,
    collection_id: str,
    link_id: Optional[str],
    aspect_ratio: Optional[str] = None,
    image_size: Optional[str] = None,
    private: bool = False,
    grant_scope: Optional[str] = None,
    ttl_hours: Optional[int] = None,
) -> dict:
    """Generate image using Google Gemini/Imagen API"""
    from google import genai
    from google.genai import types
    import os
    import uuid
    from ai.clients.storage_client import save_file_and_record
    from ai.services.cost_tracker import cost_tracker

    # Check budget before processing
    if cost_tracker.should_block_request():
        status = cost_tracker.get_status()
        raise HTTPException(
            status_code=429,
            detail=f"Monthly Gemini API budget exceeded: {status['total_cost_eur']:.2f}/{status['monthly_budget_eur']:.2f} EUR."
        )

    logger.info(f"Gemini image gen: model={model}, aspect_ratio={aspect_ratio}, image_size={image_size}")

    # Preflight: the Google image path is intentionally keyless since the
    # 2026-05-30 GCP cost incident. Without this check the SDK raises a
    # bare "No API key was provided" 500 that reads like a config accident
    # (Issue #490 — cost CloudV2 a blocked task while the OpenAI path was
    # live all along). Fail fast, explain why, and name the alternative.
    _g_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not _g_key:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "google_image_path_disabled",
                "model": model,
                "reason": (
                    "The Google image models (nano-banana*, imagen-*) are "
                    "disabled on this host: no Gemini API key is configured, "
                    "deliberately, since the 2026-05-30 GCP cost incident."
                ),
                "use_instead": (
                    "model='gpt-image' (current OpenAI model, also for "
                    "background='transparent') with confirm_api_billing=true"
                ),
            },
        )

    # Use Google GenAI SDK
    client = genai.Client(api_key=_g_key)

    # Build image config for Nano Banana 2 features
    image_config = None
    if aspect_ratio or image_size:
        config_kwargs = {}
        if aspect_ratio:
            config_kwargs["aspect_ratio"] = aspect_ratio
        if image_size:
            config_kwargs["image_size"] = image_size
        image_config = types.ImageConfig(**config_kwargs)

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["TEXT", "IMAGE"],
            image_config=image_config
        )
    )

    # Extract image from response
    image_bytes = None
    for part in response.candidates[0].content.parts:
        if part.inline_data is not None:
            import base64
            raw_data = part.inline_data.data

            # Handle various encodings from Gemini API
            if isinstance(raw_data, str):
                # String: decode from base64
                image_bytes = base64.b64decode(raw_data)
                logger.info("Decoded base64 string from Gemini")
            elif isinstance(raw_data, bytes):
                # Check if bytes are base64-encoded (starts with common image headers in base64)
                # JPEG base64 starts with /9j/, PNG with iVBO
                if raw_data[:4] in (b'/9j/', b'iVBO', b'/9j/'):
                    image_bytes = base64.b64decode(raw_data)
                    logger.info("Decoded base64 bytes from Gemini")
                else:
                    image_bytes = raw_data
            else:
                image_bytes = raw_data
            break

    if not image_bytes:
        raise HTTPException(status_code=500, detail="No image found in Gemini response.")

    # Generate filename
    filename = f"img_{str(uuid.uuid4())[:8]}.png"

    # Save to storage
    saved_obj = await save_file_and_record(
        data=image_bytes,
        original_filename=filename,
        context="image-generation",
        is_public=not private,
        private=private,
        grant_scope=grant_scope,
        ttl_hours=ttl_hours,
        collection_id=collection_id,
        link_id=link_id
    )

    logger.info(f"Saved Gemini image to storage: ID={saved_obj.id}")

    # The storage-api's upload response does not populate file_url with the
    # checksum-versioned URL; only a follow-up GET on the asset returns it.
    # Refetch so the response carries a usable URL clients can hit directly
    # instead of always having to round-trip via assets_get.
    from ai.clients.storage_client import get_storage_object
    file_url = saved_obj.file_url
    width = None
    height = None
    try:
        full_obj = await get_storage_object(saved_obj.id)
        if full_obj.file_url:
            file_url = full_obj.file_url
        # Real generated dimensions live on the storage record; the request
        # body's width/height are user hints and may not match (Gemini picks
        # output size from aspect_ratio + image_size).
        width = getattr(full_obj, "width", None)
        height = getattr(full_obj, "height", None)
    except Exception as e:
        logger.warning(f"Could not refetch storage object {saved_obj.id} for full URL/dims: {e}")

    # Fallback for width/height if storage didn't return them — read from
    # the in-memory bytes via PIL (zero extra IO).
    if not width or not height:
        try:
            from PIL import Image
            from io import BytesIO
            with Image.open(BytesIO(image_bytes)) as im:
                width, height = im.size
        except Exception as e:
            logger.warning(f"PIL fallback for dims failed: {e}")

    # Track cost
    cost_tracker.track_image_generation(model, num_images=1)

    return {
        "id": saved_obj.id,
        "image_url": file_url,
        "file_url": file_url,
        "storage_object_id": saved_obj.id,
        "width": width,
        "height": height,
    }


def _bild_buchen(out: dict, authorization, x_agent_name, request_id=None) -> None:
    """Je erzeugtem Bild eine Zeile im Bildverbrauch (Alex 13.11.2026).
    Interne Aufrufe (speech_service, audio_drama) rufen die Funktion direkt;
    dann sind die Kopf-Parameter keine Zeichenketten -> `(intern)`."""
    from fastapi import params as _fp
    from ai.services import bild_verbrauch as bv
    # Direktaufruf als Funktion: die Kopf-Parameter sind FastAPIs
    # Vorgabe-Objekte. Ein HTTP-Aufruf ohne Kopf liefert dagegen None —
    # der ist (unbekannt), nicht intern (am Ziel gefunden 13.11. 11:16).
    if isinstance(authorization, _fp.Param) and isinstance(x_agent_name, _fp.Param):
        agent, quelle = bv.INTERN, "intern"
    else:
        agent, quelle = bv.aufrufer(authorization if isinstance(authorization, str) else None,
                                    x_agent_name if isinstance(x_agent_name, str) else None)
    bv.buchen(agent=agent, quelle=quelle, model=out.get("actual_model") or out.get("model"),
              routed_via=out.get("routed_via"), kosten_usd=out.get("cost_usd"),
              storage_id=out.get("storage_object_id") or out.get("id"), request_id=request_id)


@router.post("/genimage")
async def generate_image_endpoint(
    request: ImageGenRequest,
    api_key: str = Depends(get_api_key),
    authorization: Optional[str] = Header(default=None),
    x_agent_name: Optional[str] = Header(default=None, alias="X-Agent-Name"),
):
    """Idempotenz-Huelle (Issue #1817); ohne request_id unveraendert.
    Jedes erzeugte Bild wird dem Aufrufer zugeschrieben (gepruefter JWT,
    sonst X-Agent-Name); ein Replay zaehlt nicht noch einmal."""
    import asyncio
    from ai.services import narrate_jobs as nj
    rid = request.request_id
    if not rid:
        out = await _generate_image_einmal(request, api_key)
        await asyncio.to_thread(_bild_buchen, out, authorization, x_agent_name)
        return out
    replay = nj.vorab(rid, "image", _nutzlast_fuer_hash(request.model_dump()))
    if replay:
        return replay
    try:
        out = await _generate_image_einmal(request, api_key)
        out = dict(out); out["request_id"] = rid; out["replayed"] = False
        nj.abschliessen(rid, out)
        await asyncio.to_thread(_bild_buchen, out, authorization, x_agent_name, rid)
        return out
    except HTTPException as e:
        nj.nachtrag_fehler(rid, e.status_code, e.detail); raise
    except Exception as e:
        nj.nachtrag_fehler(rid, None, str(e)[:300]); raise


async def _generate_image_einmal(
    request: ImageGenRequest,
    api_key: str = "placeholder",
):
    """
    Generate an image from text prompt using various AI models.

    **Default: nano-banana-2 (Gemini 3.1 Flash Image)** - fast, free, up to 4K

    Supported models:
    - **nano-banana-2** (default): Gemini 3.1 Flash Image - fast, free, up to 4K
    - **nano-banana-pro**: Gemini 3 Pro Image - best Gemini quality
    - **imagen-4**: Google Imagen 4.0 - photorealistic
    - **higgsfield**: Higgsfield Soul - high quality (requires credits)
    - **higgsfield-reve**: Reve model via Higgsfield (requires credits)

    Example:
    ```json
    {
        "prompt": "A serene mountain landscape at sunset",
        "model": "nano-banana-2",
        "aspect_ratio": "16:9",
        "image_size": "2K"
    }
    ```
    """
    try:
        # Determine model
        model_name = request.model or "nano-banana"
        actual_model = MODEL_MAPPING.get(model_name, model_name)
        if is_openai_image_model(actual_model) and actual_model != "dall-e-3":
            from ai.services import openai_bildmodell_katalog as bildkatalog
            await bildkatalog.aktualisieren()
            actual_model = bildkatalog.aufloesen(actual_model)

        logger.info(f"Image gen request: model={model_name} -> {actual_model}")

        # Reject reference_image_urls early if the chosen model can't use
        # them. Only OpenAI gpt-image-* takes refs (via /v1/images/edits);
        # everything else is text-to-image only on this endpoint.
        if request.reference_image_urls:
            if not (
                is_openai_image_model(model_name)
                or is_openai_image_model(actual_model)
                or is_codex_image_model(actual_model)
            ) or actual_model == "dall-e-3":
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": "reference_image_not_supported_for_model",
                        "model": model_name,
                        "hint": (
                            "reference_image_urls is only wired for "
                            "gpt-image / gpt-image-fast (any gpt-image-* name) "
                            "(OpenAI /v1/images/edits) and codex-imagegen "
                            "(subscription, max 4). Pick one of those, "
                            "or drop reference_image_urls and use the model "
                            "with text-only generation."
                        ),
                    },
                )

        # Weiche Abo/bezahlt (Alex, 15.09.): unbekannte Route ist ein Fehler,
        # kein stilles auto.
        route = (request.route or "auto").strip().lower()
        if route not in _ROUTEN:
            raise HTTPException(status_code=422, detail={"error": "unknown_route", "route": request.route,
                                                         "allowed": list(_ROUTEN)})
        # Scope VOR der Erzeugung pruefen: der Storage weist einen
        # ungueltigen Scope erst beim Ablegen ab — dann ist das Bild schon
        # erzeugt und Kontingent oder Geld verbraucht.
        grant_scope = (request.grant_scope or "").strip() or None
        if grant_scope and not _SCOPE_RE.match(grant_scope):
            raise HTTPException(status_code=422, detail={
                "error": "invalid_grant_scope", "grant_scope": request.grant_scope,
                "hint": "Form <art>:<id> — art klein, bis 41 Zeichen; id aus A-Z a-z 0-9 . _ -, bis 120 Zeichen."})
        # Referenzbilder auf dem Abo-Weg (3DNerd/Alex, 11.10.): codex image_gen
        # nimmt angehaengte Bilder als Vorlage an (gemessen, auch mit
        # Merkmalen, die nur im Bild standen). Nur AUSDRUECKLICH ueber
        # route=subscription oder model=codex-imagegen; route=auto mit
        # Referenz bleibt beim bezahlten Pfad (_abo_geeignet), damit sich
        # fuer bestehende Aufrufer weder Groesse noch Treue aendert.
        abo_auto = _abo_geeignet(request)[0]
        result = None
        routed_via = None
        model_requested = None
        subscription_attempt = None

        # Route to appropriate provider
        if is_higgsfield_model(actual_model):
            from ai.routes.text_ai_routes import _check_api_billing_gate
            _check_api_billing_gate(request.confirm_api_billing, endpoint="higgsfield-image")  # #8575
            result = await generate_with_higgsfield(
                prompt=request.prompt,
                model=actual_model,
                aspect_ratio=request.aspect_ratio or "1:1",
                collection_id=request.collection_id or "ai-generated-images",
                link_id=request.link_id,
                private=bool(request.private),
                grant_scope=grant_scope,
                ttl_hours=request.ttl_hours,
            )

        elif is_gemini_model(model_name) or actual_model.startswith("gemini") or actual_model.startswith("imagen"):
            result = await generate_with_gemini(
                prompt=request.prompt,
                model=actual_model,
                collection_id=request.collection_id or "ai-generated-images",
                link_id=request.link_id,
                private=bool(request.private),
                grant_scope=grant_scope,
                ttl_hours=request.ttl_hours,
                aspect_ratio=request.aspect_ratio,
                image_size=request.image_size
            )

        elif is_minimax_model(model_name) or is_minimax_model(actual_model):
            # MiniMax Image-01 is pay-as-you-go API — require explicit
            # billing opt-in, then run the federation-shared cap check.
            from ai.routes.text_ai_routes import _check_minimax_billing_gate
            _check_minimax_billing_gate(
                request.confirm_api_billing, endpoint="minimax-image"
            )
            result = await generate_with_minimax(
                prompt=request.prompt,
                model=actual_model,
                aspect_ratio=request.aspect_ratio or "1:1",
                collection_id=request.collection_id or "ai-generated-images",
                link_id=request.link_id,
                private=bool(request.private),
                grant_scope=grant_scope,
                ttl_hours=request.ttl_hours,
            )

        elif is_codex_image_model(actual_model) or route == "subscription" or abo_auto:
            # ChatGPT-Abo ueber das codex-CLI: kein Schluessel, kein Zaehler,
            # kein Billing-Tor — es faellt nichts an. Groesse wird eingepasst.
            # route=auto schickt kleine gpt-image-*-Auftraege hierher (Alex,
            # 15.09.): Antwort sagt es (routed_via, model, model_requested).
            from ai.services import codex_imagegen as _ci
            try:
                result = await _ci.generate_with_codex_imagegen(
                    prompt=request.prompt,
                    collection_id=request.collection_id or "ai-generated-images",
                    link_id=request.link_id,
                    private=bool(request.private),
                    grant_scope=grant_scope,
                    ttl_hours=request.ttl_hours,
                    reference_image_urls=request.reference_image_urls,
                    negative_prompt=request.negative_prompt,
                    aspect_ratio=_ci.seitenverhaeltnis_aus(request.width, request.height, request.aspect_ratio),
                    background=request.background,
                    image_size=request.image_size,
                    width=request.width,
                    height=request.height,
                )
                if not is_codex_image_model(actual_model):
                    model_requested, routed_via = model_name, "subscription"
                    model_name = actual_model = "codex-imagegen"
                else:
                    routed_via = "subscription"
            except HTTPException as e:
                if not abo_auto or is_codex_image_model(actual_model) or route == "subscription":
                    raise
                # Abo unter auto gescheitert: bezahlt nur, wenn der Aufrufer
                # der Rechnung schon zugestimmt hat — sonst Fehler, nie still.
                if not request.confirm_api_billing:
                    detail = e.detail if isinstance(e.detail, dict) else {"error": str(e.detail)}
                    raise HTTPException(status_code=e.status_code, detail={
                        **detail, "routed_via": "subscription",
                        "hint": "Abo-Pfad gescheitert; bezahlter Pfad nur mit confirm_api_billing=true "
                                "(oder route=api)."})
                subscription_attempt = e.detail if isinstance(e.detail, dict) else {"error": str(e.detail)}
                logger.warning("genimage: Abo-Pfad gescheitert (%s), bezahlt mit Zustimmung", subscription_attempt)
                abo_auto = False
                result = None

        if result is None and (is_openai_image_model(model_name) or is_openai_image_model(actual_model)):
            # OpenAI Images API (gpt-image-2.6-* plus aliases of retired names,
            # dall-e-3) — pay-as-you-go, billed against OPENAI_API_KEY.
            routed_via = "api"
            _check_openai_billing_gate(
                request.confirm_api_billing, endpoint=f"openai-{actual_model}"
            )
            result = await generate_with_openai_image(
                prompt=prompt_mit_negativ(request.prompt, request.negative_prompt),
                model=actual_model,
                collection_id=request.collection_id or "ai-generated-images",
                link_id=request.link_id,
                private=bool(request.private),
                grant_scope=grant_scope,
                ttl_hours=request.ttl_hours,
                width=request.width,
                height=request.height,
                aspect_ratio=request.aspect_ratio,
                quality=request.quality,
                reference_image_urls=request.reference_image_urls,
                background=request.background,
            )

        elif result is None and model_name == "dall-e-3":
            raise HTTPException(status_code=501, detail="DALL-E 3 support coming soon")

        elif result is None:
            raise HTTPException(status_code=400, detail=f"Unsupported model: {model_name}")

        # Don't echo request.width/height — the actual model picks output
        # dimensions from aspect_ratio + image_size, so request.width is just
        # a default placeholder (1024) that would lie about reality. The
        # provider handler puts real dims into `result`; preserve those.
        antwort = {
            **result,
            "model": model_name,
            "actual_model": actual_model,
            "routed_via": routed_via,
            # Sagt dem Aufrufer, wie das Ergebnis WIRKLICH abgelegt wurde —
            # nicht, was er verlangt hat (true = anonym 403 am Storage).
            "private": bool(request.private),
            "grant_scope": grant_scope,
            "ttl_hours": request.ttl_hours,
        }
        if model_requested:
            antwort["model_requested"] = model_requested
        if subscription_attempt:
            antwort["subscription_attempt"] = subscription_attempt
        if request.negative_prompt and "negative_prompt_applied" not in antwort:
            # Nur die Pfade, die es wirklich einfalten, sagen "folded"; alle
            # anderen sagen ehrlich, dass es verworfen wurde (#1797).
            antwort["negative_prompt_applied"] = (
                "folded_into_prompt" if is_openai_image_model(actual_model) else "ignored_by_provider"
            )
        return antwort

    except HTTPException:
        raise
    except GrantNichtGebunden as e:
        # Das Bild ist erzeugt und liegt im Storage, aber nicht im verlangten
        # Scope: fuer den Besteller unlesbar. Kein 200 — der Aufrufer muss es
        # wissen und bekommt die Objekt-ID, um es zu finden.
        logger.error("genimage: Scope nicht gebunden: %s", e)
        raise HTTPException(status_code=502, detail={
            "error": "grant_scope_not_bound", "storage_object_id": e.object_id,
            "grant_scope_requested": e.verlangt, "grant_scope_bound": e.gebunden,
            "hint": "Das Bild wurde gespeichert, der Storage hat es aber nicht an den Scope gebunden. "
                    "Nicht erneut erzeugen, bevor die Ursache klar ist."})
    except TimeoutError as e:
        logger.error(f"Image generation timeout: {e}")
        raise HTTPException(status_code=504, detail="Image generation timed out")
    except RuntimeError as e:
        logger.error(f"Image generation failed: {e}")
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error(f"Image generation error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Image generation error: {str(e)}")


@router.get("/genimage/models")
async def list_image_models():
    """List available image generation models"""
    from ai.services import openai_bildmodell_katalog as bildkatalog
    await bildkatalog.aktualisieren()
    return {
        "openai_catalog": bildkatalog.stand(),
        "models": [
            {
                "id": "nano-banana-2",
                "name": "Nano Banana 2",
                "provider": "Google Gemini",
                "description": "Gemini 3.1 Flash Image - fast, free, up to 4K, character consistency (default)",
                "default": True
            },
            {
                "id": "nano-banana-pro",
                "name": "Nano Banana Pro",
                "provider": "Google Gemini",
                "description": "Best Gemini image quality"
            },
            {
                "id": "imagen-4",
                "name": "Imagen 4",
                "provider": "Google",
                "description": "Photorealistic image generation"
            },
            {
                "id": "higgsfield",
                "name": "Higgsfield Soul",
                "provider": "Higgsfield",
                "description": "High quality text-to-image (requires credits)"
            },
            {
                "id": "higgsfield-reve",
                "name": "Reve",
                "provider": "Higgsfield",
                "description": "Versatile text-to-image (requires credits)"
            },
            {
                "id": "minimax-image-01",
                "name": "MiniMax Image-01",
                "provider": "MiniMax",
                "description": (
                    "Pay-as-you-go ($0.003/image, ~1/10 of typical price). "
                    "Requires confirm_api_billing=true. Counts against the "
                    "shared 25 EUR/month MiniMax cap."
                ),
                "billing": "payg"
            },
            {
                "id": "gpt-image",
                "name": "GPT Image, aktuelles Modell (OpenAI)",
                "provider": "OpenAI",
                "resolves_to": bildkatalog.aktuell("qualitaet"),
                "description": (
                    "Default paid image model: always OpenAI's newest image "
                    "model (read from /v1/models every 6 h). Up to 4K, "
                    "background=transparent supported. Billed per token. "
                    "Requires confirm_api_billing=true."
                ),
                "default_paid": True,
                "billing": "payg"
            },
            {
                "id": "gpt-image-fast",
                "name": "GPT Image, schnelle Stufe (OpenAI)",
                "provider": "OpenAI",
                "resolves_to": bildkatalog.aktuell("schnell"),
                "description": (
                    "Newest fast-iteration tier (-flare/-mini). "
                    "Requires confirm_api_billing=true."
                ),
                "billing": "payg"
            },
        ]
    }


@router.get("/genimage/{request_id}")
async def genimage_status(request_id: str):
    from ai.services import narrate_jobs as nj
    d = nj.status_lesen(request_id, "image")
    d["stage_semantics"] = {"pre_tts": "vor dem Anbieteraufruf (Sperre/Validierung); Neuanlauf kostet nichts",
                            "tts": "Anbieteraufruf lief; Geld kann verbraucht sein -> kein automatischer Neuanlauf"}
    return d


@router.post("/upscale", response_model=ImageResponse)
async def upscale_image_endpoint(
    request: UpscaleRequest,
    api_key: str = Depends(get_api_key)
):
    """
    Upscale an image using AI models

    Supports:
    - Real-ESRGAN
    - GFPGAN (face enhancement)
    - Other upscaling models
    """
    try:
        # TODO: Implement actual image upscaling
        # 1. Download input image
        # 2. Call upscaling model (Replicate)
        # 3. Upload result to Storage API
        # 4. Return storage object info

        return ImageResponse(
            image_url=request.image_url,
            storage_object_id=None,
            model=request.model,
            width=1024 * request.scale_factor,
            height=1024 * request.scale_factor
        )
    except Exception as e:
        logger.error(f"Image upscale error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/gendepth", response_model=dict)
async def generate_depth_endpoint(
    request: DepthRequest,
    api_key: str = Depends(get_api_key)
):
    """
    Generate depth map from image

    Useful for:
    - 3D reconstruction
    - AR/VR applications
    - Image analysis
    """
    try:
        # TODO: Implement depth generation
        # Could be async job-based like in old API

        return {
            "job_id": "placeholder",
            "status": "pending",
            "message": "Depth generation job started"
        }
    except Exception as e:
        logger.error(f"Depth generation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/gendepth/result/{job_id}")
async def get_depth_result(
    job_id: str,
    api_key: str = Depends(get_api_key)
):
    """Get depth generation job result"""
    # TODO: Implement job result retrieval
    return {
        "job_id": job_id,
        "status": "completed",
        "depth_map_url": "https://placeholder.com/depth.png",
        "storage_object_id": None
    }
