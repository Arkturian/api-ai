"""#5109: Referenzbilder aus dem eigenen Storage einer Kundeninstanz.

Auf hafner (Cloud 63039bb2) gab eine signierte Adresse des eigenen Storage
(`https://<instanz>/svc/storage/storage/media/13?exp…`) 422 `own_node_address`: Der Name
zeigt auf den Hub, und die api-ai kannte ihren Storage nur als http://127.0.0.1:8002.
Mit `STORAGE_PUBLIC_URL` (derselbe Wert wie bei der cloud-api der Instanz) geht so eine
Adresse direkt an den Storage dieser Instanz, Signatur unveraendert, ohne Schluessel.

Kein Netz: `_aufloesen` und MockTransport stellt der Test.
"""
import httpx
import pytest
from fastapi import HTTPException

from ai.clients import storage_abruf as s
from ai.routes import image_ai_routes as g

pytestmark = pytest.mark.ziel_echt

HUB = "192.46.232.130"
OEFFENTLICH = "https://hafner.example/svc/storage"
SIGNIERT = "https://hafner.example/svc/storage/storage/media/13?variant=full&exp=1&kid=k1&sig=abc"


@pytest.fixture(autouse=True)
def _umgebung(monkeypatch):
    monkeypatch.setenv("STORAGE_API_URL", "http://127.0.0.1:8002")
    monkeypatch.setenv("STORAGE_PUBLIC_URL", OEFFENTLICH)
    monkeypatch.delenv("STORAGE_EXTRA_HOSTS", raising=False)
    monkeypatch.delenv("AI_REFERENZ_FREIGABE", raising=False)

    def aufloesen(host, port):
        if host == "hafner.example":
            return [HUB]
        import ipaddress
        ipaddress.ip_address(host)
        return [host]

    monkeypatch.setattr(s, "_aufloesen", aufloesen)


def test_signierte_eigene_adresse_geht_an_den_lokalen_storage():
    verbinden, kopf, ext = s.ziel_pruefen(SIGNIERT)
    assert verbinden == "http://127.0.0.1:8002/storage/media/13?variant=full&exp=1&kid=k1&sig=abc"
    assert ext == {}


def test_ohne_oeffentliche_adresse_bleibt_die_sperre(monkeypatch):
    monkeypatch.delenv("STORAGE_PUBLIC_URL")
    with pytest.raises(s.ZielGesperrt) as e:
        s.ziel_pruefen(SIGNIERT)
    assert e.value.grund == "own_node_address"


@pytest.mark.parametrize("url", [
    "https://hafner.example/svc/storage/admin",                         # nicht unter /storage/
    "https://hafner.example/svc/storagex/storage/media/13",             # Praefix nur angeschnitten
    "https://hafner.example/svc/storage/storage/../admin",              # Punkt-Segment
    "https://hafner.example/svc/storage/storage/%2e%2e/admin",          # kodiert
    "https://hafner.example/svc/issue/storage/media/13",                # anderer Dienst
    "https://hafner.example:8443/svc/storage/storage/media/13",         # anderer Port
    "http://hafner.example/svc/storage/storage/media/13",               # anderes Schema
])
def test_daneben_bleibt_gesperrt(url):
    with pytest.raises(s.ZielGesperrt):
        s.ziel_pruefen(url)


def test_http_als_oeffentliche_adresse_gilt_nicht(monkeypatch):
    monkeypatch.setenv("STORAGE_PUBLIC_URL", "http://hafner.example/svc/storage")
    assert s.lokal_statt_oeffentlich("https://hafner.example/svc/storage/storage/media/13") is None


@pytest.mark.asyncio
async def test_genimage_holt_die_referenz_ohne_schluessel(monkeypatch):
    gesehen = []

    def handler(request):
        gesehen.append((str(request.url), request.headers.get("x-api-key")))
        return httpx.Response(200, content=b"\x89PNG\r\n\x1a\nbild", headers={"content-type": "image/png"})

    echt = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda **k: echt(transport=httpx.MockTransport(handler), **k))
    out = await g._download_reference_images([SIGNIERT])
    assert len(out) == 1 and out[0][1].startswith(b"\x89PNG")
    assert gesehen == [("http://127.0.0.1:8002/storage/media/13?variant=full&exp=1&kid=k1&sig=abc", None)]


@pytest.mark.asyncio
async def test_umleitung_von_fremd_auf_die_eigene_adresse_traegt_keinen_schluessel(monkeypatch):
    """Auch unsigniert und ueber eine Umleitung: Die Aufrufer-Adresse bekommt nie den Schluessel."""
    monkeypatch.setattr(s, "_aufloesen", lambda host, port: ["93.184.216.34"] if host == "bilder.example"
                        else [HUB] if host == "hafner.example" else [host])
    gesehen = []

    def handler(request):
        gesehen.append((request.headers.get("host"), request.headers.get("x-api-key")))
        if request.headers.get("host") == "bilder.example":
            return httpx.Response(302, headers={"location": "https://hafner.example/svc/storage/storage/media/13"})
        return httpx.Response(200, content=b"x")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False) as c:
        r = await g._hole_referenz(c, "https://bilder.example/a.png", "SCHLUESSEL")
    assert r.status_code == 200
    assert [k for _, k in gesehen] == [None, None]


def test_idempotenz_hash_ohne_signatur_der_oeffentlichen_adresse():
    assert g._ohne_signatur(SIGNIERT) == "https://hafner.example/svc/storage/storage/media/13?variant=full"
