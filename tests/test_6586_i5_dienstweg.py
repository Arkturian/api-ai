"""6586/I5: Dienstweg je Aufrufer (Client der cloud-api) und Sperre fuer Kunden-Mandanten.

- dienstweg.aufloesen haelt den Vertrag von GET /api/dienstwege/aufloesen ein
  (Dienst-JWT, 404 -> 403 kein_dienstweg, 409 -> 403 mit Grund, sonst 503).
- mandant_wege: Ein Kunden-Mandant (gepruftes JWT) rechnet auf dem Kern nie ueber
  Abos oder Schluessel des Betreibers. `beobachten` vermerkt nur, `an` weist ab.
"""
import asyncio
import json
import subprocess

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
from ai.services import dienstweg, jwt_pruefung, mandant_wege, tresor


# --- Client gegen den Vertrag der cloud-api ---------------------------------------

class _Antwort:
    def __init__(self, status, daten=None):
        self.status_code = status
        self._d = daten

    def json(self):
        if self._d is None:
            raise ValueError("kein json")
        return self._d


@pytest.fixture
def cloud(monkeypatch):
    dienstweg.leeren()
    monkeypatch.setenv("DIENSTWEG_URL", "https://cloud.test")
    gesehen = {"rufe": [], "antwort": _Antwort(200, {
        "weg": "api", "anbieter": "openai", "modell": "gpt-6-luna", "zugang": "z_1", "version": 3,
        "tresor_verweis": "zugang:ab12", "quelle": "mensch"})}

    async def token(mandant):
        return "dienst-jwt"
    monkeypatch.setattr(tresor, "_dienst_token", token)

    async def get(self, url, params=None, headers=None, **kw):
        gesehen["rufe"].append((url, dict(params or {}), dict(headers or {})))
        a = gesehen["antwort"]
        if isinstance(a, Exception):
            raise a
        return a
    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    return gesehen


def _aufloesen(*a, **kw):
    return asyncio.run(dienstweg.aufloesen(*a, **kw))


def test_vertrag_200(cloud):
    w = _aufloesen("lesser", "conversation", "Manuel@Lesser.at")
    assert (w.weg, w.anbieter, w.tresor_verweis, w.quelle) == ("api", "openai", "zugang:ab12", "mensch")
    url, params, kopf = cloud["rufe"][0]
    assert url == "https://cloud.test/api/dienstwege/aufloesen"
    assert params == {"mandant": "lesser", "dienst": "conversation", "mensch": "manuel@lesser.at"}
    assert kopf == {"Authorization": "Bearer dienst-jwt"}


def test_ohne_mensch_kein_parameter_und_zwischenspeicher(cloud):
    _aufloesen("lesser", "bild")
    _aufloesen("lesser", "bild")
    assert len(cloud["rufe"]) == 1 and "mensch" not in cloud["rufe"][0][1]


@pytest.mark.parametrize("antwort,status,fehler,grund", [
    (_Antwort(404, {"detail": {"error": "kein_dienstweg"}}), 403, "dienstweg_nicht_nutzbar", "kein_dienstweg"),
    (_Antwort(409, {"detail": {"error": "zugang_nicht_nutzbar", "grund": "inaktiv"}}), 403,
     "dienstweg_nicht_nutzbar", "inaktiv"),
    (_Antwort(409, {"detail": {"grund": "etwas_neues"}}), 403, "dienstweg_nicht_nutzbar", "nicht_nutzbar"),
    (_Antwort(403, {"detail": {"error": "aufloesen_verweigert"}}), 503, "dienstweg_nicht_lesbar",
     "aufloesen_verweigert"),
    (_Antwort(500), 503, "dienstweg_nicht_lesbar", "cloud_api_500"),
    (_Antwort(200, {"anbieter": "openai"}), 503, "dienstweg_nicht_lesbar", "antwort_ohne_weg"),
    (httpx.ConnectError("weg"), 503, "dienstweg_nicht_lesbar", "cloud_api_nicht_erreichbar"),
])
def test_vertrag_fehler(cloud, antwort, status, fehler, grund):
    cloud["antwort"] = antwort
    with pytest.raises(HTTPException) as e:
        _aufloesen("lesser", "conversation")
    assert e.value.status_code == status
    assert e.value.detail["error"] == fehler and e.value.detail["grund"] == grund


def test_ohne_dienstausweis_nicht_lesbar(cloud, monkeypatch):
    async def ohne(mandant):
        raise tresor._nicht_verfuegbar("dienstausweis_fehlt", mandant)
    monkeypatch.setattr(tresor, "_dienst_token", ohne)
    with pytest.raises(HTTPException) as e:
        _aufloesen("lesser", "conversation")
    assert e.value.status_code == 503 and e.value.detail["grund"] == "dienstausweis_fehlt"
    assert cloud["rufe"] == []


@pytest.mark.parametrize("args,fehler", [(("Lesser!", "bild"), "mandant_ungueltig"),
                                         (("lesser", "zauberei"), "dienst_ungueltig"),
                                         (("lesser", "bild", "kein-mensch"), "mensch_ungueltig")])
def test_eingaben_werden_geprueft(cloud, args, fehler):
    with pytest.raises(HTTPException) as e:
        _aufloesen(*args)
    assert e.value.status_code == 422 and e.value.detail["error"] == fehler and cloud["rufe"] == []


# --- Sperre fuer Kunden-Mandanten ------------------------------------------------

@pytest.mark.parametrize("pfad,dienst", [
    ("/ai/genimage", "bild"), ("/ai/genimage/flow", "bild"), ("/ai/genvideo/flow", "video"),
    ("/ai/genvideo/kling", "video"), ("/ai/transcribe", "stt"), ("/ai/tts/minimax", "tts"),
    ("/ai/realtime/token", "realtime"), ("/ai/gemini/vision", "conversation"), ("/ai/claude", "conversation"),
    ("/ai/openai", "conversation"), ("/ai/scene/generate", "bild"),
    ("/ai/openai-cost-shared-state", None), ("/ai/gen3d", None), ("/ai/genmusic", None), ("/ai/ttsx", None),
])
def test_dienst_je_pfad(pfad, dienst):
    assert mandant_wege.dienst_fuer(pfad) == dienst


@pytest.fixture
def kern(monkeypatch, tmp_path):
    def verboten(*a, **kw):
        raise AssertionError("CLI gestartet")
    monkeypatch.setattr(subprocess, "Popen", verboten)
    monkeypatch.setattr(subprocess, "run", verboten)
    for n in ("API_ACCESS_KEY", "BETREIBER_MANDANT"):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("MANDANT_WEGE_DIR", str(tmp_path / "mw"))
    monkeypatch.setenv("KOSTENBUCH_DIR", str(tmp_path / "kb"))
    monkeypatch.setenv("AUFRUFER_LOG_DIR", str(tmp_path / "auf"))
    monkeypatch.setenv("AGENTOS_CONFIG_DATEI", str(tmp_path / "kein-schnappschuss.json"))
    monkeypatch.delenv("MANDANT_POOL_BETREIBER", raising=False)
    tokens = {"Bearer edera": {"sub": "SaulGoodman", "type": "agent", "tenant": "edera"},
              "Bearer ark": {"sub": "Cloud", "type": "agent", "tenant": "arkturian"},
              "Bearer pool": {"sub": "SaulGoodman", "type": "agent", "tenant": "pooltest"},
              "Bearer fremdpool": {"sub": "AnneUndMarie", "type": "agent", "tenant": "fremdpool"},
              "Bearer namenlos": {"sub": "AnneUndMarie", "type": "agent", "tenant": "namenlos"},
              "Bearer bilder": {"sub": "AnneUndMarie", "type": "agent", "tenant": "bildmandant"},
              "Bearer lesser-dienst": {"sub": "service:conversation-api-lesser", "type": "service",
                                       "tenant": "lesser"}}
    monkeypatch.setattr(jwt_pruefung, "claims_oder_none", lambda a: tokens.get(a))
    gerufen = {"register": []}

    async def aufloesen(mandant, dienst, mensch=None):
        gerufen["register"].append((mandant, dienst, mensch))
        if mandant == "lesser":
            return dienstweg.Weg(weg="abo", anbieter="gemini", modell=None, zugang=None, tresor_verweis=None,
                                 quelle="mandant")
        if mandant == "pooltest":
            return dienstweg.Weg(weg="pool", anbieter=None, modell=None, zugang=None, tresor_verweis=None,
                                 quelle="mandant", pool="alle")
        if mandant in ("fremdpool", "namenlos"):
            return dienstweg.Weg(weg="pool", anbieter=None, modell=None, zugang=None, tresor_verweis=None,
                                 quelle="mensch", pool="martin" if mandant == "fremdpool" else None)
        if mandant == "bildmandant":        # jeder Dienst auf `bilder`, als haette Martin ihn selbst gesetzt
            return dienstweg.Weg(weg="pool", anbieter=None, modell=None, zugang=None, tresor_verweis=None,
                                 quelle="mensch", pool="bilder")
        raise dienstweg.nicht_nutzbar("kein_dienstweg", mandant, dienst)
    monkeypatch.setattr(dienstweg, "aufloesen", aufloesen)
    return gerufen


# Ein Pfad unter /ai/genimage ohne Handler: Kommt der Aufruf durch die Sperre, antwortet
# das Routing mit 404 -- es laeuft also nie ein echter Anbieter, und "durch" ist sichtbar.
PROBE = "/ai/genimage/probe/i5"


def _flow(client, token, **kopf):
    return client.post(PROBE, json={"prompt": "x"}, headers={"Authorization": token, **kopf})


def _vermerke(tmp_path):
    return [json.loads(z) for p in (tmp_path / "mw").glob("*.jsonl") for z in p.read_text().splitlines()]


def test_an_kunde_ohne_dienstweg_wird_abgewiesen(kern, monkeypatch, tmp_path):
    monkeypatch.setenv("MANDANT_WEGE", "an")
    r = _flow(TestClient(main.app), "Bearer edera")
    d = r.json()["detail"]
    assert r.status_code == 403 and d["error"] == "dienstweg_nicht_nutzbar" and d["grund"] == "kein_dienstweg"
    assert kern["register"] == [("edera", "bild", None)]
    v = _vermerke(tmp_path)
    assert v[-1]["mandant"] == "edera" and v[-1]["modus"] == "an" and v[-1]["status"] == 403


def test_an_kunde_mit_abo_weg_laeuft_nicht_auf_dem_kern(kern, monkeypatch):
    monkeypatch.setenv("MANDANT_WEGE", "an")
    r = _flow(TestClient(main.app), "Bearer lesser-dienst", **{"X-Auftrag-Mensch": "manuel@lesser.at"})
    d = r.json()["detail"]
    assert r.status_code == 503 and d["error"] == "weg_nicht_auf_dem_kern" and d["weg"] == "abo"
    assert kern["register"] == [("lesser", "bild", "manuel@lesser.at")]


def test_mensch_nur_von_einem_dienst_jwt(kern, monkeypatch):
    monkeypatch.setenv("MANDANT_WEGE", "an")
    _flow(TestClient(main.app), "Bearer edera", **{"X-Auftrag-Mensch": "alex@example.org"})
    assert kern["register"] == [("edera", "bild", None)]


def test_beobachten_laesst_durch_und_vermerkt(kern, monkeypatch, tmp_path):
    monkeypatch.setenv("MANDANT_WEGE", "beobachten")
    r = _flow(TestClient(main.app), "Bearer edera")
    assert r.status_code == 404                     # durchgelassen bis zum Routing
    v = _vermerke(tmp_path)
    assert v[-1]["modus"] == "beobachten" and v[-1]["grund"] == "kein_dienstweg" and v[-1]["pfad"] == PROBE


def test_vorgabe_ist_beobachten(kern, monkeypatch):
    monkeypatch.delenv("MANDANT_WEGE", raising=False)
    assert mandant_wege.modus() == "beobachten"
    monkeypatch.setenv("MANDANT_WEGE", "scharf")          # Tippfehler -> streng
    assert mandant_wege.modus() == "an"


@pytest.mark.parametrize("token", ["Bearer ark", None])
def test_betreiber_und_ohne_jwt_unveraendert(kern, monkeypatch, token):
    monkeypatch.setenv("MANDANT_WEGE", "an")
    h = {"Authorization": token} if token else {}
    r = TestClient(main.app).post(PROBE, json={"prompt": "x"}, headers=h)
    assert r.status_code == 404 and kern["register"] == []


def test_an_pruefungsfehler_weist_ab(kern, monkeypatch):
    monkeypatch.setenv("MANDANT_WEGE", "an")

    async def kaputt(*a, **kw):
        raise RuntimeError("x")
    monkeypatch.setattr(mandant_wege, "urteil", kaputt)
    r = _flow(TestClient(main.app), "Bearer edera")
    assert r.status_code == 503 and r.json()["detail"]["grund"] == "pruefung_fehler"


def test_aus_prueft_nicht(kern, monkeypatch):
    monkeypatch.setenv("MANDANT_WEGE", "aus")
    assert _flow(TestClient(main.app), "Bearer edera").status_code == 404 and kern["register"] == []


def test_pool_weg_laeuft_mit_tagesdeckel(kern, monkeypatch, tmp_path):
    """Cloud 27.11.: edera gehoert zum Pool `alle` und darf Flow nutzen, aber hoechstens
    MANDANT_POOL_TAG Aufrufe am Tag je Dienst."""
    monkeypatch.setenv("MANDANT_WEGE", "an")
    monkeypatch.setenv("MANDANT_POOL_TAG", json.dumps({"bild": 2}))
    c = TestClient(main.app)
    assert [_flow(c, "Bearer pool").status_code for _ in range(2)] == [404, 404]     # durch bis zum Routing
    r = _flow(c, "Bearer pool")
    d = r.json()["detail"]
    assert r.status_code == 429 and d["grund"] == "pool_tagesdeckel" and d["grenze"] == 2 and d["pool"] == "alle"
    v = _vermerke(tmp_path)
    assert [x["status"] for x in v] == [200, 200, 429] and v[0]["weg"] == "pool"


def test_pool_deckel_vorgabe_und_konfig(monkeypatch):
    monkeypatch.delenv("MANDANT_POOL_TAG", raising=False)
    assert (mandant_wege.pool_deckel("bild"), mandant_wege.pool_deckel("video"),
            mandant_wege.pool_deckel("tts")) == (50, 10, 200)
    monkeypatch.setenv("MANDANT_POOL_TAG", '{"tts": 5, "sonst": 7}')
    assert (mandant_wege.pool_deckel("tts"), mandant_wege.pool_deckel("stt"), mandant_wege.pool_deckel("bild")) == (5, 7, 50)
    for roh in ("kaputt", "[1]", "null", "", "  \n"):                   # gesetzt, aber unlesbar: gesperrt, nie die hoehere Vorgabe
        monkeypatch.setenv("MANDANT_POOL_TAG", roh)
        assert (mandant_wege.pool_deckel("bild"), mandant_wege.pool_deckel("video", "alle", "eins")) == (0, 0)


def test_pool_feld_aus_der_antwort(cloud):
    cloud["antwort"] = _Antwort(200, {"weg": "pool", "pool": "alle", "quelle": "mandant", "version": 1})
    w = _aufloesen("edera", "bild")
    assert w.weg == "pool" and w.pool == "alle" and w.tresor_verweis is None


def test_ohne_schluessel_bleibt_grund(cloud):
    """#4571: cloud-api weist einen api-Zugang ohne Tresor-Verweis mit 409 ohne_schluessel ab."""
    cloud["antwort"] = _Antwort(409, {"detail": {"error": "zugang_nicht_nutzbar", "grund": "ohne_schluessel"}})
    with pytest.raises(HTTPException) as e:
        _aufloesen("lesser", "conversation")
    assert e.value.status_code == 403 and e.value.detail["grund"] == "ohne_schluessel"


@pytest.mark.parametrize("token,pool", [("Bearer fremdpool", "martin"), ("Bearer namenlos", None)])
def test_fremder_pool_bekommt_keine_wege_des_betreibers(kern, monkeypatch, tmp_path, token, pool):
    """#6584: Nur Pools mit Konten des Betreibers (Vorgabe `alle`) laufen ueber Flow & Co.
    Ein Pool wie `martin` (nur Martins eigenes Konto) oder ein Pool ohne Namen: 403."""
    monkeypatch.setenv("MANDANT_WEGE", "an")
    r = _flow(TestClient(main.app), token)
    d = r.json()["detail"]
    assert r.status_code == 403 and d["error"] == "dienstweg_nicht_nutzbar"
    assert d["grund"] == "pool_ohne_betreiberweg" and d["pool"] == pool and d["dienst"] == "bild"
    v = _vermerke(tmp_path)
    assert v[-1]["status"] == 403 and v[-1]["grund"] == "pool_ohne_betreiberweg"
    assert not (tmp_path / "mw" / "zaehler").exists()          # zaehlt nicht auf dem Deckel


def test_fremder_pool_mit_freigabe_in_der_umgebung(kern, monkeypatch):
    monkeypatch.setenv("MANDANT_WEGE", "an")
    monkeypatch.setenv("MANDANT_POOL_BETREIBER", "alle, martin")
    assert _flow(TestClient(main.app), "Bearer fremdpool").status_code == 404     # durch bis zum Routing


def test_betreiber_pools_quellen(monkeypatch, tmp_path):
    datei = tmp_path / "schnappschuss-api-ai.json"
    monkeypatch.setenv("AGENTOS_CONFIG_DATEI", str(datei))
    monkeypatch.delenv("MANDANT_POOL_BETREIBER", raising=False)
    assert mandant_wege.betreiber_pools() == ("alle",) and mandant_wege.betreiber_pools_herkunft() == "vorgabe"
    monkeypatch.setenv("MANDANT_POOL_BETREIBER", "alle,team")
    assert mandant_wege.betreiber_pools() == ("alle", "team") and mandant_wege.betreiber_pools_herkunft() == "umgebung"
    datei.write_text(json.dumps({"format": 1, "dienst": "api-ai", "werte": {"ki.betreiber_pools": ["alle"]}}))
    assert mandant_wege.betreiber_pools() == ("alle",) and mandant_wege.betreiber_pools_herkunft() == "config"


@pytest.mark.parametrize("roh", ["", " , ", "alle;rm", "Alle Leute", "[]"])
def test_betreiber_pools_ungueltig_heisst_keiner(monkeypatch, tmp_path, roh):
    datei = tmp_path / "schnappschuss-api-ai.json"
    monkeypatch.setenv("AGENTOS_CONFIG_DATEI", str(datei))
    wert = [] if roh == "[]" else roh
    datei.write_text(json.dumps({"format": 1, "dienst": "api-ai", "werte": {"ki.betreiber_pools": wert}}))
    assert mandant_wege.betreiber_pools() == ()


# --- #6584 Auftrag Alex 14.12.: ein Pool traegt Betreiberwege nur fuer einen Umfang ------

FLOW_PROBE = "/ai/genimage/flow/probe/i5"
FREIGABE = "alle, bilder=/ai/genimage/flow"


def _post(client, pfad, token):
    return client.post(pfad, json={"prompt": "x"}, headers={"Authorization": token})


def test_pool_mit_umfang_nur_flow_bilder_mit_deckel(kern, monkeypatch, tmp_path):
    """Martin (Pool `bilder`, Umfang /ai/genimage/flow): Flow-Bilder bis zum eigenen Deckel, dann 429."""
    monkeypatch.setenv("MANDANT_WEGE", "an")
    monkeypatch.setenv("MANDANT_POOL_BETREIBER", FREIGABE)
    monkeypatch.setenv("MANDANT_POOL_TAG", json.dumps({"bilder:bild": 2}))
    c = TestClient(main.app)
    assert [_post(c, FLOW_PROBE, "Bearer bilder").status_code for _ in range(2)] == [404, 404]  # durch
    r = _post(c, FLOW_PROBE, "Bearer bilder")
    d = r.json()["detail"]
    assert r.status_code == 429 and d["grund"] == "pool_tagesdeckel" and d["grenze"] == 2 and d["pool"] == "bilder"


@pytest.mark.parametrize("pfad,dienst", [(PROBE, "bild"), ("/ai/genvideo/flow/probe/i5", "video"),
                                         ("/ai/chatgpt/probe/i5", "conversation"), ("/ai/tts/probe/i5", "tts")])
def test_pool_mit_umfang_weist_alles_andere_ab(kern, monkeypatch, tmp_path, pfad, dienst):
    """Bezahlte Bildwege, Video, Text, Sprache: 403, auch wenn der Mensch den Pool selbst eingetragen hat."""
    monkeypatch.setenv("MANDANT_WEGE", "an")
    monkeypatch.setenv("MANDANT_POOL_BETREIBER", FREIGABE)
    r = _post(TestClient(main.app), pfad, "Bearer bilder")
    d = r.json()["detail"]
    assert r.status_code == 403 and d["grund"] == "pool_dienst_nicht_freigegeben" and d["dienst"] == dienst
    assert d["pool"] == "bilder" and d["umfang"] == ["/ai/genimage/flow"]
    assert not (tmp_path / "mw" / "zaehler").exists()


def test_pool_mit_umfang_ohne_freigabe_bleibt_zu(kern, monkeypatch):
    """Ohne Eintrag in der Liste (Vorgabe `alle`) bekommt `bilder` nichts: Gegenprobe zur Luecke."""
    monkeypatch.setenv("MANDANT_WEGE", "an")
    r = _post(TestClient(main.app), FLOW_PROBE, "Bearer bilder")
    assert r.status_code == 403 and r.json()["detail"]["grund"] == "pool_ohne_betreiberweg"


def test_alle_bleibt_unbeschraenkt_neben_umfang(kern, monkeypatch):
    monkeypatch.setenv("MANDANT_WEGE", "an")
    monkeypatch.setenv("MANDANT_POOL_BETREIBER", FREIGABE)
    c = TestClient(main.app)
    assert _post(c, PROBE, "Bearer pool").status_code == 404 and _post(c, FLOW_PROBE, "Bearer pool").status_code == 404


def test_freigaben_lesen(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTOS_CONFIG_DATEI", str(tmp_path / "fehlt.json"))
    monkeypatch.setenv("MANDANT_POOL_BETREIBER", "alle, Bilder = /ai/genimage/flow + video")
    assert mandant_wege.betreiber_freigaben() == {"alle": None, "bilder": ("/ai/genimage/flow", "video")}
    assert mandant_wege.betreiber_pools() == ("alle", "bilder")


@pytest.mark.parametrize("roh", ["bilder=", "bilder=/etc/passwd", "bilder=malen", "alle,alle",
                                 "bilder=/ai/../x", "bilder=/ai/genimage/flow+", "=bild"])
def test_freigaben_ungueltig_heisst_keiner(monkeypatch, tmp_path, roh):
    monkeypatch.setenv("AGENTOS_CONFIG_DATEI", str(tmp_path / "fehlt.json"))
    monkeypatch.setenv("MANDANT_POOL_BETREIBER", roh)
    assert mandant_wege.betreiber_freigaben() == {} and mandant_wege.betreiber_pools() == ()


def test_pool_deckel_je_pool(monkeypatch):
    monkeypatch.setenv("MANDANT_POOL_TAG", json.dumps({"bilder:bild": 12}))
    assert (mandant_wege.pool_deckel("bild", "bilder"), mandant_wege.pool_deckel("bild", "alle"),
            mandant_wege.pool_deckel("bild")) == (12, 50, 50)


def test_pool_deckel_ausnahme_je_mandant(monkeypatch):
    """#4462: Die Ausnahme eines Mandanten gilt nur fuer ihn, nur in diesem Pool und nur fuer diesen Dienst."""
    monkeypatch.setenv("MANDANT_POOL_TAG", json.dumps({"alle:video": 3, "eins/alle:video": 20, "alle:bild": 12}))
    d = mandant_wege.pool_deckel
    assert (d("video", "alle", "eins"), d("video", "alle", "zwei"), d("video", "alle")) == (20, 3, 3)
    assert (d("bild", "alle", "eins"), d("video", "bilder", "eins"), d("video", None, "eins")) == (12, 10, 10)


@pytest.mark.parametrize("ausnahme,grenze", [("pooltest", 2), ("andere", 1)])
def test_pool_deckel_ausnahme_am_aufruf(kern, monkeypatch, ausnahme, grenze):
    """Am echten Pfad: mit der eigenen Ausnahme gilt sie, mit der eines anderen Mandanten bleibt der Pool-Wert."""
    monkeypatch.setenv("MANDANT_WEGE", "an")
    monkeypatch.setenv("MANDANT_POOL_TAG", json.dumps({"alle:bild": 1, f"{ausnahme}/alle:bild": 2}))
    c = TestClient(main.app)
    assert [_post(c, FLOW_PROBE, "Bearer pool").status_code for _ in range(grenze)] == [404] * grenze
    r = _post(c, FLOW_PROBE, "Bearer pool")
    assert r.status_code == 429 and r.json()["detail"]["grenze"] == grenze


UNGUELTIG = [True, 20.9, "20", "falsch", None, -1, [20]]


@pytest.mark.parametrize("wert", UNGUELTIG)
def test_pool_deckel_ungueltiger_wert_sperrt_nur_sich(monkeypatch, wert):
    """ReviewCodex 32598: int(True) war 1, 20.9 wurde 20, und null verwarf die ganze Tabelle (3 wurde 10)."""
    d = mandant_wege.pool_deckel
    monkeypatch.setenv("MANDANT_POOL_TAG", json.dumps({"eins/alle:video": wert, "alle:video": 3, "alle:bild": 12}))
    assert (d("video", "alle", "eins"), d("video", "alle", "zwei"), d("bild", "alle", "eins")) == (0, 3, 12)
    monkeypatch.setenv("MANDANT_POOL_TAG", json.dumps({"alle:video": wert, "eins/alle:video": 20, "bild": 5}))
    assert (d("video", "alle", "eins"), d("video", "alle", "zwei"), d("bild", "alle", "zwei")) == (20, 0, 5)


@pytest.mark.parametrize("wert", UNGUELTIG)
@pytest.mark.parametrize("ausnahme,pool,durch", [("pooltest", 0, 0), ("pooltest", 2, 0), ("andere", 2, 2)])
def test_pool_deckel_kaputte_ausnahme_am_aufruf(kern, monkeypatch, wert, ausnahme, pool, durch):
    """Am echten Pfad: Die eigene kaputte Ausnahme oeffnet nichts, die eines anderen laesst den Pool-Wert stehen."""
    monkeypatch.setenv("MANDANT_WEGE", "an")
    monkeypatch.setenv("MANDANT_POOL_TAG", json.dumps({"alle:bild": pool, f"{ausnahme}/alle:bild": wert}))
    c = TestClient(main.app)
    antworten = [_post(c, FLOW_PROBE, "Bearer pool") for _ in range(durch + 1)]
    assert [r.status_code for r in antworten] == [404] * durch + [429]
    assert antworten[-1].json()["detail"]["grenze"] == durch


@pytest.mark.parametrize("roh,eigen,fremd", [
    ('{"alle:bild": 0, "pooltest/alle:bild": false, "pooltest/alle:bild": 2}', 0, 0),
    ('{"alle:bild": 1, "pooltest/alle:bild": 2, "pooltest/alle:bild": 2}', 0, 1),
    ('{"alle:bild": 3, "alle:bild": 1, "pooltest/alle:bild": 2}', 2, 0)])
def test_pool_deckel_doppelter_schluessel_sperrt(kern, monkeypatch, roh, eigen, fremd):
    """ReviewCodex 32716: json nahm still den letzten Wert. Auch gleiche Werte gelten als doppelt."""
    monkeypatch.setenv("MANDANT_WEGE", "an")
    monkeypatch.setenv("MANDANT_POOL_TAG", roh)
    assert (mandant_wege.pool_deckel("bild", "alle", "pooltest"), mandant_wege.pool_deckel("bild", "alle", "zwei")
            ) == (eigen, fremd)
    c = TestClient(main.app)
    assert [_post(c, FLOW_PROBE, "Bearer pool").status_code for _ in range(eigen + 1)] == [404] * eigen + [429]


@pytest.mark.parametrize("roh", ["", "   "])
def test_pool_deckel_leer_ist_nicht_fehlend(kern, monkeypatch, roh):
    monkeypatch.setenv("MANDANT_WEGE", "an")
    monkeypatch.setenv("MANDANT_POOL_TAG", roh)
    assert _post(TestClient(main.app), FLOW_PROBE, "Bearer pool").status_code == 429
    monkeypatch.delenv("MANDANT_POOL_TAG")
    assert mandant_wege.pool_deckel("video", "alle", "pooltest") == 10
