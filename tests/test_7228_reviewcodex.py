"""#7228: Vertragsproben von ReviewCodex (Zweitpruefung 35968), uebernommen. Nur Attrappen."""
import asyncio
import dataclasses
import threading
import anyio
import httpx
import pytest
from fastapi import HTTPException
from test_7228_anbieter_durchreichen import (
    welt, client, ad, bv, _post, _sse, GUT, RUMPF, ANTWORT, STROM,
)
from ai.services import aufruf, kostenbuch, mandant_wege, dienstweg, jwt_pruefung
from ai.services.deepseek_cost_tracker import DeepSeekCostTracker

@pytest.fixture
def buch(monkeypatch):
    daten = []
    def eintrag(**kw):
        daten.append({**kw, "ctx":dict(aufruf.KONTEXT.get() or {})})
    monkeypatch.setattr(kostenbuch,"buchen",eintrag)
    return daten

@pytest.fixture
def z(welt, tmp_path, monkeypatch, buch):
    z = object.__new__(DeepSeekCostTracker)
    z.master_url = ""
    z.data_dir = tmp_path
    z.block_on_budget_exceeded = True
    z.monthly_budget_eur = 25.0
    z._data_lock = threading.Lock()
    z._reset_monthly_data()
    z._check_thresholds = lambda: None
    monkeypatch.setitem(ad.ANBIETER, "deepseek",dataclasses.replace(ad.ANBIETER["deepseek"],zaehler=lambda:z))
    return z

@pytest.mark.parametrize("pfad",["","/count_tokens"])
def test_mandant(welt,client,monkeypatch,pfad):
    claims = {"type":"agent","tenant":"testfirma","permissions":["ai:anbieter:deepseek"],"sub":"agent:Testlauf"}
    monkeypatch.setattr(bv,"_claims_geprueft",lambda _:claims)
    monkeypatch.setattr(jwt_pruefung,"claims_oder_none",lambda _:claims)
    gesehen = []
    async def aufloesen(mandant,dienst,mensch):
        gesehen.append((mandant,dienst))
        return dienstweg.Weg("pool",None,None,None,None,"test",pool="testpool")
    monkeypatch.setattr(dienstweg,"aufloesen",aufloesen)
    monkeypatch.setattr(mandant_wege,"betreiber_freigaben",lambda:{"testpool":("bild",)})
    r = client.post("/ai/anbieter/deepseek/v1/messages"+pfad,headers=GUT,json=RUMPF)
    assert (r.status_code,gesehen,len(welt.anfragen)) == (403,[("testfirma","conversation")],0)

def test_einzelaufruf(welt,z,client,buch):
    z._usage_data["total_cost_eur"] = 24.9999
    r = _post(client)
    assert (r.status_code,len(welt.anfragen),z._usage_data["total_cost_eur"]) == (429,0,24.9999)

def test_zwei(welt,z,monkeypatch,buch):
    z._usage_data["total_cost_eur"] = 24.9985
    ziel = []
    async def antwort(req):
        ziel.append(1)
        await anyio.lowlevel.checkpoint()
        return httpx.Response(200,json={**ANTWORT,"usage":{"input_tokens":100,"output_tokens":1000}})
    monkeypatch.setattr(ad,"_client",lambda:httpx.AsyncClient(transport=httpx.MockTransport(antwort)))
    async def aufruf():
        try:
            return (await ad.senden("deepseek",RUMPF,{},"Tester"))[0]
        except HTTPException as e:
            return e.status_code
    async def paar():
        return sorted(await asyncio.gather(aufruf(),aufruf()))
    status = asyncio.run(paar())
    assert (status,len(ziel),z._usage_data["total_cost_eur"] <= 25) == ([200,429],1,True)

def test_cache(welt,z,client,buch):
    r = _post(client,kopf={**GUT,"X-Agent-Name":"Anderer"})
    assert r.status_code == 200 and len(buch) == 1
    assert (buch[0]["ctx"]["aufrufer"],buch[0]["ctx"]["tenant"]) == ("Tester","arkturian")
    assert (buch[0]["tokens_ein"],buch[0].get("genauigkeit","gezaehlt")) == (1000,"geschaetzt")

def test_abbruch(welt,z,client,buch):
    welt.antwort = httpx.Response(200,content=STROM.split(b"event: message_delta")[0])
    r = _post(client,rumpf={**RUMPF,"stream":True})
    assert len(buch) == 1
    assert (buch[0].get("ergebnis","ok"),buch[0].get("genauigkeit","gezaehlt"),buch[0].get("tokens_aus")) != ("ok","gezaehlt",1)

def test_cancel_nach_usage(welt,z,buch):
    class Strom(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield STROM
        async def aclose(self):
            await anyio.lowlevel.checkpoint()
    async def lesen():
        welt.antwort = httpx.Response(200,stream=Strom())
        status,strom = await ad.senden("deepseek",{**RUMPF,"stream":True},{},"Tester")
        assert status == 200
        assert await anext(strom) == STROM
        with anyio.CancelScope() as scope:
            scope.cancel()
            await strom.aclose()
    asyncio.run(lesen())
    assert (z._usage_data["request_count"],[zeile.get("tokens_aus") for zeile in buch]) == (1,[80])

def test_fehlertext(welt,client,buch):
    roh = _sse({"type":"error","error":{"type":"api_error","message":"DIAGNOSE_MARKER"}})
    welt.antwort = httpx.Response(200,content=roh,headers={"content-type":"text/event-stream"})
    r = _post(client,rumpf={**RUMPF,"stream":True})
    assert (r.status_code,b"DIAGNOSE_MARKER" in r.content) == (200,False)

from test_3155_agentos_jwt import netz, _token
_echt_bv = bv._claims_geprueft
_echt_jp = jwt_pruefung.claims_oder_none

@pytest.mark.parametrize("pfad",["","/count_tokens"])
def test_signierter_testausweis(welt,netz,client,monkeypatch,pfad):
    monkeypatch.setattr(bv,"_claims_geprueft",_echt_bv)
    monkeypatch.setattr(jwt_pruefung,"claims_oder_none",_echt_jp)
    gesehen = []
    async def aufloesen(mandant,dienst,mensch):
        gesehen.append((mandant,dienst))
        return dienstweg.Weg("pool",None,None,None,None,"test",pool="testpool")
    monkeypatch.setattr(dienstweg,"aufloesen",aufloesen)
    monkeypatch.setattr(mandant_wege,"betreiber_freigaben",lambda:{"testpool":("bild",)})
    def senden(tenant):
        jwt = _token(tenant=tenant,permissions=["ai:anbieter:deepseek"],sub="agent:Testlauf")
        kopf = {**GUT,"Authorization":"Bearer "+jwt,"x-api-key":jwt}
        r = client.post("/ai/anbieter/deepseek/v1/messages"+pfad,headers=kopf,json=RUMPF)
        return r.status_code,any(jwt in str(wert) for wert in welt.anfragen)
    assert senden("testfirma") == (403,False)
    assert gesehen == [("testfirma","conversation")]
    assert len(welt.anfragen) == 0
    assert senden("arkturian") == (200,False)
    assert len(welt.anfragen) == 1

def test_lesefehler_nach_200(welt,z,client,buch):
    class Abbruch(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{'
            raise httpx.ReadError("Verbindung abgebrochen")
    welt.antwort = httpx.Response(200,stream=Abbruch())
    r = _post(client)
    assert (r.status_code,len(buch),z._usage_data["total_cost_eur"] > 0) == (502,1,True)
