"""#7228: Nachpruefung von ReviewCodex (Runde 2, 36001), uebernommen. Nur Testdaten."""
import asyncio
import anyio
import dataclasses
import threading
import json
import subprocess
import sys
from pathlib import Path
import httpx
import pytest
from test_7228_reviewcodex import z, buch, welt, client, ad, RUMPF, ANTWORT, _post
from test_7228_anbieter_durchreichen import _reservierungen
from ai.services import anbieter_deckel as dk


def _setup(name, tracker, m):
    if name == "deepseek":
        return tracker, RUMPF
    from ai.services.minimax_cost_tracker import MinimaxCostTracker
    mini = object.__new__(MinimaxCostTracker)
    mini.data_dir, mini.master_url = tracker.data_dir, ""
    mini.block_on_budget_exceeded, mini.monthly_budget_eur = True, 25.0
    mini._data_lock = threading.Lock()
    mini._reset_monthly_data()
    mini._check_thresholds = lambda: None
    m.setitem(ad.ANBIETER, name, dataclasses.replace(ad.ANBIETER[name], zaehler=lambda: mini))
    m.setattr(ad, "schluessel", lambda _: "test")
    return mini, {**RUMPF, "model": "MiniMax-M3"}


def _offene(k, name):
    return json.loads(dk._datei(k, name).read_text())


def _zweiter(ablage, uebrig, name):
    # Derselbe echte Zaehler in einem unabhaengigen Prozess mit derselben Testablage.
    with pytest.MonkeyPatch.context() as m:
        w = welt.__wrapped__(m, ablage)
        b = buch.__wrapped__(m)
        k = z.__wrapped__(w, ablage, m, b)
        k, rumpf = _setup(name, k, m)
        k._load_data()
        status, _ = asyncio.run(ad.senden(name, rumpf, {}, "Zwei"))
        assert status == 200 and len(b) == 1
        assert k.data_file.exists()
        assert len(_offene(k, name)) == uebrig


@pytest.mark.parametrize("versetzt", [False, True])
@pytest.mark.parametrize("name", ["deepseek", "minimax"])
def test_zwei_prozesse(versetzt, welt, z, client, buch, monkeypatch, name):
    z, rumpf = _setup(name, z, monkeypatch)
    # Versetzt: Erst A reservieren, dann B reservieren und buchen, zuletzt A buchen.
    # Kontrolle: A bucht vor B, ohne Ueberlappung.
    def kind():
        subprocess.run([sys.executable, "-c",
                        "import sys; sys.path.insert(0, 'tests'); "
                        "from test_7228_reviewcodex_r2 import _zweiter,Path; "
                        "_zweiter(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])",
                        str(z.data_dir), str(int(versetzt)), name],
                       check=True, timeout=30)
    def antwort(req):
        if versetzt:
            assert len(_offene(z, name)) == 1
            kind()
            assert json.loads(z.data_file.read_text())["request_count"] == 1
        return httpx.Response(200, json=ANTWORT)
    monkeypatch.setattr(ad, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(antwort)))
    if name == "deepseek":
        assert _post(client).status_code == 200
    else:
        assert asyncio.run(ad.senden(name, rumpf, {}, "Eins"))[0] == 200
    if not versetzt:
        kind()
    assert len(buch) == 1 and not _offene(z, name)
    stand = json.loads(z.data_file.read_text())
    assert stand["request_count"] == 2, (stand["request_count"], stand["total_cost_usd"], 2 * buch[0]["usd"])
    assert stand["total_cost_usd"] == pytest.approx(2 * buch[0]["usd"])


def test_speicherfehler(welt, z, client, buch, monkeypatch):
    import builtins
    echt = builtins.open
    def oeffnen(pfad, mode="r", *args, **kw):
        if pfad == z.data_file and "w" in mode:
            raise OSError("Testablage voll")
        return echt(pfad, mode, *args, **kw)
    monkeypatch.setattr(builtins, "open", oeffnen)
    status = _post(client).status_code
    offen = list(_reservierungen(z).values())
    assert z.data_file.exists() or any(x.get("haengt") for x in offen), (status, len(buch), offen)


@pytest.mark.parametrize("status", [200, 400, 503])
def test_abbruch_bei_aclose(status, welt, z, buch, monkeypatch):
    class Abbruch(httpx.AsyncClient):
        async def aclose(self):
            await super().aclose()
            asyncio.current_task().cancel()
            await anyio.lowlevel.checkpoint()
    def antwort(req):
        return httpx.Response(status, json=ANTWORT if status == 200 else {"error": {"type": "api_error"}})
    monkeypatch.setattr(ad, "_client", lambda: Abbruch(transport=httpx.MockTransport(antwort)))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(ad.senden("deepseek", RUMPF, {}, "Eins"))
    offen = list(_reservierungen(z).values())
    assert (len(buch), len(offen)) == (int(status != 400), 0), (status, len(buch), [x.get("haengt", False) for x in offen])
    if status != 400:
        assert buch[0]["tokens_aus"] == (50 if status == 200 else RUMPF["max_tokens"])


@pytest.mark.parametrize("nutzung", [None, {}, {"input_tokens": 40}])
def test_unvollstaendig(nutzung, welt, z, client, buch):
    welt.antwort = httpx.Response(200, json={**ANTWORT, "usage": nutzung})
    status = _post(client).status_code
    ist = [(x["ergebnis"], x["tokens_aus"]) for x in buch]
    assert ist == [("fehler", RUMPF["max_tokens"])], (status, ist, len(_reservierungen(z)))


def test_schaetzung(welt, z, client, buch):
    rumpf = {**RUMPF, "messages": [{"role": "user", "content": "早上好你好" * 200}]}
    _, modell, _, n = ad.vorbereiten(ad.ANBIETER["deepseek"], rumpf)
    # Synthetische Nutzung, keine Annahme ueber den tatsaechlichen Tokenizer des Anbieters.
    welt.antwort = httpx.Response(200, json={**ANTWORT, "usage": {"input_tokens": 1000, "output_tokens": 1000}})
    z._usage_data["total_cost_eur"] = 24.99875
    status = _post(client, rumpf=rumpf).status_code
    stand = z._usage_data["total_cost_eur"]
    assert stand <= z.monthly_budget_eur, (status, dk.eingabe_schaetzen(n), stand)

