"""Ankerprüfung für POST /ai/audio/schnitt (Projekt 32, A7; Vertrag radio-schnitt-v2 Abschnitte 3 und 5).

Reines Python (der Dienst hat kein numpy). Prüft jeden gesendeten Eintrag gegen
Abschrift und Vorschlagsliste, ohne den Ton zu kennen, und übersetzt seine
Grenzen in Aufträge in Samples der Quelle für tools/radio_schnitt.py. Alle
Fehler kommen gesammelt als 422 vor dem Rechnen; nichts wird still verschoben.

Grenzen:
- Wortrand `{word_index, expected_word}`: Suche um den Wortrand ±200 ms (whisper-Zeiten
  sind ungenau; Story 28.11.), nach innen höchstens bis zur Mitte des entfernten Worts,
  nach außen nie ins behaltene Nachbarwort (Wort ohne Länge: 80 ms Schutz).
- Lückenpunkt mit `hand: true`: exakt. Mit `hand: false`: höchstens 50 ms zur
  nächsten stillen Stelle.
- `kuerzen` ohne Hand-Grenze: längste Stille in der Lücke (±200 ms), behält `ziel_ms`.
  Mit Hand-`von`: exakt dort, entfernt `luecke_ms − ziel_ms`.
- Eigener Schnitt (S8, `ursprung: "manuell"`): kein Vorschlag, `eintrag_id` `m-` + 32 Hex,
  nur `raus`, Grenzen `{sample, hand: true}` in Samples der unveränderten Quelle,
  0 ≤ von < bis ≤ samples, unabhängig von Wortgrenzen. Exakt, mit derselben Stille-,
  Blenden- und Überlappungsprüfung im Rechenteil wie jede Hand-Grenze.
"""
from __future__ import annotations

import re
from typing import Optional

from fastapi import HTTPException

SUCHE_MS = 200
NAECHSTE_MS = 50
ABDECKUNG_MIN = 0.7   # Anteil der Wortzeit, den ein Schnitt mindestens erfassen muss
NULLWORT_MS = 80      # whisper gibt manchen Wörtern keine Länge (start = ende)
MANUELL_ID = re.compile(r"^m-[0-9a-f]{32}$")


class Pruefung:
    def __init__(self, abschrift: dict, vorschlaege: dict):
        self.woerter = abschrift["woerter"]
        q = abschrift["quelle"]
        self.sr, self.samples = int(q["sample_rate"]), int(q["samples"])
        self.vorschlaege = {e["id"]: e for e in vorschlaege.get("eintraege") or []}
        self.fehler: list[dict] = []

    # ── Hilfen ──────────────────────────────────────────────────────────────
    def s(self, ms: float) -> int:
        return int(ms * self.sr // 1000)

    def _mitte(self, i: int) -> int:
        w = self.woerter[i]
        return self.s((w["start_ms"] + w["ende_ms"]) / 2)

    def _fenster(self, eid: str, seite: str, lo: int, hi: int, nominal: int, aussen: int) -> Optional[dict]:
        """Harte Grenzen (Story-Codex 28.11.: min/max mit dem Wortrand öffneten den
        geschützten Nachbarn wieder). Bleibt kein Raum, ist das schon hier ein Fehler."""
        if hi < lo:
            self._f(eid, "kein_stiller_schnitt", seite=seite, lo=lo, hi=hi,
                    hinweis="keine Wortzeit zwischen den geschützten Nachbarwörtern")
            return None
        return {"modus": "suche", "lo": lo, "hi": hi, "nominal": nominal, "aussen": aussen}

    def _ende_geschuetzt(self, i: int) -> int:
        """Ende des behaltenen Worts davor; ein Wort ohne Länge schützt NULLWORT_MS."""
        w = self.woerter[i]
        ende = w["ende_ms"] if w["ende_ms"] > w["start_ms"] else w["start_ms"] + NULLWORT_MS
        return self.s(ende)

    def _start_geschuetzt(self, i: int) -> int:
        w = self.woerter[i]
        start = w["start_ms"] if w["ende_ms"] > w["start_ms"] else w["start_ms"] - NULLWORT_MS
        return self.s(start)

    def _f(self, eid: str, code: str, **mehr) -> None:
        self.fehler.append({"eintrag_id": eid, "grund": code, **mehr})

    def _wort(self, eid: str, g: dict) -> Optional[dict]:
        i = g.get("word_index")
        if not isinstance(i, int) or not 0 <= i < len(self.woerter):
            self._f(eid, "anker_veraltet", feld="word_index", erwartet=g.get("expected_word"), gefunden=None)
            return None
        w = self.woerter[i]
        if g.get("expected_word") != w["wort"]:
            self._f(eid, "anker_veraltet", feld="expected_word", word_index=i,
                    erwartet=g.get("expected_word"), gefunden=w["wort"])
            return None
        return w

    def _luecke(self, eid: str, g: dict) -> Optional[tuple[int, int]]:
        """Lücke [anfang, ende] in Samples zu {nach_word_index, vor_word_index, expected_*}."""
        nach, vor = g.get("nach_word_index"), g.get("vor_word_index")
        if nach is None and vor is None:
            self._f(eid, "anker_nicht_benachbart", nach_word_index=nach, vor_word_index=vor)
            return None
        if nach is not None and vor is not None and vor != nach + 1:
            self._f(eid, "anker_nicht_benachbart", nach_word_index=nach, vor_word_index=vor)
            return None
        ok = True
        for idx, feld in ((nach, "expected_nach"), (vor, "expected_vor")):
            if idx is None:
                continue
            if not isinstance(idx, int) or not 0 <= idx < len(self.woerter):
                self._f(eid, "anker_veraltet", feld=feld, erwartet=g.get(feld), gefunden=None)
                ok = False
            elif g.get(feld) != self.woerter[idx]["wort"]:
                self._f(eid, "anker_veraltet", feld=feld, word_index=idx, erwartet=g.get(feld),
                        gefunden=self.woerter[idx]["wort"])
                ok = False
        if not ok:
            return None
        anfang = 0 if nach is None else self.s(self.woerter[nach]["ende_ms"])
        ende = self.samples if vor is None else self.s(self.woerter[vor]["start_ms"])
        return anfang, ende

    def _lueckenpunkt(self, eid: str, g: dict) -> Optional[dict]:
        lu = self._luecke(eid, g)
        if lu is None:
            return None
        v = g.get("versatz_samples")
        laenge = lu[1] - lu[0]
        if not isinstance(v, int) or isinstance(v, bool) or v < 0 or v > laenge:
            self._f(eid, "anker_ausserhalb_luecke", versatz_samples=v, luecke_samples=laenge)
            return None
        p = lu[0] + v
        if g.get("hand"):
            return {"modus": "fest", "punkt": p}
        return {"modus": "naechste", "punkt": p, "max": self.s(NAECHSTE_MS)}

    def _grenze(self, eid: str, g: Optional[dict], seite: str) -> Optional[dict]:
        if not isinstance(g, dict):
            self._f(eid, "anker_veraltet", feld=seite, erwartet="grenze", gefunden=None)
            return None
        if "word_index" in g:
            w = self._wort(eid, g)
            if w is None:
                return None
            # Nach innen (ins entfernte Wort) bis zu dessen Mitte; nach außen nie ins
            # behaltene Nachbarwort (Hoaxilla 28.11.: „bis zur Mitte des Nachbarworts“
            # schnitt „ihr“ an und nahm ein „Und“ ohne Länge ganz weg, 3 von 6 Nähten).
            i, such = w["i"], self.s(SUCHE_MS)
            if seite == "von":
                nominal = self.s(w["start_ms"])
                lo = max(nominal - such, self._ende_geschuetzt(i - 1) if i > 0 else 0)
                hi = min(nominal + such, self._mitte(i))
                return self._fenster(eid, seite, lo, hi, nominal, -1)
            nominal = self.s(w["ende_ms"])
            lo = max(nominal - such, self._mitte(i))
            hi = min(nominal + such, self._start_geschuetzt(i + 1) if i + 1 < len(self.woerter) else self.samples)
            return self._fenster(eid, seite, lo, hi, nominal, 1)
        return self._lueckenpunkt(eid, g)

    # ── Einträge ────────────────────────────────────────────────────────────
    def _manuell(self, e: dict) -> Optional[dict]:
        """Eigener Schnitt (S8): exakte Grenzen in Samples der Quelle, ohne Vorschlag."""
        eid = e.get("eintrag_id")
        if not isinstance(eid, str) or not MANUELL_ID.match(eid):
            self._f(eid, "manuell_ungueltig", feld="eintrag_id", hinweis="m- und 32 Zeichen 0-9a-f")
            return None
        if e.get("art_wirksam") != "raus":
            self._f(eid, "art_ungueltig", art_wirksam=e.get("art_wirksam"), hinweis="eigener Schnitt nur raus")
            return None
        punkte, ok = {}, True
        for seite in ("von", "bis"):
            g = e.get(seite)
            smp = g.get("sample") if isinstance(g, dict) else None
            if not isinstance(g, dict) or g.get("hand") is not True or not isinstance(smp, int) \
                    or isinstance(smp, bool):
                self._f(eid, "manuell_ungueltig", feld=seite, hinweis="{sample: <int>, hand: true}")
                ok = False
            elif not 0 <= smp <= self.samples:
                self._f(eid, "manuell_ungueltig", feld=seite, sample=smp, samples=self.samples)
                ok = False
            else:
                punkte[seite] = smp
        if not ok:
            return None
        if punkte["von"] >= punkte["bis"]:
            self._f(eid, "manuell_ungueltig", feld="bis", von=punkte["von"], bis=punkte["bis"],
                    hinweis="von < bis")
            return None
        return {"eintrag_id": eid, "art": "raus", "ursprung": "manuell",
                "von": {"modus": "fest", "punkt": punkte["von"]},
                "bis": {"modus": "fest", "punkt": punkte["bis"]}}

    def eintrag(self, e: dict) -> Optional[dict]:
        eid = e.get("eintrag_id")
        if e.get("ursprung") == "manuell":
            return self._manuell(e)
        if e.get("ursprung") not in (None, "vorschlag"):
            self._f(eid, "ursprung_ungueltig", ursprung=e.get("ursprung"))
            return None
        v = self.vorschlaege.get(eid)
        if v is None:
            self._f(eid, "eintrag_unbekannt")
            return None
        art = e.get("art_wirksam")
        if art not in ("raus", "kuerzen"):
            self._f(eid, "art_ungueltig", art_wirksam=art)
            return None
        if art == "raus":
            von, bis = self._grenze(eid, e.get("von"), "von"), self._grenze(eid, e.get("bis"), "bis")
            if von is None or bis is None:
                return None
            auftrag = {"eintrag_id": eid, "art": "raus", "von": von, "bis": bis}
            gv, gb = e.get("von") or {}, e.get("bis") or {}
            if "word_index" in gv and "word_index" in gb and not (gv.get("hand") or gb.get("hand")):
                # Mindestabdeckung (Hoaxilla 28.11.): ein Teilschnitt mitten im „ähm“
                # nahm den Anfang von „ja“ mit und ließ einen Rest „äh“ hörbar.
                a0, b0 = self.woerter[gv["word_index"]], self.woerter[gb["word_index"]]
                auftrag["wort"] = [self.s(a0["start_ms"]), self.s(b0["ende_ms"])]
                auftrag["abdeckung_min"] = ABDECKUNG_MIN
            return auftrag
        # kuerzen: eigener Pausen-Vorschlag oder Ersatzschnitt eines zusammengelegten Eintrags
        quelle = v if v.get("art") == "kuerzen" else (v.get("ohne_enthaltene") or {})
        if quelle.get("art") != "kuerzen":
            self._f(eid, "art_ungueltig", art_wirksam=art, hinweis="Eintrag hat keinen Pausen-Schnitt")
            return None
        anker = e.get("anker") or quelle.get("anker") or {}
        lu = self._luecke(eid, anker)
        if lu is None:
            return None
        ziel_ms = e.get("ziel_ms", quelle.get("ziel_ms"))
        if not isinstance(ziel_ms, int) or ziel_ms < 0:
            self._f(eid, "ziel_ungueltig", ziel_ms=ziel_ms)
            return None
        von = e.get("von")
        if isinstance(von, dict) and von.get("hand"):
            if (von.get("nach_word_index"), von.get("vor_word_index")) != \
                    (anker.get("nach_word_index"), anker.get("vor_word_index")):
                self._f(eid, "anker_nicht_benachbart", hinweis="von liegt nicht in der Lücke des Ankers")
                return None
            p = self._lueckenpunkt(eid, von)
            if p is None:
                return None
            laenge = self.s(int(quelle.get("luecke_ms") or 0)) - self.s(ziel_ms)
            if laenge <= 0:
                self._f(eid, "ziel_ungueltig", ziel_ms=ziel_ms, luecke_ms=quelle.get("luecke_ms"))
                return None
            return {"eintrag_id": eid, "art": "kuerzen",
                    "hand_von": {"punkt": p["punkt"], "laenge": laenge, "luecke_ende": lu[1]}}
        such = self.s(SUCHE_MS)
        nach, vor = anker.get("nach_word_index"), anker.get("vor_word_index")
        lo = max(lu[0] - such, self._mitte(nach) if nach is not None else 0)
        hi = min(lu[1] + such, self._mitte(vor) if vor is not None else self.samples)
        return {"eintrag_id": eid, "art": "kuerzen", "stille": {"lo": lo, "hi": hi, "ziel": self.s(ziel_ms)}}


def pruefen(eintraege: list[dict], abschrift: dict, vorschlaege: dict) -> list[dict]:
    """→ Aufträge für den Rechenprozess, oder 422 mit allen Fehlern auf einmal."""
    p = Pruefung(abschrift, vorschlaege)
    gesehen: set = set()
    auftraege = []
    for e in eintraege:
        eid = e.get("eintrag_id")
        if eid in gesehen:
            p._f(eid, "doppelt")
            continue
        gesehen.add(eid)
        a = p.eintrag(e)
        if a is not None:
            auftraege.append(a)
    if p.fehler:
        codes = sorted({f["grund"] for f in p.fehler})
        raise HTTPException(status_code=422, detail={
            "error": codes[0] if len(codes) == 1 else "anker_fehler", "codes": codes, "eintraege": p.fehler})
    return auftraege
