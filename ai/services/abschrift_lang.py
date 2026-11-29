"""Abschrift langer Sendungen mit Wortankern und Wellenform.

Projekt 32 „KI-Schnitt für Radiosendungen", Paket A2. Vertrag
`radio-schnitt-v2` (Abschrift unverändert seit v1) (Content-Beitrag 6630, bestätigt von Story-Codex am
28.11.2026, Stand v35). Was hier steht, folgt dem Vertrag wörtlich:

- Wörter und Zeiten aus `whisper-1` (verbose_json, word), Sprecher aus
  `gpt-4o-transcribe-diarize`, Zuordnung je Wort nach größter Überdeckung.
- Lange Aufnahmen in Stücke mit Überlappung; an der Mitte der Überlappung
  wird geschnitten, so gibt es an den Nähten weder Lücke noch Doppel.
- Zeiten in ganzen Millisekunden, streng monoton.
- `abschrift_fp` = sha256 über `[[i, wort, start_ms, ende_ms], …]`
  (NFC, ohne Leerzeichen); Testvektor im Vertrag und im Test.
- Peaks: je Fenster `[k·sr/50, (k+1)·sr/50)` ein Paar int8 min/max,
  `werte = ceil(samples · 50 / sr)`, letztes Teilfenster mit.

Die reinen Funktionen hier rufen keinen Anbieter auf; der Ablauf mit
Anbieter und Storage steht in `ai/routes/abschrift_routes.py`.
"""
from __future__ import annotations

import array
import hashlib
import json
import os
import unicodedata
from typing import Iterable, Optional

VERTRAG = "radio-schnitt-v2"
PEAKS_JE_SEKUNDE = 50

# Sprechertrennung schafft höchstens 1400 s je Aufruf; Abstand zur Grenze.
STUECK_MS = int(os.getenv("ABSCHRIFT_STUECK_S", "1320")) * 1000
UEBERLAPP_MS = int(os.getenv("ABSCHRIFT_UEBERLAPP_S", "30")) * 1000

# Ein Vorgabetext mit Fülllauten hält whisper-1 eher dazu an, „äh" mitzuschreiben
# (A1 misst, wie viel das bringt). Kein Inhalt, nur Stil.
FUELL_VORGABE = "Ähm, also, äh, ich meine, hm, ja. Äh, das ist, ähm, so."

# Wort-Durchlauf in kurzen Fenstern, damit die Vorgabe überall gilt (A9). Die Sprecher
# bleiben bei den langen Stücken: dort braucht es Zusammenhang über Minuten.
WORT_FENSTER_MS = int(os.getenv("ABSCHRIFT_WORT_FENSTER_S", "30")) * 1000
WORT_UEBERLAPP_MS = int(os.getenv("ABSCHRIFT_WORT_UEBERLAPP_S", "4")) * 1000
WORT_PARALLEL = int(os.getenv("ABSCHRIFT_WORT_PARALLEL", "8"))


# ── Fingerprint ──────────────────────────────────────────────────────────────

def fingerprint(woerter: Iterable[dict]) -> str:
    folge = [[int(w["i"]), unicodedata.normalize("NFC", str(w["wort"])), int(w["start_ms"]), int(w["ende_ms"])]
             for w in woerter]
    roh = json.dumps(folge, ensure_ascii=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(roh.encode("utf-8")).hexdigest()


# ── Stücke ───────────────────────────────────────────────────────────────────

def stuecke(dauer_ms: int, stueck_ms: int = None, ueberlapp_ms: int = None) -> list[tuple[int, int]]:
    """[(von_ms, bis_ms)] über die ganze Aufnahme, benachbarte Stücke überlappen."""
    stueck_ms = stueck_ms or STUECK_MS
    ueberlapp_ms = UEBERLAPP_MS if ueberlapp_ms is None else ueberlapp_ms
    return _raster(dauer_ms, stueck_ms, ueberlapp_ms)


def wort_fenster(dauer_ms: int) -> list[tuple[int, int]]:
    """Fenster für den Wort-Durchlauf (A9): whisper-1 hält sich nur am Anfang eines
    Aufrufs an die Fülllaut-Vorgabe. Hoaxilla 28.11., Minute 10–15: 22-min-Stücke
    0 „äh“, 30-s-Fenster mit Vorgabe 44 (21 davon auch in der A1-Probe)."""
    return _raster(dauer_ms, WORT_FENSTER_MS, WORT_UEBERLAPP_MS)


def _raster(dauer_ms: int, stueck_ms: int, ueberlapp_ms: int) -> list[tuple[int, int]]:
    if dauer_ms <= 0:
        return []
    if dauer_ms <= stueck_ms:
        return [(0, dauer_ms)]
    schritt = stueck_ms - ueberlapp_ms
    out, von = [], 0
    while True:
        bis = min(von + stueck_ms, dauer_ms)
        out.append((von, bis))
        if bis >= dauer_ms:
            return out
        von += schritt


def _ms(sekunden) -> int:
    return int(round(float(sekunden) * 1000))


def woerter_zusammenfuehren(teile: list[dict]) -> list[dict]:
    """teile: [{"von_ms", "bis_ms", "words": [{"word", "start", "end"} …]}] mit
    Zeiten relativ zum Stück (Sekunden, wie whisper sie liefert).

    Jedes Stück liefert die Wörter, deren Mitte vor der Naht liegt; die Naht
    ist die Mitte der Überlappung mit dem nächsten Stück. Danach fortlaufend
    nummeriert und streng monoton gemacht. Ein Wort, dessen Zeit dabei
    gestaucht werden musste, trägt `sicher: False`."""
    roh: list[dict] = []
    for k, t in enumerate(teile):
        links = 0 if k == 0 else (teile[k - 1]["bis_ms"] + t["von_ms"]) // 2
        rechts = None if k == len(teile) - 1 else (t["bis_ms"] + teile[k + 1]["von_ms"]) // 2
        for w in t.get("words") or []:
            text = unicodedata.normalize("NFC", str(w.get("word") or "").strip())
            if not text:
                continue
            s = t["von_ms"] + _ms(w["start"])
            e = t["von_ms"] + _ms(w["end"])
            mitte = (s + e) // 2
            if mitte < links or (rechts is not None and mitte >= rechts):
                continue
            roh.append({"wort": text, "start_ms": s, "ende_ms": e})
    roh.sort(key=lambda w: (w["start_ms"], w["ende_ms"]))
    out, letztes_ende = [], 0
    for w in roh:
        sicher = True
        s, e = w["start_ms"], w["ende_ms"]
        if s < letztes_ende:
            s, sicher = letztes_ende, False
        if e < s:
            e, sicher = s, False
        if e == s:
            sicher = False
        out.append({"i": len(out), "wort": w["wort"], "start_ms": s, "ende_ms": e, "sicher": sicher})
        letztes_ende = e
    return out


LOCH_MS = 3000          # so lange Stimme ohne Wortanfang: whisper hat das Fenster abgebrochen
LOCH_RAND_MS = 2000     # Ränder eines Fensters zählen nicht (Teilwörter in der Überlappung)
LOCH_SCHWELLE_DB = -40.0
LOCH_ANTEIL = 0.5


def _stimme(peaks: bytes, von_ms: int, bis_ms: int, schwelle: int) -> float:
    k0, k1 = von_ms // 20, min(len(peaks) // 2, -(-bis_ms // 20))
    if k1 <= k0:
        return 0.0
    laut = 0
    for k in range(k0, k1):
        lo = peaks[2 * k] - 256 if peaks[2 * k] > 127 else peaks[2 * k]
        hi = peaks[2 * k + 1] - 256 if peaks[2 * k + 1] > 127 else peaks[2 * k + 1]
        laut += max(abs(lo), abs(hi)) > schwelle
    return laut / (k1 - k0)


def fenster_loecher(words: list, von_ms: int, bis_ms: int, peaks: bytes) -> list[tuple[int, int]]:
    """A9: whisper-1 bricht in manchen 30-s-Fenstern früh ab (Hoaxilla 29.11.: 364–394 s
    17 Wörter statt ~75, 598–628 s 13 statt ~70; zusammen ~170 Wörter verloren). Ein Loch
    ist eine Strecke von mindestens LOCH_MS ohne Wort, in der überwiegend Stimme ist.
    words: whisper-Wörter relativ zum Fenster (Sekunden)."""
    schwelle = max(0, int(127 * 10 ** (LOCH_SCHWELLE_DB / 20)))
    a, b = von_ms + LOCH_RAND_MS, bis_ms - LOCH_RAND_MS
    if b - a < LOCH_MS:
        return []
    belegt = sorted((von_ms + _ms(w["start"]), von_ms + _ms(w["end"])) for w in words or [])
    out, frei = [], a
    for s, e in belegt + [(b, b)]:
        s, e = max(s, a), min(max(e, s), b)
        if s - frei >= LOCH_MS and _stimme(peaks, frei, s, schwelle) >= LOCH_ANTEIL:
            out.append((frei, s))
        frei = max(frei, e)
    return out


def ausrichtung_anwenden(woerter: list[dict], neu: list) -> tuple[list[dict], int]:
    """A9: Zeiten des Aligners (tools/radio_ausrichten.py) übernehmen, `None` behält whisper.
    Danach wieder streng monoton; ein gestauchtes Wort trägt `sicher: False`.
    → (Wörter, Zahl der übernommenen)"""
    if len(neu) != len(woerter):
        raise ValueError("ausrichtung_laenge")
    out, letztes_ende, n = [], 0, 0
    for w, a in zip(woerter, neu):
        s, e = w["start_ms"], w["ende_ms"]
        sicher = w.get("sicher", True)
        if isinstance(a, dict) and isinstance(a.get("start_ms"), int) and isinstance(a.get("ende_ms"), int) \
                and a["ende_ms"] > a["start_ms"]:
            s, e, sicher, n = a["start_ms"], a["ende_ms"], True, n + 1
        if s < letztes_ende:
            s, sicher = letztes_ende, False
        if e <= s:
            e, sicher = s, False
        out.append({**w, "start_ms": s, "ende_ms": e, "sicher": sicher})
        letztes_ende = e
    return out, n


# ── Sprecher ─────────────────────────────────────────────────────────────────

SPLITTER_ANTEIL = 0.02        # unter 2 % der Stücklänge …
SPLITTER_HOECHSTENS_MS = 30_000   # … und unter 30 s Sprechzeit: kein eigener Sprecher


def _splitter_zuweisen(segs: list[dict], stueck_ms: int) -> list[dict]:
    """Etiketten mit zu wenig Sprechzeit im Stück bekommen das Etikett des
    zeitlich nächsten echten Segments (bei Gleichstand das vorige)."""
    summe: dict[str, int] = {}
    for s in segs:
        summe[s["sprecher"]] = summe.get(s["sprecher"], 0) + max(0, s["bis_ms"] - s["von_ms"])
    grenze = min(SPLITTER_HOECHSTENS_MS, stueck_ms * SPLITTER_ANTEIL)
    echt = [s for s in segs if summe[s["sprecher"]] >= grenze]
    if not echt or len(echt) == len(segs):
        return segs
    out = []
    for s in segs:
        if summe[s["sprecher"]] >= grenze:
            out.append(s)
            continue
        def abstand(e):
            if e["bis_ms"] <= s["von_ms"]:
                return (s["von_ms"] - e["bis_ms"], 0)
            if e["von_ms"] >= s["bis_ms"]:
                return (e["von_ms"] - s["bis_ms"], 1)
            return (0, 0)
        out.append(dict(s, sprecher=min(echt, key=abstand)["sprecher"]))
    return out


def segmente_aus_diarize(teile: list[dict]) -> list[dict]:
    """teile: [{"von_ms", "bis_ms", "segments": [{"speaker", "start", "end"} …]}]
    → absolute Segmente [{"sprecher", "von_ms", "bis_ms"}], an den Nähten wie
    bei den Wörtern begrenzt."""
    # Etiketten gelten nur innerhalb eines Stücks: dasselbe „A" kann im
    # nächsten Stück ein anderer Mensch sein, und ein Sprecher bekommt dort
    # oft ein neues Etikett (Langtest 28.11.: ein Erzähler, drei Sprecher).
    # Deshalb je Stück eigene Etiketten und Abgleich über die Überlappung.
    #
    # Hoaxilla 28.11. (#4278): Diarize zersplittert schon im Stück (zehn
    # Etiketten unter 5 s neben zwei echten Stimmen). Splitter gehen an den
    # zeitlich nächsten echten Sprecher desselben Stücks. Und ein Stück, das
    # mit bekannten Sprechern (Referenzen) lief, antwortet mit deren Namen:
    # die gelten direkt, ohne Raten über die Überlappung.
    roh: list[list[dict]] = []
    for k, t in enumerate(teile):
        roh.append(_splitter_zuweisen(
            [{"sprecher": f"{k}:{s.get('speaker') or '?'}",
              "von_ms": t["von_ms"] + _ms(s["start"]), "bis_ms": t["von_ms"] + _ms(s["end"])}
             for s in t.get("segments") or []], t["bis_ms"] - t["von_ms"]))
    zuordnung: dict[str, str] = {}
    for k in range(len(teile)):
        bekannt = set(teile[k].get("bekannt") or [])
        vergeben: set = set()
        for s in roh[k]:
            etikett = s["sprecher"].split(":", 1)[1]
            if etikett in bekannt:
                zuordnung[s["sprecher"]] = f"0:{etikett}"
                vergeben.add(f"0:{etikett}")
        if k == 0:
            for s in roh[0]:
                zuordnung.setdefault(s["sprecher"], s["sprecher"])
            continue
        lo, hi = teile[k]["von_ms"], teile[k - 1]["bis_ms"]
        deckung: dict[tuple, int] = {}
        for neu in roh[k]:
            if neu["sprecher"] in zuordnung:
                continue
            for alt in roh[k - 1]:
                von, bis = max(lo, neu["von_ms"], alt["von_ms"]), min(hi, neu["bis_ms"], alt["bis_ms"])
                if bis > von:
                    schl = (neu["sprecher"], zuordnung.get(alt["sprecher"], alt["sprecher"]))
                    deckung[schl] = deckung.get(schl, 0) + (bis - von)
        for (neu, alt), _d in sorted(deckung.items(), key=lambda x: -x[1]):
            if neu not in zuordnung and alt not in vergeben:
                zuordnung[neu] = alt
                vergeben.add(alt)
        for s in roh[k]:
            zuordnung.setdefault(s["sprecher"], s["sprecher"])
    out = []
    for k, t in enumerate(teile):
        links = 0 if k == 0 else (teile[k - 1]["bis_ms"] + t["von_ms"]) // 2
        rechts = None if k == len(teile) - 1 else (t["bis_ms"] + teile[k + 1]["von_ms"]) // 2
        for s in roh[k]:
            a, b = max(s["von_ms"], links), s["bis_ms"]
            if rechts is not None:
                b = min(b, rechts)
            if b > a:
                out.append({"sprecher": zuordnung[s["sprecher"]], "von_ms": a, "bis_ms": b})
    out.sort(key=lambda s: (s["von_ms"], s["bis_ms"]))
    return out


def _ueberlappungen(segmente: list[dict]) -> list[dict]:
    """Bereiche, in denen Segmente verschiedener Sprecher gleichzeitig laufen."""
    bereiche = []
    for i, a in enumerate(segmente):
        for b in segmente[i + 1:]:
            if b["von_ms"] >= a["bis_ms"]:
                break
            if b["sprecher"] != a["sprecher"]:
                von, bis = max(a["von_ms"], b["von_ms"]), min(a["bis_ms"], b["bis_ms"])
                if bis > von:
                    bereiche.append([von, bis])
    bereiche.sort()
    zus: list[list[int]] = []
    for von, bis in bereiche:
        if zus and von <= zus[-1][1]:
            zus[-1][1] = max(zus[-1][1], bis)
        else:
            zus.append([von, bis])
    return [{"von_ms": a, "bis_ms": b, "grund": "ueberlappung"} for a, b in zus]


def sprecher_zuordnen(woerter: list[dict], segmente: list[dict],
                      namen: Optional[dict] = None) -> tuple[list[dict], list[dict], list[dict]]:
    """Gibt (woerter mit `sprecher`, sprecher-Liste, unsicher-Liste) zurück.

    Sprecher-IDs werden in der Reihenfolge des ersten Auftretens S1, S2 …
    `namen` bildet Diarize-Etiketten auf Namen ab (bekannte Sprecher)."""
    namen = namen or {}
    ids: dict[str, str] = {}
    for s in segmente:
        if s["sprecher"] not in ids:
            ids[s["sprecher"]] = f"S{len(ids) + 1}"
    unsicher = _ueberlappungen(segmente)
    j0 = 0
    for w in woerter:
        while j0 < len(segmente) and segmente[j0]["bis_ms"] <= w["start_ms"]:
            j0 += 1
        bester, beste = None, 0
        j = j0
        while j < len(segmente) and segmente[j]["von_ms"] < max(w["ende_ms"], w["start_ms"] + 1):
            s = segmente[j]
            d = min(s["bis_ms"], max(w["ende_ms"], w["start_ms"] + 1)) - max(s["von_ms"], w["start_ms"])
            if d > beste:
                bester, beste = s["sprecher"], d
            j += 1
        w["sprecher"] = ids.get(bester) if bester is not None else None
        if w["sprecher"] is None:
            w["sicher"] = False
        for u in unsicher:
            if u["von_ms"] < w["ende_ms"] and w["start_ms"] < u["bis_ms"]:
                w["sicher"] = False
                break
    # Wörter mit gestauchter oder fehlender Zeit als eigene Bereiche
    for w in woerter:
        if w["ende_ms"] == w["start_ms"]:
            unsicher.append({"von_ms": w["start_ms"], "bis_ms": w["ende_ms"], "grund": "zeit_unsicher"})
    unsicher.sort(key=lambda u: (u["von_ms"], u["bis_ms"]))
    sprecher = [{"id": sid, "name": namen.get(etikett.split(":", 1)[-1])} for etikett, sid in ids.items()]
    return woerter, sprecher, unsicher


# ── Wellenform ───────────────────────────────────────────────────────────────

def peaks_anzahl(samples: int, sample_rate: int) -> int:
    return -(-samples * PEAKS_JE_SEKUNDE // sample_rate)


def peaks(pcm_s16le_mono: bytes, sample_rate: int) -> tuple[bytes, int]:
    """Rohbytes int8 min,max je Fenster und die Zahl der Paare."""
    a = array.array("h")
    a.frombytes(pcm_s16le_mono[: len(pcm_s16le_mono) // 2 * 2])
    if array.array("h", [1]).tobytes() != b"\x01\x00":   # Grosses Endian: auf little drehen
        a.byteswap()
    n = len(a)
    werte = peaks_anzahl(n, sample_rate)
    out = bytearray(2 * werte)
    for k in range(werte):
        s = k * sample_rate // PEAKS_JE_SEKUNDE
        e = min(n, (k + 1) * sample_rate // PEAKS_JE_SEKUNDE)
        if e <= s:
            lo = hi = 0
        else:
            fenster = a[s:e]
            lo, hi = min(fenster), max(fenster)
        out[2 * k] = _int8(lo) & 0xFF
        out[2 * k + 1] = _int8(hi) & 0xFF
    return bytes(out), werte


def _int8(v: int) -> int:
    """s16 → int8 mit Abrundung zur Null hin; −32768 → −128, 32767 → 127."""
    return max(-128, min(127, int(v / 256)))


# ── Anfrage-Identität ────────────────────────────────────────────────────────

def anfrage_hash(rumpf: dict) -> str:
    """Fachlicher Rumpf: ohne `request_id` und ohne die signierte Adresse.
    Die Quelle gehört über `quelle_storage_id` dazu; den sha256 der Bytes
    vergleicht der Lauf selbst (409 quelle_geaendert)."""
    kern = {k: v for k, v in rumpf.items() if k not in ("request_id", "quelle_url", "confirm_api_billing")}
    roh = json.dumps(kern, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(roh.encode("utf-8")).hexdigest()


def abschrift_bauen(quelle: dict, woerter: list[dict], sprecher: list[dict], unsicher: list[dict],
                    peaks_info: dict, herkunft: dict) -> dict:
    return {
        "vertrag": VERTRAG,
        "quelle": quelle,
        "sprecher": sprecher,
        "woerter": [{"i": w["i"], "wort": w["wort"], "start_ms": w["start_ms"], "ende_ms": w["ende_ms"],
                     "sprecher": w.get("sprecher"), "sicher": bool(w.get("sicher", True))} for w in woerter],
        "unsicher": unsicher,
        "abschrift_fp": fingerprint(woerter),
        "peaks": peaks_info,
        "herkunft": herkunft,
    }
