"""
Text AI Routes
==============

Endpoints for text-based AI models:
- Claude (Anthropic)
- ChatGPT (OpenAI)
- Gemini (Google)
"""

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from ai import auth_guard as _ag
# Real operator gate — the local get_api_key() is a placeholder that
# verifies nothing, which is why these three served the owner's spend
# to the open internet until 2026-08-07.
from ai.routes.realtime_routes import require_operator_key
from pydantic import BaseModel, field_validator
from typing import Optional, List, Dict, Any, Union
import asyncio
import contextvars
import logging
import os
import re
import subprocess
import time
from pathlib import Path
from ai.clients.storage_client import storage_api_key
from ai.provider_config import provider_missing

from ai.services import aufruf as _aufruf  # noqa: E402  #4132
from ai.services import log_ohne_inhalt as _ohne_inhalt  # noqa: E402  #7223
logger = logging.getLogger(__name__)
router = APIRouter()


# ──────────────────────────────────────────────────────────────────────
# Concurrency caps — keep the host from melting.
#
# Each CLI subprocess is a fresh node process at ~350 MB resident; on a
# 3.8 GB host shared with 30 other services we cannot let an unbounded
# fan-out of /ai/<provider> requests spin up unlimited subprocesses in
# parallel. Without these caps, 5 concurrent calls swap-thrash and
# load-avg climbs to >30 (verified incident 2026-05-30).
#
# Per-provider semaphores. Defaults tuned for a small box; override via
# env if running on something beefier. Worst-case parallel CLIs:
#   gemini 2 + claude 1 + codex 1 = 4 × ~350MB ≈ 1.4 GB resident
# Leaves ~2.4 GB for uvicorn workers + the rest of the box.
#
# When the semaphore is saturated, requests wait up to ACQUIRE_TIMEOUT
# seconds for a slot and then return 503 with a Retry-After so callers
# back off instead of piling up more pending requests.
_CLI_MAX = {
    "gemini": int(os.getenv("API_AI_CLI_MAX_GEMINI", "2")),
    "claude": int(os.getenv("API_AI_CLI_MAX_CLAUDE", "1")),
    "codex":  int(os.getenv("API_AI_CLI_MAX_CODEX",  "1")),
    "grok":   int(os.getenv("API_AI_CLI_MAX_GROK",   "2")),
}
_CLI_SEM: dict[str, asyncio.Semaphore] = {}
_ACQUIRE_TIMEOUT = float(os.getenv("API_AI_CLI_ACQUIRE_TIMEOUT", "60"))


def _get_cli_semaphore(provider: str) -> asyncio.Semaphore:
    """Lazy-create per-provider semaphore (must be inside an event loop)."""
    sem = _CLI_SEM.get(provider)
    if sem is None:
        sem = asyncio.Semaphore(_CLI_MAX.get(provider, 1))
        _CLI_SEM[provider] = sem
    return sem


def codex_als_benutzer(cmd, env):
    """Laesst `codex` als anderer Benutzer laufen, wenn CODEX_RUN_AS_USER
    gesetzt ist (arkserver: alex).

    Anlass (Automation, 13.09. 03:0x): der Dienst laeuft als root mit
    CODEX_HOME=/home/alex/.codex. Jeder Schreibzugriff von codex machte
    Dateien in Alex' Home root-eigen — zuletzt 12 425 Pfade, darunter
    config.toml mit 0600: `codex debug models` scheiterte fuer alex,
    Automations Waechter brach ab. Ein chown ist ein Pflaster, beim
    naechsten Lauf kippt es zurueck. Laeuft codex als alex, entsteht der
    Zustand nicht: eine auth.json, ein Eigentuemer. Getestet 03:1x als
    root ueber sudo -n -u alex: Antwort in 6 s, keine neuen root-Dateien.

    Nur codex; alle anderen CLIs unveraendert. Fehlt die Variable, ist
    das Verhalten wie bisher.
    """
    import shutil
    user = (os.getenv("CODEX_RUN_AS_USER") or "").strip()
    if not user or not cmd or os.path.basename(str(cmd[0])) != "codex":
        return list(cmd)
    from ai.services import cli_dienst
    if cli_dienst.aktiv():
        # #2937: als apiai nur ueber den root-eigenen Wrapper, ohne Umgebung.
        return cli_dienst.codex_befehl(user, cmd, env)
    binaer = shutil.which("codex", path=env.get("PATH")) or cmd[0]
    umgebung = [f"{k}={env[k]}" for k in ("CODEX_HOME", "PATH", "NO_COLOR", "HOME") if env.get(k)]
    if not env.get("HOME") or env.get("HOME") == "/root":
        umgebung = [u for u in umgebung if not u.startswith("HOME=")]
    return ["sudo", "-n", "-u", user, "-H", "env"] + umgebung + [binaer] + list(cmd[1:])


def _cli_fehler(weg: str, status: int, text: str, felder: Optional[dict] = None) -> HTTPException:
    """#3645: feste Codes fuer die Kette der cloud-api. Ist der Fehler weder
    Kontingent noch Anmeldung, bleibt die Antwort wie bisher."""
    from ai.services import ki_wege
    e = ki_wege.fehler(weg, status, text, felder)
    return e if e is not None else HTTPException(status_code=status, detail=text)


def _cli_fehler_agy(meldung: str, status) -> Optional[HTTPException]:
    from ai.services import ki_wege
    return ki_wege.fehler("agy", 502, str(meldung or ""),
                          {"alt_error": "agy_error", "agy_status": status, "agy_message": meldung})


def _weg_ok(weg: str) -> None:
    from ai.services import ki_wege
    ki_wege.ausgang(weg, "ok")


def _codex_abgelehnt_pruefen(status: int, result, antwort: Optional[str] = None) -> None:
    """#6822: Wirft den festen Fehler, wenn OpenAI den Refresh-Token abgelehnt hat."""
    from ai.services import ki_wege
    e = ki_wege.refresh_ablehnung("codex", status, result.stderr, antwort)
    if e is not None:
        raise e


# Exit-Codes von `env` und der Shell: Datei da, aber nicht ausfuehrbar (126), Datei fehlt (127).
_NICHT_STARTBAR = (126, 127)


def _cli_nicht_installiert(weg: str, text: str) -> HTTPException:
    from ai.services import ki_wege
    return ki_wege.nicht_installiert(weg, text)


def _codex_kontingent_pruefen(result, cmd=()) -> None:
    """#3165: Scheitert ein codex-Lauf am Kontingent, misst die Kontowahl
    sofort (im Hintergrund) statt bis zur naechsten Runde zu warten."""
    try:
        from ai.services import cli_dienst, codex_konten
        if not cli_dienst.konto_modus() or getattr(result, "returncode", 0) == 0:
            return
        if not any(str(a).endswith("/" + cli_dienst.CODEX_DIENST_WRAPPER) for a in (cmd or ())):
            return
        if not codex_konten.ist_kontingentfehler(f"{result.stdout or ''}\n{result.stderr or ''}"[-20000:]):
            return
        import threading
        from ai.services import codex_melden
        threading.Thread(target=codex_konten.nach_kontingentfehler, kwargs={"melden": codex_melden.melden},
                         daemon=True).start()
    except Exception as e:                                    # noqa: BLE001
        logger.warning("codex-konten: Pruefung nach Fehler gescheitert: %s", type(e).__name__)


def bilder_fuer_codex_benutzer(pfade, eigene_ordner=()):
    """Macht lokale Bilder fuer den Benutzer lesbar, als der codex laeuft.

    Anlass (YouTube-Pipeline, 11.10.): seit codex_als_benutzer (13.09.)
    laeuft codex auf arkserver als alex, die Bilder lagen aber weiter
    unter /root/.aiapi-neutral/.vision (/root ist 0700). `-i <pfad>` war
    fuer codex unlesbar; das Modell antwortete "kein Bild sichtbar", der
    Dienst meldete trotzdem "attached 1 image(s)". Acht von acht
    Sichtpruefungen des Piloten waren dadurch blind.

    Ohne CODEX_RUN_AS_USER: unveraendert. Sonst wird jedes lesbare lokale
    Bild in ein Verzeichnis kopiert, das NUR dem Zielbenutzer gehoert
    (0700, Dateien 0600) — die Bilder koennen vertraulich sein, ein
    weltlesbarer Ort kommt nicht in Frage. Rueckgabe: (neue_pfade,
    aufzuraeumende_kopien). Der Aufrufer loescht die Kopien nach dem Lauf.
    Schlaegt das Kopieren fehl, wird das laut (RuntimeError) statt still:
    ein Bild, das codex nicht lesen kann, ist kein angehaengtes Bild.
    """
    import pwd
    import shutil
    import uuid
    user = (os.getenv("CODEX_RUN_AS_USER") or "").strip()
    if not user or not pfade:
        return list(pfade or []), []
    try:
        pw = pwd.getpwnam(user)
    except KeyError:
        raise RuntimeError(f"CODEX_RUN_AS_USER={user} existiert nicht")
    if pw.pw_uid == os.geteuid():
        return list(pfade), []
    from ai.services import cli_dienst
    dienst = cli_dienst.aktiv()
    if dienst:
        # #2937: apiai darf nicht chown-en; der setgid-Eingang (Gruppe
        # apiai-cli) macht die Kopie ueber die Gruppe lesbar.
        basis = cli_dienst.eingang()
    else:
        basis = os.getenv("CODEX_VISION_DIR") or f"/var/lib/api-ai/vision-{user}"
        os.makedirs(basis, mode=0o700, exist_ok=True)
        os.chown(basis, pw.pw_uid, pw.pw_gid)
        os.chmod(basis, 0o700)
    neu, kopien = [], []
    for quelle in pfade:
        q = str(quelle)
        if q.startswith(("http://", "https://")) or not os.path.isfile(q):
            neu.append(q)
            continue
        # #2936: als root wird nur kopiert, was ein Medium unter den erlaubten
        # Wurzeln oder im eigenen Vision-Ordner ist, nie /etc/shadow & Co.
        _cli_home = os.getenv("CLI_HOME") or pwd.getpwuid(os.getuid()).pw_dir
        # eigene_ordner: Ablagen, die der Aufrufer selbst gerade angelegt hat
        # (codex-imagegen laedt Referenzen in seinen Arbeitsordner, im
        # Dienstmodus unter arbeit/ statt /tmp, #2937). Nur genau dieser
        # Ordner, nicht ganz arbeit/: dort liegen auch fremde Laeufe.
        grund = _lokaler_pfad_erlaubt(q, zusatz=(os.path.join(_cli_home, ".aiapi-neutral", ".vision"),
                                                 *eigene_ordner))
        if grund:
            for k in kopien:
                try:
                    os.remove(k)
                except OSError:
                    pass
            raise HTTPException(status_code=422, detail={"error": "local_path_rejected", "reason": grund})
        ziel = os.path.join(basis, "aiimg_" + uuid.uuid4().hex[:12] + os.path.splitext(q)[1])
        shutil.copyfile(q, ziel)
        if dienst:
            cli_dienst.gruppenlesbar_ablegen(ziel)
        else:
            os.chown(ziel, pw.pw_uid, pw.pw_gid)
            os.chmod(ziel, 0o600)
        neu.append(ziel)
        kopien.append(ziel)
    return neu, kopien


LAUF_FORM = re.compile(r"[0-9a-f][0-9a-f-]{7,63}")


def _jsonl_phasen(zeilen_mit_zeit) -> dict:
    """[(sekunden_seit_start, zeile)] aus `codex exec --json` -> erste Zeit je
    Ereignis: start (thread.started), turn (turn.started), antwort (erste
    agent_message), fertig (turn.completed/failed). Rein, damit testbar."""
    import json as _json
    out: dict = {}
    for t, zeile in zeilen_mit_zeit:
        try:
            ev = _json.loads(zeile)
        except Exception:
            continue
        typ = ev.get("type") if isinstance(ev, dict) else None
        if typ == "thread.started":
            out.setdefault("start", t)
            # #7529: die Lauf-Kennung ist auch der Ordnername unter generated_images (gemessen 18.12.)
            lauf = ev.get("thread_id")
            if isinstance(lauf, str) and LAUF_FORM.fullmatch(lauf):
                out.setdefault("lauf", lauf)
        elif typ == "turn.started":
            out.setdefault("turn", t)
        elif typ == "item.completed" and (ev.get("item") or {}).get("type") == "agent_message":
            out.setdefault("antwort", t)
        elif typ in ("turn.completed", "turn.failed"):
            out.setdefault("fertig", t)
    return out


def _mit_phasen_warten(proc, cmd, input, timeout, phasen: dict):
    """Wie communicate(), aber stdout zeilenweise mit Zeitstempel, damit ein
    langsamer Lauf zeigt, WO die Zeit liegt (CLI-Start, Warten aufs Modell,
    Ausgabe) — CloudV2 12.11.: 20 bis 113 s ohne Befund. Timeout: ganze
    Prozessgruppe toeten, dann TimeoutExpired wie subprocess.run."""
    import signal as _signal
    import threading as _th
    import time as _tm
    t0 = _tm.monotonic()
    zeilen: list = []
    fehler: list = []

    def _lies_out():
        try:
            for z in proc.stdout:
                zeilen.append((round(_tm.monotonic() - t0, 2), z))
        except (ValueError, OSError):
            pass

    def _lies_err():
        try:
            fehler.append(proc.stderr.read())
        except (ValueError, OSError):
            pass

    leser = [_th.Thread(target=_lies_out, daemon=True), _th.Thread(target=_lies_err, daemon=True)]
    for th in leser:
        th.start()
    if input is not None and proc.stdin is not None:
        try:
            proc.stdin.write(input)
            proc.stdin.close()
        except (BrokenPipeError, OSError, ValueError):
            pass
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), _signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        phasen.update(_jsonl_phasen(zeilen))
        raise subprocess.TimeoutExpired(cmd, timeout)
    for th in leser:
        th.join(timeout=5)
    phasen.update(_jsonl_phasen(zeilen))
    phasen["gesamt"] = round(_tm.monotonic() - t0, 2)
    return subprocess.CompletedProcess(args=cmd, returncode=proc.returncode,
                                       stdout="".join(z for _, z in zeilen), stderr="".join(fehler))


# #3658: Frist der Kette (time.monotonic()). Gesetzt, kuerzt sie die Zeitgrenze
# der CLI und das Warten auf einen Platz. asyncio.to_thread nimmt den Kontext mit,
# so beendet killpg den Prozess am Budgetende statt ihn weiterlaufen zu lassen.
CLI_FRIST: "contextvars.ContextVar[Optional[float]]" = contextvars.ContextVar("cli_frist", default=None)


def _frist_rest(vorgabe: float) -> float:
    frist = CLI_FRIST.get()
    if frist is None:
        return vorgabe
    return max(1.0, min(vorgabe, frist - time.monotonic()))


def _run_cli_with_pgid(cmd, env, timeout=300, cwd="/", input=None, phasen=None):
    """Run a CLI subprocess as its own process-group leader.

    Two reasons we don't just use ``subprocess.run`` here:

    1. ``start_new_session=True`` makes the child its own pgid leader, so
       a timeout kill can take out the whole group via ``os.killpg`` —
       gemini-cli spawns helper procs (model-router, telemetry) that
       would otherwise survive a plain ``proc.kill()``.

    2. On TimeoutExpired we ``killpg(SIGKILL)`` the whole group, then
       reap, so orphan node procs cannot accumulate.

    KillMode=control-group on the systemd unit (default for Type=simple)
    handles the SERVICE-level restart cleanup separately; this helper
    covers WORKER-level deaths (uvicorn child crash, multiprocessing
    fork weirdness) where systemd doesn't notice.

    Returns a CompletedProcess with the same shape ``subprocess.run``
    would have. Raises ``subprocess.TimeoutExpired`` on timeout after
    cleanup, same as ``subprocess.run``.
    """
    import signal as _signal
    import subprocess
    cmd = codex_als_benutzer(cmd, env)
    timeout = _frist_rest(timeout)
    proc = subprocess.Popen(
        cmd,
        # `input` (Prompt ueber stdin statt argv): argv ist auf ~128 KB
        # begrenzt (MAX_ARG_STRLEN), ein Kleinhirn-Spannenkontext oder ein
        # langes Dokument sprengt das mit "Argument list too long". codex
        # liest die Anweisung von stdin, wenn das Prompt-Argument `-` ist.
        stdin=subprocess.PIPE if input is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=cwd,
        text=True,
        start_new_session=True,  # own pgid for clean group-kill
    )
    if phasen is not None:
        res = _mit_phasen_warten(proc, cmd, input, timeout, phasen)
        _codex_kontingent_pruefen(res, cmd)
        return res
    try:
        stdout, stderr = proc.communicate(input=input, timeout=timeout)
    except subprocess.TimeoutExpired:
        # Take out the whole process group, not just the direct child
        try:
            os.killpg(os.getpgid(proc.pid), _signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        # Reap so we don't leak zombies
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
        raise
    res = subprocess.CompletedProcess(
        args=cmd,
        returncode=proc.returncode,
        stdout=stdout,
        stderr=stderr,
    )
    _codex_kontingent_pruefen(res, cmd)
    return res


# Which real account a gated endpoint spends on. The 403 used to say
# "Gemini API (GCP-billed)" for ALL of them — copy-paste, caught by
# Tschepp 2026-08-07 while pricing a 3D run. Two of the three pointed at
# the wrong cost centre, and at the one account that is deliberately dead
# since the May 2026 incident (209,56 EUR) — so a reader chasing the cost
# would have looked at a pot that cannot be charged.
#
# The cap below is a separate matter and NOT fixed here: it is the Gemini
# tracker for every endpoint in this list. See the note in the module the
# caller lives in.
_BILLING_ACCOUNTS = {
    "transcribe-gemini": "the Google/GCP account (Gemini API)",
    "kling-video": "the Kling prepaid unit balance",
    "hunyuan-3d": "the Tencent Cloud account (Hunyuan 3D)",
    "higgsfield-video": "the Higgsfield credit balance",
    "higgsfield-image": "the Higgsfield credit balance",
}


def _check_api_billing_gate(confirmed: Optional[bool], endpoint: str) -> None:
    """Reject the request unless:
      1. caller explicitly opted in to GCP-billed Gemini API via
         ``confirm_api_billing: true`` in the request body, AND
      2. the monthly cap has not been reached.

    Cap mechanics: see ``ai.services.cost_tracker``. Per-host budget is
    half of Alex' total monthly cap (15 EUR), since we run on two hosts
    and don't (yet) have a federation-coherent shared counter — the
    approximation reaches at-most 15 EUR total in the worst case where
    one host alone hits its cap.

    Raises:
      HTTPException(403) when the body flag is missing — protects against
        accidental API spending from a misconfigured caller.
      HTTPException(429) when the monthly cap is reached — hard cutoff for
        all callers including those who sent confirm_api_billing=true.
        See the cost-incident postmortem (Mai 2026, 209 EUR) for context.
    """
    from ..services.cost_tracker import cost_tracker

    if not confirmed:
        raise HTTPException(
            status_code=403,
            detail={
                "error": "api_billing_confirmation_required",
                "endpoint": endpoint,
                "hint": (
                    f"This path is billed on {_BILLING_ACCOUNTS.get(endpoint, 'an external provider account')}"
                    " — not a subscription. Send `confirm_api_billing: true`"
                    " in the request body to acknowledge billing exposure."
                ),
            },
        )

    if cost_tracker.should_block_request():
        status = cost_tracker.get_status()
        raise HTTPException(
            status_code=429,
            detail={
                "error": "monthly_api_cap_reached",
                "endpoint": endpoint,
                "spent_eur": round(status.get("total_cost_eur", 0.0), 2),
                "budget_eur": status.get("monthly_budget_eur"),
                "hint": ("Per-host monthly cap reached. Cap resets at the "
                         "start of the next calendar month. Subscription "
                         "endpoints (/ai/claude, /ai/chatgpt) are unaffected."),
            },
        )


def _download_storage_images(prompt_text):
    # Scan the prompt for storage media URLs, download each to a HOME-rooted
    # vision-tmp dir; return [(url, local_path)]. Lets the CLI read a LOCAL
    # file instead of WebFetching the URL -> deterministic for codex/gemini.
    # Fetched WITHOUT the storage key (#2659): the prompt comes from an unchecked
    # caller. Public files and signed URLs work. What cannot be read stays out of
    # the result: _mit_hinweis_unlesbar tells the model, so it neither invents the
    # image nor fails a pure text task.
    # Caller MUST delete the local files after the CLI call.
    #
    # Path-under-cwd, NOT /tmp and NOT just under $HOME: gemini-cli v0.46+
    # enforces a workspace sandbox scoped to the **cwd** (not $HOME) even
    # with --no-sandbox --yolo --skip-trust. Anything outside the cwd
    # resolves "outside the allowed workspace", the internal read_file
    # tool-call silently fails, and the model answers from the text
    # prompt alone — confident hallucinated species. Verified 2026-06-15
    # via SWFME's Knowledge pipeline (bee image -> "Gentiana verna @1.0").
    # Service runs CLI with cwd=$HOME/.aiapi-neutral, so images must go
    # UNDER that directory (.aiapi-neutral/.vision/) so the workspace
    # check passes and the @path attaches the image as a multimodal part.
    import re, uuid, pwd
    try:
        import httpx
    except Exception:
        return []
    from ai.clients.storage_abruf import medien_adressen, oeffne_sync, ohne_anfrage
    urls = medien_adressen(prompt_text)
    out = []
    cli_home = os.getenv("CLI_HOME") or pwd.getpwuid(os.getuid()).pw_dir
    img_dir = os.path.join(cli_home, ".aiapi-neutral", ".vision")
    try:
        os.makedirs(img_dir, exist_ok=True)
    except OSError:
        img_dir = "/tmp"
    # Cap vision-image downloads. A real (down-scaled) image is tens of KB;
    # anything huge is a mis-registered non-image — e.g. a multi-GB ZIP bundle
    # stored as image/jpg — that would balloon RSS and OOM the process the
    # moment r.content pulls the whole body into memory. Guard BOTH the
    # declared Content-Length AND the actually-streamed bytes, so an absent or
    # lying header can't sneak a 12 GB body past us. (2026-07-10 incident:
    # 15 ZIP archives up to 19 GB registered as images in the O'Neal set.)
    max_bytes = 50 * 1024 * 1024
    for url in dict.fromkeys(urls):
        p = None
        try:
            with httpx.Client(timeout=30.0, follow_redirects=False) as c:
                with oeffne_sync(c, url) as r:
                    ct = r.headers.get('content-type', '')
                    # Videos (Carbon liest sie samt Ton, 14.11.) mit eigener Endung
                    # und eigener Grenze; Bilder bleiben bei 50 MB.
                    ist_video = ct.startswith('video/')
                    grenze = (int(os.getenv('VISION_VIDEO_MAX_MB', '300')) * 1024 * 1024) if ist_video else max_bytes
                    clen = r.headers.get('content-length')
                    if clen and int(clen) > grenze:
                        logger.warning('localize: skip oversized ref %s (%s bytes > cap)' % (ohne_anfrage(url), clen))
                        continue
                    if ist_video:
                        ext = {'video/quicktime': 'mov', 'video/webm': 'webm'}.get(ct.split(';')[0].strip(), 'mp4')
                    elif ct.split(';')[0].strip() == 'application/pdf':
                        ext = 'pdf'   # #4580: wird im agy-Weg in Seiten zerlegt
                    else:
                        ext = 'png' if 'png' in ct else ('webp' if 'webp' in ct else 'jpg')
                    p = os.path.join(img_dir, 'aiimg_' + uuid.uuid4().hex[:10] + '.' + ext)
                    total = 0
                    with open(p, 'wb') as fh:
                        for chunk in r.iter_bytes(65536):
                            total += len(chunk)
                            if total > grenze:
                                raise ValueError('stream exceeded %d-byte cap' % grenze)
                            fh.write(chunk)
            out.append((url, p))
            logger.info('localized storage image -> ' + p)
        except Exception as e:
            if p:  # drop any partial file so the CLI never reads a truncated/oversized image
                try:
                    os.remove(p)
                except OSError:
                    pass
            logger.warning('localize: download failed/skipped for ' + ohne_anfrage(url) + ': ' + str(e).replace(url, ohne_anfrage(url)))
    return out


def _mit_hinweis_unlesbar(prompt_text, imgs):
    """Haengt an den Prompt, welche Storage-Adressen nicht gelesen werden konnten.

    Ein Link im Text ist oft kein Auftrag: Das Vorlesen einer Antwort mit privatem
    Link (Prosa ueber /ai/chatgpt) darf daran nicht scheitern (Post 5782). Eine
    Bildfrage darf aber auch nicht still ohne Bild beantwortet werden.
    """
    from ai.clients.storage_abruf import medien_adressen, ohne_anfrage
    geholt = {u for u, _p in imgs}
    fehlend = [ohne_anfrage(u) for u in medien_adressen(prompt_text) if u not in geholt]
    if not fehlend:
        return prompt_text
    fehlend = list(dict.fromkeys(fehlend))
    return (f"{prompt_text}\n\n[Hinweis des Dienstes: Diese Dateien konnten nicht gelesen werden, "
            f"du siehst ihren Inhalt nicht: {', '.join(fehlend)}. Beschreibe sie nicht. Braucht die "
            "Aufgabe ihren Inhalt, sage das ausdruecklich. Private Dateien gehen nur ueber eine "
            "signierte Adresse (assets_download).]")


def _check_minimax_billing_gate(confirmed: Optional[bool], endpoint: str) -> None:
    """MiniMax-side twin of ``_check_api_billing_gate``.

    Same default-deny semantics, separate cost-tracker (25 EUR/month cap).
    Reject the request unless the caller explicitly opted in via
    ``confirm_api_billing: true`` AND the MiniMax monthly cap has not
    been reached.

    Raises:
      HTTPException(403) when the body flag is missing.
      HTTPException(429) when the cap is reached — hard cutoff for ALL
        callers including those who sent confirm_api_billing=true.
    """
    from ..services.minimax_cost_tracker import minimax_cost_tracker

    if not confirmed:
        raise HTTPException(
            status_code=403,
            detail={
                "error": "api_billing_confirmation_required",
                "endpoint": endpoint,
                "provider": "minimax",
                "hint": ("This path hits the MiniMax API (pay-as-you-go, "
                         "billed against MINIMAX_MULTIMODAL_API_KEY). Send "
                         "`confirm_api_billing: true` in the request body to "
                         "acknowledge billing exposure."),
            },
        )

    if minimax_cost_tracker.should_block_request():
        status = minimax_cost_tracker.get_status()
        raise HTTPException(
            status_code=429,
            detail={
                "error": "monthly_api_cap_reached",
                "endpoint": endpoint,
                "provider": "minimax",
                "spent_eur": round(status.get("total_cost_eur", 0.0), 2),
                "budget_eur": status.get("monthly_budget_eur"),
                "hint": ("MiniMax monthly cap reached. Cap resets at the "
                         "start of the next calendar month. Subscription "
                         "endpoints (/ai/claude, /ai/chatgpt) are unaffected."),
            },
        )


def _check_deepseek_billing_gate(confirmed: Optional[bool], endpoint: str) -> None:
    """DeepSeek-side twin of ``_check_minimax_billing_gate``.

    Same default-deny + cap-check semantics. Cap is 25 EUR/month by
    default (env: ``DEEPSEEK_MONTHLY_BUDGET_EUR``). Separate envelope
    from Gemini (15), MiniMax (25), OpenAI (50) — DeepSeek burn doesn't
    block other providers and vice versa.

    Raises:
      HTTPException(403) when the body flag is missing.
      HTTPException(429) when the cap is reached.
    """
    from ..services.deepseek_cost_tracker import deepseek_cost_tracker

    if not confirmed:
        raise HTTPException(
            status_code=403,
            detail={
                "error": "api_billing_confirmation_required",
                "endpoint": endpoint,
                "provider": "deepseek",
                "hint": ("DeepSeek V4 is pay-as-you-go billed against "
                         "DEEPSEEK_API_KEY (separate from MiniMax + OpenAI "
                         "+ GCP caps). Approx: deepseek-v4-flash ≈ "
                         "$0.07/1M input + $0.27/1M output, deepseek-v4-pro "
                         "≈ $0.27/1M input + $1.10/1M output. Send "
                         "`confirm_api_billing: true` to acknowledge."),
            },
        )

    if deepseek_cost_tracker.should_block_request():
        status = deepseek_cost_tracker.get_status()
        raise HTTPException(
            status_code=429,
            detail={
                "error": "monthly_api_cap_reached",
                "endpoint": endpoint,
                "provider": "deepseek",
                "spent_eur": round(status.get("total_cost_eur", 0.0), 2),
                "budget_eur": status.get("monthly_budget_eur"),
                "hint": ("DeepSeek monthly cap reached. Cap resets at the "
                         "start of the next calendar month."),
            },
        )


async def _acquire_cli_slot(provider: str):
    """Wait up to ACQUIRE_TIMEOUT for a CLI slot; raise 503 on overflow."""
    sem = _get_cli_semaphore(provider)
    started = time.monotonic()
    try:
        await asyncio.wait_for(sem.acquire(), timeout=_frist_rest(_ACQUIRE_TIMEOUT))
    except asyncio.TimeoutError:
        logger.warning(
            f"{provider} CLI semaphore saturated for {_ACQUIRE_TIMEOUT}s "
            f"(max={_CLI_MAX.get(provider)}); rejecting with 503"
        )
        raise HTTPException(
            status_code=503,
            detail={
                "error": (
                    f"{provider} CLI is saturated. Server is protecting the "
                    "host from swap-thrash. Retry with backoff."
                ),
                "code": "cli_capacity",
                "max_concurrent": _CLI_MAX.get(provider),
                "queued_wait_seconds": round(time.monotonic() - started, 1),
                "retry_after": 5,
            },
            headers={"Retry-After": "5"},
        )
    return sem


# ──────────────────────────────────────────────────────────────────────
# Federation persona injection
#
# Background: the /ai/<provider> endpoints shell a CLI subprocess. Those
# CLIs authenticate via OAuth credentials resolved from the credentialed
# bot-home that the systemd unit points at:
#   claude  -> $CLAUDE_CONFIG_DIR/.credentials.json
#   codex   -> $CODEX_HOME/auth.json
#   gemini  -> $HOME/.gemini/oauth_creds.json
# A refresh loop keeps those tokens fresh. We therefore must NOT repoint
# CLAUDE_CONFIG_DIR/CODEX_HOME/HOME at a fresh per-endpoint persona dir —
# that would strip the credentials and 401 every call (the cred-drift
# landmine). Instead we fetch the *rendered persona string* from cloud-api
# and inject it as a system prompt:
#   claude -> --append-system-prompt <persona>   (alongside any caller system)
#   codex  -> prepended to the prompt text        (no --system-prompt flag)
#   gemini -> prepended to the prompt text         (no --system-prompt flag)
# This is federation-fragment-aware (toggle per endpoint via the virtual
# bot's disabled_fragments on cloud-api) yet credential-safe.
CLOUD_API_URL = os.getenv("CLOUD_API_URL", "https://cloud-api.arkserver.arkturian.com")
PERSONAS_DIR = Path(os.getenv("AI_API_PERSONAS_DIR", "/var/lib/api-ai/personas"))
PERSONA_TTL_S = int(os.getenv("AI_API_PERSONA_TTL", "60"))
# endpoint token -> instruction filename rendered by cloud-api per agent
_PERSONA_INSTR = {"claude": "CLAUDE.md", "chatgpt": "AGENTS.md", "gemini": "GEMINI.md"}


_PERSONA_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


def _persona_pruefen(variant) -> str:
    """#2935/#2936: persona_variant landete ungeprueft in einem Pfad (Schreiben
    als root) und in einer URL mit X-IACP-Token. Nur ein Name ist erlaubt."""
    if not isinstance(variant, str) or not _PERSONA_NAME.match(variant):
        raise ValueError("persona_variant: nur a-z 0-9 _ -, 1 bis 32 Zeichen")
    return variant


def persona_dir_for(endpoint: str, variant: str) -> Path:
    return PERSONAS_DIR / f"api-ai-{endpoint}-{_persona_pruefen(variant)}"


async def get_persona_bundle(endpoint: str, variant: Optional[str]) -> dict:
    """Return ``{"rendered": str|None, "allowed_tools": list[str]}`` for
    ``api-ai-<endpoint>-<variant>``.

    Fetches cloud-api's ``/api/sessions/<vbot>/effective-prompt`` (which since
    the MCP-toolset rollout also carries ``allowed_tools``) and caches the full
    response JSON on disk (TTL ``PERSONA_TTL_S``). Disk cache survives worker
    restarts and is shared across uvicorn workers. Best-effort: returns an empty
    bundle when ``variant`` is falsy or the fetch fails, so the endpoint always
    proceeds (bare) rather than erroring.
    """
    import json as _json
    empty = {"rendered": None, "allowed_tools": []}
    if not variant:
        return empty
    import httpx
    try:
        variant = _persona_pruefen(variant)
    except ValueError:
        return empty
    vbot = f"api-ai-{endpoint}-{variant}"
    cache_dir = PERSONAS_DIR / vbot
    cache = cache_dir / "effective.json"

    def _parse(path: Path):
        try:
            d = _json.loads(path.read_text(encoding="utf-8"))
            return {
                "rendered": ((d.get("rendered") or "").strip() or None),
                "allowed_tools": d.get("allowed_tools") or [],
            }
        except Exception:
            return None

    # Serve from cache while fresh
    try:
        if cache.exists() and (time.time() - cache.stat().st_mtime) <= PERSONA_TTL_S:
            cached = _parse(cache)
            if cached is not None:
                return cached
    except OSError:
        pass

    # (Re)fetch from cloud-api
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            from urllib.parse import quote as _quote
            r = await client.get(f"{CLOUD_API_URL}/api/sessions/{_quote(vbot, safe='')}/effective-prompt")
            r.raise_for_status()
            payload = r.json()
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache.write_text(_json.dumps(payload), encoding="utf-8")
        return {
            "rendered": ((payload.get("rendered") or "").strip() or None),
            "allowed_tools": payload.get("allowed_tools") or [],
        }
    except Exception as e:
        logger.warning(f"persona fetch failed for {vbot}: {e}; falling back to stale/none")
        stale = _parse(cache) if cache.exists() else None
        return stale if stale is not None else empty


def _load_host_mcp_servers() -> dict:
    """Return the host bot-home ``.claude.json`` ``mcpServers`` map (name ->
    server config WITH its auth ``headersHelper``). Located via
    CLAUDE_CONFIG_DIR so it matches the dir the CLI authenticates from."""
    import json as _json
    cfg_dir = os.getenv("CLAUDE_CONFIG_DIR") or os.getenv("HOME") or ""
    path = Path(cfg_dir) / ".claude.json"
    try:
        data = _json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning(f"could not read MCP servers from {path}: {e}")
        return {}

    def _find(obj):
        if isinstance(obj, dict):
            srv = obj.get("mcpServers")
            if isinstance(srv, dict) and srv:
                return srv
            for v in obj.values():
                r = _find(v)
                if r:
                    return r
        return {}

    return _find(data)


def build_mcp_config(persona_dir: Path, allowed_tools: list) -> Optional[Path]:
    """Materialise a claude ``--mcp-config`` file holding exactly the MCP
    servers referenced by ``allowed_tools`` (server name = the ``mcp__<server>__``
    prefix), sourced WITH auth from the host ``.claude.json``. Returns the path,
    or ``None`` when no servers resolve.

    Why explicit ``--mcp-config`` instead of the CLAUDE_CONFIG_DIR servers: the
    persona path uses ``--setting-sources project`` which strips user-scoped MCP
    servers (verified — knowledge/artrack disappear). An explicit ``--mcp-config``
    + ``--strict-mcp-config`` is independent of setting-sources, so persona
    suppression and MCP tools coexist. Credentials still load from
    CLAUDE_CONFIG_DIR/.credentials.json regardless.
    """
    import json as _json
    wanted = set()
    for t in (allowed_tools or []):
        if t.startswith("mcp__"):
            parts = t.split("__")
            if len(parts) >= 2 and parts[1]:
                wanted.add(parts[1])
    if not wanted:
        return None
    host = _load_host_mcp_servers()
    servers = {n: host[n] for n in wanted if n in host}
    if not servers:
        logger.warning(
            f"allowed_tools reference servers {sorted(wanted)} but none found in host .claude.json"
        )
        return None
    try:
        persona_dir.mkdir(parents=True, exist_ok=True)
        path = persona_dir / ".mcp.json"
        path.write_text(_json.dumps({"mcpServers": servers}), encoding="utf-8")
        return path
    except OSError as e:
        logger.warning(f"could not write mcp-config: {e}")
        return None


# Request/Response Models
class PromptText(BaseModel):
    """Nested text/images structure for legacy compatibility"""
    text: str
    images: Optional[List[str]] = None  # Base64 encoded images (legacy, not supported by CLI)
    image_paths: Optional[List[str]] = None  # Local file paths - Claude CLI reads these directly

class Prompt(BaseModel):
    @field_validator("persona_variant", check_fields=False)
    @classmethod
    def _persona_name(cls, v):
        return v if v is None else _persona_pruefen(v)

    prompt: Union[str, PromptText]  # Support both string and nested object
    system: Optional[str] = None
    max_tokens: Optional[int] = 1000
    temperature: Optional[float] = 0.7
    conversation_history: Optional[List[Dict[str, str]]] = None
    image_paths: Optional[List[str]] = None  # Top-level image paths for convenience
    # Reasoning depth knob. Maps to claude `--effort`, codex
    # `-c model_reasoning_effort=`, gemini = currently not supported by
    # CLI (logged + ignored). Frontend should source the allowed values
    # from /ai/models providers_meta.<provider>.efforts.available.
    effort: Optional[str] = None
    # GCP-cost-incident hardening (2026-05-30): explicit opt-in flag required
    # for any path that hits the Gemini *API* (vision/transcribe SDK calls).
    # The /ai/gemini text path is hard-503'd until OAuth subscription is set
    # up — for that path this flag has no effect. For vision + transcribe-gemini
    # the call is rejected with 403 unless `true`, and 429'd if the monthly
    # cap is exceeded regardless of confirmation.
    confirm_api_billing: Optional[bool] = False
    # Federation persona injection (opt-in). When set (e.g. "default" /
    # "test"), the rendered persona of the virtual bot
    # ``api-ai-<endpoint>-<variant>`` is fetched from cloud-api and injected
    # as a system prompt (see ``get_persona_prompt``). None = no injection,
    # i.e. the historical "bare CLI" behaviour — kept as the default so
    # existing callers (storage/review/knowledge) are unaffected.
    persona_variant: Optional[str] = None
    # Codex-Sandbox (nur /ai/chatgpt). Default None = bisheriges Verhalten
    # (--dangerously-bypass-approvals-and-sandbox: volles Netz + Dateisystem,
    # noetig fuer Aufrufer, deren Prompts URLs abrufen sollen).
    # "read-only" = `codex exec -s read-only`: das Modell kann lesen, aber
    # nichts ausfuehren/schreiben/netzen. Fuer Aufrufer, die FREMDEN Text
    # durch Codex leiten (Kleinhirn-Derivator #4907: beliebiger Agent-Turn
    # als Prompt), ist das Pflicht — sonst ist jeder verdichtete Turn eine
    # Injektionsflaeche in eine werkzeugfaehige CLI ohne Sandbox (§14.5).
    sandbox: Optional[str] = None
    # Strukturierte Ausgabe (3DPresenter, #1696). Wird 1:1 an die
    # OpenAI-kompatiblen API-Pfade /ai/deepseek und /ai/m3
    # durchgereicht. Die CLI-Pfade (/ai/claude, /ai/chatgpt,
    # /ai/gemini, /ai/grok) kennen keinen solchen Schalter — dort wird
    # das Feld mit 422 abgewiesen statt still verschluckt, sonst haelt
    # der Aufrufer Prosa fuer JSON.
    response_format: Optional[Dict[str, Any]] = None
    # Werkzeuge (nur /ai/chatgpt, und /ai/claude ueber Codex). False schaltet
    # in codex Shell, Code-Modus, Apps und Plugins ab: reiner Textaufruf.
    # Anlass 11.11. (CloudV2, Vorlesen): "in 150 Woertern" bei effort high
    # liess das Modell per Shell nachzaehlen, 3 Runden, 42k Tokens, 90 s.
    # Vorgabe seit #2936 (14.11.2026): None = AUS. Werkzeuge (Shell, Code)
    # nur auf ausdruecklichen Wunsch UND mit Betreiber-Schluessel; gemessen
    # nutzte am 13./14.11. kein Aufruf Shell oder Websuche.
    # Auf anderen CLI-Pfaden 422 bei tools=false.
    tools: Optional[bool] = None
    # request_id (nur /ai/chatgpt): dauerhafter Status + Idempotenz nach dem
    # narrate-Muster (Story, PM-Entscheidung 13.09.): ein Timeout nach
    # ausgefuehrtem Auftrag heisst "Ergebnis wiederfinden", nicht
    # "Kontingent nochmal ausgeben".
    request_id: Optional[str] = None
    # Rueckfall auf den Abo-Standard, wenn codex das angeforderte Modell
    # ablehnt — nur ausdruecklich. Ohne Opt-in ist eine Ablehnung ein 422,
    # kein stiller Lauf auf einem anderen Modell (Automation, 15.09.2026).
    # Die Antwort benennt den Rueckfall: model_requested, model_fallback.
    model_fallback: bool = False
    # Modellwahl im Rumpf. Der Abfrageparameter `?model=` bleibt der
    # dokumentierte Weg und hat Vorrang; dieses Feld gibt es, weil
    # Aufrufer es erwartungsgemaess in den Rumpf schreiben und Pydantic
    # unbekannte Felder STILL verwirft. Gemessen am 12.09.: ein Aufruf
    # mit {"model": "gpt-5.6-terra"} im Rumpf lief auf der Vorgabe und
    # meldete `model: "codex-default"` zurueck — der Aufrufer hielt eine
    # Auswertung fuer das Ergebnis eines Modells, das nie lief.
    model: Optional[str] = None
    # Nur /ai/claude: "claude" verlangt Claude selbst. Ist der Betreiber-
    # Schalter CLAUDE_ROUTE=codex aktiv, kommt dann 503 statt eines Laufs
    # auf Codex — nichts weicht still aus.
    require_provider: Optional[str] = None


class AIResponse(BaseModel):
    response: str
    message: Optional[str] = None  # Alias for 'response' for legacy compatibility
    model: str
    tokens_used: Optional[int] = None
    finish_reason: Optional[str] = None
    # Gesetzt, wenn der Server einen Effort eingesetzt hat, den der
    # Aufrufer nicht genannt hat. Damit die Vorgabe nicht STILL ist:
    # Wer sie sieht, kann sie beim naechsten Mal selbst waehlen.
    effort_applied: Optional[str] = None
    # Reasoning-Tokens des Modells (codex: `reasoning_output_tokens`, agy:
    # `thinking_tokens`). Der einzige verlaessliche Fingerabdruck dafuer, ob
    # ein Effort WIRKT — `tokens_used` ist dafuer blind (Automation, 02.09.:
    # low vs. ultra unterschieden sich um 1 %, weil 14k davon Systemprompt
    # sind und die Reasoning-Tokens verworfen wurden).
    thinking_tokens: Optional[int] = None
    # Gesetzt, wenn nicht das gelaufen ist, was angefordert (oder als
    # Servervorgabe gewaehlt) war: model_requested = das abgelehnte Modell,
    # model_fallback = true, `model` = was wirklich lief.
    model_requested: Optional[str] = None
    model_fallback: bool = False
    # /ai/claude mit CLAUDE_ROUTE=codex (Alex, 30.10.2026): gesetzt, wenn der
    # Aufruf serverseitig auf einem anderen Anbieter lief; `model` ist dann
    # das tatsaechliche Modell, model_requested das angefragte.
    routed_to: Optional[str] = None
    # #4990: Rueckfall innerhalb von agy {von, nach, grund, bis}, wenn die Modellgruppe
    # ihr Kontingent erschoepft hat (Betreiber-Konfiguration AGY_RUECKFALL).
    modell_rueckfall: Optional[Dict[str, Any]] = None

    def __init__(self, **data):
        super().__init__(**data)
        # Auto-populate message field from response if not provided
        if not self.message and self.response:
            self.message = self.response


# Placeholder for API key validation
def get_api_key():
    # TODO: Implement API key validation
    return "placeholder"


_ERLAUBTE_AUSGABEFORMEN = ("text", "json_object", "json_schema")


def _pruefe_response_format(prompt: "Prompt", endpoint: str) -> Optional[Dict[str, Any]]:
    """Gibt das durchzureichende ``response_format`` zurueck oder None.

    Verworfen wird fail-closed: eine unbekannte Form ergibt 422 statt
    eines Aufrufs, dessen Ausgabe der Anbieter frei formt.
    """
    rf = getattr(prompt, "response_format", None)
    if rf is None:
        return None
    if not isinstance(rf, dict) or not rf.get("type"):
        raise HTTPException(
            status_code=422,
            detail={
                "error": "invalid_response_format",
                "hint": 'Expected an object with a "type" field, e.g. {"type": "json_object"}.',
                "supported": list(_ERLAUBTE_AUSGABEFORMEN),
            },
        )
    art = str(rf.get("type"))
    if art not in _ERLAUBTE_AUSGABEFORMEN:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "unsupported_response_format",
                "given": art,
                "supported": list(_ERLAUBTE_AUSGABEFORMEN),
                "endpoint": endpoint,
            },
        )
    if art == "json_object":
        # Beide Anbieter verlangen das Wort "json" irgendwo in der
        # Unterhaltung, sonst weisen sie den Aufruf ab. Gemessen am
        # 12.09. gegen api.deepseek.com: 400 „Prompt must contain the
        # word 'json' in some form". Ohne diese Pruefung kaeme das beim
        # Aufrufer als 502 `deepseek_upstream_error` an — ein fremder
        # Fehler in fremder Sprache fuer ein Versaeumnis, das er selbst
        # in einem Wort beheben kann.
        text = prompt.prompt if isinstance(prompt.prompt, str) else prompt.prompt.text
        umfeld = f"{text or ''} {prompt.system or ''}"
        for eintrag in (prompt.conversation_history or []):
            umfeld += " " + str(eintrag.get("content") or "")
        if "json" not in umfeld.lower():
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "json_mode_needs_the_word_json",
                    "hint": ("Bei response_format {\"type\": \"json_object\"} verlangt der "
                             "Anbieter das Wort \"json\" im Prompt oder System-Prompt. "
                             "Nenne dort das gewuenschte JSON-Format."),
                    "endpoint": endpoint,
                },
            )
    return rf


# Nur Shell aus reicht nicht: Gemessen 11.11. zaehlte das Modell dann per
# Code-Modus (JavaScript-Werkzeug `exec`) weiter. Erst alle fuenf aus ergeben
# null Werkzeugaufrufe, und der Grundkontext sinkt von ~13,7k auf ~10,6k Tokens.
# #3165: codex laeuft als alex. Jedes Werkzeug, das Dateien von alex lesen
# oder seine Zugaenge nutzen kann, ist aus (Liste wie GESPERRT im Wrapper
# deploy/apiai/codex-als-alex, der sie im Dienstmodus zusaetzlich erzwingt).
# code_mode_host ist nicht dabei: image_gen braucht den Code-Modus, und der hat
# ohne Shell keinen Dateizugriff (Kanarienprobe 16.11.). Reine Textaufrufe
# schalten ihn trotzdem ab (CODEX_OHNE_WERKZEUGE).
CODEX_GESPERRT = ("shell_tool", "unified_exec", "apps", "plugins",
                  "remote_plugin", "browser_use", "browser_use_external",
                  "browser_use_full_cdp_access", "in_app_browser", "computer_use",
                  "view_image", "hooks", "multi_agent", "skill_mcp_dependency_install")
CODEX_SPERR_ARGS = [x for f in CODEX_GESPERRT for x in ("-c", f"features.{f}=false")]
_TEXT_ZUERST = ("shell_tool", "unified_exec", "code_mode_host", "apps", "plugins")
CODEX_OHNE_WERKZEUGE = [x for f in _TEXT_ZUERST + tuple(g for g in CODEX_GESPERRT if g not in _TEXT_ZUERST)
                        for x in ("-c", f"features.{f}=false")]


# Reiner Textaufruf (CloudV2, 11.11.): eigene Minimal-Instruktion statt des
# codex-Systemprompts und ohne Umgebungs-/Rechte-/Apps-Hinweise. Gemessen:
# Grundkontext 10,6k -> 6,9k Tokens, Ausgabe unveraendert. --ephemeral: keine
# Sitzungsdateien, der Text-Home bleibt klein.
CODEX_TEXT_ANWEISUNG = str(Path(__file__).resolve().parents[1] / "data" / "codex_text_anweisung.md")
CODEX_NUR_TEXT = ["--ephemeral",
                  "-c", f"model_instructions_file={CODEX_TEXT_ANWEISUNG}",
                  "-c", "include_environment_context=false",
                  "-c", "include_permissions_instructions=false",
                  "-c", "include_apps_instructions=false"]


def _codex_werkzeug_args(tools: bool) -> list:
    """tools=False -> codex ohne Shell, Code-Modus, Apps und Plugins, mit
    Minimal-Instruktion und ohne Sitzungsdateien. tools=True -> nur ohne
    Sitzungsdateien (#7521: sonst blieb jeder Auftrag im Haupt-Home liegen)."""
    return ["--ephemeral"] if tools else list(CODEX_OHNE_WERKZEUGE) + list(CODEX_NUR_TEXT)


def _codex_text_home(haupt: str) -> Optional[str]:
    """Eigenes, schlankes CODEX_HOME fuer tools=false (CloudV2, 11.11.).

    Anlass: Im gemeinsamen codex-Verzeichnis (6,2 GB Zustand, 2,4 GB Verlauf)
    legte codex die Sitzung eines Vorlese-Aufrufs erst nach 49 s an; zwei
    gleichzeitig wartende Prozesse wurden in derselben Sekunde frei.

    Die Anmeldung ist ein LINK auf <haupt>/auth.json, keine Kopie: eine
    Kopie erneuert ihr Token getrennt, das Refresh-Token rotiert, und eine
    der beiden Seiten meldet sich dann mit 401. Der Link folgt auch einem
    Kontowechsel im Hauptverzeichnis. Scheitert etwas, None: der Aufruf
    laeuft dann wie bisher im Hauptverzeichnis.

    Als apiai (#2937) kommt der Dienst nicht in /home/alex: Den Link legt root
    beim Cutover einmal an, das Heilen nach einer Token-Erneuerung macht der
    codex-Wrapper als alex. Hier nur der feste Pfad.
    """
    from ai.services import cli_dienst
    if cli_dienst.aktiv():
        return cli_dienst.codex_text_home()
    try:
        ziel = (os.getenv("CODEX_TEXT_HOME") or "").strip() or haupt.rstrip("/") + "-text"
        quelle = os.path.join(haupt, "auth.json")
        if not os.path.exists(quelle):
            return None
        os.makedirs(ziel, mode=0o700, exist_ok=True)
        link = os.path.join(ziel, "auth.json")
        _codex_text_anmeldung_heilen(link, quelle)
        if not os.path.islink(link) or os.readlink(link) != quelle:
            if os.path.lexists(link):
                os.remove(link)
            os.symlink(quelle, link)
        benutzer = (os.getenv("CODEX_RUN_AS_USER") or "").strip()
        if benutzer and os.geteuid() == 0:
            import pwd
            pw = pwd.getpwnam(benutzer)
            if os.stat(ziel).st_uid != pw.pw_uid:
                os.chown(ziel, pw.pw_uid, pw.pw_gid)
            os.lchown(link, pw.pw_uid, pw.pw_gid)
        return ziel
    except Exception as e:  # nie den Aufruf verhindern
        logger.warning("codex Text-Home nicht nutzbar (%s), nehme %s", e, haupt)
        return None


def _codex_text_anmeldung_heilen(link: str, quelle: str) -> None:
    """Hat codex den Link durch eine Datei ersetzt (Token erneuert und per
    Umbenennen geschrieben), gehoert die NEUERE Anmeldung zurueck an die
    Quelle, sonst gilt dort ein verbrauchtes Refresh-Token."""
    if not os.path.lexists(link) or os.path.islink(link):
        return
    echt = os.path.realpath(quelle)
    if os.path.getmtime(link) > os.path.getmtime(echt):
        import shutil
        shutil.copy2(link, echt + ".neu")
        os.replace(echt + ".neu", echt)
        logger.warning("codex Text-Home: erneuerte Anmeldung nach %s zurueckgeschrieben", echt)
    os.remove(link)


_MODELLNAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,79}")


def _modellname_pruefen(name: Optional[str]) -> Optional[str]:
    """#3607: Der Name geht als Argument an eine CLI und darf nie wie eine
    Option aussehen. Bewusst eine Formpruefung und keine feste Liste: Die
    Modelle wechseln, und welche es gibt, weiss die CLI bzw. der Katalog."""
    if name and not (isinstance(name, str) and _MODELLNAME.fullmatch(name)):
        raise HTTPException(status_code=422, detail={"error": "invalid_model_name"})
    return name


_EFFORT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,23}")


def _cli_eingaben_pruefen(prompt: "Prompt", model: Optional[str] = None) -> None:
    """#3607: Alles, was als eigenes Argument an eine CLI geht, vor jeder
    Umleitung pruefen, damit das Ergebnis nicht vom Weg abhaengt."""
    _modellname_pruefen(model or prompt.model)
    effort = prompt.effort
    if effort and not (isinstance(effort, str) and _EFFORT.fullmatch(effort.strip())):
        raise HTTPException(status_code=422, detail={"error": "invalid_effort"})


def _weise_tools_aus_ab(prompt: "Prompt", endpoint: str) -> None:
    """Pfade ohne Schalter: tools=false waere dort still wirkungslos -> 422."""
    if getattr(prompt, "tools", None) is not False:
        return
    raise HTTPException(
        status_code=422,
        detail={
            "error": "tools_switch_unsupported_on_endpoint",
            "endpoint": endpoint,
            "hint": "tools=false gibt es nur auf /ai/chatgpt (und /ai/claude ueber Codex).",
        },
    )


def _weise_response_format_ab(prompt: "Prompt", endpoint: str) -> None:
    """CLI-Pfade koennen keine Ausgabeform erzwingen — 422 statt Stille."""
    if getattr(prompt, "response_format", None) is None:
        return
    raise HTTPException(
        status_code=422,
        detail={
            "error": "response_format_unsupported_on_endpoint",
            "endpoint": endpoint,
            "hint": (
                "Dieser Pfad laeuft ueber ein CLI ohne Schalter fuer "
                "strukturierte Ausgabe. Fuer erzwungenes JSON /ai/deepseek "
                "oder /ai/m3 verwenden (beide abgerechnet), sonst das "
                "Format im System-Prompt verlangen."
            ),
            "structured_endpoints": ["/ai/deepseek", "/ai/m3"],
        },
    )


# ── Kein Claude-Konto frei (Cloud/Alex, 30.10.2026) ────────────────
# Hinter /ai/claude steht ein Abo-Konto, das Login je Host verteilt. Ist
# dessen Wochenlimit erreicht oder die Anmeldung widerrufen, ist das kein
# Fehler des Aufrufs, sondern "kein Konto frei": 503 mit klarer Meldung
# statt 500 mit Anbietertext. Kein Ausweichen auf ein anderes Modell.
_CLAUDE_LIMIT = re.compile(r"hit your (weekly|daily|session|usage)? ?limit|usage limit|limit reached|rate_limit_error", re.I)
_CLAUDE_AUTH = re.compile(r"failed to authenticate|oauth token (revoked|expired|has expired)|please run /login|invalid api key|not logged in", re.I)
_CLAUDE_RESET = re.compile(r"resets? ([^\n]+?)(?:$|\n)", re.I)


def _ki_wege_claude_resets(text: str):
    from ai.services import ki_wege
    return ki_wege.claude_resets_aus(text)


def _claude_konto_pruefen(meldung) -> None:
    text = str(meldung or "")
    grund = "limit" if _CLAUDE_LIMIT.search(text) else "anmeldung" if _CLAUDE_AUTH.search(text) else None
    if not grund:
        return
    if grund == "anmeldung":
        # #4794: Lag ein Token aus `setup-token`, ist es abgelaufen oder widerrufen.
        from ai.services import claude_anmeldung
        claude_anmeldung.token_ungueltig_melden()
        # #8682: ohne diese Buchung blieb /ai/wege auf dem letzten Erfolg stehen.
        from ai.services import ki_wege
        ki_wege.ausgang("claude", "nicht_angemeldet")
    reset = _CLAUDE_RESET.search(text) if grund == "limit" else None
    raise HTTPException(status_code=503, headers={"Retry-After": "1800"}, detail={
        "error": "claude_account_unavailable",
        "grund": grund,
        "message": ("Kein Claude-Konto frei: Das Wochenlimit des Kontos hinter /ai/claude ist erreicht."
                    if grund == "limit" else
                    "Kein Claude-Konto frei: Die Anmeldung hinter /ai/claude ist ungueltig."),
        "resets": reset.group(1).strip() if reset else None,
        # #4783: dieselbe Zeit als ISO-8601, damit die Kette den Weg nur bis dahin sperrt.
        "resets_at": _ki_wege_claude_resets(text) if grund == "limit" else None,
        "fallback": None,
        "upstream": text[:300],
    })


# ── /ai/claude ueber Codex (Alex, 30.10.2026) ───────────────────────
# "Die Dienstlast von api-ai laeuft ueber Codex, die Claude-Konten gehoeren
# den Agenten." CLAUDE_ROUTE=codex reicht /ai/claude serverseitig an den
# Codex-Weg weiter, damit kein Aufrufer einzeln umgebaut werden muss. Die
# Antwort sagt es (routed_to, model, model_requested); wer Claude selbst
# braucht, schickt require_provider="claude" und bekommt 503.
_CLAUDE_ZU_CODEX = {"stark": ("opus", "fable")}


def _codex_modell_fuer(claude_modell: Optional[str]) -> Optional[str]:
    m = (claude_modell or "").lower()
    if any(k in m for k in _CLAUDE_ZU_CODEX["stark"]):
        return os.getenv("CLAUDE_ROUTE_MODEL_STARK", "gpt-6.1-sol")
    # haiku, sonnet und ohne Angabe: Codex-Vorgabe (gpt-6.1-terra, low).
    return None


def _hydrogen_modell_fuer(claude_modell: Optional[str]) -> str:
    """Alex, 21.11. (#3652): Die Dienstlast laeuft ueber Hydrogen (CLAUDE_ROUTE=hydrogen)."""
    m = (claude_modell or "").lower()
    if any(k in m for k in _CLAUDE_ZU_CODEX["stark"]):
        return os.getenv("CLAUDE_ROUTE_HYDROGEN_MODEL_STARK", "gemini-4-hydrogen-high")
    return os.getenv("CLAUDE_ROUTE_HYDROGEN_MODEL", "gemini-4-hydrogen-low")


def _claude_route_503(grund: str, text: str, ziel: str = "codex") -> HTTPException:
    return HTTPException(status_code=503, detail={
        "error": f"claude_routed_to_{ziel}", "grund": grund, "message": text,
        "routed_to": ziel, "fallback": None})


async def _claude_ueber_hydrogen(prompt: "Prompt", angefragt: Optional[str]) -> "AIResponse":
    """Wie der Codex-Weg: gleiche Antwortform, markiert, mit request_id idempotent.
    Der Tagesdeckel schuetzt das gemeinsame Google-Kontingent."""
    from ai.services import ki_wege, narrate_jobs as nj
    if prompt.tools is True:
        raise HTTPException(status_code=403, detail={
            "error": "tools_disabled",
            "hint": "Werkzeuge sind auf api-ai abgeschaltet (#2937). Ohne tools laeuft der Aufruf als reiner Text."})
    ziel = _hydrogen_modell_fuer(angefragt)
    neu = prompt.model_copy(update={"model": None, "require_provider": None, "tools": None, "effort": None,
                                    "request_id": None, "model_fallback": False})
    rid = prompt.request_id
    if rid:
        nutzlast = prompt.model_dump(); nutzlast["model_param"] = angefragt
        replay = nj.vorab(rid, "claude", nutzlast)
        if replay:
            return AIResponse(**{k: v for k, v in replay.items() if k in AIResponse.model_fields})
    try:
        try:
            ki_wege.hydrogen_tag_buchen()
        except HTTPException as e:
            if e.status_code == 429:
                from ai.services import agy_buchung
                agy_buchung.vorab(ziel, "tagesdeckel")     # #5143
            raise
        out = await gemini_endpoint(neu, model=ziel, api_key="placeholder")
        out.routed_to = "agy"
        out.model_requested = angefragt or "claude-default"
        logger.info("claude->hydrogen angefragt=%s ziel=%s", angefragt, ziel)
        if rid:
            nj.abschliessen(rid, out.model_dump())
        return out
    except HTTPException as e:
        if rid:
            nj.nachtrag_fehler(rid, e.status_code, e.detail)
        raise
    except Exception as e:
        if rid:
            nj.nachtrag_fehler(rid, None, type(e).__name__)
        raise


async def _claude_umleiten(prompt: "Prompt", model: Optional[str]):
    route = (os.getenv("CLAUDE_ROUTE") or "").strip().lower()
    if route not in ("codex", "hydrogen"):
        return None
    ziel_weg, ziel_name = ("agy", "Hydrogen") if route == "hydrogen" else ("codex", "Codex")

    def stopp(grund: str, text: str) -> HTTPException:
        return _claude_route_503(grund, text.replace("Codex", ziel_name), ziel_weg)

    if (prompt.require_provider or "").strip().lower() == "claude":
        raise stopp("require_provider",
            "Claude ist fuer api-ai abgeschaltet; die Dienstlast laeuft ueber Codex (Vorgabe Alex, 30.10.). "
            "Ohne require_provider laeuft der Aufruf auf Codex.")
    if prompt.response_format is not None:
        # json_schema gegen Codex noch nicht geprueft: lieber klar ablehnen
        # als still ohne Schema laufen (Cloud, 30.10.).
        raise stopp("response_format",
            "response_format ist auf /ai/claude ueber Codex noch nicht freigegeben.")
    if prompt.persona_variant:
        bundle = await get_persona_bundle("claude", prompt.persona_variant)
        if bundle.get("allowed_tools"):
            raise stopp("persona_mcp",
                f"persona_variant {prompt.persona_variant!r} bringt MCP-Werkzeuge mit; die gibt es nur auf Claude.")
    angefragt = model or prompt.model
    if route == "hydrogen":
        return await _claude_ueber_hydrogen(prompt, angefragt)
    ziel = _codex_modell_fuer(angefragt)
    neu = prompt.model_copy(update={"model": None, "require_provider": None})
    out = await chatgpt_endpoint(neu, model=ziel, api_key="placeholder")
    out.routed_to = "codex"
    out.model_requested = angefragt or "claude-default"
    logger.info("claude->codex angefragt=%s ziel=%s lief=%s", angefragt, ziel, out.model)
    return out


def _claude_konto_vorab() -> None:
    """Login schreibt ohne freies Konto {"agentosNoAccount": true, "reason": ...}
    in die Credentials-Datei (30.10.): dann gar nicht erst die CLI starten."""
    import json as _j
    from ai.services import claude_anmeldung
    if claude_anmeldung.token_lesen():
        return                       # #4794: Token aus setup-token, .credentials.json zaehlt nicht
    pfad = Path(os.getenv("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / ".credentials.json"
    try:
        d = _j.loads(pfad.read_text())
    except PermissionError:
        # #3658: Der Dienst (apiai, #2937) kann die Anmeldung nicht lesen. Dann laeuft
        # die CLI sicher nicht: klar als „kein Konto“ melden statt sie zu starten.
        raise HTTPException(status_code=503, headers={"Retry-After": "600"}, detail={
            "error": "claude_account_unavailable", "grund": "anmeldung_nicht_lesbar",
            "message": "Der Dienst kann die Claude-Anmeldung nicht lesen.",
            "reason": None, "resets": None, "fallback": None})
    except Exception:
        return
    if isinstance(d, dict) and d.get("agentosNoAccount"):
        raise HTTPException(status_code=503, headers={"Retry-After": "600"}, detail={
            "error": "claude_account_unavailable",
            "grund": "kein_konto",
            "message": "Kein Claude-Konto frei: /ai/claude hat derzeit kein Konto zugeteilt.",
            "reason": str(d.get("reason") or "")[:300] or None,
            "resets": None,
            "fallback": None,
        })


@router.post("/claude", response_model=AIResponse)
async def claude_endpoint(
    prompt: Prompt,
    model: Optional[str] = None,
    api_key: str = Depends(get_api_key),
    request: Request = None,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-KEY"),
):
    _marke = _rechte_setzen(request, x_api_key)
    try:
        _lokale_pfade_pruefen(_bildpfade(prompt))
        return await _claude_mit_rechten(prompt, model, api_key)
    finally:
        if _marke is not None:
            _AUFRUF_RECHTE.reset(_marke)


async def _claude_mit_rechten(
    prompt: Prompt,
    model: Optional[str] = None,
    api_key: str = "placeholder",
    direkt: bool = False,
):
    """
    Claude AI endpoint via Claude Code CLI (claude -p)

    Features:
    - Uses logged-in Claude account (no API costs on your bill!)
    - Claude Code in print mode (-p) for non-interactive use
    - JSON output for token tracking
    - Supports --model parameter (sonnet, opus, haiku)
    - System prompt support via --system-prompt
    - Cost tracking at /ai/claude/cost-status

    Note: Claude CLI does NOT support images. For vision tasks, use /ai/gemini/vision instead.
    """
    _cli_eingaben_pruefen(prompt, model)
    # direkt: nur die Kette (#3658), deren letzte Stufe wirklich Claude ist.
    umgeleitet = None if direkt else await _claude_umleiten(prompt, model)
    if umgeleitet is not None:
        return umgeleitet
    _claude_konto_vorab()
    import subprocess
    import asyncio
    import json as json_module
    from ..services.claude_cost_tracker import claude_cost_tracker

    _weise_response_format_ab(prompt, endpoint="claude")
    _weise_tools_aus_ab(prompt, endpoint="claude")
    # #5508: Der Claude-Weg laeuft ohne eingebaute Werkzeuge. Bilder sah Claude bisher nur ueber das Read-Werkzeug;
    # ohne es wuerde es raten. Darum fail-closed, bis Bilder als Inhaltsbloecke kommen (#4580).
    if (prompt.image_paths or (not isinstance(prompt.prompt, str)
                               and (prompt.prompt.image_paths or prompt.prompt.images))):
        raise HTTPException(status_code=422, detail={
            "error": "claude_ohne_bilder",
            "message": "Der Claude-Weg nimmt keine Bilder an (#5508). Fuer Bilder /ai/gemini nehmen.",
        })
    model = model or prompt.model

    try:
        # Extract prompt text
        prompt_text = ""

        if isinstance(prompt.prompt, str):
            prompt_text = prompt.prompt
            image_paths = prompt.image_paths or []
        else:
            prompt_text = prompt.prompt.text
            # Collect image paths from nested or top-level
            image_paths = prompt.prompt.image_paths or prompt.image_paths or []
            if prompt.prompt.images and not image_paths:
                # Legacy base64 images - Claude CLI can't handle these
                logger.warning(
                    f"Claude CLI does not support base64 images - ignoring {len(prompt.prompt.images)} images. "
                    f"Use image_paths with local file paths instead."
                )

        # Append image paths to prompt - Claude CLI will read and analyze them
        if image_paths:
            # image_paths may be local file paths OR https URLs (storage media).
            # Claude CLI reads local files and WebFetches URLs from the prompt,
            # so fold ALL refs in (old os.path.exists filter dropped URLs).
            paths_text = "\n".join(image_paths)
            prompt_text = f"{prompt_text}\n\nAnalysiere folgende Bilder:\n{paths_text}"
            logger.info(f"Added {len(image_paths)} image ref(s) to prompt for Claude CLI")

        logger.info(f"Calling claude -p with prompt length: {len(prompt_text)} chars")

        # Build CLI command with default model sonnet (cost-effective)
        # NOTE: --dangerously-skip-permissions is NOT compatible with
        # root/sudo (the CLI refuses to start). uvicorn here runs as
        # root, so we leave the flag off — in -p (print) mode there are
        # no tool calls anyway, so no permission prompts to bypass.
        _imgs = _download_storage_images(prompt_text)
        prompt_text = _mit_hinweis_unlesbar(prompt_text, _imgs)
        for _u, _p in _imgs:
            prompt_text = prompt_text.replace(_u, _p)
        if _imgs:
            logger.info("claude: localized %d storage image(s) to /tmp" % len(_imgs))
        # #3607: Der Prompt geht ueber stdin. `-p` ist ein Schalter ohne Wert:
        # Als Argument wuerde ein Text mit fuehrendem `-` als CLI-Option gelesen.
        # #7223: keine Sitzungsdatei unter CLAUDE_CONFIG_DIR/projects; der Dienst setzt nie eine Sitzung fort.
        cmd = ["claude", "-p", "--output-format", "json", "--no-session-persistence"]

        # Add model - default to sonnet (günstig), user can override with opus/haiku
        selected_model = model or "sonnet"
        cmd.extend(["--model", selected_model])

        # System prompt + federation persona (opt-in).
        #
        # When a persona is active it becomes the AUTHORITATIVE base system
        # prompt via --system-prompt, and we pass --setting-sources project to
        # suppress loading the user-level CLAUDE.md from CLAUDE_CONFIG_DIR (the
        # ~43KB bot-home federation identity) which would otherwise be loaded as
        # memory and override the small persona — verified: with a plain
        # --append-system-prompt the bot-home identity wins and the model still
        # claims to be AiApi with IACP tools. Credentials live in
        # .credentials.json and load regardless of --setting-sources, so OAuth
        # is unaffected (verified is_error=false). A caller-supplied system
        # prompt then layers ON TOP of the persona base via append.
        bundle = await get_persona_bundle("claude", prompt.persona_variant)
        persona = bundle["rendered"]
        allowed_tools = bundle["allowed_tools"]
        # CLEAN DEFAULT: always suppress the user-level CLAUDE.md from
        # CLAUDE_CONFIG_DIR (the bot-home identity, e.g. AiApi's 43KB federation
        # persona) so a bare endpoint call starts with NO inherited Vorwissen.
        # An ephemeral one-shot call only carries what the caller defines
        # (persona + tools). Credentials in .credentials.json load regardless of
        # --setting-sources (verified is_error=false).
        cmd.extend(["--setting-sources", "project"])
        if persona:
            cmd.append(f"--system-prompt={persona}")
            if prompt.system:
                cmd.append(f"--append-system-prompt={prompt.system}")
            logger.info(
                f"Injected persona api-ai-claude-{prompt.persona_variant} ({len(persona)} chars)"
            )
        elif prompt.system:
            cmd.append(f"--system-prompt={prompt.system}")

        # MCP tool-gating (opt-in, bot-bound). When the virtual bot declares
        # allowed_tools, the call becomes an AGENTIC multi-turn run: we re-add
        # exactly those servers via an explicit --mcp-config (independent of
        # --setting-sources, which would otherwise strip them) and whitelist the
        # tools so no interactive permission prompt is needed. Bumps the timeout
        # since tool round-trips take longer than a single-shot inference.
        claude_cli_timeout = 300
        if allowed_tools and prompt.persona_variant:
            mcp_path = build_mcp_config(
                persona_dir_for("claude", prompt.persona_variant), allowed_tools
            )
            if mcp_path:
                cmd.extend([
                    "--mcp-config", str(mcp_path), "--strict-mcp-config",
                    "--allowedTools", ",".join(allowed_tools),
                ])
                claude_cli_timeout = int(os.getenv("API_AI_CLI_AGENTIC_TIMEOUT", "600"))
                logger.info(
                    f"Tool-gated agentic call: {len(allowed_tools)} allowed_tools, "
                    f"servers from {mcp_path}, timeout={claude_cli_timeout}s"
                )

        # #5508: keine eingebauten Werkzeuge (Read, Glob, Grep … brauchen in -p keine Freigabe und lasen mit cwd=/
        # jede Datei des Dienstnutzers) und keine MCP-Server ausser denen der Persona. Gilt auch im Persona-Weg:
        # --tools betrifft nur die eingebauten Werkzeuge, die MCP-Werkzeuge aus --mcp-config bleiben.
        cmd.extend(["--tools", ""])
        if "--strict-mcp-config" not in cmd:
            cmd.append("--strict-mcp-config")

        # Reasoning depth — claude CLI accepts: low, medium, high, xhigh, max
        if prompt.effort:
            cmd.extend(["--effort", prompt.effort])

        # Call claude -p in subprocess
        def run_claude_cli():
            import os
            import pwd
            import shlex

            # Check if running as root - if so, run claude as a non-root user to enable permission bypass
            cli_user = os.getenv("CLI_USER", "alex")  # Default to alex
            running_as_root = os.getuid() == 0

            # Determine HOME directory
            if running_as_root:
                try:
                    cli_home = pwd.getpwnam(cli_user).pw_dir
                except KeyError:
                    cli_home = f"/home/{cli_user}"
            else:
                cli_home = os.getenv("CLI_HOME") or pwd.getpwuid(os.getuid()).pw_dir

            # Build environment
            env = os.environ.copy()
            env["NO_COLOR"] = "1"
            # Honor HOME + CLAUDE_CONFIG_DIR from the systemd unit if set;
            # only fall back to cli_home when nothing was provided. The
            # canonical credential lookup path is $CLAUDE_CONFIG_DIR/.credentials.json
            # — on arkserver the drop-in points this at a cloud-api bot
            # home so the auto-login + refresh loop manages the OAuth token.
            env.setdefault("HOME", cli_home)

            # IMPORTANT: Remove ANTHROPIC_API_KEY so Claude CLI uses OAuth credentials
            env.pop("ANTHROPIC_API_KEY", None)
            # #4794: Token aus `setup-token` nur fuer diesen Aufruf, nie in der Unit.
            from ai.services import claude_anmeldung
            _tok = claude_anmeldung.token_lesen()
            if _tok:
                env["CLAUDE_CODE_OAUTH_TOKEN"] = _tok
            else:
                env.pop("CLAUDE_CODE_OAUTH_TOKEN", None)

            # Run claude in its own process-group so timeout cleanup
            # can take out helper procs alongside the main CLI. See
            # _run_cli_with_pgid for the orphan-defense rationale.
            result = _run_cli_with_pgid(cmd, env=env, timeout=claude_cli_timeout, cwd="/",
                                        input=prompt_text)
            return result

        # Concurrency cap: bound the number of in-flight claude CLI
        # subprocesses so we don't swap-thrash the host (see module top).
        sem = await _acquire_cli_slot("claude")
        try:
            result = await asyncio.to_thread(run_claude_cli)
        finally:
            sem.release()
            for _u, _p in _imgs:
                try:
                    os.remove(_p)
                except Exception:
                    pass

        # Log the result for debugging
        logger.info(f"Claude CLI returncode: {result.returncode}")
        logger.info(f"Claude CLI stdout length: {len(result.stdout) if result.stdout else 0}")
        if result.stdout:
            logger.info("Claude CLI stdout: %s", _ohne_inhalt.beschreiben(result.stdout))   # #7223
        if result.stderr:
            logger.info("Claude CLI stderr: %s", _ohne_inhalt.beschreiben(result.stderr))

        raw_output = result.stdout.strip() if result.stdout else ""

        # Claude CLI returns errors in JSON stdout with is_error: true
        # So we need to parse JSON FIRST before checking returncode
        if raw_output:
            try:
                cli_response = json_module.loads(raw_output)

                # Check for error in JSON response (Claude returns is_error: true)
                if cli_response.get("is_error"):
                    error_msg = cli_response.get("result", "Unknown error")
                    logger.error("Claude CLI error (from JSON): %s", _ohne_inhalt.beschreiben(error_msg))
                    _claude_konto_pruefen(error_msg)
                    raise HTTPException(status_code=500, detail=f"Claude error: {error_msg}")

            except json_module.JSONDecodeError as e:
                # Not valid JSON - check if it's a plain error
                if result.returncode != 0:
                    error_msg = result.stderr or raw_output or "Unknown error from claude CLI"
                    logger.error("Claude CLI error (non-JSON): %s", _ohne_inhalt.beschreiben(error_msg))
                    _claude_konto_pruefen(error_msg)
                    raise HTTPException(status_code=500, detail=f"Claude CLI error: {error_msg}")

                # Otherwise treat as plain text response (unusual but possible)
                logger.warning("Claude CLI returned non-JSON output: %s", _ohne_inhalt.beschreiben(raw_output))
                return AIResponse(
                    response=raw_output,
                    model="claude-cli",
                    tokens_used=None,
                    finish_reason="stop"
                )
        else:
            # No stdout - check stderr for errors
            if result.returncode != 0:
                error_msg = result.stderr or "Unknown error from claude CLI (empty response)"
                logger.error("Claude CLI error (empty stdout): %s", _ohne_inhalt.beschreiben(error_msg))
                # #3658: dauerhafte Zustaende mit festem Code, damit die Kette sie
                # nicht als kurzen Aussetzer liest.
                if re.search(r"Permission denied|cannot execute|command not found|No such file", error_msg):
                    raise _cli_nicht_installiert("claude", f"Claude CLI nicht ausfuehrbar: {error_msg[:300]}")
                raise _cli_fehler("claude", 500, f"Claude CLI error: {error_msg}")

            raise HTTPException(status_code=500, detail="Claude CLI returned empty response")

        # Track usage
        claude_cost_tracker.track_usage(cli_response)
        _weg_ok("claude")   # #4783: /ai/wege zeigt den Claude-Weg danach als ok

        # Extract response text
        response_text = cli_response.get("result", "")

        # Calculate total tokens
        usage = cli_response.get("usage", {})
        tokens_used = (
            usage.get("input_tokens", 0) +
            usage.get("output_tokens", 0) +
            usage.get("cache_read_input_tokens", 0)
        )

        # Determine model used. When system context is cached (e.g. CLAUDE.md)
        # multiple models can appear in modelUsage — haiku for the cache layer
        # plus the requested model for the actual inference. Pick the one that
        # actually generated output tokens so the response shows the user-facing
        # model, not the cache-tier helper.
        model_usage = cli_response.get("modelUsage", {})
        if model_usage:
            model_name = max(
                model_usage.items(),
                key=lambda kv: kv[1].get("outputTokens", 0)
                              if isinstance(kv[1], dict) else 0
            )[0]
        else:
            model_name = "claude-cli"

        logger.info(
            f"Claude CLI response: {len(response_text)} chars, "
            f"${cli_response.get('total_cost_usd', 0):.4f}, "
            f"{tokens_used} tokens"
        )

        return AIResponse(
            response=response_text,
            model=model_name,
            tokens_used=tokens_used,
            finish_reason="stop"
        )

    except subprocess.TimeoutExpired:
        logger.error("Claude CLI timeout after 300 seconds")
        raise HTTPException(status_code=504, detail="Claude CLI timeout - prompt may be too long")
    except FileNotFoundError:
        logger.error("Claude CLI not found - is 'claude' installed?")
        raise HTTPException(status_code=500, detail="Claude CLI not installed on server")
    except HTTPException:
        raise
    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}"
        logger.error("Claude error: %s\n%s", _ohne_inhalt.ausnahme(e), _ohne_inhalt.stapel(e))   # #7223
        raise HTTPException(status_code=500, detail=error_msg)


@router.get("/claude/cost-status")
async def claude_cost_status(_: str = Depends(require_operator_key)):
    """
    Get current Claude CLI cost tracking status.

    Returns:
    - Current month's usage and costs
    - Token breakdown by model
    - Request statistics

    Note: Costs are informational - Claude CLI uses your subscription.
    """
    from ..services.claude_cost_tracker import claude_cost_tracker
    return claude_cost_tracker.get_status()


_CODEX_KATALOG_TTL_S = 3600.0
# Fehlschlag merken: ohne das lief jeder Aufruf erneut (zweimal je 15 s) in
# den Timeout von `codex debug models` (CloudV2 12.11.: 30 s je Vorlesen).
_CODEX_KATALOG_FEHL_TTL_S = 300.0
_codex_katalog_cache: dict = {"at": 0.0, "katalog": None, "fehl_at": None}
_codex_katalog_lock = __import__("threading").Lock()
_codex_katalog_auffrischung = {"laeuft": False}


def _codex_katalog_parsen(daten: Any) -> Optional[dict]:
    """`codex debug models` (JSON) -> {slug: {"default": str, "levels": [str]}}.

    `codex models` ist KEIN Unterbefehl (bricht mit "stdin is not a
    terminal" ab) — der echte heisst `codex debug models` und steht nur in
    `codex completion bash` (Automation, 02.09.). Rein, damit testbar.
    """
    try:
        modelle = daten if isinstance(daten, list) else (daten or {}).get("models") or []
        out = {}
        for m in modelle:
            slug = (m.get("slug") or "").strip()
            if not slug:
                continue
            levels = [str(l.get("effort")).strip() for l in (m.get("supported_reasoning_levels") or [])
                      if isinstance(l, dict) and l.get("effort")]
            out[slug] = {"default": (m.get("default_reasoning_level") or None), "levels": levels,
                         "visibility": (m.get("visibility") or None)}
        return out or None
    except Exception:
        return None


def _codex_katalog_lesen() -> Optional[dict]:
    """Ein Lauf `codex debug models`. Im schlanken Text-Home (0,1 s), nicht
    im grossen Haupt-Home: dort hing der Aufruf unter Last ueber 15 s
    (12.11. 10:06-10:31 sechsmal TimeoutExpired); das Abo ist dasselbe."""
    try:
        env = os.environ.copy()
        env["NO_COLOR"] = "1"
        haupt = env.get("CODEX_HOME") or os.path.join(
            os.getenv("CLI_HOME") or os.path.expanduser("~"), ".codex")
        text_home = _codex_text_home(haupt)
        if text_home:
            env["CODEX_HOME"] = text_home
        r = subprocess.run(codex_als_benutzer(["codex", "debug", "models"], env), capture_output=True, text=True,
                           timeout=15, env=env)
        import json as _json
        return _codex_katalog_parsen(_json.loads(r.stdout)) if r.returncode == 0 and r.stdout else None
    except Exception as exc:
        logger.warning("codex debug models nicht lesbar: %s: %s", type(exc).__name__, exc)
        return None


def _codex_katalog_auffrischen() -> Optional[dict]:
    import time as _t
    katalog = _codex_katalog_lesen()
    with _codex_katalog_lock:
        if katalog:
            _codex_katalog_cache.update({"at": _t.monotonic(), "katalog": katalog, "fehl_at": None})
        else:
            _codex_katalog_cache["fehl_at"] = _t.monotonic()
        _codex_katalog_auffrischung["laeuft"] = False
    return katalog


def _codex_katalog() -> Optional[dict]:
    """Effort-Katalog je Modell; None wenn nicht lesbar (dann wird NICHT
    geblockt — ein fehlender Katalog darf keinen Aufruf kosten).

    - frisch (< 1 h): aus dem Speicher.
    - abgelaufen, aber vorhanden: alter Stand sofort, Auffrischung im
      Hintergrund — der Aufruf wartet nie auf `codex debug models`.
    - Fehlschlag in den letzten 5 min: None ohne neuen Versuch.
    - kalt (nie gelesen): einmal lesen, hoechstens 15 s.
    """
    import threading as _th
    import time as _t
    now = _t.monotonic()
    with _codex_katalog_lock:
        katalog = _codex_katalog_cache["katalog"]
        if katalog is not None and now - _codex_katalog_cache["at"] < _CODEX_KATALOG_TTL_S:
            return katalog
        fehl_at = _codex_katalog_cache.get("fehl_at")
        kuerzlich_fehl = fehl_at is not None and now - fehl_at < _CODEX_KATALOG_FEHL_TTL_S
        if katalog is not None or kuerzlich_fehl:
            if not kuerzlich_fehl and not _codex_katalog_auffrischung["laeuft"]:
                _codex_katalog_auffrischung["laeuft"] = True
                _th.Thread(target=_codex_katalog_auffrischen, daemon=True,
                           name="codex-katalog").start()
            return katalog
        _codex_katalog_auffrischung["laeuft"] = True
    return _codex_katalog_auffrischen()


def _codex_vorgabe_modell() -> str:
    """Modell fuer Aufrufe ohne Modellangabe. Vorgabe Alex (30.10.2026):
    "Einfache Dinge laufen ueber gpt-6.1-terra" (Vorgabeaufwand low, auf
    arkserver und arkturian in `codex debug models` sichtbar). Vorher
    entschied die config.toml (gpt-5.6-sol, effort high) und die Antwort
    meldete nur "codex-default"."""
    return (os.getenv("CODEX_DEFAULT_MODEL") or "gpt-6.1-terra").strip()


def _codex_modell_pruefen(katalog: Optional[dict], model: Optional[str]) -> tuple:
    """-> (ok, available). Fail-closed gegen STILLE Degradation, dieselbe
    Quelle wie die Effort-Pruefung: ein angefordertes Modell, das
    `codex debug models` nicht mit visibility=list fuehrt, ist ein Fehler
    (422 unsupported_model), kein Lauf auf dem Abo-Standard. Ohne Katalog
    wird nicht geblockt — ein fehlender Katalog darf keinen Aufruf kosten;
    die Laufzeitablehnung faengt den Fall dann ab. Anlass 15.09.2026
    (Automation): ?model=gpt-5.4-mini -> 200 model=codex-default."""
    if not model or not katalog:
        return True, None
    available = sorted(slug for slug, e in katalog.items()
                       if (e.get("visibility") or "list") == "list")
    eintrag = katalog.get(model)
    ok = bool(eintrag) and (eintrag.get("visibility") or "list") == "list"
    return ok, available


def _codex_config_effort(config_path: Optional[str] = None) -> Optional[str]:
    """`model_reasoning_effort` aus codex' config.toml — die Vorgabe, die
    codex OHNE `-c` nimmt. Sie schlaegt das `default_reasoning_level` des
    Modells (gemessen 02.09.: config sagt "high", Katalog "medium" — ohne
    Angabe rechnet codex mit high). Rangfolge: -c > config.toml > Modell."""
    from ai.services import cli_dienst
    _user = (os.getenv("CODEX_RUN_AS_USER") or "").strip()
    if cli_dienst.aktiv() and _user and not config_path:
        # #2937: apiai liest alex' config.toml nicht; der Wrapper gibt nur
        # model und model_reasoning_effort aus.
        _e = cli_dienst.codex_konfig(_user)[1]
        return _e.strip().lower() if _e else None
    try:
        # Dieselbe Aufloesung wie der CLI-Lauf (run_codex_cli): CODEX_HOME,
        # sonst <CLI_HOME oder pw_dir>/.codex — NICHT expanduser("~"), das
        # waere das HOME des Dienstprozesses, nicht das des CLI-Laufs.
        import pwd as _pwd
        cli_home = os.getenv("CLI_HOME") or _pwd.getpwuid(os.getuid()).pw_dir
        path = config_path or os.path.join(
            os.getenv("CODEX_HOME") or os.path.join(cli_home, ".codex"), "config.toml")
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line.startswith("["):
                    break  # nur der Top-Level-Block zaehlt
                m = re.match(r'^model_reasoning_effort\s*=\s*"([^"]+)"', line)
                if m:
                    return m.group(1).strip().lower()
    except Exception:
        return None
    return None


def _codex_effort_pruefen(katalog: Optional[dict], model: Optional[str],
                          effort: Optional[str], config_effort: Optional[str] = None) -> tuple:
    """-> (ok, effort_applied, available).

    Fail-closed gegen STILLE Degradation: `-c model_reasoning_effort=ultra`
    auf gpt-5.6-luna nimmt codex ohne Fehler an, das Modell rechnet dann
    ohne Reasoning (reasoning_output_tokens=0, Antwort falsch), wir
    antworteten 200. Gemessen 02.09. Unbekannte Stufe fuer ein bekanntes
    Modell -> nicht ok. Unbekanntes Modell oder kein Katalog -> ok, ohne
    Behauptung (effort_applied = die angeforderte Stufe oder None).
    """
    e = (effort or "").strip().lower() or None
    eintrag = (katalog or {}).get((model or "").strip()) if katalog and model else None
    if eintrag is None:
        return True, (e or config_effort), None
    levels = eintrag.get("levels") or []
    if e is None:
        return True, (config_effort or eintrag.get("default")), levels
    if levels and e not in levels:
        return False, None, levels
    return True, e, levels


_CODEX_PSEUDO_MODELS = ("codex-default", "default", "auto", "codex")


def _codex_model_or_none(model):
    """Pseudo-Aliasse ("codex-default", "default", "auto", "codex") heissen
    "Abo-Standard, kein --model" — auch wenn sie ueber CODEX_VISION_MODEL
    kommen. Vorher lief die Vision-Vorgabe NACH dem Mapping und setzte das
    None wieder auf ein Modell (Storage, 10.09.: 26 Safety-Checks 400)."""
    if not model:
        return None
    m = str(model).strip()
    return None if m.lower() in _CODEX_PSEUDO_MODELS else m


def _codex_vision_model() -> Optional[str]:
    """Modell fuer Bild-Aufrufe ohne Pin. gpt-5.4-mini ist im Abo seit
    September nicht mehr auswaehlbar ("Model metadata … not found" -> 400 ueber
    den ChatGPT-Pfad); gpt-5.6-luna nimmt Bilder (gemessen 10.09.) und ist
    schnell. CODEX_VISION_MODEL=codex-default heisst: kein --model."""
    return _codex_model_or_none(os.getenv("CODEX_VISION_MODEL", "gpt-5.6-luna"))


_CODEX_MODEL_REJECTED_MARKERS = (
    "not supported when using Codex with a ChatGPT account",
    "does not support model selection",
    "Model metadata for",
)


def _codex_model_rejected(stdout: str) -> bool:
    """Hat codex das --model abgelehnt? Dann ist ein zweiter Lauf OHNE --model
    die richtige Antwort — der Abo-Standard kann alles, was hier gefragt ist —
    statt eines 400, das beim Safety-Gate als "konnte nicht pruefen" =
    oeffentlich ausliefern endet."""
    if not stdout:
        return False
    return any(m in stdout for m in _CODEX_MODEL_REJECTED_MARKERS) and "agent_message" not in stdout


# ── Aufrufer-Rechte (#2936, Befund 57) ─────────────────────────────────
# Die CLI-Pfade sind ohne Schluessel offen (#1755). Was ueber reinen Text
# hinausgeht, haengt deshalb am Aufrufer: lokale Dateipfade nur von Diensten
# auf demselben Host, Werkzeuge und volle Sandbox nur mit Betreiber-Schluessel.
import contextvars as _cv
import hmac as _hmac

_AUFRUF_RECHTE = _cv.ContextVar("aufruf_rechte", default={"lokal": True, "betreiber": False})


def _ist_betreiber(x_api_key) -> bool:
    erwartet = os.environ.get("REALTIME_GRANT_SERVICE_KEY", "")
    return bool(erwartet and isinstance(x_api_key, str) and x_api_key
                and _hmac.compare_digest(x_api_key, erwartet))


def _rechte_setzen(request, x_api_key):
    """Nur bei echten HTTP-Aufrufen setzen. Interne Funktionsaufrufe
    (claude->codex, audio_drama) erben die Rechte des aeusseren Aufrufs."""
    if request is None:
        return None
    return _AUFRUF_RECHTE.set({"lokal": _darf_lokale_pfade(request),
                               "betreiber": _ist_betreiber(x_api_key)})


def _bildpfade(prompt) -> list:
    if isinstance(prompt.prompt, str):
        return list(prompt.image_paths or [])
    return list(prompt.prompt.image_paths or prompt.image_paths or [])


def _lokaler_pfad_erlaubt(q: str, zusatz=()) -> str:
    """Grund als Text, wenn der Pfad nicht erlaubt ist, sonst ''."""
    echt = os.path.realpath(q)
    wurzeln = _lokale_wurzeln() + [os.path.realpath(z) + os.sep for z in zusatz]
    if not any(echt.startswith(w) for w in wurzeln):
        return f"path_outside_allowed_roots: {q}"
    if os.path.splitext(echt)[1].lower() not in _MEDIEN_ENDUNGEN:
        return f"not_a_media_file: {q}"
    if not os.path.isfile(echt):
        return f"file_not_found: {q}"
    return ""


def _lokale_pfade_pruefen(image_paths) -> None:
    """Lokale image_paths: nur vom selben Host, nur Medien unter den Wurzeln."""
    lokal = [p for p in (image_paths or []) if isinstance(p, str)
             and not p.startswith(("http://", "https://"))]
    if not lokal:
        return
    if not _AUFRUF_RECHTE.get().get("lokal"):
        raise HTTPException(status_code=403, detail={
            "error": "local_paths_not_allowed",
            "hint": "Lokale Dateipfade nur von Diensten auf demselben Host; sonst https-Adressen nutzen."})
    for q in lokal:
        grund = _lokaler_pfad_erlaubt(q)
        if grund:
            raise HTTPException(status_code=422, detail={"error": "local_path_rejected", "reason": grund})


_SANDBOX_VOLL = ("voll", "full", "danger-full-access")


def _codex_sandbox_args(sandbox) -> list:
    """Sandbox-Wahl fuer `codex exec` — verifiziert 2026-09-01 als Dienst-User:
    `-s read-only` laeuft im exec-Modus ohne Haengen und ohne Rueckfrage.

    Nur zwei Zustaende, bewusst keine weiteren Modi: entweder das historische
    Vollzugriffs-Verhalten (Default, bestehende Aufrufer unberuehrt) oder
    strikt lesend fuer Aufrufer, die fremden Text verdichten (Derivator).
    Unbekannte Werte fallen auf read-only, nicht auf Vollzugriff — wer das
    Feld anfasst, wollte einschraenken; ein Tippfehler darf die Sandbox
    nicht heimlich oeffnen.
    """
    # Seit #2936 (14.11.2026) ist read-only die Vorgabe. Vollzugriff
    # (Netz, Schreiben, Ausfuehren) nur ausdruecklich und mit
    # Betreiber-Schluessel; gemessen brauchte ihn am 13./14.11. kein Aufruf.
    wert = str(sandbox).strip().lower() if sandbox is not None else ""
    if wert in _SANDBOX_VOLL:
        if not _AUFRUF_RECHTE.get().get("betreiber"):
            raise HTTPException(status_code=403, detail={
                "error": "full_sandbox_requires_operator_key",
                "hint": "sandbox='voll' nur mit dem Betreiber-Schluessel (X-API-KEY)."})
        return ["--dangerously-bypass-approvals-and-sandbox"]
    return ["-s", "read-only"]


@router.post("/chatgpt", response_model=AIResponse)
async def chatgpt_endpoint(
    prompt: Prompt,
    model: Optional[str] = None,
    api_key: str = Depends(get_api_key),
    request: Request = None,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-KEY"),
):
    """Idempotenz-Huelle um den eigentlichen Lauf (siehe _chatgpt_einmal).
    Ohne request_id: unveraendert."""
    _marke = _rechte_setzen(request, x_api_key)
    try:
        return await _chatgpt_mit_rechten(prompt, model, api_key)
    finally:
        if _marke is not None:
            _AUFRUF_RECHTE.reset(_marke)


async def _chatgpt_mit_rechten(prompt, model, api_key):
    _lokale_pfade_pruefen(_bildpfade(prompt))
    # #2937 (Cloud, 15.11.): Werkzeuge ganz aus, auch mit Betreiber-Schluessel.
    # codex laeuft als alex; mit Werkzeugen liest es auch unter read-only jede
    # Datei, die alex lesen kann (~/.ssh, auth.json, Developer-.env). Seit dem
    # Betreiber-Tor (14.11.) hat kein Aufrufer tools=true geschickt.
    if prompt.tools is True:
        raise HTTPException(status_code=403, detail={
            "error": "tools_disabled",
            "hint": "Werkzeuge (Shell, Lesen, Code) sind auf api-ai abgeschaltet (#2937). "
                    "Ohne tools laeuft der Aufruf als reiner Text."})
    from ai.services import narrate_jobs as nj
    rid = prompt.request_id
    if not rid:
        return await _chatgpt_einmal(prompt, model, api_key)
    nutzlast = prompt.model_dump(); nutzlast["model_param"] = model
    replay = nj.vorab(rid, "chatgpt", nutzlast)
    if replay:
        return AIResponse(**{k: v for k, v in replay.items() if k in AIResponse.model_fields})
    try:
        out = await _chatgpt_einmal(prompt, model, api_key)
        nj.abschliessen(rid, out.model_dump())
        return out
    except HTTPException as e:
        nj.nachtrag_fehler(rid, e.status_code, e.detail); raise
    except Exception as e:
        nj.nachtrag_fehler(rid, None, str(e)[:300]); raise


async def _chatgpt_einmal(
    prompt: Prompt,
    model: Optional[str] = None,
    api_key: str = "placeholder",
):
    """
    ChatGPT endpoint via OpenAI Codex CLI

    Features:
    - Uses logged-in ChatGPT account (no API costs on your bill!)
    - Codex CLI in exec mode for non-interactive use
    - JSONL output for response extraction
    - Default model: o4-mini (fast and cost-effective)
    - System prompt support
    - Cost tracking at /ai/chatgpt/cost-status

    Note: Uses your ChatGPT Plus/Pro subscription - no API billing.
    """
    import subprocess
    import asyncio
    import json as json_module
    from ..services.codex_cost_tracker import codex_cost_tracker

    _weise_response_format_ab(prompt, endpoint="chatgpt")
    model = model or prompt.model
    _cli_eingaben_pruefen(prompt, model)

    try:
        # Extract prompt text and image paths
        prompt_text = ""
        image_paths = []

        if isinstance(prompt.prompt, str):
            prompt_text = prompt.prompt
            image_paths = prompt.image_paths or []
        else:
            prompt_text = prompt.prompt.text
            # Collect image paths from nested or top-level
            image_paths = prompt.prompt.image_paths or prompt.image_paths or []
            if prompt.prompt.images and not image_paths:
                logger.warning("Codex CLI does not support base64 images - use image_paths instead")

        # Codex CLI has no --system-prompt, so prepend system prompt to user prompt
        if prompt.system:
            prompt_text = f"{prompt.system}\n\n{prompt_text}"
            logger.info(f"Prepended system prompt ({len(prompt.system)} chars) to user prompt")

        # Federation persona (opt-in). Codex has no system-prompt flag, so we
        # prepend it ahead of any caller system prompt -> persona, system, user.
        persona = (await get_persona_bundle("chatgpt", prompt.persona_variant))["rendered"]
        if persona:
            prompt_text = f"{persona}\n\n{prompt_text}"
            logger.info(f"Injected persona api-ai-chatgpt-{prompt.persona_variant} ({len(persona)} chars)")

        logger.info(f"Calling codex exec with prompt length: {len(prompt_text)} chars")

        # Build CLI command
        # --dangerously-bypass-approvals-and-sandbox is the Codex
        # equivalent of Gemini's --no-sandbox --yolo: full network +
        # filesystem access, no confirmation prompts. Needed for the
        # model to actually fetch URLs in the prompt instead of
        # filename-guessing.
        cmd = (["codex", "exec", "--json", "--skip-git-repo-check"]
               + _codex_sandbox_args(prompt.sandbox)
               + _codex_werkzeug_args(prompt.tools))

        # Only add model if explicitly specified by user
        # (ChatGPT subscription has limited model access, let Codex use its default)
        selected_model = model  # None if not specified
        # `codex-default` is our OWN internal tracking label for "no model
        # specified" (see model_name assignment below) — and it's listed as
        # an id in /ai/models. A caller that echoes it back as ?model=
        # (Storage's VISION_BACKEND=codex path did exactly this) would make us
        # pass `--model codex-default` to the codex CLI, which rejects it with
        # "does not support model selection". Treat these known pseudo-aliases
        # as "use the subscription default" → don't pass --model at all.
        selected_model = _codex_model_or_none(selected_model)
        # Vom Aufrufer angefordert (nicht Servervorgabe): Ablehnung ist dann
        # ein Fehler, kein Rueckfall — ausser er hat model_fallback gesetzt.
        _vom_aufrufer = selected_model is not None
        _model_requested: Optional[str] = None
        _model_fallback = False
        # Katalog einmal je Anfrage und im Thread: `codex debug models` ist
        # ein Subprozess und blockierte sonst die Ereignisschleife (bis 30 s
        # fuer ALLE Anfragen dieses Workers, 12.11.).
        _katalog = await asyncio.to_thread(_codex_katalog)
        if _vom_aufrufer and not prompt.model_fallback:
            _mok, _mavail = _codex_modell_pruefen(_katalog, selected_model)
            if not _mok:
                raise HTTPException(
                    status_code=422,
                    detail={"error": "unsupported_model", "model": selected_model,
                            "available": _mavail, "rejected_by": "catalog",
                            "hint": "Das Abo fuehrt dieses Modell nicht (codex debug models, "
                                    "visibility=list). Nimm eines aus `available`, lass `model` "
                                    "weg fuer den Abo-Standard, oder setz model_fallback=true, "
                                    "wenn dir jedes Modell recht ist."},
                )
        # Vision default: image-bearing calls without Pin nehmen ein schnelles
        # multimodales Modell — seit 10.09. gpt-5.6-luna (gpt-5.4-mini ist im
        # Abo nicht mehr auswaehlbar). Das Mapping laeuft DANACH nochmal, damit
        # CODEX_VISION_MODEL=codex-default wirklich "kein --model" heisst.
        if image_paths and not selected_model:
            selected_model = _codex_vision_model()
        if not selected_model:
            selected_model = _codex_vorgabe_modell()
            if not prompt.effort:
                # Ohne Angabe: low (Alex, 30.10.), nicht die config.toml (high).
                prompt = prompt.model_copy(update={"effort": os.getenv("CODEX_DEFAULT_EFFORT", "low")})
        if selected_model:
            cmd.extend(["--model", selected_model])

        # Reasoning depth via Codex config-override. Key confirmed by
        # Automation against OpenAI docs (May 2026). Supported levels for
        # GPT-5 family (our defaults gpt-5.5/5.4/5.3-codex): minimal, low,
        # medium, high, xhigh. `minimal` is GPT-5-only — older models will
        # reject and the upstream error surfaces verbatim via our 400/502
        # mapping.
        _ok, _effort_applied, _available = _codex_effort_pruefen(
            _katalog, selected_model, prompt.effort, _codex_config_effort())
        if not _ok:
            raise HTTPException(
                status_code=422,
                detail={"error": "unsupported_effort", "model": selected_model,
                        "effort": prompt.effort, "available": _available,
                        "hint": "codex wuerde diese Stufe still verwerfen und ohne "
                                "Reasoning rechnen; nimm eine aus `available`."},
            )
        if prompt.effort:
            cmd.extend(["-c", f"model_reasoning_effort={prompt.effort}"])

        _imgs = _download_storage_images(prompt_text)
        prompt_text = _mit_hinweis_unlesbar(prompt_text, _imgs)
        if _imgs:
            for _u, _p in _imgs:
                prompt_text = prompt_text.replace(_u, "(siehe angehaengtes Bild)")
            image_paths = list(image_paths) + [_p for _u, _p in _imgs]

        # Attach images NATIVELY via `-i` (codex multimodal input) instead of
        # folding paths into the prompt text. The old append-pattern made codex
        # agentically fetch/read each file — ~100s & ~50k tokens per image. Native
        # `-i` is ~3s & ~11k tokens (verified 2026-07-14 with Automation + a
        # gpt-5.4-mini smoke test on oneal: ~30x faster, ~5x fewer tokens, same
        # accuracy). `-i` needs a LOCAL file — storage URLs are localized above;
        # any remaining non-local ref falls back to the prompt-append so nothing
        # is silently dropped.
        _codex_bildkopien = []
        if image_paths:
            try:
                image_paths, _codex_bildkopien = bilder_fuer_codex_benutzer(image_paths)
            except Exception:
                # Vor dem Lauf gescheitert: die heruntergeladenen Bilder
                # nicht liegen lassen, der finally-Zweig unten laeuft nicht.
                for _u, _p in _imgs:
                    try:
                        os.remove(_p)
                    except Exception:
                        pass
                raise
        if image_paths:
            local_imgs, remote_refs = [], []
            for _p in image_paths:
                _ps = str(_p)
                if _ps and not _ps.startswith(("http://", "https://")) and os.path.exists(_ps):
                    local_imgs.append(_ps)
                else:
                    remote_refs.append(_ps)
            for _p in local_imgs:
                cmd.extend(["-i", _p])
            if local_imgs:
                logger.info("codex: attached %d image(s) natively via -i" % len(local_imgs))
            if remote_refs:
                prompt_text = (
                    f"{prompt_text}\n\nBild-Pfade (lokal oder URL):\n"
                    + "\n".join(remote_refs)
                )
                logger.info(
                    "codex: %d non-local image ref(s) folded into prompt (fallback)"
                    % len(remote_refs)
                )

        # Add prompt as argument. `codex exec -i <FILE>...` is VARIADIC — without
        # a terminator it swallows the positional prompt that follows the last
        # `-i <path>`, so codex gets no prompt, waits on stdin, and 500s with
        # "No prompt provided via stdin". Insert `--` to end option parsing so
        # the prompt is always the positional arg. Regression from #104, repro'd
        # + fix-verified on oneal 2026-07-15 (endpoint-order -i-last → stdin-500;
        # `-- <prompt>` → clean).
        if "-i" in cmd:
            cmd.append("--")
        # Prompt ueber stdin (`-`), nicht als argv — siehe _run_cli_with_pgid.
        cmd.append("-")

        # Call codex exec in subprocess
        def run_codex_cli():
            import os
            import pwd
            env = os.environ.copy()
            env["NO_COLOR"] = "1"
            cli_home = os.getenv("CLI_HOME") or pwd.getpwuid(os.getuid()).pw_dir
            env["HOME"] = cli_home

            # Remove OPENAI_API_KEY so Codex CLI uses OAuth credentials
            env.pop("OPENAI_API_KEY", None)
            if not prompt.tools:
                haupt = env.get("CODEX_HOME") or os.path.join(cli_home, ".codex")
                text_home = _codex_text_home(haupt)
                if text_home:
                    env["CODEX_HOME"] = text_home

            # Own-pgid + killpg-on-timeout — see _run_cli_with_pgid docstring
            phasen: dict = {}
            result = _run_cli_with_pgid(cmd, env=env, timeout=300, input=prompt_text, phasen=phasen)
            logger.info("codex Phasen (s ab Start): %s, home=%s",
                        " ".join(f"{k}={v}" for k, v in phasen.items()),
                        os.path.basename(env.get("CODEX_HOME") or "") or "?")
            return result

        sem = await _acquire_cli_slot("codex")
        try:
            result = await asyncio.to_thread(run_codex_cli)
            # Modell abgelehnt (Abo bietet es nicht mehr)? Einmal ohne --model
            # nachsetzen statt 400 — Storage 10.09.: 26 Safety-Checks endeten
            # als "failed" = Quarantaene-Gate laesst durch.
            if selected_model and "--model" in cmd and _codex_model_rejected(result.stdout or ""):
                if _vom_aufrufer and not prompt.model_fallback:
                    # Angefordert und abgelehnt: der Aufrufer bekommt den
                    # Fehler, nicht ein anderes Modell mit 200.
                    _, _mavail = _codex_modell_pruefen(_katalog, selected_model)
                    raise HTTPException(
                        status_code=422,
                        detail={"error": "unsupported_model", "model": selected_model,
                                "available": _mavail, "rejected_by": "codex",
                                "hint": "codex hat das Modell abgelehnt. Nimm eines aus `available`, "
                                        "lass `model` weg fuer den Abo-Standard, oder setz "
                                        "model_fallback=true."},
                    )
                logger.warning(
                    f"codex: model={selected_model!r} abgelehnt — zweiter Lauf ohne --model "
                    f"(Abo-Standard; {'Opt-in' if _vom_aufrufer else 'Servervorgabe'})"
                )
                _model_requested, _model_fallback = selected_model, True
                _i = cmd.index("--model")
                del cmd[_i:_i + 2]
                selected_model = None
                result = await asyncio.to_thread(run_codex_cli)
        finally:
            sem.release()
            for _p in [_p for _u, _p in _imgs] + list(_codex_bildkopien):
                try:
                    os.remove(_p)
                except Exception:
                    pass

        # Log the result for debugging
        logger.info(f"Codex CLI returncode: {result.returncode}")
        logger.info(f"Codex CLI stdout length: {len(result.stdout) if result.stdout else 0}")
        if result.stderr:
            logger.info(f"Codex CLI stderr length: {len(result.stderr)}")

        raw_output = result.stdout.strip() if result.stdout else ""

        if not raw_output:
            if result.returncode != 0:
                error_msg = result.stderr or "Unknown error from codex CLI (empty response)"
                _codex_abgelehnt_pruefen(500, result)      # vor dem Log: stderr steht sonst ganz im Journal
                logger.error("Codex CLI error (empty stdout): %s", _ohne_inhalt.beschreiben(error_msg))
                raise _cli_fehler("codex", 500, f"Codex CLI error: {error_msg}")
            raise HTTPException(status_code=500, detail="Codex CLI returned empty response")

        # Parse JSONL output - each line is a separate JSON object
        # We need to find the agent_message item and usage info
        response_text = ""
        input_tokens = 0
        output_tokens = 0
        reasoning_tokens: Optional[int] = None
        model_name = selected_model or "codex-default"  # Track as codex-default if no model specified
        upstream_error: Optional[str] = None  # captured if Codex emits a turn.failed

        for line in raw_output.split('\n'):
            if not line.strip():
                continue
            try:
                event = json_module.loads(line)

                # Extract agent message
                if event.get("type") == "item.completed":
                    item = event.get("item", {})
                    if item.get("type") == "agent_message":
                        response_text = item.get("text", "")

                # Extract usage info
                if event.get("type") == "turn.completed":
                    usage = event.get("usage", {})
                    input_tokens = usage.get("input_tokens", 0)
                    output_tokens = usage.get("output_tokens", 0)
                    if usage.get("reasoning_output_tokens") is not None:
                        reasoning_tokens = int(usage.get("reasoning_output_tokens") or 0)

                # Capture upstream error so we can return a useful message
                # instead of an opaque 500. Codex emits either a top-level
                # {"type":"error",...} or a {"type":"turn.failed","error":{...}}.
                if event.get("type") in ("error", "turn.failed"):
                    err_payload = event.get("error") if event.get("type") == "turn.failed" else event
                    err_msg = err_payload.get("message") if isinstance(err_payload, dict) else None
                    if err_msg:
                        upstream_error = err_msg

            except json_module.JSONDecodeError:
                continue

        if not response_text:
            # Classify the upstream error so the caller gets an actionable 4xx
            # instead of an opaque 500. The "X model is not supported when using
            # Codex with a ChatGPT account" message is by far the most common —
            # the ChatGPT subscription path locks Codex to its built-in default
            # model and rejects any --model override. Tell the caller exactly
            # that so the frontend can stop sending the model param.
            if upstream_error and "not supported when using Codex with a ChatGPT account" in upstream_error:
                logger.warning(
                    f"Codex rejected model={model_name!r} (ChatGPT subscription "
                    f"does not allow model selection). Suggesting caller drop "
                    f"the model param."
                )
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Codex CLI (ChatGPT subscription) does not support model "
                        f"selection. Requested model={model_name!r} was rejected. "
                        f"Omit the 'model' query parameter to use the subscription "
                        f"default (codex-default)."
                    ),
                )
            if upstream_error:
                _codex_abgelehnt_pruefen(502, result, upstream_error)
                logger.error("Codex upstream error: %s", _ohne_inhalt.beschreiben(upstream_error))
                raise _cli_fehler("codex", 502, f"Codex CLI upstream error: {upstream_error}")
            if result.returncode != 0:
                # #6822: stdout traegt nur thread.started, der Grund steht allein in stderr.
                _codex_abgelehnt_pruefen(500, result)
            logger.error("No agent_message found in Codex output: %s", _ohne_inhalt.beschreiben(raw_output))
            raise HTTPException(status_code=500, detail="No response from Codex CLI")

        # Track usage
        codex_cost_tracker.track_usage({
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "model": model_name
        })

        tokens_used = input_tokens + output_tokens
        _weg_ok("codex")

        logger.info(
            f"Codex CLI response: {len(response_text)} chars, "
            f"{tokens_used} tokens ({input_tokens}in/{output_tokens}out, "
            f"reasoning={reasoning_tokens}, effort={_effort_applied})"
        )

        return AIResponse(
            response=response_text,
            model=model_name,
            tokens_used=tokens_used,
            finish_reason="stop",
            effort_applied=_effort_applied,
            thinking_tokens=reasoning_tokens,
            model_requested=_model_requested,
            model_fallback=_model_fallback,
        )

    except subprocess.TimeoutExpired:
        logger.error("Codex CLI timeout after 300 seconds")
        raise HTTPException(status_code=504, detail="Codex CLI timeout - prompt may be too long")
    except FileNotFoundError:
        logger.error("Codex CLI not found - is 'codex' installed?")
        raise _cli_nicht_installiert("codex", "Codex CLI not installed on server")
    except HTTPException:
        raise
    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}"
        logger.error("Codex error: %s\n%s", _ohne_inhalt.ausnahme(e), _ohne_inhalt.stapel(e))   # #7223
        raise HTTPException(status_code=500, detail=error_msg)


@router.get("/chatgpt/cost-status")
async def chatgpt_cost_status(_: str = Depends(require_operator_key)):
    """
    Get current Codex CLI cost tracking status.

    Returns:
    - Current month's usage and costs
    - Token breakdown by model
    - Request statistics

    Note: Costs are informational - Codex CLI uses your subscription.
    """
    from ..services.codex_cost_tracker import codex_cost_tracker
    return codex_cost_tracker.get_status()


@router.get("/chatgpt/{request_id}", dependencies=[Depends(_ag.betreiber_oder_lokal)])
async def chatgpt_status(request_id: str):
    """Status eines /ai/chatgpt-Auftrags mit request_id. `cost-status`
    ist ein eigener Endpunkt, keine Kennung."""
    from ai.services import narrate_jobs as nj
    d = nj.status_lesen(request_id, "chatgpt", ausgeschlossen=("cost-status",))
    d["stage_semantics"] = {"pre_tts": "vor dem CLI-Aufruf; Neuanlauf kostet nichts",
                            "tts": "CLI-Aufruf lief; Abo-Kontingent kann verbraucht sein -> kein automatischer Neuanlauf"}
    return d


@router.post("/grok", response_model=AIResponse)
async def grok_endpoint(
    prompt: Prompt,
    model: Optional[str] = None,
    api_key: str = Depends(get_api_key),
):
    """
    Grok endpoint — runs the xAI `grok` CLI (0.2.x) headless over Alex'
    xAI subscription (OAuth via `grok login --device-code`, or
    XAI_API_KEY). Same shape as /ai/gemini (agy) and /ai/chatgpt (codex).

    - model: passed through as `-m`; omitted -> CLI default (`grok-build`).
      Pseudo-aliases ("grok-default"/"default"/"auto"/"grok") are treated
      as "no model" so catalog echoes can't break the CLI (lesson from the
      codex-default incident, PR #101).
    - effort: `--reasoning-effort <low|medium|high>` (grok default: high).
    - Vision: NOT supported yet — grok CLI has no `-i` flag; the
      `--prompt-json` content-blocks path is unverified. Image-bearing
      requests are rejected with 400 instead of silently hallucinating
      from a path string (lesson from the gemini-sandbox incident).
    - No dedicated cost tracker yet (subscription path, $0); token usage
      is logged when the CLI reports it.
    """
    import subprocess
    import json as json_module

    _weise_response_format_ab(prompt, endpoint="grok")
    _weise_tools_aus_ab(prompt, endpoint="grok")
    model = model or prompt.model
    _cli_eingaben_pruefen(prompt, model)

    try:
        if isinstance(prompt.prompt, str):
            prompt_text = prompt.prompt
            image_paths = prompt.image_paths or []
        else:
            prompt_text = prompt.prompt.text
            image_paths = prompt.prompt.image_paths or prompt.image_paths or []

        if image_paths or (not isinstance(prompt.prompt, str) and prompt.prompt.images):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "grok_vision_unsupported",
                    "hint": (
                        "/ai/grok does not support images yet: the grok CLI "
                        "has no -i flag and the --prompt-json vision path is "
                        "unverified. Use /ai/chatgpt or /ai/gemini for "
                        "image analysis."
                    ),
                },
            )

        if prompt.system:
            prompt_text = f"{prompt.system}\n\n{prompt_text}"
            logger.info(f"Prepended system prompt ({len(prompt.system)} chars) to user prompt")

        persona = (await get_persona_bundle("grok", prompt.persona_variant))["rendered"]
        if persona:
            prompt_text = f"{persona}\n\n{prompt_text}"
            logger.info(f"Injected persona api-ai-grok-{prompt.persona_variant} ({len(persona)} chars)")

        # #3607: Der Prompt geht ueber --prompt-file (siehe run_grok_cli). Der Wert
        # von `-p` ist optional: Ein Text mit fuehrendem `-` waere eine CLI-Option.
        cmd = ["grok", "--output-format", "json"]

        selected_model = model
        if selected_model and selected_model.strip().lower() in (
            "grok-default", "default", "auto", "grok",
        ):
            selected_model = None
        if selected_model:
            cmd.extend(["-m", selected_model])
        if prompt.effort:
            cmd.extend(["--reasoning-effort", prompt.effort])

        logger.info(f"Calling grok CLI with prompt length: {len(prompt_text)} chars")

        def run_grok_cli():
            import os
            import pwd
            env = os.environ.copy()
            env["NO_COLOR"] = "1"
            cli_home = os.getenv("CLI_HOME") or pwd.getpwuid(os.getuid()).pw_dir
            env["HOME"] = cli_home
            # cwd isolation like the other CLIs: run from a scratch dir under
            # HOME so any context-file discovery (GROK.md etc.) can't pick up
            # host-level Vorwissen from / or the service WorkingDir.
            neutral_cwd = os.path.join(cli_home, ".aiapi-neutral")
            try:
                os.makedirs(neutral_cwd, exist_ok=True)
            except OSError:
                neutral_cwd = "/"
            import tempfile
            ablage = neutral_cwd if os.path.isdir(neutral_cwd) and neutral_cwd != "/" else None
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", prefix="grok-prompt-",
                                              suffix=".txt", dir=ablage) as datei:  # 0600
                datei.write(prompt_text)
                datei.flush()
                return _run_cli_with_pgid(cmd + ["--prompt-file", datei.name], env=env,
                                          timeout=300, cwd=neutral_cwd)

        sem = await _acquire_cli_slot("grok")
        try:
            result = await asyncio.to_thread(run_grok_cli)
        finally:
            sem.release()

        logger.info(f"Grok CLI returncode: {result.returncode}")
        logger.info(f"Grok CLI stdout length: {len(result.stdout) if result.stdout else 0}")
        if result.stderr:
            logger.info("Grok CLI stderr: %s", _ohne_inhalt.beschreiben(result.stderr))

        raw_output = result.stdout.strip() if result.stdout else ""
        if not raw_output:
            error_msg = result.stderr or "Unknown error from grok CLI (empty response)"
            logger.error("Grok CLI error (empty stdout): %s", _ohne_inhalt.beschreiben(error_msg))
            raise HTTPException(status_code=502, detail=f"Grok CLI error: {error_msg}")

        # Output parsing — TOLERANT by design: the success schema could not be
        # verified pre-auth (only the error envelope {"type":"error",
        # "message": ...} is confirmed). Strategy: parse the whole output (or,
        # failing that, the last JSONL line) and pull the first plausible text
        # field; fall back to raw text rather than erroring. Fail LOUD on the
        # confirmed error envelope (502) — no silent empty responses (lesson
        # from the agy/SWFME silent-degradation incident).
        def _first_text(d: dict):
            for k in ("response", "message", "text", "content", "result"):
                v = d.get(k)
                if isinstance(v, str) and v.strip():
                    return v
            return None

        cli_response = None
        try:
            cli_response = json_module.loads(raw_output)
        except json_module.JSONDecodeError:
            for line in reversed(raw_output.splitlines()):
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    obj = json_module.loads(line)
                except json_module.JSONDecodeError:
                    continue
                if isinstance(obj, dict) and (
                    _first_text(obj) or obj.get("type") == "error" or obj.get("usage")
                ):
                    cli_response = obj
                    break

        if not isinstance(cli_response, dict):
            logger.warning("Grok CLI output not parseable as JSON; returning raw text")
            return AIResponse(
                response=raw_output,
                model=selected_model or "grok-cli",
                tokens_used=None,
                finish_reason="stop",
            )

        status = cli_response.get("status") or cli_response.get("type")
        if (status and str(status).lower() in ("error", "failed")) or (
            result.returncode != 0 and not _first_text(cli_response)
        ):
            grok_error = (
                cli_response.get("message") or cli_response.get("error") or raw_output[:300]
            )
            logger.error("grok CLI returned error: %s (returncode=%s)", _ohne_inhalt.beschreiben(str(grok_error)),
                         result.returncode)   # #7223
            raise HTTPException(
                status_code=502,
                detail={
                    "error": "grok_error",
                    "grok_message": grok_error,
                    "hint": (
                        "grok CLI returned an error envelope. Common causes: "
                        "not signed in (run `grok login --device-code` as the "
                        "service user, or set XAI_API_KEY), CLI version "
                        "drift, or upstream xAI outage."
                    ),
                },
            )

        response_text = (_first_text(cli_response) or "").rstrip("\n")
        usage = cli_response.get("usage") or {}
        input_tokens = int(usage.get("input_tokens", 0) or 0)
        output_tokens = int(usage.get("output_tokens", 0) or 0)
        tokens_used = (input_tokens + output_tokens) or None
        model_name = cli_response.get("model") or selected_model or "grok-default"

        logger.info(
            f"Grok CLI response: {len(response_text)} chars, "
            f"{tokens_used} tokens ({input_tokens}in/{output_tokens}out)"
        )
        return AIResponse(
            response=response_text,
            model=model_name,
            tokens_used=tokens_used,
            finish_reason="stop",
        )

    except subprocess.TimeoutExpired:
        logger.error("Grok CLI timeout after 300 seconds")
        raise HTTPException(status_code=504, detail="Grok CLI timeout - prompt may be too long")
    except FileNotFoundError:
        logger.error("grok CLI not found - is 'grok' installed and on PATH?")
        raise HTTPException(status_code=500, detail="Grok CLI not installed on server")
    except HTTPException:
        raise
    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}"
        logger.error("Grok CLI error: %s\n%s", _ohne_inhalt.ausnahme(e), _ohne_inhalt.stapel(e))   # #7223
        raise HTTPException(status_code=500, detail=error_msg)


# ── Effort-Vorgabe fuer agy (Meldung Automation, 2026-08-22) ─────────

_MODELS_JSON_PFAD = Path("/var/lib/api-ai/models.json")
# Letzte Rueckfallebene, falls der Katalog fehlt oder unlesbar ist. EIN
# Wert, keine Tabelle je Modell: Genau so eine Tabelle stand hier frueher,
# driftete und schrieb unsupported Efforts still um (Post #4383). Passt
# der Wert einem Modell nicht, scheitert agy laut und mit der gueltigen
# Liste — das ist der richtige Ausgang, nur eben nicht der stille.
_AGY_EFFORT_NOTFALL = "medium"


def _agy_effort_vorgabe(model: str) -> Optional[str]:
    """Welchen Effort setzen wir ein, wenn der Aufrufer keinen nennt?

    `agy models` fuehrt AUSSCHLIESSLICH suffigierte Slugs
    (`gemini-3.7-flash-high|-medium|-low`); einen blanken Modellnamen
    gibt es dort nicht. Ein Aufruf ohne Effort kann also nie gueltig
    werden — er endet zwangslaeufig in
    `requires --effort (available: ...)`. Gemessen hat das
    conversation-api rund 2.800-mal am Tag getroffen, seit mindestens
    dem 15.08.; weil dieser Dienst keine Rueckfallkette hat (#1185),
    fiel die Anreicherung still aus.

    Der Einwand gegen eine Vorgabe — sie trifft eine Wahl, die der
    Aufrufer nicht getroffen hat — stimmt, wiegt hier aber leichter:
    Die Alternative ist nicht die Wahl des Aufrufers, sondern ein
    sicherer Fehlschlag. Damit die Vorgabe nicht STILL bleibt, wird sie
    protokolliert und in der Antwort ausgewiesen.

    Quelle ist der taegliche Katalog, nicht eine Konstante hier: Die
    Wahrheit ueber Modelle und ihre Efforts steht in `agy models` und
    kommt ueber Automation nach `models.json`. `per_model` wird
    beachtet — `gemini-3.1-pro` kann nur `low`/`high`, eine pauschale
    `medium` waere dort wieder ein sicherer Fehlschlag.

    Rueckgabe: der einzusetzende Effort, oder None — dann reichen wir
    nichts nach und agy meldet sich selbst.
    """
    import json as _json

    from ai.services import cli_katalog as _ck

    meta: dict = {}
    try:
        basis = None
        if _MODELS_JSON_PFAD.exists():
            basis = _json.loads(_MODELS_JSON_PFAD.read_text()).get("providers") or {}
        # Seit #5740 zuerst die CLI-Erhebung (`agy models`) dieses Knotens.
        providers, _ = _ck.zusammenfuehren(basis, _ck.lesen(_MODELS_MAX_AGE_S), config=(None, None))
        meta = (providers.get("gemini") or {}).get("efforts") or {}
    except Exception as exc:
        logger.warning("Effort-Vorgabe: Katalog nicht lesbar (%s)", exc)

    vorgabe = meta.get("default") or _AGY_EFFORT_NOTFALL
    per_model = meta.get("per_model") or {}
    erlaubt = per_model.get(model.strip())
    if model.strip() in per_model and not erlaubt:
        # Modell ohne Stufen (Orchestrator, agy 1.5.9): jede Stufe waere
        # ein sicherer 502 "--effort is not supported".
        return None
    if erlaubt and vorgabe not in erlaubt:
        # Nicht raten, welcher der erlaubten Werte gemeint waere — agy
        # nennt dem Aufrufer die gueltige Liste besser als wir.
        logger.info(
            "Effort-Vorgabe %r gilt nicht fuer %s (erlaubt: %s) — "
            "nichts nachgereicht", vorgabe, model, erlaubt,
        )
        return None
    return vorgabe


# ── agy: nur ueber das Abo, lokale Medien, Carbon fuer Vision (14.11.2026) ──
# Fuer #2867 bekommt api-ai wieder einen GOOGLE_API_KEY. Erbt agy ihn, kann es
# in den bezahlten API-Modus kippen (Mai-Vorfall, 209,56 EUR). Darum werden
# alle Google-Schluessel aus der Umgebung des Kindprozesses entfernt.
_AGY_VERBOTENE_UMGEBUNG = ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GOOGLE_GENAI_API_KEY",
                           "GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_GENAI_USE_VERTEXAI",
                           "GOOGLE_CLOUD_PROJECT")


def _agy_umgebung(quelle) -> dict:
    env = dict(quelle)
    for k in _AGY_VERBOTENE_UMGEBUNG:
        env.pop(k, None)
    return env


_MEDIEN_ENDUNGEN = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".heic",
                    ".mp4", ".mov", ".webm", ".m4v", ".mkv"}


def _lokale_wurzeln() -> list:
    roh = os.getenv("VISION_LOKALE_WURZELN", "/mnt/backup-disk/,/tmp/,/var/tmp/")
    return [os.path.realpath(w.strip()) + os.sep for w in roh.split(",") if w.strip()]


def _darf_lokale_pfade(request) -> bool:
    """Lokale Dateipfade nur von Aufrufern auf demselben Host (Storage-Worker
    ruft 127.0.0.1:8000 direkt). Alles ueber nginx traegt X-Real-IP und kommt
    von aussen — sonst koennte jeder ueber das Modell Dateien von der Platte
    lesen lassen, auch private Storage-Dateien."""
    if request is None:
        return True  # interner Funktionsaufruf
    try:
        host = request.client.host if request.client else ""
    except Exception:
        host = ""
    if request.headers.get("x-real-ip") or request.headers.get("x-forwarded-for"):
        return False
    return host in ("127.0.0.1", "::1", "localhost")


def _lokale_medien_kopieren(pfade, ziel_dir: str):
    """Lokale Medien in den agy-Arbeitsbereich kopieren (agy liest nur unter
    seinem cwd). Rueckgabe [(originalpfad, kopie)]. Wirft ValueError mit Grund."""
    import shutil
    import uuid
    grenze = int(os.getenv("VISION_LOKAL_MAX_MB", "500")) * 1024 * 1024
    wurzeln = _lokale_wurzeln()
    out = []
    try:
        for q in pfade:
            echt = os.path.realpath(q)
            if not any(echt.startswith(w) for w in wurzeln):
                raise ValueError(f"path_outside_allowed_roots: {q}")
            ext = os.path.splitext(echt)[1].lower()
            # #4580: PDF nur hier (agy-Weg); sie wird vor dem Aufruf in Seiten zerlegt.
            if ext not in _MEDIEN_ENDUNGEN and ext != ".pdf":
                raise ValueError(f"not_a_media_file: {q}")
            if not os.path.isfile(echt):
                raise ValueError(f"file_not_found: {q}")
            if os.path.getsize(echt) > grenze:
                raise ValueError(f"file_too_large: {q}")
            ziel = os.path.join(ziel_dir, "ailoc_" + uuid.uuid4().hex[:12] + ext)
            shutil.copyfile(echt, ziel)
            out.append((q, ziel))
    except Exception:
        for _q, z in out:
            try:
                os.remove(z)
            except OSError:
                pass
        raise
    return out


def _agy_benutzer():
    """(user, home) aus AGY_RUN_AS_USER, sonst (None, None)."""
    import pwd
    user = (os.getenv("AGY_RUN_AS_USER") or "").strip()
    if not user:
        return None, None
    try:
        return user, pwd.getpwnam(user).pw_dir
    except KeyError:
        raise HTTPException(status_code=503, detail={"error": "agy_user_missing", "user": user})


def _agy_arbeitsbereich(home: str, user: str) -> str:
    import pwd
    from ai.services import cli_dienst
    if cli_dienst.aktiv():
        # #2937: apiai kommt nicht in das Home des agy-Kontos (0700). Popen
        # startet in arbeit/, der Wrapper wechselt selbst in seinen Ordner.
        return cli_dienst.arbeit()
    pw = pwd.getpwnam(user)
    pfad = os.path.join(home, ".aiapi-neutral")
    for d in (pfad, os.path.join(pfad, ".vision")):
        os.makedirs(d, mode=0o700, exist_ok=True)
        os.chown(d, pw.pw_uid, pw.pw_gid)
        os.chmod(d, 0o700)
    return pfad


def _pdf_in_seiten(imgs):
    """#4580: Jede PDF in imgs [(adresse, pfad)] wird durch ihre Seitenbilder ersetzt
    (gleiche Adresse, mehrere Pfade). Fehler: alle Dateien loeschen, 422/503 mit Code."""
    from ai.services import pdf_seiten
    out = []
    try:
        for u, p in imgs:
            if not pdf_seiten.ist_pdf(p):
                out.append((u, p))
                continue
            seiten = pdf_seiten.zerlegen(p)
            out.extend((u, s) for s in seiten)
            try:
                os.remove(p)
            except OSError:
                pass
    except pdf_seiten.PdfFehler as e:
        for _u, q in list(imgs) + out:
            try:
                os.remove(q)
            except OSError:
                pass
        raise HTTPException(status_code=e.status, detail={"error": e.code, **e.extra})
    return out


def _agy_bilder_uebergeben(imgs, home: str, user: str):
    """Kopiert die lokalisierten Bilder in den Arbeitsbereich des agy-Benutzers
    (0600, ihm gehoerend) und loescht die root-Kopie. Rueckgabe wie imgs."""
    import pwd
    import shutil
    import uuid
    from ai.services import cli_dienst
    dienst = cli_dienst.aktiv()
    pw = pwd.getpwnam(user)
    # #2937: als apiai in den setgid-Eingang (Gruppe apiai-cli), ohne chown.
    ziel_dir = cli_dienst.eingang() if dienst else os.path.join(_agy_arbeitsbereich(home, user), ".vision")
    out = []
    for u, p in imgs:
        ziel = os.path.join(ziel_dir, "ailoc_" + uuid.uuid4().hex[:12] + os.path.splitext(p)[1])
        shutil.copyfile(p, ziel)
        if dienst:
            cli_dienst.gruppenlesbar_ablegen(ziel)
        else:
            os.chown(ziel, pw.pw_uid, pw.pw_gid)
            os.chmod(ziel, 0o600)
        try:
            os.remove(p)
        except OSError:
            pass
        out.append((u, ziel))
    return out


def _agy_als_benutzer(cmd, user: str, home: str, env: dict) -> list:
    """sudo -n -u <user> env HOME=... PATH=... NO_COLOR=1 agy ... - die Umgebung
    wird nicht geerbt, also kommt auch kein Google-Schluessel mit."""
    import shutil
    from ai.services import cli_dienst
    if cli_dienst.aktiv():
        return cli_dienst.agy_befehl(user, cmd)
    pfad = f"{home}/.local/bin:/usr/local/bin:/usr/bin:/bin"
    binaer = shutil.which("agy", path=pfad) or cmd[0]
    return (["sudo", "-n", "-u", user, "-H", "env", f"HOME={home}", f"PATH={pfad}", "NO_COLOR=1", binaer]
            + list(cmd[1:]))


# ── agy-Weiterleitung (30.10.2026) ──────────────────────────────────
# Seit 30.10. 19:20 lehnt Google Antigravity Aufrufe von arkturian mit
# "User location is not supported" ab; dasselbe Konto geht auf arkserver.
# Mit GEMINI_FORWARD_URL reicht ein Host /ai/gemini an einen anderen
# api-ai weiter. Lokale Bildpfade bleiben lokal (der Ziel-Host sieht die
# Datei nicht), eine weitergereichte Anfrage wird nie erneut weitergereicht.
_WEITER_KOPF = "X-Api-Ai-Forwarded"


async def _gemini_weiterreichen(prompt, model, request):
    ziel = (os.getenv("GEMINI_FORWARD_URL") or "").rstrip("/")
    if not ziel or request is None or request.headers.get(_WEITER_KOPF):
        return None
    pfade = list(prompt.image_paths or [])
    if not isinstance(prompt.prompt, str):
        pfade += list(prompt.prompt.image_paths or [])
    if any(not str(p).startswith(("http://", "https://")) for p in pfade):
        return None
    import httpx
    from fastapi.responses import JSONResponse
    kopf = {_WEITER_KOPF: "1"}
    for k in ("authorization", "x-agent-name", "x-request-id"):
        if request.headers.get(k):
            kopf[k] = request.headers[k]
    params = dict(request.query_params)
    if model:
        params["model"] = model
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=10)) as c:
            r = await c.post(f"{ziel}/ai/gemini", params=params, headers=kopf,
                             json=prompt.model_dump(exclude_none=True))
    except Exception as e:
        logger.warning("gemini-Weiterleitung an %s gescheitert (%s) — lokal", ziel, type(e).__name__)
        return None
    try:
        inhalt = r.json()
    except ValueError:
        inhalt = {"detail": r.text[:500]}
    if isinstance(inhalt, dict):
        inhalt.setdefault("forwarded_to", ziel)
    return JSONResponse(inhalt, status_code=r.status_code)


def _agy_nicht_fuer_private_konten() -> None:
    """Projekt 39 N19: agy legt jede Unterhaltung im Klartext in seinem eigenen Ordner ab
    (conversations, brain, log), geloescht erst nach rund 15 min. Fuer ein privates Konto gibt
    es den Weg deshalb nicht, wie die Abschrift (6701/I21). Geprueft vor jedem Schreiben. In
    der Kette gilt der Weg dann als fehlend, sie geht mit dem naechsten weiter (kette.einordnen)."""
    if _aufruf.privat().privat:
        raise HTTPException(status_code=403, detail={
            "error": "privat_weg_nicht_verfuegbar", "weg": "agy",
            "hint": "agy legt den Auftrag auf dem Rechner ab und steht privaten Konten nicht zur Verfuegung."})


@router.post("/gemini", response_model=AIResponse)
async def gemini_endpoint(
    prompt: Prompt,
    model: Optional[str] = None,
    api_key: str = Depends(get_api_key),
    request: Request = None,
):
    """agy-Weg mit Rueckfall (#4990). Einziger Eingang fuer /ai/gemini, /ai/claude ueber
    hydrogen, /ai/verarbeitung und den agy-Schritt der Kette.

    Ist die Modellgruppe (gemini, claude, vorgabe) als erschoepft vermerkt, laeuft gleich das
    Rueckfallmodell aus AGY_RUECKFALL; sonst das angefragte Modell, und erst bei `kontingent`
    der Rueckfall. Die Antwort traegt dann `modell_rueckfall`. Ohne AGY_RUECKFALL: wie vorher."""
    _agy_nicht_fuer_private_konten()
    from ai.services import agy_rueckfall as ar
    angefragt = model or prompt.model
    ziele = ar.ziele(angefragt, prompt.effort)
    vermerkt = None
    if ziele:
        vermerkt = ar.erschoepft_bis(angefragt)
        # Alle PROBE_S versucht genau ein Aufrufer das angefragte Modell (Zweitpruefung N1).
        if vermerkt and not ar.probe_jetzt(angefragt):
            from ai.services import agy_buchung
            agy_buchung.vorab(angefragt, "vermerkt")          # #5143
            return await _gemini_rueckfall(prompt, angefragt, ziele, "kontingent_vermerkt", vermerkt,
                                           api_key, request)
    try:
        out = await _gemini_einmal(prompt, model, api_key, request)
        if vermerkt:
            ar.freigeben(angefragt)
        return out
    except HTTPException as e:
        d = e.detail if isinstance(e.detail, dict) else {}
        ist_kontingent = d.get("error") == "kontingent" and d.get("weg") == "agy"
        if vermerkt and not ist_kontingent:
            # Die Probe ist unsere Entscheidung, nicht die des Aufrufers (Nachpruefung
            # Cloud-worker2): scheitert sie anders, bleibt der Vermerk und der Rueckfall bedient.
            logger.warning("agy modell_rueckfall probe gescheitert: status=%s fehler=%s",
                           e.status_code, d.get("error") or type(e.detail).__name__)
            return await _gemini_rueckfall(prompt, angefragt, ziele, "kontingent_vermerkt", vermerkt,
                                           api_key, request)
        if not ziele or not ist_kontingent:
            raise
        bis = ar.vermerken(angefragt, d.get("resets_at"))
        return await _gemini_rueckfall(prompt, angefragt, ziele, "kontingent", bis, api_key, request)


async def _gemini_rueckfall(prompt: Prompt, angefragt: Optional[str], ziele: List[str], grund: str,
                            bis: Optional[str], api_key, request) -> "AIResponse":
    """Die Rueckfallziele der Reihe nach; erschoepfte Gruppen werden uebersprungen, ebenso
    Gruppen unter ihrer Untergrenze (#5044) und ein gesperrter codex-Weg."""
    from ai.services import agy_rueckfall as ar
    from ai.services import ki_wege
    letzte_bis = [bis] if bis else []
    uebersprungen = []
    for ziel in ziele:
        if ar.ist_codex(ziel):
            gesperrt, c_bis = ki_wege.gesperrt("codex")
            if gesperrt:
                uebersprungen.append({"ziel": ziel, "grund": "kontingent"})
                if c_bis:
                    letzte_bis.append(c_bis)
                continue
            try:
                out = await _rueckfall_codex(prompt, ar.codex_modell(ziel))
            except HTTPException as e:
                d = e.detail if isinstance(e.detail, dict) else {}
                if d.get("error") == "kontingent" or e.status_code == 429:
                    uebersprungen.append({"ziel": ziel, "grund": "kontingent"})
                    if d.get("resets_at"):
                        letzte_bis.append(d["resets_at"])
                    continue
                raise
            nach = f"codex:{getattr(out, 'model', None) or 'vorgabe'}"
        else:
            z_bis = ar.erschoepft_bis(ziel)
            if z_bis:
                from ai.services import agy_buchung
                agy_buchung.vorab(ziel, "vermerkt")           # #5143
                letzte_bis.append(z_bis)
                uebersprungen.append({"ziel": ziel, "grund": "kontingent"})
                continue
            unter = await ar.unter_grenze(ziel)
            if unter:
                from ai.services import agy_buchung
                agy_buchung.vorab(ziel, "untergrenze")        # #5143
                uebersprungen.append({"ziel": ziel, "grund": "untergrenze", **unter})
                logger.warning("agy modell_rueckfall ueberspringt %s: untergrenze gruppe=%s grenze=%s rest=%s",
                               ziel, unter["gruppe"], unter["grenze"], unter["wochenrest"])
                continue
            try:
                out = await _gemini_einmal(prompt, ziel, api_key, request)
            except HTTPException as e:
                d = e.detail if isinstance(e.detail, dict) else {}
                if d.get("error") == "kontingent" and d.get("weg") == "agy":
                    letzte_bis.append(ar.vermerken(ziel, d.get("resets_at")))
                    uebersprungen.append({"ziel": ziel, "grund": "kontingent"})
                    continue
                raise
            nach = ziel
        out.model_requested = angefragt or "agy-vorgabe"
        out.model_fallback = True
        out.modell_rueckfall = {"von": angefragt or "agy-vorgabe", "nach": nach, "grund": grund, "bis": bis}
        if uebersprungen:
            out.modell_rueckfall["uebersprungen"] = uebersprungen
        logger.warning("agy modell_rueckfall von=%s nach=%s grund=%s bis=%s",
                       angefragt or "agy-vorgabe", nach, grund, bis)
        return out
    frueh = min(letzte_bis) if letzte_bis else None
    raise HTTPException(status_code=502, detail={
        "error": "kontingent", "weg": "agy", "resets_at": frueh,
        "hint": "Das angefragte Modell und alle Rueckfallziele sind erschoepft oder unter ihrer Untergrenze.",
        "rueckfall_versucht": ziele, "uebersprungen": uebersprungen})


def _agy_lauf_buchen(lauf: dict, modell: Optional[str], ergebnis: str, usage=None) -> None:
    """#5143: einen gestarteten agy-Lauf genau einmal buchen; vor dem Start nichts (Eingabefehler,
    Slot belegt: kein Google-Aufruf). Tokens, sofern agy sie auch im Fehlerfall meldet."""
    if not lauf.get("gestartet") or lauf.get("gebucht"):
        return
    lauf["gebucht"] = True
    from ai.services import agy_buchung
    u = usage if isinstance(usage, dict) else {}
    try:
        ein = int(u.get("input_tokens") or 0) + int(u.get("thinking_tokens") or 0)
        aus = int(u.get("output_tokens") or 0)
    except (TypeError, ValueError):
        ein = aus = 0
    agy_buchung.lauf(modell or "agy-cli", ergebnis, tokens_ein=ein, tokens_aus=aus)


async def _rueckfall_codex(prompt: Prompt, modell: Optional[str]) -> "AIResponse":
    """#5044: Rueckfall ueber das ChatGPT-Abo, wie der codex-Schritt der Kette (ohne Werkzeuge).
    Ohne Modell die Vorgabe der Instanz; eine feste Nummer veraltet mit dem Katalog (#4852)."""
    p = prompt.model_copy(update={"tools": False, "model": None})
    return await chatgpt_endpoint(p, model=modell, api_key="placeholder", request=None, x_api_key=None)


async def _gemini_einmal(
    prompt: Prompt,
    model: Optional[str] = None,
    api_key: str = "placeholder",
    request: Request = None,
):
    """
    Gemini endpoint — runs the `agy` (Google Antigravity) CLI headless over
    Alex' OAuth subscription. No API key, no per-token billing.

    Text AND vision share this one path: `image_paths` (local files or https
    storage URLs) are folded into the prompt, and the CLI reads/WebFetches the
    images natively. There is no separate paid Gemini Vision API path anymore —
    the old `_gemini_vision_with_paths` (GOOGLE_API_KEY, API-billed) was removed
    on the CLI-only cutover; `/ai/gemini/vision` is now just a base64→storage-URL
    bridge that delegates straight back here.

    History: before the agy migration (2026-06-30) the deprecated `gemini` CLI
    silently ran in API-billing mode whenever GOOGLE_API_KEY leaked in via dotenv
    (2026-05-30 cost incident, 209.56 EUR). That whole failure mode is gone with
    the key-free CLI subscription path.
    """
    import subprocess
    import asyncio
    import os
    import json as json_module
    from ..services.gemini_cli_cost_tracker import gemini_cli_cost_tracker

    _cli_eingaben_pruefen(prompt, model)
    weiter = await _gemini_weiterreichen(prompt, model, request)
    if weiter is not None:
        return weiter
    # #3656: Instanz ohne eigenes agy (P3) -> Text ueber den Kern.
    from ..services import gemini_kern
    if gemini_kern.ziel():
        return AIResponse(**{k: v for k, v in (await gemini_kern.aufrufen(prompt, model, request)).items()
                             if k in AIResponse.model_fields})

    _weise_response_format_ab(prompt, endpoint="gemini")
    _weise_tools_aus_ab(prompt, endpoint="gemini")
    model = model or prompt.model

    # Extract prompt text and image paths
    prompt_text = ""
    image_paths = []

    if isinstance(prompt.prompt, str):
        prompt_text = prompt.prompt
        image_paths = prompt.image_paths or []
    else:
        prompt_text = prompt.prompt.text
        image_paths = prompt.prompt.image_paths or prompt.image_paths or []

    # Images go through the gemini CLI over the OAuth subscription (FREE) — not
    # the paid Gemini Vision API. With --no-sandbox --yolo the CLI reads local
    # file paths AND WebFetches image URLs from the prompt. OAuth subscription
    # is set up on these hosts now, so the old hard-503 is gone.
    # Lokale Pfade (Storage-Worker auf demselben Host) in den agy-Arbeitsbereich
    # kopieren; ausserhalb des cwd liest agy nichts und raet dann (15.06.).
    _lokal = [p for p in image_paths if isinstance(p, str) and not p.startswith(("http://", "https://"))]
    _lokale_kopien = []
    if _lokal:
        if not _darf_lokale_pfade(request):
            raise HTTPException(status_code=403, detail={
                "error": "local_paths_not_allowed",
                "hint": "Lokale Dateipfade nur von Diensten auf demselben Host; sonst https-Adressen nutzen."})
        import pwd as _pwd
        _home = os.getenv("CLI_HOME") or _pwd.getpwuid(os.getuid()).pw_dir
        _vdir = os.path.join(_home, ".aiapi-neutral", ".vision")
        os.makedirs(_vdir, exist_ok=True)
        try:
            _lokale_kopien = _lokale_medien_kopieren(_lokal, _vdir)
        except ValueError as e:
            raise HTTPException(status_code=422, detail={"error": "local_path_rejected", "reason": str(e)})

    if image_paths:
        paths_text = "\n".join(image_paths)
        prompt_text = f"{prompt_text}\n\nAnalysiere folgende Bilder:\n{paths_text}"
        logger.info(f"Folding {len(image_paths)} image ref(s) into gemini CLI prompt (subscription path)")

    # Vision ohne Modellwunsch -> Gemini 4 Carbon (Alex 14.11.2026). Gilt, sobald
    # Bilder als Pfad oder Storage-Adresse im Prompt stehen.
    if not model:
        from ai.clients.storage_abruf import medien_adressen as _ma
        if image_paths or _ma(prompt_text):
            model = os.getenv("GEMINI_VISION_MODEL", "gemini-4-carbon-medium") or None
            if model:
                logger.info("agy: vision ohne Modellwunsch -> %s", model)

    _lauf: dict = {"gestartet": False, "gebucht": False}
    try:
        # Gemini CLI has no --system-prompt, so prepend system prompt to user prompt
        if prompt.system:
            prompt_text = f"{prompt.system}\n\n{prompt_text}"
            logger.info(f"Prepended system prompt ({len(prompt.system)} chars) to user prompt")

        # Federation persona (opt-in). No system-prompt flag -> prepend ahead
        # of any caller system prompt -> persona, system, user.
        persona = (await get_persona_bundle("gemini", prompt.persona_variant))["rendered"]
        if persona:
            prompt_text = f"{persona}\n\n{prompt_text}"
            logger.info(f"Injected persona api-ai-gemini-{prompt.persona_variant} ({len(persona)} chars)")

        logger.info(f"Calling gemini CLI with prompt length: {len(prompt_text)} chars")

        # Build CLI command — agy (Google Antigravity CLI) replaces the
        # deprecated `gemini` CLI as of 2026-06-30. agy's flag set is
        # smaller: a single --dangerously-skip-permissions auto-approves
        # all tool calls (replaces --no-sandbox + --yolo + --skip-trust
        # together). --output-format json is supported and returns a
        # cleaner flat schema than gemini (see usage parsing below).
        # Vor jeder Verzweigung binden: Ein Name, der nur in einem Zweig
        # zugewiesen und spaeter gelesen wird, ist ein NameError im
        # Betrieb und beim Import unsichtbar.
        _effort_nachgereicht: Optional[str] = None
        # #2936: kein --dangerously-skip-permissions mehr. Headless lehnt agy
        # Werkzeuge (Datei lesen, Shell, Web) dann selbst ab statt zu haengen
        # (gemessen 14.11.: denied_actions read_file, 9 s); @Pfad-Bilder gehen
        # weiter. --sandbox schraenkt das Terminal zusaetzlich ein.
        cmd = ["agy", "--output-format", "json", "--sandbox"]
        # agy expects --model as a display-name STRING (e.g. "Gemini 3.5
        # Flash (High)"), not a slug like "gemini-3.5-flash". Frontends
        # send the slug + an `effort` knob; we compose the display name
        # here from a small lookup. Unknown slug → pass model through
        # verbatim so already-display-name callers keep working.
        # SLUG form, matching what `agy models` publishes today
        # (e.g. "gemini-3.6-flash-high" — effort baked into the slug).
        # Verified empirically 2026-07-29 via thinking-token fingerprint,
        # NOT via the model's self-report (which is unreliable — agy claims
        # "I am Gemini 3.6 Flash" regardless of --model):
        #   gemini-3.6-flash-low  -> thinking_tokens=0,   input ~19k
        #   gemini-3.6-flash-high -> thinking_tokens=361, input ~6.8k
        # reproduced twice => the slug + effort suffix DOES take effect.
        # The older display-name form ("Gemini 3.5 Flash (High)") still
        # works and is passed through untouched for back-compat.
        # agy has a NATIVE `--effort` flag and validates the model/effort
        # pair itself, failing loud with the valid set:
        #   --model gemini-3.1-pro --effort medium
        #   -> 'gemini-3.1-pro has no "medium" effort (available: low, high)'
        # So we deliberately keep NO hardcoded per-model effort table here.
        # The previous table silently rewrote an unsupported effort to a
        # default, and — worse — was itself drift-prone: it did not know
        # gemini-3.6-flash and dropped the effort knob for it entirely.
        # Letting agy be the source of truth removes that whole bug class
        # (Post #4383, 2026-07-29). Our existing error envelope surfaces
        # agy's message verbatim as a 502, so callers see the valid values.
        from ai.services.cli_katalog import agy_effort_im_namen
        if model:
            _m = model.strip()
            cmd.extend(["--model", _m])
            # Only pass --effort when the model string does not already
            # carry it (slug suffix like "...-high" or a display name like
            # "Gemini 3.5 Flash (High)"), otherwise agy sees a conflict.
            _preset = agy_effort_im_namen(_m)
            if prompt.effort and not _preset:
                cmd.extend(["--effort", prompt.effort.strip().lower()])
            elif not prompt.effort and not _preset:
                # Kein Effort genannt, keiner im Namen: ohne gueltigen
                # Wert ist dieser Aufruf zwangslaeufig ein 502.
                _vorgabe = _agy_effort_vorgabe(_m)
                if _vorgabe:
                    cmd.extend(["--effort", _vorgabe])
                    _effort_nachgereicht = _vorgabe
                    logger.info(
                        "agy: kein effort im Aufruf — Katalog-Vorgabe %r "
                        "fuer %s eingesetzt", _vorgabe, _m,
                    )
            elif prompt.effort:
                logger.info(
                    f"effort={prompt.effort!r} ignored — model {_m!r} "
                    f"already carries an effort."
                )
        logger.info("agy cmd model-arg: %r", cmd[cmd.index("--model")+1] if "--model" in cmd else None)
        _imgs = _download_storage_images(prompt_text)
        prompt_text = _mit_hinweis_unlesbar(prompt_text, _imgs)
        _imgs = list(_imgs) + list(_lokale_kopien)
        _imgs = _pdf_in_seiten(_imgs)          # #4580: PDF -> Seitenbilder, sonst 422/503
        # agy laeuft als AGY_RUN_AS_USER (#2936): Bilder in dessen Arbeitsbereich.
        _agy_user, _agy_home = _agy_benutzer()
        if _agy_user and _imgs:
            _imgs = _agy_bilder_uebergeben(_imgs, _agy_home, _agy_user)
        _gruppen: dict = {}
        for _u, _p in _imgs:
            _gruppen.setdefault(_u, []).append("@" + _p)
        for _u, _ps in _gruppen.items():
            prompt_text = prompt_text.replace(_u, " ".join(_ps))
        if _imgs:
            logger.info("agy: localized %d storage image(s) -> @path" % len(_imgs))
        # Prompt ueber stdin, nicht als -p-Argument (#2937, Cloud 15.11.): sudo
        # schreibt die volle Befehlszeile ins Journal, mit -p stand dort der
        # Kundentext. agy 1.5.9 geht ohne -p in den Druckmodus, sobald stdin
        # keine TTY ist (gemessen: pong, auch mit @-Bildpfad). `-p -` liest
        # NICHT von stdin, sondern nimmt "-" als Prompt. stdin bekommt der
        # Aufruf unten ueber input=.
        agy_eingabe = prompt_text

        # Call gemini in subprocess
        def run_gemini_cli():
            import os
            import pwd
            env = _agy_umgebung(os.environ)
            env["NO_COLOR"] = "1"
            cli_home = os.getenv("CLI_HOME") or pwd.getpwuid(os.getuid()).pw_dir
            env["HOME"] = cli_home

            # CLEAN DEFAULT (cwd isolation): gemini discovers GEMINI.md by
            # walking the cwd up the directory tree. From the service WorkingDir
            # (/var/www/...) that walk reaches `/` and picks up `/GEMINI.md`
            # (the host Dev-Engineer context) as Vorwissen — verified leak. The
            # walk STOPS at $HOME, so running from a scratch dir UNDER cli_home
            # (with no GEMINI.md) yields no inherited Vorwissen (verified: the
            # "are you the dev engineer" probe flips JA->NEIN). The persona, when
            # set, is prepended to the prompt as before and stays authoritative.
            neutral_cwd = os.path.join(cli_home, ".aiapi-neutral")
            try:
                os.makedirs(neutral_cwd, exist_ok=True)
            except OSError:
                neutral_cwd = "/"
            if _agy_user:
                # Nie als root (#2936): sudo -u <user>, eigene Umgebung ohne
                # jeden Schluessel, Arbeitsbereich im Home des Benutzers.
                neutral_cwd = _agy_arbeitsbereich(_agy_home, _agy_user)
                return _run_cli_with_pgid(_agy_als_benutzer(cmd, _agy_user, _agy_home, env),
                                          env=env, timeout=300, cwd=neutral_cwd, input=agy_eingabe)

            # Hardening 2026-05-30 (GCP cost incident, 209.56 EUR Mai):
            # The previous conditional `if google_key: env["GEMINI_API_KEY"] = google_key`
            # caused the CLI to fall back to Gemini-API-billing-mode instead of
            # OAuth subscription whenever GOOGLE_API_KEY was loaded via dotenv.
            # Removed entirely — gemini-CLI must authenticate via OAuth subscription
            # only. Until a proper /authorize flow is set up per host (Login broker
            # follow-up), the /ai/gemini endpoint returns 503 at the handler entry.

            # Own-pgid + killpg-on-timeout — critical for gemini-cli
            # specifically because it forks helper procs (model router,
            # telemetry) that won't die with a plain proc.kill()
            result = _run_cli_with_pgid(cmd, env=env, timeout=300, cwd=neutral_cwd, input=agy_eingabe)
            return result

        sem = await _acquire_cli_slot("gemini")
        # #5143: Ab hier fragt agy Google; jeder Ausgang wird gebucht, auch ein abgelehnter.
        _lauf["gestartet"] = True
        try:
            result = await asyncio.to_thread(run_gemini_cli)
        finally:
            sem.release()
            for _u, _p in _imgs:
                try:
                    os.remove(_p)
                except Exception:
                    pass

        # Log the result for debugging
        logger.info(f"Gemini CLI returncode: {result.returncode}")
        logger.info(f"Gemini CLI stdout length: {len(result.stdout) if result.stdout else 0}")
        if result.stderr:
            if not gemini_kern.IM_KERN.get():   # #3656: von P3 keine Inhalte ins Journal
                logger.info("Gemini CLI stderr: %s", _ohne_inhalt.beschreiben(result.stderr))

        raw_output = result.stdout.strip() if result.stdout else ""

        if not raw_output:
            if result.returncode != 0:
                error_msg = result.stderr or "Unknown error from gemini CLI (empty response)"
                logger.error("Gemini CLI error (empty stdout): %s", _ohne_inhalt.beschreiben(error_msg))
                if result.returncode in _NICHT_STARTBAR:   # #8538: Installation kaputt, kein Aussetzer bei Google
                    logger.error("agy nicht startbar (returncode=%s)", result.returncode)
                    raise _cli_nicht_installiert("agy", f"Gemini CLI nicht startbar (Code {result.returncode})")
                raise _cli_fehler("agy", 500, f"Gemini CLI error: {error_msg}")
            raise HTTPException(status_code=500, detail="Gemini CLI returned empty response")

        # Parse JSON output — agy schema (flat):
        # {"conversation_id": "...", "status": "SUCCESS",
        #  "response": "...", "duration_seconds": <float>,
        #  "num_turns": <int>,
        #  "usage": {"input_tokens": ..., "output_tokens": ...,
        #            "thinking_tokens": ..., "total_tokens": ...}}
        try:
            cli_response = json_module.loads(raw_output)
        except json_module.JSONDecodeError as e:
            logger.error(f"Failed to parse agy CLI JSON: {e}")
            logger.error("Raw output: %s", _ohne_inhalt.beschreiben(raw_output))
            _agy_lauf_buchen(_lauf, model, "ok")       # #5143: Antwort ging hinaus, ohne Tokens
            # Return raw output as response if JSON parsing fails
            return AIResponse(
                response=raw_output,
                model="agy-cli",
                tokens_used=None,
                finish_reason="stop"
            )

        # Surface agy's own error envelope (SWFME bug 2026-07-01, IACP
        # 097195c3): agy on auth-failure/timeout returns valid JSON with
        # {"status": "ERROR", "error": "authentication failed or timed out",
        #  "response": ""}. Previously the wrapper parsed this cleanly,
        # extracted the empty response, and returned an AIResponse with
        # response="" and tokens_used=0 — a silent degradation that
        # blocked SWFME's automation-api email classifier for hours before
        # anyone noticed. Fail loud instead: raise 502 with the agy error
        # verbatim so the caller sees "agy_error: authentication failed"
        # and can escalate.
        status = cli_response.get("status")
        _lauf["usage"] = cli_response.get("usage")
        if status and status != "SUCCESS":
            agy_error = cli_response.get("error") or ""
            logger.error("agy CLI returned status=%s error: %s (returncode=%s)", _ohne_inhalt.status_wort(status),
                         _ohne_inhalt.beschreiben(str(agy_error)), result.returncode)   # #7223
            # #3645: `alt_error` haelt den bisherigen Code im Text, die cloud-api
            # erkennt daran noch den agy-Fehler.
            _agy_fest = _cli_fehler_agy(agy_error, status)
            if _agy_fest is not None:
                raise _agy_fest
            raise HTTPException(
                status_code=502,
                detail={
                    "error": "agy_error",
                    "agy_status": status,
                    "agy_message": agy_error,
                    "hint": (
                        "agy CLI returned an error envelope. Common causes: "
                        "OAuth token missing/expired at HOME/.gemini/"
                        "antigravity-cli/ (run `agy login` as the service "
                        "user or symlink to a valid token dir), agy binary "
                        "version drift, or upstream Google Antigravity "
                        "service outage."
                    ),
                },
            )

        # Extract response text + strip trailing newline agy appends
        response_text = (cli_response.get("response") or "").rstrip("\n")

        # Extract token info from flat usage block.
        # thinking_tokens are upfront compute (planning) — pack them into
        # input_tokens for the cost-tracker so they're billed at the same
        # rate as prompt tokens. The cost-tracker schema only has
        # input/output buckets, no thinking-specific entry.
        usage = cli_response.get("usage") or {}
        input_tokens = int(usage.get("input_tokens", 0))
        output_tokens = int(usage.get("output_tokens", 0))
        thinking_tokens = int(usage.get("thinking_tokens", 0))
        input_tokens += thinking_tokens
        # agy doesn't echo the model name in the JSON response; fall back
        # to the requested model or a generic identifier.
        model_name = (model or "agy-cli")

        # Track usage (bucht auch die agy-Zeile im Kostenbuch, #5143)
        _lauf["gebucht"] = True
        gemini_cli_cost_tracker.track_usage({
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "model": model_name
        })

        tokens_used = input_tokens + output_tokens
        _weg_ok("agy")

        logger.info(
            f"Gemini CLI response: {len(response_text)} chars, "
            f"{tokens_used} tokens ({input_tokens}in/{output_tokens}out)"
        )

        return AIResponse(
            response=response_text,
            model=model_name,
            tokens_used=tokens_used,
            finish_reason="stop",
            effort_applied=_effort_nachgereicht,
        )

    except subprocess.TimeoutExpired:
        logger.error("Gemini CLI timeout after 300 seconds")
        _agy_lauf_buchen(_lauf, model, "zeitueberschreitung")
        raise HTTPException(status_code=504, detail="Gemini CLI timeout - prompt may be too long")
    except FileNotFoundError:
        logger.error("agy CLI not found - is 'agy' installed and on PATH?")
        raise _cli_nicht_installiert("agy", "Gemini CLI not installed on server")
    except HTTPException as e:
        from ai.services import agy_buchung
        _agy_lauf_buchen(_lauf, model, agy_buchung.ergebnis_aus(e), _lauf.get("usage"))
        raise
    except Exception as e:
        _agy_lauf_buchen(_lauf, model, "fehler")
        error_msg = f"{type(e).__name__}: {str(e)}"
        logger.error("Gemini CLI error: %s\n%s", _ohne_inhalt.ausnahme(e), _ohne_inhalt.stapel(e))   # #7223
        raise HTTPException(status_code=500, detail=error_msg)


@router.get("/gemini/cost-status")
async def gemini_cost_status(_: str = Depends(require_operator_key)):
    """
    Get current Gemini CLI usage tracking status.

    Returns:
    - Current month's usage and estimated costs
    - Token breakdown by model
    - Request statistics

    Note: Costs are informational only - Gemini CLI uses free tier (no actual billing).
    """
    from ..services.gemini_cli_cost_tracker import gemini_cli_cost_tracker
    return gemini_cli_cost_tracker.get_status()


def _vision_aufrufer(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-KEY"),
) -> str:
    """#2936: /ai/gemini/vision lud anonym beliebige Bytes oeffentlich in den
    Storage. Jetzt nur mit Betreiber-Schluessel, geprueftem JWT oder einem
    Dienst-JWT mit ai:vision (#4321, die Middleware hat es geprueft)."""
    if _ist_betreiber(x_api_key):
        return "betreiber"
    dienst = getattr(request.state, "dienst", None)
    if dienst and dienst.get("recht") == "ai:vision":
        return str(dienst.get("sub"))
    from ai.services import bild_verbrauch as bv
    claims = bv._claims_geprueft(authorization)
    name = bv.name_aus_claims(claims) if claims else None
    if name:
        return name
    raise HTTPException(status_code=401, detail={
        "error": "vision_auth_required",
        "hint": "Bearer-JWT der Foederation oder Betreiber-Schluessel; neue Aufrufer nehmen /ai/gemini mit image_paths."})


_VISION_MIME = {"image/png": "png", "image/jpeg": "jpg", "image/jpg": "jpg", "image/webp": "webp", "image/gif": "gif"}


@router.post("/gemini/vision", response_model=AIResponse)
async def gemini_vision_endpoint(
    prompt: Prompt,
    model: Optional[str] = None,
    api_key: str = Depends(get_api_key),
    wer: str = Depends(_vision_aufrufer),
):
    """
    Gemini Vision — thin base64 bridge, NOT a separate backend.

    There is no dedicated vision model here: this endpoint stashes each base64
    image in storage with a short TTL, then delegates to `/ai/gemini`, where the
    `agy` CLI reads the resulting URLs natively over Alex' OAuth subscription.
    So vision routes through agy, key-free, exactly like plain `/ai/gemini`.

    Kept only for back-compat with callers that already send base64
    (storage / review / knowledge). New callers should prefer `/ai/gemini`
    with `image_paths` directly.
    """
    import os
    import base64
    import uuid
    import httpx

    _agy_nicht_fuer_private_konten()            # N19: vor jeder Ablage, auch der Bildkopie
    _cli_eingaben_pruefen(prompt, model)
    model = model or prompt.model

    # Vision runs over the gemini CLI / OAuth subscription (FREE) now — NOT the
    # paid Gemini Vision API. base64 images can't be handed to the CLI directly
    # (it hallucinates on local files outside its workspace), so each image is
    # stashed in storage with a short TTL (auto-purged), and the resulting
    # public URL is passed to /ai/gemini, where the CLI WebFetches + analyses it.
    # Endpoint kept for compatibility (storage/review/knowledge call it w/ base64).
    try:
        prompt_text = ""
        images_b64 = []
        if isinstance(prompt.prompt, str):
            prompt_text = prompt.prompt
        else:
            prompt_text = prompt.prompt.text
            if prompt.prompt.images:
                images_b64 = prompt.prompt.images

        storage_url = os.getenv("STORAGE_API_URL", "https://api-storage.arkturian.com")
        storage_key = storage_api_key()

        image_urls = []
        if images_b64:
            async with httpx.AsyncClient(timeout=30.0) as client:
                for i, img_b64 in enumerate(images_b64):
                    if img_b64.startswith("data:"):
                        header, b64_data = img_b64.split(",", 1)
                        mime_type = header.split(":")[1].split(";")[0].strip().lower()
                    else:
                        b64_data = img_b64
                        mime_type = "image/jpeg"
                    if mime_type not in _VISION_MIME:
                        raise HTTPException(status_code=422, detail={
                            "error": "vision_mime_not_allowed", "got": mime_type,
                            "allowed": sorted(set(_VISION_MIME))})
                    ext = _VISION_MIME[mime_type]
                    img_bytes = base64.b64decode(b64_data)
                    if not (img_bytes.startswith(b"\x89PNG") or img_bytes.startswith(b"\xff\xd8")
                            or img_bytes.startswith(b"GIF8")
                            or (img_bytes[:4] == b"RIFF" and img_bytes[8:12] == b"WEBP")):
                        raise HTTPException(status_code=422, detail={"error": "vision_not_an_image"})
                    resp = await client.post(
                        f"{storage_url}/storage/upload",
                        files={"file": (f"vision_{uuid.uuid4().hex[:8]}_{i}.{ext}", img_bytes, mime_type)},
                        data={"is_public": "true", "analyze": "false", "ai_mode": "none",
                              "ttl_hours": "1", "reuse_existing": "false"},
                        headers={"X-API-KEY": storage_key, **_aufruf.herkunft_kopf()},  # #4132
                    )
                    resp.raise_for_status()
                    sid = resp.json().get("id")
                    if not sid:
                        raise HTTPException(status_code=502, detail=f"vision upload bridge: no id ({resp.text[:160]})")
                    image_urls.append(f"{storage_url}/storage/media/{sid}")
                    logger.info(f"Vision bridge: image {i+1} -> media/{sid} (ttl 1h)")

        if model:
            logger.info(f"Vision: ignoring requested model={model!r}; gemini CLI uses its default")
        delegate = Prompt(prompt=prompt_text, system=prompt.system, image_paths=image_urls or None)
        return await gemini_endpoint(delegate, model=None, api_key=api_key)

    except HTTPException:
        raise
    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}"
        logger.error("Gemini Vision (CLI bridge) error: %s\n%s", _ohne_inhalt.ausnahme(e), _ohne_inhalt.stapel(e))   # #7223
        raise HTTPException(status_code=500, detail=error_msg)


@router.post("/gemini/send-report", dependencies=[Depends(_ag.betreiber)])
async def gemini_send_report():
    """
    Manually trigger a usage report via Telegram.

    Note: Shows CLI usage statistics (no actual costs - free tier).
    """
    from ..services.gemini_cli_cost_tracker import gemini_cli_cost_tracker

    # Get status and send via Telegram
    status = gemini_cli_cost_tracker.get_status()

    import httpx
    import os
    telegram_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    telegram_chat = os.getenv("TELEGRAM_ADMIN_CHAT_ID", "")

    if telegram_token and telegram_chat:
        message = f"""
📊 <b>Gemini CLI Usage Report</b>

<b>Month:</b> {status.get('month', 'N/A')}
<b>Requests:</b> {status.get('request_count', 0):,}
<b>Input Tokens:</b> {status.get('total_input_tokens', 0):,}
<b>Output Tokens:</b> {status.get('total_output_tokens', 0):,}

<b>Estimated Value:</b> ${status.get('total_cost_usd', 0):.4f} (if API)

<i>Note: Gemini CLI uses free tier - no actual costs!</i>
"""
        try:
            url = f"https://api.telegram.org/bot{telegram_token}/sendMessage"
            with httpx.Client(timeout=10.0) as client:
                client.post(url, json={"chat_id": telegram_chat, "text": message.strip(), "parse_mode": "HTML"})
        except Exception:
            pass

    return {"status": "Report sent", "usage": status}


@router.post("/gemini/gcp-budget-webhook")
async def gcp_budget_webhook(request: Request):
    """
    Webhook endpoint for GCP Budget Pub/Sub push notifications.

    Configure in GCP:
    1. Create Push Subscription on gemini-budget-alerts Topic
    2. Endpoint URL: https://api-ai.arkturian.com/ai/gemini/gcp-budget-webhook

    This is a BACKUP alert system with ~24h delay.
    Primary alerting is done via real-time token tracking.

    NOTE: Uses NotificationManager to limit alerts to max 1 per day.
    """
    import base64
    import json
    from ..services.cost_tracker import cost_tracker
    from ..services.notification_manager import notification_manager

    try:
        # #2938: anonym konnte jeder den GCP-Hard-Cap ausloesen. Google
        # schickt bei Push-Abos mit Authentifizierung ein OIDC-JWT. Erst
        # messen, ob es kommt (Protokoll), dann mit GCP_WEBHOOK_AUDIENCE
        # scharf schalten: ohne gueltiges Google-JWT 401.
        _auth = request.headers.get("authorization") or ""
        logger.info("GCP webhook: bearer_present=%s", _auth.lower().startswith("bearer "))
        _aud = os.getenv("GCP_WEBHOOK_AUDIENCE", "").strip()
        if _aud:
            try:
                from google.oauth2 import id_token as _idt
                from google.auth.transport import requests as _greq
                _claims = _idt.verify_oauth2_token(_auth.split(" ", 1)[1], _greq.Request(), audience=_aud)
                _erlaubt = os.getenv("GCP_WEBHOOK_SA_EMAIL", "").strip()
                if _erlaubt and _claims.get("email") != _erlaubt:
                    raise ValueError("falsches Dienstkonto")
            except Exception as _e:
                logger.warning("GCP webhook abgewiesen: %s", type(_e).__name__)
                raise HTTPException(status_code=401, detail={"error": "invalid_pubsub_token"})

        body = await request.json()

        # Decode Pub/Sub message
        message_data = body.get("message", {}).get("data", "")
        if message_data:
            decoded = base64.b64decode(message_data).decode()
            budget_data = json.loads(decoded)

            import html as _html_mod
            budget_name = _html_mod.escape(str(budget_data.get("budgetDisplayName", "Unknown")))
            cost_amount = budget_data.get("costAmount", 0)
            budget_amount = budget_data.get("budgetAmount", 0)
            threshold = budget_data.get("alertThresholdExceeded", 0) * 100

            logger.info(f"GCP Budget webhook received: {threshold:.0f}% threshold for {budget_name}")

            # GCP-side hard-cap (cost-incident hardening 2026-05-30):
            # When Google itself reports 100% threshold reached, persistently
            # block all API-billed /ai/* calls regardless of the local
            # counter view. The flag survives process restarts (lives in
            # the monthly usage file) and is cleared only via the dedicated
            # POST /ai/gemini/cost-status/reset-hard-cap endpoint (or by
            # month rollover when a new usage file is rotated in).
            if threshold >= 100:
                cost_tracker.trip_gcp_hard_cap(
                    reason=(
                        f"GCP webhook reported {threshold:.0f}% of "
                        f"{budget_name}: ${cost_amount:.2f} / ${budget_amount:.2f}"
                    )
                )

            # Check if we can send notification (cooldown: 24h)
            if not notification_manager.can_send("gcp_budget_alert"):
                next_allowed = notification_manager.get_next_allowed("gcp_budget_alert")
                logger.info(
                    f"GCP Budget alert suppressed (cooldown). "
                    f"Next allowed: {next_allowed.isoformat() if next_allowed else 'now'}"
                )
                return {"status": "ok", "notification": "suppressed_cooldown"}

            # Determine emoji and status
            if threshold >= 100:
                emoji = "🚨"
                status = "GCP: BUDGET EXCEEDED"
            elif threshold >= 80:
                emoji = "⚠️"
                status = "GCP: WARNING"
            else:
                emoji = "📊"
                status = "GCP: INFO"

            message = f"""
{emoji} <b>{status}</b>

<b>Budget:</b> {budget_name}
<b>Threshold:</b> {threshold:.0f}%
<b>GCP Cost:</b> ${cost_amount:.2f} / ${budget_amount:.2f}

<i>Note: GCP data has ~24h delay</i>
<i>Real-time status: /ai/gemini/cost-status</i>
"""
            cost_tracker._send_telegram_message(message.strip())
            notification_manager.mark_sent("gcp_budget_alert")
            logger.info(f"GCP Budget webhook: sent alert for {threshold:.0f}% threshold")

        return {"status": "ok", "notification": "sent"}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"GCP Budget webhook error: {e}")
        return {"status": "error", "message": str(e)}


@router.post("/gemini/cost-status/reset-hard-cap")
async def reset_gcp_hard_cap(_: str = Depends(_ag.betreiber)):
    """Manually clear the persistent GCP hard-cap flag.

    Use only after confirming GCP-side budget has reset (month rollover)
    or after intentional acknowledgement that further spending is OK.
    The webhook will re-trip the flag automatically the next time GCP
    reports 100% threshold reached, so this is safe to call without
    risking silent re-opening.
    """
    from ..services.cost_tracker import cost_tracker
    result = cost_tracker.clear_gcp_hard_cap()
    logger.warning(
        f"GCP hard-cap manually reset (was_active={result['was_active']})"
    )
    return result


@router.get("/notifications/status")
async def get_notification_status():
    """
    Get notification manager status.

    Shows cooldown state for all notification types.
    """
    from ..services.notification_manager import notification_manager
    return notification_manager.get_status()


@router.post("/notifications/reset/{notification_type}", dependencies=[Depends(_ag.betreiber)])
async def reset_notification_cooldown(notification_type: str):
    """
    Reset cooldown for a specific notification type.

    Args:
        notification_type: Type to reset (e.g., "gcp_budget_alert")
    """
    from ..services.notification_manager import notification_manager
    notification_manager.reset(notification_type)
    return {"status": "reset", "notification_type": notification_type}


# Frist fuer /var/lib/api-ai/models.json. Automation pusht taeglich 03:00.
# Bis 23.09.2026 galt 25 h: ein einziger verpasster Lauf kippte nach einer
# Stunde in den statischen Fallback (6 statt 36 Modelle, 22.09. 04:00 bis
# 23.09. 03:01). Ein Tag alter Katalog ist naeher an der Wahrheit als der
# Fallback; ab _MODELS_STALE_S wird er als `stale` markiert, erst nach
# _MODELS_MAX_AGE_S faellt er weg. Die codex-Modellpruefung haengt nicht an
# dieser Datei (sie liest `codex debug models`).
_MODELS_STATE_PATH = None
_MODELS_STALE_S = 25 * 3600
_MODELS_MAX_AGE_S = int(float(os.getenv("MODELS_JSON_MAX_AGE_HOURS", "49")) * 3600)


@router.get("/models")
async def list_text_models(
    provider: Optional[str] = None,
    group_by: Optional[str] = None,
):
    """List available text AI models.

    Quellen (#5740): claude/codex/gemini aus der CLI-Erhebung der
    cloud-api dieses Knotens (``cli-models.json``, Pfad per
    ``CLI_MODELS_PATH``); API-Anbieter aus ``ai/data/api_anbieter.json``;
    grok und alles, was die Erhebung nicht kennt, aus
    ``/var/lib/api-ai/models.json`` (Push von Automation). Fehlt beides,
    gilt die feste Rueckfallliste unten.

    Query params:
        provider: filter results to a single provider (claude/codex/gemini).
            Case-insensitive. Models from other providers are dropped.
        group_by: when set to ``provider``, the response gains an extra
            ``by_provider`` field with the shape ``{provider: [model_ids]}``
            for clients that want grouped dropdowns without re-pivoting
            the flat ``models`` array.
    """
    import json as _json
    import time
    from pathlib import Path as _Path

    from ai.services import cli_katalog as _ck

    state_path = _MODELS_STATE_PATH or _Path("/var/lib/api-ai/models.json")
    data: dict = {}
    basis = None
    age = None
    # Seit #5740: die CLI-Erhebung der cloud-api dieses Knotens ersetzt
    # claude/codex/gemini/grok. Seit 13.11. pusht Automation nicht mehr;
    # models.json liefert dann nur noch, was die Erhebung nicht kennt
    # (claude-efforts, min_cli_version, Vorgaben). Mit frischer Erhebung
    # gilt deshalb keine Altersgrenze fuer models.json — sonst fielen diese
    # Felder 49 h nach dem letzten Push still weg. Ohne Erhebung bleibt sie.
    cli = _ck.lesen(_MODELS_MAX_AGE_S)
    if state_path.exists():
        try:
            age = time.time() - state_path.stat().st_mtime
            if age <= _MODELS_MAX_AGE_S or cli is not None:
                data = _json.loads(state_path.read_text())
                basis = data.get("providers", {})
            else:
                logger.warning(f"models.json is {age/3600:.1f}h old (>{_MODELS_MAX_AGE_S//3600}h)")
        except Exception as e:
            logger.warning(f"Failed to read models.json: {e}")
    if basis is not None or cli is not None:
        try:
            providers, quellen = _ck.zusammenfuehren(basis, cli)
            if cli is not None:
                age = time.time() - cli["erhoben_am"]
            models = []
            for prov_name, prov_info in providers.items():
                endpoint = {
                    "claude": "/ai/claude",
                    "codex":  "/ai/chatgpt",
                    "gemini": "/ai/gemini",
                }.get(prov_name, f"/ai/{prov_name}")
                for m in (prov_info.get("available") or []):
                    models.append({
                        "id": m,
                        "provider": prov_name,
                        "endpoint": endpoint,
                        "is_default": (m == prov_info.get("default")),
                        "cli_version": prov_info.get("cli_version"),
                    })
            # Apply ?provider= filter (case-insensitive)
            if provider:
                p = provider.lower().strip()
                models = [m for m in models if m["provider"] == p]
                providers = {k: v for k, v in providers.items() if k == p}

            response = {
                # "cli" = Erhebung aus den installierten CLIs (cloud-api
                # cli-models.json); "automation-curated" = nur der Push
                # von Automation; quellen je Provider in `sources`.
                "source": "cli" if cli is not None else data.get("_source", "discovery"),
                "sources": {k: quellen.get(k) for k in providers},
                "cli_models_path": str(_ck.pfad()) if cli is not None else None,
                "updated_at": data.get("updated_at"),
                "host": data.get("host"),
                "stale_age_seconds": int(age or 0),
                "stale": (age or 0) > _MODELS_STALE_S,
                "max_age_seconds": _MODELS_MAX_AGE_S,
                "models": models,
                "providers_meta": {
                    name: {
                        "default": info.get("default"),
                        "subscription_locked": info.get("subscription_locked", False),
                        "cli_version": info.get("cli_version"),
                        "discovery_method": info.get("discovery_method"),
                        # Reasoning-depth spec: {param_name, available[],
                        # default, supported_via, per_model?, required?}.
                        "efforts": info.get("efforts"),
                    }
                    for name, info in providers.items()
                },
            }
            # Optional grouped view: {provider: [ids]} for clients that
            # want pre-pivoted dropdowns
            if group_by == "provider":
                grouped: dict[str, list[str]] = {}
                for m in models:
                    grouped.setdefault(m["provider"], []).append(m["id"])
                response["by_provider"] = grouped
            return response
        except Exception as e:
            logger.warning(f"Modellkatalog nicht baubar: {e} — using fallback")

    # Fallback: minimal hardcoded list that's known to work today
    fallback_models = [
        {"id": "sonnet", "provider": "claude", "endpoint": "/ai/claude", "is_default": True},
        {"id": "opus",   "provider": "claude", "endpoint": "/ai/claude"},
        {"id": "haiku",  "provider": "claude", "endpoint": "/ai/claude"},
        {"id": "codex-default", "provider": "codex",  "endpoint": "/ai/chatgpt", "is_default": True},
        # agy (Antigravity CLI) exposes Gemini 3.5/3.1 with reasoning-effort
        # tiers; the slugs below are the FE-visible IDs, agy maps them to
        # display-name strings ("Gemini 3.5 Flash (High)") inside the
        # subprocess call. See AGY_BASE_NAMES / AGY_EFFORTS_PER_MODEL in
        # gemini_endpoint().
        {"id": "gemini-3.5-flash", "provider": "gemini", "endpoint": "/ai/gemini", "is_default": True},
        {"id": "gemini-3.1-pro",   "provider": "gemini", "endpoint": "/ai/gemini"},
    ]
    if provider:
        p = provider.lower().strip()
        fallback_models = [m for m in fallback_models if m["provider"] == p]
    response = {"source": "fallback", "models": fallback_models}
    if group_by == "provider":
        grouped: dict[str, list[str]] = {}
        for m in fallback_models:
            grouped.setdefault(m["provider"], []).append(m["id"])
        response["by_provider"] = grouped
    return response



# ──────────────────────────────────────────────────────────────────────
# MiniMax M3 — API-direct text endpoint (PR-6)
#
# Architectural choice rationale (Minimax-bot IACP cee14357, 2026-06-10):
# M3 IS available via claude-CLI with
# ANTHROPIC_BASE_URL=https://api.minimax.io/anthropic + override env vars.
# We deliberately do NOT use that path for /ai/m3 because:
#   1. claude-CLI injects its agent system-prompt + tool definitions
#      (~10-30k tokens) per call → real PAYG money on a text-completion
#      endpoint that shouldn't be agentic.
#   2. CLI cold-start adds seconds of latency per request.
#   3. Caller gets claude-code's agent behaviour, not the raw M3 model.
#
# So /ai/m3 goes direct OpenAI-compat against api.minimax.io/v1, billing
# via the multimodal pay-as-you-go key.

@router.post("/m3", response_model=AIResponse)
async def m3_endpoint(
    prompt: Prompt,
    model: Optional[str] = None,
    api_key: str = Depends(get_api_key),
):
    """MiniMax M3 text endpoint — API-direct via OpenAI /v1/chat/completions.

    Pay-as-you-go billed against the federation-shared 25 EUR/month cap.
    Subscription endpoints (/ai/claude, /ai/chatgpt) remain the right
    choice for cost-free flat-rate text; /ai/m3 is for callers who
    specifically want M3's behaviour and accept PAYG billing.
    """
    import os
    from ..services.minimax_cost_tracker import minimax_cost_tracker

    _check_minimax_billing_gate(
        prompt.confirm_api_billing, endpoint="m3"
    )
    ausgabeform = _pruefe_response_format(prompt, endpoint="m3")
    model = model or prompt.model

    api_key_val = os.getenv("MINIMAX_MULTIMODAL_API_KEY", "")
    if not api_key_val:
        raise provider_missing("minimax")

    if isinstance(prompt.prompt, str):
        user_text = prompt.prompt
    else:
        user_text = prompt.prompt.text

    messages: list = []
    if prompt.system:
        messages.append({"role": "system", "content": prompt.system})
    if prompt.conversation_history:
        messages.extend(prompt.conversation_history)
    messages.append({"role": "user", "content": user_text})

    selected_model = model or "MiniMax-M3"
    logger.info(
        f"Calling MiniMax M3 API: model={selected_model}, "
        f"messages={len(messages)}, max_tokens={prompt.max_tokens}, "
        f"temp={prompt.temperature}"
    )

    try:
        from openai import AsyncOpenAI
    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="openai SDK not installed in api-ai venv",
        )

    client = AsyncOpenAI(
        api_key=api_key_val,
        base_url=os.getenv("MINIMAX_TEXT_BASE_URL", "https://api.minimax.io/v1"),
    )

    aufruf: Dict[str, Any] = {
        "model": selected_model,
        "messages": messages,
        "max_tokens": prompt.max_tokens or 1000,
        "temperature": prompt.temperature if prompt.temperature is not None else 0.7,
    }
    if ausgabeform:
        aufruf["response_format"] = ausgabeform

    try:
        resp = await client.chat.completions.create(**aufruf)
    except Exception as e:
        logger.error(f"MiniMax M3 upstream error: {e}")
        raise HTTPException(
            status_code=502,
            detail={"error": "minimax_m3_upstream_error", "exc": str(e)[:300]},
        )

    if not resp.choices:
        raise HTTPException(
            status_code=502,
            detail={"error": "minimax_m3_no_choices"},
        )
    text = resp.choices[0].message.content or ""
    usage = resp.usage
    in_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
    out_tok = getattr(usage, "completion_tokens", 0) if usage else 0

    if in_tok or out_tok:
        minimax_cost_tracker.track_text(
            model="minimax-m3",
            input_tokens=in_tok,
            output_tokens=out_tok,
        )

    return AIResponse(
        response=text,
        message=text,
        model=selected_model,
        tokens_used=in_tok + out_tok if (in_tok or out_tok) else None,
        finish_reason=getattr(resp.choices[0], "finish_reason", None),
    )


# ──────────────────────────────────────────────────────────────────────
# DeepSeek V4 — API-direct text endpoint (Minimax IACP 315228fe, 2026-06-14)
#
# DeepSeek's OpenAI-compatible endpoint at api.deepseek.com/v1 mirrors
# our /ai/m3 architecture exactly: OpenAI SDK with base_url override +
# bearer auth via DEEPSEEK_API_KEY + PAYG billing tracked through
# deepseek_cost_tracker (25 EUR/month default cap).
#
# Two models:
#   deepseek-v4-flash — cheaper, ~$0.07/M in + $0.27/M out
#   deepseek-v4-pro   — capable, ~$0.27/M in + $1.10/M out
#
# Both surface a Chain-of-Thought reasoning block in usage.reasoning_tokens
# similar to MiniMax M3's <think>...</think>. Callers wanting deterministic
# JSON output should account for the reasoning-token budget when setting
# max_tokens (raise to 1000+ for non-trivial structured outputs).

def _openai_rumpf_pruefen(prompt: "Prompt") -> str:
    """Was dieser Weg nicht kann, wird abgewiesen statt still verschluckt."""
    if prompt.tools is True:
        raise HTTPException(status_code=403, detail={"error": "tools_disabled"})
    if prompt.response_format is not None:
        raise HTTPException(status_code=422, detail={"error": "response_format_unsupported_on_endpoint",
                                                     "endpoint": "openai"})
    if prompt.conversation_history:
        raise HTTPException(status_code=422, detail={"error": "conversation_history_unsupported_on_endpoint",
                                                     "endpoint": "openai"})
    if prompt.persona_variant:
        raise HTTPException(status_code=422, detail={"error": "persona_unsupported_on_endpoint",
                                                     "endpoint": "openai"})
    if prompt.model_fallback:
        raise HTTPException(status_code=422, detail={"error": "model_fallback_unsupported_on_endpoint",
                                                     "endpoint": "openai"})
    if isinstance(prompt.prompt, str):
        text, bilder = prompt.prompt, bool(prompt.image_paths)
    else:
        text = prompt.prompt.text
        bilder = bool(prompt.image_paths or prompt.prompt.image_paths or prompt.prompt.images)
    if bilder:
        raise HTTPException(status_code=422, detail={"error": "images_unsupported_on_endpoint",
                                                     "endpoint": "openai"})
    return text or ""


async def _openai_einmal(prompt: "Prompt", model: Optional[str]) -> AIResponse:
    from ai.services import openai_text as ot
    text = _openai_rumpf_pruefen(prompt)
    r = await ot.aufrufen(text, prompt.system, model or prompt.model, prompt.effort, prompt.max_tokens)
    return AIResponse(response=r["text"], model=r["model"], tokens_used=r["tokens"],
                      finish_reason=r["finish_reason"], thinking_tokens=r["thinking"],
                      effort_applied=None if prompt.effort else r["effort"])


@router.post("/openai", response_model=AIResponse, dependencies=[Depends(_ag.betreiber_oder_instanz)])
async def openai_text_endpoint(
    prompt: Prompt,
    model: Optional[str] = None,
    api_key: str = Depends(get_api_key),
):
    """Text ueber den OpenAI-Platform-Schluessel DIESER Instanz (#3640).

    Fuer Instanzen ohne agy und codex. Eigene Tagesgrenze, ohne sie 503.
    Mit request_id idempotent wie /ai/chatgpt."""
    from ai.services import narrate_jobs as nj, openai_text as ot
    # Vor der Kennung: Ein Fehler hier kostet nichts und darf sie nicht verbrauchen.
    _openai_rumpf_pruefen(prompt)
    ot.freigabe()
    rid = prompt.request_id
    if not rid:
        return await _openai_einmal(prompt, model)
    nutzlast = prompt.model_dump(); nutzlast["model_param"] = model
    replay = nj.vorab(rid, "openai", nutzlast)
    if replay:
        return AIResponse(**{k: v for k, v in replay.items() if k in AIResponse.model_fields})
    try:
        out = await _openai_einmal(prompt, model)
        nj.abschliessen(rid, out.model_dump())
        return out
    except HTTPException as e:
        nj.nachtrag_fehler(rid, e.status_code, e.detail); raise
    except Exception as e:
        nj.nachtrag_fehler(rid, None, type(e).__name__); raise


@router.get("/openai/cost-status", dependencies=[Depends(_ag.betreiber_oder_instanz)])
async def openai_text_cost_status():
    """Tagesstand des Schluesselwegs. Muss vor /openai/{request_id} stehen."""
    from ai.services import openai_text as ot
    return ot.stand()


@router.get("/openai/{request_id}", dependencies=[Depends(_ag.betreiber_oder_instanz)])
async def openai_text_status(request_id: str):
    from ai.services import narrate_jobs as nj
    return nj.status_lesen(request_id, "openai", ausgeschlossen=("cost-status",))


# --- SubQ (Subquadratic), bezahlt, eigener Monatsdeckel (#5982, Alex 10.12.2026) ---

_SUBQ_NICHT = (("tools", "tools_unsupported_on_endpoint"), ("persona_variant", "persona_unsupported_on_endpoint"),
               ("model_fallback", "model_fallback_unsupported_on_endpoint"),
               ("request_id", "request_id_unsupported_on_endpoint"),
               ("require_provider", "require_provider_unsupported_on_endpoint"),
               ("sandbox", "sandbox_unsupported_on_endpoint"))


def _subq_nachrichten(prompt: "Prompt") -> list:
    """Was der Weg nicht kann, wird abgewiesen statt still verschluckt."""
    for feld, fehler in _SUBQ_NICHT:
        if getattr(prompt, feld, None):
            raise HTTPException(status_code=422, detail={"error": fehler, "endpoint": "subq"})
    if "temperature" in prompt.model_fields_set and prompt.temperature not in (None, 1, 1.0):
        raise HTTPException(status_code=422, detail={"error": "temperature_fixed", "endpoint": "subq",
                                                     "hint": "SubQ Savant laeuft nur mit temperature 1."})
    if isinstance(prompt.prompt, str):
        text, bilder = prompt.prompt, bool(prompt.image_paths)
    else:
        text = prompt.prompt.text
        bilder = bool(prompt.image_paths or prompt.prompt.image_paths or prompt.prompt.images)
    if bilder:
        raise HTTPException(status_code=422, detail={"error": "images_unsupported_on_endpoint", "endpoint": "subq"})
    nachrichten: list = []
    if prompt.system:
        nachrichten.append({"role": "system", "content": prompt.system})
    for eintrag in (prompt.conversation_history or []):
        if eintrag.get("role") not in ("user", "assistant") or not isinstance(eintrag.get("content"), str):
            raise HTTPException(status_code=422, detail={"error": "invalid_conversation_history",
                                                         "hint": "role user|assistant, content als Text"})
        nachrichten.append({"role": eintrag["role"], "content": eintrag["content"]})
    nachrichten.append({"role": "user", "content": text or ""})
    return nachrichten


@router.post("/subq", response_model=AIResponse)
async def subq_endpoint(prompt: Prompt, model: Optional[str] = None,
                        authorization: Optional[str] = Header(default=None),
                        x_api_key: Optional[str] = Header(default=None, alias="X-API-KEY")):
    """SubQ Savant (Subquadratic) ueber Chat Completions, bezahlt.

    `confirm_api_billing: true` ist Pflicht. Eigener Monatsdeckel
    (SUBQ_MONTHLY_BUDGET_EUR, Vorgabe 10 EUR), nicht in KI_KETTE.
    `effort`: low | high (Vorgabe von SubQ) | max."""
    from ai.services import subq_text as sq
    from ai.routes.subq_routes import RECHT, anmeldung
    # Cloud-Security 8b068356: am Kern ohne API_ACCESS_KEY prueft die Route selbst.
    name, code = anmeldung(authorization, x_api_key)
    if not name:
        if code in ("permission_missing", "agent_jwt_required"):
            raise HTTPException(status_code=403, detail={"error": code, "endpoint": "subq", "required": RECHT})
        raise HTTPException(status_code=401, detail={
            "error": "anmeldung_noetig", "endpoint": "subq",
            "hint": "Agenten-JWT (Bearer) oder X-API-KEY des Betreibers bzw. der Instanz mitschicken."})
    if not prompt.confirm_api_billing:
        raise HTTPException(status_code=403, detail={
            "error": "api_billing_confirmation_required", "endpoint": "subq", "provider": "subq",
            "hint": ("SubQ ist bezahlt (eigener Monatsdeckel, siehe GET /ai/subq/cost-status). "
                     "`confirm_api_billing: true` mitschicken.")})
    nachrichten = _subq_nachrichten(prompt)
    ausgabeform = _pruefe_response_format(prompt, endpoint="subq")
    max_tokens = prompt.max_tokens if "max_tokens" in prompt.model_fields_set else None
    r = await sq.aufrufen(nachrichten, model or prompt.model, prompt.effort, max_tokens, ausgabeform)
    return AIResponse(response=r["text"], model=r["model"], tokens_used=r["tokens"] or None,
                      finish_reason=r["finish_reason"], thinking_tokens=r["thinking"],
                      effort_applied=r["effort"])


@router.get("/subq/cost-status", dependencies=[Depends(_ag.betreiber_oder_instanz)])
async def subq_cost_status():
    """Monatsstand des SubQ-Wegs, ohne Schluessel und ohne Prompts."""
    from ai.services import subq_text as sq
    return sq.stand()


@router.post("/deepseek", response_model=AIResponse)
async def deepseek_endpoint(
    prompt: Prompt,
    model: Optional[str] = None,
    api_key: str = Depends(get_api_key),
):
    """DeepSeek V4 text endpoint — API-direct via OpenAI /v1/chat/completions.

    Pay-as-you-go billed against the federation-shared 25 EUR/month cap.
    """
    import os
    from ..services.deepseek_cost_tracker import deepseek_cost_tracker

    _check_deepseek_billing_gate(
        prompt.confirm_api_billing, endpoint="deepseek"
    )
    ausgabeform = _pruefe_response_format(prompt, endpoint="deepseek")
    model = model or prompt.model

    api_key_val = os.getenv("DEEPSEEK_API_KEY", "")
    if not api_key_val:
        raise provider_missing("deepseek")

    if isinstance(prompt.prompt, str):
        user_text = prompt.prompt
    else:
        user_text = prompt.prompt.text

    messages: list = []
    if prompt.system:
        messages.append({"role": "system", "content": prompt.system})
    if prompt.conversation_history:
        messages.extend(prompt.conversation_history)
    messages.append({"role": "user", "content": user_text})

    selected_model = model or "deepseek-v4-flash"
    logger.info(
        f"Calling DeepSeek API: model={selected_model}, "
        f"messages={len(messages)}, max_tokens={prompt.max_tokens}, "
        f"temp={prompt.temperature}"
    )

    try:
        from openai import AsyncOpenAI
    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="openai SDK not installed in api-ai venv",
        )

    client = AsyncOpenAI(
        api_key=api_key_val,
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
    )

    aufruf: Dict[str, Any] = {
        "model": selected_model,
        "messages": messages,
        "max_tokens": prompt.max_tokens or 1000,
        "temperature": prompt.temperature if prompt.temperature is not None else 0.7,
    }
    if ausgabeform:
        aufruf["response_format"] = ausgabeform

    try:
        resp = await client.chat.completions.create(**aufruf)
    except Exception as e:
        logger.error(f"DeepSeek upstream error: {e}")
        raise HTTPException(
            status_code=502,
            detail={"error": "deepseek_upstream_error", "exc": str(e)[:300]},
        )

    if not resp.choices:
        raise HTTPException(
            status_code=502,
            detail={"error": "deepseek_no_choices"},
        )
    text = resp.choices[0].message.content or ""
    usage = resp.usage
    in_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
    out_tok = getattr(usage, "completion_tokens", 0) if usage else 0

    if in_tok or out_tok:
        deepseek_cost_tracker.track_text(
            model=selected_model,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )

    return AIResponse(
        response=text,
        message=text,
        model=selected_model,
        tokens_used=in_tok + out_tok if (in_tok or out_tok) else None,
        finish_reason=getattr(resp.choices[0], "finish_reason", None),
    )
