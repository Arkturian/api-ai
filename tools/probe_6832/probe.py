"""#6832: Probe im Container, siehe Dockerfile. Echt sind Benutzer, sudo, visudo, npm, codex, Besitz und Rechte,
/proc und die Trennung. Nur systemctl ist eine Attrappe, sie wertet Umgebungsdateien aber in der Reihenfolge von
systemd aus. Endet mit Exit 1, sobald etwas nicht stimmt."""
import importlib.util
import os
import re
import stat
import subprocess
import sys
import time
from pathlib import Path

sp = importlib.util.spec_from_file_location("db", "/src/deploy/apiai/dienstbenutzer.py")
db = importlib.util.module_from_spec(sp)
sys.modules["db"] = db
sp.loader.exec_module(db)
os.umask(0o077)
U = "agentos-api-ai"
DROP = Path(f"/etc/systemd/system/{U}.service.d/zzz-apiai.conf")
APP = Path("/opt/agentos/api-ai")
A, TEXT = Path("/root/.codex/auth.json"), Path("/root/.codex-text/auth.json")
K = Path("/var/lib/api-ai-codex/konten/haupt/auth.json")
st = {"p": None}


def soll(was, gut):
    print("  ", "ok " if gut else "ROT", was)
    if not gut:
        sys.exit(1)


def env_datei(p):
    return dict(z.split("=", 1) for z in Path(p).read_text().splitlines())


def start():
    env = {"HOME": "/root", "PATH": os.environ["PATH"], **env_datei(APP / ".env")}
    kw = {}
    if DROP.exists():
        t = DROP.read_text()
        for p in re.findall(r"^EnvironmentFile=(.*)$", t, re.M):
            env.update(env_datei(p))
        n = re.search(r"^User=(.*)$", t, re.M).group(1)
        kw = dict(user=n, group=n, extra_groups=re.search(r"SupplementaryGroups=(.*)", t).group(1).split())
    st["p"] = subprocess.Popen(["python3", "/opt/dienst.py"], env=env, cwd=APP, umask=0o022, **kw)
    time.sleep(1)


def lauf(b, **k):
    if b[0] != "systemctl":
        return db._lauf(b, **k)
    o = ""
    if b[1] == "show":
        user = re.search(r"^User=(.*)$", DROP.read_text(), re.M).group(1) if DROP.exists() else ""
        laeuft = st["p"] and st["p"].poll() is None
        o = {"LoadState": "loaded", "ActiveState": "active" if laeuft else "inactive", "MainPID": str(st["p"].pid),
             "User": user}[b[4]]
    elif b[1] == "stop":
        st["p"].terminate()
        st["p"].wait()
    elif b[1] == "start":
        start()
    return subprocess.CompletedProcess(b, 0, o, "")


echt = db.Dienstbenutzer._prozesse
db.Dienstbenutzer._prozesse = lambda self: [
    {**p, "cgroup": f"/{U}.service"} if p["pid"] == st["p"].pid else p for p in echt(self)]


def wem(p):
    s = os.lstat(p)
    return f"{db.pwd.getpwuid(s.st_uid).pw_name}:{db.grp.getgrgid(s.st_gid).gr_name} {stat.S_IMODE(s.st_mode):o}"


def als(wer, *b):
    return subprocess.run(["runuser", "-u", wer, "--", *b], capture_output=True, text=True, timeout=120)


def punkte(t, rot_erlaubt=False):
    print("==", t)
    rot = [f"{n} ({h})" for g, n, h in d.pruefen() if not g]
    if rot_erlaubt:
        print("   rot:", "; ".join(rot))
        soll("vorher ist etwas rot", bool(rot))
    else:
        soll(f"alle Pruefpunkte {rot or ''}", not rot)


def vorher_wie_nachher(anmeldung="haupt-1"):
    soll("Anmeldung am alten Ort, root", A.read_text() == anmeldung and wem(A) == "root:root 600" and not K.exists())
    soll("Zustand wieder root", wem("/var/lib/api-ai") == "root:root 755" and
         wem("/var/lib/api-ai/verbrauch/z.json") == "root:root 640")
    soll("Drop-in, Umgebung und Vermerk weg", not DROP.exists() and not Path(d.umgebung_datei).exists()
         and not Path(d.VERMERK).exists())
    soll("Dienst laeuft als root", db._health(8000).get("status") == "healthy" and
         Path("/var/lib/api-ai/geschrieben").read_text() == "0")


subprocess.run(["cp", "/src/dienst.py", "/opt/dienst.py"], check=True)
os.chmod("/opt/dienst.py", 0o644)
os.chmod("/opt/agentos", 0o755)
for o in ("/var/lib/api-ai/verbrauch", "/root/.codex", "/root/.codex-text"):
    os.makedirs(o)
os.chmod("/var/lib/api-ai", 0o755)
Path("/var/lib/api-ai/verbrauch/z.json").write_text('{"anfragen":7}')
os.chmod("/var/lib/api-ai/verbrauch/z.json", 0o640)
# Alte Werte in der .env: Sie haetten Vorrang vor Environment= und wuerden die Trennung aushebeln (32201/M3).
(APP / ".env").write_text("API_STATE_DIR=/var/lib/api-ai\nAPI_ACCESS_KEY=geheim-wert\nCODEX_RUN_AS_USER=\n"
                          "API_AI_CODEX_KONTEN=\n")
A.write_text("haupt-1")
TEXT.symlink_to(A)
start()
d = db.Dienstbenutzer(unit=U, lauf=lauf, warten=lambda s: time.sleep(0.05))

print("== einrichten")
d.einrichten()
d.einrichten()
soll("zweimal, Dienst unberuehrt", wem("/var/lib/api-ai") == "root:root 755" and not DROP.exists())
punkte("pruefen vor dem Umschalten", rot_erlaubt=True)

print("== Mitbenutzer ueber den Verweis im Text-Home")
fremd = subprocess.Popen(["bash", "-c", "exec -a codex sleep 60"], env={"CODEX_HOME": "/root/.codex-text", "PATH": os.environ["PATH"]})
time.sleep(0.3)
try:
    d.umschalten("verschieben")
    soll("abgelehnt", False)
except db.Abgelehnt as e:
    soll(f"abgelehnt: {e}", "dieselbe Anmeldung" in str(e))
fremd.kill()
fremd.wait()

print("== umschalten")
d.umschalten("verschieben")
punkte("nach dem Umschalten")
soll("Anmeldung nur im Konto-Home", not A.exists() and K.read_text() == "haupt-1" and
     wem(K) == "apiai-codex:apiai-codex 600")
soll("Zustand gehoert apiai", wem("/var/lib/api-ai") == "apiai:apiai 750" and
     wem("/var/lib/api-ai/verbrauch/z.json") == "apiai:apiai 640")
soll("apiai darf per sudo nichts anderes", als("apiai", "sudo", "-n", "id").returncode != 0 and
     als("apiai", "sudo", "-n", "-u", "apiai-codex", "/bin/sh", "-c", "id").returncode != 0)
soll("apiai liest die Anmeldung nicht", als("apiai", "cat", str(K)).returncode != 0)
r = subprocess.run(["runuser", "-u", "apiai", "--", "sudo", "-n", "-u", "apiai-codex",
                    "/usr/local/libexec/api-ai/codex-als-dienst", "haupt", "text", "--version"],
                   capture_output=True, text=True)
soll(f"echtes codex ueber den Wrapper: {r.stdout.strip()}", r.returncode == 0)

print("== Rest eines Dienstkontos verhindert den Rueckweg, dann geht er")
rest = subprocess.Popen(["sleep", "60"], user="apiai-codex")
try:
    d.zurueck()
    soll("aufgehalten", False)
except db.Gescheitert as e:
    soll(f"aufgehalten: {e}", "laufen noch Prozesse" in str(e) and Path(d.VERMERK).exists()
         and db._health(8000).get("status") == "healthy" and DROP.exists())
rest.kill()
rest.wait()
K.write_text("haupt-2")                                      # inzwischen erneuert
d.zurueck()
vorher_wie_nachher("haupt-2")
A.write_text("haupt-1")

print("== untergeschobener Verweis im Konto-Home")
d.umschalten("verschieben")
K.unlink()
als("apiai-codex", "ln", "-s", "/etc/shadow", str(K))
try:
    d.zurueck()
    soll("abgelehnt", False)
except db.Abgelehnt as e:
    soll(f"abgelehnt: {e}", not A.exists() and db._health(8000).get("status") == "healthy")
K.unlink()
d.datei(str(K), b"haupt-1", 0o600, d.uid("apiai-codex"), d.gid("apiai-codex"))
d.zurueck()
vorher_wie_nachher()

print("== Health rot nach dem Umschalten")
Path("/tmp/rot").write_text("")
os.chmod("/tmp/rot", 0o644)
db.HEALTH_WARTEN_S = 6
try:
    d.umschalten("verschieben")
    soll("zurueckgerollt", False)
except db.Gescheitert as e:
    soll(f"zurueckgerollt: {e}", "Zurueckgerollt" in str(e))
vorher_wie_nachher()
os.unlink("/tmp/rot")

print("== neu")
d.umschalten("neu")
soll("alte Anmeldung bleibt, Konto leer", A.read_text() == "haupt-1" and not K.exists())
st["p"].terminate()
print("PROBE GUT")
