"""Tencent-Hauptkonto-Schlüssel durch Unterbenutzer ersetzen (#7447).

Läuft als root am Kern. Gibt nie Werte aus, nur Fingerabdrücke (sha256[:8]),
Längen, Statuscodes und Fehlercodes. Neue Geheimwerte gehen aus der Antwort
direkt in root-0600-Dateien und nie in Ausgabe, Befehlszeile oder Protokoll.

Schritte (jeder einzeln aufrufbar, wiederholbar):
  anlegen          Richtlinie nur für Hunyuan 3D, Unterbenutzer je Ort, Werte nach
                   /etc/api-ai/tencent-neu-<ort>.env
  einspielen-kern  TENCENT_SECRET_ID/_KEY in /etc/api-ai/api-ai.env ersetzen (mit Sicherung)
  einspielen-oneal dasselbe in /var/code/api-ai/.env auf oneal, Wert über ssh-stdin
  gegenprobe ORT   neuer Schlüssel: CAM und CVM müssen abweisen, Hunyuan nicht
  zuletzt          „zuletzt benutzt“ des Hauptkonto-Schlüssels (aus der Sicherung)

Rückweg: Sicherungen zurückkopieren, Dienst neu starten; Unterbenutzer mit
cam.DeleteUser entfernen.
"""
import hashlib
import hmac
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

ORTE = ("kern", "oneal")
POLICY_NAME = "agentos-hunyuan3d"
POLICY = {
    "version": "2.0",
    "statement": [{
        "effect": "allow",
        "action": ["hunyuan:SubmitHunyuanTo3DProJob", "hunyuan:QueryHunyuanTo3DProJob"],
        "resource": ["*"],
    }],
}
KERN_ENV = "/etc/api-ai/api-ai.env"
SICHERUNG_KERN = "/etc/api-ai/api-ai.env.vor-7447-tencent"
ONEAL_ENV = "/var/code/api-ai/.env"
ZEILE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")


def fp(wert: str) -> str:
    return hashlib.sha256(wert.encode()).hexdigest()[:8]


def lies(pfad: str) -> dict:
    d = {}
    with open(pfad, encoding="utf-8") as f:
        for z in f:
            m = ZEILE.match(z)
            if m:
                v = m.group(2).strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                    v = v[1:-1]
                d[m.group(1)] = v
    return d


def neu_pfad(ort: str) -> str:
    return f"/etc/api-ai/tencent-neu-{ort}.env"


def tc3(sid: str, skey: str, service: str, action: str, version: str, payload: dict, region: str = "",
        host: str = "") -> tuple:
    host = host or f"{service}.tencentcloudapi.com"
    ts = int(time.time())
    datum = time.strftime("%Y-%m-%d", time.gmtime(ts))
    body = json.dumps(payload)
    canon = ("POST\n/\n\ncontent-type:application/json; charset=utf-8\nhost:%s\n\ncontent-type;host\n%s"
             % (host, hashlib.sha256(body.encode()).hexdigest()))
    scope = f"{datum}/{service}/tc3_request"
    sts = f"TC3-HMAC-SHA256\n{ts}\n{scope}\n" + hashlib.sha256(canon.encode()).hexdigest()

    def h(k, m):
        return hmac.new(k, m.encode(), hashlib.sha256).digest()

    k = h(h(h(("TC3" + skey).encode(), datum), service), "tc3_request")
    sig = hmac.new(k, sts.encode(), hashlib.sha256).hexdigest()
    hd = {"Authorization": f"TC3-HMAC-SHA256 Credential={sid}/{scope}, SignedHeaders=content-type;host, Signature={sig}",
          "Content-Type": "application/json; charset=utf-8", "Host": host, "X-TC-Action": action,
          "X-TC-Timestamp": str(ts), "X-TC-Version": version}
    if region:
        hd["X-TC-Region"] = region
    req = urllib.request.Request(f"https://{host}", data=body.encode(), headers=hd)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            antwort = json.loads(r.read()).get("Response", {})
            return r.status, antwort, (antwort.get("Error") or {}).get("Code")
    except urllib.error.HTTPError as e:
        return e.code, {}, f"http_{e.code}"


def haupt() -> tuple:
    d = lies(KERN_ENV if not os.path.exists(SICHERUNG_KERN) else SICHERUNG_KERN)
    return d["TENCENT_SECRET_ID"], d["TENCENT_SECRET_KEY"]


def schreibe_0600(pfad: str, sid: str, skey: str) -> None:
    tmp = pfad + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(f"TENCENT_SECRET_ID={sid}\nTENCENT_SECRET_KEY={skey}\n")
    os.replace(tmp, pfad)


def anlegen() -> int:
    sid, skey = haupt()
    st, r, e = tc3(sid, skey, "cam", "ListPolicies", "2019-01-16", {"Scope": "Local", "Keyword": POLICY_NAME, "Rp": 200})
    if e:
        print("ListPolicies", st, e)
        return 1
    pid = next((p["PolicyId"] for p in r.get("List") or [] if p.get("PolicyName") == POLICY_NAME), None)
    if pid is None:
        st, r, e = tc3(sid, skey, "cam", "CreatePolicy", "2019-01-16",
                       {"PolicyName": POLICY_NAME, "PolicyDocument": json.dumps(POLICY),
                        "Description": "AgentOS: nur Hunyuan 3D (#7447)"})
        if e:
            print("CreatePolicy", st, e, (r.get("Error") or {}).get("Message", "")[:200])
            return 1
        pid = r["PolicyId"]
        print("richtlinie angelegt")
    else:
        print("richtlinie vorhanden")
    for ort in ORTE:
        name = f"agentos-hunyuan3d-{ort}"
        if os.path.exists(neu_pfad(ort)):
            print(ort, "schon angelegt, Datei vorhanden")
            continue
        st, r, e = tc3(sid, skey, "cam", "GetUser", "2019-01-16", {"Name": name})
        if not e:
            print(ort, "Benutzer existiert ohne Datei: anhalten, von Hand klären")
            return 1
        st, r, e = tc3(sid, skey, "cam", "AddUser", "2019-01-16",
                       {"Name": name, "Remark": "AgentOS api-ai Hunyuan 3D (#7447)", "ConsoleLogin": 0, "UseApi": 1})
        if e or not r.get("SecretKey"):
            print(ort, "AddUser", st, e)
            return 1
        schreibe_0600(neu_pfad(ort), r["SecretId"], r["SecretKey"])
        uin = r["Uin"]
        print(ort, "benutzer angelegt, id", fp(r["SecretId"]), "key", fp(r["SecretKey"]), "laenge", len(r["SecretKey"]))
        st, r, e = tc3(sid, skey, "cam", "AttachUserPolicy", "2019-01-16", {"PolicyId": pid, "AttachUin": uin})
        print(ort, "richtlinie verbunden", st, e)
        if e:
            return 1
    return 0


def ersetze(text: str, sid: str, skey: str) -> str:
    zeilen, gesehen = [], set()
    for z in text.splitlines():
        m = ZEILE.match(z)
        if m and m.group(1) in ("TENCENT_SECRET_ID", "TENCENT_SECRET_KEY"):
            n = m.group(1)
            zeilen.append(f"{n}={sid if n == 'TENCENT_SECRET_ID' else skey}")
            gesehen.add(n)
        else:
            zeilen.append(z)
    if gesehen != {"TENCENT_SECRET_ID", "TENCENT_SECRET_KEY"}:
        raise SystemExit("Zeilen nicht gefunden: " + ",".join(sorted(gesehen)))
    return "\n".join(zeilen) + "\n"


def einspielen_kern() -> int:
    neu = lies(neu_pfad("kern"))
    st = os.stat(KERN_ENV)
    with open(KERN_ENV, encoding="utf-8") as f:
        alt = f.read()
    if not os.path.exists(SICHERUNG_KERN):
        fd = os.open(SICHERUNG_KERN, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(alt)
    text = ersetze(alt, neu["TENCENT_SECRET_ID"], neu["TENCENT_SECRET_KEY"])
    tmp = KERN_ENV + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, st.st_mode & 0o777)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.chown(tmp, st.st_uid, st.st_gid)
    os.replace(tmp, KERN_ENV)
    d = lies(KERN_ENV)
    print("kern eingespielt, id", fp(d["TENCENT_SECRET_ID"]), "key", fp(d["TENCENT_SECRET_KEY"]),
          "zeilen", len(alt.splitlines()), "->", len(text.splitlines()))
    return 0


ONEAL_SKRIPT = r'''
import json, os, re, sys, shutil, hashlib
neu = json.loads(sys.stdin.read())
p = "%s"; s = p + ".vor-7447-tencent"
st = os.stat(p)
alt = open(p, encoding="utf-8").read()
if not os.path.exists(s):
    shutil.copy2(p, s)
Z = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")
out, seen = [], set()
for z in alt.splitlines():
    m = Z.match(z)
    if m and m.group(1) in neu:
        out.append(m.group(1) + "=" + neu[m.group(1)]); seen.add(m.group(1))
    else:
        out.append(z)
assert seen == set(neu), sorted(seen)
t = p + ".tmp"
fd = os.open(t, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, st.st_mode & 0o777)
with os.fdopen(fd, "w") as f:
    f.write("\n".join(out) + "\n")
os.chown(t, st.st_uid, st.st_gid)
os.replace(t, p)
print("oneal eingespielt, id", hashlib.sha256(neu["TENCENT_SECRET_ID"].encode()).hexdigest()[:8],
      "zeilen", len(alt.splitlines()), "->", len(out))
''' % ONEAL_ENV


def einspielen_oneal() -> int:
    neu = lies(neu_pfad("oneal"))
    werte = json.dumps({"TENCENT_SECRET_ID": neu["TENCENT_SECRET_ID"], "TENCENT_SECRET_KEY": neu["TENCENT_SECRET_KEY"]})
    skript = ONEAL_SKRIPT.encode()
    # Skript als Datei-Argument über ssh wäre sichtbar, darum: Skript per base64 im Befehl (ohne Werte), Werte per stdin.
    import base64
    cmd = ["timeout", "60", "ssh", "oneal",
           "sudo -n python3 -c \"import base64,sys;exec(base64.b64decode('%s'))\"" % base64.b64encode(skript).decode()]
    r = subprocess.run(cmd, input=werte.encode(), capture_output=True, timeout=90)
    print(r.stdout.decode().strip(), "rc", r.returncode)
    if r.returncode:
        print(r.stderr.decode()[-300:])
    return r.returncode


def gegenprobe(ort: str) -> int:
    d = lies(neu_pfad(ort))
    sid, skey = d["TENCENT_SECRET_ID"], d["TENCENT_SECRET_KEY"]
    st, _, e1 = tc3(sid, skey, "cam", "ListUsers", "2019-01-16", {})
    st2, _, e2 = tc3(sid, skey, "cvm", "DescribeInstances", "2017-03-12", {"Limit": 1}, "ap-singapore")
    st3, _, e3 = tc3(sid, skey, "hunyuan", "QueryHunyuanTo3DProJob", "2023-09-01", {"JobId": "0"}, "ap-singapore",
                     "hunyuan.intl.tencentcloudapi.com")
    print(ort, "cam.ListUsers", e1, "| cvm.DescribeInstances", e2, "| hunyuan.Query(JobId=0)", e3)
    abgewiesen = all(e and "UnauthorizedOperation" in e for e in (e1, e2))
    hunyuan_ok = "Unauthorized" not in (e3 or "") and not (e3 or "").startswith("AuthFailure")
    print(ort, "gegenprobe", "gruen" if abgewiesen and hunyuan_ok else "ROT")
    return 0 if abgewiesen and hunyuan_ok else 1


def zuletzt() -> int:
    sid, skey = haupt()
    st, r, e = tc3(sid, skey, "cam", "GetSecurityLastUsed", "2019-01-16", {"SecretIdList": [sid]})
    for x in r.get("SecretIdLastUsedRows") or []:
        print("hauptkonto zuletzt benutzt", x.get("LastUsedDate"), x.get("LastSecretUsedDate"))
    print("status", st, e)
    return 1 if e else 0


if __name__ == "__main__":
    if os.geteuid() != 0:
        raise SystemExit("als root starten")
    a = sys.argv[1:] or ["?"]
    f = {"anlegen": anlegen, "einspielen-kern": einspielen_kern, "einspielen-oneal": einspielen_oneal,
         "zuletzt": zuletzt}.get(a[0])
    if a[0] == "gegenprobe" and len(a) == 2 and a[1] in ORTE:
        sys.exit(gegenprobe(a[1]))
    if not f:
        raise SystemExit(__doc__)
    sys.exit(f())
