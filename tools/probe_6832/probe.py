"""#6832: Probe im Container, siehe Dockerfile. Zeigt je Schritt Pruefpunkte, Besitz und Rueckweg."""
import importlib.util,os,pwd,re,signal,subprocess,sys,time
from pathlib import Path
sp=importlib.util.spec_from_file_location("db","/src/deploy/apiai/dienstbenutzer.py"); db=importlib.util.module_from_spec(sp); sys.modules["db"]=db; sp.loader.exec_module(db)
os.umask(0o077)
U="agentos-api-ai"; DROP=Path(f"/etc/systemd/system/{U}.service.d/zzz-apiai.conf"); st={"p":None}
def start():
    env={"API_STATE_DIR":"/var/lib/api-ai","API_ACCESS_KEY":"geheim-wert","HOME":"/root","PATH":os.environ["PATH"]}
    kw={}
    if DROP.exists():
        t=DROP.read_text(); env.update(dict(re.findall(r"^Environment=(\w+)=(.*)$",t,re.M)))
        n=re.search(r"^User=(.*)$",t,re.M).group(1); kw=dict(user=n,group=n,extra_groups=re.search(r"SupplementaryGroups=(.*)",t).group(1).split())
    st["p"]=subprocess.Popen(["python3","/tmp/dienst.py"],env=env,cwd="/opt/agentos/api-ai",umask=0o022,**kw); time.sleep(1)
def lauf(b,**k):
    if b[0]!="systemctl": return db._lauf(b,**k)
    o=""
    if b[1]=="show":
        o={"LoadState":"loaded","ActiveState":"active" if st["p"] and st["p"].poll() is None else "inactive","MainPID":str(st["p"].pid),"User":(re.search(r"^User=(.*)$",DROP.read_text(),re.M).group(1) if DROP.exists() else "")}[b[4]]
    elif b[1]=="stop": st["p"].terminate(); st["p"].wait()
    elif b[1]=="start": start()
    return subprocess.CompletedProcess(b,0,o,"")
def proz(self): return [(p,u,c,f"/{U}.service" if p==st["p"].pid else g) for p,u,c,g in echt(self)]
echt=db.Dienstbenutzer._prozesse; db.Dienstbenutzer._prozesse=proz
def schau(*pf):
    for p in pf: subprocess.run(["stat","-c","   %A %U:%G %n",p])
subprocess.run(["cp","/src/dienst.py","/tmp/dienst.py"]); os.chmod("/tmp/dienst.py",0o644); os.chmod("/opt/agentos",0o755)
for d in ("/var/lib/api-ai/verbrauch","/root/.codex","/root/.codex-text"): os.makedirs(d)
os.chmod("/var/lib/api-ai",0o755)
Path("/var/lib/api-ai/verbrauch/z.json").write_text('{"anfragen":7}'); Path("/opt/agentos/api-ai/.env").write_text("K=geheim-wert")
Path("/root/.codex/auth.json").write_text('{"auth_mode":"chatgpt"}'); os.symlink("/root/.codex/auth.json","/root/.codex-text/auth.json")
start(); d=db.Dienstbenutzer(unit=U,lauf=lauf,warten=lambda s:time.sleep(0.05))
def zeige(t):
    print("==",t); 
    for g,n,h in d.pruefen(): print("  ","ok " if g else "ROT",n,h)
d.einrichten(); print("== einrichten ok"); d.einrichten(); print("== einrichten zweimal ok")
zeige("pruefen VOR dem Umschalten (soll rot)")
d.umschalten("verschieben"); zeige("nach umschalten")
schau("/var/lib/api-ai","/var/lib/api-ai/verbrauch/z.json","/var/lib/api-ai/geschrieben","/var/lib/api-ai-codex/konten/haupt/auth.json",str(db.VORLAGEN)); print("   geschrieben von uid",Path("/var/lib/api-ai/geschrieben").read_text(),"alte Anmeldung da:",os.path.exists("/root/.codex/auth.json"))
r=subprocess.run(["runuser","-u","apiai","--","sudo","-n","-u","apiai-codex","/bin/sh","-c","id"],capture_output=True,text=True); print("   fremder sudo-Befehl rc",r.returncode)
r=subprocess.run(["runuser","-u","apiai","--","sudo","-n","id"],capture_output=True,text=True); print("   sudo root rc",r.returncode)
r=subprocess.run(["runuser","-u","apiai","--","cat","/var/lib/api-ai-codex/konten/haupt/auth.json"],capture_output=True,text=True); print("   apiai liest codex-Anmeldung rc",r.returncode)
r=subprocess.run(["runuser","-u","apiai","--","sudo","-n","-u","apiai-codex","/usr/local/libexec/api-ai/codex-als-dienst","haupt","text","exec","--json","--skip-git-repo-check","-c","model_instructions_file=/opt/agentos/api-ai/ai/data/codex_text_anweisung.md","-"],input="hi",capture_output=True,text=True,timeout=120); print("   exec ohne Anmeldung rc",r.returncode,(r.stdout+r.stderr)[-200:].replace("\n"," "))
d.zurueck(); print("== zurueck ok"); schau("/var/lib/api-ai","/var/lib/api-ai/verbrauch/z.json","/root/.codex/auth.json"); print("   uid des Dienstes",Path("/var/lib/api-ai/geschrieben").read_text())
Path("/tmp/rot").write_text("")
try: d.umschalten("verschieben"); print("FEHLT: kein Abbruch")
except db.Gescheitert as e: print("== Health rot ->",e)
schau("/var/lib/api-ai","/root/.codex/auth.json"); print("   Drop-in weg:",not DROP.exists(),"Sicherung weg:",not d.sicherung.exists(),"gesund:",db._health(8000))
os.unlink("/tmp/rot"); d.umschalten("neu"); print("== neu ok, Haupt-Anmeldung bleibt:",os.path.exists("/root/.codex/auth.json")); st["p"].terminate()
