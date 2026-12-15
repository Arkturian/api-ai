"""Ersatz fuer api-ai in der Container-Probe: /health startet codex wie der echte Dienst ueber sudo und Wrapper."""
import http.server
import json
import os
import subprocess


def codex():
    e = os.environ
    wer, wo, konto = (e.get(k) for k in ("CODEX_RUN_AS_USER", "API_AI_CLI_WRAPPER_DIR", "API_AI_CODEX_KONTEN"))
    befehl = ["sudo", "-n", "-u", wer, f"{wo}/codex-als-dienst", konto, "text", "--version"] if wer else \
        ["codex", "--version"]
    r = subprocess.run(befehl, capture_output=True, text=True)
    return {"ok": r.returncode == 0, "auth": {"konto_modus": bool(konto), "aktiv": konto or None}}


class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        rot = os.path.exists("/tmp/rot") and os.getuid() != 0
        b = json.dumps({"status": "rot" if rot else "healthy", "clis": {"codex": codex()}}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass


open("/var/lib/api-ai/geschrieben", "w").write(str(os.getuid()))
http.server.HTTPServer(("127.0.0.1", 8000), H).serve_forever()
