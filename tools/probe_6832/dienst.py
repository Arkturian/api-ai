import http.server,json,os
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        rot=os.path.exists("/tmp/rot") and os.getuid()!=0
        b=json.dumps({"status":"rot" if rot else "healthy"}).encode(); self.send_response(200); self.end_headers(); self.wfile.write(b)
    def log_message(self,*a): pass
open("/var/lib/api-ai/geschrieben","w").write(str(os.getuid()))
http.server.HTTPServer(("127.0.0.1",8000),H).serve_forever()
