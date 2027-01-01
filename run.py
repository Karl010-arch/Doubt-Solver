"""Zero-dependency localhost server. Uses the same storage and AI code as FastAPI."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
from urllib.parse import urlsplit
import webbrowser

from backend.store import Problem, Store
from backend.platform import Platform, cookie_value
from backend.database import make_store

ROOT = Path(__file__).resolve().parent

def handler_for(store):
    platform=Platform(store)
    class Handler(BaseHTTPRequestHandler):
        def send_body(self, status, body, content_type, cookie=None):
            self.send_response(status)
            self.send_header("Content-Type",content_type)
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Referrer-Policy","no-referrer")
            self.send_header("Content-Security-Policy","default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'")
            if cookie:self.send_header("Set-Cookie",cookie)
            self.end_headers()
            self.wfile.write(body)

        def json(self,status,data,cookie=None):
            self.send_body(status,json.dumps(data,ensure_ascii=False).encode(),"application/json; charset=utf-8",cookie)

        def payload(self):
            try:
                size = int(self.headers.get("Content-Length","0"))
                if not 0 <= size <= 7300000:
                    raise Problem(413,"Request is too large.")
                data = json.loads(self.rfile.read(size) or b"{}")
                if not isinstance(data,dict):
                    raise ValueError
                return data
            except (ValueError,UnicodeError):
                raise Problem(422,"Invalid JSON object.")

        def route(self, method):
            path=urlsplit(self.path).path
            host=self.headers.get("Host","")
            if host.split(":")[0] not in ("127.0.0.1","localhost"):
                raise Problem(403,"Local server only accepts localhost.")
            assets={"/":"index.html","/static/style.css":"style.css","/static/app.js":"app.js","/static/nexus.js":"nexus.js","/static/nexus.css":"nexus.css"}
            if method=="GET" and path in assets:
                p=ROOT/"frontend"/assets[path]
                return self.send_body(200,p.read_bytes(),(mimetypes.guess_type(p)[0] or "application/octet-stream")+"; charset=utf-8")
            data={}
            if method=="POST":
                if self.headers.get("Origin") not in (None,f"http://{host}"):
                    raise Problem(403,"Cross-origin requests are not allowed.")
                if self.headers.get("Content-Type","").split(";")[0].strip().lower()!="application/json":
                    raise Problem(415,"Use application/json.")
                data=self.payload()
            result,cookie=platform.route(method,path,data,cookie_value(self.headers.get("Cookie","")),self.headers.get("X-Client-ID",""),self.client_address[0])
            return self.json(200,result,cookie)

        def dispatch(self,method):
            try:
                self.route(method)
            except Problem as exc:
                self.json(exc.status,{"detail":str(exc)})
            except (BrokenPipeError,ConnectionResetError):
                pass
            except Exception:
                import traceback
                traceback.print_exc()
                self.json(500,{"detail":"Something went wrong on the server."})

        def do_GET(self): self.dispatch("GET")
        def do_POST(self): self.dispatch("POST")

    return Handler


def create_server(store, port=8000):
    return ThreadingHTTPServer(("127.0.0.1",port),handler_for(store))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8000)
    parser.add_argument("--demo",action="store_true",help="Use a separate database containing example questions")
    parser.add_argument("--open",action="store_true")
    args=parser.parse_args()
    os.environ.setdefault("DOUBT_AI","0")
    store=Store(os.getenv("DOUBT_DB",str(ROOT/"data"/"demo.sqlite3"))) if args.demo else make_store(os.getenv("DOUBT_DB",str(ROOT/"data"/"doubts.sqlite3")))
    if args.demo:
        from backend.demo import seed
        seed(store)
    server=create_server(store,args.port)
    url=f"http://127.0.0.1:{server.server_port}"
    print(f"DoubtSpace running at {url} ({'demo database' if args.demo else 'your local database'})",flush=True)
    if args.open: webbrowser.open(url)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()

if __name__=="__main__": main()
