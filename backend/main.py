"""ASGI deployment adapter: same service as the localhost server."""
from pathlib import Path
import json
import os
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from .store import Problem
from .platform import Platform, cookie_value
from .database import make_store

ROOT=Path(__file__).resolve().parent.parent
platform=Platform(make_store(os.getenv("DOUBT_DB",str(ROOT/"data"/"doubts.sqlite3"))))
app=FastAPI(title="DoubtSpace Nexus",docs_url=None if platform.production else "/docs",redoc_url=None)

@app.middleware("http")
async def security(request:Request,call_next):
    allowed=os.getenv("NEXUS_ORIGIN","")
    if platform.production and not allowed:
        return JSONResponse({"detail":"Configure NEXUS_ORIGIN."},status_code=503)
    if request.method=="POST":
        origin=request.headers.get("origin")
        if origin and origin!=(allowed or str(request.base_url).rstrip("/")):
            return JSONResponse({"detail":"Cross-origin request rejected."},status_code=403)
        if request.headers.get("content-type","").split(";")[0].strip().lower()!="application/json":
            return JSONResponse({"detail":"Use application/json."},status_code=415)
    response=await call_next(request)
    response.headers["X-Content-Type-Options"]="nosniff"
    response.headers["Referrer-Policy"]="no-referrer"
    response.headers["Cache-Control"]="no-store"
    response.headers["Content-Security-Policy"]="default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'"
    return response

@app.get("/",include_in_schema=False)
def home():return FileResponse(ROOT/"frontend"/"index.html")
app.mount("/static",StaticFiles(directory=ROOT/"frontend"),name="static")

@app.api_route("/{path:path}",methods=["GET","POST"])
async def dispatch(path:str,request:Request):
    try:
        data={}
        if request.method=="POST":
            raw=bytearray()
            async for chunk in request.stream():
                raw.extend(chunk)
                if len(raw)>7300000:raise Problem(413,"Request too large.")
            try:data=json.loads(raw or b"{}")
            except (ValueError,UnicodeError):raise Problem(422,"Invalid JSON.")
            if not isinstance(data,dict):raise Problem(422,"Expected a JSON object.")
        result,cookie=await run_in_threadpool(platform.route,request.method,"/"+path,data,cookie_value(request.headers.get("cookie","")),request.headers.get("x-client-id",""),request.client.host if request.client else "unknown")
        response=JSONResponse(result)
        if cookie:response.headers["Set-Cookie"]=cookie
        return response
    except Problem as exc:return JSONResponse({"detail":str(exc)},status_code=exc.status)
