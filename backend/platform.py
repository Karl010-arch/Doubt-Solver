"""Accounts, private learning workspace, tutoring, and application routing."""
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
import uuid
from collections import defaultdict, deque
from http.cookies import SimpleCookie
from datetime import datetime, timedelta
from .store import Problem, text, now
from .retrieval import extract, retrieve, words
from .ai import ai_provider, generate_answer, ModelUnavailable

QUIZ=[
    {"id":"ai1","topic":"AI","question":"Which type of learning uses labeled training data?","choices":["Unsupervised","Supervised","Reinforcement","Clustering"],"correct":1,"explanation":"Supervised learning optimizes predictions against known target labels."},
    {"id":"ai2","topic":"AI","question":"What does overfitting mean?","choices":["Model is too simple","Model memorizes training patterns and generalizes poorly","Model has no parameters","Model always predicts correctly"],"correct":1,"explanation":"A model may learn training noise instead of patterns that generalize to unseen examples."},
    {"id":"dsa1","topic":"Data structures","question":"What is binary search's worst-case time on a sorted array?","choices":["O(n)","O(n²)","O(log n)","O(1)"],"correct":2,"explanation":"Each comparison halves the remaining search space."},
    {"id":"db1","topic":"Databases","question":"Which join keeps every row from the left table?","choices":["INNER JOIN","CROSS JOIN","RIGHT JOIN","LEFT JOIN"],"correct":3,"explanation":"A left join keeps every left row; missing right values are NULL."},
    {"id":"net1","topic":"Networking","question":"Which transport protocol normally provides reliable ordered byte delivery?","choices":["UDP","IP","TCP","ARP"],"correct":2,"explanation":"TCP uses sequence numbers, acknowledgments and retransmissions."},
    {"id":"math1","topic":"Mathematics","question":"What is the derivative of x²?","choices":["2x","x","x²","2"],"correct":0,"explanation":"The power rule gives d(x^n)/dx = n x^(n-1)."},
]

def digest(s): return hashlib.sha256(s.encode()).hexdigest()

def hash_password(pw,salt=None):
    salt=salt or secrets.token_hex(16)
    result=hashlib.pbkdf2_hmac("sha256",pw.encode(),bytes.fromhex(salt),600000).hex()
    return salt+"$"+result

def check_password(pw,stored):
    return hmac.compare_digest(hash_password(pw,stored.split("$")[0]),stored)

def cookie_value(raw):
    try:
        c=SimpleCookie();c.load(raw or "")
        return c["nexus_session"].value if "nexus_session" in c else ""
    except Exception: return ""

class Platform:
    def __init__(self,store):
        self.store=store
        self.production=os.getenv("NEXUS_PRODUCTION","0")=="1"
        self.lock=threading.RLock()
        self.rate=defaultdict(deque)
        with store.connect() as c:
            c.execute("CREATE TABLE IF NOT EXISTS accounts (id TEXT PRIMARY KEY,email TEXT UNIQUE NOT NULL,name TEXT NOT NULL,password_hash TEXT NOT NULL,public_score INTEGER NOT NULL DEFAULT 0,created_at TEXT NOT NULL)")
            c.execute("CREATE TABLE IF NOT EXISTS sessions (token_hash TEXT PRIMARY KEY,account_id TEXT NOT NULL REFERENCES accounts(id),expires BIGINT NOT NULL)")
            c.execute("CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY,account_id TEXT NOT NULL REFERENCES accounts(id),name TEXT NOT NULL,content TEXT NOT NULL,created_at TEXT NOT NULL)")
            c.execute("CREATE TABLE IF NOT EXISTS threads (id TEXT PRIMARY KEY,account_id TEXT NOT NULL REFERENCES accounts(id),title TEXT NOT NULL,created_at TEXT NOT NULL)")
            c.execute("CREATE TABLE IF NOT EXISTS messages (id TEXT PRIMARY KEY,thread_id TEXT NOT NULL REFERENCES threads(id),role TEXT NOT NULL,content TEXT NOT NULL,sources TEXT NOT NULL,created_at TEXT NOT NULL)")
            store.migrate(c,"messages",{"label":"TEXT NOT NULL DEFAULT ''"})
            c.execute("CREATE TABLE IF NOT EXISTS events (account_id TEXT NOT NULL REFERENCES accounts(id),event_key TEXT NOT NULL,kind TEXT NOT NULL,points INTEGER NOT NULL,topic TEXT NOT NULL,created_at TEXT NOT NULL,PRIMARY KEY(account_id,event_key))")
            c.execute("CREATE TABLE IF NOT EXISTS reports (id TEXT PRIMARY KEY,account_id TEXT NOT NULL REFERENCES accounts(id),kind TEXT NOT NULL,item_id TEXT NOT NULL,reason TEXT NOT NULL,created_at TEXT NOT NULL)")
            store.migrate(c,"reports",{"status":"TEXT NOT NULL DEFAULT 'open'"})
    def throttle(self,key,limit,period):
        t=time.monotonic()
        with self.lock:
            q=self.rate[key]
            while q and q[0]<=t-period:q.popleft()
            if len(q)>=limit:raise Problem(429,"Too many requests. Try again in a moment.")
            q.append(t)
            if len(self.rate)>4000:
                for old in list(self.rate):
                    if not self.rate[old] or self.rate[old][-1]<t-3600:self.rate.pop(old,None)
    def account(self,session,required=False):
        row=None
        if session and len(session)<=128:
            with self.store.connect() as c:
                row=c.execute("SELECT a.* FROM accounts a JOIN sessions s ON s.account_id=a.id WHERE s.token_hash=? AND s.expires>?",(digest(session),int(time.time()))).fetchone()
        if not row and required:raise Problem(401,"Sign in to use your private learning workspace.")
        return dict(row) if row else None
    def public_account(self,a):
        return {k:a[k] for k in ("name","email","public_score","created_at")} if a else None
    def new_session(self,c,uid):
        token=secrets.token_urlsafe(32)
        c.execute("DELETE FROM sessions WHERE expires<=?",(int(time.time()),))
        c.execute("INSERT INTO sessions VALUES(?,?,?)",(digest(token),uid,int(time.time())+7*86400))
        return token
    def cookie(self,token,clear=False):
        return "nexus_session="+token+"; Path=/; HttpOnly; SameSite=Strict; Max-Age="+("0" if clear else "604800")+("; Secure" if self.production else "")
    def register(self,data):
        name=text(data.get("name"),"Display name",40)
        email=text(data.get("email"),"Email",254).casefold()
        pw=data.get("password")
        if not isinstance(pw,str) or not 1<=len(pw)<=128:raise Problem(422,"Invalid password length.")
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+",email) or len(pw)<10: raise Problem(422,"Use a valid email and a password of at least 10 characters.")
        with self.lock,self.store.connect() as c:
            if c.execute("SELECT 1 FROM accounts WHERE email=?",(email,)).fetchone():raise Problem(409,"An account already exists. Sign in instead.")
            uid=str(uuid.uuid4())
            c.execute("INSERT INTO accounts VALUES(?,?,?,?,?,?)",(uid,email,name,hash_password(pw),0,now()))
            token=self.new_session(c,uid)
            return {"account":self.public_account(c.execute("SELECT * FROM accounts WHERE id=?",(uid,)).fetchone())},self.cookie(token)
    def login(self,data):
        email=text(data.get("email"),"Email",254).casefold()
        pw=data.get("password")
        if not isinstance(pw,str) or not 1<=len(pw)<=128:raise Problem(422,"Invalid password length.")
        with self.lock,self.store.connect() as c:
            a=c.execute("SELECT * FROM accounts WHERE email=?",(email,)).fetchone()
            if not a:
                hash_password(pw,"00"*16)
                raise Problem(401,"Email or password is incorrect.")
            if not check_password(pw,a["password_hash"]):raise Problem(401,"Email or password is incorrect.")
            token=self.new_session(c,a["id"])
            return {"account":self.public_account(a)},self.cookie(token)
    def log_event(self,a,key,kind,points,topic=""):
        if not a:return
        with self.lock,self.store.connect() as c:
            c.execute("INSERT INTO events VALUES(?,?,?,?,?,?) ON CONFLICT(account_id,event_key) DO NOTHING",(a["id"],key,kind,points,topic,now()))
    def stats(self,a):
        with self.store.connect() as c:
            rows=[dict(r) for r in c.execute("SELECT * FROM events WHERE account_id=? ORDER BY created_at DESC",(a["id"],))]
        points=sum(r["points"] for r in rows)
        topics={}
        for r in rows:
            if r["topic"]:topics[r["topic"]]=topics.get(r["topic"],0)+1
        badges=[name for threshold,name in [(10,"Curious mind"),(30,"Active learner"),(75,"Knowledge explorer"),(150,"Study champion")] if points>=threshold]
        weak=[]
        for q in QUIZ:
            if any(r["event_key"]=="quiz:"+q["id"] and r["points"]==0 for r in rows):weak.append(q["topic"])
        return {"points":points,"level":1+points//50,"badges":badges,"activity":rows[:20],"topics":topics,"recommended":list(dict.fromkeys(weak)) or ["AI","Data structures"]}
    def leaderboard(self):
        with self.store.connect() as c:
            return [dict(r) for r in c.execute("SELECT a.name,COALESCE(SUM(e.points),0) AS points FROM accounts a LEFT JOIN events e ON a.id=e.account_id WHERE a.public_score=1 GROUP BY a.id,a.name ORDER BY points DESC,a.name LIMIT 20")]
    def documents(self,a):
        with self.store.connect() as c:
            return [{"id":r["id"],"name":r["name"],"characters":len(r["content"]),"created_at":r["created_at"]} for r in c.execute("SELECT * FROM documents WHERE account_id=? ORDER BY created_at DESC",(a["id"],))]
    def add_doc(self,a,data):
        name=text(data.get("name"),"Filename",180).replace("\\","/").split("/")[-1]
        with self.lock,self.store.connect() as c:
            if c.execute("SELECT COUNT(*) FROM documents WHERE account_id=?",(a["id"],)).fetchone()[0]>=20:raise Problem(422,"Maximum 20 documents per account.")
        content=extract(name,data.get("base64"))
        doc_id=str(uuid.uuid4())
        with self.lock,self.store.connect() as c:
            if c.execute("SELECT COUNT(*) FROM documents WHERE account_id=?",(a["id"],)).fetchone()[0]>=20:raise Problem(422,"Maximum 20 documents per account.")
            c.execute("INSERT INTO documents VALUES(?,?,?,?,?)",(doc_id,a["id"],name,content,now()))
        return {"id":doc_id,"name":name,"characters":len(content)}
    def own_thread(self,c,a,tid):
        r=c.execute("SELECT * FROM threads WHERE id=? AND account_id=?",(tid,a["id"])).fetchone()
        if not r:raise Problem(404,"Conversation not found.")
        return r
    def threads(self,a):
        with self.store.connect() as c:return [dict(r) for r in c.execute("SELECT id,title,created_at FROM threads WHERE account_id=? ORDER BY created_at DESC",(a["id"],))]
    def messages(self,a,tid):
        with self.store.connect() as c:
            self.own_thread(c,a,tid)
            return [{**dict(r),"sources":json.loads(r["sources"])} for r in c.execute("SELECT * FROM messages WHERE thread_id=? ORDER BY created_at,id",(tid,))]
    def tutor(self,a,data):
        question=text(data.get("question"),"Question",2500)
        mode=data.get("mode","explain")
        if mode not in ("explain","steps","quiz"):raise Problem(422,"Choose a tutor mode.")
        tid=data.get("thread_id") or str(uuid.uuid4())
        if not isinstance(tid,str) or len(tid)>36:raise Problem(422,"Invalid conversation.")
        with self.lock,self.store.connect() as c:
            if data.get("thread_id"):self.own_thread(c,a,tid)
            else:c.execute("INSERT INTO threads VALUES(?,?,?,?)",(tid,a["id"],question[:80],now()))
            history=[dict(r) for r in c.execute("SELECT * FROM messages WHERE thread_id=? ORDER BY created_at DESC LIMIT 6",(tid,))]
            docs=[dict(r) for r in c.execute("SELECT * FROM documents WHERE account_id=?",(a["id"],))]
        prior=" ".join(r["content"] for r in history if r["role"]=="user")[:1200]
        sources=retrieve(question,docs,prior)
        instructions={"explain":"Explain clearly, give an example and state uncertainty.","steps":"Explain step by step, then check the result.","quiz":"Create a short practice question with an answer and explanation."}[mode]
        context="\n".join(f"[{i+1}] {s['excerpt'][:450]}" for i,s in enumerate(sources))[:1400]
        provider=ai_provider()
        enabled=provider != "reference" and not (provider == "groq" and sources)
        if enabled:
            try:
                from .ai import tutor_model
                answer=tutor_model(question,instructions,prior,context)
                label="Groq AI (current question only)" if provider == "groq" else "Local generated answer"
            except ModelUnavailable:
                if provider == "groq":
                    raise Problem(503,"Cloud AI is busy or unavailable. Please try again later.") from None
                enabled=False
        if not enabled:
            if sources:
                answer="Retrieved study material (not an AI-generated explanation):\n\n"+"\n\n".join(f"[{i+1}] {s['excerpt']}" for i,s in enumerate(sources))
                label="Reference retrieval"
            else:
                try:
                    from .knowledge import KNOWLEDGE
                    from .ai import normalize
                    answer=KNOWLEDGE.get(normalize(question))
                    if not answer:raise ModelUnavailable("No reference")
                    label="Built-in reference"
                except ModelUnavailable:
                    answer="I couldn't find a relevant reference. Upload a text/PDF note or contact the administrator about AI generation. You can also ask the community."
                    label="No reference available"
        with self.lock,self.store.connect() as c:
            self.own_thread(c,a,tid)
            stamp=datetime.fromisoformat(now())
            for offset,(role,content,src) in enumerate([("user",question,[]),("assistant",answer,sources)]):
                c.execute("INSERT INTO messages(id,thread_id,role,content,sources,created_at,label) VALUES(?,?,?,?,?,?,?)",(str(uuid.uuid4()),tid,role,content,json.dumps(src),(stamp+timedelta(microseconds=offset)).isoformat(),label if role=="assistant" else ""))
        self.log_event(a,"tutor:"+tid,"Tutor session",5)
        terms=[w for w in words(question) if w not in ("more","example","steps","again","summarize")]
        if not terms:terms=[w for w in words(prior) if w not in ("more","example","steps","again")]
        topic=" ".join(terms[:3]) or "this topic"
        suggestions=[f"Give a worked example of {topic}.",f"What are common mistakes with {topic}?",f"Quiz me on {topic}."]
        return {"thread_id":tid,"answer":answer,"sources":sources,"label":label,"suggestions":suggestions}
    def route(self,method,path,data,session,guest,peer="local"):
        parts=path.strip("/").split("/")
        a=self.account(session)
        token=a["id"] if a else guest
        if method=="POST":
            self.throttle("writes:"+peer,120,60)
            if path in ("/auth/register","/auth/login"):
                self.throttle("auth:"+peer,8,60)
                return self.register(data) if path.endswith("register") else self.login(data)
            if path=="/auth/logout":
                with self.store.connect() as c:c.execute("DELETE FROM sessions WHERE token_hash=?",(digest(session),))
                return {"ok":True},self.cookie("",True)
        if path=="/auth/me" and method=="GET":return {"account":self.public_account(a)},None
        if path=="/health" and method=="GET":return {**self.store.health(),"production":self.production},None
        if path=="/doubts" and method=="GET":return self.store.questions(token),None
        if len(parts)==2 and parts[0]=="answers" and method=="GET":return self.store.answers(parts[1],token),None
        if path=="/leaderboard" and method=="GET":return self.leaderboard(),None
        if method=="POST":
            if self.production and not a:raise Problem(401,"Sign in before posting.")
            if path=="/doubts":
                q=self.store.post(data,token)
                if q.get("id"):self.log_event(a,"question:"+q["id"],"Asked question",5,q["subject"])
                return q,None
            if path=="/answers":
                r=self.store.reply(data,token);self.log_event(a,"answer:"+r["id"],"Community answer",10)
                return r,None
            if len(parts)==2 and parts[0]=="auto-answer":
                self.throttle("ai:"+peer,8,60)
                return self.store.ai_answer(parts[1],token),None
            if len(parts)==3 and parts[0]=="votes":return self.store.vote(parts[1],parts[2],token),None
            if len(parts)==3 and parts[0]=="accept":return self.store.accept(parts[1],parts[2],token),None
        a=self.account(session,True)
        if path=="/profile" and method=="GET":return self.stats(a),None
        if path=="/profile/visibility" and method=="POST":
            if not isinstance(data.get("public"),bool):raise Problem(422,"Choose a visibility setting.")
            with self.store.connect() as c:c.execute("UPDATE accounts SET public_score=? WHERE id=?",(int(data["public"]),a["id"]))
            return {"ok":True},None
        if path=="/documents":
            if method=="GET":return self.documents(a),None
            if method=="POST":return self.add_doc(a,data),None
        if path=="/documents/delete" and method=="POST":
            with self.store.connect() as c:c.execute("DELETE FROM documents WHERE id=? AND account_id=?",(data.get("id"),a["id"]))
            return {"ok":True},None
        if path=="/threads" and method=="GET":return self.threads(a),None
        if len(parts)==2 and parts[0]=="threads" and method=="GET":return self.messages(a,parts[1]),None
        if path=="/threads/delete" and method=="POST":
            with self.lock,self.store.connect() as c:
                tid=data.get("id");self.own_thread(c,a,tid)
                c.execute("DELETE FROM messages WHERE thread_id=?",(tid,));c.execute("DELETE FROM threads WHERE id=?",(tid,))
            return {"ok":True},None
        if path=="/tutor" and method=="POST":
            self.throttle("ai:"+peer,8,60)
            return self.tutor(a,data),None
        if path=="/quiz" and method=="GET":return [{k:v for k,v in q.items() if k not in ("correct","explanation")} for q in QUIZ],None
        if path=="/quiz/submit" and method=="POST":
            q=next((q for q in QUIZ if q["id"]==data.get("id")),None);choice=data.get("choice")
            if q is None or type(choice) is not int or not 0<=choice<len(q["choices"]):raise Problem(422,"Invalid quiz response.")
            correct=choice==q["correct"]
            self.log_event(a,"quiz:"+q["id"],"Quiz attempt",15 if correct else 0,q["topic"])
            return {"correct":correct,"correct_choice":q["correct"],"explanation":q["explanation"]},None
        if path=="/reports" and method=="POST":
            kind=data.get("kind");item=text(data.get("id"),"Item ID",36);reason=text(data.get("reason"),"Reason",500)
            if kind not in ("question","answer"):raise Problem(422,"Invalid report type.")
            with self.store.connect() as c:
                self.store.require(c,"doubts" if kind=="question" else "answers",item)
                c.execute("INSERT INTO reports(id,account_id,kind,item_id,reason,created_at) VALUES(?,?,?,?,?,?)",(str(uuid.uuid4()),a["id"],kind,item,reason,now()))
            return {"ok":True},None
        raise Problem(404,"Not found.")
