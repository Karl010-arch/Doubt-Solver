"""Storage and business logic shared by the FastAPI and zero-install servers."""
import hashlib
import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .ai import ModelUnavailable, ai_provider, generate_answer, similar_question


class Problem(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def text(value, name, length, required=True):
    if not isinstance(value, str):
        raise Problem(422, f"{name} must be text.")
    value = value.strip()
    if (required and not value) or len(value) > length:
        raise Problem(422, f"{name} must contain {'1' if required else '0'}–{length} characters.")
    return value


def identity(token, required=False):
    if not token:
        if required:
            raise Problem(401, "A browser identity is required. Refresh the page.")
        return ""
    try:
        parsed = uuid.UUID(token)
        if parsed.version != 4:
            raise ValueError
    except (ValueError, AttributeError, TypeError):
        raise Problem(422, "Invalid browser identity.")
    return hashlib.sha256(str(parsed).encode()).hexdigest()


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.write_lock = threading.RLock()
        self.ai_lock = threading.Lock()
        with self.connect() as c:
            c.execute("CREATE TABLE IF NOT EXISTS doubts (id TEXT PRIMARY KEY, question TEXT NOT NULL, subject TEXT NOT NULL)")
            c.execute("CREATE TABLE IF NOT EXISTS answers (id TEXT PRIMARY KEY, doubt_id TEXT NOT NULL REFERENCES doubts(id), content TEXT NOT NULL, votes INTEGER NOT NULL DEFAULT 0, is_ai INTEGER NOT NULL DEFAULT 0, source TEXT NOT NULL)")
            self.migrate(c, "doubts", {"details": "TEXT NOT NULL DEFAULT ''", "tags": "TEXT NOT NULL DEFAULT '[]'", "created_at": "TEXT NOT NULL DEFAULT ''", "owner": "TEXT NOT NULL DEFAULT ''", "accepted_answer_id": "TEXT"})
            self.migrate(c, "answers", {"created_at": "TEXT NOT NULL DEFAULT ''"})
            c.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_ai_answer ON answers(doubt_id) WHERE is_ai=1")
            c.execute("CREATE INDEX IF NOT EXISTS answer_question ON answers(doubt_id)")
            c.execute("CREATE TABLE IF NOT EXISTS question_votes (item_id TEXT REFERENCES doubts(id), voter TEXT, PRIMARY KEY(item_id,voter))")
            c.execute("CREATE TABLE IF NOT EXISTS answer_votes (item_id TEXT REFERENCES answers(id), voter TEXT, PRIMARY KEY(item_id,voter))")

    @staticmethod
    def migrate(conn, table, columns):
        existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
        for column, definition in columns.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def require(c, table, item):
        row = c.execute(f"SELECT * FROM {table} WHERE id=?", (item,)).fetchone()
        if row is None:
            raise Problem(404, "Question or answer not found.")
        return row

    @staticmethod
    def question_dict(c, r, voter):
        d = dict(r)
        d["can_accept"] = bool(voter and d.pop("owner") == voter)
        d.pop("owner", None)
        d["tags"] = json.loads(d["tags"])
        d["votes"] = c.execute("SELECT COUNT(*) FROM question_votes WHERE item_id=?", (r["id"],)).fetchone()[0]
        d["answer_count"] = c.execute("SELECT COUNT(*) FROM answers WHERE doubt_id=?", (r["id"],)).fetchone()[0]
        d["user_vote"] = bool(voter and c.execute("SELECT 1 FROM question_votes WHERE item_id=? AND voter=?", (r["id"],voter)).fetchone())
        return d

    @staticmethod
    def answer_dict(c, r, voter):
        a = dict(r)
        a["is_ai"] = bool(a["is_ai"])
        a["votes"] += c.execute("SELECT COUNT(*) FROM answer_votes WHERE item_id=?", (r["id"],)).fetchone()[0]
        a["user_vote"] = bool(voter and c.execute("SELECT 1 FROM answer_votes WHERE item_id=? AND voter=?", (r["id"],voter)).fetchone())
        return a

    def questions(self, token=""):
        voter = identity(token)
        with self.connect() as c:
            return [self.question_dict(c,r,voter) for r in c.execute("SELECT * FROM doubts ORDER BY created_at DESC, id DESC")]

    def post(self, data, token=""):
        voter = identity(token)
        q = text(data.get("question"), "Question", 1200)
        subject = text(data.get("subject"), "Subject", 100)
        details = text(data.get("details", ""), "Details", 5000, False)
        tags = data.get("tags", [])
        if not isinstance(tags, list) or len(tags) > 5:
            raise Problem(422, "Use at most five tags.")
        tags = list(dict.fromkeys(text(x, "Tag", 32).lower() for x in tags))
        force = data.get("force", False)
        if not isinstance(force, bool):
            raise Problem(422, "Invalid duplicate override.")
        with self.write_lock, self.connect() as c:
            if not force:
                existing = [dict(r) for r in c.execute("SELECT id,question,subject FROM doubts")]
                duplicate = similar_question(q, subject, existing)
                if duplicate:
                    return {"status":"duplicate", "existing_doubt":self.question_dict(c,self.require(c,"doubts",duplicate["id"]),voter)}
            qid = str(uuid.uuid4())
            c.execute("INSERT INTO doubts(id,question,subject,details,tags,created_at,owner) VALUES(?,?,?,?,?,?,?)", (qid,q,subject,details,json.dumps(tags),now(),voter))
            return self.question_dict(c,self.require(c,"doubts",qid),voter)

    def answers(self, qid, token=""):
        voter = identity(token)
        with self.connect() as c:
            question = self.require(c,"doubts",qid)
            result = [self.answer_dict(c,r,voter) for r in c.execute("SELECT * FROM answers WHERE doubt_id=? ORDER BY created_at, id",(qid,))]
            return sorted(result,key=lambda a:(a["id"] == question["accepted_answer_id"],a["votes"]),reverse=True)

    def _insert_answer(self,c,qid,content,ai,source,voter):
        aid = str(uuid.uuid4())
        c.execute("INSERT INTO answers(id,doubt_id,content,is_ai,source,created_at) VALUES(?,?,?,?,?,?)", (aid,qid,content,ai,source,now()))
        return self.answer_dict(c,self.require(c,"answers",aid),voter)

    def reply(self,data,token=""):
        voter = identity(token)
        qid = text(data.get("doubt_id"),"Question ID",36)
        content = text(data.get("content"),"Answer",5000)
        with self.write_lock,self.connect() as c:
            self.require(c,"doubts",qid)
            return self._insert_answer(c,qid,content,False,"Community",voter)

    def ai_answer(self,qid,token=""):
        voter = identity(token)
        with self.ai_lock:
            with self.connect() as c:
                q = dict(self.require(c,"doubts",qid))
                existing = c.execute("SELECT * FROM answers WHERE doubt_id=? AND is_ai=1",(qid,)).fetchone()
                if existing:
                    return self.answer_dict(c,existing,voter)
            try:
                content,source = generate_answer(q["question"], q["subject"], q["details"])
            except ModelUnavailable as e:
                raise Problem(503,str(e)) from e
            with self.write_lock,self.connect() as c:
                existing = c.execute("SELECT * FROM answers WHERE doubt_id=? AND is_ai=1",(qid,)).fetchone()
                if existing:
                    return self.answer_dict(c,existing,voter)
                return self._insert_answer(c,qid,content,True,source,voter)

    def vote(self,kind,item,token):
        voter = identity(token,True)
        if kind not in ("question","answer"):
            raise Problem(404,"Unknown vote type.")
        table, votes = ("doubts","question_votes") if kind=="question" else ("answers","answer_votes")
        with self.write_lock,self.connect() as c:
            self.require(c,table,item)
            found = c.execute(f"SELECT 1 FROM {votes} WHERE item_id=? AND voter=?",(item,voter)).fetchone()
            if found:
                c.execute(f"DELETE FROM {votes} WHERE item_id=? AND voter=?",(item,voter))
            else:
                c.execute(f"INSERT INTO {votes} VALUES(?,?)",(item,voter))
            row = self.require(c,table,item)
            return self.question_dict(c,row,voter) if kind=="question" else self.answer_dict(c,row,voter)

    def accept(self,qid,aid,token):
        voter = identity(token,True)
        with self.write_lock,self.connect() as c:
            q = self.require(c,"doubts",qid)
            if q["owner"] != voter:
                raise Problem(403,"Only the original question author can mark an answer accepted.")
            a = self.require(c,"answers",aid)
            if a["doubt_id"] != qid:
                raise Problem(422,"This answer belongs to another question.")
            accepted = None if q["accepted_answer_id"] == aid else aid
            c.execute("UPDATE doubts SET accepted_answer_id=? WHERE id=?",(accepted,qid))
            return self.question_dict(c,self.require(c,"doubts",qid),voter)

    def health(self):
        provider = ai_provider()
        return {"status":"ok","ai_enabled":provider != "reference","ai_provider":provider}
