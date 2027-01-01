import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4
from unittest.mock import patch
from backend.store import Store, Problem
from run import create_server

class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/"test.db"
        self.store=Store(self.path)
        self.owner=str(uuid4())
        self.other=str(uuid4())
        p=patch.dict(os.environ,{"DOUBT_AI":"0"})
        p.start(); self.addCleanup(p.stop)
        self.q=self.store.post({"question":"What is AI?","subject":"CS","tags":["ML"]},self.owner)

    def test_post_duplicate_force_persistence(self):
        self.assertEqual(self.q["tags"],["ml"])
        self.assertNotIn("owner",self.q)
        self.assertTrue(self.q["can_accept"])
        d=self.store.post({"question":"what is ai","subject":"cs"},self.other)
        self.assertEqual(d["existing_doubt"]["id"],self.q["id"])
        self.assertFalse(d["existing_doubt"]["can_accept"])
        self.store.post({"question":"what is ai","subject":"cs","force":True},self.other)
        self.assertEqual(len(Store(self.path).questions()),2)

    def test_votes_answer_and_accept(self):
        qid=self.q["id"]
        self.assertEqual(self.store.vote("question",qid,self.owner)["votes"],1)
        self.assertEqual(self.store.vote("question",qid,self.owner)["votes"],0)
        self.assertEqual(self.store.vote("question",qid,self.other)["votes"],1)
        a=self.store.reply({"doubt_id":qid,"content":"An answer","is_ai":True},self.other)
        self.assertFalse(a["is_ai"])
        self.assertEqual(self.store.vote("answer",a["id"],self.owner)["votes"],1)
        with self.assertRaises(Problem) as err:self.store.accept(qid,a["id"],self.other)
        self.assertEqual(err.exception.status,403)
        self.assertEqual(self.store.accept(qid,a["id"],self.owner)["accepted_answer_id"],a["id"])
        self.assertEqual(self.store.questions()[0]["answer_count"],1)
        self.assertIsNone(self.store.accept(qid,a["id"],self.owner)["accepted_answer_id"])

    def test_ai_reference_and_error(self):
        qid=self.q["id"]
        a=self.store.ai_answer(qid,self.owner)
        self.assertTrue(a["is_ai"])
        self.assertEqual(a["id"],self.store.ai_answer(qid,self.other)["id"])
        q=self.store.post({"question":"What is the halting problem?","subject":"CS"},self.owner)
        with self.assertRaises(Problem) as err:self.store.ai_answer(q["id"],self.owner)
        self.assertEqual(err.exception.status,503)

    def test_invalid_data(self):
        with self.assertRaises(Problem):self.store.post({"question":" ","subject":"CS"},self.owner)
        with self.assertRaises(Problem):self.store.vote("answer","missing",self.owner)
        with self.assertRaises(Problem):self.store.post({"question":"Okay","subject":"CS","tags":[""]},self.owner)

    def test_http_integration(self):
        server=create_server(self.store,0)
        worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        url=f"http://127.0.0.1:{server.server_port}"
        def req(path,body=None):
            request=Request(url+path,data=json.dumps(body).encode() if body is not None else None,headers={"Content-Type":"application/json","X-Client-ID":self.owner})
            with urlopen(request,timeout=5) as res:return res.status,res.read()
        self.assertIn(b"DoubtSpace",req("/")[1])
        self.assertIn(b"function render",req("/static/app.js")[1])
        self.assertEqual(req("/health")[0],200)
        q=json.loads(req("/doubts",{"question":"Explain recursion","subject":"Programming","details":"Example please","tags":["code"]})[1])
        self.assertEqual(q["details"],"Example please")
        qid=q["id"]
        self.assertEqual(json.loads(req("/votes/question/"+qid,{})[1])["votes"],1)
        a=json.loads(req("/answers",{"doubt_id":qid,"content":"A function calls itself."})[1])
        self.assertEqual(json.loads(req("/accept/"+qid+"/"+a["id"],{})[1])["accepted_answer_id"],a["id"])
        self.assertEqual(len(json.loads(req("/answers/"+qid)[1])),1)
        with self.assertRaises(HTTPError) as err:req("/auto-answer/"+qid,{})
        self.assertEqual(err.exception.code,503)

if __name__=="__main__":unittest.main()
