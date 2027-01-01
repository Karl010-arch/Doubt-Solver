import base64
import http.cookiejar
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request,build_opener,HTTPCookieProcessor
from urllib.error import HTTPError
from backend.store import Store
from backend.platform import Platform
from run import create_server

class NexusTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.store=Store(Path(temp.name)/"test.db")
        self.env=patch.dict(os.environ,{"DOUBT_AI":"0","NEXUS_PRODUCTION":"0"})
        self.env.start();self.addCleanup(self.env.stop)
        self.server=create_server(self.store,0)
        worker=threading.Thread(target=self.server.serve_forever,daemon=True);worker.start()
        self.addCleanup(self.server.server_close);self.addCleanup(self.server.shutdown)
        self.url=f"http://127.0.0.1:{self.server.server_port}"
        self.a=build_opener(HTTPCookieProcessor(http.cookiejar.CookieJar()))
        self.b=build_opener(HTTPCookieProcessor(http.cookiejar.CookieJar()))
    def req(self,client,path,body=None,headers=None):
        h={"Content-Type":"application/json"};h.update(headers or {})
        with client.open(Request(self.url+path,data=json.dumps(body).encode() if body is not None else None,headers=h),timeout=10) as res:
            return json.loads(res.read())
    def register(self,client,email,name):
        return self.req(client,"/auth/register",{"email":email,"name":name,"password":"strong-test-password"})
    def test_auth_session_and_logout(self):
        r=self.register(self.a,"a@example.test","Alpha")
        self.assertNotIn("password_hash",r["account"])
        self.assertNotIn("id",r["account"])
        self.assertEqual(self.req(self.a,"/auth/me")["account"]["name"],"Alpha")
        with self.store.connect() as c:
            a=c.execute("SELECT * FROM accounts").fetchone()
            self.assertNotEqual(a["password_hash"],"strong-test-password")
        self.req(self.a,"/auth/logout",{})
        self.assertIsNone(self.req(self.a,"/auth/me")["account"])
        with self.assertRaises(HTTPError) as err:self.req(self.a,"/auth/login",{"email":"a@example.test","password":"wrong"})
        self.assertEqual(err.exception.code,401)
        self.req(self.a,"/auth/login",{"email":"a@example.test","password":"strong-test-password"})
        self.assertEqual(self.req(self.a,"/auth/me")["account"]["name"],"Alpha")
    def test_private_documents_and_memory(self):
        self.register(self.a,"a@example.test","Alpha")
        self.register(self.b,"b@example.test","Beta")
        data={"name":"course.txt","base64":base64.b64encode(b"Binary search halves the interval each iteration. Complexity is logarithmic.").decode()}
        d=self.req(self.a,"/documents",data)
        self.assertEqual(len(self.req(self.a,"/documents")),1)
        self.assertEqual(self.req(self.b,"/documents"),[])
        result=self.req(self.a,"/tutor",{"question":"How does binary search work?","mode":"steps"})
        self.assertEqual(result["sources"][0]["name"],"course.txt")
        tid=result["thread_id"]
        result2=self.req(self.a,"/tutor",{"question":"Explain more","thread_id":tid,"mode":"explain"})
        self.assertTrue(result2["sources"])
        messages=self.req(self.a,"/threads/"+tid)
        self.assertEqual(len(messages),4)
        self.assertEqual(messages[1]["label"],"Reference retrieval")
        with self.assertRaises(HTTPError) as err:self.req(self.b,"/threads/"+tid)
        self.assertEqual(err.exception.code,404)
        self.req(self.b,"/documents/delete",{"id":d["id"]})
        self.assertEqual(len(self.req(self.a,"/documents")),1)
    def test_progress_and_privacy(self):
        self.register(self.a,"a@example.test","Alpha")
        quiz=self.req(self.a,"/quiz")
        self.assertNotIn("correct",quiz[0])
        self.assertTrue(self.req(self.a,"/quiz/submit",{"id":"ai1","choice":1})["correct"])
        self.req(self.a,"/quiz/submit",{"id":"ai1","choice":1})
        self.assertEqual(self.req(self.a,"/profile")["points"],15)
        self.assertEqual(self.req(self.b,"/leaderboard"),[])
        self.req(self.a,"/profile/visibility",{"public":True})
        self.assertEqual(self.req(self.b,"/leaderboard"),[{"name":"Alpha","points":15}])
        q=self.req(self.a,"/doubts",{"question":"What is an array?","subject":"Programming"})
        self.assertTrue(q["can_accept"])
        self.assertFalse(self.req(self.b,"/doubts")[0]["can_accept"])
        self.req(self.a,"/reports",{"kind":"question","id":q["id"],"reason":"Test report"})
        self.assertEqual(self.req(self.a,"/profile")["points"],20)
    def test_origin_and_unauthenticated(self):
        with self.assertRaises(HTTPError) as e:self.req(self.a,"/documents")
        self.assertEqual(e.exception.code,401)
        with self.assertRaises(HTTPError) as e:self.req(self.a,"/auth/login",{"email":"x","password":"x"},{"Origin":"https://untrusted.example"})
        self.assertEqual(e.exception.code,403)

if __name__=="__main__":unittest.main()
