import json
import os
import unittest
from collections import deque
from unittest.mock import patch, MagicMock
from urllib.error import HTTPError
from backend.ai import ai_provider, generate_answer, tutor_model, ModelUnavailable

class GroqTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"DOUBT_AI_PROVIDER":"groq","DOUBT_AI":"0","GROQ_API_KEY":"test-not-a-real-key","GROQ_MODEL":"openai/gpt-oss-20b","GROQ_MAX_PER_MINUTE":"10","GROQ_MAX_PER_DAY":"200"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.calls=patch("backend.ai._cloud_calls",deque())
        self.calls.start()
        self.addCleanup(self.calls.stop)
        self.network=patch("backend.ai.urlopen")
        self.urlopen=self.network.start()
        self.addCleanup(self.network.stop)
        self.urlopen.return_value.__enter__.return_value.read.return_value=json.dumps({"choices":[{"message":{"content":"A test explanation."}}]}).encode()

    def test_public_question(self):
        self.assertEqual(ai_provider(),"groq")
        self.assertEqual(generate_answer("Explain quantum tunneling","Physics"),("A test explanation.","Groq AI"))
        req=self.urlopen.call_args.args[0]
        self.assertEqual(req.full_url,"https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(req.get_header("Authorization"),"Bearer test-not-a-real-key")
        self.assertIn("quantum tunneling",json.loads(req.data)["messages"][1]["content"])

    def test_tutor_keeps_private_data_local(self):
        tutor_model("Current question","Explain","PRIVATE HISTORY","PRIVATE NOTES")
        body=self.urlopen.call_args.args[0].data.decode()
        self.assertIn("Current question",body)
        self.assertNotIn("PRIVATE",body)

    def test_reference_skips_network(self):
        self.assertEqual(generate_answer("What is AI?")[1],"Built-in reference")
        self.urlopen.assert_not_called()

    def test_rate_limit(self):
        with patch.dict(os.environ,{"GROQ_MAX_PER_MINUTE":"1"}):
            generate_answer("Explain gravity")
            with self.assertRaisesRegex(ModelUnavailable,"usage limit"):
                generate_answer("Explain magnetism")
        self.assertEqual(self.urlopen.call_count,1)

    def test_quota_error(self):
        self.urlopen.side_effect=HTTPError("https://api.groq.com",429,"quota",{},None)
        with self.assertRaisesRegex(ModelUnavailable,"quota"):
            generate_answer("Explain gravity")

    def test_missing_key_falls_back(self):
        with patch.dict(os.environ,{"GROQ_API_KEY":""}):
            self.assertEqual(ai_provider(),"reference")
            with self.assertRaises(ModelUnavailable):
                generate_answer("Explain gravity")
        self.urlopen.assert_not_called()
