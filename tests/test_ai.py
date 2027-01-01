import os
import unittest
from unittest.mock import patch
from backend.ai import generate_answer, similar_question, ModelUnavailable

class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"DOUBT_AI": "0"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_known_answer(self):
        text, source = generate_answer("What is AI?")
        self.assertIn("Artificial Intelligence", text)
        self.assertEqual(source, "Built-in reference")

    def test_unknown_does_not_fake_answer(self):
        with self.assertRaises(ModelUnavailable):
            generate_answer("Explain the halting problem")

    def test_duplicates_are_subject_scoped(self):
        doubt = {"id": "1", "question": "What is AI?", "subject": "Computer Science"}
        self.assertEqual(similar_question("what is ai", "computer science", [doubt]), doubt)
        self.assertIsNone(similar_question("what is ai", "Mathematics", [doubt]))
        self.assertIsNone(similar_question("How does a motor work?", "computer science", [doubt]))

if __name__ == "__main__":
    unittest.main()


