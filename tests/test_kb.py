import unittest
from pathlib import Path

from supportbot.kb import KnowledgeBase, tokenize

KB_DIR = Path(__file__).resolve().parent.parent / "kb"


class KnowledgeBaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.from_dir(KB_DIR)

    def top(self, query):
        hits = self.kb.search(query, k=1, min_score=1.0)
        return hits[0][0].id if hits else None

    def test_loads_chunks_with_ids(self):
        self.assertGreater(len(self.kb.chunks), 10)
        self.assertIsNotNone(self.kb.get("rechnung.md#Rechnung ansehen"))

    def test_finds_invoice(self):
        self.assertEqual(self.top("Wo finde ich meine Rechnung?"), "rechnung.md#Rechnung ansehen")

    def test_finds_puk(self):
        self.assertTrue(self.top("Ich habe meinen PUK vergessen").startswith("sim.md"))

    def test_finds_roaming_outside_eu(self):
        self.assertEqual(self.top("Was kostet Roaming in der Türkei?"), "roaming.md#Roaming außerhalb der EU")

    def test_unrelated_question_has_no_hits(self):
        self.assertEqual(self.kb.search("Wie wird das Wetter morgen?", min_score=1.0), [])

    def test_tokenize_drops_stopwords_and_stems(self):
        self.assertEqual(tokenize("Die Rechnungen"), ["rechnu"])


if __name__ == "__main__":
    unittest.main()
