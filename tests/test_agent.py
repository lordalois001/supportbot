import json
import tempfile
import unittest
from pathlib import Path

from supportbot.agent import HUMAN_REQUEST, Agent, is_upset, parse_llm_json
from supportbot.kb import KnowledgeBase
from supportbot.llm import LLMError

KB_DIR = Path(__file__).resolve().parent.parent / "kb"


class FakeLLM:
    """Returns canned replies and records the calls."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, system, messages):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)


def answer(text="Im Portal.", sources=None, confidence=0.9):
    return {"action": "answer", "text": text, "sources": sources or [], "confidence": confidence}


class AgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KnowledgeBase.from_dir(KB_DIR)

    def agent(self, *replies, **kw):
        llm = FakeLLM(*replies)
        return Agent(llm, self.kb, **kw), llm

    def test_answer_with_valid_source(self):
        a, llm = self.agent(answer(sources=["rechnung.md#Rechnung ansehen"]))
        r = a.handle("Wo finde ich meine Rechnung?")
        self.assertEqual(r.kind, "answer")
        self.assertEqual(r.sources, ["rechnung.md#Rechnung ansehen"])
        self.assertEqual(len(llm.calls), 1)
        self.assertIn("KONTEXT", llm.calls[0][-1]["content"])

    def test_invalid_source_falls_back_to_top_hit(self):
        a, _ = self.agent(answer(sources=["erfunden.md#X"]))
        r = a.handle("Wo finde ich meine Rechnung?")
        self.assertEqual(r.kind, "answer")
        self.assertEqual(r.sources, ["rechnung.md#Rechnung ansehen"])

    def test_json_inside_prose_is_parsed(self):
        text = "Klar! " + json.dumps(answer()) + " Viel Erfolg."
        a, _ = self.agent(text)
        self.assertEqual(a.handle("Wo finde ich meine Rechnung?").kind, "answer")

    def test_invalid_json_is_retried_once(self):
        a, llm = self.agent("Das weiß ich nicht genau", answer())
        r = a.handle("Wo finde ich meine Rechnung?")
        self.assertEqual(r.kind, "answer")
        self.assertEqual(len(llm.calls), 2)

    def test_invalid_json_twice_escalates(self):
        a, _ = self.agent("blabla", "noch mehr blabla")
        r = a.handle("Wo finde ich meine Rechnung?")
        self.assertEqual((r.kind, r.reason), ("escalate", "llm_invalid_output"))

    def test_low_confidence_escalates(self):
        a, _ = self.agent(answer(confidence=0.2))
        r = a.handle("Wo finde ich meine Rechnung?")
        self.assertEqual((r.kind, r.reason), ("escalate", "low_confidence"))

    def test_llm_can_escalate_with_summary(self):
        a, _ = self.agent({"action": "escalate", "reason": "Sonderfall", "summary": "Kunde will Rückerstattung"})
        r = a.handle("Meine Rechnung ist zu hoch")
        self.assertEqual(r.reason, "Sonderfall")
        self.assertEqual(r.handoff["summary"], "Kunde will Rückerstattung")

    def test_human_request_escalates_without_llm(self):
        a, llm = self.agent()
        r = a.handle("Ich möchte mit einem Mitarbeiter sprechen")
        self.assertEqual((r.kind, r.reason), ("escalate", "customer_requested_human"))
        self.assertEqual(llm.calls, [])

    def test_upset_customer_escalates_without_llm(self):
        a, llm = self.agent()
        r = a.handle("Das ist eine Frechheit, meine Rechnung ist falsch!")
        self.assertEqual(r.reason, "customer_upset")
        self.assertEqual(llm.calls, [])

    def test_out_of_knowledge_escalates_without_llm(self):
        a, llm = self.agent()
        r = a.handle("Wie wird das Wetter morgen?")
        self.assertEqual(r.reason, "out_of_knowledge")
        self.assertEqual(llm.calls, [])

    def test_greeting_is_smalltalk(self):
        a, llm = self.agent()
        self.assertEqual(a.handle("Hallo!").kind, "smalltalk")
        self.assertEqual(llm.calls, [])

    def test_llm_error_escalates(self):
        a, _ = self.agent(LLMError("Ollama läuft nicht"))
        r = a.handle("Wo finde ich meine Rechnung?")
        self.assertEqual((r.kind, r.reason), ("escalate", "llm_error"))
        self.assertIn("Ollama", r.handoff["note"])

    def test_handoff_file_is_written_with_transcript(self):
        with tempfile.TemporaryDirectory() as d:
            a, _ = self.agent(answer(), handoff_dir=d)
            a.handle("Wo finde ich meine Rechnung?")
            a.handle("Ich will einen Mitarbeiter")
            files = list(Path(d).glob("handoff_*.json"))
            self.assertEqual(len(files), 1)
            data = json.loads(files[0].read_text(encoding="utf-8"))
            self.assertEqual(data["reason"], "customer_requested_human")
            self.assertEqual(len(data["transcript"]), 3)  # user, bot, user (without the handoff text)
            self.assertIn("Rechnung", data["summary"])

    def test_followup_uses_previous_message_for_retrieval(self):
        a, llm = self.agent(answer(), answer())
        a.handle("Wo finde ich meine Rechnung?")
        r = a.handle("Und wie ändere ich die Zahlungsart dafür?")
        self.assertEqual(r.kind, "answer")
        # the second call includes the history
        self.assertGreater(len(llm.calls[1]), 1)
        self.assertEqual(llm.calls[1][0]["role"], "user")


    def test_malformed_sources_do_not_crash(self):
        for bad in (5, "rechnung.md#Rechnung ansehen", [{"id": "a"}], [["x"]], None):
            a, _ = self.agent({**answer(), "sources": bad})
            r = a.handle("Wo finde ich meine Rechnung?")
            self.assertEqual((r.kind, r.sources), ("answer", ["rechnung.md#Rechnung ansehen"]), bad)

    def test_unusable_confidence_escalates(self):
        for bad in (None, "nan", float("nan"), float("inf"), 20, -1, True, "hoch"):
            a, _ = self.agent(answer(confidence=bad))
            r = a.handle("Wo finde ich meine Rechnung?")
            self.assertEqual(r.reason, "low_confidence", bad)

    def test_missing_confidence_escalates(self):
        a, _ = self.agent({"action": "answer", "text": "x"})
        self.assertEqual(a.handle("Wo finde ich meine Rechnung?").reason, "low_confidence")

    def test_unrelated_followup_does_not_reach_llm(self):
        for question in ("Wie wird das Wetter morgen?", "Kannst du mir eine Pizza bestellen?"):
            a, llm = self.agent(answer())
            a.handle("Wo finde ich meine Rechnung?")
            self.assertEqual(a.handle(question).reason, "out_of_knowledge", question)
            self.assertEqual(len(llm.calls), 1)

    def test_real_followup_still_finds_context(self):
        for question in ("Und wie lange?", "Wie lange gibt es die?"):
            a, _ = self.agent(answer(), answer())
            a.handle("Wo finde ich meine Rechnung?")
            a.handle("Danke")
            self.assertEqual(a.handle(question).kind, "answer", question)

    def test_everyday_phrases_are_smalltalk(self):
        for text in ("ok", "Super, danke!", "Grüß Gott", "Hallo zusammen", "Alles klar, danke"):
            a, llm = self.agent()
            self.assertEqual(a.handle(text).kind, "smalltalk", text)
            self.assertEqual(llm.calls, [])

    def test_smalltalk_reply_fits_the_message(self):
        a, _ = self.agent()
        self.assertIn("Tschüss", a.handle("Danke, tschüss!").text)
        self.assertIn("Gern", a.handle("Danke").text)
        self.assertIn("Hallo", a.handle("Servus").text)


class HelperTests(unittest.TestCase):
    def test_human_request_phrases(self):
        for text in ("Ich will einen echten Menschen", "Gib mir einen richtigen Menschen",
                     "Kann ich mit jemandem reden?", "Ich will mit wem telefonieren"):
            self.assertTrue(HUMAN_REQUEST.search(text), text)
        self.assertFalse(HUMAN_REQUEST.search("Sind Menschen im Ausland erreichbar?"))

    def test_parse_returns_none_for_garbage(self):
        self.assertIsNone(parse_llm_json("kein json"))
        self.assertIsNone(parse_llm_json('{"action": "unbekannt"}'))

    def test_upset_detection(self):
        self.assertTrue(is_upset("DAS IST ABSOLUT UNGLAUBLICH SCHLECHT"))
        self.assertFalse(is_upset("Wo finde ich meine Rechnung?"))


if __name__ == "__main__":
    unittest.main()
