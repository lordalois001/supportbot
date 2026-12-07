import io
import json
import os
import subprocess
import unittest
from unittest import mock

from supportbot.llm import ClaudeCLILLM, LLMError, OpenAICompatLLM, make_llm


class OpenAICompatTests(unittest.TestCase):
    def test_posts_chat_completion_and_returns_content(self):
        body = json.dumps({"choices": [{"message": {"content": "hi"}}]}).encode()
        resp = io.BytesIO(body)
        resp.__enter__ = lambda s: s
        resp.__exit__ = lambda *a: None
        with mock.patch("urllib.request.urlopen", return_value=resp) as m:
            llm = OpenAICompatLLM(base_url="http://x/v1/", model="m", api_key="k")
            out = llm.complete("sys", [{"role": "user", "content": "frage"}])
        self.assertEqual(out, "hi")
        req = m.call_args[0][0]
        self.assertEqual(req.full_url, "http://x/v1/chat/completions")
        self.assertEqual(req.get_header("Authorization"), "Bearer k")
        payload = json.loads(req.data)
        self.assertEqual(payload["messages"][0], {"role": "system", "content": "sys"})

    def test_connection_error_becomes_llmerror(self):
        import urllib.error

        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("refused")):
            with self.assertRaises(LLMError):
                OpenAICompatLLM().complete("s", [{"role": "user", "content": "x"}])


    def test_broken_replies_become_llmerror(self):
        import http.client

        def reply(body):
            resp = mock.MagicMock()
            resp.__enter__.return_value.read.return_value = body
            return resp

        cases = [
            {"side_effect": http.client.RemoteDisconnected("closed")},
            {"side_effect": http.client.IncompleteRead(b"{")},
            {"side_effect": ConnectionResetError()},
            {"return_value": reply(b'{"choices":[{"message":{"content":null}}]}')},
            {"return_value": reply(b"[1]")},
        ]
        for case in cases:
            with mock.patch("urllib.request.urlopen", **case):
                with self.assertRaises(LLMError, msg=case):
                    OpenAICompatLLM().complete("s", [{"role": "user", "content": "x"}])


class ClaudeCLITests(unittest.TestCase):
    def test_extracts_result_field_and_sends_prompt_via_stdin(self):
        done = subprocess.CompletedProcess([], 0, stdout=json.dumps({"result": "OK"}), stderr="")
        with mock.patch("subprocess.run", return_value=done) as m:
            out = ClaudeCLILLM(model="sonnet").complete("sys", [{"role": "user", "content": "frage"}])
        self.assertEqual(out, "OK")
        cmd = m.call_args[0][0]
        self.assertEqual(cmd[:3], ["claude", "-p", "--output-format"])
        self.assertIn("--model", cmd)
        self.assertEqual(cmd[cmd.index("--tools") + 1], "")
        self.assertIn("--strict-mcp-config", cmd)
        self.assertIn("--safe-mode", cmd)
        self.assertIn("Kunde: frage", m.call_args.kwargs["input"])

    def test_nonzero_exit_raises(self):
        failed = subprocess.CompletedProcess([], 1, stdout="", stderr="nicht eingeloggt")
        with mock.patch("subprocess.run", return_value=failed):
            with self.assertRaises(LLMError):
                ClaudeCLILLM().complete("s", [{"role": "user", "content": "x"}])

    def test_missing_binary_raises(self):
        with mock.patch("subprocess.run", side_effect=FileNotFoundError("claude")):
            with self.assertRaises(LLMError):
                ClaudeCLILLM().complete("s", [{"role": "user", "content": "x"}])


class FactoryTests(unittest.TestCase):
    def test_backend_selection(self):
        self.assertIsInstance(make_llm("ollama"), OpenAICompatLLM)
        self.assertIsInstance(make_llm("claude-cli"), ClaudeCLILLM)
        with self.assertRaises(ValueError):
            make_llm("quatsch")

    def test_env_default(self):
        with mock.patch.dict(os.environ, {"LLM_BACKEND": "claude-cli"}):
            self.assertIsInstance(make_llm(), ClaudeCLILLM)


if __name__ == "__main__":
    unittest.main()
