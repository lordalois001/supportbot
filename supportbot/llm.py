"""LLM backends: an OpenAI-compatible endpoint (e.g. Ollama) or the Claude CLI.

Both backends share one interface: complete(system, messages) -> str.
The agent deliberately uses a JSON protocol in plain text instead of native tool
calling, so the same code works with any model and with the Claude CLI.
"""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Protocol


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    def complete(self, system: str, messages: list[dict]) -> str: ...


class OpenAICompatLLM:
    """Talks to /chat/completions (Ollama, Groq, OpenRouter and similar)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "qwen2.5:7b",
        api_key: str = "",
        timeout: float = 120.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def complete(self, system: str, messages: list[dict]) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "temperature": 0.2,
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
        # OSError covers URLError, timeouts and dropped connections.
        except (OSError, http.client.HTTPException, KeyError, IndexError, TypeError, ValueError) as e:
            raise LLMError(f"LLM request failed: {e}") from e
        if not isinstance(content, str):
            raise LLMError("LLM reply contains no text")
        return content


class ClaudeCLILLM:
    """Uses the Claude CLI in print mode (`claude -p`). No API key in the code.

    The prompt goes through stdin. The CLI runs in an empty temp directory so it
    picks up no project context. Customer text is untrusted, so the CLI starts
    without tools, MCP servers or user customizations.
    """

    def __init__(self, command: str = "claude", model: str = "", timeout: float = 180.0):
        self.command = command
        self.model = model
        self.timeout = timeout
        self._cwd = tempfile.mkdtemp(prefix="supportbot-cli-")

    def complete(self, system: str, messages: list[dict]) -> str:
        parts = [system.strip(), "", "--- Gespräch bisher ---"]
        for m in messages:
            who = "Kunde" if m["role"] == "user" else "Assistent"
            parts.append(f"{who}: {m['content']}")
        parts.append("\nAntworte jetzt mit dem JSON-Objekt für die letzte Kundennachricht.")
        prompt = "\n".join(parts)

        cmd = [self.command, "-p", "--output-format", "json",
               "--tools", "", "--strict-mcp-config", "--safe-mode"]
        if self.model:
            cmd += ["--model", self.model]
        try:
            proc = subprocess.run(
                cmd,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                cwd=self._cwd,
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            raise LLMError(f"Could not run the Claude CLI: {e}") from e
        if proc.returncode != 0:
            raise LLMError(f"Claude CLI error ({proc.returncode}): {proc.stderr.strip()[:300]}")
        out = proc.stdout.strip()
        try:
            data = json.loads(out)
            if isinstance(data, dict) and isinstance(data.get("result"), str):
                return data["result"]
        except ValueError:
            pass
        return out


def load_env(path: str | Path = ".env") -> None:
    """Minimal .env loader. Variables already set in the environment win."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def make_llm(backend: str | None = None) -> LLM:
    backend = (backend or os.environ.get("LLM_BACKEND", "ollama")).lower()
    if backend in ("ollama", "openai"):
        return OpenAICompatLLM(
            base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
            model=os.environ.get("LLM_MODEL", "qwen2.5:7b"),
            api_key=os.environ.get("LLM_API_KEY", ""),
        )
    if backend in ("claude-cli", "claude"):
        return ClaudeCLILLM(
            command=os.environ.get("CLAUDE_CLI_PATH", "claude"),
            model=os.environ.get("CLAUDE_MODEL", ""),
        )
    raise ValueError(f"Unknown backend: {backend!r} (allowed: ollama, claude-cli)")
