"""Terminal chat: python -m supportbot [--backend ollama|claude-cli]"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .agent import Agent
from .kb import KnowledgeBase
from .llm import load_env, make_llm

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    load_env(ROOT / ".env")
    p = argparse.ArgumentParser(prog="supportbot", description="Support bot with human handoff")
    p.add_argument("--backend", choices=["ollama", "claude-cli"], help="default: LLM_BACKEND from .env")
    p.add_argument("--kb", default=str(ROOT / "kb"), help="folder with the Markdown knowledge base")
    p.add_argument("--handoffs", default=str(ROOT / "handoffs"), help="folder for handoff files")
    p.add_argument("--min-score", type=float, default=1.0, help="minimum search score")
    p.add_argument("--debug", action="store_true", help="show the escalation reason")
    args = p.parse_args(argv)

    agent = Agent(
        make_llm(args.backend),
        KnowledgeBase.from_dir(args.kb),
        handoff_dir=args.handoffs,
        min_score=args.min_score,
    )
    print("NovaCom Support (zum Beenden: exit)\n")
    while True:
        try:
            text = input("Du: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text.lower() in {"exit", "quit"}:
            return 0
        reply = agent.handle(text)
        print(f"Bot: {reply.text}")
        if reply.kind == "answer" and reply.sources:
            print(f"     Quelle: {', '.join(reply.sources)}")
        if reply.kind == "escalate":
            if args.debug:
                print(f"     [Grund: {reply.reason}]")
            print(f"\n--- Übergabe an Mitarbeiter ---\n{reply.handoff['summary']}\n")
            return 0


if __name__ == "__main__":
    sys.exit(main())
