# supportbot

A small customer-support chatbot that answers from a Markdown knowledge base and hands over to a human when it should. Python standard library only.

**This is a demo project, not a production system.** The company ("NovaCom") and everything in `kb/` are made up. **The bot speaks German**: knowledge base, prompt, replies and detection rules are all German. Code and docs are English.

## How it works

```
message
  -> rules (wants a human? upset? small talk?)   -> handoff or canned reply, no LLM call
  -> BM25 search over kb/*.md                    -> nothing found: handoff, no LLM call
  -> LLM gets the matching sections + question, replies as JSON
  -> checks (valid JSON, confidence, sources)    -> answer with source, or handoff
```

It hands over when the customer asks for a person, sounds upset (swear words, ALL CAPS, `!!!`), the search finds nothing, the model escalates or reports low confidence, or the model returns unusable output or cannot be reached.

Each handoff is written to `handoffs/` as a JSON file with the reason, a summary and the full transcript.

## Quick start

Needs Python 3.11+ and one LLM backend.

```bash
cp .env.example .env
python -m supportbot --backend claude-cli --debug
```

| Backend | What it is | Setup |
|---|---|---|
| `claude-cli` | your installed, logged-in Claude CLI (`claude -p`) | no API key in the project; needs a recent CLI (tested with 2.1.333) |
| `ollama` | local models via Ollama | `ollama pull qwen2.5:7b`, Ollama running |
| `ollama` with another `LLM_BASE_URL` | any OpenAI-compatible API | set URL, model and `LLM_API_KEY` in `.env` |

Example session:

```
Du: Wo finde ich meine Rechnung?
Bot: Deine Rechnungen findest du im Kundenportal unter "Rechnungen". ...
     Quelle: rechnung.md#Rechnung ansehen

Du: Das ist eine Frechheit, ich will einen Mitarbeiter!
Bot: Ich übergebe dich an einen Mitarbeiter. Dein Fall ist zusammengefasst, du musst nichts wiederholen.
```

## What was tested, and what was not

**Unit tests** (38) run without a model or key, using a fake LLM and mocked backends:

```bash
python -m unittest discover -s tests -v
```

**Live test** with Claude Haiku 4.5 through the Claude CLI (thinking budget 1024), 16 hand-written cases run twice:

- 32 of 32 runs ended the expected way (answer or handoff).
- Questions the knowledge base cannot answer (eSIM price, student discount, refunds, a prompt-injection attempt) were handed over.
- Median time per single question was 6.6 s, including CLI start-up.
- The model never returned bare JSON on the first try (a sample showed a Markdown code fence). The parser handles that.
- Reported confidence on answers was always 0.95 or 1.0, so the confidence threshold did nothing in this test.

This is a small test on a tiny fictional knowledge base, and the cases and expected outcomes were written by the AI assistant that also ran the test. It shows the pieces work together, not how it behaves with real customers.

**Not tested:** Ollama or any other OpenAI-compatible provider against a real model (only mocks and a fake local server), real customer messages, concurrent use, large knowledge bases.

## Known limitations

- **Search is keyword-based** (BM25 with crude stemming, no embeddings). Synonyms get missed: "Wie bezahle ich?" finds nothing although there is a section on payment methods. Unrelated questions can also match ("Verkauft ihr Handys?"), and then only the model's judgement stops a wrong answer.
- **Follow-up questions** are recognised by typical words ("und ...", "... dafür?"). A follow-up without them that matches nothing on its own is handed over.
- **Human-request and anger detection are regex rules.** They miss phrasings such as "Ruft mich bitte an", and "Wie erreiche ich die Hotline?" is treated as a request for a person.
- **Sources are not verification.** If the model cites nothing valid, the best search hit is shown. The answer text is never checked against it.
- **Prompt injection is not solved.** The Claude CLI is started with no tools, no MCP servers and in safe mode, which limits what customer text can do. It can still try to steer the answer. With other backends, whatever the model returns as an answer is shown to the customer.
- **Handoff files contain the full conversation in plain text.** They may hold personal data. `handoffs/` is git-ignored; there is no encryption or retention policy.
- The terminal chat ends after the first handoff.
- Minor bugs: `max_history=1` sends the whole history, each `claude-cli` start leaves an empty temp folder, and a wrong `--kb` path prints a traceback.

## Your own knowledge base

Put Markdown files in `kb/`. Each file has a `# Title`, each section a `## Heading`. One section is one search result with the ID `file.md#Heading`. The prompt and the rules in `supportbot/agent.py` mention NovaCom and German phrasings, so adapt them too.

## License

MIT
