"""Support agent: retrieval, JSON-protocol LLM answers and escalation logic."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .kb import KnowledgeBase
from .llm import LLM, LLMError

SYSTEM_PROMPT = """Du bist der Support-Assistent von NovaCom (ein fiktiver Mobilfunkanbieter).
Regeln:
- Antworte NUR mit Informationen aus dem KONTEXT. Erfinde nichts, rate nicht.
- Antworte kurz, freundlich und auf Deutsch.
- Wenn der Kontext die Frage nicht sicher beantwortet, wähle "escalate".
- Kopiere bei "sources" die IDs der benutzten Kontext-Abschnitte exakt.

Antworte AUSSCHLIESSLICH mit einem JSON-Objekt, ohne weiteren Text.
Entweder:
{"action": "answer", "text": "...", "sources": ["datei.md#Abschnitt"], "confidence": 0.0 bis 1.0}
oder:
{"action": "escalate", "reason": "kurzer Grund", "summary": "Zusammenfassung des Falls für den Mitarbeiter"}"""

RETRY_HINT = (
    "Deine letzte Antwort war kein gültiges JSON. Antworte jetzt NUR mit dem "
    "JSON-Objekt wie beschrieben."
)

ESCALATION_TEXT = (
    "Ich übergebe dich an einen Mitarbeiter. Dein Fall ist zusammengefasst, "
    "du musst nichts wiederholen."
)

HUMAN_REQUEST = re.compile(
    r"\b(mitarbeiter\w*|berater\w*|hotline|vorgesetzt\w*|"
    r"(echte[nrm]?|menschliche[nrm]?|richtige[nrm]?)\s+(person|mensch(en)?)|"
    r"mit\s+(einem|ner)\s+(menschen|person)|"
    r"mit\s+(jemand\w*|wem)\s+(sprechen|reden|telefonieren)|"
    r"jemand\w*\s+(echten|menschlichen))\b",
    re.IGNORECASE,
)
ANGRY = re.compile(
    r"(scheiß|scheiss|frechheit|unverschämt|unfassbar|betrug|betrüger|anwalt|"
    r"verarscht|sauerei|katastrophe|inakzeptabel|kotzt|beschwerde)",
    re.IGNORECASE,
)
GREETINGS = (
    r"hallo\s+zusammen|hallo|hi|hey|servus|moin|grüß\s+(gott|dich|euch)|"
    r"guten\s+(tag|morgen|abend)"
)
THANKS = (
    r"danke\s*schön|danke\s+sehr|vielen\s+dank|danke|ok(ay)?|alles\s+klar|"
    r"passt|super|perfekt|top"
)
GOODBYES = r"tschüss|ciao|auf\s+wiedersehen|bis\s+(dann|bald)|pfiat\s+(di|euch)|baba"
SMALLTALK = re.compile(
    rf"^[\s!.,]*(({GREETINGS}|{THANKS}|{GOODBYES})\b[\s!.,]*)+$",
    re.IGNORECASE,
)

# Only messages like these are searched together with the previous one.
FOLLOWUP = re.compile(
    r"^\s*(und|aber|auch|oder)\b|"
    r"\b(dafür|davon|dazu|damit|darüber|dabei|dort)\b|"
    r"\b(das|es|die|den)\s*[?!.]*$",
    re.IGNORECASE,
)


def smalltalk_reply(text: str) -> str:
    if re.search(rf"\b({GOODBYES})\b", text, re.IGNORECASE):
        return "Tschüss und einen schönen Tag!"
    if re.search(rf"\b({THANKS})\b", text, re.IGNORECASE):
        return "Gern! Kann ich dir sonst noch helfen?"
    return "Hallo! Wie kann ich dir helfen?"


@dataclass
class Reply:
    kind: str  # "answer" | "escalate" | "smalltalk"
    text: str
    sources: list[str] = field(default_factory=list)
    reason: str | None = None
    handoff: dict | None = None


def parse_llm_json(text: str) -> dict | None:
    """Returns the first JSON object in the text that has a valid 'action'."""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("action") in ("answer", "escalate"):
            return obj
    return None


def parse_confidence(value) -> float:
    """Only numbers from 0 to 1 count. Anything else is treated as unsure (0.0)."""
    if isinstance(value, bool):
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return number if math.isfinite(number) and 0.0 <= number <= 1.0 else 0.0


def is_upset(text: str) -> bool:
    if ANGRY.search(text) or "!!!" in text:
        return True
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 15 and sum(c.isupper() for c in letters) / len(letters) > 0.7


class Agent:
    def __init__(
        self,
        llm: LLM,
        kb: KnowledgeBase,
        handoff_dir: str | Path | None = None,
        min_score: float = 1.0,
        min_confidence: float = 0.5,
        max_history: int = 8,
        top_k: int = 3,
    ):
        self.llm = llm
        self.kb = kb
        self.handoff_dir = Path(handoff_dir) if handoff_dir else None
        self.min_score = min_score
        self.min_confidence = min_confidence
        self.max_history = max_history
        self.top_k = top_k
        self.history: list[dict] = []

    # -- public API ----------------------------------------------------------
    def handle(self, user_text: str) -> Reply:
        user_text = user_text.strip()
        self.history.append({"role": "user", "content": user_text})

        # Deterministic rules first: fast, free and traceable.
        if HUMAN_REQUEST.search(user_text):
            return self._escalate("customer_requested_human")
        if is_upset(user_text):
            return self._escalate("customer_upset")
        if SMALLTALK.match(user_text):
            return self._say(Reply("smalltalk", smalltalk_reply(user_text)))

        hits = self.kb.search(self._query(), k=self.top_k, min_score=self.min_score)
        if not hits:
            return self._escalate("out_of_knowledge")

        try:
            data = self._ask_llm(hits)
        except LLMError as e:
            return self._escalate("llm_error", note=str(e))
        if data is None:
            return self._escalate("llm_invalid_output")

        if data["action"] == "escalate":
            return self._escalate(
                str(data.get("reason") or "llm_requested"),
                summary=data.get("summary"),
            )

        text = str(data.get("text") or "").strip()
        confidence = parse_confidence(data.get("confidence"))
        if not text:
            return self._escalate("empty_answer")
        if confidence < self.min_confidence:
            return self._escalate("low_confidence")

        valid_ids = {c.id for c, _ in hits}
        raw_sources = data.get("sources")
        if not isinstance(raw_sources, list):
            raw_sources = []
        cited = [s for s in raw_sources if isinstance(s, str) and s in valid_ids]
        sources = cited or [hits[0][0].id]  # fallback: best search hit
        return self._say(Reply("answer", text, sources=sources))

    # -- internal --------------------------------------------------------------
    def _query(self) -> str:
        """Current question; combined with the previous one only for follow-ups."""
        users = [m["content"] for m in self.history if m["role"] == "user"]
        current = users[-1]
        previous = [u for u in users[:-1] if not SMALLTALK.match(u)]
        if previous and FOLLOWUP.search(current):
            return f"{previous[-1]} {current}"
        return current

    def _ask_llm(self, hits) -> dict | None:
        context = "\n\n".join(f"[{c.id}]\n{c.text}" for c, _ in hits)
        last = self.history[-1]["content"]
        prior = self.history[:-1][-(self.max_history - 1):]
        while prior and prior[0]["role"] != "user":
            prior = prior[1:]
        messages = prior + [
            {"role": "user", "content": f"KONTEXT:\n{context}\n\nKUNDENFRAGE:\n{last}"}
        ]
        raw = self.llm.complete(SYSTEM_PROMPT, messages)
        data = parse_llm_json(raw)
        if data is not None:
            return data
        retry = messages + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": RETRY_HINT},
        ]
        return parse_llm_json(self.llm.complete(SYSTEM_PROMPT, retry))

    def _say(self, reply: Reply) -> Reply:
        self.history.append({"role": "assistant", "content": reply.text})
        return reply

    def _escalate(self, reason: str, summary: str | None = None, note: str = "") -> Reply:
        users = [m["content"] for m in self.history if m["role"] == "user"]
        if not summary:
            real = [u for u in users if not SMALLTALK.match(u)] or users
            summary = f"Anliegen: {real[0]}"
            if users[-1] != real[0]:
                summary += f" | Letzte Nachricht: {users[-1]}"
        handoff = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "reason": reason,
            "summary": str(summary),
            "note": note,
            "transcript": list(self.history),
        }
        if self.handoff_dir:
            self.handoff_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            (self.handoff_dir / f"handoff_{stamp}.json").write_text(
                json.dumps(handoff, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return self._say(Reply("escalate", ESCALATION_TEXT, reason=reason, handoff=handoff))
