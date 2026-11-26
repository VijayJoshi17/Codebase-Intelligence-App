"""LLM-as-judge: grades an answer against the reference answer on a 0-2 scale."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from app.services.llm import Generator

SYSTEM = """You grade answers to questions about a code repository.
Compare the candidate answer with the reference answer, which is correct and complete.

Scores:
2 = correct: covers the reference's key facts and contradicts none of them.
1 = partly correct: gets the main idea but misses important facts, or includes a minor error.
0 = wrong: misses the point, contradicts the reference, or says it cannot answer.

Extra correct detail beyond the reference is fine. Judge facts, not style or length.
Reply with only a JSON object: {"score": 0, 1 or 2, "reason": "<one sentence>"}"""

_JSON_RE = re.compile(r"\{.*\}", re.S)


@dataclass(frozen=True)
class Verdict:
    score: int | None  # 0, 1, 2, or None if the judge's reply couldn't be parsed
    reason: str

    @property
    def normalised(self) -> float | None:
        return None if self.score is None else self.score / 2


def parse_verdict(text: str) -> Verdict:
    match = _JSON_RE.search(text)
    if match:
        try:
            data = json.loads(match.group(0))
            score = int(data.get("score"))
            if score in (0, 1, 2):
                return Verdict(score, str(data.get("reason", "")).strip())
        except (ValueError, TypeError):
            pass
    found = re.search(r"\bscore\W+([012])\b", text, re.I)
    if found:
        return Verdict(int(found.group(1)), text.strip()[:200])
    return Verdict(None, f"Unparsable judge reply: {text.strip()[:200]}")


class Judge:
    def __init__(self, generator: Generator):
        self.generator = generator

    def grade(self, question: str, reference: str, answer: str) -> Verdict:
        if not answer.strip():
            return Verdict(0, "Empty answer")
        prompt = f"Question:\n{question}\n\nReference answer:\n{reference}\n\nCandidate answer:\n{answer}"
        try:
            return parse_verdict("".join(self.generator.stream(SYSTEM, [], prompt)))
        except Exception as exc:  # noqa: BLE001 - a judge failure must not stop the run
            return Verdict(None, f"Judge failed: {exc}")
