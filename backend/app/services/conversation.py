"""Makes follow-up questions self-contained so retrieval finds the code they're about.

Retrieval only sees the text it's given. "How is error handling done in that?" searches for
error handling in general; the earlier turns say *that* means the web search module. Before
searching, the model rewrites a follow-up into a standalone question ("How is error handling
done in the web search module (search/web.py)?"). The original question is still what the
answer responds to.
"""

from __future__ import annotations

import logging
import re

from app.services.generation import trim_history
from app.services.llm import ChatTurn, Generator

log = logging.getLogger(__name__)

REWRITE_SYSTEM = """You rewrite follow-up questions about a code repository so they can be understood without the conversation.

Rules:
- Replace pronouns and vague references ("that", "it", "this one", "the second one", "there") with the specific thing they refer to from the conversation: the module, file, function, class or feature, including file paths or symbol names when the conversation mentions them.
- Keep the user's intent and wording otherwise; do not answer the question or add new topics.
- If the question is already self-contained, or starts a new topic, return it unchanged.
- Reply with ONLY the rewritten question on one line: no preamble, quotes or explanation."""

MAX_TURN_CHARS = 700  # per earlier message shown to the rewriter
MAX_REWRITE_CHARS = 400

_PREFIX = re.compile(r"^(standalone|rewritten|rephrased)?\s*(question)?\s*:\s*", re.IGNORECASE)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _clean(text: str) -> str:
    text = _THINK.sub("", text).strip()
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    line = _PREFIX.sub("", line).strip().strip("`\"'*").strip()
    return line


def standalone_question(generator: Generator, question: str, history: list[ChatTurn], max_turns: int) -> str:
    """The question rewritten to stand on its own; the original if there's no history or rewriting fails."""
    earlier = trim_history(history, max_turns)
    if not earlier:
        return question
    transcript = "\n\n".join(
        f"{'User' if t.role == 'user' else 'Assistant'}: {t.content[:MAX_TURN_CHARS]}" for t in earlier
    )
    prompt = f"Conversation so far:\n\n{transcript}\n\nFollow-up question: {question}\n\nStandalone question:"
    try:
        rewritten = _clean("".join(generator.stream(REWRITE_SYSTEM, [], prompt)))
    except Exception as exc:  # noqa: BLE001 - a failed rewrite must never block the answer
        log.warning("Could not rewrite the follow-up question (%s); searching with it as asked", exc)
        return question
    if not rewritten or len(rewritten) > MAX_REWRITE_CHARS:
        return question
    return rewritten
