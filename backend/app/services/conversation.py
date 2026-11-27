"""Makes follow-up questions self-contained so retrieval finds the code they're about.

Retrieval only sees the text it's given. "How is error handling done in that?" searches for
error handling in general; the earlier turns say *that* means the web search module. Before
searching, the model rewrites a follow-up into a standalone question ("How is error handling
done in the web search module (search/web.py)?"). The original question is still what the
answer responds to.

When query expansion is on too, :func:`plan_search` does both in one model call, so a follow-up
costs one extra call instead of two.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from app.services.generation import trim_history
from app.services.llm import ChatTurn, Generator
from app.services.query_expansion import parse_terms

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


# ---------------------------------------------------------------------------
# One call for both: rewrite the follow-up and guess search terms
# ---------------------------------------------------------------------------

PLAN_SYSTEM = """You prepare a search of a code repository for a follow-up question in a conversation.

Reply with exactly two lines and nothing else:
Question: <the follow-up rewritten so it can be understood without the conversation: replace "that", "it", "this one" and similar with the specific module, file, function or feature they refer to; keep it unchanged if it is already self-contained or starts a new topic; do not answer it>
Terms: <at most 20 space-separated identifiers and code terms the answering code is likely to contain, in the naming style the language would use (for example defaultRetryOptions, DEFAULT_TIMEOUT, parse_config, RequestHandler), plus likely file names>"""

_QUESTION_LINE = re.compile(r"^\W*question\W*:\s*(.+)$", re.IGNORECASE)
_TERMS_LINE = re.compile(r"^\W*terms\W*:\s*(.*)$", re.IGNORECASE)


@dataclass(frozen=True)
class SearchPlan:
    question: str  # standalone question (the original when nothing needed resolving)
    terms: str | None  # expansion terms; None = not computed here (the retriever may expand itself)


def plan_search(
    generator: Generator,
    question: str,
    history: list[ChatTurn],
    max_turns: int,
    *,
    rewrite: bool = True,
    expand: bool = True,
    language_hint: str = "",
) -> SearchPlan:
    """Rewrite a follow-up and guess its search terms, in one model call when both are needed.

    * No history (or rewriting off): nothing to resolve; expansion is left to the retriever.
    * Rewriting only: the single-purpose rewrite call.
    * Both: one call returning ``Question:`` and ``Terms:`` lines. If the reply has no usable
      terms, they're left to the retriever; if the call fails, the question is searched as asked
      without another call (a failing provider shouldn't be asked twice).
    """
    earlier = trim_history(history, max_turns) if rewrite else []
    if not earlier:
        return SearchPlan(question, None)
    if not expand:
        return SearchPlan(standalone_question(generator, question, history, max_turns), None)

    transcript = "\n\n".join(
        f"{'User' if t.role == 'user' else 'Assistant'}: {t.content[:MAX_TURN_CHARS]}" for t in earlier
    )
    context = f"The repository is mostly {language_hint}.\n\n" if language_hint else ""
    prompt = f"{context}Conversation so far:\n\n{transcript}\n\nFollow-up question: {question}"
    try:
        reply = _THINK.sub("", "".join(generator.stream(PLAN_SYSTEM, [], prompt)))
    except Exception as exc:  # noqa: BLE001 - planning must never block the answer
        log.warning("Could not prepare the search (%s); searching with the question as asked", exc)
        return SearchPlan(question, "")

    standalone, terms = question, None
    for line in reply.splitlines():
        if (match := _QUESTION_LINE.match(line.strip())) and standalone == question:
            candidate = _clean(match.group(1))
            if candidate and len(candidate) <= MAX_REWRITE_CHARS:
                standalone = candidate
        elif (match := _TERMS_LINE.match(line.strip())) and terms is None:
            terms = parse_terms(match.group(1)) or None
    return SearchPlan(standalone, terms)
