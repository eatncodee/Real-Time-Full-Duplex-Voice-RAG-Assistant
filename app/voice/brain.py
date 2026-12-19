"""The voice assistant's brain: one conversation's history, answered by streaming RAG.

Each VoiceSession has its own Brain, so history lives with the session, not in a global dict keyed by user
(the old route's user_histories).
"""

import logging
from collections.abc import AsyncIterator
from contextlib import aclosing

from app.services.streaming import SYSTEM_INSTRUCTION, stream_answer
from app.voice.events import Fallback, Searching

log = logging.getLogger(__name__)

# Spoken instead of silence when the model fails or answers with nothing; the user knows to ask again.
NO_ANSWER = Fallback("Sorry, I couldn't come up with an answer just now. Could you ask that again?")

VOICE_SYSTEM = (
    SYSTEM_INSTRUCTION
    + """
You are SPEAKING to the user: everything you write is read aloud by a voice.
- Use plain spoken sentences. No markdown, lists, headings, emojis, code or URLs.
- Keep answers short: one to three sentences unless the user asks for more detail.
- Start with the answer itself, with no preamble.
"""
)
# Thinking off: spoken answers are short and it can't add thinking time. Measured gains were not reliable,
# though: 3 runs suggested "none" saves seconds, 8 interleaved runs showed no difference, because the free
# tier's own jitter (first token 0.7-4.6 s) is larger than either (docs/progress.md, Phase 4).
REASONING_EFFORT = "none"
# Past user turns sent with each request. Older turns are dropped whole, so a tool call is never separated from
# its result, and search results don't pile up in every request.
MAX_TURNS = 10


class Brain:
    def __init__(self, *, reasoning_effort: str | None = REASONING_EFFORT, max_turns: int = MAX_TURNS, meter=None):
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1 (the current turn)")
        self.reasoning_effort = reasoning_effort
        self.max_turns = max_turns
        self.meter = meter
        self.history: list[dict] = []

    async def respond(self, text: str) -> AsyncIterator[str | Searching]:
        """Text deltas of the answer, with Searching before a document search."""
        self._trim()
        self.history.append({"role": "user", "content": text})
        said = ""
        finished = False
        try:
            try:
                answer = stream_answer(
                    self.history, system=VOICE_SYSTEM, reasoning_effort=self.reasoning_effort, head_start=text, meter=self.meter
                )
                # aclosing: when the reply is dropped (barge-in) the LLM request must stop now, not at GC.
                async with aclosing(answer):
                    async for event in answer:
                        if isinstance(event, str):
                            said += event
                        yield event
            except Exception:  # noqa: BLE001 - quota (429), network or API errors: say so instead of going silent
                log.exception("The LLM failed")
                if said:
                    raise
            if not said.strip():
                # Recorded too, so history never ends on a bare user or tool message.
                said = str(NO_ANSWER)
                yield NO_ANSWER
            finished = True
        finally:
            # Also when the reply is dropped partway: the model should know what it had started to say. On
            # barge-in the session then cuts this down to what was actually heard (heard()).
            if said:
                self.history.append({"role": "assistant", "content": said if finished else said.rstrip() + "…"})

    def heard(self, text: str) -> None:
        """Called after the user interrupted the last reply: keep only what they heard of it."""
        if self.history and self.history[-1]["role"] == "assistant" and self.history[-1].get("content"):
            self.history[-1] = {"role": "assistant", "content": text}
        else:
            # Interrupted before the model said anything (while it thought or searched).
            self.history.append({"role": "assistant", "content": text})

    def _trim(self) -> None:
        """Keeps the last max_turns - 1 turns, making room for the one about to be added."""
        keep = self.max_turns - 1
        user_turns = [i for i, m in enumerate(self.history) if m["role"] == "user"]
        if len(user_turns) > keep:
            del self.history[: user_turns[len(user_turns) - keep] if keep else len(self.history)]
