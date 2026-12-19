from dataclasses import dataclass


@dataclass(frozen=True)
class Searching:
    """Yielded in a reply's text stream when the model asked for a document search, before the search runs.

    The voice session speaks a filler line on it if nothing has been said yet.
    """

    queries: list[str]


class Fallback(str):
    """Text the assistant says when the model gave none (an apology). Spoken like any text, but not LLM output,
    so it doesn't count toward LLM latency metrics."""
