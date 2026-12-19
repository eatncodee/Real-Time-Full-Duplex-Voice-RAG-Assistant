from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

SAMPLE_RATE = 24000  # every synthesizer returns 24 kHz mono Int16 PCM; the bot's LiveKit track uses the same rate


@dataclass(frozen=True)
class AudioChunk:
    pcm: bytes
    segment: int  # index of the push() whose text this audio speaks, so playout knows which sentences were heard


class TtsError(Exception):
    pass


class Reply(Protocol):
    """One spoken reply. Text goes in with push() while audio comes out of chunks(), at the same time."""

    async def push(self, text: str) -> int:
        """Queues text for speaking now and returns its segment index (0, 1, 2…)."""
        ...

    async def end(self) -> None:
        """No more text; chunks() finishes after the last audio."""
        ...

    async def cancel(self) -> None:
        """Stops generation (barge-in). chunks() returns without raising."""
        ...

    def chunks(self) -> AsyncIterator[AudioChunk]: ...


class SpeechSynthesizer(Protocol):
    """Holds one connection for the whole call; start() it before the first reply so no turn pays the connect."""

    async def start(self) -> None: ...

    def new_reply(self) -> Reply: ...

    async def close(self) -> None: ...
