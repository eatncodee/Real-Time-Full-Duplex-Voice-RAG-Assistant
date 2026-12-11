from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

SAMPLE_RATE = 16000  # every recognizer takes 16 kHz mono Int16 PCM


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str | None = None


class SttError(Exception):
    pass


class SpeechRecognizer(Protocol):
    """One utterance per instance: start → write… → finalize. Audio is sent while the user speaks.

    start() can be called before the user speaks, so the connection is ready when the first frame arrives.
    """

    on_partial: Callable[[str], None] | None

    async def start(self) -> None: ...

    async def write(self, pcm: bytes) -> None: ...

    async def finalize(self) -> Transcript:
        """Ends the utterance, waits for the last text and closes the connection."""
        ...

    async def close(self) -> None:
        """Abandons the utterance (barge-in reset, hang-up). Safe to call more than once."""
        ...
