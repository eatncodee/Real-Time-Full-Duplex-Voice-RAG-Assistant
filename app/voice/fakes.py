"""In-memory STT and TTS providers for tests and local runs without API keys (like Trovex's voicePipelineHarness)."""

import asyncio
from collections.abc import AsyncIterator, Callable

from app.voice.stt.base import Transcript
from app.voice.tts.base import AudioChunk

BYTES_PER_WORD = 2 * 24000 // 4  # 250 ms of 24 kHz Int16 audio per spoken word


class FakeRecognizer:
    """Returns a fixed transcript; records the audio it was given."""

    def __init__(self, transcript: str = "", language: str | None = "en-IN", finalize_delay_s: float = 0):
        self.transcript = transcript
        self.language = language
        self.finalize_delay_s = finalize_delay_s
        self.on_partial: Callable[[str], None] | None = None
        self.audio = bytearray()
        self.started = False
        self.closed = False

    async def start(self) -> None:
        self.started = True

    async def write(self, pcm: bytes) -> None:
        self.audio.extend(pcm)

    async def finalize(self) -> Transcript:
        await asyncio.sleep(self.finalize_delay_s)
        await self.close()
        return Transcript(self.transcript, self.language)

    async def close(self) -> None:
        self.closed = True


class FakeReply:
    def __init__(self, chunk_delay_s: float):
        self.chunk_delay_s = chunk_delay_s
        self.texts: list[str] = []
        self.ended = False
        self.cancelled = False
        self._queue: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue()

    async def push(self, text: str) -> int:
        segment = len(self.texts)
        self.texts.append(text)
        await self._queue.put((segment, text))
        return segment

    async def end(self) -> None:
        self.ended = True
        await self._queue.put(None)

    async def cancel(self) -> None:
        self.cancelled = True
        await self._queue.put(None)

    async def chunks(self) -> AsyncIterator[AudioChunk]:
        while (item := await self._queue.get()) is not None:
            segment, text = item
            for _word in text.split():
                if self.cancelled:
                    return
                await asyncio.sleep(self.chunk_delay_s)
                yield AudioChunk(pcm=bytes(BYTES_PER_WORD), segment=segment)


class FakeSynthesizer:
    """Speaks one 250 ms silent chunk per word."""

    def __init__(self, chunk_delay_s: float = 0):
        self.chunk_delay_s = chunk_delay_s
        self.replies: list[FakeReply] = []
        self.started = False
        self.closed = False

    async def start(self) -> None:
        self.started = True

    def new_reply(self) -> FakeReply:
        reply = FakeReply(self.chunk_delay_s)
        self.replies.append(reply)
        return reply

    async def close(self) -> None:
        self.closed = True
