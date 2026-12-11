"""Cartesia streaming TTS: one WebSocket per call, one Cartesia context per reply.

Each sentence is pushed into the reply's context with continue=True, so Sonic keeps the intonation
going across sentences, and with flush=True, so it starts speaking the sentence at once. Cartesia
numbers flushes from 0, so a chunk's flush_id is the index of the sentence it speaks.

Measured on the live API (docs/progress.md): first audio ~110-120 ms after the first push; a cold
first connect took 5.3 s once, warm connects ~130 ms.
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator

from cartesia import AsyncCartesia

from app.voice.tts.base import SAMPLE_RATE, AudioChunk, TtsError

log = logging.getLogger(__name__)

DEFAULT_VOICE_ID = "9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"  # the voice the old WebSocket route uses
OUTPUT_FORMAT = {"container": "raw", "encoding": "pcm_s16le", "sample_rate": SAMPLE_RATE}


class CartesiaStreamingSynthesizer:
    def __init__(
        self,
        api_key: str,
        *,
        voice_id: str = DEFAULT_VOICE_ID,
        model_id: str = "sonic-3",
        chunk_timeout_s: float = 5.0,
        websocket_base_url: str | None = None,
    ):
        if not api_key:
            raise TtsError("Cartesia API key is missing (Cartesia_key in .env)")
        self._client = AsyncCartesia(api_key=api_key, websocket_base_url=websocket_base_url)
        self._voice = {"mode": "id", "id": voice_id}
        self._model_id = model_id
        self._chunk_timeout_s = chunk_timeout_s
        self._connection = None
        self.connect_ms: float | None = None

    async def start(self) -> None:
        if self._connection:
            return
        started = time.perf_counter()
        try:
            self._connection = await self._client.tts.websocket_connect().enter()
        except Exception as exc:  # noqa: BLE001 - the SDK raises several transport error types
            raise TtsError(f"Could not connect to Cartesia: {exc}") from exc
        self.connect_ms = (time.perf_counter() - started) * 1000

    def new_reply(self) -> "CartesiaReply":
        if not self._connection:
            raise TtsError("new_reply() before start()")
        context = self._connection.context(model_id=self._model_id, voice=self._voice, output_format=OUTPUT_FORMAT)
        return CartesiaReply(context, self._chunk_timeout_s)

    async def close(self) -> None:
        if self._connection:
            connection, self._connection = self._connection, None
            await connection.close()


class CartesiaReply:
    def __init__(self, context, chunk_timeout_s: float):
        self._context = context
        self._chunk_timeout_s = chunk_timeout_s
        self._pushed = 0
        self._flushed = 0
        self._ended = False
        self._cancelled = asyncio.Event()

    async def push(self, text: str) -> int:
        segment = self._pushed
        await self._context.push(text, flush=True)
        self._pushed += 1
        return segment

    async def end(self) -> None:
        self._ended = True
        await self._context.no_more_inputs()

    async def cancel(self) -> None:
        if self._cancelled.is_set():
            return
        self._cancelled.set()
        try:
            await self._context.cancel()
        except Exception:  # noqa: BLE001 - the reply is being dropped either way
            log.warning("Cartesia context cancel failed", exc_info=True)

    async def chunks(self) -> AsyncIterator[AudioChunk]:
        events = aiter(self._context.receive())
        cancelled = asyncio.create_task(self._cancelled.wait())
        try:
            while True:
                next_event = asyncio.ensure_future(anext(events))
                # Silence is normal while the LLM is still writing; it is a failure only while text is waiting.
                waiting_for_audio = self._pushed > self._flushed or self._ended
                done, _ = await asyncio.wait(
                    {next_event, cancelled},
                    timeout=self._chunk_timeout_s if waiting_for_audio else None,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if cancelled in done:
                    next_event.cancel()
                    return
                if not done:
                    next_event.cancel()
                    raise TtsError(f"Cartesia sent nothing for {self._chunk_timeout_s}s")
                try:
                    event = next_event.result()
                except StopAsyncIteration:
                    return
                if event.type == "chunk" and event.audio:
                    yield AudioChunk(pcm=event.audio, segment=event.flush_id or 0)
                elif event.type == "flush_done":
                    self._flushed += 1
                elif event.type == "error":
                    raise TtsError(f"Cartesia error: {getattr(event, 'error', event)}")
                elif event.type == "done":
                    return
        finally:
            cancelled.cancel()
