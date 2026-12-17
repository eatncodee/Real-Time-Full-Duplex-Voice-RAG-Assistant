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
    name = "cartesia"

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
        self._connecting = asyncio.Lock()
        self.connect_ms: float | None = None

    async def start(self) -> None:
        async with self._connecting:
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
        # The SDK's websockets connection (internal). Its close is how a dropped network shows up at once; the SDK
        # only logs it and reconnects on the next send, leaving this reply to wait out the chunk timeout.
        socket = getattr(self._connection, "_connection", None)
        wait_closed = getattr(socket, "wait_closed", None)
        return CartesiaReply(context, self._chunk_timeout_s, wait_closed)

    async def close(self) -> None:
        if self._connection:
            connection, self._connection = self._connection, None
            await connection.close()


# After the socket closes, audio already received is still queued in the SDK and arrives within a loop tick or
# two; wait this long for it before calling the reply lost.
DRAIN_AFTER_CLOSE_S = 0.05


class CartesiaReply:
    def __init__(self, context, chunk_timeout_s: float, wait_closed=None):
        self._context = context
        self._chunk_timeout_s = chunk_timeout_s
        self._wait_closed = wait_closed
        self._lost = False
        self._pushed = 0
        self._flushed = 0
        self._ended = False
        self._finished = False
        self._cancelled = asyncio.Event()
        # Set by push()/end() so a chunks() that was waiting with no timeout arms one.
        self._input = asyncio.Event()

    async def push(self, text: str) -> int:
        if self._ended or self._cancelled.is_set():
            raise TtsError("push() after end() or cancel()")
        segment = self._pushed
        await self._send(self._context.push(text, flush=True))
        self._pushed += 1
        self._input.set()
        return segment

    async def end(self) -> None:
        if self._ended or self._cancelled.is_set():
            return
        self._ended = True
        await self._send(self._context.no_more_inputs())
        self._input.set()

    async def cancel(self) -> None:
        if self._cancelled.is_set():
            return
        self._cancelled.set()
        # On a lost socket the SDK would reconnect just to send this cancel (up to its 10 s connect timeout
        # when the network is down); the session reconnects anyway, so skip it.
        if self._finished or self._lost:
            return
        try:
            await self._context.cancel()
        except Exception:  # noqa: BLE001 - the reply is being dropped either way
            log.warning("Cartesia context cancel failed", exc_info=True)

    async def chunks(self) -> AsyncIterator[AudioChunk]:
        events = aiter(self._context.receive())
        cancelled = asyncio.create_task(self._cancelled.wait())
        next_event = asyncio.ensure_future(anext(events))
        lost = asyncio.ensure_future(self._wait_closed()) if self._wait_closed else None
        new_input = None
        try:
            while True:
                self._input.clear()
                new_input = asyncio.create_task(self._input.wait())
                # Silence is normal while the LLM is still writing; it is a failure only while text is waiting.
                waiting_for_audio = self._pushed > self._flushed or self._ended
                done, _ = await asyncio.wait(
                    {t for t in (next_event, cancelled, new_input, lost) if t},
                    timeout=self._chunk_timeout_s if waiting_for_audio else None,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                new_input.cancel()
                if cancelled in done:
                    return
                if lost in done and next_event not in done:
                    drained, _ = await asyncio.wait({next_event}, timeout=DRAIN_AFTER_CLOSE_S)
                    if not drained:
                        self._lost = True
                        raise TtsError("Cartesia connection was lost; the rest of this reply's audio is lost")
                    done = drained
                if next_event not in done:
                    if new_input in done:
                        continue  # text arrived: wait again, now with a timeout
                    raise TtsError(f"Cartesia sent nothing for {self._chunk_timeout_s}s")
                try:
                    event = next_event.result()
                except StopAsyncIteration:
                    # The SDK reconnects on its own after a drop and forgets every context's queue.
                    raise TtsError("Cartesia connection was reset; this reply's audio is lost") from None
                next_event = asyncio.ensure_future(anext(events))
                if event.type == "chunk" and event.audio:
                    yield AudioChunk(pcm=event.audio, segment=event.flush_id or 0)
                elif event.type == "flush_done":
                    self._flushed += 1
                elif event.type == "error":
                    raise TtsError(f"Cartesia error: {getattr(event, 'error', event)}")
                elif event.type == "done":
                    self._finished = True
                    return
        finally:
            cancelled.cancel()
            if lost:
                lost.cancel()
            if new_input:
                new_input.cancel()
            next_event.cancel()
            await asyncio.gather(next_event, return_exceptions=True)
            await events.aclose()
            if not self._finished:
                # Timeout, error or the consumer stopped: stop Cartesia and drop the context's queue from the connection.
                await self.cancel()

    async def _send(self, request) -> None:
        try:
            await request
        except TtsError:
            raise
        except Exception as exc:  # noqa: BLE001 - SDK validation and websockets transport errors alike
            raise TtsError(f"Cartesia request failed: {exc}") from exc
