"""Sarvam streaming TTS (Bulbul v3): the backup voice when Cartesia is unavailable.

One WebSocket per call. Each pushed sentence is sent as text and flushed; Sarvam answers each flush with its
audio and then one `final` event (with send_completion_event=true), so audio is tagged with the sentence it
speaks by counting those events. Sarvam has no per-reply cancel, so cancel() drops the socket (audio still in
flight on it would otherwise reach the next reply) and the next reply opens a new one.

Measured on the live API (docs/progress.md): connect ~285 ms, first audio ~340 ms after the first flush.
Sarvam closes a socket after a minute without messages, so an idle socket is pinged.
"""

import asyncio
import base64
import json
import logging
import time
from collections import deque
from collections.abc import AsyncIterator
from urllib.parse import urlencode

import websockets
from websockets.protocol import State

from app.voice.tts.base import SAMPLE_RATE, AudioChunk, TtsError

log = logging.getLogger(__name__)

URL = "wss://api.sarvam.ai/text-to-speech/ws"
PING_EVERY_S = 30  # Sarvam closes a socket after 60 s without messages


class SarvamStreamingSynthesizer:
    name = "sarvam"

    def __init__(
        self,
        api_key: str,
        *,
        speaker: str = "shubh",
        # hi-IN with preprocessing reads English, Hindi and Hinglish answers; Bulbul has no auto-detect.
        language_code: str = "hi-IN",
        model: str = "bulbul:v3",
        chunk_timeout_s: float = 5.0,
        connect_timeout_s: float = 10.0,
        url: str = URL,
    ):
        if not api_key:
            raise TtsError("Sarvam API key is missing (Sarvam_key in .env)")
        self._api_key = api_key
        self._config = {
            "target_language_code": language_code,
            "speaker": speaker,
            "speech_sample_rate": SAMPLE_RATE,
            "output_audio_codec": "linear16",
            "enable_preprocessing": True,
        }
        self._url = f"{url}?{urlencode({'model': model, 'send_completion_event': 'true'})}"
        self._chunk_timeout_s = chunk_timeout_s
        self._connect_timeout_s = connect_timeout_s
        self._ws = None
        self._connecting = asyncio.Lock()
        self._pinger: asyncio.Task | None = None
        self._last_sent = 0.0
        self.connect_ms: float | None = None

    async def start(self) -> None:
        await self._socket()
        if self._pinger is None:
            self._pinger = asyncio.create_task(self._keep_alive())

    async def _socket(self):
        """The open socket, connecting (and configuring) a new one if there is none."""
        async with self._connecting:
            if self._ws is not None and self._ws.state is not State.OPEN:
                # Closed while idle (by Sarvam or the network): reconnect instead of failing the next reply.
                await self._drop(self._ws)
            if self._ws is None:
                started = time.perf_counter()
                try:
                    self._ws = await asyncio.wait_for(
                        websockets.connect(self._url, additional_headers={"Api-Subscription-Key": self._api_key}),
                        timeout=self._connect_timeout_s,
                    )
                    await self._ws.send(json.dumps({"type": "config", "data": self._config}))
                except (OSError, TimeoutError, websockets.WebSocketException) as exc:
                    self._ws = None
                    raise TtsError(f"Could not connect to Sarvam TTS: {exc}") from exc
                self._last_sent = time.perf_counter()
                self.connect_ms = (time.perf_counter() - started) * 1000
            return self._ws

    async def _send(self, message: dict) -> None:
        ws = await self._socket()
        try:
            await ws.send(json.dumps(message))
        except websockets.WebSocketException as exc:
            await self._drop(ws)
            raise TtsError(f"Sarvam TTS request failed: {exc}") from exc
        self._last_sent = time.perf_counter()

    async def _drop(self, ws) -> None:
        """Forgets `ws` (if it is still the current socket) and closes it; the next use reconnects."""
        if self._ws is ws:
            self._ws = None
        if ws is not None:
            try:
                await asyncio.wait_for(ws.close(), timeout=1)
            except Exception:  # noqa: BLE001 - it is being thrown away
                pass

    async def _keep_alive(self) -> None:
        while True:
            await asyncio.sleep(PING_EVERY_S / 3)
            if self._ws is not None and time.perf_counter() - self._last_sent >= PING_EVERY_S:
                try:
                    await self._send({"type": "ping"})
                except TtsError:
                    log.warning("Sarvam TTS keep-alive ping failed; the next reply reconnects")

    def new_reply(self) -> "SarvamReply":
        return SarvamReply(self, self._chunk_timeout_s)

    async def close(self) -> None:
        if self._pinger:
            self._pinger.cancel()
            await asyncio.gather(self._pinger, return_exceptions=True)
            self._pinger = None
        await self._drop(self._ws)


class SarvamReply:
    def __init__(self, synth: SarvamStreamingSynthesizer, chunk_timeout_s: float):
        self._synth = synth
        self._chunk_timeout_s = chunk_timeout_s
        self._ws = None  # the socket this reply's audio comes from; fixed at its first push
        self._pushed = 0
        self._awaiting: deque[int] = deque()  # segments sent and not yet answered with `final`, in order
        self._ended = False
        self._finished = False
        self._cancelled = asyncio.Event()
        self._input = asyncio.Event()

    async def push(self, text: str) -> int:
        if self._ended or self._cancelled.is_set():
            raise TtsError("push() after end() or cancel()")
        segment = self._pushed
        self._pushed += 1
        if text.strip():  # Sarvam rejects empty text, and would then send no `final` for it
            self._ws = self._ws or await self._synth._socket()
            await self._synth._send({"type": "text", "data": {"text": text}})
            await self._synth._send({"type": "flush"})
            self._awaiting.append(segment)
        self._input.set()
        return segment

    async def end(self) -> None:
        self._ended = True
        self._input.set()

    async def cancel(self) -> None:
        if self._cancelled.is_set():
            return
        self._cancelled.set()
        if not self._finished and self._ws is not None:
            # Audio for this reply may still be on its way on this socket; the next reply must not get it.
            await self._synth._drop(self._ws)

    async def chunks(self) -> AsyncIterator[AudioChunk]:
        cancelled = asyncio.create_task(self._cancelled.wait())
        receive = new_input = waiting = None
        try:
            while True:
                if self._ended and not self._awaiting:
                    self._finished = True
                    return
                if self._ws is None:  # nothing sent yet: wait for text (or cancel)
                    self._input.clear()
                    waiting = asyncio.create_task(self._input.wait())
                    await asyncio.wait({waiting, cancelled}, return_when=asyncio.FIRST_COMPLETED)
                    waiting.cancel()
                    if cancelled.done():
                        return
                    continue
                receive = asyncio.ensure_future(self._ws.recv())
                self._input.clear()
                new_input = asyncio.create_task(self._input.wait())
                # Silence is normal while the LLM is still writing; it is a failure only while text is waiting.
                timeout = self._chunk_timeout_s if self._awaiting else None
                done, _ = await asyncio.wait({receive, cancelled, new_input}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
                new_input.cancel()
                if cancelled in done:
                    receive.cancel()
                    return
                if receive not in done:
                    receive.cancel()
                    await asyncio.gather(receive, return_exceptions=True)
                    if new_input in done:
                        continue
                    await self._synth._drop(self._ws)
                    raise TtsError(f"Sarvam TTS sent nothing for {self._chunk_timeout_s:.1f}s")
                try:
                    message = json.loads(receive.result())
                except websockets.WebSocketException as exc:
                    await self._synth._drop(self._ws)
                    raise TtsError(f"Sarvam TTS connection lost: {exc}") from exc
                except (ValueError, TypeError) as exc:  # a binary or non-JSON frame
                    await self._synth._drop(self._ws)
                    raise TtsError(f"Sarvam TTS sent an unreadable message: {exc}") from exc
                kind, data = message.get("type"), message.get("data") or {}
                if kind == "audio" and self._awaiting:
                    yield AudioChunk(pcm=base64.b64decode(data.get("audio", "")), segment=self._awaiting[0])
                elif kind == "event" and data.get("event_type") == "final" and self._awaiting:
                    self._awaiting.popleft()
                elif kind == "error":
                    await self._synth._drop(self._ws)
                    raise TtsError(f"Sarvam TTS error: {data.get('message') or data}")
        finally:
            # Also when this generator is cancelled inside asyncio.wait: leave no task behind.
            leftovers = [t for t in (cancelled, receive, new_input, waiting) if t is not None]
            for task in leftovers:
                task.cancel()
            await asyncio.gather(*leftovers, return_exceptions=True)
            if not self._finished and not self._cancelled.is_set():
                # The consumer stopped or this failed: drop the socket so stray audio can't reach the next reply.
                await self.cancel()
