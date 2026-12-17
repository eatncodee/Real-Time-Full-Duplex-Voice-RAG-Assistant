"""Sarvam streaming speech-to-text over its WebSocket API.

Protocol (https://docs.sarvam.ai/api-reference-docs/speech-to-text/transcribe/ws), as used by
Trovex's Sarvam provider:
- send  {"audio": {"data": <base64 PCM>, "sample_rate": "16000", "encoding": "audio/wav"}}
- send  {"type": "flush"} to finalize whatever audio is still buffered
- recv  {"type": "data", "data": {"transcript": ..., "language_code": ...}} for each finished segment
- recv  {"type": "events", "data": {"signal_type": "START_SPEECH" | "END_SPEECH"}}
- recv  {"type": "error", "data": {"error": ..., "code": ...}}

Observed on the live API (docs/progress.md): every `data` segment follows a START_SPEECH, and Sarvam
does not answer a flush when nothing but silence came after its last segment.

We talk to the socket directly: sarvamai 0.1.27's async client passes `extra_headers`, which the
installed websockets 16 no longer accepts.
"""

import asyncio
import base64
import json
import logging
import time
from collections.abc import Callable
from urllib.parse import urlencode

import websockets

from app.voice.stt.base import SAMPLE_RATE, SttError, Transcript

log = logging.getLogger(__name__)

URL = "wss://api.sarvam.ai/speech-to-text/ws"


class SarvamStreamingRecognizer:
    def __init__(
        self,
        api_key: str,
        *,
        model: str = "saaras:v3",  # same text as saarika:v2.5 on our clips, faster final (docs/progress.md)
        language_code: str = "unknown",
        finalize_timeout_s: float = 1.5,
        connect_timeout_s: float = 5.0,
    ):
        if not api_key:
            raise SttError("Sarvam API key is missing (Sarvam_key in .env)")
        self._api_key = api_key
        self._model = model
        self._language_code = language_code
        self._finalize_timeout_s = finalize_timeout_s
        self._connect_timeout_s = connect_timeout_s

        self.on_partial: Callable[[str], None] | None = None

        self._ws: websockets.ClientConnection | None = None
        self._reader: asyncio.Task | None = None
        self._segments: list[str] = []
        self._languages: dict[str, int] = {}
        self._speech_started = 0  # START_SPEECH events
        self._speech_answered = 0  # data segments
        self._segment_arrived = asyncio.Event()
        self._error: SttError | None = None
        self._connecting = asyncio.Lock()
        self.connect_ms: float | None = None

    async def start(self) -> None:
        async with self._connecting:
            await self._connect()

    async def _connect(self) -> None:
        if self._ws:
            return
        query = urlencode(
            {
                "language-code": self._language_code,
                "model": self._model,
                "sample_rate": str(SAMPLE_RATE),
                "input_audio_codec": "pcm_s16le",
                "vad_signals": "true",
                "flush_signal": "true",
                # Sarvam sends a segment only at a pause its VAD detects. With this, short pauses count, so
                # live captions arrive every ~1-2 s while the user talks instead of once after they stop
                # (measured in docs/progress.md, Phase 7). Our own VAD still decides when the turn ends.
                "high_vad_sensitivity": "true",
            }
        )
        started = time.perf_counter()
        try:
            self._ws = await asyncio.wait_for(
                websockets.connect(f"{URL}?{query}", additional_headers={"Api-Subscription-Key": self._api_key}),
                timeout=self._connect_timeout_s,
            )
        except (OSError, TimeoutError, websockets.WebSocketException) as exc:
            raise SttError(f"Could not connect to Sarvam: {exc}") from exc
        self.connect_ms = (time.perf_counter() - started) * 1000
        self._reader = asyncio.create_task(self._read())

    async def write(self, pcm: bytes) -> None:
        if self._error:
            raise self._error
        if not self._ws:
            raise SttError("not connected: write() before start() or after finalize()/close()")
        message = {"audio": {"data": base64.b64encode(pcm).decode(), "sample_rate": str(SAMPLE_RATE), "encoding": "audio/wav"}}
        try:
            await self._ws.send(json.dumps(message))
        except websockets.ConnectionClosed as exc:
            raise SttError(f"Sarvam connection closed: {exc}") from exc

    async def finalize(self) -> Transcript:
        try:
            if self._error:
                raise self._error
            # Only a segment Sarvam has started but not answered can still hold words. A count, not a flag:
            # a late answer for an earlier segment must not end the wait for the last one. Speech without a
            # START_SPEECH yet can't be pending here, because finalize() runs after our VAD has heard
            # 0.5 s+ of silence, longer than Sarvam takes to signal a start.
            if self._ws and self._segment_open():
                try:
                    await asyncio.wait_for(self._ws.send(json.dumps({"type": "flush"})), timeout=self._finalize_timeout_s)
                    await asyncio.wait_for(self._wait_until_answered(), timeout=self._finalize_timeout_s)
                except TimeoutError:
                    log.info("Sarvam left a segment unanswered %.1fs after flush", self._finalize_timeout_s)
                except websockets.ConnectionClosed as exc:
                    raise SttError(f"Sarvam connection closed: {exc}") from exc
            if self._error:
                raise self._error
            language = max(self._languages, key=self._languages.get) if self._languages else None
            return Transcript(text=" ".join(self._segments).strip(), language=language)
        finally:
            await self.close()

    async def close(self) -> None:
        if self._reader:
            self._reader.cancel()
            self._reader = None
        if self._ws:
            ws, self._ws = self._ws, None
            await ws.close()

    def _segment_open(self) -> bool:
        return self._speech_started > self._speech_answered

    async def _wait_until_answered(self) -> None:
        while self._segment_open() and not self._error:
            await self._segment_arrived.wait()
            self._segment_arrived.clear()

    async def _read(self) -> None:
        try:
            async for raw in self._ws:
                self._handle(json.loads(raw))
            # The loop ends only when Sarvam closes the socket; close() cancels this task before closing it ourselves.
            self._fail(SttError("Sarvam closed the connection"))
        except websockets.ConnectionClosedError as exc:
            self._fail(SttError(f"Sarvam connection dropped: {exc}"))
        except Exception as exc:  # noqa: BLE001 - surfaced to the caller through finalize()
            self._fail(SttError(f"Sarvam reader failed: {exc}"))

    def _handle(self, message: dict) -> None:
        kind, data = message.get("type"), message.get("data") or {}
        if kind == "data":
            text = (data.get("transcript") or "").strip()
            if text:
                self._segments.append(text)
                language = data.get("language_code")
                if language:
                    self._languages[language] = self._languages.get(language, 0) + len(text)
                if self.on_partial:
                    try:
                        self.on_partial(" ".join(self._segments))
                    except Exception:  # noqa: BLE001 - a caller's callback must not stop transcription
                        log.exception("on_partial callback failed")
            self._speech_answered += 1
            self._segment_arrived.set()
        elif kind == "error":
            self._fail(SttError(f"Sarvam error {data.get('code')}: {data.get('error')}"))
        elif kind == "events":
            if data.get("signal_type") == "START_SPEECH":
                self._speech_started += 1

    def _fail(self, error: SttError) -> None:
        self._error = error
        self._segment_arrived.set()
