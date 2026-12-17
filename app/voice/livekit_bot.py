"""The bot's side of a LiveKit room: audio in, audio out, and JSON messages on text-stream topics.

Port of Trovex's livekit-service.ts media layer. It knows rooms, tracks and frames, nothing about turns or RAG;
the session layer drives it through on_audio / play / clear_playout / send / on_message.
"""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable

from livekit import api, rtc

from app.voice.stt.base import SAMPLE_RATE as MIC_SAMPLE_RATE
from app.voice.tts.base import SAMPLE_RATE as BOT_SAMPLE_RATE

log = logging.getLogger(__name__)

BOT_IDENTITY = "assistant-bot"
MIC_FRAME_MS = 20
# How much synthesized audio the track buffers ahead of playback. Barge-in clears it with clear_playout().
PLAYOUT_QUEUE_MS = 2000

AudioHandler = Callable[[bytes], Awaitable[None]]
MessageHandler = Callable[[dict], Awaitable[None]]


def participant_token(
    *, api_key: str, api_secret: str, room: str, identity: str, name: str | None = None, ttl_s: int = 3600
) -> str:
    from datetime import timedelta

    token = (
        api.AccessToken(api_key, api_secret)
        .with_identity(identity)
        .with_name(name or identity)
        .with_ttl(timedelta(seconds=ttl_s))
        .with_grants(api.VideoGrants(room_join=True, room=room, can_publish=True, can_subscribe=True, can_publish_data=True))
    )
    return token.to_jwt()


class LiveKitBot:
    def __init__(self, *, url: str, api_key: str, api_secret: str, room_name: str, user_identity: str):
        self._url = url
        self._api_key = api_key
        self._api_secret = api_secret
        self.room_name = room_name
        self._user_identity = user_identity

        self.on_audio: AudioHandler | None = None
        self._message_handlers: dict[str, MessageHandler] = {}

        self._room = rtc.Room()
        self._source = rtc.AudioSource(BOT_SAMPLE_RATE, 1, queue_size_ms=PLAYOUT_QUEUE_MS)
        self._tasks: set[asyncio.Task] = set()
        self.user_joined = asyncio.Event()
        self.user_left = asyncio.Event()
        self._closed = False

    async def connect(self) -> None:
        self._room.on("track_subscribed", self._on_track_subscribed)
        self._room.on("participant_disconnected", self._on_participant_disconnected)
        self._room.on("disconnected", lambda *_: self.user_left.set())
        token = participant_token(
            api_key=self._api_key, api_secret=self._api_secret, room=self.room_name, identity=BOT_IDENTITY, name="Assistant"
        )
        await self._room.connect(self._url, token)
        track = rtc.LocalAudioTrack.create_audio_track("assistant-voice", self._source)
        await self._room.local_participant.publish_track(
            track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
        )
        log.info("Bot joined room %s", self.room_name)

    def on_message(self, topic: str, handler: MessageHandler) -> None:
        """Handles JSON messages the client sends with sendText(..., {topic})."""
        self._message_handlers[topic] = handler
        self._room.register_text_stream_handler(topic, self._text_stream_handler(topic))

    async def send(self, topic: str, data: dict | None = None) -> None:
        if self._closed or not self._room.isconnected():
            return
        try:
            await self._room.local_participant.send_text(json.dumps(data or {}), topic=topic)
        except Exception:  # noqa: BLE001 - a lost UI update must not stop the conversation
            log.warning("Could not send %s to the client", topic, exc_info=True)

    async def play(self, pcm: bytes) -> None:
        """Queues 24 kHz mono Int16 audio on the bot's track. Returns once it is queued, not played."""
        samples = len(pcm) // 2
        if samples:
            await self._source.capture_frame(rtc.AudioFrame(pcm, BOT_SAMPLE_RATE, 1, samples))

    async def wait_for_playout(self) -> None:
        await self._source.wait_for_playout()

    def clear_playout(self) -> None:
        """Drops audio queued but not yet played (barge-in)."""
        self._source.clear_queue()

    @property
    def queued_ms(self) -> float:
        return self._source.queued_duration * 1000

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self._source.aclose()
        await self._room.disconnect()
        log.info("Bot left room %s", self.room_name)

    def _on_track_subscribed(self, track: rtc.Track, _pub, participant: rtc.RemoteParticipant) -> None:
        if participant.identity != self._user_identity or track.kind != rtc.TrackKind.KIND_AUDIO:
            return
        self.user_joined.set()
        self._spawn(self._read_mic(track))

    def _on_participant_disconnected(self, participant: rtc.RemoteParticipant) -> None:
        if participant.identity == self._user_identity:
            self.user_left.set()

    async def _read_mic(self, track: rtc.Track) -> None:
        stream = rtc.AudioStream.from_track(
            track=track, sample_rate=MIC_SAMPLE_RATE, num_channels=1, frame_size_ms=MIC_FRAME_MS
        )
        try:
            async for event in stream:
                if self.on_audio:
                    await self.on_audio(bytes(event.frame.data))
        finally:
            await stream.aclose()

    def _text_stream_handler(self, topic: str):
        def handle(reader: rtc.TextStreamReader, participant_identity: str) -> None:
            if participant_identity != self._user_identity:
                return
            self._spawn(self._dispatch(topic, reader))

        return handle

    async def _dispatch(self, topic: str, reader: rtc.TextStreamReader) -> None:
        text = await reader.read_all()
        try:
            data = json.loads(text) if text else {}
        except json.JSONDecodeError:
            log.warning("Ignoring non-JSON message on %s", topic)
            return
        await self._message_handlers[topic](data)

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception():
            log.error("Bot task failed", exc_info=task.exception())
