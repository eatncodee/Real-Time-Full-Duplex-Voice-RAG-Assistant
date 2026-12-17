"""One conversation in a room, half-duplex for now: greet → listen → transcribe → reply → listen …

Port of the turn loop in Trovex's driver/roomDriver.ts, minus the course logic:
- The mic goes through Silero VAD the whole time we listen. Audio is sent to STT only from speech start, plus
  PREROLL_MS before it so the first syllable isn't cut, which keeps Sarvam from transcribing silence.
- The next turn's STT socket is opened while the current turn is still being answered, so connecting (and any
  slow DNS lookup) is never on the path from end of speech to transcript.
- While the bot speaks, mic audio is dropped (half-duplex). Phase 5 replaces that with barge-in.

The reply comes from `respond`: text deltas, plus Searching when the model searches the documents (a filler
line is spoken then if nothing has been said yet). The route plugs in Brain.respond; tests use repeat_back.
"""

import asyncio
import logging
import random
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Protocol

from app.services.fillers import FILLERS
from app.voice.events import Fallback, Searching
from app.voice.stt.base import SAMPLE_RATE as MIC_SAMPLE_RATE
from app.voice.stt.base import SpeechRecognizer, SttError
from app.voice.text.sentences import SentenceChunker
from app.voice.text.tts_clean import clean_text_for_tts
from app.voice.tts.base import Reply, SpeechSynthesizer, TtsError
from app.voice.vad.silero import SileroVad, VadEventType

log = logging.getLogger(__name__)

GREETING = "Hi! Ask me anything, including about your documents."
PREROLL_MS = 300

Responder = Callable[[str], AsyncIterator[str | Searching]]


class Transport(Protocol):
    """What the session needs from the room (LiveKitBot, or a fake in tests)."""

    room_name: str
    on_audio: Callable[[bytes], Awaitable[None]] | None

    async def send(self, topic: str, data: dict | None = None) -> None: ...

    async def play(self, pcm: bytes) -> None: ...

    async def wait_for_playout(self) -> None: ...


async def repeat_back(text: str) -> AsyncIterator[str]:
    """A responder without an LLM, for tests."""
    yield f"You said: {text}"


class VoiceSession:
    def __init__(
        self,
        bot: Transport,
        synthesizer: SpeechSynthesizer,
        new_recognizer: Callable[[], SpeechRecognizer],
        respond: Responder,
        *,
        vad: SileroVad | None = None,
        greeting: str = GREETING,
    ):
        self._bot = bot
        self._synthesizer = synthesizer
        self._new_recognizer = new_recognizer
        self._respond = respond
        self._vad = vad or SileroVad()
        self._greeting = greeting
        self._mic: asyncio.Queue[bytes] = asyncio.Queue()
        self._next_recognizer: asyncio.Task[SpeechRecognizer] | None = None
        self._recognizer: SpeechRecognizer | None = None
        self._speech_end = 0.0
        self._reconnected = False
        self.turns = 0

    async def run(self) -> None:
        try:
            self._prepare_recognizer()
            await self._speak(_once(self._greeting))
            while True:
                text = await self._listen()
                if not text:
                    continue
                await self._speak(self._respond(text))
        finally:
            self._bot.on_audio = None
            await self._discard_recognizers()

    async def _listen(self) -> str:
        self._vad.reset()
        while not self._mic.empty():
            self._mic.get_nowait()
        preroll: deque[bytes] = deque()
        preroll_bytes = MIC_SAMPLE_RATE * 2 * PREROLL_MS // 1000
        utterance: list[bytes] = []
        await self._bot.send("state", {"state": "listening"})
        self._bot.on_audio = self._on_mic
        self._reconnected = False
        try:
            while True:
                pcm = await self._mic.get()
                events = self._vad.process(pcm)
                if self._recognizer is None:
                    preroll.append(pcm)
                    while sum(map(len, preroll)) - len(preroll[0]) >= preroll_bytes:
                        preroll.popleft()
                    if not any(e.type is VadEventType.START for e in events):
                        continue
                    await self._bot.send("state", {"state": "hearing"})
                    self._recognizer = await self._take_recognizer()
                    for frame in preroll:
                        await self._write(frame, utterance)
                    preroll.clear()
                else:
                    await self._write(pcm, utterance)
                if any(e.type is VadEventType.END for e in events):
                    break
        except SttError:
            log.exception("Speech-to-text failed in %s while the user spoke; skipping the turn", self._bot.room_name)
            if self._recognizer:
                await self._recognizer.close()
                self._recognizer = None
            # Let the user finish this sentence first. Listening again mid-sentence would hear a new START at
            # once and retry STT on every frame of it.
            while self._vad.speaking:
                self._vad.process(await self._mic.get())
            if self._next_recognizer is None:
                self._prepare_recognizer()
            await self._bot.send("state", {"state": "processing"})
            return ""
        finally:
            self._bot.on_audio = None

        speech_end = time.perf_counter()
        await self._bot.send("state", {"state": "processing"})
        recognizer, self._recognizer = self._recognizer, None
        self._prepare_recognizer()
        try:
            transcript = await recognizer.finalize()
        except SttError:
            log.exception("Speech-to-text failed in %s; listening again", self._bot.room_name)
            return ""
        self.turns += 1
        self._speech_end = speech_end
        stt_ms = (time.perf_counter() - speech_end) * 1000
        log.info("turn %d in %s: transcript %.0f ms after end of speech: %r", self.turns, self._bot.room_name, stt_ms, transcript.text)
        await self._bot.send("user-transcription", {"text": transcript.text, "language": transcript.language})
        await self._bot.send("metrics", {"turn": self.turns, "speech_end_to_transcript_ms": round(stt_ms)})
        return transcript.text.strip()

    async def _on_mic(self, pcm: bytes) -> None:
        self._mic.put_nowait(pcm)

    async def _write(self, pcm: bytes, utterance: list[bytes]) -> None:
        utterance.append(pcm)
        try:
            await self._recognizer.write(pcm)
        except SttError:
            # The socket opened ahead of time can be gone by the time the user speaks. Reconnect once per
            # utterance and resend it; a second failure skips the turn (_listen).
            if self._reconnected:
                raise
            self._reconnected = True
            log.warning("STT socket lost in %s; reconnecting and resending %d frames", self._bot.room_name, len(utterance))
            await self._recognizer.close()
            self._recognizer = self._new_recognizer()
            await self._recognizer.start()
            for frame in utterance:
                await self._recognizer.write(frame)

    async def _speak(self, deltas: AsyncIterator[str]) -> None:
        reply = None
        feeder = None
        first_audio = True
        finished = False
        try:
            reply = self._synthesizer.new_reply()
            feeder = asyncio.create_task(self._feed(reply, deltas))
            async for chunk in reply.chunks():
                if first_audio:
                    first_audio = False
                    await self._bot.send("state", {"state": "speaking"})
                    await self._metric("speech_end_to_first_audio_ms")
                await self._bot.play(chunk.pcm)
            await feeder
            finished = True
            await self._bot.wait_for_playout()
        except Exception:  # noqa: BLE001 - TTS or the responder failing ends one reply, not the conversation
            # Phase 6 adds a spoken apology; for now the turn is dropped and we listen again.
            log.exception("Reply failed in %s; listening again", self._bot.room_name)
        finally:
            if feeder:
                feeder.cancel()
                await asyncio.gather(feeder, return_exceptions=True)
            if reply and not finished:
                await reply.cancel()

    async def _feed(self, reply: Reply, deltas: AsyncIterator[str | Searching]) -> None:
        chunker = SentenceChunker()
        pushed = 0
        first_text = True
        try:
            async for delta in deltas:
                if isinstance(delta, Searching):
                    await self._metric("speech_end_to_search_ms")
                    # Say what is already written, or a filler if nothing is, while the search and the second
                    # LLM call run (~2-3 s of silence otherwise). The answer continues in the same reply.
                    for sentence in chunker.flush():
                        pushed += await self._push(reply, sentence)
                    if not pushed:
                        pushed += await self._push(reply, random.choice(FILLERS))
                    continue
                if first_text and delta.strip() and not isinstance(delta, Fallback):
                    first_text = False
                    await self._metric("speech_end_to_first_text_ms")
                for sentence in chunker.push(delta):
                    pushed += await self._push(reply, sentence)
            for sentence in chunker.flush():
                pushed += await self._push(reply, sentence)
            if pushed:
                await reply.end()
            else:
                # Ending a reply with no text leaves chunks() waiting for audio that never comes.
                await reply.cancel()
        except BaseException:
            await reply.cancel()
            raise
        finally:
            aclose = getattr(deltas, "aclose", None)
            if aclose:
                await aclose()

    async def _push(self, reply: Reply, sentence: str) -> bool:
        spoken = clean_text_for_tts(sentence)
        if not spoken:
            return False
        await reply.push(spoken)
        await self._bot.send("bot-transcription", {"text": spoken})
        return True

    async def _metric(self, name: str) -> None:
        """Sends the time since this turn's end of speech. Not for the greeting (turn 0)."""
        if not self.turns:
            return
        ms = (time.perf_counter() - self._speech_end) * 1000
        log.info("turn %d in %s: %s %.0f", self.turns, self._bot.room_name, name, ms)
        await self._bot.send("metrics", {"turn": self.turns, name: round(ms)})

    def _prepare_recognizer(self) -> None:
        async def open_one() -> SpeechRecognizer:
            recognizer = self._new_recognizer()
            try:
                await recognizer.start()
            except BaseException:
                await recognizer.close()
                raise
            return recognizer

        self._next_recognizer = asyncio.create_task(open_one())

    async def _take_recognizer(self) -> SpeechRecognizer:
        task, self._next_recognizer = self._next_recognizer, None
        try:
            return await task
        except SttError:
            log.warning("Opening STT ahead of time failed in %s; trying again now", self._bot.room_name, exc_info=True)
            recognizer = self._new_recognizer()
            await recognizer.start()
            return recognizer

    async def _discard_recognizers(self) -> None:
        if self._recognizer:
            await self._recognizer.close()
            self._recognizer = None
        if self._next_recognizer:
            task, self._next_recognizer = self._next_recognizer, None
            task.cancel()
            results = await asyncio.gather(task, return_exceptions=True)
            if not isinstance(results[0], BaseException):
                await results[0].close()


async def _once(text: str) -> AsyncIterator[str]:
    yield text
