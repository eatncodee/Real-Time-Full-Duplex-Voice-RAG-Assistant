"""One conversation in a room: greet → listen → transcribe → reply → listen …, and the user can talk over a reply.

Port of the turn loop in Trovex's driver/roomDriver.ts, minus the course logic:
- The mic goes through Silero VAD the whole time we listen. Audio is sent to STT only from speech start, plus
  PREROLL_MS before it so the first syllable isn't cut, which keeps Sarvam from transcribing silence.
- The next turn's STT socket is opened while the current turn is still being answered, so connecting (and any
  slow DNS lookup) is never on the path from end of speech to transcript.
- Barge-in: while the bot speaks, the mic goes to a stricter VAD. BARGE_IN_MS of voiced speech stops the reply
  (playout cleared, TTS and LLM cancelled), and the last CARRY_MS of mic audio becomes the start of the next turn,
  so the words that interrupted are transcribed too. `on_heard` gets only the sentences that fully played.

The reply comes from `respond`: text deltas, plus Searching when the model searches the documents (a filler
line is spoken then if nothing has been said yet). The route plugs in Brain.respond; tests use repeat_back.
"""

import asyncio
import json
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
from app.voice.tts.base import SAMPLE_RATE as BOT_SAMPLE_RATE
from app.voice.tts.base import Reply, SpeechSynthesizer, TtsError
from app.voice.vad.silero import SileroVad, VadEventType

log = logging.getLogger(__name__)

GREETING = "Hi! Ask me anything, including about your documents."
# Spoken instead of silence when a part of the pipeline fails (Phase 6).
DIDNT_CATCH = "Sorry, I didn't catch that. Could you say it again?"
REPLY_FAILED = "Sorry, something went wrong while I was answering. Could you ask that again?"
GOODBYE = "We've reached the time limit for this session. Thanks for talking with me. Goodbye!"
# A turn in progress at the time limit may finish, but only this much longer: noise, music or a stuck VAD can
# hold "speaking" forever while STT keeps billing.
TIME_LIMIT_GRACE_S = 60


class _TimeUp(Exception):
    """The session's time limit passed while nobody was speaking."""
PREROLL_MS = 300
# Barge-in: voiced speech needed to interrupt, at a stricter VAD threshold, so coughs, clicks and leftover echo
# don't. The carry must cover PREROLL_MS before the speech plus the BARGE_IN_MS of it, with room to spare.
BARGE_IN_MS = 300
BARGE_IN_THRESHOLD = 0.7
CARRY_MS = 1000
# While the user's voice is building up to BARGE_IN_MS (soft speech can take over a second), keep everything
# since it began, up to this cap (steady noise in the VAD's in-between band must not grow it forever).
MAX_CARRY_MS = 5000
BOT_BYTES_PER_MS = BOT_SAMPLE_RATE * 2 // 1000

Responder = Callable[[str], AsyncIterator[str | Searching]]


class Transport(Protocol):
    """What the session needs from the room (LiveKitBot, or a fake in tests)."""

    room_name: str
    on_audio: Callable[[bytes], Awaitable[None]] | None

    async def send(self, topic: str, data: dict | None = None) -> None: ...

    async def play(self, pcm: bytes) -> None: ...

    async def wait_for_playout(self) -> None: ...

    def clear_playout(self) -> None: ...

    @property
    def queued_ms(self) -> float: ...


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
        on_heard: Callable[[str], None] | None = None,
        barge_in: bool = True,
        meter=None,
        max_duration_s: float | None = None,
    ):
        self._bot = bot
        self._synthesizer = synthesizer
        self._new_recognizer = new_recognizer
        self._respond = respond
        self._vad = vad or SileroVad()
        self._barge_vad = SileroVad(threshold=BARGE_IN_THRESHOLD)
        self._on_heard = on_heard
        self._barge_in = barge_in
        self._meter = meter
        # Checked between turns and while waiting for speech: a turn in progress is never cut off.
        self._ends_at = time.monotonic() + max_duration_s if max_duration_s is not None else None
        self._greeting = greeting
        self._mic: asyncio.Queue[bytes] = asyncio.Queue()
        self._next_recognizer: asyncio.Task[SpeechRecognizer] | None = None
        self._recognizer: SpeechRecognizer | None = None
        self._speech_end = 0.0
        self._reconnected = False
        self._turn_metrics: dict = {}
        self._captions: list[asyncio.Task] = []
        self.turns = 0

    async def run(self) -> None:
        try:
            self._prepare_recognizer()
            carry = await self._speak(_once(self._greeting))
            while True:
                try:
                    if self._time_left() == 0 and not carry:  # carry: the user just started a turn by barging in
                        raise _TimeUp
                    text = await self._listen(carry)
                except _TimeUp:
                    log.info("Session %s reached its time limit", self._bot.room_name)
                    await self._speak(_once(GOODBYE), apology=True)
                    return
                carry = None
                if text is None:
                    carry = await self._speak(_once(DIDNT_CATCH), apology=True)
                    continue
                if not text:
                    continue
                carry = await self._speak(self._respond(text), record_heard=True)
                self._log_turn()
        finally:
            self._bot.on_audio = None
            await self._discard_recognizers()
            # After the recognizers are closed, so no new caption can start. Captions still in flight when the
            # session is cancelled (room closed mid-turn) must not be left unretrieved.
            for caption in self._captions:
                caption.cancel()
            await self._flush_captions()

    async def _listen(self, carry: list[bytes] | None = None) -> str | None:
        """Waits for the next utterance; None if speech-to-text failed (the user is told). `carry` is the audio that interrupted the bot, so it is heard first,
        followed by what arrived since; without it, audio left over from the bot's turn is dropped."""
        self._vad.reset()
        since = []
        while not self._mic.empty():
            since.append(self._mic.get_nowait())
        if carry is not None:
            for frame in [*carry, *since]:
                self._mic.put_nowait(frame)
        preroll: deque[bytes] = deque()
        preroll_bytes = MIC_SAMPLE_RATE * 2 * PREROLL_MS // 1000
        utterance: list[bytes] = []
        await self._bot.send("state", {"state": "listening"})
        self._bot.on_audio = self._on_mic
        self._reconnected = False
        try:
            while True:
                if self._ends_at is not None:
                    # Waiting for speech: up to the limit. Mid-utterance: up to the limit plus the grace.
                    grace = TIME_LIMIT_GRACE_S if self._recognizer is not None else 0
                    try:
                        pcm = await asyncio.wait_for(self._mic.get(), self._time_left(grace))
                    except TimeoutError:
                        raise _TimeUp from None
                else:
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
                    self._recognizer.on_partial = self._caption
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
            await self._flush_captions()
            await self._bot.send("state", {"state": "processing"})
            return None
        finally:
            self._bot.on_audio = None

        speech_end = time.perf_counter()
        await self._bot.send("state", {"state": "processing"})
        recognizer, self._recognizer = self._recognizer, None
        self._prepare_recognizer()
        try:
            transcript = await recognizer.finalize()
        except SttError:
            await self._flush_captions()
            log.exception("Speech-to-text failed in %s; asking the user to repeat", self._bot.room_name)
            return None
        await self._flush_captions()
        self.turns += 1
        self._speech_end = speech_end
        self._turn_metrics = {}
        stt_ms = (time.perf_counter() - speech_end) * 1000
        log.info("turn %d in %s: transcript %.0f ms after end of speech: %r", self.turns, self._bot.room_name, stt_ms, transcript.text)
        await self._bot.send("user-transcription", {"text": transcript.text, "language": transcript.language})
        self._turn_metrics["speech_end_to_transcript_ms"] = round(stt_ms)
        await self._bot.send("metrics", {"turn": self.turns, "speech_end_to_transcript_ms": round(stt_ms)})
        return transcript.text.strip()

    def _caption(self, text: str) -> None:
        """Live caption: Sarvam's finished segments so far, while the user is still talking. The final
        `user-transcription` replaces it. Called synchronously by the recognizer, so the send is a task."""
        self._captions.append(asyncio.create_task(self._bot.send("user-caption", {"text": text})))

    async def _flush_captions(self) -> None:
        # Awaited before user-transcription is sent, so a late caption can't overwrite the final text.
        captions, self._captions = self._captions, []
        for result in await asyncio.gather(*captions, return_exceptions=True):
            if isinstance(result, Exception):
                log.warning("Caption send failed in %s: %r", self._bot.room_name, result)

    async def _on_mic(self, pcm: bytes) -> None:
        self._mic.put_nowait(pcm)

    async def _write(self, pcm: bytes, utterance: list[bytes]) -> None:
        utterance.append(pcm)
        try:
            await self._recognizer.write(pcm)
            self._count("stt_seconds", len(pcm) / (MIC_SAMPLE_RATE * 2))
        except SttError:
            # The socket opened ahead of time can be gone by the time the user speaks. Reconnect once per
            # utterance and resend it; a second failure skips the turn (_listen).
            if self._reconnected:
                raise
            self._reconnected = True
            log.warning("STT socket lost in %s; reconnecting and resending %d frames", self._bot.room_name, len(utterance))
            await self._recognizer.close()
            self._recognizer = self._new_recognizer()
            self._recognizer.on_partial = self._caption
            await self._recognizer.start()
            for frame in utterance:
                await self._recognizer.write(frame)
            self._count("stt_seconds", sum(map(len, utterance)) / (MIC_SAMPLE_RATE * 2))  # resent: billed again

    async def _speak(
        self, deltas: AsyncIterator[str | Searching], *, record_heard: bool = False, apology: bool = False
    ) -> list[bytes] | None:
        """Speaks a reply. Returns the audio that interrupted it on barge-in, else None.

        If the reply fails (TTS or the responder), history keeps what was heard, Cartesia is reconnected if it
        was the cause, and REPLY_FAILED is spoken. An apology that fails itself is only logged.
        """
        failure: Exception | None = None
        failed_at: int | None = None
        reply = feeder = player = watcher = None
        stop = asyncio.Event()
        playback = _Playback()
        carry: deque[bytes] = deque()
        interrupted = False
        try:
            reply = self._synthesizer.new_reply()
            feeder = asyncio.create_task(self._feed(reply, deltas, playback))
            player = asyncio.create_task(self._play(reply, feeder, stop, playback))
            if self._barge_in:
                watcher = asyncio.create_task(self._watch_for_barge_in(carry))
            await asyncio.wait({t for t in (player, watcher) if t}, return_when=asyncio.FIRST_COMPLETED)
            if watcher and watcher.done() and watcher.exception():
                # A broken VAD must not read as the user talking (it would cut every reply). Finish this one
                # without barge-in.
                log.error("Barge-in watcher failed in %s; finishing the reply without it", self._bot.room_name, exc_info=watcher.exception())
                await player
            elif watcher and watcher.done():
                interrupted = True
                self._turn_metrics["interrupted"] = True
                if not player.done():
                    await self._interrupt(reply, feeder, player, stop, playback, record_heard)
                    return list(carry)
                # The reply ended just as the user started talking: nothing to stop, but keep their words.
                player.result()
                playback.finished = True
                return list(carry)
            player.result()
            playback.finished = True
        except Exception as exc:  # noqa: BLE001 - TTS or the responder failing ends one reply, not the conversation
            log.exception("Reply failed in %s", self._bot.room_name)
            failure = exc
            self._turn_metrics["failed"] = type(exc).__name__
            failed_at = playback.bytes - self._bot.queued_ms * BOT_BYTES_PER_MS
        finally:
            if not interrupted:
                self._bot.on_audio = None
            for task in (watcher, feeder):
                if task:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
            if player and not player.done():
                stop.set()
                self._bot.clear_playout()
                player.cancel()
                await asyncio.gather(player, return_exceptions=True)
            if reply and not playback.finished:
                await reply.cancel()
        # Only after the feeder is cancelled: the responder records its own text when it stops, and `heard` must
        # replace that. If the responder never started (new_reply failed), there is nothing of this turn to amend.
        if failed_at is not None and record_heard and self._on_heard and feeder:
            self._on_heard(playback.heard(failed_at))
        if failure is None or apology:
            return None
        if isinstance(failure, TtsError) and not await self._reconnect_tts():
            return None
        return await self._speak(_once(REPLY_FAILED), apology=True)

    async def _reconnect_tts(self) -> bool:
        try:
            await self._synthesizer.close()
            await self._synthesizer.start()
        except Exception:  # noqa: BLE001 - nothing more to try; the next reply will fail and say so in the log
            log.exception("Could not reconnect text-to-speech in %s", self._bot.room_name)
            return False
        log.info("Text-to-speech reconnected in %s", self._bot.room_name)
        return True

    async def _play(self, reply: Reply, feeder: asyncio.Task, stop: asyncio.Event, playback: "_Playback") -> None:
        first_audio = True
        async for chunk in reply.chunks():
            if stop.is_set():
                return
            if first_audio:
                first_audio = False
                await self._bot.send("state", {"state": "speaking"})
                await self._metric("speech_end_to_first_audio_ms")
            # Checked again: barge-in can fire during the sends above, and a chunk queued after the clear plays.
            if stop.is_set():
                return
            await self._bot.play(chunk.pcm)
            playback.played(chunk.segment, len(chunk.pcm))
        if stop.is_set():
            return
        await feeder
        playback.complete = True
        await self._bot.wait_for_playout()

    async def _watch_for_barge_in(self, carry: deque[bytes]) -> None:
        """Returns once the user has spoken BARGE_IN_MS over the bot; `carry` holds the last CARRY_MS of mic."""
        self._barge_vad.reset()
        while not self._mic.empty():
            self._mic.get_nowait()
        self._bot.on_audio = self._on_mic
        while True:
            pcm = await self._mic.get()
            carry.append(pcm)
            self._barge_vad.process(pcm)
            if self._barge_vad.voiced_ms >= BARGE_IN_MS:
                return
            limit_ms = CARRY_MS if self._barge_vad.voiced_ms == 0 else MAX_CARRY_MS
            _trim_to(carry, MIC_SAMPLE_RATE * 2 * limit_ms // 1000)

    async def _interrupt(
        self, reply: Reply, feeder: asyncio.Task, player: asyncio.Task, stop: asyncio.Event, playback: "_Playback", record_heard: bool
    ) -> None:
        started = time.perf_counter()
        # Where playout is must be read before clearing: clearing resets the queue's duration to zero.
        position = playback.bytes - self._bot.queued_ms * BOT_BYTES_PER_MS
        stop.set()
        self._bot.clear_playout()
        # Not cancelling the player: cancelling inside capture_frame can break the audio source. Clearing frees a
        # blocked capture or playout wait, cancelling the reply ends chunks(), and stop makes it return.
        await reply.cancel()
        feeder.cancel()
        await asyncio.gather(feeder, return_exceptions=True)
        done, _ = await asyncio.wait({player}, timeout=1.0)
        if not done:
            log.warning("Playback didn't stop within 1 s after barge-in in %s; cancelling it", self._bot.room_name)
            player.cancel()
            await asyncio.gather(player, return_exceptions=True)
        elif not player.cancelled() and player.exception():
            log.warning("Playback failed while stopping for barge-in in %s", self._bot.room_name, exc_info=player.exception())
        self._bot.clear_playout()
        heard = playback.heard(position)
        if record_heard and self._on_heard:
            self._on_heard(heard)
        log.info(
            "barge-in in %s: playback stopped %.0f ms after %d ms of user speech; heard %r",
            self._bot.room_name, (time.perf_counter() - started) * 1000, self._barge_vad.voiced_ms, heard,
        )
        await self._bot.send("interrupted", {"heard": heard})

    async def _feed(self, reply: Reply, deltas: AsyncIterator[str | Searching], playback: "_Playback") -> None:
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
                        pushed += await self._push(reply, playback, sentence)
                    if not pushed:
                        pushed += await self._push(reply, playback, random.choice(FILLERS))
                    continue
                if first_text and delta.strip() and not isinstance(delta, Fallback):
                    first_text = False
                    await self._metric("speech_end_to_first_text_ms")
                for sentence in chunker.push(delta):
                    pushed += await self._push(reply, playback, sentence)
            for sentence in chunker.flush():
                pushed += await self._push(reply, playback, sentence)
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

    async def _push(self, reply: Reply, playback: "_Playback", sentence: str) -> bool:
        spoken = clean_text_for_tts(sentence)
        if not spoken:
            return False
        segment = await reply.push(spoken)
        self._count(f"tts_chars:{getattr(self._synthesizer, 'name', None) or 'unknown'}", len(spoken))
        playback.texts[segment] = spoken
        await self._bot.send("bot-transcription", {"text": spoken})
        return True

    async def _metric(self, name: str) -> None:
        """Sends the time since this turn's end of speech. Not for the greeting (turn 0)."""
        if not self.turns:
            return
        ms = (time.perf_counter() - self._speech_end) * 1000
        self._turn_metrics.setdefault(name, round(ms))
        log.info("turn %d in %s: %s %.0f", self.turns, self._bot.room_name, name, ms)
        await self._bot.send("metrics", {"turn": self.turns, name: round(ms)})

    def _log_turn(self) -> None:
        """One JSON line per answered turn, for grepping and aggregating latency (ms since end of speech) and
        usage (units since the last turn, and their cost). Usage is written to the store here, once a turn."""
        usage = self._meter.flush() if self._meter else {}
        log.info(
            "turn_summary %s",
            json.dumps({"room": self._bot.room_name, "turn": self.turns, **self._turn_metrics, **({"usage": usage} if usage else {})}),
        )

    def _count(self, kind: str, units: float) -> None:
        if self._meter:
            self._meter.add(kind, units)

    def _time_left(self, grace: float = 0) -> float | None:
        if self._ends_at is None:
            return None
        return max(0.0, self._ends_at + grace - time.monotonic())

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


def _trim_to(frames: deque[bytes], max_bytes: int) -> None:
    """Drops the oldest frames while the rest still hold at least max_bytes."""
    while len(frames) > 1 and sum(map(len, frames)) - len(frames[0]) >= max_bytes:
        frames.popleft()


class _Playback:
    """Which sentence's audio has been queued how far, to tell what the user heard when they interrupt."""

    def __init__(self):
        self.texts: dict[int, str] = {}  # segment -> spoken sentence
        self.bytes = 0  # audio queued so far
        self._segment_end: dict[int, int] = {}  # segment -> self.bytes after its last chunk so far
        self.complete = False  # every segment's audio has arrived
        self.finished = False  # played to the end

    def played(self, segment: int, size: int) -> None:
        self.bytes += size
        self._segment_end[segment] = self.bytes

    def heard(self, position: float) -> str:
        """The sentences fully played by `position` (bytes), then "…" if the reply was cut."""
        heard = []
        for segment in sorted(self.texts):
            end = self._segment_end.get(segment)
            # A segment's audio is known to be whole only once a later one started, or the reply ended.
            whole = self.complete or any(s > segment for s in self._segment_end)
            if end is None or not whole or end > position:
                break
            heard.append(self.texts[segment])
        return " ".join(heard) + "…"


async def _once(text: str) -> AsyncIterator[str]:
    yield text
