import asyncio
import wave
from collections import deque
from pathlib import Path

import pytest

from app.voice.fakes import FakeRecognizer, FakeSynthesizer
from app.voice.livekit_bot import PLAYOUT_QUEUE_MS
from app.voice.session import PREROLL_MS, VoiceSession, repeat_back
from app.voice.stt.base import SttError
from app.voice.tts.base import TtsError

CLIPS = Path(__file__).resolve().parents[2] / "latency_tests"
FRAME = 640  # 20 ms at 16 kHz, what LiveKitBot delivers
SILENCE_1S = bytes(32000)

with wave.open(str(CLIPS / "golden_test_short.wav"), "rb") as _wf:
    SPEECH = _wf.readframes(_wf.getnframes())  # speech from 1.056 s to ~5.0 s


class FakeBot:
    """A room. Audio plays out `speedup` times faster than real time (0 = instantly)."""

    room_name = "voice-test"

    def __init__(self, speedup: float = 0):
        self.on_audio = None
        self.sent: list[tuple[str, dict]] = []
        self.played = bytearray()
        self.audio_while_speaking = 0
        self.speedup = speedup
        self.cleared = 0
        self.dropped_ms = 0.0  # queued audio thrown away by clear_playout, never heard
        self.slow_state_send = 0.0
        self.at_interrupt = None
        self.events: list[str] = []  # "play", "clear", "interrupted", in order
        self._ends_at = 0.0

    async def send(self, topic, data=None):
        self.sent.append((topic, data or {}))
        if topic == "interrupted":
            self.events.append("interrupted")
            # Snapshot now: the next turn may already be queuing audio by the time a test looks.
            self.at_interrupt = {"queued_ms": self.queued_ms, "heard_ms": self.heard_ms}
        if topic == "state" and self.slow_state_send:
            await asyncio.sleep(self.slow_state_send)

    async def play(self, pcm):
        # Like LiveKitBot: returns once queued, blocking while 2 s are already queued (clear_playout frees it).
        while self.queued_ms > PLAYOUT_QUEUE_MS:
            await asyncio.sleep(0.002)
        self.played.extend(pcm)
        self.events.append("play")
        if self.speedup:
            now = asyncio.get_running_loop().time()
            self._ends_at = max(now, self._ends_at) + len(pcm) / 48000 / self.speedup

    @property
    def queued_ms(self):
        """In real-time milliseconds of audio, like LiveKitBot."""
        if not self.speedup:
            return 0.0
        return max(0.0, self._ends_at - asyncio.get_running_loop().time()) * 1000 * self.speedup

    def clear_playout(self):
        self.events.append("clear")
        self.cleared += 1
        self.dropped_ms += self.queued_ms
        self._ends_at = 0.0

    @property
    def heard_ms(self):
        return len(self.played) / 48 - self.dropped_ms - self.queued_ms

    async def wait_for_playout(self):
        while self.queued_ms > 0:
            await asyncio.sleep(0.002)

    def states(self):
        return [d["state"] for t, d in self.sent if t == "state"]

    async def say(self, pcm: bytes):
        """Speaks into the room as the user once the session listens, like a mic sending 20 ms frames."""
        while self.on_audio is None or self.states()[-1:] != ["listening"]:
            await asyncio.sleep(0.001)
        for i in range(0, len(pcm), FRAME):
            if self.on_audio is None:
                self.audio_while_speaking += 1
                continue
            await self.on_audio(pcm[i : i + FRAME])
            await asyncio.sleep(0)

    async def wait_for(self, predicate, timeout=5):
        async def poll():
            while not predicate():
                await asyncio.sleep(0.005)

        await asyncio.wait_for(poll(), timeout)


class Recognizers:
    """Makes FakeRecognizers. broken_writes[i] = N makes recognizer i fail from its Nth write on (0 = first)."""

    def __init__(self, *transcripts, broken_writes=None, broken_starts=()):
        self.transcripts = list(transcripts)
        self.made: list[FakeRecognizer] = []
        self.broken_writes = broken_writes or {}
        self.broken_starts = set(broken_starts)

    def __call__(self):
        index = len(self.made)
        text = self.transcripts.pop(0) if self.transcripts else ""
        recognizer = FakeRecognizer(text)
        if index in self.broken_writes:
            fail_from = self.broken_writes[index]
            original = recognizer.write

            async def write(pcm, recognizer=recognizer):
                recognizer.writes = getattr(recognizer, "writes", 0) + 1
                if recognizer.writes > fail_from:
                    raise SttError("Sarvam closed the connection")
                await original(pcm)

            recognizer.write = write
        if index in self.broken_starts:
            async def start():
                raise SttError("connect failed")

            recognizer.start = start
        self.made.append(recognizer)
        return recognizer


async def start(bot, recognizers, respond=repeat_back, synthesizer=None, **options):
    session = VoiceSession(bot, synthesizer or FakeSynthesizer(), recognizers, respond, **options)
    task = asyncio.create_task(session.run())
    return session, task


async def stop(task):
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    if task.done() and not task.cancelled() and task.exception():
        raise task.exception()


async def test_a_turn_greets_listens_transcribes_and_replies():
    bot = FakeBot()
    synth = FakeSynthesizer()
    recognizers = Recognizers("what is in my notes")
    session, task = await start(bot, recognizers, synthesizer=synth)

    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    await stop(task)

    assert bot.states() == ["speaking", "listening", "hearing", "processing", "speaking", "listening"]
    assert ("user-transcription", {"text": "what is in my notes", "language": "en-IN"}) in bot.sent
    assert synth.replies[1].texts == ["You said: what is in my notes"]
    assert ("bot-transcription", {"text": "You said: what is in my notes"}) in bot.sent
    assert session.turns == 1
    metrics = [d for t, d in bot.sent if t == "metrics"]
    assert {"speech_end_to_transcript_ms", "speech_end_to_first_audio_ms"} <= {k for m in metrics for k in m}


async def test_stt_gets_the_speech_with_preroll_but_not_the_silence_before_it():
    bot = FakeBot()
    recognizers = Recognizers("hello")
    _, task = await start(bot, recognizers)

    lead = bytes(32000 * 2)  # 2 s of silence before the 1.056 s already at the start of the clip
    await bot.say(lead + SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    await stop(task)

    sent = bytes(recognizers.made[0].audio)
    spoken = lead + SPEECH
    speech_start = len(lead) + int(1.056 * 32000)
    first_sent = spoken.find(sent[: FRAME * 4])
    assert first_sent >= 0
    assert PREROLL_MS - 40 <= (speech_start - first_sent) / 32 <= PREROLL_MS + 80
    assert sent[: len(spoken) - first_sent] == spoken[first_sent:]  # nothing dropped up to the end of speech


async def test_the_next_turns_stt_socket_is_open_before_the_reply_starts():
    bot = FakeBot()
    synth = FakeSynthesizer()
    recognizers = Recognizers("one", "two")
    _, task = await start(bot, recognizers, synthesizer=synth)

    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: len(synth.replies) == 2)
    assert len(recognizers.made) == 2 and recognizers.made[1].started
    await stop(task)


async def test_two_turns_in_a_row():
    bot = FakeBot()
    synth = FakeSynthesizer()
    _, task = await start(bot, Recognizers("one", "two"), synthesizer=synth)

    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 3)
    await stop(task)

    assert [r.texts for r in synth.replies[1:]] == [["You said: one"], ["You said: two"]]


async def test_without_barge_in_mic_audio_is_ignored_while_the_bot_speaks():
    bot = FakeBot()
    synth = FakeSynthesizer(chunk_delay_s=0.02)
    recognizers = Recognizers("hello")
    session, task = await start(bot, recognizers, synthesizer=synth, barge_in=False)

    await bot.wait_for(lambda: bot.states() == ["speaking"])
    assert bot.on_audio is None
    # Frames already in flight when the bot started speaking reach the handler anyway; none may count.
    for i in range(0, len(SPEECH + SILENCE_1S), FRAME):
        await session._on_mic((SPEECH + SILENCE_1S)[i : i + FRAME])
    await bot.wait_for(lambda: bot.states().count("listening") == 1)
    await asyncio.sleep(0.1)
    await stop(task)

    assert bot.states() == ["speaking", "listening"]
    assert recognizers.made[0].audio == bytearray()


async def test_empty_transcript_gives_no_reply_and_listens_again():
    bot = FakeBot()
    synth = FakeSynthesizer()
    _, task = await start(bot, Recognizers("", "hello"), synthesizer=synth)

    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    await stop(task)

    assert len(synth.replies) == 1  # just the greeting
    assert bot.states()[-2:] == ["processing", "listening"]


async def test_a_lost_stt_socket_reconnects_and_resends_the_whole_utterance():
    # Review finding: failing on the first write left the resend untested. Fail mid-utterance instead.
    bot = FakeBot()
    recognizers = Recognizers("first try", "hello", broken_writes={0: 40})
    _, task = await start(bot, recognizers)

    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    await stop(task)

    first, second = recognizers.made[0], recognizers.made[1]
    assert first.closed
    assert len(first.audio) == 40 * FRAME
    assert bytes(second.audio).startswith(bytes(first.audio))  # the 40 frames sent before the failure, again
    assert len(second.audio) > len(SPEECH) * 0.7
    assert ("user-transcription", {"text": "hello", "language": "en-IN"}) in bot.sent


async def test_a_failed_reconnect_skips_the_turn_and_the_session_keeps_listening():
    # Review finding: a second STT failure used to end the whole session.
    bot = FakeBot()
    synth = FakeSynthesizer()
    recognizers = Recognizers("a", "b", "hello", broken_writes={0: 10, 1: 0})
    _, task = await start(bot, recognizers, synthesizer=synth)

    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    assert not task.done()
    # One skipped turn for the whole sentence, not a retry on every frame of it.
    # One skipped turn, told to the user, for the whole sentence, not a retry on every frame of it.
    assert bot.states() == ["speaking", "listening", "hearing", "processing", "speaking", "listening"]
    assert synth.replies[1].texts == ["Sorry, I didn't catch that.", "Could you say it again?"]
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 3)
    await stop(task)
    assert all(r.closed for r in recognizers.made[:2])
    assert ("user-transcription", {"text": "hello", "language": "en-IN"}) in bot.sent


async def test_stt_failing_on_the_last_frame_skips_the_turn_without_waiting_for_more_speech():
    # Review finding: the skip path waited for a second END, leaving the user stuck in "hearing".
    probe_bot, probe = FakeBot(), Recognizers("x")
    _, task = await start(probe_bot, probe)
    await probe_bot.say(SPEECH + SILENCE_1S)
    await probe_bot.wait_for(lambda: probe_bot.states().count("listening") == 2)
    await stop(task)
    writes = len(probe.made[0].audio) // FRAME

    bot = FakeBot()
    synth = FakeSynthesizer()
    recognizers = Recognizers("a", "b", "hello", broken_writes={0: writes - 1, 1: 0})
    _, task = await start(bot, recognizers, synthesizer=synth)
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2, timeout=2)
    # One skipped turn, told to the user, for the whole sentence, not a retry on every frame of it.
    assert bot.states() == ["speaking", "listening", "hearing", "processing", "speaking", "listening"]
    assert synth.replies[1].texts == ["Sorry, I didn't catch that.", "Could you say it again?"]
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 3)
    await stop(task)
    assert ("user-transcription", {"text": "hello", "language": "en-IN"}) in bot.sent


async def test_when_stt_cannot_connect_at_all_the_turn_is_skipped_not_the_session():
    # Review finding: the fallback connect failing used to end the session.
    bot = FakeBot()
    recognizers = Recognizers("a", "b", "hello", broken_starts={0, 1})
    _, task = await start(bot, recognizers)

    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    assert not task.done()
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 3)
    await stop(task)
    assert ("user-transcription", {"text": "hello", "language": "en-IN"}) in bot.sent


async def test_a_responder_error_skips_the_reply_and_closes_the_responder():
    closed = []

    async def broken(_text):
        try:
            yield "Half a sentence"
            raise RuntimeError("LLM down")
        finally:
            closed.append(True)

    bot = FakeBot()
    synth = FakeSynthesizer()
    _, task = await start(bot, Recognizers("hello"), respond=broken, synthesizer=synth)
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    assert not task.done()
    await stop(task)
    assert closed and synth.replies[1].cancelled


async def test_stt_failure_skips_the_turn_and_the_session_keeps_listening():
    bot = FakeBot()
    recognizers = Recognizers("hello")
    original = recognizers.__call__

    def failing():
        recognizer = original()
        if len(recognizers.made) == 1:
            async def finalize():
                raise SttError("boom")

            recognizer.finalize = finalize
        return recognizer

    _, task = await start(bot, failing)
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    assert not task.done()
    await stop(task)
    assert not any(t == "user-transcription" for t, _ in bot.sent)


async def test_tts_failure_skips_the_reply_and_the_session_keeps_listening():
    bot = FakeBot()
    synth = FakeSynthesizer()
    original = synth.new_reply

    def new_reply():
        reply = original()
        if len(synth.replies) == 2:
            async def chunks():
                raise TtsError("boom")
                yield

            reply.chunks = chunks
        return reply

    synth.new_reply = new_reply
    _, task = await start(bot, Recognizers("hello"), synthesizer=synth)
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    assert not task.done()
    await stop(task)
    assert synth.replies[1].cancelled


async def test_a_reply_with_no_text_does_not_hang():
    async def nothing(_text):
        return
        yield

    bot = FakeBot()
    synth = FakeSynthesizer()
    _, task = await start(bot, Recognizers("hello"), respond=nothing, synthesizer=synth)
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    await stop(task)
    assert synth.replies[1].cancelled and synth.replies[1].texts == []


async def test_ending_the_session_closes_every_stt_socket():
    bot = FakeBot()
    recognizers = Recognizers("hello")
    _, task = await start(bot, recognizers)

    feeder = asyncio.create_task(bot.say(SPEECH))  # stop mid-utterance
    await bot.wait_for(lambda: "hearing" in bot.states())
    await stop(task)
    await feeder

    assert recognizers.made and all(r.closed for r in recognizers.made)
    assert bot.on_audio is None


@pytest.mark.parametrize("text", ["Hello there.", "One. Two! Three?"])
async def test_reply_text_is_sent_to_tts_sentence_by_sentence(text):
    async def respond(_):
        for word in text.split(" "):
            yield word + " "

    bot = FakeBot()
    synth = FakeSynthesizer()
    _, task = await start(bot, Recognizers("hi"), respond=respond, synthesizer=synth)
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    await stop(task)
    assert " ".join(synth.replies[1].texts) == text


def scripted_reply(*events):
    async def respond(_text):
        for event in events:
            yield event

    return respond


async def run_one_turn(respond):
    bot = FakeBot()
    synth = FakeSynthesizer()
    _, task = await start(bot, Recognizers("question"), respond=respond, synthesizer=synth)
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    await stop(task)
    return bot, synth.replies[1].texts


async def test_a_search_with_nothing_said_yet_speaks_a_filler_then_the_answer_in_one_reply():
    from app.services.fillers import FILLERS
    from app.voice.events import Searching

    bot, texts = await run_one_turn(scripted_reply(Searching(["q"]), "He solved ", "400 problems."))

    assert texts[0] in FILLERS
    assert texts[1:] == ["He solved 400 problems."]
    metrics = {k for t, d in bot.sent if t == "metrics" for k in d}
    assert {"speech_end_to_search_ms", "speech_end_to_first_text_ms", "speech_end_to_first_audio_ms"} <= metrics


async def test_text_written_before_the_search_is_spoken_instead_of_a_filler():
    from app.voice.events import Searching

    _, texts = await run_one_turn(scripted_reply("Let me look that up", Searching(["q"]), "It is 400."))

    assert texts == ["Let me look that up", "It is 400."]


async def test_no_filler_once_a_sentence_was_already_spoken():
    from app.voice.events import Searching

    _, texts = await run_one_turn(scripted_reply("Sure, checking your documents now. ", Searching(["q"]), "It is 400."))

    assert texts == ["Sure, checking your documents now.", "It is 400."]


async def test_markdown_is_cleaned_before_tts_and_empty_sentences_are_skipped():
    bot, texts = await run_one_turn(scripted_reply("**The bold answer is here.**\n", "### \n", "See https://x.y now."))

    assert texts == ["The bold answer is here.", "See now."]
    assert ("bot-transcription", {"text": "The bold answer is here."}) in bot.sent


async def test_a_filler_is_still_spoken_when_the_text_before_the_search_is_only_markdown():
    # Review finding: a pending "**" counted as text, then cleaned to nothing: silence during the search.
    from app.services.fillers import FILLERS
    from app.voice.events import Searching

    _, texts = await run_one_turn(scripted_reply("**", Searching(["q"]), "It is 400."))

    assert texts[0] in FILLERS and texts[1:] == ["It is 400."]


async def test_the_apology_does_not_count_as_llm_first_text():
    from app.voice.brain import NO_ANSWER

    bot, texts = await run_one_turn(scripted_reply(NO_ANSWER))

    assert " ".join(texts) == NO_ANSWER
    metrics = {k for t, d in bot.sent if t == "metrics" for k in d}
    assert "speech_end_to_first_text_ms" not in metrics
    assert "speech_end_to_first_audio_ms" in metrics



# --- Barge-in ---------------------------------------------------------------------------------------------

LONG_ANSWER = "First sentence of the answer. Second sentence comes next. Third one is here. Fourth and last."


def words_ms(text):
    return len(text.split()) * 250  # FakeSynthesizer: 250 ms of audio per word


# The clip from 300 ms before its speech: what a user talking over the bot sends.
INTERRUPTION = SPEECH[int(1.056 * 32000) - 9600 :]


async def talk_over(bot, pcm=INTERRUPTION):
    """Speaks while the bot is speaking (on_audio is set by the barge-in watcher). Frames go in as fast as the
    session takes them, so barge-in fires within a few ms of calling this."""
    while bot.on_audio is None or bot.states()[-1:] != ["speaking"]:
        await asyncio.sleep(0.001)
    for i in range(0, len(pcm), FRAME):
        if bot.on_audio:
            await bot.on_audio(pcm[i : i + FRAME])
        await asyncio.sleep(0)


async def answer_slowly(_text):
    for word in LONG_ANSWER.split(" "):
        yield word + " "


async def test_talking_over_the_reply_stops_it_and_the_interruption_becomes_the_next_turn():
    bot = FakeBot(speedup=10)
    synth = FakeSynthesizer()
    heard = []
    recognizers = Recognizers("first question", "wait, stop")
    _, task = await start(bot, recognizers, respond=answer_slowly, synthesizer=synth, on_heard=heard.append)

    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("speaking") == 2)
    before = bot.heard_ms
    await talk_over(bot, INTERRUPTION + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 3)
    heard_of_reply = bot.at_interrupt["heard_ms"] - before
    queued_after = bot.at_interrupt["queued_ms"]
    await stop(task)

    assert any(t == "interrupted" for t, _ in bot.sent)
    assert bot.cleared >= 1
    reply = synth.replies[1]
    assert reply.cancelled
    # Interrupted at once: the user heard only a fraction of the 4 s answer, and nothing stays queued.
    assert heard_of_reply < words_ms(LONG_ANSWER) / 2
    assert queued_after == 0
    # The interrupting speech was transcribed as the next turn, from its start (pre-roll included).
    assert ("user-transcription", {"text": "wait, stop", "language": "en-IN"}) in bot.sent
    assert len(recognizers.made[1].audio) > len(SPEECH) * 0.7
    assert heard == ["…"]  # interrupted within ms: no sentence had fully played


async def test_history_keeps_only_the_sentences_that_were_fully_heard():
    bot = FakeBot(speedup=5)
    synth = FakeSynthesizer()
    heard = []
    _, task = await start(bot, Recognizers("q", "stop"), respond=answer_slowly, synthesizer=synth, on_heard=heard.append)

    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("speaking") == 2)
    before = bot.heard_ms
    # Sentence 1 is 5 words (1.25 s of audio), sentence 2 ends at 2.25 s. Interrupt at ~1.6 s (0.32 s at 5x).
    await asyncio.sleep(0.32)
    await talk_over(bot)
    await bot.wait_for(lambda: any(t == "interrupted" for t, _ in bot.sent))
    heard_of_reply = bot.heard_ms - before
    await stop(task)

    assert 1250 < heard_of_reply < 2250
    assert heard == ["First sentence of the answer.…"]


async def test_a_cough_does_not_interrupt():
    bot = FakeBot(speedup=10)
    synth = FakeSynthesizer()
    _, task = await start(bot, Recognizers("q"), respond=answer_slowly, synthesizer=synth)

    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("speaking") == 2)
    speech_start = int(1.056 * 32000)
    cough = SPEECH[speech_start : speech_start + 6400]  # 200 ms of voice, under BARGE_IN_MS
    await talk_over(bot, cough + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    await stop(task)

    assert not any(t == "interrupted" for t, _ in bot.sent)
    assert not synth.replies[1].cancelled


async def test_interrupting_while_the_brain_is_still_searching_cancels_it():
    from app.voice.events import Searching

    released = asyncio.Event()
    closed = []

    async def slow_search(_text):
        try:
            yield Searching(["q"])
            await released.wait()  # the search never finishes on its own
            yield "Too late."
        finally:
            closed.append(True)

    bot = FakeBot(speedup=10)
    synth = FakeSynthesizer()
    heard = []
    _, task = await start(bot, Recognizers("q", "never mind"), respond=slow_search, synthesizer=synth, on_heard=heard.append)

    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("speaking") == 2)  # the filler plays
    await talk_over(bot, INTERRUPTION + SILENCE_1S)
    # The next turn searches forever too; its filler playing is enough.
    await bot.wait_for(lambda: bot.states().count("speaking") == 3)
    await stop(task)

    assert closed[0] is True
    assert heard == ["…"]  # cut inside the filler
    assert "Too late." not in synth.replies[1].texts
    assert ("user-transcription", {"text": "never mind", "language": "en-IN"}) in bot.sent


async def test_two_interruptions_in_a_row():
    bot = FakeBot(speedup=10)
    synth = FakeSynthesizer()
    _, task = await start(bot, Recognizers("q1", "q2", "q3"), respond=answer_slowly, synthesizer=synth)

    await bot.say(SPEECH + SILENCE_1S)
    for n in (2, 3):
        await bot.wait_for(lambda n=n: bot.states().count("speaking") == n)
        await talk_over(bot, INTERRUPTION + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("speaking") == 4)
    await stop(task)

    assert sum(t == "interrupted" for t, _ in bot.sent) == 2
    assert [r.cancelled for r in synth.replies[1:3]] == [True, True]


async def test_no_audio_is_played_after_the_interruption():
    bot = FakeBot(speedup=10)
    synth = FakeSynthesizer()
    _, task = await start(bot, Recognizers("q", "stop"), respond=answer_slowly, synthesizer=synth)

    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("speaking") == 2)
    await talk_over(bot)
    await bot.wait_for(lambda: any(t == "interrupted" for t, _ in bot.sent))
    played_at_interrupt = len(bot.played)
    await asyncio.sleep(0.3)
    await stop(task)

    assert len(bot.played) == played_at_interrupt



async def test_a_chunk_already_on_its_way_is_not_played_after_the_interruption():
    # Review finding: barge-in during the slow "speaking" send let the player queue a chunk after the first clear.
    bot = FakeBot(speedup=10)
    bot.slow_state_send = 0.1
    synth = FakeSynthesizer()
    _, task = await start(bot, Recognizers("q", "stop"), respond=answer_slowly, synthesizer=synth)

    await bot.say(SPEECH + SILENCE_1S)
    feeder = asyncio.create_task(talk_over_soon(bot))
    await bot.wait_for(lambda: bot.at_interrupt is not None)
    await stop(task)
    await feeder

    assert bot.at_interrupt["queued_ms"] == 0
    # Not even briefly: no chunk may be queued between the first clear and the interruption being sent.
    first_clear = bot.events.index("clear")
    assert "play" not in bot.events[first_clear : bot.events.index("interrupted")]


async def talk_over_soon(bot):
    """Talks while the bot's (slow) 'speaking' send is still in flight, before its first chunk is queued."""
    while bot.on_audio is None or bot.states().count("speaking") < 2:
        await asyncio.sleep(0.001)
    for i in range(0, len(INTERRUPTION), FRAME):
        if bot.on_audio:
            await bot.on_audio(INTERRUPTION[i : i + FRAME])
        await asyncio.sleep(0)


async def test_playback_is_cleared_before_the_tts_reply_is_cancelled():
    # Audio must stop first; cancelling Cartesia and the LLM can take a while.
    bot = FakeBot(speedup=10)
    synth = FakeSynthesizer()
    queued_when_cancelled = []
    original = synth.new_reply

    def new_reply():
        reply = original()
        cancel = reply.cancel

        async def recording_cancel():
            queued_when_cancelled.append(bot.queued_ms)
            await cancel()

        reply.cancel = recording_cancel
        return reply

    synth.new_reply = new_reply
    _, task = await start(bot, Recognizers("q", "stop"), respond=answer_slowly, synthesizer=synth)
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("speaking") == 2)
    await talk_over(bot)
    await bot.wait_for(lambda: bot.at_interrupt is not None)
    await stop(task)

    assert queued_when_cancelled[0] == 0


async def test_interrupting_the_greeting_records_nothing_in_history():
    bot = FakeBot(speedup=10)
    synth = FakeSynthesizer()
    heard = []
    _, task = await start(bot, Recognizers("hello"), synthesizer=synth, on_heard=heard.append)

    await talk_over(bot)
    await bot.wait_for(lambda: bot.at_interrupt is not None)
    await bot.wait_for(lambda: bot.states().count("listening") == 1)
    await stop(task)

    assert synth.replies[0].cancelled
    assert heard == []


async def test_a_failing_barge_in_vad_does_not_cut_the_reply():
    # Review finding: a watcher exception was treated as the user talking, cutting every reply.
    bot = FakeBot(speedup=10)
    synth = FakeSynthesizer()
    session, task = await start(bot, Recognizers("q"), respond=answer_slowly, synthesizer=synth)

    def broken(_pcm):
        raise RuntimeError("onnx failed")

    session._barge_vad.process = broken
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("speaking") == 2)
    await talk_over(bot)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    await stop(task)

    assert bot.at_interrupt is None
    assert not synth.replies[1].cancelled


async def test_the_carry_keeps_soft_speech_from_its_start_but_not_long_silence_before_it():
    from app.voice.session import CARRY_MS

    session = VoiceSession(FakeBot(), FakeSynthesizer(), Recognizers(), repeat_back)
    # 3 s of silence, then soft speech that needs 1.6 s to reach 300 ms of voiced chunks.
    probabilities = [0.1] * 94 + [0.9, 0.6, 0.6, 0.6, 0.6] * 10
    values = iter(probabilities)
    session._barge_vad._probability = lambda _chunk: next(values)
    carry = deque()
    watcher = asyncio.create_task(session._watch_for_barge_in(carry))
    await asyncio.sleep(0)
    for _ in probabilities:
        await session._on_mic(bytes(1024))  # one 512-sample chunk per frame
    await asyncio.wait_for(watcher, 2)

    carried_ms = sum(map(len, carry)) / 32
    speech_ms = 50 * 32
    assert speech_ms <= carried_ms <= speech_ms + CARRY_MS + 32



def test_heard_counts_only_sentences_whose_audio_is_known_to_be_whole():
    from app.voice.session import _Playback

    playback = _Playback()
    playback.texts = {0: "One.", 1: "Two."}
    playback.played(0, 4800)
    # Segment 0's audio may still be arriving (no later segment, reply not complete), however far playout is.
    assert playback.heard(10**9) == "…"
    playback.played(1, 4800)
    assert playback.heard(4800) == "One.…"
    assert playback.heard(4799) == "…"
    playback.complete = True
    assert playback.heard(9600) == "One. Two.…"


# --- Phase 6: failures are spoken, not silent --------------------------------------------------------------


def synth_whose_reply_fails(fail_reply_index, *, reconnect_ok=True, after_chunks=1):
    """A FakeSynthesizer whose Nth reply dies with TtsError after some audio, and that counts reconnects."""
    synth = FakeSynthesizer()
    synth.restarts = 0
    original_new_reply, original_start = synth.new_reply, synth.start

    def new_reply():
        reply = original_new_reply()
        if len(synth.replies) - 1 == fail_reply_index:
            chunks = reply.chunks

            async def failing():
                n = 0
                async for chunk in chunks():
                    yield chunk
                    n += 1
                    if n == after_chunks:
                        raise TtsError("Cartesia connection was reset")

            reply.chunks = failing
        return reply

    async def start():
        synth.restarts += 1
        if not reconnect_ok:
            raise TtsError("still down")
        await original_start()

    synth.new_reply = new_reply
    synth.start = start
    return synth


async def test_tts_dying_mid_answer_reconnects_apologises_and_keeps_what_was_heard():
    from app.voice.session import REPLY_FAILED

    bot = FakeBot()
    synth = synth_whose_reply_fails(1, after_chunks=6)  # "First sentence of the answer." is 5 chunks
    heard = []
    _, task = await start(bot, Recognizers("q", "next"), respond=answer_slowly, synthesizer=synth, on_heard=heard.append)

    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 3)
    await stop(task)

    assert synth.restarts == 1
    assert " ".join(synth.replies[2].texts) == REPLY_FAILED
    assert heard == ["First sentence of the answer.…"]
    assert synth.replies[3].texts  # the next question was answered on the new connection


async def test_when_tts_cannot_reconnect_the_session_still_listens():
    bot = FakeBot()
    synth = synth_whose_reply_fails(1, reconnect_ok=False)
    _, task = await start(bot, Recognizers("q"), respond=answer_slowly, synthesizer=synth)

    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    assert not task.done()
    await stop(task)

    assert synth.restarts == 1
    assert len(synth.replies) == 2  # no apology attempted without a voice


async def test_an_llm_failure_mid_answer_is_apologised_for_without_reconnecting_tts():
    from app.voice.session import REPLY_FAILED

    async def breaks(_text):
        yield "Half of an answer here. "
        raise RuntimeError("LLM stream stalled")

    bot = FakeBot()
    synth = synth_whose_reply_fails(-1)  # no TTS failure
    _, task = await start(bot, Recognizers("q"), respond=breaks, synthesizer=synth)

    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    await stop(task)

    assert synth.restarts == 0
    assert " ".join(synth.replies[2].texts) == REPLY_FAILED


async def test_a_failing_apology_is_not_retried_forever():
    bot = FakeBot()
    synth = synth_whose_reply_fails(1, after_chunks=1)
    original_new_reply = synth.new_reply

    def every_reply_after_the_greeting_fails():
        reply = original_new_reply()
        if len(synth.replies) > 1:
            async def failing():
                raise TtsError("down")
                yield

            reply.chunks = failing
        return reply

    synth.new_reply = every_reply_after_the_greeting_fails
    _, task = await start(bot, Recognizers("q"), respond=answer_slowly, synthesizer=synth)

    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    await stop(task)

    assert len(synth.replies) == 3  # the greeting, the failed answer, one failed apology


async def test_stt_failure_is_told_to_the_user():
    from app.voice.session import DIDNT_CATCH

    bot = FakeBot()
    synth = FakeSynthesizer()
    recognizers = Recognizers("hello")
    original = recognizers.__call__

    def failing():
        recognizer = original()
        if len(recognizers.made) == 1:
            async def finalize():
                raise SttError("boom")

            recognizer.finalize = finalize
        return recognizer

    _, task = await start(bot, failing, synthesizer=synth)
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    await stop(task)

    assert " ".join(synth.replies[1].texts) == DIDNT_CATCH


async def test_each_answered_turn_logs_one_json_summary(caplog):
    import json
    import logging

    caplog.set_level(logging.INFO, logger="app.voice.session")
    bot = FakeBot()
    _, task = await start(bot, Recognizers("one", "two"))
    for n in (2, 3):
        await bot.say(SPEECH + SILENCE_1S)
        await bot.wait_for(lambda n=n: bot.states().count("listening") == n)
    await stop(task)

    summaries = [json.loads(r.getMessage().split(" ", 1)[1]) for r in caplog.records if r.getMessage().startswith("turn_summary ")]
    assert [s["turn"] for s in summaries] == [1, 2]
    assert {"room", "speech_end_to_transcript_ms", "speech_end_to_first_text_ms", "speech_end_to_first_audio_ms"} <= set(summaries[0])


def brain_with(monkeypatch, *answers):
    """A real Brain over a fake LLM that streams each answer word by word, slowly, like Gemini."""
    import app.services.streaming as streaming
    from types import SimpleNamespace as NS

    from app.voice.brain import Brain

    pending = list(answers)

    async def create(**kwargs):
        words = pending.pop(0).split(" ")

        async def stream():
            for word in words:
                await asyncio.sleep(0.05)
                yield NS(choices=[NS(delta=NS(content=word + " ", tool_calls=None), finish_reason=None)])

        return stream()

    monkeypatch.setattr(streaming.client.chat.completions, "create", create)
    return Brain()


async def test_a_tts_failure_while_the_llm_still_streams_leaves_one_assistant_message_of_what_was_heard(monkeypatch):
    # Review finding: on_heard ran before the responder stopped, so history got the heard text AND the full answer.
    long = "First sentence here. " + " ".join(["more words that are never heard."] * 10)
    brain = brain_with(monkeypatch, long)
    bot = FakeBot()
    synth = synth_whose_reply_fails(1, after_chunks=4)  # "First sentence here." is 3 chunks; the 4th is unheard
    _, task = await start(bot, Recognizers("q"), respond=brain.respond, synthesizer=synth, on_heard=brain.heard)

    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    await stop(task)

    assert brain.history == [{"role": "user", "content": "q"}, {"role": "assistant", "content": "First sentence here.…"}]


async def test_a_reply_that_cannot_start_leaves_the_previous_answer_alone(monkeypatch):
    # Review finding: new_reply() raising called on_heard("…"), overwriting the last turn's answer.
    brain = brain_with(monkeypatch, "Paris.")
    bot = FakeBot()
    synth = FakeSynthesizer()
    _, task = await start(bot, Recognizers("one", "two"), respond=brain.respond, synthesizer=synth, on_heard=brain.heard)
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)

    def broken():
        raise TtsError("new_reply() before start()")

    synth.new_reply = broken
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("processing") == 2)
    await asyncio.sleep(0.2)
    await stop(task)

    assert brain.history == [{"role": "user", "content": "one"}, {"role": "assistant", "content": "Paris. "}]


# --- Phase 7: live captions ---------------------------------------------------------------------------------


def captioning(recognizers, segments_at=(10, 30)):
    """Makes each recognizer report a finished segment (on_partial) after the given numbers of writes."""
    make = recognizers.__call__

    def new():
        recognizer = make()
        write = recognizer.write

        async def captioned_write(pcm):
            await write(pcm)
            recognizer.writes_seen = getattr(recognizer, "writes_seen", 0) + 1
            if recognizer.writes_seen in segments_at and recognizer.on_partial:
                recognizer.on_partial(f"segment after {recognizer.writes_seen}")

        recognizer.write = captioned_write
        return recognizer

    return new


async def test_captions_stream_while_the_user_talks_and_the_final_transcript_comes_last():
    bot = FakeBot()
    _, task = await start(bot, captioning(Recognizers("the final words")))
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    await stop(task)

    topics = [(t, d.get("text")) for t, d in bot.sent if t in ("user-caption", "user-transcription")]
    assert topics == [
        ("user-caption", "segment after 10"),
        ("user-caption", "segment after 30"),
        ("user-transcription", "the final words"),
    ]
    first_caption = next(i for i, (t, _) in enumerate(bot.sent) if t == "user-caption")
    processing = [i for i, (t, d) in enumerate(bot.sent) if t == "state" and d["state"] == "processing"][0]
    assert first_caption < processing  # sent while the user is still talking


async def test_captions_continue_after_an_stt_reconnect():
    bot = FakeBot()
    recognizers = Recognizers("", "after reconnect", broken_writes={0: 3})
    _, task = await start(bot, captioning(recognizers, segments_at=(40,)))
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: any(t == "user-transcription" for t, _ in bot.sent))
    await stop(task)

    assert [d["text"] for t, d in bot.sent if t == "user-caption"] == ["segment after 40"]


async def test_a_caption_from_the_final_flush_still_lands_before_the_transcript():
    # Sarvam's flush can report one more segment (on_partial) inside finalize(); its send may be slower than
    # the transcript's, and the page would then show the caption over the final text.
    bot = FakeBot()
    recognizers = Recognizers("final text")
    make = recognizers.__call__

    def new():
        recognizer = make()
        finalize = recognizer.finalize

        async def finalize_with_a_last_segment():
            recognizer.on_partial("last segment")
            return await finalize()

        recognizer.finalize = finalize_with_a_last_segment
        return recognizer

    send = bot.send

    async def slow_captions(topic, data=None):
        if topic == "user-caption":
            await asyncio.sleep(0.05)
        await send(topic, data)

    bot.send = slow_captions
    _, task = await start(bot, new)
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    await stop(task)

    assert [t for t, _ in bot.sent if t in ("user-caption", "user-transcription")] == ["user-caption", "user-transcription"]


async def test_closing_the_room_mid_turn_leaves_no_caption_task_behind():
    # Review finding: cancelled while finalize() waited, a caption send that then failed was never retrieved.
    bot = FakeBot()
    recognizers = Recognizers("text")
    make = recognizers.__call__
    finalizing = asyncio.Event()

    def new():
        recognizer = make()

        async def hangs_after_a_last_segment():
            recognizer.on_partial("last segment")
            finalizing.set()
            await asyncio.sleep(60)

        recognizer.finalize = hangs_after_a_last_segment
        return recognizer

    send = bot.send

    async def room_closed_for_captions(topic, data=None):
        if topic == "user-caption":
            await asyncio.sleep(0.05)
            raise ConnectionError("room closed")
        await send(topic, data)

    bot.send = room_closed_for_captions
    session, task = await start(bot, new)
    unretrieved = []
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(lambda _loop, context: unretrieved.append(context["message"]))
    try:
        await bot.say(SPEECH + SILENCE_1S)
        await asyncio.wait_for(finalizing.wait(), 5)
        await stop(task)
        await asyncio.sleep(0.1)
        import gc

        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(None)

    assert session._captions == []
    assert unretrieved == []


# --- Usage and the session time limit ----------------------------------------------------------------------


async def test_a_turn_counts_its_stt_audio_and_tts_characters_and_logs_them(caplog):
    import json
    import logging

    from app.services.usage import Meter

    caplog.set_level(logging.INFO, logger="app.voice.session")
    meter = Meter(None, "s", "tester", {"stt_seconds": 0.001})
    bot = FakeBot()
    synth = FakeSynthesizer()
    synth.name = "sarvam"
    session = VoiceSession(bot, synth, Recognizers("what is this"), repeat_back, meter=meter)
    task = asyncio.create_task(session.run())
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    await stop(task)

    summary = next(json.loads(r.getMessage().split(" ", 1)[1]) for r in caplog.records if r.getMessage().startswith("turn_summary "))
    usage = summary["usage"]
    # From speech start (with pre-roll) to the VAD's end of turn: most of the 1 s clip plus the silence window.
    assert 0.5 < usage["stt_seconds"] < len(SPEECH + SILENCE_1S) / 32000
    spoken = sum(len(t) for reply in synth.replies for t in reply.texts)
    assert usage["tts_chars:sarvam"] == spoken  # greeting + answer
    assert usage["cost_usd"] == round(usage["stt_seconds"] * 0.001, 6)


async def test_past_its_time_limit_an_idle_session_says_goodbye_and_ends():
    from app.voice.session import GOODBYE

    bot = FakeBot()
    synth = FakeSynthesizer()
    session = VoiceSession(bot, synth, Recognizers(), repeat_back, max_duration_s=0.3)
    task = asyncio.create_task(session.run())
    await asyncio.wait_for(task, 3)

    assert " ".join(synth.replies[-1].texts) == GOODBYE


async def test_the_time_limit_never_cuts_off_a_turn_in_progress():
    # Review finding: the first version fed the clip in milliseconds, so the limit never passed mid-speech.
    from app.voice.session import GOODBYE

    bot = FakeBot()
    synth = FakeSynthesizer()
    # The clip's speech runs from 1.06 s to its end at 5 s, fed in real time: the 2 s limit passes mid-turn.
    session = VoiceSession(bot, synth, Recognizers("my question"), repeat_back, max_duration_s=2.0)
    task = asyncio.create_task(session.run())
    await bot.wait_for(lambda: bot.states().count("listening") == 1)
    speaking = asyncio.create_task(say_in_real_time(bot, SPEECH + SILENCE_1S))
    await asyncio.wait_for(task, 12)
    await speaking

    spoken = [" ".join(r.texts) for r in synth.replies]
    assert spoken[1] == "You said: my question"  # answered in full
    assert spoken[-1] == GOODBYE


async def say_in_real_time(bot, pcm):
    for i in range(0, len(pcm), FRAME):
        if bot.on_audio:
            await bot.on_audio(pcm[i : i + FRAME])
        await asyncio.sleep(0.02)


async def test_speech_that_never_ends_is_cut_off_after_the_grace(monkeypatch):
    # Review finding: music or noise holding the VAD in "speaking" kept the session (and paid STT) going forever.
    from app.voice import session as session_module
    from app.voice.session import GOODBYE
    from app.voice.vad.silero import VadEvent, VadEventType

    monkeypatch.setattr(session_module, "TIME_LIMIT_GRACE_S", 0.3)
    bot = FakeBot()
    synth = FakeSynthesizer()
    session = VoiceSession(bot, synth, Recognizers("x"), repeat_back, max_duration_s=0.2)
    started = []

    def never_ends(_pcm):
        if not started:
            started.append(True)
            return [VadEvent(VadEventType.START, 0)]
        return []

    session._vad.process = never_ends
    task = asyncio.create_task(session.run())
    await bot.wait_for(lambda: bot.states().count("listening") == 1)
    noise = asyncio.create_task(say_in_real_time(bot, SPEECH * 10))
    await asyncio.wait_for(task, 3)
    noise.cancel()

    assert " ".join(synth.replies[-1].texts) == GOODBYE


async def test_a_barge_in_after_the_deadline_is_answered_before_the_goodbye():
    from app.voice.session import GOODBYE

    bot = FakeBot(speedup=10)
    synth = FakeSynthesizer()
    session = VoiceSession(bot, synth, Recognizers("first", "the interruption"), answer_slowly, max_duration_s=0.4)
    task = asyncio.create_task(session.run())
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("speaking") == 2)
    await asyncio.sleep(0.5)  # past the limit, while the bot is still answering
    await talk_over(bot, INTERRUPTION + SILENCE_1S)
    await asyncio.wait_for(task, 8)

    assert synth.replies[2].texts  # the interruption was answered
    assert " ".join(synth.replies[-1].texts) == GOODBYE
