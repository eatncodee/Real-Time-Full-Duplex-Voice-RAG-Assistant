import asyncio
import wave
from pathlib import Path

import pytest

from app.voice.fakes import FakeRecognizer, FakeSynthesizer
from app.voice.session import PREROLL_MS, VoiceSession, repeat_back
from app.voice.stt.base import SttError
from app.voice.tts.base import TtsError

CLIPS = Path(__file__).resolve().parents[2] / "latency_tests"
FRAME = 640  # 20 ms at 16 kHz, what LiveKitBot delivers
SILENCE_1S = bytes(32000)

with wave.open(str(CLIPS / "golden_test_short.wav"), "rb") as _wf:
    SPEECH = _wf.readframes(_wf.getnframes())  # speech from 1.056 s to ~5.0 s


class FakeBot:
    room_name = "voice-test"

    def __init__(self):
        self.on_audio = None
        self.sent: list[tuple[str, dict]] = []
        self.played = bytearray()
        self.audio_while_speaking = 0

    async def send(self, topic, data=None):
        self.sent.append((topic, data or {}))

    async def play(self, pcm):
        self.played.extend(pcm)

    async def wait_for_playout(self):
        pass

    def states(self):
        return [d["state"] for t, d in self.sent if t == "state"]

    async def say(self, pcm: bytes):
        """Speaks into the room as the user once the session listens, like a mic sending 20 ms frames."""
        while self.on_audio is None:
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


async def start(bot, recognizers, respond=repeat_back, synthesizer=None):
    session = VoiceSession(bot, synthesizer or FakeSynthesizer(), recognizers, respond)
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


async def test_mic_audio_is_ignored_while_the_bot_speaks():
    bot = FakeBot()
    synth = FakeSynthesizer(chunk_delay_s=0.02)
    recognizers = Recognizers("hello")
    session, task = await start(bot, recognizers, synthesizer=synth)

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
    recognizers = Recognizers("a", "b", "hello", broken_writes={0: 10, 1: 0})
    _, task = await start(bot, recognizers)

    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2)
    assert not task.done()
    # One skipped turn for the whole sentence, not a retry on every frame of it.
    assert bot.states() == ["speaking", "listening", "hearing", "processing", "listening"]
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
    recognizers = Recognizers("a", "b", "hello", broken_writes={0: writes - 1, 1: 0})
    _, task = await start(bot, recognizers)
    await bot.say(SPEECH + SILENCE_1S)
    await bot.wait_for(lambda: bot.states().count("listening") == 2, timeout=2)
    assert bot.states() == ["speaking", "listening", "hearing", "processing", "listening"]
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
