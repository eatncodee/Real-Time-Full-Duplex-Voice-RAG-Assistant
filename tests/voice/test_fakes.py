import asyncio

from app.voice.fakes import BYTES_PER_WORD, FakeRecognizer, FakeSynthesizer


async def test_fake_reply_speaks_one_chunk_per_word_with_segments():
    reply = FakeSynthesizer().new_reply()
    await reply.push("one two")
    await reply.push("three")
    await reply.end()
    chunks = [c async for c in reply.chunks()]
    assert [c.segment for c in chunks] == [0, 0, 1]
    assert all(len(c.pcm) == BYTES_PER_WORD for c in chunks)


async def test_fake_reply_cancel_ends_the_stream():
    reply = FakeSynthesizer(chunk_delay_s=0.01).new_reply()
    await reply.push("a b c d e f g h")
    consumer = asyncio.create_task(asyncio.wait_for(_count(reply), timeout=1))
    await asyncio.sleep(0.025)
    await reply.cancel()
    assert 0 < await consumer < 8


async def test_fake_recognizer_returns_its_transcript_and_keeps_audio():
    recognizer = FakeRecognizer("hello", language="en-IN")
    await recognizer.start()
    await recognizer.write(b"\x01\x02")
    transcript = await recognizer.finalize()
    assert transcript.text == "hello" and transcript.language == "en-IN"
    assert bytes(recognizer.audio) == b"\x01\x02" and recognizer.closed


async def _count(reply):
    return len([c async for c in reply.chunks()])
