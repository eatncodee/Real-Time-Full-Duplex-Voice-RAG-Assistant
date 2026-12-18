import asyncio
import base64
import json
import time

import pytest
from websockets.asyncio.server import serve

from app.voice.tts.base import TtsError
from app.voice.tts.sarvam_stream import SarvamStreamingSynthesizer


class FakeSarvamTts:
    """Local stand-in for Sarvam's TTS socket: each flush is answered with one audio message per word of the
    text sent before it, then a `final` event, the way the live API answers (docs/progress.md)."""

    def __init__(self, mode="normal", word_delay_s=0.0):
        self.mode = mode  # "normal" | "silent" | "error" | "binary" | "drop-after-first-word"
        self.word_delay_s = word_delay_s
        self.messages: list[dict] = []
        self.connections = 0
        self.headers = None
        self.query = None

    async def handler(self, ws):
        self.connections += 1
        self.headers, self.query = ws.request.headers, ws.request.path
        pending = ""
        async for raw in ws:
            message = json.loads(raw)
            self.messages.append(message)
            kind = message["type"]
            if kind == "text":
                pending += message["data"]["text"]
            elif kind == "flush":
                text, pending = pending, ""
                if self.mode == "silent":
                    continue
                if self.mode == "binary":
                    await ws.send(b"\x00\x01")
                    continue
                if self.mode == "error":
                    await ws.send(json.dumps({"type": "error", "data": {"message": "Insufficient credits"}}))
                    continue
                for n, word in enumerate(text.split()):
                    if self.mode == "drop-after-first-word" and n == 1:
                        ws.transport.abort()
                        return
                    await asyncio.sleep(self.word_delay_s)
                    await ws.send(json.dumps({"type": "audio", "data": {"content_type": "audio/pcm", "audio": base64.b64encode(word.encode()).decode()}}))
                await ws.send(json.dumps({"type": "event", "data": {"event_type": "final"}}))


@pytest.fixture
async def sarvam_tts():
    servers, synths = [], []

    async def start(mode="normal", **kwargs):
        fake = FakeSarvamTts(mode, kwargs.pop("word_delay_s", 0.0))
        server = await serve(fake.handler, "127.0.0.1", 0)
        servers.append(server)
        port = server.sockets[0].getsockname()[1]
        synth = SarvamStreamingSynthesizer("key-xyz", url=f"ws://127.0.0.1:{port}", **kwargs)
        synths.append(synth)
        await synth.start()
        return fake, synth

    yield start
    for synth in synths:
        await synth.close()
    for server in servers:
        server.close()
        await server.wait_closed()


async def collect(reply):
    return [(chunk.segment, chunk.pcm) async for chunk in reply.chunks()]


async def test_each_sentence_is_spoken_and_tagged_with_its_segment(sarvam_tts):
    fake, synth = await sarvam_tts()
    reply = synth.new_reply()
    consumer = asyncio.create_task(collect(reply))
    assert await reply.push("Sure, let me check.") == 0
    assert await reply.push("He solved many problems.") == 1
    await reply.end()

    got = await asyncio.wait_for(consumer, 2)

    assert got == [(0, b"Sure,"), (0, b"let"), (0, b"me"), (0, b"check."), (1, b"He"), (1, b"solved"), (1, b"many"), (1, b"problems.")]
    assert fake.messages[0] == {
        "type": "config",
        "data": {"target_language_code": "hi-IN", "speaker": "shubh", "speech_sample_rate": 24000, "output_audio_codec": "linear16", "enable_preprocessing": True},
    }
    assert [m["type"] for m in fake.messages[1:]] == ["text", "flush", "text", "flush"]
    assert fake.headers["Api-Subscription-Key"] == "key-xyz"
    assert "model=bulbul%3Av3" in fake.query and "send_completion_event=true" in fake.query


async def test_an_empty_sentence_keeps_the_numbering_and_is_not_sent(sarvam_tts):
    fake, synth = await sarvam_tts()
    reply = synth.new_reply()
    consumer = asyncio.create_task(collect(reply))
    assert await reply.push("One.") == 0
    assert await reply.push("   ") == 1
    assert await reply.push("Three.") == 2
    await reply.end()

    assert await asyncio.wait_for(consumer, 2) == [(0, b"One."), (2, b"Three.")]
    assert sum(1 for m in fake.messages if m["type"] == "text") == 2


async def test_replies_in_a_row_share_one_connection(sarvam_tts):
    fake, synth = await sarvam_tts()
    for text in ("First.", "Second."):
        reply = synth.new_reply()
        consumer = asyncio.create_task(collect(reply))
        await reply.push(text)
        await reply.end()
        assert await asyncio.wait_for(consumer, 2) == [(0, text.encode())]
    assert fake.connections == 1


async def test_a_cancelled_reply_leaves_no_audio_for_the_next_one(sarvam_tts):
    # Sarvam has no per-reply cancel; audio still in flight must not be played as the next reply's.
    fake, synth = await sarvam_tts(word_delay_s=0.05)
    first = synth.new_reply()
    consumer = asyncio.create_task(collect(first))
    await first.push("one two three four five six seven eight")
    await asyncio.sleep(0.08)
    await first.cancel()
    await asyncio.wait_for(consumer, 2)

    second = synth.new_reply()
    consumer = asyncio.create_task(collect(second))
    await second.push("Fresh.")
    await second.end()

    assert await asyncio.wait_for(consumer, 2) == [(0, b"Fresh.")]
    assert fake.connections == 2


async def test_an_error_message_fails_the_reply_with_its_reason(sarvam_tts):
    _, synth = await sarvam_tts("error")
    reply = synth.new_reply()
    consumer = asyncio.create_task(collect(reply))
    await reply.push("Hello.")
    await reply.end()
    with pytest.raises(TtsError, match="Insufficient credits"):
        await asyncio.wait_for(consumer, 2)


async def test_silence_while_text_waits_times_out(sarvam_tts):
    _, synth = await sarvam_tts("silent", chunk_timeout_s=0.2)
    reply = synth.new_reply()
    consumer = asyncio.create_task(collect(reply))
    await reply.push("Hello.")
    started = time.perf_counter()
    with pytest.raises(TtsError, match="sent nothing"):
        await asyncio.wait_for(consumer, 2)
    assert time.perf_counter() - started < 1


async def test_no_timeout_while_waiting_for_the_llm_to_write(sarvam_tts):
    _, synth = await sarvam_tts(chunk_timeout_s=0.1)
    reply = synth.new_reply()
    consumer = asyncio.create_task(collect(reply))
    await asyncio.sleep(0.3)  # the LLM is slow; nothing pushed yet
    await reply.push("Late.")
    await reply.end()
    assert await asyncio.wait_for(consumer, 2) == [(0, b"Late.")]


async def test_a_dropped_connection_fails_the_reply_and_the_next_reply_reconnects(sarvam_tts):
    fake, synth = await sarvam_tts("drop-after-first-word")
    reply = synth.new_reply()
    consumer = asyncio.create_task(collect(reply))
    await reply.push("one two")
    with pytest.raises(TtsError):
        await asyncio.wait_for(consumer, 2)

    fake.mode = "normal"
    again = synth.new_reply()
    consumer = asyncio.create_task(collect(again))
    await again.push("Back.")
    await again.end()
    assert await asyncio.wait_for(consumer, 2) == [(0, b"Back.")]
    assert fake.connections == 2


async def test_an_idle_connection_is_pinged(sarvam_tts, monkeypatch):
    from app.voice.tts import sarvam_stream

    monkeypatch.setattr(sarvam_stream, "PING_EVERY_S", 0.15)
    fake, synth = await sarvam_tts()
    await synth.close()  # restart the pinger with the short interval
    await synth.start()
    await asyncio.sleep(0.5)
    assert any(m["type"] == "ping" for m in fake.messages)


async def test_a_missing_key_or_unreachable_server_is_a_tts_error():
    with pytest.raises(TtsError, match="key is missing"):
        SarvamStreamingSynthesizer("")
    synth = SarvamStreamingSynthesizer("k", url="ws://127.0.0.1:9", connect_timeout_s=1)
    with pytest.raises(TtsError, match="Could not connect"):
        await synth.start()
    await synth.close()


async def test_a_socket_closed_while_idle_is_reconnected_for_the_next_reply(sarvam_tts):
    # Review finding: the next reply failed on the dead socket instead of reconnecting.
    fake, synth = await sarvam_tts()
    await synth._ws.close()  # like Sarvam or the network closing an idle socket
    reply = synth.new_reply()
    consumer = asyncio.create_task(collect(reply))
    await reply.push("Hello.")
    await reply.end()
    assert await asyncio.wait_for(consumer, 2) == [(0, b"Hello.")]
    assert fake.connections == 2


async def test_an_unreadable_message_is_a_tts_error(sarvam_tts):
    fake, synth = await sarvam_tts()
    fake.mode = "binary"
    reply = synth.new_reply()
    consumer = asyncio.create_task(collect(reply))
    await reply.push("Hello.")
    with pytest.raises(TtsError, match="unreadable"):
        await asyncio.wait_for(consumer, 2)


async def test_cancelling_the_consumer_leaves_no_task_behind(sarvam_tts):
    _, synth = await sarvam_tts("silent")
    reply = synth.new_reply()
    consumer = asyncio.create_task(collect(reply))
    await reply.push("Hello.")
    await asyncio.sleep(0.05)
    before = {t for t in asyncio.all_tasks() if t is not consumer}
    consumer.cancel()
    await asyncio.gather(consumer, return_exceptions=True)
    await asyncio.sleep(0)
    leftovers = {t for t in asyncio.all_tasks() if not t.done()} - before - {asyncio.current_task()}
    assert not [t for t in leftovers if "chunks" in repr(t) or "recv" in repr(t) or "wait" in repr(t)]
    assert all(t.done() or t in before for t in asyncio.all_tasks() if t is not asyncio.current_task())
