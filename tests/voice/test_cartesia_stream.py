import asyncio
import base64
import json

import pytest
from websockets.asyncio.server import serve

from app.voice.tts.base import TtsError
from app.voice.tts.cartesia_stream import CartesiaStreamingSynthesizer


class FakeCartesia:
    """Speaks each transcript as one chunk per word, the way Cartesia's TTS WebSocket replies."""

    def __init__(self, mode: str = "normal"):
        self.mode = mode  # "normal" | "silent" | "error" | "first-only" | "close-after-first" | "abort-after-first"
        self.requests: list[dict] = []
        self.headers = None
        self.connections = 0

    async def handler(self, ws):
        self.headers = ws.request.headers
        self.connections += 1
        flushes: dict[str, int] = {}
        async for raw in ws:
            request = json.loads(raw)
            self.requests.append(request)
            context = request["context_id"]
            if request.get("cancel"):
                continue
            answered = sum(1 for r in self.requests if r.get("transcript")) > 1
            if self.mode == "silent" or (self.mode == "first-only" and answered):
                continue
            if self.mode == "close-after-first" and answered:
                await ws.close()
                return
            if self.mode == "abort-after-first" and answered:
                ws.transport.abort()  # a dropped network: no close handshake
                return
            if self.mode == "error":
                await ws.send(json.dumps({"type": "error", "error": "voice not found", "status_code": 400, "done": True, "context_id": context}))
                continue
            flush_id = flushes.get(context, 0)
            for word in request["transcript"].split():
                chunk = {
                    "type": "chunk", "data": base64.b64encode(word.encode()).decode(), "done": False,
                    "status_code": 206, "step_time": 1.0, "context_id": context, "flush_id": flush_id,
                }
                await ws.send(json.dumps(chunk))
            if request.get("flush"):
                await ws.send(json.dumps({"type": "flush_done", "done": False, "flush_done": True, "flush_id": flush_id, "status_code": 206, "context_id": context}))
                flushes[context] = flush_id + 1
            if not request.get("continue"):
                await ws.send(json.dumps({"type": "done", "done": True, "status_code": 200, "context_id": context}))


@pytest.fixture
async def cartesia():
    servers = []

    async def start(mode="normal", **kwargs):
        fake = FakeCartesia(mode)
        server = await serve(fake.handler, "127.0.0.1", 0)
        servers.append(server)
        port = server.sockets[0].getsockname()[1]
        synth = CartesiaStreamingSynthesizer("key-abc", websocket_base_url=f"ws://127.0.0.1:{port}", **kwargs)
        await synth.start()
        return fake, synth

    yield start
    for server in servers:
        server.close()
        await server.wait_closed()


async def collect(reply):
    return [(c.segment, c.pcm.decode()) for c in [c async for c in reply.chunks()]]


async def test_streams_each_pushed_sentence_with_its_segment_index(cartesia):
    fake, synth = await cartesia()
    reply = synth.new_reply()

    async def speak():
        assert await reply.push("Hello there.") == 0
        assert await reply.push("How are you?") == 1
        await reply.end()

    audio, _ = await asyncio.gather(collect(reply), speak())

    assert audio == [(0, "Hello"), (0, "there."), (1, "How"), (1, "are"), (1, "you?")]
    first = fake.requests[0]
    assert first["output_format"] == {"container": "raw", "encoding": "pcm_s16le", "sample_rate": 24000}
    assert first["continue"] is True and first["flush"] is True
    assert {r["context_id"] for r in fake.requests} == {first["context_id"]}  # one context per reply
    assert fake.requests[-1]["continue"] is False
    assert fake.headers["Authorization"] == "Bearer key-abc"
    await synth.close()


async def test_each_reply_gets_its_own_context(cartesia):
    fake, synth = await cartesia()
    for text in ("One.", "Two."):
        reply = synth.new_reply()
        await reply.push(text)
        await reply.end()
        await collect(reply)
    assert len({r["context_id"] for r in fake.requests}) == 2
    await synth.close()


async def test_cancel_stops_the_stream_and_tells_cartesia(cartesia):
    fake, synth = await cartesia("silent")
    reply = synth.new_reply()
    await reply.push("This will be interrupted.")
    consumer = asyncio.create_task(collect(reply))
    await asyncio.sleep(0.05)

    await reply.cancel()

    assert await asyncio.wait_for(consumer, timeout=1) == []
    await asyncio.sleep(0.05)
    assert fake.requests[-1] == {"cancel": True, "context_id": fake.requests[0]["context_id"]}
    await synth.close()


async def test_no_audio_for_pushed_text_is_an_error(cartesia):
    _, synth = await cartesia("silent", chunk_timeout_s=0.2)
    reply = synth.new_reply()
    await reply.push("Nobody answers.")
    with pytest.raises(TtsError, match="sent nothing"):
        await collect(reply)
    await synth.close()


async def test_silence_while_waiting_for_text_is_not_an_error(cartesia):
    _, synth = await cartesia(chunk_timeout_s=0.1)
    reply = synth.new_reply()
    consumer = asyncio.create_task(collect(reply))
    await asyncio.sleep(0.3)  # the LLM is slow; nothing pushed yet
    await reply.push("Finally.")
    await reply.end()
    assert await asyncio.wait_for(consumer, timeout=1) == [(0, "Finally.")]
    await synth.close()


async def test_server_error_is_raised(cartesia):
    _, synth = await cartesia("error")
    reply = synth.new_reply()
    await reply.push("Hi.")
    with pytest.raises(TtsError, match="voice not found"):
        await collect(reply)
    await synth.close()


async def test_new_reply_before_start_fails():
    synth = CartesiaStreamingSynthesizer("k")
    with pytest.raises(TtsError, match="before start"):
        synth.new_reply()


def test_missing_key_fails_fast():
    with pytest.raises(TtsError, match="key is missing"):
        CartesiaStreamingSynthesizer("")


async def test_text_pushed_while_chunks_is_idle_arms_the_timeout(cartesia):
    # Verification finding: chunks() waited with no timeout and a later push() never armed one,
    # so a stalled second sentence hung the reply forever.
    _, synth = await cartesia("first-only", chunk_timeout_s=0.3)
    reply = synth.new_reply()
    consumer = asyncio.create_task(collect(reply))
    await reply.push("First sentence.")
    await asyncio.sleep(0.1)  # first audio played; chunks() now waits with nothing pending
    await reply.push("Second sentence.")

    with pytest.raises(TtsError, match="sent nothing"):
        await asyncio.wait_for(consumer, timeout=2)
    await synth.close()


async def test_connection_dropped_between_sentences_does_not_hang(cartesia):
    _, synth = await cartesia("close-after-first", chunk_timeout_s=0.3)
    reply = synth.new_reply()
    consumer = asyncio.create_task(collect(reply))
    await reply.push("First sentence.")
    await asyncio.sleep(0.1)
    try:
        await reply.push("Second sentence.")
    except TtsError:
        pass  # the send itself may already see the closed socket
    with pytest.raises(TtsError):
        await asyncio.wait_for(consumer, timeout=2)
    await synth.close()


async def test_push_after_end_or_cancel_is_a_tts_error(cartesia):
    # Verification finding: the SDK's ValueError and websockets errors escaped as-is.
    _, synth = await cartesia()
    reply = synth.new_reply()
    await reply.push("One.")
    await reply.end()
    with pytest.raises(TtsError, match="after end"):
        await reply.push("Two.")
    cancelled = synth.new_reply()
    await cancelled.cancel()
    with pytest.raises(TtsError):
        await cancelled.push("Three.")
    await synth.close()


async def test_a_reply_lost_to_a_reconnect_fails_instead_of_going_silent(cartesia):
    # The SDK reconnects on the next send after a drop and forgets every context's queue.
    _, synth = await cartesia()
    reply = synth.new_reply()
    await synth._connection._connection.close()
    await reply.push("Hello.")
    await reply.end()
    with pytest.raises(TtsError, match="reset"):
        await asyncio.wait_for(collect(reply), timeout=2)
    await synth.close()


async def test_a_failed_reply_cancels_its_context_and_frees_its_queue(cartesia):
    # Verification finding: timed-out replies left their queue on the connection and Cartesia kept generating.
    fake, synth = await cartesia("silent", chunk_timeout_s=0.2)
    reply = synth.new_reply()
    await reply.push("Nobody answers.")
    with pytest.raises(TtsError):
        await collect(reply)
    await asyncio.sleep(0.05)
    assert fake.requests[-1] == {"cancel": True, "context_id": fake.requests[0]["context_id"]}
    assert synth._connection._context_queues == {}
    await synth.close()


async def test_a_consumer_that_stops_early_cancels_the_context(cartesia):
    fake, synth = await cartesia()
    reply = synth.new_reply()
    await reply.push("one two three four")
    stream = reply.chunks()
    await anext(stream)
    await stream.aclose()
    await asyncio.sleep(0.05)
    assert fake.requests[-1].get("cancel") is True
    await synth.close()


async def test_concurrent_start_opens_one_connection(cartesia):
    fake, started = await cartesia()
    fresh = CartesiaStreamingSynthesizer("k", websocket_base_url=str(started._client.websocket_base_url))
    await asyncio.gather(fresh.start(), fresh.start())
    assert fake.connections == 2  # one from the fixture, one from fresh
    await fresh.close()
    await started.close()



async def test_a_dropped_connection_fails_the_reply_at_once_after_the_audio_already_received(cartesia):
    # Live finding (docs/progress.md, Phase 6): after a network drop the reply waited out the 5 s chunk
    # timeout, so the user heard 5 s of silence before the apology.
    import time

    _, synth = await cartesia("abort-after-first", chunk_timeout_s=5.0)
    reply = synth.new_reply()
    received = []

    async def consume():
        async for chunk in reply.chunks():
            received.append(chunk.pcm)

    consumer = asyncio.create_task(consume())
    await reply.push("One two three.")
    await asyncio.sleep(0.1)
    started = time.perf_counter()
    try:
        await reply.push("Four five.")
    except TtsError:
        pass  # the send may already see the dead socket
    with pytest.raises(TtsError, match="lost"):
        await asyncio.wait_for(consumer, timeout=2)
    assert time.perf_counter() - started < 1.0
    assert [bytes(p) for p in received] == [b"One", b"two", b"three."]
    await synth.close()


async def test_a_lost_reply_does_not_wait_for_a_reconnect_to_cancel(cartesia):
    # Review finding: cancelling after the drop made the SDK reconnect first (10 s with the network down).
    _, synth = await cartesia("abort-after-first", chunk_timeout_s=5.0)
    reply = synth.new_reply()

    async def slow_cancel():
        await asyncio.sleep(3)

    reply._context.cancel = slow_cancel
    consumer = asyncio.create_task(collect(reply))
    await reply.push("One.")
    await asyncio.sleep(0.1)
    try:
        await reply.push("Two.")
    except TtsError:
        pass
    with pytest.raises(TtsError, match="lost"):
        await asyncio.wait_for(consumer, timeout=1)
    await reply.cancel()  # the session's own cancel must not wait either
    await synth.close()
