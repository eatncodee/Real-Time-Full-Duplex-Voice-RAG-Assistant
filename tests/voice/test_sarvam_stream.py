import asyncio
import base64
import json
import time

import pytest
from websockets.asyncio.server import serve

from app.voice.stt import sarvam_stream
from app.voice.stt.base import SttError


class FakeSarvam:
    """Local stand-in for Sarvam's STT socket. `on_flush` decides what it sends back."""

    def __init__(self, on_flush, on_audio=lambda f: []):
        self.on_flush = on_flush
        self.on_audio = on_audio
        self.audio: list[dict] = []
        self.flushes = 0
        self.headers = None
        self.query = None

    async def handler(self, ws):
        self.headers = ws.request.headers
        self.query = ws.request.path
        async for raw in ws:
            message = json.loads(raw)
            if message.get("type") == "flush":
                self.flushes += 1
                for reply in self.on_flush(self):
                    await ws.send(json.dumps(reply))
            else:
                self.audio.append(message["audio"])
                for reply in self.on_audio(self):
                    await ws.send(json.dumps(reply))


def data(text, language="en-IN"):
    return {"type": "data", "data": {"transcript": text, "language_code": language}}


@pytest.fixture
async def sarvam(monkeypatch):
    servers = []

    async def start(on_flush, on_audio=lambda f: []):
        fake = FakeSarvam(on_flush, on_audio)
        server = await serve(fake.handler, "127.0.0.1", 0)
        servers.append(server)
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(sarvam_stream, "URL", f"ws://127.0.0.1:{port}/speech-to-text/ws")
        return fake

    yield start
    for server in servers:
        server.close()
        await server.wait_closed()


async def test_streams_audio_and_returns_the_flushed_text(sarvam):
    fake = await sarvam(lambda f: [data("hello"), data("नमस्ते दुनिया", "hi-IN")])
    recognizer = sarvam_stream.SarvamStreamingRecognizer("key-123")
    partials = []
    recognizer.on_partial = partials.append

    await recognizer.start()
    await recognizer.write(b"\x01\x00" * 160)
    await recognizer.write(b"\x02\x00" * 160)
    transcript = await recognizer.finalize()

    assert transcript.text == "hello नमस्ते दुनिया"
    assert transcript.language == "hi-IN"  # most characters
    assert partials == ["hello", "hello नमस्ते दुनिया"]
    assert fake.headers["Api-Subscription-Key"] == "key-123"
    assert "input_audio_codec=pcm_s16le" in fake.query and "sample_rate=16000" in fake.query
    assert [base64.b64decode(a["data"]) for a in fake.audio] == [b"\x01\x00" * 160, b"\x02\x00" * 160]
    assert fake.audio[0]["sample_rate"] == "16000"
    assert fake.flushes == 1


async def test_finalize_gives_up_after_the_timeout_when_no_text_comes(sarvam):
    await sarvam(lambda f: [])
    recognizer = sarvam_stream.SarvamStreamingRecognizer("k", finalize_timeout_s=0.2)
    await recognizer.start()
    await recognizer.write(b"\x00\x00" * 160)

    started = time.perf_counter()
    transcript = await recognizer.finalize()

    assert transcript.text == ""
    assert time.perf_counter() - started < 1.0


async def test_finalize_without_audio_does_not_flush(sarvam):
    fake = await sarvam(lambda f: [data("never")])
    recognizer = sarvam_stream.SarvamStreamingRecognizer("k")
    await recognizer.start()

    transcript = await recognizer.finalize()

    assert transcript.text == ""
    assert fake.flushes == 0


async def test_text_that_arrived_before_finalize_is_kept_without_waiting(sarvam):
    # Sarvam's own VAD can finish a segment before we flush.
    fake = await sarvam(lambda f: [], on_audio=lambda f: [data("already here")])
    recognizer = sarvam_stream.SarvamStreamingRecognizer("k", finalize_timeout_s=5)
    got_text = asyncio.Event()
    recognizer.on_partial = lambda text: got_text.set()
    await recognizer.start()
    await recognizer.write(b"\x00\x00" * 160)
    await asyncio.wait_for(got_text.wait(), timeout=2)

    started = time.perf_counter()
    transcript = await recognizer.finalize()

    assert transcript.text == "already here"
    assert fake.flushes == 0
    assert time.perf_counter() - started < 1.0


async def test_server_error_is_raised_from_finalize(sarvam):
    await sarvam(lambda f: [{"type": "error", "data": {"error": "bad audio", "code": "422"}}])
    recognizer = sarvam_stream.SarvamStreamingRecognizer("k")
    await recognizer.start()
    await recognizer.write(b"\x00\x00" * 160)

    with pytest.raises(SttError, match="422: bad audio"):
        await recognizer.finalize()


async def test_connect_failure_is_an_stt_error(monkeypatch):
    monkeypatch.setattr(sarvam_stream, "URL", "ws://127.0.0.1:9/nothing-listens-here")
    recognizer = sarvam_stream.SarvamStreamingRecognizer("k", connect_timeout_s=1)
    with pytest.raises(SttError, match="Could not connect"):
        await recognizer.start()


async def test_close_is_idempotent(sarvam):
    await sarvam(lambda f: [])
    recognizer = sarvam_stream.SarvamStreamingRecognizer("k")
    await recognizer.start()
    await recognizer.close()
    await recognizer.close()
    await asyncio.sleep(0)


def test_missing_key_fails_fast():
    with pytest.raises(SttError, match="key is missing"):
        sarvam_stream.SarvamStreamingRecognizer("")
