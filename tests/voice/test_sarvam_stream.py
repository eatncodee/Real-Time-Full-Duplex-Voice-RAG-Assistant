import asyncio
import base64
import json
import time

import pytest
from websockets.asyncio.server import serve

from app.voice.stt import sarvam_stream
from app.voice.stt.base import SttError

FRAME = b"\x00\x00" * 160


def start():
    return {"type": "events", "data": {"signal_type": "START_SPEECH"}}


def end():
    return {"type": "events", "data": {"signal_type": "END_SPEECH"}}


def data(text, language="en-IN"):
    return {"type": "data", "data": {"transcript": text, "language_code": language}}


def pause(seconds):
    return ("pause", seconds)


class FakeSarvam:
    """Local stand-in for Sarvam's STT socket, replying from a script.

    on_audio[n] is sent after the n-th audio frame, on_flush after a flush. Real Sarvam sends START_SPEECH
    before each segment's text and does not answer a flush when only silence followed its last segment.
    """

    def __init__(self, on_audio=(), on_flush=(), close_after_audio=False):
        self.on_audio = list(on_audio)
        self.on_flush = list(on_flush)
        self.close_after_audio = close_after_audio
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
                await self._send(ws, self.on_flush)
            else:
                self.audio.append(message["audio"])
                index = len(self.audio) - 1
                if index < len(self.on_audio):
                    await self._send(ws, self.on_audio[index])
                if self.close_after_audio:
                    await ws.close()
                    return

    @staticmethod
    async def _send(ws, replies):
        for reply in replies:
            if isinstance(reply, tuple):
                await asyncio.sleep(reply[1])
            else:
                await ws.send(json.dumps(reply))


@pytest.fixture
async def sarvam(monkeypatch):
    servers = []

    async def run(**script):
        fake = FakeSarvam(**script)
        server = await serve(fake.handler, "127.0.0.1", 0)
        servers.append(server)
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(sarvam_stream, "URL", f"ws://127.0.0.1:{port}/speech-to-text/ws")
        return fake

    yield run
    for server in servers:
        server.close()
        await server.wait_closed()


async def settle():
    await asyncio.sleep(0.05)  # let the fake's replies reach the reader


async def test_streams_audio_and_joins_segments(sarvam):
    fake = await sarvam(
        on_audio=[[start()], [end(), data("hello"), start()]],
        on_flush=[end(), data("नमस्ते दुनिया", "hi-IN")],
    )
    recognizer = sarvam_stream.SarvamStreamingRecognizer("key-123")
    partials = []
    recognizer.on_partial = partials.append

    await recognizer.start()
    await recognizer.write(b"\x01\x00" * 160)
    await recognizer.write(b"\x02\x00" * 160)
    await settle()
    transcript = await recognizer.finalize()

    assert transcript.text == "hello नमस्ते दुनिया"
    assert transcript.language == "hi-IN"  # most characters
    assert partials == ["hello", "hello नमस्ते दुनिया"]
    assert fake.headers["Api-Subscription-Key"] == "key-123"
    assert "input_audio_codec=pcm_s16le" in fake.query and "sample_rate=16000" in fake.query
    # Without it Sarvam sends one segment after the user stops, and live captions never show (Phase 7).
    assert "high_vad_sensitivity=true" in fake.query
    assert [base64.b64decode(a["data"]) for a in fake.audio] == [b"\x01\x00" * 160, b"\x02\x00" * 160]
    assert fake.audio[0]["sample_rate"] == "16000"
    assert fake.flushes == 1


async def test_trailing_silence_does_not_wait_for_an_unanswered_flush(sarvam):
    # Review finding: silence after Sarvam's last segment made every finalize wait the full timeout.
    fake = await sarvam(on_audio=[[start()], [end(), data("done")]])
    recognizer = sarvam_stream.SarvamStreamingRecognizer("k", finalize_timeout_s=2)
    await recognizer.start()
    await recognizer.write(FRAME)
    await recognizer.write(FRAME)
    await settle()  # Sarvam has sent the text
    for _ in range(8):  # silence keeps streaming until our VAD ends the turn
        await recognizer.write(FRAME)
    await settle()

    started = time.perf_counter()
    transcript = await recognizer.finalize()

    assert transcript.text == "done"
    assert fake.flushes == 0
    assert time.perf_counter() - started < 0.5


async def test_late_answer_for_an_earlier_segment_does_not_end_the_wait(sarvam):
    # Review finding: one flag meant the answer for part one ended the wait, losing part two.
    await sarvam(
        on_audio=[[start()], [end(), start()]],
        on_flush=[data("part one"), pause(0.1), end(), data("part two")],
    )
    recognizer = sarvam_stream.SarvamStreamingRecognizer("k", finalize_timeout_s=2)
    await recognizer.start()
    await recognizer.write(FRAME)
    await recognizer.write(FRAME)
    await settle()

    transcript = await recognizer.finalize()

    assert transcript.text == "part one part two"


async def test_finalize_gives_up_after_the_timeout(sarvam):
    await sarvam(on_audio=[[start()]], on_flush=[])
    recognizer = sarvam_stream.SarvamStreamingRecognizer("k", finalize_timeout_s=0.2)
    await recognizer.start()
    await recognizer.write(FRAME)
    await settle()

    started = time.perf_counter()
    transcript = await recognizer.finalize()

    assert transcript.text == ""
    assert time.perf_counter() - started < 1.0


async def test_no_speech_means_no_flush(sarvam):
    fake = await sarvam(on_flush=[data("never")])
    recognizer = sarvam_stream.SarvamStreamingRecognizer("k")
    await recognizer.start()
    await recognizer.write(FRAME)
    await settle()

    transcript = await recognizer.finalize()

    assert transcript.text == ""
    assert fake.flushes == 0


async def test_server_error_is_raised_from_finalize(sarvam):
    await sarvam(on_audio=[[start(), {"type": "error", "data": {"error": "bad audio", "code": "422"}}]])
    recognizer = sarvam_stream.SarvamStreamingRecognizer("k")
    await recognizer.start()
    await recognizer.write(FRAME)
    await settle()

    with pytest.raises(SttError, match="422: bad audio"):
        await recognizer.finalize()


async def test_normal_close_by_sarvam_is_an_stt_error(sarvam):
    # Verification finding: a close with code 1000 escaped as websockets' ConnectionClosedOK.
    await sarvam(on_audio=[[start()]], close_after_audio=True)
    recognizer = sarvam_stream.SarvamStreamingRecognizer("k")
    await recognizer.start()
    await recognizer.write(FRAME)
    await settle()

    with pytest.raises(SttError, match="closed"):
        await recognizer.finalize()


async def test_a_failing_partial_callback_does_not_stop_transcription(sarvam):
    await sarvam(on_audio=[[start(), end(), data("one")], [start()]], on_flush=[end(), data("two")])
    recognizer = sarvam_stream.SarvamStreamingRecognizer("k")

    def broken(text):
        raise RuntimeError("caller bug")

    recognizer.on_partial = broken
    await recognizer.start()
    await recognizer.write(FRAME)
    await recognizer.write(FRAME)
    await settle()

    assert (await recognizer.finalize()).text == "one two"


async def test_connect_failure_is_an_stt_error(monkeypatch):
    monkeypatch.setattr(sarvam_stream, "URL", "ws://127.0.0.1:9/nothing-listens-here")
    recognizer = sarvam_stream.SarvamStreamingRecognizer("k", connect_timeout_s=1)
    with pytest.raises(SttError, match="Could not connect"):
        await recognizer.start()


async def test_write_after_finalize_is_an_stt_error(sarvam):
    await sarvam()
    recognizer = sarvam_stream.SarvamStreamingRecognizer("k")
    await recognizer.start()
    await recognizer.finalize()
    with pytest.raises(SttError, match="not connected"):
        await recognizer.write(FRAME)


async def test_close_is_idempotent(sarvam):
    await sarvam()
    recognizer = sarvam_stream.SarvamStreamingRecognizer("k")
    await recognizer.start()
    await recognizer.close()
    await recognizer.close()


def test_missing_key_fails_fast():
    with pytest.raises(SttError, match="key is missing"):
        sarvam_stream.SarvamStreamingRecognizer("")


async def test_concurrent_start_opens_one_connection(sarvam, monkeypatch):
    connects = []
    real_connect = sarvam_stream.websockets.connect
    monkeypatch.setattr(sarvam_stream.websockets, "connect", lambda *a, **k: connects.append(1) or real_connect(*a, **k))
    await sarvam()
    recognizer = sarvam_stream.SarvamStreamingRecognizer("k")
    await asyncio.gather(recognizer.start(), recognizer.start())
    assert len(connects) == 1
    await recognizer.close()
