#!/usr/bin/env python3
"""Cuts Cartesia's connection in the middle of a spoken answer and checks the bot recovers.

Runs the real session in this process (LiveKit, Sarvam, Cartesia; a fixed long answer instead of Gemini, to spare
the free-tier quota). A scripted user asks something; one second into the answer, Cartesia's socket is aborted
like a network drop. It passes when the bot says REPLY_FAILED, Cartesia is reconnected, and a second question
is answered with audio.

Run:  uv run python latency_tests/livekit_tts_drop_check.py
"""

import asyncio
import json
import sys
import time
import uuid
import wave
from pathlib import Path

import numpy as np
from livekit import rtc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings  # noqa: E402
from app.voice.livekit_bot import LiveKitBot, participant_token  # noqa: E402
from app.voice.session import REPLY_FAILED, VoiceSession  # noqa: E402
from app.voice.stt.sarvam_stream import SarvamStreamingRecognizer  # noqa: E402
from app.voice.tts.cartesia_stream import CartesiaStreamingSynthesizer  # noqa: E402

ANSWER = (
    "Here is a long answer so there is time to cut the connection. It goes on for a while. "
    "It has several sentences, each one spoken in turn. This is the fourth sentence. And this is the fifth one."
)


async def long_answer(_text):
    for word in ANSWER.split(" "):
        yield word + " "


async def main() -> None:
    room_name = f"voice-{uuid.uuid4().hex[:12]}"
    user_identity = f"user-{uuid.uuid4().hex[:8]}"
    bot = LiveKitBot(
        url=settings.LIVEKIT_URL, api_key=settings.LIVEKIT_API_KEY, api_secret=settings.LIVEKIT_API_SECRET,
        room_name=room_name, user_identity=user_identity,
    )
    synthesizer = CartesiaStreamingSynthesizer(settings.CARTESIA_API_KEY)
    await asyncio.gather(bot.connect(), synthesizer.start())
    session = VoiceSession(bot, synthesizer, lambda: SarvamStreamingRecognizer(settings.SARVAM_API_KEY), long_answer)

    with wave.open(str(Path(__file__).parent / "golden_test_short.wav"), "rb") as wf:
        speech = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

    room = rtc.Room()
    log: list[tuple[float, str, dict]] = []
    loud_at: list[float] = []
    changed = asyncio.Event()

    async def record(track):
        async for event in rtc.AudioStream.from_track(track=track, sample_rate=24000, num_channels=1):
            if np.abs(np.frombuffer(bytes(event.frame.data), dtype=np.int16)).max() > 500:
                loud_at.append(time.perf_counter())

    room.on("track_subscribed", lambda track, *_: track.kind == rtc.TrackKind.KIND_AUDIO and asyncio.ensure_future(record(track)))

    def handler(topic):
        def on_text(reader, _identity):
            async def read():
                log.append((time.perf_counter(), topic, json.loads(await reader.read_all())))
                changed.set()

            asyncio.ensure_future(read())

        return on_text

    for topic in ("state", "bot-transcription"):
        room.register_text_stream_handler(topic, handler(topic))
    token = participant_token(api_key=settings.LIVEKIT_API_KEY, api_secret=settings.LIVEKIT_API_SECRET, room=room_name, identity=user_identity)
    await room.connect(settings.LIVEKIT_URL, token)
    mic = rtc.AudioSource(16000, 1)
    await room.local_participant.publish_track(
        rtc.LocalAudioTrack.create_audio_track("mic", mic), rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
    )
    await asyncio.wait_for(bot.user_joined.wait(), 30)
    run = asyncio.create_task(session.run())

    def states(start=0):
        return [d["state"] for _, t, d in log[start:] if t == "state"]

    async def wait_until(predicate, timeout):
        async def loop():
            while not predicate():
                changed.clear()
                await changed.wait()

        await asyncio.wait_for(loop(), timeout)

    frame = 320
    stop_silence = asyncio.Event()

    async def say():
        for i in range(0, len(speech), frame):
            await mic.capture_frame(rtc.AudioFrame(speech[i : i + frame].tobytes(), 16000, 1, frame))

    async def silence():
        while not stop_silence.is_set():
            await mic.capture_frame(rtc.AudioFrame(bytes(frame * 2), 16000, 1, frame))

    failures = []
    try:
        await wait_until(lambda: states()[-1:] == ["listening"], 30)
        before = len(log)
        await say()
        quiet = asyncio.create_task(silence())
        await wait_until(lambda: "speaking" in states(before), 30)
        await asyncio.sleep(1.0)
        ws = synthesizer._connection._connection  # the SDK's websockets connection
        ws.transport.abort()  # like the network dropping: no close handshake
        cut_at = time.perf_counter()
        print("cut Cartesia's connection 1 s into the answer")
        await wait_until(lambda: any(t == "bot-transcription" and d["text"] in REPLY_FAILED for _, t, d in log[before:]), 20)
        apology_at = next(at for at, t, d in log[before:] if t == "bot-transcription" and d["text"] in REPLY_FAILED)
        print(f"apology queued {(apology_at - cut_at) * 1000:.0f} ms after the cut")
        await wait_until(lambda: states(before)[-1:] == ["listening"], 30)
        heard_apology = [a for a in loud_at if a > apology_at]
        print(f"apology audio heard: {bool(heard_apology)}")
        before_apology = [a for a in loud_at if a <= apology_at]
        if heard_apology and before_apology:
            # Received audio keeps playing after the cut; what matters is the silence before the apology.
            print(f"silence between the cut answer's last audio and the apology: {(heard_apology[0] - before_apology[-1]) * 1000:.0f} ms")
        if not heard_apology:
            failures.append("the apology was not heard")
        stop_silence.set()
        await quiet

        before = len(log)
        stop_silence.clear()
        await say()
        quiet = asyncio.create_task(silence())
        await wait_until(lambda: states(before)[-1:] == ["listening"] and "speaking" in states(before), 40)
        answered_at = next(at for at, t, d in log[before:] if t == "state" and d["state"] == "speaking")
        if not [a for a in loud_at if a > answered_at]:
            failures.append("the next answer had no audio")
        print(f"next question answered on the new connection: states {states(before)}")
        stop_silence.set()
        await quiet
    except TimeoutError:
        failures.append(f"timed out; states: {states()}")
    finally:
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)
        await room.disconnect()
        await asyncio.gather(synthesizer.close(), bot.aclose(), return_exceptions=True)
    print("PASS" if not failures else "FAIL\n  " + "\n  ".join(failures))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    asyncio.run(main())
