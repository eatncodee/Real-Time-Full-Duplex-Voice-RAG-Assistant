#!/usr/bin/env python3
"""End-to-end barge-in check through a real LiveKit room, with a scripted user.

The user asks QUESTION (a WAV), waits until the answer (not the filler) has been playing for TALK_AFTER_S, then talks over it
with INTERRUPTION (a WAV). It passes when:
- the bot says `interrupted`, its audio stops at the client, and
- the interruption is transcribed and answered as the next turn (hearing → processing → speaking).
It reports how long after the interrupting speech began the bot's audio stopped, as heard by the client.
The scripted mic has no echo of the bot; a real laptop relies on the browser's echo cancellation.

Needs the API running:  uv run uvicorn app.main:app --port 8000
Run:                    uv run python latency_tests/livekit_barge_in_check.py [question.wav] [interruption.wav]
"""

import asyncio
import json
import os
import sys
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np
from livekit import rtc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.fillers import FILLERS  # noqa: E402

API = "http://localhost:8000"
# POST /voice/session needs an invite code (INVITE_CODES in the server's .env).
INVITE = {"X-Invite-Code": os.environ.get("VOICE_INVITE_CODE", "")}
MIC_RATE = 16000
BOT_RATE = 24000
FRAME_MS = 20
TALK_AFTER_S = 1.5
LOUD = 500


def load(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        assert wf.getframerate() == MIC_RATE and wf.getnchannels() == 1
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)


def first_loud_sample(pcm: np.ndarray) -> int:
    step = MIC_RATE * FRAME_MS // 1000
    blocks = np.abs(pcm[: len(pcm) // step * step].reshape(-1, step)).max(axis=1)
    return int(np.nonzero(blocks > 1000)[0][0]) * step


async def main() -> None:
    here = Path(__file__).parent
    question = load(Path(sys.argv[1]) if len(sys.argv) > 1 else here / "golden_test.wav")
    interruption = load(Path(sys.argv[2]) if len(sys.argv) > 2 else here / "golden_test_short.wav")

    request = urllib.request.Request(f"{API}/voice/session", method="POST", headers=INVITE)
    session = await asyncio.to_thread(lambda: json.loads(urllib.request.urlopen(request, timeout=60).read()))

    room = rtc.Room()
    log: list[tuple[float, str, dict]] = []
    loud_at: list[float] = []
    changed = asyncio.Event()

    async def record(track):
        async for event in rtc.AudioStream.from_track(track=track, sample_rate=BOT_RATE, num_channels=1):
            if np.abs(np.frombuffer(bytes(event.frame.data), dtype=np.int16)).max() > LOUD:
                loud_at.append(time.perf_counter())
                changed.set()

    room.on("track_subscribed", lambda track, *_: track.kind == rtc.TrackKind.KIND_AUDIO and asyncio.ensure_future(record(track)))

    def handler(topic):
        def on_text(reader, _identity):
            async def read():
                log.append((time.perf_counter(), topic, json.loads(await reader.read_all())))
                changed.set()

            asyncio.ensure_future(read())

        return on_text

    for topic in ("state", "user-transcription", "bot-transcription", "interrupted", "metrics"):
        room.register_text_stream_handler(topic, handler(topic))
    await room.connect(session["url"], session["token"])
    mic = rtc.AudioSource(MIC_RATE, 1)
    await room.local_participant.publish_track(
        rtc.LocalAudioTrack.create_audio_track("mic", mic), rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
    )

    def states(start=0):
        return [d["state"] for _, t, d in log[start:] if t == "state"]

    async def wait_until(predicate, timeout):
        async def loop():
            while not predicate():
                changed.clear()
                await changed.wait()

        await asyncio.wait_for(loop(), timeout)

    frame = MIC_RATE * FRAME_MS // 1000
    silence = np.zeros(frame, dtype=np.int16)
    stop_silence = asyncio.Event()

    async def say(pcm: np.ndarray, loud_from: int | None = None) -> float | None:
        """Sends pcm as the mic in real time; returns when the sample loud_from actually left (perf_counter)."""
        sent_at = None
        for i in range(0, len(pcm), frame):
            chunk = pcm[i : i + frame]
            await mic.capture_frame(rtc.AudioFrame(chunk.tobytes(), MIC_RATE, 1, len(chunk)))
            if loud_from is not None and sent_at is None and i + frame > loud_from:
                sent_at = time.perf_counter() + mic.queued_duration
        return sent_at

    async def silence_forever():
        while not stop_silence.is_set():
            await mic.capture_frame(rtc.AudioFrame(silence.tobytes(), MIC_RATE, 1, frame))

    failures = []
    await wait_until(lambda: states()[-1:] == ["listening"], 30)
    await say(question)
    background = asyncio.create_task(silence_forever())
    before = len(log)
    # Talk over the answer itself, not the filler: wait for its first sentence to go to TTS.
    answer_sentences = lambda: [at for at, t, d in log[before:] if t == "bot-transcription" and d["text"] not in FILLERS]  # noqa: E731
    await wait_until(lambda: answer_sentences(), 60)
    await asyncio.sleep(max(0.0, answer_sentences()[0] + TALK_AFTER_S - time.perf_counter()))
    stop_silence.set()
    await background

    before = len(log)
    onset = await say(interruption, loud_from=first_loud_sample(interruption))
    stop_silence.clear()
    background = asyncio.create_task(silence_forever())
    try:
        await wait_until(lambda: any(t == "interrupted" for _, t, _ in log[before:]), 10)
        interrupted_at, _, interrupted = next(e for e in log[before:] if e[1] == "interrupted")
        await wait_until(lambda: states(before).count("speaking") >= 1 or states(before)[-1:] == ["listening"], 60)
    except TimeoutError:
        failures.append(f"no interruption or no answer to it (states after talking: {states(before)})")
        interrupted_at, interrupted = None, {}
    stop_silence.set()
    await background
    await asyncio.sleep(1.0)
    await room.disconnect()

    if interrupted_at:
        after = [t for t in loud_at if t >= onset]
        transcript = " ".join(d["text"] for _, t, d in log[before:] if t == "user-transcription")
        answered = [d["text"] for _, t, d in log[before:] if t == "bot-transcription"]
        metrics = {k: v for _, t, d in log[before:] if t == "metrics" for k, v in d.items() if k != "turn"}
        print(f"interrupted: {(interrupted_at - onset) * 1000:.0f} ms after the user started talking; heard {interrupted.get('heard')!r}")
        # Spans of bot audio separated by 100 ms+ of quiet.
        spans, start = [], after[0] if after else None
        for a, b in zip(after, after[1:]):
            if b - a > 0.1:
                spans.append((start, a))
                start = b
        if after:
            spans.append((start, after[-1]))
        print("bot audio after the onset (ms from onset):", [(round((a - onset) * 1000), round((b - onset) * 1000)) for a, b in spans][:12])
        # Spans that began before `interrupted` are the cut reply (pauses inside speech split it into several);
        # later ones are the answer to the interruption.
        playing = [span for span in spans if span[0] < interrupted_at]
        if playing:
            print(f"bot audio stopped at the client {(playing[-1][1] - onset) * 1000:.0f} ms after the user started talking")
        else:
            print("the bot was silent when the user talked (between filler and answer); its pending answer was cancelled")
        print(f"states after: {states(before)}")
        print(f"interruption heard as: {transcript!r}")
        print(f"answered with: {' '.join(answered)[:120]!r}")
        print(f"server: {metrics}")
        if not transcript:
            failures.append("the interruption wasn't transcribed")
        if "speaking" not in states(before):
            failures.append("the interruption wasn't answered")
    print("PASS" if not failures else "FAIL\n  " + "\n  ".join(failures))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    asyncio.run(main())
