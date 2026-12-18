#!/usr/bin/env python3
"""End-to-end check of spoken turns through a real LiveKit room, with a scripted user instead of a browser.

Starts a session through the API, joins as the user, waits for the greeting to finish, then says a WAV
TURNS times (each followed by silence) and records everything the bot sends. Each turn must produce the
state sequence hearing → processing → speaking → listening, a transcript containing EXPECT (alternatives
separated by "|": Sarvam may write Hinglish in Devanagari), a reply that isn't the brain's apology, and bot audio.

Timings per turn:
- server: VAD end of turn → transcript, and → first reply audio (the bot's own clock, from the metrics topic)
- client: last speech frame sent → first reply audio heard; what a person waits, including the VAD's
  silence window and two trips through LiveKit

Needs the API running:  uv run uvicorn app.main:app --port 8000
Run:                    uv run python latency_tests/livekit_turn_check.py [wav] [turns] [expect]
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
from app.voice.brain import NO_ANSWER  # noqa: E402

API = "http://localhost:8000"
# POST /voice/session needs an invite code (INVITE_CODES in the server's .env).
INVITE = {"X-Invite-Code": os.environ.get("VOICE_INVITE_CODE", "")}
MIC_RATE = 16000
BOT_RATE = 24000
FRAME_MS = 20


def start_session() -> dict:
    request = urllib.request.Request(f"{API}/voice/session", method="POST", headers=INVITE)
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def end_of_speech(pcm: np.ndarray) -> int:
    """Sample index just past the last loud 20 ms block: where the user stops talking."""
    step = MIC_RATE * FRAME_MS // 1000
    blocks = np.abs(pcm[: len(pcm) // step * step].reshape(-1, step)).max(axis=1)
    return (int(np.nonzero(blocks > 1000)[0][-1]) + 1) * step


async def main() -> None:
    wav = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "golden_test_short.wav"
    turns = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    # Pause between turns: a document question is 2 Gemini requests, and the free tier allows 15 a minute.
    gap_s = 5
    expect = (sys.argv[3] if len(sys.argv) > 3 else "problem solver|प्रॉब्लम").lower().split("|")
    with wave.open(str(wav), "rb") as wf:
        assert wf.getframerate() == MIC_RATE and wf.getnchannels() == 1
        speech = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    speech_end = end_of_speech(speech)

    t0 = time.perf_counter()
    session = await asyncio.to_thread(start_session)
    print(f"session {session['room']} created in {(time.perf_counter() - t0) * 1000:.0f} ms")

    room = rtc.Room()
    log: list[tuple[float, str, dict]] = []
    loud_audio_at: list[float] = []
    changed = asyncio.Event()

    async def record(track: rtc.Track) -> None:
        async for event in rtc.AudioStream.from_track(track=track, sample_rate=BOT_RATE, num_channels=1):
            if np.abs(np.frombuffer(bytes(event.frame.data), dtype=np.int16)).max() > 500:
                loud_audio_at.append(time.perf_counter())

    def on_track(track, _pub, _participant):
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            asyncio.ensure_future(record(track))

    def handler(topic):
        def on_text(reader: rtc.TextStreamReader, _identity: str) -> None:
            async def read():
                log.append((time.perf_counter(), topic, json.loads(await reader.read_all())))
                changed.set()

            asyncio.ensure_future(read())

        return on_text

    room.on("track_subscribed", on_track)
    for topic in ("state", "user-caption", "user-transcription", "bot-transcription", "metrics"):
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

    await wait_until(lambda: states()[-1:] == ["listening"], 20)
    print(f"greeting played; listening {(time.perf_counter() - t0) * 1000:.0f} ms after the request")

    frame = MIC_RATE * FRAME_MS // 1000
    silence = np.zeros(frame, dtype=np.int16)

    async def keep_mic_alive(stop: asyncio.Event):
        # Stopped by flag, not cancel(): cancelling inside capture_frame breaks the source for the next turn.
        while not stop.is_set():
            await mic.capture_frame(rtc.AudioFrame(silence.tobytes(), MIC_RATE, 1, frame))

    failures = []
    for turn in range(1, turns + 1):
        before = len(log)
        last_speech_sent = None
        for i in range(0, len(speech), frame):
            chunk = speech[i : i + frame]
            await mic.capture_frame(rtc.AudioFrame(chunk.tobytes(), MIC_RATE, 1, len(chunk)))
            if last_speech_sent is None and i + frame >= speech_end:
                # capture_frame returns once the frame is queued; it leaves after what is already queued.
                last_speech_sent = time.perf_counter() + mic.queued_duration

        stop = asyncio.Event()
        alive = asyncio.create_task(keep_mic_alive(stop))
        try:
            # A spoken RAG answer can run 20 s or more.
            await wait_until(lambda: states(before)[-1:] == ["listening"], 60)
        except TimeoutError:
            failures.append(f"turn {turn}: not back to listening within 60 s (states: {states(before)})")
            break
        finally:
            stop.set()
            await alive

        new = log[before:]
        transcript = " ".join(d["text"] for _, t, d in new if t == "user-transcription")
        reply = " ".join(d["text"] for _, t, d in new if t == "bot-transcription")
        metrics = {k: v for _, t, d in new if t == "metrics" for k, v in d.items() if k != "turn"}
        heard = [a for a in loud_audio_at if a > last_speech_sent]
        print(f"turn {turn}: states {states(before)}")
        captions = [(at, d["text"]) for at, t, d in new if t == "user-caption"]
        transcribed_at = next((at for at, t, _ in new if t == "user-transcription"), None)
        for at, text in captions:
            when = f"{(at - last_speech_sent) * 1000:+.0f} ms from the last speech frame" if last_speech_sent else ""
            print(f"  caption: {text!r} {when}")
        if transcribed_at and any(at > transcribed_at for at, _ in captions):
            failures.append(f"turn {turn}: a caption arrived after the final transcript")
        print(f"  heard:   {transcript!r}")
        print(f"  replied: {reply!r}")
        print(f"  server:  {metrics}")
        seen = {d["state"]: at for at, t, d in new if t == "state"}
        if heard:
            stages = [f"'{s}' {(seen[s] - last_speech_sent) * 1000:.0f} ms" for s in ("processing", "speaking") if s in seen]
            stages.append(f"first reply audio {(heard[0] - last_speech_sent) * 1000:.0f} ms")
            print("  client:  after the last speech frame: " + ", ".join(stages))
        if states(before) != ["hearing", "processing", "speaking", "listening"]:
            failures.append(f"turn {turn}: states {states(before)}")
        if not any(e in transcript.lower() for e in expect):
            failures.append(f"turn {turn}: transcript is missing {expect!r}")
        if not reply or NO_ANSWER in reply:
            failures.append(f"turn {turn}: no real answer ({reply!r})")
        if not heard:
            failures.append(f"turn {turn}: no reply audio")
        if turn < turns:
            await asyncio.sleep(gap_s)

    await room.disconnect()
    if not loud_audio_at:
        print("no audio from the bot arrived at all: its track was never subscribed")
    print("PASS" if not failures else "FAIL\n  " + "\n  ".join(failures))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    asyncio.run(main())
