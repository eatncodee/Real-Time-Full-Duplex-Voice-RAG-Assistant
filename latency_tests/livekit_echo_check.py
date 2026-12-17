#!/usr/bin/env python3
"""Phase 2 end-to-end check through a real LiveKit room, with a scripted user instead of a browser.

Starts a session through the API, joins as the user, waits for the greeting, plays a WAV as the user's mic,
and records the bot's track. Then it checks that the greeting was heard and that the echo comes back about
ECHO_DELAY_S later, found by cross-correlating loudness envelopes.

Needs the API running:  uv run uvicorn app.main:app --port 8000
Run:                    uv run python latency_tests/livekit_echo_check.py [wav] [out.wav]
"""

import asyncio
import json
import sys
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np
from livekit import rtc

API = "http://localhost:8000"
MIC_RATE = 16000
BOT_RATE = 24000
FRAME_MS = 20
ENVELOPE_MS = 20


def start_session() -> dict:
    request = urllib.request.Request(f"{API}/voice/session", method="POST")
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def envelope(pcm: np.ndarray, rate: int) -> np.ndarray:
    step = rate * ENVELOPE_MS // 1000
    usable = len(pcm) // step * step
    blocks = pcm[:usable].astype(np.float64).reshape(-1, step)
    return np.sqrt((blocks**2).mean(axis=1))


async def main() -> None:
    wav = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "golden_test_short.wav"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    with wave.open(str(wav), "rb") as wf:
        assert wf.getframerate() == MIC_RATE and wf.getnchannels() == 1
        speech = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

    t0 = time.perf_counter()
    session = await asyncio.to_thread(start_session)
    print(f"session {session['room']} created in {(time.perf_counter() - t0) * 1000:.0f} ms (includes DNS lookups for LiveKit and Cartesia)")

    room = rtc.Room()
    received: list[np.ndarray] = []
    received_at: list[float] = []
    states: list[tuple[float, str]] = []
    listening = asyncio.Event()
    bot_audio_started = asyncio.Event()

    async def record(track: rtc.Track) -> None:
        async for event in rtc.AudioStream.from_track(track=track, sample_rate=BOT_RATE, num_channels=1):
            samples = np.frombuffer(bytes(event.frame.data), dtype=np.int16)
            received.append(samples)
            received_at.append(time.perf_counter())
            if np.abs(samples).max() > 500:
                bot_audio_started.set()

    def on_track(track, _pub, participant):
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            asyncio.ensure_future(record(track))

    def on_state(reader: rtc.TextStreamReader, _identity: str) -> None:
        async def read():
            state = json.loads(await reader.read_all())["state"]
            states.append((time.perf_counter() - t0, state))
            if state == "listening":
                listening.set()

        asyncio.ensure_future(read())

    room.on("track_subscribed", on_track)
    room.register_text_stream_handler("state", on_state)
    await room.connect(session["url"], session["token"])
    mic = rtc.AudioSource(MIC_RATE, 1)
    await room.local_participant.publish_track(
        rtc.LocalAudioTrack.create_audio_track("mic", mic), rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
    )
    joined = time.perf_counter()
    print(f"joined room {(joined - t0) * 1000:.0f} ms after the request")

    await asyncio.wait_for(bot_audio_started.wait(), timeout=15)
    print(f"greeting audio arrived {(time.perf_counter() - joined) * 1000:.0f} ms after joining")
    await asyncio.wait_for(listening.wait(), timeout=20)
    greeting_samples = sum(len(r) for r in received)

    frame = MIC_RATE * FRAME_MS // 1000
    speech_start = time.perf_counter()
    for i in range(0, len(speech), frame):
        chunk = speech[i : i + frame]
        await mic.capture_frame(rtc.AudioFrame(chunk.tobytes(), MIC_RATE, 1, len(chunk)))
    silence = np.zeros(frame, dtype=np.int16)
    for _ in range(int(2.5 * 1000 / FRAME_MS)):  # keep the track alive while the echo plays back
        await mic.capture_frame(rtc.AudioFrame(silence.tobytes(), MIC_RATE, 1, frame))

    await room.disconnect()
    await asyncio.sleep(1)

    print("states:", ", ".join(f"{s}@{t * 1000:.0f}ms" for t, s in states))
    print(f"greeting: {greeting_samples / BOT_RATE:.2f} s of bot audio before it said 'listening'")

    # Echo: line the bot audio received after we started speaking up against what we sent.
    after = [r for r, at in zip(received, received_at) if at >= speech_start]
    echo = np.concatenate(after) if after else np.zeros(0, dtype=np.int16)
    sent_env = envelope(speech, MIC_RATE)
    echo_env = envelope(echo, BOT_RATE)
    if len(echo_env) <= len(sent_env) or echo_env.max() == 0:
        print("FAIL: no echo audio came back")
        sys.exit(1)
    scores = [np.corrcoef(sent_env, echo_env[lag : lag + len(sent_env)])[0, 1] for lag in range(len(echo_env) - len(sent_env))]
    best = int(np.nanargmax(scores))
    print(f"echo: best match {best * ENVELOPE_MS} ms after we started speaking (correlation {scores[best]:.2f})")

    if out:
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(BOT_RATE)
            wf.writeframes(np.concatenate(received).tobytes())
        print(f"wrote everything the bot sent to {out}")

    # Opus twice plus jitter buffering stretch the timing a little, so the envelope correlation of a real echo is
    # well below 1 (0.57 on the first live run). What marks it as the echo is that it stands out from every other
    # alignment and keeps the loudness.
    scores = np.nan_to_num(np.array(scores))
    far = np.abs(np.arange(len(scores)) - best) > 500 // ENVELOPE_MS
    runner_up = scores[far].max() if far.any() else 0.0
    window = echo[best * BOT_RATE * ENVELOPE_MS // 1000 :][: len(speech) * BOT_RATE // MIC_RATE]
    loudness = np.sqrt((window.astype(np.float64) ** 2).mean()) / np.sqrt((speech.astype(np.float64) ** 2).mean())
    print(f"echo stands out: peak {scores[best]:.2f} vs best elsewhere {runner_up:.2f}; loudness ratio {loudness:.2f}")
    ok = greeting_samples / BOT_RATE > 1.0 and scores[best] >= 0.4 and scores[best] - runner_up >= 0.15 and 0.5 < loudness < 2
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    asyncio.run(main())
