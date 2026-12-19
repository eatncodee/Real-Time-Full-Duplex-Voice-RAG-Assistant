#!/usr/bin/env python3
"""Streams a WAV to Sarvam in real time and measures how long the final text takes after the audio ends.

Compare with the batch numbers from latency_tests/STT_latency.
Run: uv run python latency_tests/stt_stream_latency.py [wav] [frame_ms] [model] [trailing_silence_ms]

Trailing silence mimics the live pipeline, where frames keep flowing until our VAD ends the turn.
"""

import asyncio
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.voice.stt.sarvam_stream import SarvamStreamingRecognizer  # noqa: E402


async def main() -> None:
    wav = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "golden_test_short.wav"
    frame_ms = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    model = sys.argv[3] if len(sys.argv) > 3 else "saaras:v3"
    silence_ms = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    with wave.open(str(wav), "rb") as wf:
        pcm = wf.readframes(wf.getnframes()) + bytes(32 * silence_ms)
    frame_bytes = 16000 * 2 * frame_ms // 1000

    recognizer = SarvamStreamingRecognizer(settings.SARVAM_API_KEY, model=model)
    partials = []
    recognizer.on_partial = lambda text: partials.append((time.perf_counter(), text))

    await recognizer.start()
    print(f"{wav.name} + {silence_ms} ms silence, {frame_ms} ms frames, {model}: connect {recognizer.connect_ms:.0f} ms")
    for i in range(0, len(pcm), frame_bytes):
        await recognizer.write(pcm[i : i + frame_bytes])
        await asyncio.sleep(frame_ms / 1000)
    audio_end = time.perf_counter()
    transcript = await recognizer.finalize()
    done = time.perf_counter()

    for at, text in partials:
        print(f"  partial at {(at - audio_end) * 1000:+6.0f} ms: {text}")
    print(f"  final {(done - audio_end) * 1000:.0f} ms after audio end ({transcript.language}): {transcript.text}")


if __name__ == "__main__":
    asyncio.run(main())
