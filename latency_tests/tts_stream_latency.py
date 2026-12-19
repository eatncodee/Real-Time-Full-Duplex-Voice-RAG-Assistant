#!/usr/bin/env python3
"""Live Cartesia check: connect time, first-audio latency per reply, and cancel mid-reply.

Sentences are pushed 300 ms apart, roughly as an LLM would produce them. Writes the first reply to a WAV
so the sound can be checked by ear.
Run: uv run python latency_tests/tts_stream_latency.py [out.wav]
"""

import asyncio
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.voice.tts.base import SAMPLE_RATE  # noqa: E402
from app.voice.tts.cartesia_stream import CartesiaStreamingSynthesizer  # noqa: E402

SENTENCES = [
    "Haan, Rudraksh ek bohot acche problem solver hain.",
    "Unhone ek hazaar se zyada DSA problems solve kiye hain.",
    "Aur kuch poochna hai?",
]


async def speak(synth, cancel_after_s: float | None = None) -> tuple[float, bytes, set[int]]:
    reply = synth.new_reply()
    started = time.perf_counter()
    first_audio = None
    audio = bytearray()
    segments = set()

    async def produce():
        for sentence in SENTENCES:
            await reply.push(sentence)
            await asyncio.sleep(0.3)
        await reply.end()

    async def consume():
        nonlocal first_audio
        async for chunk in reply.chunks():
            first_audio = first_audio or time.perf_counter() - started
            audio.extend(chunk.pcm)
            segments.add(chunk.segment)

    producer = asyncio.create_task(produce())
    consumer = asyncio.create_task(consume())
    if cancel_after_s is not None:
        while first_audio is None and not consumer.done():
            await asyncio.sleep(0.01)
        await asyncio.sleep(cancel_after_s)
        cancelled_at = time.perf_counter()
        await reply.cancel()
        await consumer
        producer.cancel()
        print(f"  cancel: consumer stopped {(time.perf_counter() - cancelled_at) * 1000:.0f} ms after cancel()")
    else:
        await asyncio.gather(producer, consumer)
    return first_audio * 1000, bytes(audio), segments


async def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    synth = CartesiaStreamingSynthesizer(settings.CARTESIA_API_KEY)
    await synth.start()
    print(f"connect {synth.connect_ms:.0f} ms")

    for i in range(3):
        first_ms, audio, segments = await speak(synth)
        print(f"reply {i + 1}: first audio {first_ms:.0f} ms, {len(audio) / 2 / SAMPLE_RATE:.2f} s of audio, segments {sorted(segments)}")
        if i == 0 and out:
            with wave.open(str(out), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(audio)
            print(f"  wrote {out}")

    first_ms, audio, segments = await speak(synth, cancel_after_s=0.3)  # 300 ms after the first audio
    print(f"cancelled reply: first audio {first_ms:.0f} ms, {len(audio) / 2 / SAMPLE_RATE:.2f} s of audio before cancel, segments {sorted(segments)}")
    await synth.close()


if __name__ == "__main__":
    asyncio.run(main())
