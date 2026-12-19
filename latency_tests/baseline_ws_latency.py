#!/usr/bin/env python3
"""End-to-end latency of the old WebSocket voice route (/ws/voice/{userId}), the "before" numbers in docs/progress.md.

The route was removed in Phase 7; run this on a checkout from before that (e.g. commit 4a79b12).

Plays a WAV into the route the way voice.html does (4096-sample Int16 blocks at
real-time pace), keeps sending silence so the server's VAD can end the turn, and
times each stage from the moment the last speech block was sent.

Needs the API running:  uv run uvicorn app.main:app --port 8000
Run:                    uv run python latency_tests/baseline_ws_latency.py [wav] [runs]
"""

import asyncio
import json
import statistics
import sys
import time
import uuid
import wave
from pathlib import Path

import websockets

URL = "ws://localhost:8000/ws/voice/latency-bench"  # + "-<run>": the route keeps history per userId in a global dict
BLOCK_SAMPLES = 4096  # voice.html: createScriptProcessor(4096, 1, 1)
SAMPLE_RATE = 16000
BLOCK_SECONDS = BLOCK_SAMPLES / SAMPLE_RATE
QUIET_BEFORE_SPEECH_S = 1.0
TURN_TIMEOUT_S = 30
VERBOSE = "-v" in sys.argv


def load_blocks(path: Path) -> list[bytes]:
    with wave.open(str(path), "rb") as wf:
        assert wf.getframerate() == SAMPLE_RATE and wf.getnchannels() == 1 and wf.getsampwidth() == 2
        pcm = wf.readframes(wf.getnframes())
    size = BLOCK_SAMPLES * 2
    return [pcm[i : i + size] for i in range(0, len(pcm), size)]


async def drain_greeting(ws) -> None:
    """The route greets on connect; wait until its audio has stopped for a while."""
    while True:
        try:
            await asyncio.wait_for(ws.recv(), timeout=QUIET_BEFORE_SPEECH_S)
        except TimeoutError:
            return


async def one_turn(blocks: list[bytes]) -> dict[str, float]:
    silence = bytes(BLOCK_SAMPLES * 2)
    async with websockets.connect(f"{URL}-{uuid.uuid4().hex[:8]}", max_size=None) as ws:
        await drain_greeting(ws)

        for block in blocks:
            await ws.send(block)
            await asyncio.sleep(BLOCK_SECONDS)
        speech_end = time.perf_counter()

        marks: dict[str, float] = {}

        async def keep_sending_silence():
            while True:
                await ws.send(silence)
                await asyncio.sleep(BLOCK_SECONDS)

        sender = asyncio.create_task(keep_sending_silence())
        try:
            deadline = speech_end + TURN_TIMEOUT_S
            while "first_audio" not in marks:
                message = await asyncio.wait_for(ws.recv(), timeout=deadline - time.perf_counter())
                now = time.perf_counter() - speech_end
                if isinstance(message, bytes):
                    if "transcript" in marks:
                        marks["first_audio"] = now
                    continue
                data = json.loads(message)
                if VERBOSE:
                    print(f"   {now * 1000:6.0f}ms {data}")
                if data.get("type") == "status" and "Processing" in data.get("message", ""):
                    marks.setdefault("turn_end_detected", now)
                elif data.get("type") == "transcript":
                    marks.setdefault("transcript", now)
                    print(f"   transcript: {data.get('text')}")
                elif data.get("type") == "answer":
                    marks.setdefault("first_llm_token", now)
        finally:
            sender.cancel()
        return marks


async def main() -> None:
    args = [a for a in sys.argv[1:] if a != "-v"]
    wav = Path(args[0]) if args else Path(__file__).parent / "golden_test_short.wav"
    runs = int(args[1]) if len(args) > 1 else 3
    blocks = load_blocks(wav)
    print(f"WAV {wav.name}: {len(blocks) * BLOCK_SECONDS:.2f}s, {runs} runs against {URL}")

    results = []
    for i in range(runs):
        marks = await one_turn(blocks)
        results.append(marks)
        print(f"run {i + 1}: " + ", ".join(f"{k}={v * 1000:.0f}ms" for k, v in marks.items()))

    print("\nmedian ms after the last speech block was sent:")
    for key in ("turn_end_detected", "transcript", "first_llm_token", "first_audio"):
        values = [r[key] for r in results if key in r]
        if values:
            print(f"  {key:18} {statistics.median(values) * 1000:7.0f}")


if __name__ == "__main__":
    asyncio.run(main())
