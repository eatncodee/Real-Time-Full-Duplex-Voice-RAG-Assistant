#!/usr/bin/env python3
"""Times the voice brain (Gemini + document search) per reasoning_effort, without audio.

For each effort and question it reports: first text (when the model answers directly), when the search
starts, the first text after the search, and the first full sentence, which is when TTS can start. It
also prints the answers so quality can be compared.

Run:  uv run python latency_tests/brain_latency.py [runs] [efforts, comma-separated; "default" = not sent]
"""

import asyncio
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.voice.brain import Brain  # noqa: E402
from app.voice.events import Searching  # noqa: E402
from app.voice.text.sentences import SentenceChunker  # noqa: E402

QUESTIONS = {
    "general": "What is the capital of France?",
    "document": "Is Rudraksh a good problem solver, and how many problems has he solved?",
}


async def one(effort: str | None, question: str) -> dict:
    brain = Brain(reasoning_effort=effort)
    chunker = SentenceChunker()
    t0 = time.perf_counter()
    marks: dict[str, float] = {}
    answer = ""
    async for event in brain.respond(question):
        now = (time.perf_counter() - t0) * 1000
        if isinstance(event, Searching):
            marks.setdefault("search", now)
            continue
        marks.setdefault("first_text_after_search" if "search" in marks else "first_text", now)
        answer += event
        if chunker.push(event):
            marks.setdefault("first_sentence", now)
    marks.setdefault("first_sentence", (time.perf_counter() - t0) * 1000)
    marks["done"] = (time.perf_counter() - t0) * 1000
    return {"marks": marks, "answer": answer.strip()}


async def main() -> None:
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    efforts = [None if e == "default" else e for e in (sys.argv[2] if len(sys.argv) > 2 else "default,low,none").split(",")]
    for kind, question in QUESTIONS.items():
        print(f"\n== {kind}: {question}")
        for effort in efforts:
            results = []
            for _ in range(runs):
                try:
                    results.append(await one(effort, question))
                except Exception as exc:  # noqa: BLE001 - report and keep measuring the others
                    print(f"  effort={effort}: FAILED {type(exc).__name__}: {exc}")
                    break
            if not results:
                continue
            keys = [k for k in ("first_text", "search", "first_text_after_search", "first_sentence", "done") if all(k in r["marks"] for r in results)]
            summary = ", ".join(f"{k} {statistics.median(r['marks'][k] for r in results):.0f}" for k in keys)
            print(f"  effort={effort or 'default'} (median of {len(results)}, ms): {summary}")
            print(f"    answer: {results[0]['answer'][:160]!r}")


if __name__ == "__main__":
    asyncio.run(main())
