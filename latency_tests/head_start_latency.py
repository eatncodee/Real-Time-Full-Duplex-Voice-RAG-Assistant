#!/usr/bin/env python3
"""A/B of the head-start search: the same questions with and without it, interleaved, against real Gemini and
Chroma. Reports the time to the first answer text after the search (when the filler ends and the answer can
start), and whether the model's query was close enough to reuse the head start.

Spaced out for Gemini's free tier (15 requests/min; a document question is 2 calls).

Run:  uv run python latency_tests/head_start_latency.py [runs]
"""

import asyncio
import logging
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.streaming import close_enough, stream_answer  # noqa: E402
from app.voice.brain import VOICE_SYSTEM  # noqa: E402
from app.voice.events import Searching  # noqa: E402

QUESTIONS = [
    "How many problems has Rudraksh solved?",
    "What is Rudraksh's educational background?",
    "Which programming languages does Rudraksh know?",
    "What projects has Rudraksh worked on?",
]
SPACING_S = 9
search_waits: list[float] = []


class SearchWait(logging.Handler):
    """Picks up stream_answer's "search: N ms" line: how long the answer waited for the search."""

    def emit(self, record):
        match = re.match(r"search: (\d+) ms", record.getMessage())
        if match:
            search_waits.append(float(match.group(1)))


async def one(question: str, head_start: bool) -> dict:
    history = [{"role": "user", "content": question}]
    t0 = time.perf_counter()
    marks: dict = {}
    async for event in stream_answer(history, system=VOICE_SYSTEM, reasoning_effort="none", head_start=question if head_start else None):
        now = (time.perf_counter() - t0) * 1000
        if isinstance(event, Searching):
            marks["search"] = now
            marks["queries"] = event.queries
        elif "search" in marks:
            marks.setdefault("answer", now)
    marks["wait"] = search_waits[-1] if "search" in marks and search_waits else None
    marks["reused"] = head_start and "queries" in marks and all(close_enough(q, question) for q in marks["queries"])
    return marks


async def main() -> None:
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    streaming_log = logging.getLogger("app.services.streaming")
    streaming_log.setLevel(logging.INFO)
    streaming_log.addHandler(SearchWait())
    results: dict[bool, list[dict]] = {True: [], False: []}
    for run in range(runs):
        for i, question in enumerate(QUESTIONS):
            # Alternate which goes first, so drift in Gemini's speed doesn't favour one side.
            for head_start in ((True, False) if (run + i) % 2 == 0 else (False, True)):
                r = await one(question, head_start)
                results[head_start].append(r)
                print(f"{'head start' if head_start else 'plain     '}  {question[:45]:45}  search {r.get('search', 0):5.0f}  "
                      f"answer {r.get('answer', 0):5.0f} ms  search wait {r['wait']}  queries {r.get('queries')}  reused {r['reused']}", flush=True)
                await asyncio.sleep(SPACING_S)

    print()
    for head_start in (False, True):
        rs = [r for r in results[head_start] if "answer" in r and "search" in r]
        gaps = [r["answer"] - r["search"] for r in rs]
        print(f"{'head start' if head_start else 'plain     '}: {len(rs)} searched answers; search→answer median "
              f"{statistics.median(gaps):.0f} ms, first answer text median {statistics.median(r['answer'] for r in rs):.0f} ms")
    plain_waits = [r["wait"] for r in results[False] if r["wait"] is not None]
    print(f"search wait, plain: median {statistics.median(plain_waits):.0f} ms (range {min(plain_waits):.0f}-{max(plain_waits):.0f})")
    for reused_side in (True, False):
        waits = [r["wait"] for r in results[True] if r["wait"] is not None and r["reused"] == reused_side]
        if waits:
            print(f"search wait, head start {'reused' if reused_side else 'missed'}: median {statistics.median(waits):.0f} ms "
                  f"(range {min(waits):.0f}-{max(waits):.0f})")
    reused = [r for r in results[True] if r["reused"]]
    print(f"head start reused in {len(reused)}/{len(results[True])} questions")
    if reused:
        print(f"  search→answer when reused: median {statistics.median(r['answer'] - r['search'] for r in reused):.0f} ms")


if __name__ == "__main__":
    asyncio.run(main())
