#!/usr/bin/env python3
"""Breaks the voice session on purpose, one way at a time, and checks the session tests catch each break.

Each mutation removes a behaviour the tests are meant to guard: barge-in (the Phase 5 review) and spoken
failure handling (Phase 6). See docs/progress.md.
A MISSED line means a test went soft. The file is always restored.

Run:  uv run python scripts/mutation_check.py      (exit code 1 if any mutation is missed)
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SESSION = ROOT / "app/voice/session.py"

MUTATIONS = {
    "no first clear": (
        "        stop.set()\n        self._bot.clear_playout()\n        # Not cancelling",
        "        stop.set()\n        # Not cancelling",
    ),
    "no second clear": ("        self._bot.clear_playout()\n        heard = playback.heard(position)", "        heard = playback.heard(position)"),
    "no stop check before play": (
        "            # Checked again: barge-in can fire during the sends above, and a chunk queued after the clear plays.\n"
        "            if stop.is_set():\n                return\n",
        "",
    ),
    "segments always whole": ("whole = self.complete or any(s > segment for s in self._segment_end)", "whole = True"),
    "greeting recorded": (
        "carry = await self._speak(_once(self._greeting))",
        "carry = await self._speak(_once(self._greeting), record_heard=True)",
    ),
    "no carry trimming": ("            _trim_to(carry, MIC_SAMPLE_RATE * 2 * limit_ms // 1000)", "            pass"),
    "fixed 1 s carry": ("limit_ms = CARRY_MS if self._barge_vad.voiced_ms == 0 else MAX_CARRY_MS", "limit_ms = CARRY_MS"),
    "watcher error = barge-in": ("if watcher and watcher.done() and watcher.exception():", "if False:"),
    # Phase 6: failures are spoken, not silent.
    "no reply apology": ("        return await self._speak(_once(REPLY_FAILED), apology=True)", "        return None"),
    "no TTS reconnect": (
        "        if isinstance(failure, TtsError) and not await self._reconnect_tts():",
        "        if isinstance(failure, TtsError) and False:",
    ),
    "no STT apology": (
        "                    carry = await self._speak(_once(DIDNT_CATCH), apology=True)\n",
        "",
    ),
    "apology retried": ("        if failure is None or apology:", "        if failure is None:"),
    "heard not kept on failure": (
        "        if failed_at is not None and record_heard and self._on_heard and feeder:",
        "        if False:",
    ),
    # Phase 7: live captions.
    "no captions after an STT reconnect": (
        "            self._recognizer = self._new_recognizer()\n            self._recognizer.on_partial = self._caption\n",
        "            self._recognizer = self._new_recognizer()\n",
    ),
    "captions not flushed before the transcript": (
        "        await self._flush_captions()\n        self.turns += 1",
        "        self.turns += 1",
    ),
    "heard recorded when the reply never started": (
        "        if failed_at is not None and record_heard and self._on_heard and feeder:",
        "        if failed_at is not None and record_heard and self._on_heard:",
    ),
}


def main() -> None:
    original = SESSION.read_text()
    backup = Path(tempfile.mkdtemp()) / "session.py"
    shutil.copy(SESSION, backup)
    missed = []
    try:
        for name, (before, after) in MUTATIONS.items():
            if original.count(before) != 1:
                print(f"STALE   {name}: the code it mutates changed; update this script")
                missed.append(name)
                continue
            SESSION.write_text(original.replace(before, after))
            result = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/voice/test_session.py"],
                cwd=ROOT, capture_output=True, text=True, timeout=600,
            )
            caught = result.returncode != 0
            print(f"{'CAUGHT' if caught else 'MISSED'}  {name}")
            if not caught:
                missed.append(name)
    finally:
        shutil.copy(backup, SESSION)
    sys.exit(1 if missed else 0)


if __name__ == "__main__":
    main()
