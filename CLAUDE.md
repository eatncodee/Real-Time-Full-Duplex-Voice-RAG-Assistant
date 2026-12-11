# Working on this repo

- Docs for the LiveKit voice pipeline live in `docs/`: the plan (`livekit-pipeline-plan.md`), how it works (`voice-pipeline.md`), and a dated progress log (`progress.md`). Update them in the same commit as the code they describe.
- Tests: `uv run pytest`. Latency: `latency_tests/baseline_ws_latency.py` (old WebSocket route).
- Keep `CLAUDE.md` and `AGENTS.md` in sync.

## Lessons and checks

- Gemini's OpenAI-compatible stream ends a tool call with `finish_reason="stop"`, not `"tool_calls"`. Collect a pending tool call when the stream ends. Check: `tests/test_streaming_tool_calls.py::test_tool_call_ending_with_stop_still_runs_the_search`.
- Send tool results as an `assistant` message with `tool_calls` followed by a `tool` message, never as a `system` message (Gemini rejects requests that end on a model turn). Check: `tests/test_streaming_tool_calls.py::test_search_results_are_sent_back_as_a_tool_message`.
- Sarvam streaming STT: wait for text only while a started segment (`START_SPEECH`) has no `data` yet. Count them; never use one flag. Sarvam doesn't answer a flush after silence. Check: `tests/voice/test_sarvam_stream.py` (trailing silence, late answer for an earlier segment).
- Cartesia replies must never hang or go silent: `push()`/`end()` re-arm the chunk timeout, a stream that ends without `done` is a `TtsError`, and every provider error is `SttError`/`TtsError`. Check: `tests/voice/test_cartesia_stream.py`.
- Sentence chunker: punctuation followed by closers (`**`, quotes, brackets) still ends a sentence, and forced splits use only a clause break followed by a space. Check: `tests/voice/test_sentences.py` (includes a random-split no-loss test).
- Stream tool calls by "name starts a new call", not by index (Gemini sends `index=None`); run all of them. Check: `tests/test_streaming_tool_calls.py::test_parallel_tool_calls_all_run_and_share_one_assistant_message`.
- A regression test must fail on the old code: run it against the old code (`git stash push <file>`) before committing the fix.
