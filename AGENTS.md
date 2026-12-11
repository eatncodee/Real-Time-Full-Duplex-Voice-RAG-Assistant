# Working on this repo

- Docs for the LiveKit voice pipeline live in `docs/`: the plan (`livekit-pipeline-plan.md`), how it works (`voice-pipeline.md`), and a dated progress log (`progress.md`). Update them in the same commit as the code they describe.
- Tests: `uv run pytest`. Latency: `latency_tests/baseline_ws_latency.py` (old WebSocket route).
- Keep `CLAUDE.md` and `AGENTS.md` in sync.

## Lessons and checks

- Gemini's OpenAI-compatible stream ends a tool call with `finish_reason="stop"`, not `"tool_calls"`. Collect a pending tool call when the stream ends. Check: `tests/test_streaming_tool_calls.py::test_tool_call_ending_with_stop_still_runs_the_search`.
- Send tool results as an `assistant` message with `tool_calls` followed by a `tool` message, never as a `system` message (Gemini rejects requests that end on a model turn). Check: `tests/test_streaming_tool_calls.py::test_search_results_are_sent_back_as_a_tool_message`.
