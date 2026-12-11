# LiveKit pipeline: progress log

Branch: `feat/livekit-pipeline` (from `main`). Plan: [livekit-pipeline-plan.md](livekit-pipeline-plan.md). How the new pipeline works: [voice-pipeline.md](voice-pipeline.md).

Newest entries at the bottom. Each entry says what changed, how it was checked, and what's still open.

---

## 2026-12-12 — Phase 0: baseline

### Two bugs on `main` found while measuring

Measuring the current WebSocket route showed it **never spoke an answer to a document question**:

1. **Tool call dropped.** Gemini's OpenAI-compatible stream ends a tool call with `finish_reason="stop"`. `app/services/streaming.py` only collected tool calls on `"tool_calls"`, so the search never ran and the answer was empty (`used_rag: False`, assistant content `""`).
2. **Follow-up request rejected.** Once the tool ran, the search result went back as a `system` message after an `assistant` message. Gemini folds `system` messages into the system prompt, so the request ended on a model turn and failed with `400: Requests ending with a model turn are not supported`.

Fix (commit `d76e828`): collect a pending tool call when the stream ends, and send the result the standard way: an `assistant` message with `tool_calls` (keeping Gemini's `extra_content` thought signature), then a `tool` message with `tool_call_id`.
Checks: `tests/test_streaming_tool_calls.py`. Both new tests fail on the old code and pass on the fix.

### Baseline numbers

Script: `latency_tests/baseline_ws_latency.py` (commit `1c09d09`). It plays a WAV into `/ws/voice/{userId}` the way `voice.html` does (4096-sample Int16 blocks at real-time pace), keeps sending silence, and times each stage from the moment the last speech block was sent. Each run uses a new `userId` because the route keeps history per `userId` in a global dict.

```
uv run uvicorn app.main:app --port 8000
uv run python latency_tests/baseline_ws_latency.py latency_tests/golden_test_short.wav 5
```

`golden_test_short.wav` (5 s, Hindi/English document question), 5 runs, median ms after the last speech block:

| Stage | ms |
|---|---|
| Turn end detected (RMS VAD, 0.8 s silence) | 1028 |
| Transcript (batch Sarvam REST) | 1576 |
| First LLM token (tool call → Chroma search → second LLM call) | 5131 |
| **First audio byte** | **5338** |

Per run first audio: 5449, 5338, 7098, 4944, 3352 ms.

Where the time goes:
- ~1.0 s waiting for silence. Silero + a shorter window cuts this.
- ~0.55 s batch STT after the turn ends. Streaming STT removes most of it.
- ~3.5 s for the two LLM calls plus search. The biggest cost: the first call only decides to search, then the second call answers. Speculative retrieval (Phase 7) and a filler (Phase 4) target this.
- ~0.2 s from first token to first audio. Already good.

Still open: "TTS Worker Error: Unexpected ASGI message 'websocket.send'" in the server log. That comes from the benchmark disconnecting right after the first audio, not from a bug in the voice path.
