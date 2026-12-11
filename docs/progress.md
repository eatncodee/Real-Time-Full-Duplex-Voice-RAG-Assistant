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

---

## 2026-12-12 — Phase 1: sentence chunker

`app/voice/text/sentences.py` (`SentenceChunker`), ported from Trovex's `createSentenceProcessor`, with three changes:
- Punctuation at the very end of the buffer waits for the next delta, so `"3."` + `"14"` is never split. Trovex treats end-of-buffer as a boundary.
- The **first chunk of each reply** may end at a clause break (`, ; :`) once it has `first_chunk_min_words` (4) words. That gets the first audio out sooner. Later chunks are whole sentences, which sound better.
- After `max_words` (25) without a boundary, a chunk is forced out at the last clause break, or else at a word boundary. Your old route did this at 10–12 words, which often cut mid-phrase.
- Also handled: abbreviations (`e.g.`, `Dr.`), numbered items (`1.`), newlines, and the Hindi danda `।`.

`clean_text_for_tts` moved to `app/voice/text/tts_clean.py`; the old route imports it from there.
Checks: `tests/voice/test_sentences.py` (11 tests).

## 2026-12-12 — Phase 1: streaming Sarvam STT

`app/voice/stt/base.py` (the `SpeechRecognizer` protocol) and `app/voice/stt/sarvam_stream.py`.
- Audio goes to Sarvam's WebSocket **while the user speaks**. At the end we send `flush` and wait for the remaining text, up to `finalize_timeout_s`. If Sarvam's own VAD already returned the text, finalize doesn't wait at all.
- This uses the socket directly, not the `sarvamai` SDK: sarvamai 0.1.27's async client passes `extra_headers`, which websockets 16 rejects.
- Improvements on Trovex: `start()` can open the connection before the user speaks (Phase 3 uses this to pre-warm), and there's no fixed 500 ms sleep after flush.

Measured with `latency_tests/stt_stream_latency.py`, which streams a WAV in real time in 20 ms frames. Time is from the end of the audio to the final text:

| Clip | `saaras:v3` | `saarika:v2.5` |
|---|---|---|
| `golden_test_short.wav` (5 s, English/Hindi) | 234, 253 ms | 244, 300, 340 ms |
| `golden_test.wav` (11.5 s, Hindi) | 407, 420 ms | 396–718 ms (8 runs), one 1118 ms |

Both gave identical text, so **`saaras:v3` is the default**. Connecting takes ~210–260 ms, which is why Phase 3 opens the socket ahead of time. For comparison, batch STT on the old route took ~550 ms *after* the turn ended, and that grows with the length of the utterance.

Known flake: in one of ~15 long-clip runs, the final text came back **empty after 3.4 s**. It didn't happen again in 14 more runs. The session layer must treat an empty transcript as "no speech, keep listening", and the per-turn metrics (Phase 6) will show how often it happens. If it recurs, falling back to the batch REST call for that turn is the option.

Checks: `tests/voice/test_sarvam_stream.py` (8 tests, against a local fake Sarvam WebSocket server): audio framing and headers, flush → text, the timeout path, no flush without audio, text that arrived early, server errors, connect failure, idempotent close, missing key.
