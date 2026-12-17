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
- The LiveKit page must leave the room when starting fails (e.g. mic blocked), and the bot must leave as soon as the user does, even before their mic arrives. Check: `tests/voice/test_livekit_session.py::test_bot_leaves_at_once_when_the_user_leaves_before_their_mic_arrives`; the page's side by a browser test with the mic blocked (`docs/progress.md`, Phase 2).
- Before blaming a provider for slow connects, time DNS, TCP+TLS and the upgrade separately. On this dev machine, `getaddrinfo` stalls 5–15 s through the router's DNS. Check: `latency_tests/livekit_turn_check.py` prints the session start time.
- Voice session failures end one turn, never the conversation: an STT failure (even after the one reconnect) or a TTS/responder failure skips the turn and listens again. After an STT failure, wait out the rest of that sentence only if the VAD is still in it. Check: `tests/voice/test_session.py` (`failed_reconnect`, `cannot_connect_at_all`, `failing_on_the_last_frame`, `responder_error`).
- A task that waits on child tasks must cancel and await them in `finally`, so cancelling it (app shutdown) still closes STT sockets before the bot. Check: `tests/voice/test_livekit_session.py::test_cancelling_a_running_session_closes_its_stt_sockets_before_the_bot`.
- VAD silence is timed from its first chunk below `threshold - 0.15`; in-between chunks count toward it, as in Silero's VADIterator. Check: `tests/voice/test_silero_vad.py` (scripted-probability tests).
- A test must exercise what its name claims (feed audio while the bot speaks, fail mid-utterance, not just on frame one). Before trusting a test, break the code on purpose and see it fail.
- Keep `CLAUDE.md` identical to `AGENTS.md`. Check: `tests/test_repo_docs.py`.
- Gemini sometimes streams an empty answer (just `stop`). Retry a call once when it produced neither text nor a tool call, and if the LLM still gives nothing or errors (429 on the free tier), speak `NO_ANSWER` and record it in history. Check: `tests/voice/test_brain.py` (empty/apology tests).
- Test fakes must fail loudly on unexpected calls with a `BaseException`, so the code's own error handling can't turn them into a passing result. Check: `RanDry` in `tests/voice/test_brain.py`.
- Don't claim a latency win from a few runs on a jittery API. Interleave the variants, run 8 or more each, and report the spread (the thinking-setting claim was withdrawn this way). Check: `latency_tests/brain_latency.py`; per-call `LLM call …` logs on the server.
- A refactor of a shared path must keep the old caller's observable behaviour on its failure paths too, not only the happy path. Check: `tests/test_streaming_tool_calls.py::test_old_route_sends_generating_after_the_search_even_if_the_answer_then_fails`.
- Barge-in order: read the playout position, clear, cancel TTS and LLM, let the player end on its own (never cancel inside `capture_frame`), clear again, and check `stop` right before every `play()`. A watcher error is never a barge-in. Check: `uv run python scripts/mutation_check.py` (every mutation must be CAUGHT) plus the barge-in tests in `tests/voice/test_session.py`.
- Fakes must behave like the real thing where timing matters (FakeBot blocks at 2 s queued like LiveKit) and snapshot state at the event, not when the test looks later (that was the 50% flake). Run new timing tests 3+ times before trusting them.
- Measure live latency from the right edges: print the audio spans, and use the last span that started before the event. "First gap after the event" was fooled by pauses inside speech. Check: `latency_tests/livekit_barge_in_check.py`.
