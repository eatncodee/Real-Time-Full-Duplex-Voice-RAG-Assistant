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

## 2026-12-12 — Phase 1: streaming Cartesia TTS and fakes

`app/voice/tts/base.py` (the `SpeechSynthesizer` / `Reply` protocols), `app/voice/tts/cartesia_stream.py`, `app/voice/fakes.py`.

First we probed the live API with the Cartesia SDK (3.0.2):
- `flush_id` on chunks starts at **0** and goes up by one per flush. With `flush=True` on each push, it is the sentence index. That's the hook for barge-in history.
- First audio arrived ~110–120 ms after the first push, with or without flush.
- **Cold first connect: 5.3 s** (once); warm connects ~130–280 ms. The synthesizer connects once per call, before the first reply.

Design: one WebSocket per call, **one Cartesia context per reply**, each sentence pushed with `continue=True` and `flush=True`, output `pcm_s16le` @ 24 kHz. `cancel()` sends Cartesia's cancel request and makes `chunks()` return at once.
Improvements on Trovex: one context per reply instead of a fresh context per sentence (Trovex loses intonation between sentences), and a typed event loop instead of guessing at the SDK's message shapes.

Live run (`latency_tests/tts_stream_latency.py`, 3 sentences pushed 300 ms apart, 2 runs):
- first audio per reply: 128, 395, 154, 127, 159, 120 ms (an earlier run: 193, 123, 173 ms)
- cancel 300 ms after first audio: the stream stopped **2 ms** after `cancel()`, and only segment 0 had any audio
- in those 300 ms Cartesia had already sent **2.9 s** of audio. Generation runs far ahead of playback, so barge-in (Phase 5) must also clear audio queued on the track.

Sample of the first reply (for listening): written to the path passed to the script; not committed.

Checks:
- `tests/voice/test_cartesia_stream.py` (8 tests, local fake Cartesia WebSocket via the SDK's `websocket_base_url`): segment indices, request shape (format, continue/flush, one context per reply, final `continue=False`), auth header, a new context per reply, cancel stops the stream and sends `{"cancel": true}`, timeout only while text is waiting, server error, misuse.
- `tests/voice/test_fakes.py` (3 tests).

Test suite: `uv run pytest` → 33 passed. Pinned `asyncio_default_fixture_loop_scope = "function"` to silence pytest-asyncio's warning. The other two warnings are deprecations inside anyio/chromadb/google-genai.

---

## 2026-12-12 — Fixes from the independent review of Phases 0–1

Two independent checks ran on the branch: a verification agent in a fresh context (fuzzing, fake servers, one live run of each latency script) and `/code-review`. Fixes below, one commit each, each with a test that fails on the old code.

### Sentence chunker
- `**Haan.** Next`, `"hi." Then`, `(see above.) Next` never split, which was common in Gemini's markdown answers. Closing quotes/brackets/markdown are now skipped before looking for the space.
- Real sentence ends were treated as abbreviations: `No.`, `etc.`, and any number followed by a period (`in 2024.`). Now a list marker only counts at the start of a chunk, and `no.`/`etc.` were removed from the abbreviation list.
- `U.S.` split wrongly; initials are now recognised.
- The forced split at `max_words` used `rfind(",")` and could cut `1,000` → `1,` + `000` and `10:30` → `10:` + `30`. It now only uses a clause break followed by a space.
- Added a 2,000-case random-split test: no text lost or duplicated, no empty or untrimmed chunks.

### Streaming STT
First we checked two assumptions on the live API (probe streamed `golden_test_short.wav`, then flushed):
- every `data` segment follows a `START_SPEECH`; a flush mid-speech gets `END_SPEECH` then `data`;
- **with 1.5 s of silence after the speech, Sarvam finished the segment on its own and never answered the flush.**

Problems found:
- **Lost words (two races):** one "unanswered audio" flag meant any `data` message ended the wait. A segment for earlier speech arriving after the last frame (or after the flush) made `finalize()` skip or end the wait and close the socket before the last words came back.
- **1.5 s wasted per turn:** silent frames after Sarvam's last segment re-set the flag, so `finalize()` flushed and waited the full timeout for an answer Sarvam never sends.
- **Wrong error type:** a normal close by Sarvam (code 1000) escaped as websockets' `ConnectionClosedOK` instead of `SttError`, and the flush send had no timeout.
- An exception in `on_partial` stopped the reader. `write()` after `finalize()` said "before start()".

Fix: count `START_SPEECH` vs `data`. Flush and wait only while a started segment is unanswered. The flush send is bounded and turned into `SttError`. A server close becomes `SttError`. Callback errors are logged.

Live after the fix (`latency_tests/stt_stream_latency.py <wav> 20 saaras:v3 <silence_ms>`):

| Clip | + 800 ms silence | no silence |
|---|---|---|
| short (5 s) | **40 ms** | 242 ms |
| long (11.5 s, Hindi) | **38 ms** | 450 ms |

In the live pipeline there's always silence before our VAD ends the turn, so the transcript is effectively ready as soon as the turn ends.

Tests: `tests/voice/test_sarvam_stream.py` now scripts the fake server like real Sarvam (START_SPEECH before text, no answer to a flush on silence). It has 12 tests; 7 of them fail on the old code, including trailing silence, the late answer for an earlier segment, normal close, and the failing callback.

### Streaming TTS
- **Hang (reproduced by the verification agent):** `chunks()` chose its timeout once per wait. If it started waiting while no text was pending, it waited forever, and a later `push()` never armed a timeout. So a stalled or dropped second sentence hung the reply. Now `push()`/`end()` wake the wait, and it re-arms with a timeout.
- **Silent failure (found while fixing):** after a drop, the SDK reconnects on the next send and forgets every context's queue. A reply caught by that ended with no audio and no error. It now raises `TtsError("…connection was reset…")`.
- **Wrong error types:** the SDK's `ValueError` (push after end) and websockets errors escaped from `push()`/`end()`. They are now `TtsError`, and `push()` after `end()`/`cancel()` is rejected up front.
- **Leaks:** a timed-out or abandoned reply left its queue on the connection and Cartesia kept generating. Now the generator is closed and the context cancelled whenever a reply doesn't finish normally.
- Two concurrent `start()` calls opened two sockets (both providers). Now guarded by a lock.

Live after the fix: first audio 120, 305, 119 ms; cancel stopped the stream in 1 ms.
Tests: `tests/voice/test_cartesia_stream.py` (15 tests) and the STT concurrent-start test. All 7 new ones fail on the old code.

### Parallel tool calls (`app/services/streaming.py`)
Each delta that carried a function name overwrote the previous call, so with parallel `search_documents` calls only the last one ran. Gemini sends `index=None`, so calls can't be keyed by index. Now a named delta starts a new call and argument-only deltas extend the latest one. All searches run concurrently, and one assistant message carries every call, followed by one `tool` message per call.
Tests: `tests/test_streaming_tool_calls.py` (5 tests; the parallel-call test fails on the old code).
Not verified live: the end-to-end run with real Gemini was stopped before it finished, at the user's request.

### Still open after this round
- Each answer is stored twice in history on the old route (`app/routes/voice.py:125-128`). This predates the branch and is left as is; the new session layer (Phase 4) owns history.
- Nobody has listened to the TTS audio yet. The same three sentences gave 6.2–10.8 s of audio across runs.
- Next: Phase 2 (LiveKit transport).

---

## 2026-12-17 — Phase 2: LiveKit transport (built; live room test pending)

Dependencies added (approved): `livekit` 1.3.0, `livekit-api` 2.0.1, `numpy` (it was only coming in through other packages). Every SDK name from the plan was checked against the installed version: `AudioStream.from_track(sample_rate=16000, frame_size_ms=20)` resamples the 48 kHz WebRTC mic for us; `AudioSource(24000, 1, queue_size_ms)` has `capture_frame`, `clear_queue`, `wait_for_playout` and `queued_duration`; `send_text(topic=)` / `register_text_stream_handler`; `AccessToken().with_grants(VideoGrants(...))`. The browser side uses `livekit-client@2.9.1`, and `registerTextStreamHandler`, `sendText`, `startAudio` and `setMicrophoneEnabled` were all confirmed present.

What's built: see "LiveKit transport" in [voice-pipeline.md](voice-pipeline.md).

Checked:
- `POST /voice/session` without LiveKit settings → 503 with a clear message (curl); `GET /voice/livekit` → 200.
- `tests/voice/test_livekit_session.py`: the token is limited to its room, identity, name and a 1 h lifetime; 503 without settings; 429 at the session cap; a failed Cartesia start closes the bot and leaves no session behind.
- `uv run pytest` → 56 passed.

Not checked yet: an actual room. `.env` has no `LIVEKIT_URL` / `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET`. Once they're added, the check is: open `http://localhost:8000/voice/livekit`, press Start, hear the greeting, then hear your own voice about 1 s later. Stop or close the tab, and the server log should show "Bot left room".

## 2026-12-17 — Phase 2: live check against LiveKit Cloud

Keys are in `.env` (checked by name only: a `wss://…livekit.cloud` URL, an `API…` key, a 44-character secret).

**Scripted end-to-end check:** `latency_tests/livekit_echo_check.py` (server on :8000). A fake user joins the real room, waits for the greeting, sends `golden_test_short.wav` as its mic, and records what the bot sends.

| Run | Session start | Greeting audio after join | Echo back after speaking | Echo match |
|---|---|---|---|---|
| 1 | 25.6 s (slow DNS) | 676 ms | 1360 ms | r=0.57, but the only peak: median −0.07, best elsewhere 0.35, loudness 2945 vs 3080 |
| 2 | 5.2 s (slow DNS) | 435 ms | 1280 ms | r=0.97 vs 0.32 elsewhere, loudness ratio 0.98 → PASS |
| 3 | 0.5 s | 750 ms | 1280 ms | r=0.99 vs 0.32 elsewhere, loudness ratio 0.98 → PASS |

The echo comes back about 280 ms later than the 1 s delay we add. That is two trips through LiveKit Cloud (user → SFU → bot → SFU → user) plus jitter buffers, so one way is roughly 140 ms. Run 1's pass threshold (a fixed r ≥ 0.6) was my own arbitrary choice. It was replaced, before rerunning, with "the peak stands out and keeps the loudness", which is what actually identifies an echo.

**Slow DNS on this machine (not our code):** session start took 25.6 s once and 5.2 s once. Timing every step of the Cartesia WebSocket connect showed TCP+TLS at ~45 ms and Cartesia's upgrade reply at ~90 ms, but `getaddrinfo` took **15 s**, and once 868 ms. `getent ahosts` with the cache flushed took 15043 ms and then 5033 ms before dropping to ~15 ms. DNS goes to the router at `192.168.29.1`, through systemd-resolved. Delays of 5, 10 and 15 s match the resolver's retry timeout, so the router is dropping some queries. This will hit any uncached lookup: session start, and later the per-turn STT socket. Options, all outside this repo: point systemd-resolved at a public resolver (1.1.1.1 / 8.8.8.8), or fix the router. A server with normal DNS won't see it. Phase 3 will still open the next STT socket during the current turn, so a lookup is never on the critical path.

**Browser pane test** (`/voice/livekit`): the pane blocks microphone access, so a full spoken test there isn't possible; it needs a real browser. It still found two bugs, both fixed:
1. When the mic was blocked, the page showed "Permission denied" but **stayed in the room**. It now explains the mic is blocked and leaves the room.
2. If the user left before their mic track arrived, the bot **waited out the full 30 s join timeout** in the room. It now leaves at once: 2.8 s after the page reported "disconnected". Test: `test_bot_leaves_at_once_when_the_user_leaves_before_their_mic_arrives`, which fails on the old code.

Also: Python logging wasn't configured, so the app's `log.info` lines never appeared. `app/main.py` now sets INFO, and libwebrtc's per-candidate warnings are hidden.

`uv run pytest` → 57 passed.

Not checked: you hearing the greeting and your own echo through your own browser and mic. Open `http://localhost:8000/voice/livekit` in Chrome with the server running.

## 2026-12-17 — Phase 3: Silero VAD and the turn loop over LiveKit

**Built:** `app/voice/vad/silero.py`, `app/voice/session.py`, route wiring, page states, `latency_tests/livekit_turn_check.py`. The Phase 2 echo probe is removed. `onnxruntime` is now a direct dependency; it was already installed through chromadb.

**Silero context finding:** Silero v5 expects each 512-sample chunk with the previous 64 samples in front. Trovex's `silero.ts` feeds bare chunks. On `golden_test.wav` at p ≥ 0.5:
- Bare chunks: the sentence breaks into many short bursts with dips below 0.5 inside words, 258 speech chunks.
- With context: long clean runs that break only at real pauses, 277 speech chunks.
- Speech found between 1056 ms and 11104 ms either way.

So we feed the context. Inference takes 0.18–0.19 ms per 32 ms chunk, so there's no worker thread.

**VAD unit results:** one START and one END for each golden clip. END lands 704 ms after the last speech chunk with `silence_ms=700`. Pauses of ~350 ms inside a sentence don't end the turn. Frame sizes from 1 to 2048 samples give identical events. Hiss and silence give none. (`tests/voice/test_silero_vad.py`, 12 tests.)

**Sarvam idle sockets:** a socket opened ahead of time and left idle for 5, 30, 90 and 200 s still transcribed the clip correctly, finalizing in 106–117 ms. So opening the next turn's socket at end of speech is safe. A reconnect-and-resend path covers it anyway, tested with a fake.

**Live check** (`livekit_turn_check.py golden_test_short.wav 3`, LiveKit Cloud): PASS, 3 of 3 turns with `hearing → processing → speaking → listening`, transcript "Is Rudraksh a good problem solver and usne kitne", and reply audio heard.

| Turn | VAD end → transcript (server) | VAD end → first audio (server) | Last word → `processing` (client) | Last word → reply heard (client) |
|---|---|---|---|---|
| 1 | 132 ms | 242 ms | 894 ms | 1337 ms |
| 2 | 175 ms | 293 ms | 914 ms | 1597 ms |
| 3 | 194 ms | 308 ms | 891 ms | 1667 ms |

An earlier run gave 100/76 ms transcripts and 188–228 ms first audio. Without the LLM, a reply is heard about 1.3–1.7 s after the last word. The VAD's 700 ms silence window is the largest share; 500 ms is the floor Sarvam's finalize assumes (its comment), so Phase 4 can try 500–600 ms.

**Bugs found on the way:**
- When TTS failed partway through a reply, the session didn't cancel it. Cartesia's reply cancels itself, but the interface doesn't promise that. Fixed; `test_tts_failure_skips_the_reply_and_the_session_keeps_listening` fails on the old code.
- The check script's own bugs: "last speech frame" was timed when the frame was *queued*, not sent (the mic source buffers up to 1 s), which overstated client latency by ~2 s. Also, cancelling its silence-sender mid-`capture_frame` broke the source for the next turn (`InvalidState`). Both fixed in the script.

**DNS on this machine, again:** several live runs failed before any of our code ran.
- Session start got a 502 when Cartesia's handshake timed out at 10 s; its CloudFront record expires every 60 s.
- Sarvam lookup took 10 s and the LiveKit host lookup 5 s.
- The scripted client's own LiveKit connect timed out on the region lookup, once leaving it with no mic.

Runs pass after `getent ahosts` warms the cache. The fix is outside the repo: a working DNS resolver on this machine (`resolvectl` shows the router `192.168.29.1`). A browser test would hit the same thing.

`uv run pytest` → 83 passed.

Not checked: speaking to it yourself in Chrome. The browser pane blocks the mic.

**Independent review (fresh agent) and `/code-review`.** All fixed, each with a test.
- A failed STT reconnect, or a failed fallback connect, ended the whole session. Now it skips the turn.
- On app shutdown, cancelling `_run` left the session task running with a Sarvam socket open (`asyncio.wait` doesn't cancel what it waits on). It now cancels and awaits both in `finally`.
- The resend path was tested only on the first frame, and the VAD band wasn't tested at all. Both mutations passed the old tests.
- VAD silence was counted as a total of chunks, so in-between chunks paused it. END could come seconds late, or never under steady noise. It is now timed from the first silent chunk, as Silero's VADIterator does.
- A responder exception or a `new_reply()` failure ended the session. Now it skips the reply and closes the responder's generator.
- With STT down, the session retried on every frame of the same sentence. Then the skip path waited for a second END when the failing frame already carried the END, leaving the user in "hearing" until they spoke again. Both fixed.
- The half-duplex test didn't send audio while the bot spoke. The check script raised KeyError on a turn missing a state. The Silero model loaded lazily on the event loop; it now loads at startup. CLAUDE.md drifted from AGENTS.md, and `tests/test_repo_docs.py` now guards that.

`uv run pytest` → 92 passed. The live 3-turn check passed twice after the fixes: reply heard 1.18–1.66 s after the last word, with one outlier at 2.09 s (turn 1 of the last run: `speaking` arrived at 1.15 s, so the extra ~0.9 s was between the bot queuing audio and loud audio reaching the client; not investigated further).

## 2026-12-17 — Phase 4: the RAG brain in the voice loop

**Built:**
- `stream_answer` in `app/services/streaming.py`. The old route's `stream_rag_response` now wraps it; its 5 tests pass unchanged.
- `app/voice/events.py` (`Searching`) and `app/voice/brain.py` (`Brain`).
- The filler, TTS cleaning and new metrics in `session.py`.
- The route now uses `Brain().respond`.
- `latency_tests/brain_latency.py`.
- The turn check accepts Devanagari transcripts, fails on an apology-only reply, waits 60 s per turn, and pauses 5 s between turns.

**Live result** (`livekit_turn_check.py golden_test.wav 3`, the full Hinglish question about LeetCode): PASS, 3 of 3.
- Sarvam wrote the question in Devanagari, and Gemini answered in Hindi from the resume: 1000+ problems, peak rating 1735, and advice to focus on harder problems.
- Turn 1 searched, and the filler ("Sure, let me check that for you.") played first.
- Turns 2 and 3 answered from history without searching again.

| Turn | Transcript | Search decided | Filler / first audio (server) | First answer text (server) | First audio heard (client, from last word) |
|---|---|---|---|---|---|
| 1 | 321 ms | 5322 ms | 5454 ms | 10132 ms | 7162 ms |
| 2 | 287 ms | — | 4192 ms | 4016 ms | 6185 ms |
| 3 | 238 ms | — | 3244 ms | 3070 ms | 4465 ms |

An earlier run of the same check gave: search at 1471 ms, filler audio at 1584 ms, answer text at 5049 ms; a no-search turn had answer audio at 2150 ms. Everything except Gemini is now small: VAD 700 ms, transcript 0.24–0.32 s, embedding search ~0.45 s, TTS ~0.15 s. **Gemini's response time is now the whole story, and on this key it swings a lot.**

**Where the time goes on a document question** (traced inside `stream_answer`, DNS warm):
- First call to the tool decision: 1.0–1.9 s.
- Search: 0.45–0.9 s. That's the Gemini embedding API; the Chroma query itself takes 2–8 ms.
- Second call to its first text: 0.45–1.5 s.
- With cold DNS, the second call took **7–8 s**: the router DNS stall from Phase 2 again, now on `generativelanguage.googleapis.com`.

**Thinking (`reasoning_effort`), honestly:**
- The first `brain_latency.py` run (3 each) showed default 9.5 s, `low` 10.2 s and `none` 4.1 s to the first sentence on the document question.
- A later interleaved run (8 each, first call only) showed `none` with a median of 2.0 s (0.83–4.6 s) and the default 1.1 s (0.74–3.4 s).
- Usage reports no reasoning tokens either way, so I can't confirm what the setting does.
- Conclusion: the free tier's jitter is bigger than any thinking effect I can measure. `none` stays, because it can't add thinking time. The claimed speedup is withdrawn.

**Gemini empty answers:** in a trace, two follow-up calls in a row streamed only `stop`, with no text and no tool call. Before the fix, a voice turn would have played the filler and then gone silent. Now a call that produces nothing is retried once. Live, 1 of 8 follow-ups was empty and the retry recovered it. If it fails again, or Gemini errors (for example the free tier's HTTP 429, hit during these measurements at 15 requests per minute), the brain says `NO_ANSWER` instead of going silent. Tests: `tests/voice/test_brain.py`; the retry tests fail with `EMPTY_ANSWER_ATTEMPTS = 1`.

**Hindi TTS:** Cartesia `sonic-3` with no language set speaks Devanagari correctly. A round trip through Sarvam gave similarity 0.98, against 0.92 with `language="hi"` and 0.93 with `"en"`. English text read with no language: 0.92. No change needed.

**`gemini-2.5-flash-lite`:** the first call was ~1.0 s, but it answered without searching in 2 of 3 document questions. That's a correctness loss, so it isn't used.

`uv run pytest` → 106 passed.

Not checked: you asking it questions in Chrome, and answer quality beyond these resume questions.

**Independent review:** it found nothing serious in history handling, trimming, the retry or the generator cleanup. Six findings, all fixed with tests:
1. The old route's "✨ Generating answer..." moved to the first answer text and was lost on the error and empty paths. It is now sent from an `after_search` callback; the reviewer's side-by-side script shows identical messages to HEAD in all 3 scenarios.
2. With only markdown pending before the search (`**`), no filler was spoken: the check ran before cleaning. This test fails on the old logic.
3. `Brain(max_turns=1)` raised IndexError.
4. The apology test passed even with the wrong retry count, because a fake running out of responses was turned into an apology. The fake now raises a `BaseException`.
5. The apology counted as LLM first-text latency.
6. A failed turn left history ending on a user or tool message; the apology is now recorded.

**Per-call LLM timing is logged now** (`LLM call 1: … ms`, `search: … ms`, `LLM call 2: first chunk after … ms`). Final live run, document question:
- Gemini call 1: 1716 ms.
- Search: 897 ms.
- Call 2 first chunk: 1161 ms.
- From end of speech: search decided at 1981 ms, filler audio at 2093 ms, answer text at 4042 ms. On the client, the filler was heard 3.2 s after the last word.
- No-search turn: answer audio 1583 ms after end of speech (server), heard 2.6 s after the last word (client).

The 5–6 s tool decisions in earlier live runs were Gemini's own variance; the server code adds nothing to it.

`uv run pytest` → 111 passed.

## 2026-12-17 — Phase 5: barge-in

**Built:**
- `SileroVad.voiced_ms`.
- In `VoiceSession`: the barge-in watcher, `_interrupt`, the carry into the next turn, `_Playback` for heard-text tracking, and the `on_heard` hook.
- `Brain.heard`.
- The route wires `brain.heard` in.
- `latency_tests/livekit_barge_in_check.py`.
- The test FakeBot now models playout: it blocks at 2 s queued like LiveKit, and `clear_playout` drops what's queued.

**Unit tests** (fakes; playout sped up 5–10×):
- Talking over a reply stops it; nothing stays queued; the interrupting words become the next turn's transcript.
- History keeps exactly the fully played sentences: interrupting at ~1.6 s of a reply whose sentence 1 ends at 1.25 s and sentence 2 at 2.25 s keeps `"First sentence of the answer.…"`.
- A 200 ms burst doesn't interrupt.
- Interrupting during the search closes the brain's generator.
- Two interruptions in a row.
- No audio is played after the interruption.
- The suite passed 3 runs in a row (120 tests).

**Live over LiveKit Cloud**, talking over the answer (not the filler), 3 runs, all PASS:

| Run | `interrupted` after user onset | Bot audio stopped at client | Server: detection → cleared | Heard |
|---|---|---|---|---|
| 1 | 496 ms | 540 ms | 11 ms | the filler |
| 2 | 485 ms | 529 ms | 5 ms | the filler |
| 3 | 582 ms | 634 ms | 3 ms | filler + first answer sentence |

In every run, the interruption ("Is Rudraksh a good problem solver…") was transcribed and answered as the next turn.

Two earlier runs talked over the filler, or over the silent wait before the answer. One stopped at 663 ms. The other had nothing audible to stop, and barge-in correctly cancelled the pending answer.

**Measurement bugs in my own check, fixed before these numbers:**
- I took the first gap in the audio as "stopped". A pause inside speech, or the next answer, fooled it: it reported 7660 ms and 133 ms for real stops of about 600 ms.
- It now uses the last audio span that began before `interrupted`, and prints the spans.

**Against the plan's < 300 ms target:** 530–630 ms is what you get from requiring 320 ms of voice (against coughs and echo) plus the trip through LiveKit. `BARGE_IN_MS` is the knob.

Not checked: barge-in with real laptop speakers and browser echo cancellation. A scripted client has no echo.

**Independent review of barge-in:** no serious bug found in the interrupt, carry or heard logic. Fixed with tests:
1. **Flaky test.** The suite failed about half the time: the fake measured "queued" after the next turn had already queued audio. The fake bot now snapshots its state when `interrupted` is sent.
2. **A barge-in VAD exception counted as the user talking.** That would cut every reply and replace history with "…". Now it's logged, and the reply plays to the end without barge-in.
3. **Six behaviours had no guarding test** (shown by breaking the code on purpose): both clears, the stop check before `play()`, segment completeness, not recording the greeting, and carry trimming. They have tests now, and `scripts/mutation_check.py` breaks each one and requires a test to fail. **8/8 caught.**
   - A real race came out of this: barge-in during the slow "speaking" send let the player queue one chunk after the first clear. The second clear removed it, but LiveKit could already have sent a few ms. `stop` is now checked right before `play()`.
4. **Reply finished at the same moment as barge-in fired:** the user's first words are now carried, not dropped.
5. **Soft speech that takes over 1 s to reach 300 ms voiced:** the carry now keeps everything since the voice began (capped at 5 s), so its first words aren't lost.
6. **A player exception during the interrupt** is logged instead of "Task exception was never retrieved".

**Live after the fixes:** 2 more PASSes. Bot audio stopped 558 ms and 801 ms after the user started talking. Across all runs: **529–801 ms**.

## 2026-12-18 — Phase 6: hardening

**LLM time limits.** The OpenAI client waits up to 600 s by default, so a hung Gemini call meant ten minutes of silence. Now `_stream` fails after 10 s with no first chunk, or a 10 s stall between chunks. Before any text, that becomes the brain's apology; after some text, the session apologises.

A test caught a real leak while adding this: on barge-in, the abandoned generators left Gemini's HTTP stream open until garbage collection. `aclosing` now runs through every layer, and `test_the_http_stream_is_closed_when_the_reply_is_dropped_early` guards it.

**Spoken failures:**
- An STT failure says "didn't catch that".
- A reply failure keeps the heard text in history, reconnects Cartesia once if it was the cause, and says `REPLY_FAILED`.
- A failed apology isn't retried.
- Tests cover each one, and the mutation check now has 14 mutations: **14/14 caught**.

**Live Cartesia drop** (`livekit_tts_drop_check.py`, the socket aborted 1 s into a long answer). First run: PASS but slow.
- The SDK logged "closed unexpectedly" at once, but our reply waited out the 5 s chunk timeout. Cartesia had already sent ~6 s of answer audio, so the user heard that, then ~5 s of silence, then the apology. The apology was queued 10.9–11.2 s after the cut.
- Fix: a reply now watches the socket's `wait_closed()`, drains the audio already received, and fails at once.
- After the fix: the apology was queued 6.2–6.3 s after the cut (the received audio finishing). **The silence between the cut answer's last audio and the apology is 670 ms** (reconnect ~170 ms plus TTS first audio). The next question was answered on the new connection: PASS.
- Test: `test_a_dropped_connection_fails_the_reply_at_once_after_the_audio_already_received`, with the fake server aborting TCP. It fails on the old code.

**Cleanup** (`livekit_cleanup_check.py 5`): 5 sessions at once each played the greeting, then the users left. `/voice/status` went from `{sessions: 0, tasks: 3}` to `{sessions: 0, tasks: 3}`. There were 5 "Bot left room" log lines and no participants left in LiveKit: PASS.

**Per-turn summary line:** for example `turn_summary {"room": "voice-…", "turn": 1, "speech_end_to_transcript_ms": 105, "speech_end_to_first_text_ms": 107, "speech_end_to_first_audio_ms": 236, "failed": "TtsError"}`.

**Independent review.** It found 3 real bugs, all reproduced with fakes and now fixed with tests that fail on the old code:
1. **TTS failing while Gemini was still streaming left two assistant messages.** History got the heard text *and* the full unheard answer, because `on_heard` ran before the responder stopped. Fix: call `on_heard` after the feeder is cancelled, the same order as barge-in. The test uses the real `Brain`; the old ones passed `heard.append`, which hid the ordering.
2. **`new_reply()` raising overwrote the previous answer with "…"** (for example after a failed reconnect). Fix: `on_heard` only runs if the responder started.
3. **The lost-socket error was held up by a reconnect.** After the socket was lost, `reply.cancel()` made the SDK reconnect just to send the cancel. That takes up to 10 s when the network is really down. Fix: skip the cancel on a lost socket.
4. **Smaller:** the LLM first-chunk limit could add up to 20 s (headers and first chunk each got 10 s). It's now one deadline.

**Live after the fixes:** 3 more PASSes. The silence before the apology was **10 ms, 10 ms and 2540 ms**. The reply fails as soon as the received audio has been consumed, so the apology is synthesised while ~2 s of it is still queued. The 2540 ms run's cause wasn't measured; most likely a slow reconnect (DNS). Earlier run: 670 ms.

Left as is (from the review, minor):
- The REPLY_FAILED or DIDNT_CATCH apology can be recorded as the turn's `first_audio` metric.
- The DIDNT_CATCH apology sends a `metrics` event for the previous turn.
- A Cartesia socket that drops *between* replies costs the next question (it was costed before too, only more slowly).

Not done: persisting history in Mongo (plan item 5, optional). History lives only as long as the session.

`uv run pytest` → 141 passed (3 runs).

## 2026-12-18 — Phase 7: captions, head-start search, the old route removed

**Captions.** The session sends `user-caption` for each segment Sarvam finishes; the page shows it until the final transcript.
- First live run: one caption only, 1.2 s *after* the user stopped. Sarvam ends a segment only at a pause its own VAD finds, and the test question has none long enough.
- Probe on `golden_test.wav` (11.5 s), with and without `high_vad_sensitivity=true`:
  - **Off:** 1 caption at 12.2 s.
  - **On:** captions at 2.2, 3.4, 4.8, 6.3, 7.5 and 11.6 s, words appearing as spoken.
  - The final transcript kept the English words in Latin script ("What is Rudraksha? a good problem solver …") instead of transliterating them into Devanagari. I judged it no worse; one sample.
- Turned on. Live over LiveKit, 2 turns:
  - 5 captions while speaking, the first 8.7 s before the end.
  - The final transcript came **35–40 ms** after the turn ended (before: 250–290 ms).
  - No caption came after the transcript.
- Tests: captions while talking, after an STT reconnect, and from the final flush (with a slow send). Mutation check: 16/16 caught. A "captions not flushed before the transcript" mutation first survived; the final-flush test now catches it.

**Head-start search** (your choice: reuse when close).
- A/B with `latency_tests/head_start_latency.py`, 8 questions per side, interleaved:
  - Search wait when reused: **0 ms** (5/8 questions).
  - Plain: median **686 ms** (464–899).
  - Missed: median 511 ms, so no cost when it doesn't apply.
- Time to first answer text didn't show the gain: Gemini's own time varied 0.9–8.7 s per call that hour (free tier), far more than the ~0.7 s saved. The saving is on the search wait, which the A/B measures directly.

**The old voice path removed** (your go-ahead): `app/routes/voice.py`, `app/frontend/voice.html`, `app/services/VAD.py`, `app/services/STT.py`, `stream_rag_response` and its `after_search` hook. Its 5 tool-call tests were ported to `stream_answer`. `/ws/voice/x` now returns 404, and `/voice/livekit` returns 200.

**Blocked: Cartesia's credits ran out** (HTTP 402) during the last live run. The failure handling worked as designed (reply failed, reconnect refused, session kept listening). But no live check that needs TTS can run until the account is topped up.

**Independent review.** It found 2 real bugs, both fixed with tests that fail on the old code:
1. **Caption tasks leaked when the room closed mid-turn.** A failing caption send was then never retrieved. They are now cancelled and gathered in `run()`'s `finally`.
2. **`close_enough` split Hindi words into single letters**, so "मोहन की शिक्षा" counted as close to "राहुल की शिक्षा क्या है" (wrong results reused). Fixed with a Devanagari-aware tokenizer and Hindi stopwords.

Also from the review:
- The caption flush before `finalize()` (one send's delay every turn) now runs only on the error path.
- The "from the head start" log count now excludes fallbacks.
- `STT_latency*` scripts are marked as pre-Phase 7.
- A lesson that pointed at the deleted old-route test was reworded.

`uv run pytest` → 149 passed (3 runs). Lint (`ruff --select F`): 10 findings, all in files this phase didn't touch.

## 2026-12-18 — Phase 8: backup voice, access control, limits, cost tracking

Why: Cartesia's credits ran out mid-testing (HTTP 402), and the bot could only apologise. Also, anyone who could reach `POST /voice/session` could spend every provider's credit.

**Backup voice: Sarvam Bulbul v3** (your choice; same key as STT, speaks Hindi).
- Live protocol probe: raw 24 kHz PCM, connect 285 ms, first audio 342 ms, exactly one `final` event per flush. That last point is what ties audio to sentences.
- `FallbackSynthesizer`: Cartesia first, Sarvam if Cartesia can't connect. After a failed reply, the other provider is tried first.
- Tests:
  - 10 against a fake Sarvam TTS server: segments, empty text, a cancel leaving no stale audio, errors, timeouts, drop and reconnect, keep-alive ping.
  - 5 for the fallback order.
  - Four deliberate breaks, each caught by a test: the cancel keeping its socket, every chunk tagged segment 0, empty text sent, and no switch after a failed reply.
- Live, with Cartesia still returning 402: 2 sessions spoken entirely by Sarvam, covering the greeting, the filler, an apology and a full answer. PASS.

**Access and limits** (your choices: invite codes, SQLite, block new sessions at the cap).
- Live:
  - no code → 401
  - a wrong code → 401
  - the same code while its session runs → 429
  - after a restart with a cap below the day's spend → 429 "daily spending limit"
  - spending persisted across the restart
- Tests:
  - closed access when no codes are set
  - 401 before any setup detail leaks
  - an IP blocked after 10 wrong codes, even for a right one
  - the day limit and the spending cap
  - two simultaneous requests with one code → exactly one 200. The room is reserved before the first await; without that, both requests pass.
  - the time limit: an idle session says goodbye; a turn in progress is answered in full first

**Cost tracking.**
- Gemini's OpenAI-compatible stream returns usage with `stream_options.include_usage`, as a running total on every chunk (checked live), so the last one is used. A side-by-side live call showed no added latency: first chunk 5.3 s without it, 4.5 s with it. Gemini was slow that hour either way.
- One live session recorded: 10.9 s STT, 126 Sarvam characters, 36 embedding tokens, 235 LLM input tokens (estimated: Gemini timed out before its first chunk), 1.06 LiveKit participant-minutes. `scripts/usage_report.py` printed it per invitee and per kind.

**Found on the way: tests were calling Gemini.**
- Since the head-start search, every `Brain` test without its own fake search sent a real embedding request. That made the suite slow and sometimes hung it, because this machine's DNS stalls.
- `tests/conftest.py` now refuses any non-local network lookup and fails the test at teardown, even when the code under test swallows the error, as the head-start search does by design.
- Shown to fail: 3 errors with the default fake search removed. The suite now runs in ~37 s on a loaded machine (it was 66–74 s).

**Independent review.** Fixed, each with a test:
1. **A failure after connecting** (e.g. a SQLite error) left the invite code locked out and the room counted against `MAX_SESSIONS` until a restart, with the LiveKit room and TTS sockets still open. Everything from the reservation until the session task exists now releases and closes on failure.
2. **A Sarvam socket closed while idle** made the next reply fail instead of reconnecting. `_socket()` now reconnects a socket that is no longer open.
3. **Speech that never ends** (music or noise holding the VAD in "speaking") kept a session and its paid STT going past the time limit. A turn in progress now gets `TIME_LIMIT_GRACE_S` (60 s) past the limit, then the goodbye.
4. **The test "the time limit never cuts off a turn"** fed audio instantly, so the limit never fell mid-speech. It now feeds 20 ms frames in real time, with the limit inside the speech.

Smaller fixes:
- A barge-in after the deadline is answered before the goodbye.
- A cancelled Sarvam reply leaves no stray tasks.
- A non-JSON frame is a `TtsError`.
- A refused LLM request (e.g. 429) counts no tokens.
- Forgiven IPs aren't kept in memory.
- `MAX_SESSION_MINUTES` ≤ 0 is refused at startup.
- The page only remembers a code that worked.

Left as is, and documented:
- **Proxies:** the wrong-code limit keys on the client IP, so behind a proxy without forwarded headers it is shared by everyone.
- **Several workers:** the per-code and global limits are per process.
- **An unverified assumption:** Sarvam sends one `final` per flush. Seen live for every flush tried; if it ever sent more, segments would shift.

`uv run pytest` → 197 passed. Lint (`ruff --select F`): the 10 old findings only.
