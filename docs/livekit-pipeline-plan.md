# Plan: move the Voice RAG Assistant onto a LiveKit streaming pipeline

Target repo: `~/Projects/Real-Time-Full-Duplex-Voice-RAG-Assistant` (Python, FastAPI)
Reference: `trovex-backend-ts/src/api/course/{livekit,voice-pipeline,driver}` (TypeScript)

---

## 1. Where each project is today

### Trovex pipeline (what we're learning from)

```
 Browser (livekit-client)                      Backend bot participant "persona-bot"  (@livekit/rtc-node)
 ───────────────────────                       ──────────────────────────────────────────────────────────
 mic track 48k ──► LiveKit SFU ──► AudioStream ─► AudioResampler 48k→16k ─┬─► Silero VAD (worker thread)
                                                                          └─► STT provider (streaming WS)
                                                                                     │ recognized text
                                          roomDriver  ◄── "transcription:complete" ──┘
                                          (business logic, LLM stream)
                                               │ LLM tokens → createSentenceProcessor → bot.speak(sentence)
                                               ▼
                                          botTranscriptionQueue (serial) ─► TTS provider (one WS per session)
                                                                               │ PCM chunks
                                          textToSpeechQueue (serial) ─► resample → AudioSource.captureFrame
 bot audio track ◄── LiveKit SFU ◄─────────────────────── LocalAudioTrack (24 kHz) ◄──┘
 text topics  ◄────────── sendText(topic): state changes, user/bot transcripts, metrics
 text topics  ──────────► registerTextStreamHandler: start-course, pipeline-pause, pipeline-resume
```

Files that matter, in reading order:

| Concern | File | What to take from it |
|---|---|---|
| Media + pipeline glue | `livekit/livekit-service.ts` | Bot joins as a participant, publishes an `AudioSource` track, reads the learner's track through `AudioStream` + `AudioResampler`. Two serial queues (sentences→TTS, audio→track). State machine. Playout-finished detection. Cleanup on leave. |
| Business driver | `driver/roomDriver.ts` | Owns the turn loop through events only: `user:joined`, `transcription:complete`, `bot:speaking:end` → `bot.listen()`, `user:left`. Calls `bot.speak(text)` per sentence and `bot.speak("")` to end a reply. `safeBotHandler` wraps every handler. Idempotent start guard. |
| Token / session start | `driver/room-driver.controller.ts`, `livekit/utils.ts` | HTTP endpoint validates, creates room id, starts the bot, returns a user token. |
| STT contract | `voice-pipeline/speech-recognition/index.ts` | `write / startRecognizing / stopRecognizing / closeSession` + events `sessionStarted, recognizing, recognized, sessionStopped, error`. Factory by platform. |
| Sarvam streaming STT | `.../speech-recognition/providers/sarvam/index.ts` | `wss://api.sarvam.ai/speech-to-text/ws`, base64 PCM frames, `flush` on end, `vad_signals`. |
| TTS contract | `voice-pipeline/speech-synthesis/index.ts` | `startSession / write(sentence) / done() / closeSession` + events `start, data, end, error`. |
| Cartesia TTS | `.../speech-synthesis/providers/cartesia/index.ts` | One WS per session, serial request queue, `contextId` per sentence, `pcm_s16le` @ 24 kHz. |
| VAD | `voice-pipeline/vad/{silero,worker,vadManager}.ts` | Silero ONNX, 512-sample (32 ms) chunks @16 kHz, prob ≥ 0.75, end after `speechTimeoutMs` (1500) of silence, `initialTimeoutMs` (6000) fallback "manual" end, metrics (inference ms, end-detection latency). Runs off the event loop. |
| Sentence chunking | `sales/courseFlowLogic/utils.ts` | Split on `. ! ?` only when followed by a space or end of buffer (so `3.14` and `e.g.x` don't split); `flush()` on the last chunk. |
| Test harness | `livekit/__tests__/voicePipelineHarness.ts`, `cartesiaHarness.ts` | Fake providers drive the pipeline in tests without network. |

**Important difference:** Trovex is **half-duplex**. The VAD is paused and mic frames are dropped (`isVadActive = false`) while the bot speaks; the mic only reopens after playout ends. Interruption is client-driven (`pipeline-pause`). Your project's whole point is barge-in, so we take Trovex's structure and add full-duplex on top (Phase 5).

### Your Voice RAG Assistant today (`main`)

- Transport: raw FastAPI WebSocket, browser `ScriptProcessorNode` sends Int16 PCM, server sends `pcm_f32le` @ 44.1 kHz bytes back.
- VAD: RMS threshold 700, 0.8 s silence (`app/services/VAD.py`). Sensitive to noise and mic gain.
- STT: **batch** — whole utterance → WAV → Sarvam REST (`app/services/STT.py`). Latency grows with utterance length.
- LLM: Gemini via OpenAI-compatible API, streaming, tool call → Chroma search → second streamed call (`app/services/streaming.py`).
- Chunking: regex split on `.!?,\n` + a 10-word emergency split (`routes/voice.py:on_text_chunk`).
- TTS: one Cartesia WS per connection, `asyncio.Queue` of sentences, `interrupt_event` kill switch.
- Barge-in: works, but driven by the RMS detector and a client `interrupt` message.
- State: `user_histories` global dict, in-memory, unbounded.
- No metrics, `print` logging, no tests on `main` for the voice path.

---

## 1b. The guiding rule: everything streams, no stage waits for a whole unit

Every stage starts working on the first chunk it gets and passes its own first chunk on at once. Quality is protected by how we chunk, not by waiting.

| Stage | Today | Streaming target | Latency win | Quality guard |
|---|---|---|---|---|
| Mic → server | 4096-sample ScriptProcessor blocks (~256 ms) over WS | WebRTC Opus 20 ms frames via LiveKit | ~200 ms + jitter handling | Browser AEC / noise suppression / AGC on |
| VAD | RMS on each block | Silero on 32 ms chunks | Faster, more accurate end of turn | Probability threshold, not volume |
| STT | Whole utterance → REST after silence | Frames go to the Sarvam WS **while the user speaks**; only a flush is left at the end | Removes the whole STT upload + processing wait | Pre-roll buffer so the first syllable isn't cut |
| LLM | Streams (good) | Streams; connection kept alive; optional speculative start on a stable partial transcript, thrown away if the final differs | Saves the first-token wait | Only the final transcript is stored in history |
| RAG | Runs after the tool call is fully streamed | Start retrieval in parallel (Phase 7); speak a filler while it runs | Hides retrieval time | Filler is short and natural |
| Text → TTS | Sentence/comma regex + 10-word split | **First chunk small** (first clause or ~6 words) for fast first audio, then full sentences | First audio ~1 sentence sooner | One Cartesia context per reply with `continue=true`, so splitting doesn't break intonation |
| TTS → track | f32 44.1 kHz bytes over WS | s16 24 kHz frames pushed to the track as each chunk arrives | Less data, no extra buffering | Sonic-3 at 24 kHz is full speech quality |
| Connections | Cartesia WS per client; Sarvam per request | STT WS, TTS WS, LLM HTTP client and Chroma all opened/warmed **before** the first turn | Removes connect time from every turn | — |

Each phase below is checked against this table: if a stage collects a whole thing before passing it on, that's a bug.

---

## 2. Definition of done

A user opens `voice.html`, clicks Start, and:

1. The page calls `POST /voice/session` and gets `{ livekit_url, token, room }`. The server has already started a bot participant in that room.
2. The page joins the room with `livekit-client`, publishes the mic (echoCancellation, noiseSuppression, autoGainControl on), and auto-plays the bot's track.
3. The bot greets. The page receives `speaking:start` / `speaking:stop` state topics and a `bot-transcription` stream.
4. The user asks a document question. Audio streams to Sarvam **while they speak**. Silero VAD ends the turn. The page gets `listening:start`, `user-transcription`, `listening:stop`, `processing`.
5. The first bot audio plays within the latency target (see §5). The answer is grounded in Chroma when the tool is used.
6. The user talks over the bot: within ~300 ms the bot's audio stops (server clears the track queue), the LLM task is cancelled, history keeps only what was actually spoken, and the new question is answered.
7. Coughs, keyboard noise and the bot's own echo do **not** trigger a barge-in.
8. Closing the tab: the bot leaves the room, STT/TTS sockets close, the VAD is released, no task keeps running (checked in logs).
9. Every turn logs one structured line with its latency breakdown.

Failure paths that must behave:
- Sarvam or Cartesia WS drops mid-call → reconnect once; if that fails, the bot says a short fixed apology through the fallback and stays in the room.
- LLM error/timeout → spoken fallback sentence, back to listening.
- Empty transcript (noise) → back to listening, no LLM call.
- `POST /voice/session` twice → two independent rooms; nothing shared.
- User never speaks → `initialTimeoutMs` fires, nothing crashes.

Must not change: `/documents/*` and `/chat/*` routes, Chroma data.

---

## 3. Target layout (Python)

```
app/voice/
  livekit_bot.py        # ← livekit-service.ts: join room, publish AudioSource, read AudioStream, text topics, cleanup
  session.py            # ← roomDriver.ts: turn loop (on transcript → brain → speak), history, barge-in policy
  state.py              # PipelineState enum + tracker that broadcasts each transition
  playout.py            # serial audio queue, playback_version, finished-detection, clear on interrupt
  vad/silero.py         # Silero ONNX, 512-sample chunks, run in a thread executor
  stt/base.py           # Protocol: start / write / flush_and_finalize / close (+ callbacks)
  stt/sarvam_stream.py  # streaming WS provider
  stt/factory.py
  tts/base.py           # Protocol: start / speak(sentence, version) / end_reply / cancel / close
  tts/cartesia_stream.py
  tts/factory.py
  text/sentences.py     # port of createSentenceProcessor (+ your 10-word latency guard as an option)
  text/tts_clean.py     # your existing clean_text_for_tts, moved
  brain.py              # wraps streaming.py: async generator of text deltas; RAG tool call
  metrics.py            # per-turn timings
app/routes/voice.py     # POST /voice/session (token + start bot); old WS route kept until Phase 7 (built as livekit_voice.py; old route removed in Phase 7)
app/frontend/voice.html # livekit-client from CDN instead of ScriptProcessor + raw WS
```

Python SDK pieces (verify names against the installed `livekit` version before coding):
`rtc.Room`, `room.connect(url, token)`, `room.on("track_subscribed")`, `rtc.AudioStream(track, sample_rate=16000, num_channels=1)` (resamples for you), `rtc.AudioSource(24000, 1)`, `source.capture_frame`, `source.clear_queue()`, `source.wait_for_playout()`, `rtc.LocalAudioTrack.create_audio_track`, `local_participant.publish_track`, `local_participant.send_text(..., topic=...)`, `room.register_text_stream_handler(topic, ...)`, and `livekit.api.AccessToken(...).with_identity(...).with_grants(api.VideoGrants(room_join=True, room=...))`.

Client↔server topics (same names as Trovex so the mental model carries over):

| Direction | Topic | Payload |
|---|---|---|
| server → client | `listening:start`, `listening:stop`, `processing`, `speaking:start`, `speaking:stop`, `idle` | `{turn}` |
| server → client | `user-transcription`, `bot-transcription` | `{text, version, turn}` |
| server → client | `interrupted` | `{turn}` |
| server → client | `call-data` | `{type: "turn-metrics" \| "vad-metrics", ...}` |
| client → server | `start-session`, `pipeline-pause`, `pipeline-resume` | — |

---

## 4. What to take from Trovex, what to improve, what to leave

**Take as-is (the core lessons):**
1. **Media layer vs. brain split.** `livekit_bot.py` knows audio and rooms, nothing about RAG. `session.py` knows turns and RAG, nothing about frames. They talk through a small API (`listen()`, `speak(text)`, `end_reply()`, `send_data()`) and events (`user_joined`, `transcript_complete`, `speaking_end`, `user_left`).
2. **Provider protocols + factory**, even with one vendor each. Swapping Sarvam↔Deepgram or Cartesia↔ElevenLabs later is one file.
3. **Explicit state machine** broadcast to the client on every transition. The UI never guesses.
4. **Two serial queues**: sentences → TTS (concurrency 1, keeps order) and PCM → track (concurrency 1). In Python: two `asyncio.Queue`s with one consumer task each.
5. **End-of-reply sentinel** (`speak("")` → `tts.done()`), and **"finished" means audio actually played out**: wait for `wait_for_playout()` *and* track the captured duration yourself (Trovex hit an SDK bug where the playout promise resolved early; see the comment in `onPlaybackFinished`).
6. **`playback_version` counter**: every interrupt/pause bumps it; any late callback with an old version is ignored. This is what makes barge-in race-free.
7. **Fixed output format**: TTS `pcm_s16le` @ 24 kHz into a 24 kHz track (you currently send `f32le` @ 44.1 kHz: 3.7× the bytes for no audible gain on speech).
8. **Silero VAD** with Trovex's parameters as the starting point, run off the event loop, plus its metrics.
9. **`running` guard + ordered cleanup** on participant leave: stop STT → VAD → TTS → kill queues → disconnect.
10. **Safe handler wrapper**: every event handler logs and swallows its own exceptions with room/turn context.
11. **Per-operation success/failure metrics** (STT cycle, TTS playback, data send).

**Take, but improve:**
- Trovex opens a **new Sarvam WS per turn** (it even logs `sttConnectMs`). Open it at `listen()` *before* the user speaks, or keep one warm and reconnect on close.
- Trovex **sleeps a fixed 500 ms** after `flush` before closing. Instead, wait for the final `data` message with a timeout (e.g. 700 ms).
- Trovex creates a **fresh Cartesia context per sentence**. Use one context per reply with `continue=true` so prosody flows across sentences; cancel the context on barge-in.
- Trovex's sentence splitter has no length guard. Keep your 10-word emergency split as an option for long comma-less sentences.
- Add a **pre-roll ring buffer** (~300–500 ms) so the first syllable before VAD fires still reaches STT (your `master_buffer` rolling window already does this idea).

**Leave out:** avatar output, egress recording, voice switching, the sales flow, ring delay, Redis course cache, multi-provider config from DB, and the Cartesia provider's defensive guessing of message shapes (the Python SDK is typed).

---

## 5. Phased plan (each phase on its own commit(s), each with a check)

Branch: `feat/livekit-pipeline` from `main`. The other branches (`codex/cognito-auth-checkpoint-2026-11-03`, `render-deploy`, `new_setup`) are not part of this work.

**Phase 0 — Baseline**
1. Add a latency script that plays `latency_tests/golden_test.wav` through the current WS route and records VAD-end → first audio byte. → verify: script prints a number; record it in the PR.

**Phase 1 — Provider layer, no LiveKit yet**
1. `text/sentences.py` port + tests (`"Pi is 3.14. Next"` → one split; flush returns remainder; 10-word guard). → verify: `pytest tests/voice/test_sentences.py`.
2. `stt/base.py` + `stt/sarvam_stream.py` (streaming WS, flush, wait-for-final with timeout). → verify: script streams `golden_test.wav` in 20 ms frames and prints the transcript + time from last frame to final.
3. `tts/base.py` + `tts/cartesia_stream.py` (one WS, one context per reply, `cancel()`). → verify: script synthesizes three sentences into a WAV; listen; time-to-first-chunk logged.
4. Fake STT/TTS providers for tests (like `voicePipelineHarness.ts`). → verify: unit tests use them, no network.

**Phase 2 — LiveKit transport**
1. Add the approved deps with `uv add` (§7). Create a LiveKit Cloud free-tier project and put its URL/key/secret in `.env`. → verify: `uv run python -c "from livekit import rtc, api"` works.
2. `POST /voice/session`: make room id, mint user token, `asyncio.create_task(bot.run())`, return `{url, token, room}`. → verify: `curl` returns a token; LiveKit dashboard / server log shows the bot joined.
3. `livekit_bot.py`: publish 24 kHz `AudioSource` track; subscribe to the user's mic as 16 kHz mono. Echo test: play back what the user says, 1 s later. → verify: hear yourself in the browser.
4. New `voice.html` on `livekit-client`. → verify: in the browser, join, see state topics in a debug panel.

**Phase 3 — Half-duplex pipeline (Trovex parity)**
1. `vad/silero.py` (512-sample chunks, threshold 0.75, silence end 800 ms — your current value — configurable, initial timeout). → verify: unit test on `golden_test.wav` gives one speech-start and one speech-end at the right times.
2. `state.py` + wiring: `listen()` opens STT, frames go to VAD and STT, VAD end → STT finalize → `transcript_complete`. → verify: speaking in the browser shows `listening:start → listening:stop → processing` and the transcript.

**Phase 4 — Brain + speaking**
1. `brain.py`: turn `stream_rag_response` into an async generator of deltas (no websocket inside it). → verify: unit test with a stubbed LLM client yields deltas and runs the tool call path.
2. `session.py`: transcript → brain → sentence splitter → `bot.speak()` → `end_reply()`; on `speaking_end` → `listen()`. History per session object, not a global dict. → verify: full spoken Q&A on an uploaded PDF; first-audio latency vs. Phase 0 number.
3. Use your unused `FILLERS`: when the LLM chooses the search tool, speak a short filler while Chroma runs. → verify: a document question plays a filler, then the answer.

**Phase 5 — Full duplex and barge-in**
1. VAD stays on while speaking. Barge-in fires only after ≥ 250–300 ms of sustained speech (higher threshold while the bot talks) to ignore echo and clicks.
2. `interrupt()`: bump `playback_version` → cancel brain task → `tts.cancel()` → `audio_source.clear_queue()` → send `interrupted` → STT already open with pre-roll → `listening:start`.
3. History truncation: record which sentences fully played (playout tracking) and store only those, plus "…" — not the full generated text.
→ verify: talk over a long answer: audio stops < 300 ms after you start (log timestamps); the next answer knows where it was cut. Cough and keyboard noise while it speaks: no interruption. Test with laptop speakers (echo) and with headphones.
4. Tests with fakes: interrupt mid-TTS, interrupt during tool call, interrupt during filler, two interrupts back to back, late audio chunk with an old version is dropped.

**Phase 6 — Production hardening**
1. Timeouts on every external call (STT finalize, LLM first token, TTS first chunk); one reconnect for STT/TTS sockets; spoken fallback on failure.
2. Structured JSON logs with `room`, `turn`; per-turn metrics line: `vad_end→stt_final`, `stt_final→llm_first_token`, `first_token→first_sentence`, `first_sentence→tts_first_audio`, `total_ttfa`.
3. Cleanup on leave (ordered, idempotent) and a cap on concurrent sessions per process.
4. Move blocking Chroma/embedding calls fully off the loop (`asyncio.to_thread`), as `search_documents` already is.
5. Persist history per session (Mongo via `motor`, already a dependency) if you want it to survive restarts.
→ verify: kill the network to Cartesia mid-answer; the bot recovers or apologises. Open and close 5 tabs; logs show 5 clean shutdowns and no leftover tasks.

**Phase 7 — Your Future_plans items**
1. Speculative retrieval: start the Chroma search on the transcript in parallel with the first LLM call; cancel it if the LLM doesn't call the tool, reuse it if it does. → verify: metrics show lower `stt_final→first_token` on document questions.
2. Stream partial transcripts (`recognizing`) to the client for live captions.
3. Remove the old WS route and `VAD.py` once the LiveKit path is the default.

**Then:** independent review agent + `/code-review`, PR with the latency before/after table.

---

## 6. Latency targets (first pass, measure in Phase 0 and revise)

| Segment | Target |
|---|---|
| VAD end of speech (silence window) | 500–800 ms (configurable) |
| STT final after flush | < 300 ms |
| LLM first token (no tool) | < 500 ms |
| First sentence ready | < 200 ms after first token |
| TTS first audio chunk | < 150 ms |
| **User stops talking → bot audio starts** | **< 1.5 s** (no tool), < 2.2 s (tool) |
| Barge-in: user speaks → bot audio stops | < 300 ms |

---

## 7. Decisions

1. ~~Hand-rolled vs. `livekit-agents`~~ **Decided (2026-12-12): hand-rolled on the `livekit` rtc SDK.** We own VAD, turn-taking, barge-in and the queues ourselves, mirroring Trovex's structure. `livekit-agents` is not a dependency; its source is fine to read for ideas.
2. ~~Base branch~~ **Decided: `main`.**
3. ~~LiveKit server~~ **Decided: LiveKit Cloud free tier.** Put `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` in `.env` (and `.env.example` without values). Watch the free-tier minute and concurrency limits when load-testing.
4. ~~New dependencies~~ **Approved** (no `livekit-agents`): `livekit`, `livekit-api`, `onnxruntime` (Silero), `numpy` (used today but only arrives transitively), and `websockets` if the Sarvam SDK's streaming client doesn't fit. Frontend: `livekit-client` from a CDN.
5. **Hosting**: the bot runs inside the web process (like Trovex). Fine for a demo; on a small single-CPU free instance, Silero + several sessions may be tight. (`main` has no deploy config.)

---

## 8. Things noticed in the current code (not part of this plan)

- `streaming.py` appends the assistant answer to `conversation_history`, and `routes/voice.py:run_ai_response` appends it again to the same list, so every turn is stored twice.
- Search results are added as a `system` message instead of a `tool` message tied to the tool call id; the model can't link the result to its call.
- Config calls the Gemini key `OPENAI_API_KEY` (env `key`); rename it to something like `GOOGLE_API_KEY`.
- `embedding.create_embeddings_batch` calls the API once per text instead of batching.
- `user_histories` is a global dict keyed by a client-supplied `userId` and never cleared.
- `chroma_db/` and `.env` exist in the working tree; check that `.gitignore` covers them before pushing.
