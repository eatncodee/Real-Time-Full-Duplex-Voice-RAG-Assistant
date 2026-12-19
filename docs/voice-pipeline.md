# How the streaming voice pipeline works

This describes the code under `app/voice/`. It grows phase by phase. Sections marked *(planned)* aren't built yet; see [livekit-pipeline-plan.md](livekit-pipeline-plan.md) and [progress.md](progress.md).

## The rule: everything streams

No stage waits for a whole utterance, answer or audio file. Each stage starts on the first piece it gets and passes its first piece on at once. Quality is protected by *where* we cut (clause/sentence boundaries, one TTS context per reply), not by waiting.

```
 mic ──20 ms frames──► VAD ─┐                                   (planned: LiveKit transport, Silero VAD)
                            └─► STT socket ── text ─► LLM ── deltas ─► SentenceChunker ── sentences ─► TTS context ── 24 kHz PCM ─► bot track
                               (sends while the        (streams)        (first chunk early,             (one per reply,
                                user speaks)                             then sentences)                 flush per sentence)
```

## Building blocks (built)

### Sentence chunker: `app/voice/text/sentences.py`

`SentenceChunker.push(delta) -> list[str]` and `flush() -> list[str]`. One chunker per reply; `flush()` ends the reply and resets it.

| Rule | Why |
|---|---|
| Split after `. ! ? ।` only when **followed by whitespace**, skipping closing quotes/brackets/markdown first (`**Yes.** Next`, `"Hi." Then`) | `"3."` + `"14"` arriving in two deltas must not split; Gemini writes markdown |
| Newline always splits | LLM lists and paragraphs |
| No split after `e.g.`, `Dr.`, initials like `U.S.`, or a list marker (`1.`) at the start of a chunk | Would produce chunks like "Dr." that sound wrong. `No.`, `etc.` and numbers mid-sentence (`in 2024.`) *do* end sentences |
| **First chunk** may end at `, ; :` + space once it has ≥ `first_chunk_min_words` (4) words | Faster first audio; later chunks are whole sentences for better prosody |
| Forced split after `max_words` (25), at the last `, ; :` **followed by a space** if there is one | A run-on sentence can't hold up the audio, and `1,000` / `10:30` are never cut |

`app/voice/text/tts_clean.py` strips markdown, URLs and LaTeX before text reaches TTS.

### Speech-to-text: `app/voice/stt/`

`SpeechRecognizer` protocol (`base.py`): one instance per utterance.

```
start()            # open the socket; call it before the user speaks (pre-warm)
write(pcm) …       # 16 kHz mono Int16, any frame size, while the user speaks
finalize()         # end of turn: flush, wait for the last text (bounded), close → Transcript(text, language)
close()            # abandon (barge-in reset, hang-up); idempotent
on_partial(text)   # optional callback with the text so far
```

`SarvamStreamingRecognizer` (`sarvam_stream.py`) talks to `wss://api.sarvam.ai/speech-to-text/ws` directly:
- query: `model=saaras:v3`, `language-code=unknown` (auto-detect), `input_audio_codec=pcm_s16le`, `sample_rate=16000`, `vad_signals=true`, `flush_signal=true`
- audio message: `{"audio": {"data": base64, "sample_rate": "16000", "encoding": "audio/wav"}}`
- Sarvam sends `START_SPEECH` when a segment begins and a `data` message when it finishes, using its own VAD. `finalize()` counts both: it flushes and waits (up to `finalize_timeout_s`, 1.5 s) only while a started segment has no text yet. Silence after the last segment needs no flush, and Sarvam wouldn't answer one. A late answer for an earlier segment doesn't end the wait for the last one.
- Speech can't be pending without a `START_SPEECH` yet, because `finalize()` runs after our VAD has heard ≥ 0.5 s of silence, longer than Sarvam takes to signal a start.
- Language: the language with the most transcribed characters wins.
- Errors (connect failure, dropped socket, `type: error`) surface as `SttError` from `write()`/`finalize()`.

### Text-to-speech: `app/voice/tts/`

`SpeechSynthesizer` protocol (`base.py`): one connection for the whole call.

```
start()                 # open the socket before the first reply (cold connect once took 5.3 s)
reply = new_reply()     # one per bot answer
  reply.push(sentence)  # returns its segment index 0, 1, 2… ; audio starts at once
  reply.end()           # no more text
  reply.cancel()        # barge-in: stop generating; chunks() returns
  reply.chunks()        # async iterator of AudioChunk(pcm, segment), 24 kHz mono Int16
close()
```

`CartesiaStreamingSynthesizer` (`cartesia_stream.py`), Sonic-3:
- **one Cartesia context per reply**, every push with `continue=True` (intonation carries across sentences) and `flush=True` (generate now)
- Cartesia numbers flushes from 0, so `chunk.flush_id` is the **sentence index**. Barge-in uses this to store only the sentences the user actually heard *(planned, Phase 5)*.
- output `pcm_s16le` @ 24 kHz (the old route used `pcm_f32le` @ 44.1 kHz: 3.7× the bytes)
- `chunks()` raises `TtsError` if pushed text gets no audio within `chunk_timeout_s` (5 s). Silence while the LLM is still writing is not an error, and a `push()` during that silence arms the timeout.
- Every failure is a `TtsError`: Cartesia errors, failed sends, `push()` after `end()`/`cancel()`, and a connection reset. The SDK reconnects on its own after a drop but forgets every context, so a reply caught by a reset fails loudly instead of going silent.
- A reply that fails, times out, or whose consumer stops early cancels its Cartesia context, so generation stops and the connection doesn't keep its queue.

**Audio runs ahead of playback.** In 300 ms Cartesia produced ~2.9 s of audio. On barge-in, cancelling the reply stops generation, but audio already queued on the LiveKit track must be cleared too (`AudioSource.clear_queue()`) *(Phase 5)*.

### Fakes: `app/voice/fakes.py`

`FakeRecognizer` (fixed transcript, records audio) and `FakeSynthesizer` (one 250 ms silent chunk per word, with segments, cancellable). Pipeline tests use these instead of the network, like Trovex's `voicePipelineHarness.ts`.

## Measured latency

| Stage | Old route | New block |
|---|---|---|
| STT final after end of speech | ~550 ms after turn end (batch REST, grows with length) | **~40 ms** after the turn ends with 0.8 s trailing silence, as in the live pipeline; 240–450 ms if the audio stops right at the last word (`saaras:v3`) |
| TTS first audio after first sentence | not measured separately | 120–190 ms (occasionally ~400 ms) |
| STT / TTS connect | per request / per call | ~210–280 ms warm. Pre-warmed so no turn pays it |

End-to-end baseline (old route, document question): **5.3 s** from end of speech to first audio. See [progress.md](progress.md).

Phase 3 over LiveKit Cloud, with repeat-back standing in for the LLM (3 turns, `livekit_turn_check.py`):

| From the user's last word to… | Time |
|---|---|
| bot says `processing` (the VAD's 700 ms silence window + transport) | ~890–915 ms |
| transcript, server clock from VAD end | 75–195 ms |
| first reply audio queued, server clock from VAD end | 190–310 ms |
| **first reply audio heard by the user** | **1.34–1.67 s** |

Without the LLM, the biggest share is the 700 ms silence window. After that comes about 300–450 ms of LiveKit transport and jitter buffering.

## LiveKit transport (built and checked against LiveKit Cloud)

```
browser (livekit.html)                         FastAPI process
──────────────────────                         ───────────────
POST /voice/session ─────────────────────────► makes room "voice-<id>", connects the bot and the Cartesia socket,
                    ◄──── {url, token, room}    then returns a token for user "user-<id>" (1 h, this room only)
joins the room, publishes the mic (AEC, NS, AGC on), plays the bot's track
mic (Opus, 20 ms) ──► LiveKit Cloud ──► AudioStream(16 kHz, 20 ms frames) ──► bot.on_audio(pcm)
bot track ◄── LiveKit Cloud ◄── AudioSource(24 kHz, 2 s queue) ◄── bot.play(pcm)
text topics ◄── bot.send(topic, json)         client topics ──► bot.on_message(topic, handler)
```

- `app/voice/livekit_bot.py` (`LiveKitBot`): the media layer only. `connect()` joins as `assistant-bot` and publishes a 24 kHz track. Only the expected user's mic is read; other participants and their messages are ignored. `play()` queues audio, `clear_playout()` drops queued audio (barge-in), `wait_for_playout()` waits until it has played. `user_joined` / `user_left` are events.
- `app/routes/livekit_voice.py`:
  - `POST /voice/session`: 503 if LiveKit isn't configured, 429 above `MAX_SESSIONS` (5), 502 if the bot or Cartesia can't connect, in which case both are closed again.
  - A session ends when the user leaves, including before their mic arrives, or when no mic arrives within 30 s. Then the bot leaves and the sockets close. App shutdown closes all sessions.
  - `GET /voice/livekit` serves the page.
- `app/frontend/livekit.html`: Start/Stop, a state pill and a log of every server message. It loads `livekit-client@2.9.1` from jsDelivr. If starting fails (for example, the mic is blocked), it says so and leaves the room.
- Logging: `app.*` loggers at INFO ("Bot joined room …", "Bot left room …"). The `livekit` logger is at ERROR because libwebrtc logs every ICE candidate it skips as a warning. A few "codec collision" errors from libwebrtc still show up at session start; audio works despite them.
- `latency_tests/livekit_turn_check.py` is the end-to-end check: a scripted user joins through the API, waits for the greeting, says a WAV N times, and checks every turn's states, transcript and reply audio. (Phase 2's echo probe and its check were replaced by it.)

## VAD and the turn loop (Phase 3)

```
mic 20 ms frames ─► SileroVad ──START──► send 300 ms pre-roll + every frame ─► Sarvam socket (opened ahead of time)
                         └────END (700 ms silence)──► finalize ─► transcript ─► respond(text) deltas
                                    └─► open the NEXT turn's Sarvam socket now      │
SentenceChunker ◄────────────────────────────────────────────────────────────────────┘
      └─► Cartesia reply (one context) ─► bot.play() ─► wait_for_playout ─► listen again
```

- `app/voice/vad/silero.py` (`SileroVad`): Silero v5 over ONNX (`silero_vad.onnx`, MIT, the same file Trovex ships). 512-sample chunks with the previous 64 samples in front, which is what Silero's own wrapper does. Trovex leaves that out; without it our clip broke into several bursts, with it the clip is one clean run (`docs/progress.md`, Phase 3). START at probability ≥ 0.5. END after 700 ms of chunks under 0.35. In-between chunks keep the current state. About 0.19 ms per 32 ms chunk, so it runs on the event loop with no worker thread.
- `app/voice/session.py` (`VoiceSession`): greet → listen → finalize → reply → listen.
  - STT gets audio only from speech start (plus 300 ms pre-roll), so Sarvam isn't sent silence.
  - The next turn's socket opens at end of speech, while this turn is answered. Sarvam keeps an idle socket open for at least 200 s (tested at 5/30/90/200 s). If the socket is dead anyway, the first write fails, and the session reconnects once and resends the utterance.
  - An STT or TTS failure skips the turn and the session keeps listening. An unfinished reply is cancelled. A reply with no text is cancelled rather than ended, because ending an empty Cartesia context waits for audio that never comes.
  - While the bot speaks, the mic is watched for barge-in (below). `barge_in=False` keeps the old half-duplex behaviour.
  - `respond(text)` is an async iterator of text deltas plus `Searching`. The route plugs in `Brain.respond` (below); tests use `repeat_back`.
- States on the `state` topic: `speaking` (first audio of a reply) → `listening` → `hearing` (VAD start) → `processing` (VAD end) → `speaking` … Other topics: `user-transcription` `{text, language}`, `bot-transcription` `{text}` per sentence, and `metrics` `{turn, speech_end_to_transcript_ms}` / `{turn, speech_end_to_first_audio_ms}`.

## The brain (Phase 4)

```
transcript ─► Brain.respond ─► stream_answer(history) ── call 1 (tools) ──► text deltas ─────────────► SentenceChunker ─► Cartesia
                                        └─ tool call ─► yield Searching ─► session: pending text, or a filler line ─┘
                                                      └─► searches (to_thread, concurrent) ─► call 2 ─► text deltas ──┘
```

- `app/services/streaming.py` `stream_answer`: the one Gemini code path. (The old WebSocket route's wrapper, `stream_rag_response`, was removed with that route in Phase 7.)
  - A call that streams neither text nor a tool call is asked once more. Live, about 1 in 8 follow-up answers after a search came back as a bare `stop`.
- `app/voice/brain.py` `Brain`: one per session. It replaces the old route's global `user_histories`.
  - It uses a speak-aloud system prompt: plain sentences, no markdown, 1–3 sentences.
  - History is trimmed to the last 10 user turns, cut only at a user message, so a tool call always stays with its result.
  - What was said is stored as the assistant message, with "…" if the reply was dropped partway.
  - If the LLM fails, or answers with nothing, before any text, it says `NO_ANSWER` ("Sorry, I couldn't come up with an answer just now…") instead of going silent. This covers the free tier's HTTP 429.
  - `reasoning_effort="none"` (thinking off). See progress.md for why the measured gain is uncertain.
- The session speaks a random line from `app/services/fillers.py` on `Searching`, but only if nothing has been said yet. The answer continues in the same Cartesia reply, so there is no gap or second connection. Every sentence goes through `clean_text_for_tts`.
- Cartesia speaks Devanagari Hindi correctly with no language set. A round trip through Sarvam heard it back at 0.98 similarity. Setting `language="hi"` didn't help (0.92).
- New metrics: `speech_end_to_first_text_ms` (LLM's first text) and `speech_end_to_search_ms`.

## Barge-in (Phase 5)

```
reply playing ─► mic ─► barge-in VAD (threshold 0.7) ── voiced_ms ≥ 300 ──► interrupt:
                  └─► carry: last 1 s of mic                     1. position = queued bytes − queued_ms (read BEFORE clearing)
                                                                 2. clear_playout()  ← audio stops here
                                                                 3. cancel the Cartesia reply and the LLM feeder
                                                                 4. player ends on its own (never cancelled inside capture_frame)
                                                                 5. on_heard(sentences fully played + "…") → Brain.heard
                                                                 6. send `interrupted` {heard}
next _listen: carry + frames since ─► normal VAD / pre-roll / STT ─► the interrupting words are the next turn
```

- Barge-in is watched for during the whole reply, from the first LLM token to the last of playout, including the filler and the silent wait for the answer. Talking during the search cancels it.
- `SileroVad.voiced_ms` counts speech-level chunks since the last silent one. 300 ms of voice is needed, so a cough (one short burst) doesn't interrupt. This relies on the browser's echo cancellation; a scripted client has no echo.
- `_Playback` records each TTS segment's text and where its audio ends in the queued byte stream. Heard = segments whose end is at or before `queued bytes − queued_ms`. A segment counts as whole only once a later segment has started or the reply has ended.
- `Brain.heard(text)` replaces the last assistant message with what was heard, or appends it if the model had said nothing yet. Next turn, the model knows where it was cut off.
- Topic `interrupted` → `{heard}`.

**Measured over LiveKit Cloud** (`latency_tests/livekit_barge_in_check.py`, talking over the answer itself, 3 runs):

| | |
|---|---|
| `interrupted` sent | 485–582 ms after the user starts talking |
| bot audio stops at the client | **529–634 ms** after the user starts talking |
| server: barge-in detected → playback cleared | 3–11 ms |

That is above the plan's 300 ms target, by design. 320 ms of voiced speech is required before interrupting, and the rest is the trip through LiveKit. `BARGE_IN_MS` is the knob: 200 ms would stop ~120 ms sooner, at more risk of false interruptions.

## Failures and operations (Phase 6)

Every external call has a time limit, and no failure ends in silence.

| Failure | Detected by | What the user hears | History |
|---|---|---|---|
| STT can't connect, or dies twice in one utterance | `SttError` | "Sorry, I didn't catch that. Could you say it again?" | unchanged |
| LLM: no first chunk in 10 s, an error, or an empty answer before any text | `LlmTimeout` / exception / empty (retried once) | `NO_ANSWER` apology (from the brain) | the apology |
| LLM stalls 10 s, or errors, after some text | `LlmTimeout` / exception | the text so far, then "Sorry, something went wrong while I was answering…" | what was heard + "…" |
| Cartesia connection drops mid-answer | the socket closing (`wait_closed`), right after the audio already received | the received audio, then the apology on a reconnected socket (gap 10 ms–2.5 s live) | what was heard + "…" |
| Cartesia silent while text waits | 5 s chunk timeout | same as above | same |
| Cartesia can't reconnect | `start()` fails | nothing more; the session keeps listening, and the next reply tries again | what was heard |

- The LLM request's HTTP stream is closed whenever its consumer stops: barge-in, timeout or error. `aclosing` runs through every generator layer, so this happens at once, not at garbage collection.
- One JSON line per answered turn, for grepping and aggregating latency (ms from the end of speech):
  `turn_summary {"room", "turn", "speech_end_to_transcript_ms", "speech_end_to_first_text_ms", "speech_end_to_search_ms", "speech_end_to_first_audio_ms", "interrupted", "failed"}`.
  The per-call `LLM call 1/2` and `search` timings are logged next to it.
- `GET /voice/status` → `{sessions, tasks}`: live sessions and asyncio tasks in the process.
- Checks:
  - `latency_tests/livekit_cleanup_check.py [N]`: N users join at once, hear the greeting and leave. Sessions must return to 0, tasks to the starting count, and no participant may remain in LiveKit.
  - `latency_tests/livekit_tts_drop_check.py`: aborts Cartesia's socket mid-answer, live.
  - `scripts/mutation_check.py`: breaks each guarded barge-in and failure behaviour and requires a test to fail.
- Not done: Phase 6 plan item 5, persisting history in Mongo so it survives restarts. History lives only as long as the session; that's a product decision.

## Captions, head-start search, one voice path (Phase 7)

**Live captions.** Each segment Sarvam finishes while the user talks goes to the page on topic `user-caption` `{text}`, with the segments so far joined. The final `user-transcription` replaces it.
- Every caption send is awaited before `user-transcription` goes out, so a late caption can't cover the final text.
- Sarvam connects with `high_vad_sensitivity=true`. Without it, Sarvam ends a segment only on a long pause, so a question spoken in one breath got its single caption *after* the user stopped.
- With it, on the 11.5 s test question: 5 captions while speaking (the first 8.7 s before the end), and the final transcript ready **35–40 ms** after our VAD ends the turn (it was 250–290 ms), because almost everything is already transcribed.

**Head-start search.** `stream_answer(head_start=user_words)` searches the user's own words while Gemini's first call runs.
- If Gemini then calls the tool with a query whose content words are ≥60% in the user's words (`close_enough`), that result is used. The answer then waits **0 ms** for the search, against a median of 686 ms (464–899) without it.
- Other queries are searched as written. A follow-up like "what about his projects?" becomes "Rudraksh projects": the name was never said, so it isn't reused.
- A miss costs nothing extra.
- Live A/B (`latency_tests/head_start_latency.py`, 8 English document questions per side): reused 5/8. The misses were Gemini padding the query with synonyms ("…education university degree").
- Hindi questions never reuse it: Gemini's queries are in English.
- Cost: one embedding call per turn, including turns that don't search.

**One voice path.** The old `/ws/voice/{userId}` route, `voice.html`, the RMS `VAD.py`, the batch `STT.py` and the `stream_rag_response` wrapper are gone. The voice page is `/voice/livekit`. The wrapper's tool-call tests now call `stream_answer` directly. `latency_tests/baseline_ws_latency.py` (the "before" numbers) only runs on a checkout from before Phase 7.

## Backup voice, access, limits and costs (Phase 8)

**Backup voice.** `FallbackSynthesizer` (`app/voice/tts/fallback.py`) speaks with Cartesia when it connects, and otherwise with Sarvam Bulbul v3 (`app/voice/tts/sarvam_stream.py`, the same Sarvam key as STT).
- After a failed reply, the session's reconnect tries the other provider first. A provider that accepts connections but fails every reply is then not picked turn after turn.
- Sarvam answers each flushed sentence with its audio, then one `final` event. That is how audio is matched to its sentence for "what was heard".
- Sarvam has no per-reply cancel, so a cancelled reply drops its socket and the next one reconnects (~285 ms).
- Live: Cartesia refused with HTTP 402, Sarvam took over in ~280–360 ms, and whole sessions were spoken by it.

**Access.**
- `POST /voice/session` needs an `X-Invite-Code` header matching one of `INVITE_CODES` (`name:code` pairs, codes at least 12 characters, compared in constant time).
- With no codes set, the voice API is closed (503).
- 10 wrong codes from one IP in 10 minutes → 429 with `Retry-After`.
- Access is checked before anything that reveals the setup.
- The page asks for the code once and keeps it in the browser.

**Limits** (all in `.env`):

| Setting | Default | What happens at the limit |
|---|---|---|
| one running session per code | — | 429 "already have a voice session" (the room is reserved before connecting, so two simultaneous requests can't both pass) |
| `SESSIONS_PER_DAY_PER_INVITE` | 20 | 429 until midnight UTC |
| `MAX_SESSION_MINUTES` | 10 | the bot says goodbye at the next turn boundary, or while waiting for speech; a turn in progress is never cut |
| `DAILY_SPEND_CAP_USD` | none | new sessions get 429; running ones finish |
| `MAX_SESSIONS` (code) | 5 | 429 |

**Costs.** `app/services/usage.py` counts usage in provider units and prices it with `PRICE_*` from `.env`. Prices are not built in: they change, and a stale built-in price would make the cap wrong. An unset price counts as 0, with a warning at startup. What is counted:
- STT seconds sent, including resends after a reconnect.
- TTS characters, per provider.
- LLM tokens: Gemini's running total from its last chunk (`stream_options.include_usage`). A call stopped before its first chunk is estimated at 4 characters a token.
- Embedding tokens: estimated at 4 characters a token.
- LiveKit participant-minutes: 2 × the session length.

Usage is written to SQLite (`USAGE_DB_PATH`, default `./usage.db`) once per turn and at session end. It appears in `turn_summary` as `usage`. `scripts/usage_report.py` prints totals per day and invitee, and today's totals by kind.

Live, one session with illustrative prices: 10.9 s STT, 126 Sarvam characters, 36 embedding tokens, 235 LLM input tokens, 1.06 LiveKit participant-minutes. After a restart with a lower cap, new sessions got 429.

## Running the checks

```
uv run pytest                                                   # all unit/contract tests (no network)
uv run python latency_tests/stt_stream_latency.py [wav] [frame_ms] [model]
uv run python latency_tests/tts_stream_latency.py [out.wav]
uv run python latency_tests/brain_latency.py [runs] [efforts]           # Gemini + search, no audio (mind the 15/min quota)
uv run uvicorn app.main:app --port 8000 && VOICE_INVITE_CODE=… uv run python latency_tests/livekit_turn_check.py [wav] [turns] [expect]
uv run python latency_tests/livekit_barge_in_check.py [question.wav] [interruption.wav]   # server running
uv run python latency_tests/livekit_cleanup_check.py [N]                                    # server running
uv run python latency_tests/livekit_tts_drop_check.py                                       # runs its own session
uv run python scripts/mutation_check.py                                                     # every line must be CAUGHT
uv run python latency_tests/head_start_latency.py [runs]                                    # Gemini only, no audio
uv run python scripts/usage_report.py [days]                                                # usage and cost
uv run uvicorn app.main:app --port 8000 && uv run python latency_tests/baseline_ws_latency.py [wav] [runs]
```
The latency scripts call the real Sarvam/Cartesia/Gemini APIs with the keys in `.env`.
