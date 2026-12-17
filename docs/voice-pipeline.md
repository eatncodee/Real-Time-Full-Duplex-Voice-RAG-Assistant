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
- `latency_tests/livekit_echo_check.py` is the end-to-end check for this layer. A scripted user joins through the API, waits for the greeting, plays a WAV as its mic, and records the bot. It passes when the greeting is longer than 1 s and the echo's envelope correlation peak stands out from every other alignment with similar loudness.
- Phase 2 runs `app/voice/echo_session.py`: the bot speaks a greeting through Cartesia, then plays your mic back 1 s late. It proves both audio directions; Phase 3 replaces it.

## VAD, session, barge-in *(planned)*

Phases 2–5: `livekit_bot.py` (room, tracks, text topics), `vad/silero.py`, `state.py`, `session.py`, `playout.py`. The client↔server topics and states are in the plan (§3).

## Running the checks

```
uv run pytest                                                   # all unit/contract tests (no network)
uv run python latency_tests/stt_stream_latency.py [wav] [frame_ms] [model]
uv run python latency_tests/tts_stream_latency.py [out.wav]
uv run uvicorn app.main:app --port 8000 && uv run python latency_tests/baseline_ws_latency.py [wav] [runs]
```
The latency scripts call the real Sarvam/Cartesia/Gemini APIs with the keys in `.env`.
