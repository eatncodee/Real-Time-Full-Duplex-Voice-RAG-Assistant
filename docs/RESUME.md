# Resume guide: Real-Time Voice RAG Assistant

Everything worth claiming about this project, the numbers behind each claim, and the stories to tell in an interview. Every number comes from a live run or a test recorded in `docs/progress.md` (the section is named next to it). Re-check this page after any new measurement.

**Resume header line:**
**Real-Time Voice RAG Assistant** | Python, FastAPI, asyncio, LiveKit (WebRTC), Silero VAD (ONNX), Sarvam STT/TTS, Gemini 2.5 Flash, Cartesia Sonic-3, ChromaDB, SQLite, pytest

---

## 1. What it is, in one paragraph

A real-time voice assistant you can talk to about your own documents, in Hindi, English or a mix of the two. Your browser streams audio to the server over LiveKit (WebRTC). Silero VAD finds when you speak and when you stop, and Sarvam transcribes **while you are still talking**, with live captions on the page. Gemini 2.5 Flash decides whether the question needs your documents and calls a search tool over ChromaDB if it does. Its answer is cut into sentences **as it is written**, and each sentence is spoken by Cartesia's streaming TTS **as soon as it exists**. You can talk over the bot at any time: it stops within about half a second, throws away what you didn't hear, and answers your interruption instead. If the voice provider fails, a backup voice takes over. Access is invite-only, with per-person limits, a session time cap and a daily spending cap, and every turn's cost is recorded.

## 2. Why it is a strong project

- **Every stage streams.** No stage waits for the previous one to finish: mic → STT during speech, LLM tokens → sentences, sentences → one ongoing TTS reply, audio chunks → playback.
- **Real full-duplex behaviour.** It listens while it talks, and interruption is handled properly: audio already queued is cleared, the LLM and TTS streams are cancelled, and chat history keeps only what the user actually heard.
- **Measured, not claimed.** There's a baseline before any change, a latency benchmark per stage, live end-to-end checks over real LiveKit Cloud rooms, and a JSON latency line for every turn.
- **Built for failure.** Every external call has a deadline. Dropped sockets reconnect. Failures are spoken ("Sorry, I didn't catch that") instead of going silent. The TTS fails over to a second provider, which saved a real outage.
- **Safe to expose.** Invite codes, brute-force lockout, per-user concurrency and daily limits, a session time cap and a USD spending cap, backed by per-turn cost metering.
- **Tested like production code.**
  - 197 async tests run against local fake WebSocket servers that behave like the real providers.
  - A mutation check breaks 16 critical behaviours on purpose and requires a test to fail for each.
  - A network guard makes sure no test ever reaches a real service.
  - 7 independent review rounds found real bugs; every one was fixed with a regression test that fails on the old code.
- **Honest engineering.** Claims that didn't hold up were withdrawn: the "thinking off" speedup was lost in free-tier jitter; Flash-Lite was faster but skipped searches, so it was rejected. Known limits are written down.

## 3. Headline numbers

| What | Before → after | Source (`docs/progress.md`) |
|---|---|---|
| Time from the user's last word to hearing a response, document question | **5.3 s → 3.2 s** | Phase 0 baseline (median of 5); Phase 4 final live run (client-side) |
| Same, a question that needs no search | 5.3 s → **2.6 s** | Phase 4 final live run |
| Final transcript ready after the turn ends | **~550 ms → 35–40 ms** (−93%) | Phase 0 (batch STT); Phase 7 live |
| Live captions while speaking | none → a caption every ~1–2 s; first one 8.7 s before the user finished | Phase 7 live |
| Bot stops after the user talks over it | **529–801 ms** across 5 live runs (server clears audio in 3–11 ms) | Phase 5 live |
| Short bursts (coughs, < 300 ms) that interrupt the bot | 0 | Phase 5 tests |
| Retrieval wait on a document question, head-start search | median **686 ms → 0 ms**, reused on 5 of 8 questions | Phase 7 A/B |
| TTS first audio after text goes in | ~120–160 ms (Cartesia), ~340 ms (Sarvam) | Phase 1, Phase 8 probes |
| TTS cancel latency | stream stopped **1–2 ms** after `cancel()` | Phase 1 live |
| Failover to the backup voice in a real outage (Cartesia HTTP 402) | **~280–360 ms**, whole sessions spoken by Sarvam | Phase 8 live |
| Silence between a dropped TTS socket and the spoken apology | 11 s of dead air → **10 ms** (best), 670 ms typical | Phase 6 live |
| Hung LLM call | up to 600 s of silence → **10 s** deadline, then a spoken apology | Phase 6 |
| Silero VAD inference | 0.18–0.19 ms per 32 ms frame (no worker thread needed) | Phase 3 |
| Hindi TTS quality (Sarvam round-trip similarity) | **0.98** with no language set (0.92 with `hi`) | Phase 4 |
| Concurrent sessions cleaned up after users leave | 5 of 5, no leaked tasks or participants | Phase 6 live |
| Tests | **197**, plus 16/16 mutations caught | `uv run pytest`, `scripts/mutation_check.py` |
| Test suite time after the network guard | 66 s → 37 s | Phase 8 |

**Where the time goes now** (document question, warm DNS, Phase 4):

| Stage | Time |
|---|---|
| VAD end of turn | 700 ms of silence (a design choice) |
| Transcript | 35–40 ms after the turn ends |
| Gemini decides to search | 1.0–1.9 s |
| Search | 0.45–0.9 s, or 0 when the head start is reused (Chroma itself: 2–8 ms) |
| Gemini answer, first text | 0.45–1.5 s |
| TTS first audio | ~0.12–0.15 s |

Everything except Gemini is now small. Gemini's free tier swings 0.9–8.7 s per call, which is why the end-to-end number varies between runs.

---

## Short versions (140–180 characters each, ready to paste)

**AI resume**
- Built a real-time full-duplex voice RAG assistant on LiveKit WebRTC (Silero VAD, Sarvam STT, Gemini tool-calling RAG, Cartesia TTS), cutting first response from 5.3s to 3.2s
- Cut end-of-turn transcript latency 93% (550ms to 35ms) with live captions by replacing batch STT with streaming Sarvam STT, Silero VAD and a race-free flush protocol
- Built barge-in that stops speech 0.53-0.8s after a user interrupts, cancelling LLM/TTS streams and keeping only heard sentences in history, via a playback-time VAD
- Removed the retrieval wait on 5 of 8 document questions (686ms to 0ms, live A/B) by running a speculative vector search in parallel with Gemini's tool-call decision

**SDE resume**
- Survived a live TTS outage (HTTP 402) with ~300ms failover to a backup voice, plus call deadlines, socket reconnects and spoken errors, cutting dead air from 11s to 10ms
- Secured a pay-per-use voice API with invite-code auth, per-IP lockout, race-proof session limits and a daily USD cap, metering per-turn cost of 5 paid APIs in SQLite
- Verified a concurrent asyncio pipeline with 197 tests on fake WebSocket providers and a mutation check (16/16 caught), adding a regression test for every review bug

The long versions below carry the full XYZ and STAR breakdown.

## 4. AI Engineer resume (4 bullets)

Each bullet follows XYZ: **accomplished X, as measured by Y, by doing Z**. The STAR version sits under each one, for the interview.

**1.** Built a real-time, full-duplex voice RAG assistant that answers spoken Hindi, English and Hinglish questions about uploaded documents. Every stage streams over LiveKit WebRTC (Silero VAD → Sarvam streaming STT → Gemini 2.5 Flash tool-calling RAG over ChromaDB → sentence-level Cartesia TTS), cutting the time until the user hears a response from **5.3 s to 3.2 s**.
> **XYZ:** X = a voice assistant over your documents that responds fast · Y = 5.3 s → 3.2 s to first spoken response · Z = streaming every stage over WebRTC
> **STAR:** S = the old assistant waited for each stage to finish (batch STT, full LLM answer, then TTS) and took 5.3 s to say anything · T = make it conversational · A = rebuilt it as a streaming pipeline on LiveKit, with sentence-level LLM→TTS handoff · R = first spoken response in 3.2 s, and the remaining wait is almost all the LLM

**2.** Cut the wait for the final transcript after the user stops talking by **93% (~550 ms → 35–40 ms)**, with live captions while they speak. Batch STT was replaced with streaming Sarvam STT on a pre-warmed socket, Silero VAD (ONNX) end-of-turn detection, and a race-free flush protocol that stopped the last words of a turn from being lost.
> **XYZ:** X = instant transcripts · Y = 550 ms → 35–40 ms · Z = streaming STT + VAD + a fixed flush protocol
> **STAR:** S = speech was transcribed only after the user finished, adding ~550 ms that grew with utterance length · T = have the transcript ready the moment the turn ends · A = streamed audio to STT during speech, pre-opened the next turn's socket, and fixed two races that dropped the last words · R = transcript in 35–40 ms, with captions every 1–2 s

**3.** Made the assistant interruptible: it stops speaking **0.53–0.80 s** after the user talks over it (5 live WebRTC runs) while ignoring coughs and its own echo. A second VAD runs during playback, clears queued audio, cancels the in-flight LLM and TTS streams, and keeps in chat history only the sentences the user actually heard.
> **XYZ:** X = natural interruptions · Y = stops in 0.53–0.80 s, 0 false stops from short bursts · Z = playback-time VAD + stream cancellation + heard-text history
> **STAR:** S = the bot talked over the user until it finished, and its memory assumed the user had heard everything · T = let users interrupt like in a real conversation · A = a stricter VAD during playback (300 ms of real speech), cancel everything, track playback per sentence · R = stops within about half a second, and the next answer only builds on what was heard

**4.** Removed the retrieval wait on **5 of 8** document questions (median **686 ms → 0 ms** in a live A/B). A speculative vector search starts on the user's own words in parallel with Gemini's tool-call decision and is reused only when Gemini's query matches (Devanagari-aware matching); a spoken filler covers any remaining search time.
> **XYZ:** X = faster document answers · Y = search wait 686 ms → 0 ms on 5/8 questions · Z = speculative retrieval in parallel with the LLM
> **STAR:** S = every document question waited for the LLM to ask for a search, then for the search · T = hide that wait · A = search the user's words at once, reuse only on a real match, Hindi-aware tokenizer after a review caught false reuse · R = no search wait on most questions, and no cost when it misses (511 ms median, the same as before)

## 5. SDE resume (3 bullets)

**1.** Kept conversations alive through a real provider outage (the primary TTS returned HTTP 402 mid-testing), switching to a backup voice in **~300 ms**. Provider-agnostic streaming interfaces with automatic failover, deadlines on every external call, reconnect-and-replay for dropped sockets, and spoken apologies instead of dead air (silence after a dropped socket: **11 s → 10 ms**).
> **XYZ:** X = no dead sessions on failure · Y = failover in ~300 ms; 11 s → 10 ms of silence · Z = typed provider interfaces + failover + deadlines + reconnects
> **STAR:** S = a TTS outage or hung LLM call left the user in silence for up to 10 minutes · T = make every failure recoverable or audible · A = deadlines, reconnects, spoken failures, and a Sarvam fallback behind the same interface · R = a real Cartesia outage was survived live, with whole sessions spoken by the backup

**2.** Made a pay-per-use voice API safe to expose publicly by metering every turn's usage across **5 paid services** (STT, LLM, embeddings, TTS, WebRTC) into SQLite and enforcing a daily USD spending cap, plus invite-code auth (constant-time), per-IP brute-force lockout, race-proof one-session-per-user, daily quotas and session time caps.
> **XYZ:** X = bounded cost and abuse · Y = 5 services metered per turn; cap enforced across restarts · Z = auth + rate limits + cost metering
> **STAR:** S = anyone reaching the endpoint could spend every provider's credit · T = lock it down before a public demo · A = invite codes, limits, a reservation taken before the first `await` so simultaneous requests can't both pass, and per-turn cost accounting · R = verified live (401 without a code, 429 for a second session and after the cap), with every turn's cost in the log and the database

**3.** Proved a concurrent asyncio pipeline correct with **197 tests** against local fake WebSocket providers and a mutation check that breaks **16** critical behaviours on purpose (all caught). Every bug from 7 independent review rounds (races, socket and task leaks, lost audio, unbounded waits) was fixed with a regression test that fails on the old code.
> **XYZ:** X = trustworthy concurrent code · Y = 197 tests, 16/16 mutations caught · Z = fake providers + mutation testing + review-driven regression tests
> **STAR:** S = streaming, cancellation and reconnects create timing bugs that ordinary tests miss · T = prove the guards actually work · A = fake servers that behave like the real APIs, mutation testing, a network guard, and a test for every review finding · R = 16/16 deliberate breaks caught, and the race and leak bugs can't quietly come back

---

## 6. Every feature

### Voice pipeline
- **LiveKit (WebRTC) transport, hand-rolled on the LiveKit rtc SDK** (not livekit-agents), so every stage is under our control. The server mints room tokens; the bot joins as a participant.
- **Text streams for UI events** on separate topics: state (`hearing → processing → speaking → listening`), captions, transcript, metrics.
- **Silero VAD v5 (ONNX)**, fed with the 64-sample context it expects. That finding fixed choppy speech detection that Trovex's VAD had. It runs in 0.18 ms per frame, with 700 ms end-of-turn silence and a 300 ms pre-roll so the first syllable isn't lost.
- **Sarvam streaming STT (`saaras:v3`)**:
  - audio sent while the user speaks
  - `high_vad_sensitivity` for live captions
  - the next turn's socket opened ahead of time (idle sockets checked to still work after 200 s)
  - reconnect-and-resend of the buffered audio if the socket drops mid-turn
- **Sentence chunker** for LLM→TTS:
  - The first chunk may end at a comma once it has 4 words, to get audio out sooner.
  - Later chunks are whole sentences, so they sound better.
  - A forced split at 25 words.
  - Handles abbreviations, initials (`U.S.`), numbers (`3.14`, `1,000`, `10:30`), markdown, quotes and the Hindi danda `।`.
  - Fuzzed with 2,000 random splits: no text lost or duplicated.
- **Cartesia Sonic-3 streaming TTS**, with one context per reply, so intonation carries across sentences (Trovex used a new context per sentence). Raw 24 kHz PCM, per-sentence segment ids, and a 1–2 ms cancel.
- **Backup TTS: Sarvam Bulbul v3** over its streaming WebSocket protocol:
  - Audio is matched to sentences through one `final` event per flush.
  - A keep-alive ping.
  - A cancelled reply drops its socket, so no stale audio leaks into the next one.
- **`FallbackSynthesizer`**: providers are tried in order, and after a failed reply the other provider is tried first, so a provider that connects but fails every reply isn't picked turn after turn.

### Conversation behaviour
- **Barge-in (full duplex):**
  - A stricter second VAD listens during playback: it needs 300 ms of voice, so coughs and echo don't trigger it.
  - On a real interruption, queued audio is cleared twice (before and after cancelling), and the stream is checked right before each `play()`.
  - The LLM and TTS streams are cancelled.
  - The interrupting words are carried into the next turn's transcript.
- **Heard-text history:** playback is tracked per sentence, and only fully heard sentences go into history, so follow-ups build on what the user really heard.
- **Spoken filler** ("Sure, let me check that for you") while a search runs.
- **Head-start (speculative) retrieval:** the user's own words are searched in parallel with Gemini's tool decision and reused when the queries are close. Matching is Devanagari-aware, with Hindi stopwords.
- **Live captions**, then the final transcript, on the page.
- **Greeting and goodbye:** a greeting on join; at the session time limit, a goodbye at a turn boundary or while waiting (a turn in progress gets at most 60 s more, so noise can't hold a session open).
- **Hindi and English:** code-mixed input; Hindi answers spoken correctly with no language setting (0.98 round-trip similarity).

### RAG brain
- **Gemini 2.5 Flash** through the OpenAI-compatible API, with a `search_documents` tool over ChromaDB and Gemini embeddings.
- **Fixed a silent retrieval bug in the original project:** Gemini streams `finish_reason="stop"` on tool calls, so the old code dropped every tool call, and document questions were never answered from documents.
- **Parallel tool calls:** Gemini sends `index=None`, so calls are rebuilt by name. All searches run concurrently, with one assistant message and one tool message per call.
- **Empty-answer retry:** a Gemini call that streams nothing is retried once. Live, this recovered 1 of 8 follow-ups.
- **Per-session history** with a turn limit.
- **Model choice backed by measurement:** Flash-Lite was rejected because it skipped searches on 2 of 3 document questions.

### Reliability
- **Deadlines:**
  - LLM: 10 s for the first chunk (one deadline across the request and the first chunk), and 10 s between chunks
  - STT finalize: bounded
  - TTS: a per-chunk timeout, armed only while text is waiting
- **Spoken failures:** STT fails → "didn't catch that"; LLM or TTS fails → an apology after reconnecting TTS. A failed apology isn't retried.
- **Dropped TTS socket:** the reply watches the socket closing, plays the audio already received, and fails at once (11 s → 10 ms of silence before the apology).
- **Resource hygiene:**
  - `aclosing` through every generator layer, so an interrupted turn closes Gemini's HTTP stream at once instead of at garbage collection
  - sockets dropped on every abnormal exit
  - background tasks cancelled and gathered
- **Session cleanup:** 5 concurrent sessions torn down with no leaked tasks or LiveKit participants.
- **A global session limit**, and a start failure that always releases its reservation.

### Access, limits and cost
- **Invite codes:**
  - named `name:code` pairs of at least 12 characters, compared in constant time (`hmac.compare_digest`)
  - closed (503) when none are configured
  - access checked before anything that reveals the setup
- **Brute-force protection:** 10 wrong codes per IP per 10 minutes → 429 with `Retry-After`. Forgiven IPs are pruned, so memory can't grow without bound.
- **One running session per code.** The room is reserved before the first `await`, so two simultaneous requests can't both pass. Tested with concurrent requests.
- **Limits:** sessions per day per code, maximum session minutes, and a daily USD spending cap that blocks new sessions but lets running ones finish.
- **Cost metering per turn:**
  - STT seconds, including resends
  - TTS characters per provider
  - LLM input and output tokens, from Gemini's running usage total via `stream_options.include_usage`
  - embedding tokens
  - LiveKit participant-minutes
- **Prices and storage:** prices come from `.env`, with warnings at startup for unpriced kinds. Usage goes to SQLite once per turn and appears in the `turn_summary` log. `scripts/usage_report.py` prints totals per day, invitee and kind.
- **Fail fast:** bad invite codes and a zero session limit are refused at startup.

### Observability and measurement
- **A `turn_summary` JSON line per turn:** transcript latency, first-text and first-audio latency, failure type, usage and cost.
- **Per-call LLM timing logs:** call 1, search, call 2 first chunk.
- **Latency benchmarks:** one per stage (STT, TTS, brain, head-start A/B) and a baseline WebSocket benchmark.
- **Live end-to-end checks against LiveKit Cloud:**
  - the turn check (states, transcript and reply audio for every turn)
  - the barge-in check
  - the TTS-drop check
  - the cleanup check

### Testing and engineering process
- **197 tests**, with pytest-asyncio and local fake WebSocket servers scripted like the real Sarvam and Cartesia APIs. They cover normal replies, silence, errors, dropped connections, binary frames and late answers.
- **A fake LiveKit bot** that models real playout: it blocks at 2 s queued and drops queued audio on clear.
- **Mutation check** (`scripts/mutation_check.py`): it breaks 16 behaviours (both clears, the stop check, segment completeness, carry trimming, spoken failures and more) and requires a failing test for each. 4 more TTS mutations were caught in Phase 8.
- **Network guard** (`tests/conftest.py`): any test that resolves a non-local host fails, even if the code swallowed the error. This found tests silently calling Gemini, and cut the suite from 66 s to 37 s.
- **7 independent review rounds** (a fresh reviewer agent plus `/code-review`). Real bugs found and fixed with tests:
  - lost words at end of turn
  - a TTS reply that hung forever
  - a leaked Gemini stream
  - duplicated history on failure
  - caption-task leaks
  - Hindi false matches in the head start
  - a code locked out after a start failure
  - dead idle sockets
  - noise holding a session open
- **Lessons become checks:** each correction is recorded in `AGENTS.md`/`CLAUDE.md` (kept identical by a test) with the check that enforces it.
- **Phased delivery with docs:** a plan, a design doc and a progress log with every measurement and every withdrawn claim.

---

## 7. More bullets (swap in as needed)

- Diagnosed and fixed a silent RAG failure in which document questions were never answered from documents: Gemini streams `finish_reason="stop"` on tool calls, and the client dropped them. Also added parallel tool-call support.
- Replaced up to 600 s of silence on a hung LLM call with a 10 s deadline and a spoken apology, and closed a leaked HTTP stream on every interrupted turn by threading `aclosing` through each async generator layer.
- Reduced the silence after a TTS connection drop from 11 s to 10 ms by watching socket closure, playing the audio already received, and failing the reply at once into a spoken apology.
- Designed per-turn cost accounting across STT, LLM, embeddings, TTS and WebRTC, using Gemini's streamed running usage totals, with zero measured latency overhead.
- Ported and improved a production voice stack's design (Trovex): one TTS context per reply for natural intonation, Silero context frames for stable VAD, and a first-chunk clause break for faster first audio.
- Built an automated WebRTC end-to-end harness: a scripted user joins a real LiveKit room, speaks a WAV, and checks every turn's states, transcript and reply audio, plus barge-in, TTS-drop and cleanup checks.
- Fuzzed a streaming sentence splitter with 2,000 random token splits (no lost or duplicated text), handling abbreviations, decimals, times, markdown and Hindi punctuation.

## 8. Interview stories (have these ready)

1. **"Why does barge-in take ~550 ms and not < 300 ms?"** It needs 320 ms of real voice to ignore coughs and the bot's own echo, plus the trip through LiveKit. The server clears audio within 3–11 ms of detection, and `BARGE_IN_MS` is the trade-off knob.
2. **The order of an interruption.** Stop the audio first, then cancel the LLM and TTS, then record the heard text. Recording first once left two assistant messages in history; a review caught it, and a test now uses the real `Brain` to guard the order.
3. **The two STT races.** A late segment for earlier speech ended the flush wait early and lost the last words. Silent frames made `finalize()` wait 1.5 s for an answer Sarvam never sends. Fixed by counting `START_SPEECH` against `data`.
4. **Generation runs ahead of playback.** Cartesia sent 2.9 s of audio within 300 ms, so cancelling TTS isn't enough: the audio already queued on the track must be cleared too.
5. **Speculative retrieval without wrong answers.** Results are reused only when Gemini's query is close to the user's words. A review found that Hindi words were tokenised into single letters, making unrelated questions look "close". It was fixed with a Devanagari-aware tokenizer.
6. **Surviving a real outage.** Cartesia's credits ran out mid-testing (HTTP 402). The failure handling apologised as designed, and the backup voice now takes over in about 300 ms.
7. **A race in rate limiting.** A per-user limit checked before an `await` and recorded after it can be passed by two simultaneous requests. The fix reserves first and releases on failure, and a concurrent-request test proves it.
8. **Negative results kept.** "Thinking off" looked 2× faster, then disappeared in free-tier jitter, so the claim was withdrawn. Flash-Lite was faster but skipped searches, so it was rejected.
9. **Why the hand-rolled LiveKit rtc SDK rather than livekit-agents.** It gives full control of cancellation, playout clearing and per-sentence heard tracking, which the barge-in history depends on.

## 9. Before you use these (honesty notes)

- **What "full-duplex" means here:** the bot listens while it speaks and stops when you talk over it (barge-in). Say that if asked.
- **The headline latency:** 5.3 s is the median of 5 runs on the old route. 3.2 s (document question, when the filler is heard) and 2.6 s (no search) are from the final Phase 4 live run, measured at the client from the last word. Gemini's free tier swings 0.9–8.7 s per call, so other runs were slower. Everything the pipeline itself controls is small.
- **A correction:** an earlier draft said "5.3 s → ~2.1 s". 2.1 s was a server-side number (filler audio 2093 ms after end of speech), so it isn't comparable with the client-measured 5.3 s. Use 3.2 s.
- **Small samples:** barge-in is 5 live runs, and the head-start A/B is 8 questions per side.
- **Reviews:** the independent reviews were done by AI review agents. Say "independent code review rounds".
- **Not deployed publicly yet.** Say "production-grade", not "in production". The access controls exist so it can be deployed.
- **No answer-quality benchmark yet.** Claim speed, robustness and engineering, not answer accuracy.
