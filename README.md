# 🎙️ Real-Time Voice Assistant with RAG

### Talk to your documents. Interrupt any time. Every stage streams.
#### FastAPI · LiveKit · Silero VAD · Sarvam streaming STT · Gemini 2.5 Flash · Cartesia Sonic-3 · ChromaDB

You speak in the browser. Your audio reaches the server over LiveKit (WebRTC) and is transcribed **while you talk**. Gemini decides whether to search your uploaded documents, and its answer is spoken **sentence by sentence as it is written**. Talk over the bot and it stops within about half a second, keeping in its history only what you actually heard.

---

## 🎥 Demo

> Recorded with the earlier WebSocket version; the pipeline below replaced it.

![Project Demo](app/demo/GIF_demo.gif)

<video src="https://github.com/user-attachments/assets/3807d2d7-48f9-44b1-bc6a-f7366b1ec7a0" width="100%" controls>
</video>

---

## ✨ What it does

- **Streaming end to end.** No stage waits for the whole of the previous one:
  - The mic streams to STT during speech.
  - The LLM's text is cut into sentences as it arrives.
  - Each sentence goes into one ongoing TTS reply.
  - Audio is played as soon as each chunk is synthesised.
- **Barge-in.** A second, stricter VAD listens while the bot speaks. 300 ms of real speech stops the bot, which also cancels TTS and the LLM; coughs and the bot's own echo don't. Your interrupting words become the next question.
- **Document answers (RAG).** Gemini calls a `search_documents` tool only when the question needs your documents.
  - A short filler line ("let me check that") covers the search.
  - Your own words are searched while Gemini decides, so the result is often ready before it asks.
- **Live captions.** Your words appear on the page every second or two while you're still speaking.
- **Hindi and English.** Sarvam handles Hindi, English and code-mixed speech. Cartesia speaks Hindi answers without any language setting.
- **Backup voice.** If Cartesia is down or out of credit, Sarvam Bulbul takes over, with the same key as speech-to-text.
- **Invite-only, with limits and a spending cap.** Each person gets an invite code. There's one session at a time per code, a daily session limit, a maximum session length, and a daily spending cap. Every turn's usage and cost is recorded.
- **No silent failures:**
  - Every external call has a time limit.
  - STT failing → "Sorry, I didn't catch that".
  - LLM or TTS failing → an apology, after reconnecting TTS if it dropped.
- **Measured and tested:**
  - A JSON latency line for every turn.
  - Live check scripts against real services.
  - A mutation check that breaks each guarded behaviour on purpose and requires a test to fail.

---

## 🏗️ How it works

```mermaid
flowchart LR
  mic[Browser mic] -->|LiveKit audio track| bot[LiveKitBot]
  bot -->|16 kHz frames| vad[Silero VAD]
  vad -->|speech + 300 ms pre-roll| stt[Sarvam streaming STT<br/>saaras:v3]
  stt -->|captions, transcript| brain[Brain<br/>Gemini 2.5 Flash + tool call]
  brain -. head-start search .-> chroma[(ChromaDB)]
  brain -->|text deltas| chunk[Sentence chunker]
  chunk -->|sentences| tts[Cartesia Sonic-3<br/>one context per reply]
  tts -->|24 kHz PCM| bot
  bot -->|LiveKit audio track| spk[Browser speaker]
  vad -. barge-in .-> bot
```

**One turn:**
1. **Listening.**
   - Silero VAD runs on every 32 ms of mic audio.
   - When speech starts, the last 300 ms before it and everything after are streamed to Sarvam over a WebSocket that was opened in advance.
   - 700 ms of silence ends the turn.
   - Sarvam has already transcribed most of the speech, so the final transcript comes back about 40 ms later.
2. **Thinking.**
   - The `Brain` keeps this conversation's history and sends it to Gemini with the `search_documents` tool.
   - Meanwhile your words are searched in ChromaDB.
   - If Gemini asks for a search whose query mostly repeats your words, that result is used straight away. Otherwise Gemini's query is searched as written.
3. **Speaking.**
   - Gemini's text is split into sentences (never inside numbers or markdown), cleaned for speech, and pushed into a single Cartesia reply.
   - Each audio chunk goes onto the bot's LiveKit track.
   - The page receives state, transcript, caption and metrics messages on LiveKit text streams.
4. **Interrupted?**
   1. Read how much of the reply has played.
   2. Clear the playout queue.
   3. Cancel Cartesia and Gemini.
   4. Save only the fully heard sentences to history.
   5. Hand your speech to the next turn.

The media layer (`app/voice/livekit_bot.py`) knows rooms and audio, nothing about RAG. The turn logic (`app/voice/session.py`) knows turns, nothing about WebRTC.

The detailed design is in [docs/voice-pipeline.md](docs/voice-pipeline.md), and the measurements and review history in [docs/progress.md](docs/progress.md).

---

## ⚡ Latency

Measured live over LiveKit Cloud, from the user's last word. "Before" is the old WebSocket version (RMS VAD, batch STT, sequential search) on the same document question.

| | Before | Now |
|---|---|---|
| Turn end detected | 1028 ms | ~700 ms (the silence window) |
| Transcript ready after the turn ends | ~550 ms | **35–40 ms** |
| Something audible on a document question | 5.3 s (median, first answer audio) | the filler from ~2.1 s (server clock) |
| Search wait before the answer | 0.45–0.9 s | **0 ms** when the head start is reused |
| Answer audio, no search needed | — | 1.6 s server / 2.6 s heard |
| Bot stops after you talk over it | — | 0.53–0.80 s |

Everything except the LLM is now small. On a free-tier Gemini key, one LLM call takes anywhere from 0.7 to 8 s, and that dominates the end-to-end time.

---

## 🛠️ Tech stack

| Layer | Technology |
|---|---|
| Backend | FastAPI, Python 3.14, asyncio, [uv](https://docs.astral.sh/uv/) |
| Transport | LiveKit Cloud: `livekit` rtc SDK on the server (hand-rolled, no livekit-agents), `livekit-client` in the browser |
| Voice activity | Silero VAD v5 (ONNX, onnxruntime) |
| Speech-to-text | Sarvam AI streaming WebSocket, `saaras:v3` |
| LLM | Gemini 2.5 Flash through its OpenAI-compatible API, streamed, with tool calling |
| Embeddings | `gemini-embedding-001` |
| Vector DB | ChromaDB (local, persistent) |
| Text-to-speech | Cartesia `sonic-3` WebSocket, `pcm_s16le` at 24 kHz; Sarvam `bulbul:v3` as the backup voice |
| Usage and limits | SQLite (`usage.db`) |

---

## 🚀 Running it

1. **Install:**
   ```bash
   uv sync
   ```
2. **Configure:** copy `.env.example` to `.env` and fill in:
   - `key`: your Gemini API key (chat and embeddings)
   - `Sarvam_key`
   - `Cartesia_key`
   - `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`: from a LiveKit Cloud project (the free tier is enough)
   - `INVITE_CODES`: `name:code` pairs, one per person. The voice page is closed without them.
   - Optionally the limits, `DAILY_SPEND_CAP_USD`, and the `PRICE_*` values from each provider's pricing page. Unset prices count as 0.
3. **Start:**
   ```bash
   uv run uvicorn app.main:app --port 8000
   ```
4. **Add documents:** upload PDF or DOCX files with `POST /documents/upload-file`. The API docs are at `http://localhost:8000/docs`.
5. **Talk:** open `http://localhost:8000/voice/livekit`, press **Start**, enter your invite code, and allow the microphone.
6. **See what it cost:** `uv run python scripts/usage_report.py`

**API**

| Route | Purpose |
|---|---|
| `GET /voice/livekit` | The voice page |
| `POST /voice/session` | Needs an `X-Invite-Code` header. Creates a LiveKit room, starts the bot in it, returns `{url, token, room}` |
| `GET /voice/status` | Live voice sessions and asyncio tasks (to check that ended sessions leave nothing behind) |
| `/documents/*` | Upload, list and delete documents |
| `/chat/*` | Text chat over the same RAG |

---

## ✅ Tests and checks

```bash
uv run pytest                                  # unit and integration tests, with fakes for every service
uv run python scripts/mutation_check.py        # breaks each guarded behaviour; every line must say CAUGHT
```

Tests never reach the network: `tests/conftest.py` fails any test that tries.

Live checks against the real services. They use API credit, most need the server running, and they read the invite code from `VOICE_INVITE_CODE` (the cleanup check takes one code per user from `VOICE_INVITE_CODES`):

```bash
uv run python latency_tests/livekit_turn_check.py latency_tests/golden_test.wav 2   # full spoken turns
uv run python latency_tests/livekit_barge_in_check.py                              # talk over the answer
uv run python latency_tests/livekit_tts_drop_check.py                              # cut Cartesia mid-answer
uv run python latency_tests/livekit_cleanup_check.py 5                             # 5 sessions, nothing left behind
uv run python latency_tests/head_start_latency.py                                  # head-start search A/B (Gemini only)
```

Each answered turn logs one line such as:

```
turn_summary {"room": "voice-…", "turn": 1, "speech_end_to_transcript_ms": 40, "speech_end_to_search_ms": 1501, "speech_end_to_first_audio_ms": 1628, …}
```

---

## 📁 Project structure

```
app/
├── main.py                    # FastAPI app; warms ChromaDB and the VAD model at startup
├── config.py                  # settings from .env
├── database.py                # ChromaDB collection
├── frontend/
│   ├── livekit.html           # the voice page
│   └── chat.html              # text chat page
├── routes/
│   ├── livekit_voice.py       # /voice: session, status, page
│   ├── documents.py           # /documents: upload and manage
│   └── chat.py                # /chat
├── services/
│   ├── streaming.py           # stream_answer: Gemini streaming, tool calls, head-start search, time limits
│   ├── rag.py                 # search tool definition and search_documents
│   ├── embedding.py           # Gemini embeddings
│   ├── file_process.py        # PDF/DOCX text extraction and chunking
│   ├── fillers.py             # lines spoken while searching
│   └── usage.py               # usage, prices, SQLite store, spending
└── voice/
    ├── livekit_bot.py         # media layer: room, mic in, audio out, text-stream topics
    ├── session.py             # turn loop: listen, answer, speak, barge-in, spoken failures
    ├── brain.py               # per-session history around stream_answer
    ├── vad/silero.py          # Silero VAD (ONNX)
    ├── stt/sarvam_stream.py   # Sarvam streaming STT
    ├── tts/                   # Cartesia streaming TTS, Sarvam backup voice, the fallback between them
    ├── access.py              # invite codes, wrong-code limit per IP
    ├── text/                  # sentence chunker, TTS text cleaning
    └── fakes.py               # fake STT/TTS for tests
docs/                          # plan, design, progress and measurements
latency_tests/                 # live checks and benchmarks
scripts/mutation_check.py      # checks that the tests catch broken behaviour
scripts/usage_report.py        # usage and cost per day and invitee
tests/                         # pytest suite
```
