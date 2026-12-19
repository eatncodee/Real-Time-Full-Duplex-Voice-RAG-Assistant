from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes import documents, chat
from app.routes import livekit_voice
import asyncio
import logging

from app.config import settings
from app.services.usage import load_prices, unpriced
from app.voice.access import parse_invite_codes
from app.services.rag import search_documents
from app.voice.vad.silero import load_model as load_vad_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
# libwebrtc logs every ICE candidate it skips as a warning; its real failures still come through as errors.
logging.getLogger("livekit").setLevel(logging.ERROR)
log = logging.getLogger(__name__)


app = FastAPI(
    title="RAG API",
    description="Retrieval-Augmented Generation API using OpenAI and ChromaDB",
    version="3.1.1"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(livekit_voice.router)

def check_voice_access() -> None:
    """Fails at startup on a bad INVITE_CODES (rather than on every request), and says what isn't limited."""
    codes = parse_invite_codes(settings.INVITE_CODES)  # raises on a code too short to be safe
    if settings.MAX_SESSION_MINUTES <= 0:
        raise ValueError("MAX_SESSION_MINUTES must be more than 0")
    if not codes:
        log.warning("Voice access is closed: set INVITE_CODES in .env to let people start sessions")
    missing = unpriced(load_prices())
    if missing:
        log.warning("Usage is counted but priced at 0 for: %s (set them in .env)", ", ".join(missing))
    if settings.DAILY_SPEND_CAP_USD is None:
        log.warning("No daily spending cap: set DAILY_SPEND_CAP_USD in .env")


@app.on_event("startup")
async def startup_event():
    check_voice_access()
    print("🔥 Warming up Vector Database and Embedding Models...")
    try:
        await asyncio.to_thread(search_documents, "initialization test")
        await asyncio.to_thread(load_vad_model)
        print("✅ Database warmed up and ready!")
    except Exception as e:
        print(f"⚠️ Warmup failed, but server will continue: {e}")

@app.on_event("shutdown")
async def shutdown_event():
    await livekit_voice.close_all_sessions()

@app.get("/")
async def root():
    return {
        "message": "RAG API is running",
        "endpoints": {
            "upload": "POST /documents/upload",
            "ask": "POST /chat/ask",
            "list": "GET /documents/list",
        }
    }

@app.get("/health")
async def health():
    return {"status": "healthy"}