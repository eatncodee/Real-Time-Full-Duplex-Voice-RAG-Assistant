"""Starts a LiveKit voice session: makes a room, starts the bot in it, and gives the browser a token to join."""

import asyncio
import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.config import settings
from app.voice.livekit_bot import LiveKitBot, participant_token
from app.voice.brain import Brain
from app.voice.session import VoiceSession
from app.voice.stt.sarvam_stream import SarvamStreamingRecognizer
from app.voice.tts.cartesia_stream import CartesiaStreamingSynthesizer
from app.voice.tts.fallback import FallbackSynthesizer
from app.voice.tts.sarvam_stream import SarvamStreamingSynthesizer

log = logging.getLogger(__name__)
router = APIRouter(prefix="/voice", tags=["voice"])

PAGE = Path(__file__).resolve().parent.parent / "frontend" / "livekit.html"
# Each session holds a room connection, a Cartesia socket and up to two Sarvam sockets in this process.
MAX_SESSIONS = 5
USER_JOIN_TIMEOUT_S = 30

_sessions: dict[str, asyncio.Task] = {}


@router.get("/livekit", include_in_schema=False)
async def page() -> FileResponse:
    return FileResponse(PAGE)


@router.get("/status")
async def status() -> dict:
    """Live sessions and asyncio tasks in this process, to check that ended sessions leave nothing behind."""
    return {"sessions": len(_sessions), "tasks": len(asyncio.all_tasks())}


@router.post("/session")
async def create_session() -> dict:
    if not (settings.LIVEKIT_URL and settings.LIVEKIT_API_KEY and settings.LIVEKIT_API_SECRET):
        raise HTTPException(503, "LiveKit is not configured (LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET in .env)")
    if not settings.SARVAM_API_KEY:
        # Sarvam does the speech-to-text, and is the backup voice when Cartesia is missing or down.
        raise HTTPException(503, "Speech is not configured (Sarvam_key in .env)")
    if len(_sessions) >= MAX_SESSIONS:
        raise HTTPException(429, f"Too many voice sessions running (max {MAX_SESSIONS})")

    room = f"voice-{uuid.uuid4().hex[:12]}"
    user_identity = f"user-{uuid.uuid4().hex[:8]}"
    bot = LiveKitBot(
        url=settings.LIVEKIT_URL,
        api_key=settings.LIVEKIT_API_KEY,
        api_secret=settings.LIVEKIT_API_SECRET,
        room_name=room,
        user_identity=user_identity,
    )
    synthesizer = _synthesizer()
    # Connect both before answering, so the browser joins a room where the bot is already listening.
    try:
        await asyncio.gather(bot.connect(), synthesizer.start())
    except Exception as exc:
        await asyncio.gather(synthesizer.close(), bot.aclose(), return_exceptions=True)
        log.exception("Could not start voice session %s", room)
        raise HTTPException(502, f"Could not start the voice session: {exc}") from exc

    task = asyncio.create_task(_run(bot, synthesizer))
    _sessions[room] = task
    task.add_done_callback(lambda _: _sessions.pop(room, None))

    token = participant_token(
        api_key=settings.LIVEKIT_API_KEY, api_secret=settings.LIVEKIT_API_SECRET, room=room, identity=user_identity, name="You"
    )
    return {"url": settings.LIVEKIT_URL, "token": token, "room": room}


async def close_all_sessions() -> None:
    for task in list(_sessions.values()):
        task.cancel()
    await asyncio.gather(*_sessions.values(), return_exceptions=True)


def _synthesizer() -> FallbackSynthesizer:
    """Cartesia first (when configured), Sarvam Bulbul as the backup voice."""
    providers = []
    if settings.CARTESIA_API_KEY:
        providers.append(CartesiaStreamingSynthesizer(settings.CARTESIA_API_KEY))
    providers.append(SarvamStreamingSynthesizer(settings.SARVAM_API_KEY))
    return FallbackSynthesizer(*providers)


async def _run(bot: LiveKitBot, synthesizer: FallbackSynthesizer) -> None:
    try:
        joined = asyncio.create_task(bot.user_joined.wait())
        left_early = asyncio.create_task(bot.user_left.wait())
        await asyncio.wait({joined, left_early}, timeout=USER_JOIN_TIMEOUT_S, return_when=asyncio.FIRST_COMPLETED)
        joined.cancel()
        left_early.cancel()
        if not bot.user_joined.is_set() or bot.user_left.is_set():
            log.info("No user mic in %s (left early or none within %ss)", bot.room_name, USER_JOIN_TIMEOUT_S)
            return
        brain = Brain()
        voice = VoiceSession(
            bot, synthesizer, lambda: SarvamStreamingRecognizer(settings.SARVAM_API_KEY), brain.respond, on_heard=brain.heard
        )
        session = asyncio.create_task(voice.run())
        left = asyncio.create_task(bot.user_left.wait())
        try:
            await asyncio.wait({session, left}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            # Also on cancel (app shutdown): asyncio.wait doesn't cancel what it waits on, and the session
            # must finish its own cleanup (closing STT sockets) before the bot and Cartesia go.
            for t in (session, left):
                t.cancel()
            await asyncio.gather(session, left, return_exceptions=True)
        if not session.cancelled() and session.exception():
            log.error("Voice session %s failed", bot.room_name, exc_info=session.exception())
    finally:
        await asyncio.gather(synthesizer.close(), bot.aclose(), return_exceptions=True)
