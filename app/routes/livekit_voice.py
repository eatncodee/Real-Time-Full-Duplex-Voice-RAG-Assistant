"""Starts a LiveKit voice session: makes a room, starts the bot in it, and gives the browser a token to join."""

import asyncio
import logging
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import FileResponse

from app.config import settings
from app.services.usage import Meter, UsageStore, load_prices
from app.voice.access import FailedAttempts, parse_invite_codes, who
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
_invitee_of: dict[str, str] = {}  # room -> invitee name, for one session at a time per invite code
_failed = FailedAttempts()
_stores: dict[str, UsageStore] = {}


def usage_store() -> UsageStore:
    """One store per database path (tests point USAGE_DB_PATH at a temporary file)."""
    path = settings.USAGE_DB_PATH
    if path not in _stores:
        _stores[path] = UsageStore(path)
    return _stores[path]


def _admit(request: Request, invite_code: str | None) -> str:
    """The invitee's name, or the HTTPException that refuses this session. Checks run cheapest first, and
    access before anything that reveals how the server is set up."""
    ip = request.client.host if request.client else "unknown"
    wait = _failed.blocked_for(ip)
    if wait:
        raise HTTPException(429, "Too many wrong invite codes; try again later", headers={"Retry-After": str(int(wait) + 1)})
    codes = parse_invite_codes(settings.INVITE_CODES)
    if not codes:
        raise HTTPException(503, "Voice access is closed: no invite codes are set (INVITE_CODES in .env)")
    invitee = who(invite_code, codes)
    if invitee is None:
        _failed.record(ip)
        raise HTTPException(401, "A valid invite code is needed (X-Invite-Code header)")
    if invitee in _invitee_of.values():
        raise HTTPException(429, "You already have a voice session running; end it first")
    store = usage_store()
    if settings.DAILY_SPEND_CAP_USD is not None and store.spent_today() >= settings.DAILY_SPEND_CAP_USD:
        raise HTTPException(429, "The daily spending limit has been reached; try again after midnight UTC")
    if store.sessions_today(invitee) >= settings.SESSIONS_PER_DAY_PER_INVITE:
        raise HTTPException(429, f"Daily session limit reached ({settings.SESSIONS_PER_DAY_PER_INVITE}); try again after midnight UTC")
    return invitee


@router.get("/livekit", include_in_schema=False)
async def page() -> FileResponse:
    return FileResponse(PAGE)


@router.get("/status")
async def status() -> dict:
    """Live sessions and asyncio tasks in this process, to check that ended sessions leave nothing behind."""
    return {"sessions": len(_sessions), "tasks": len(asyncio.all_tasks())}


@router.post("/session")
async def create_session(request: Request, x_invite_code: str | None = Header(default=None)) -> dict:
    invitee = _admit(request, x_invite_code)
    if not (settings.LIVEKIT_URL and settings.LIVEKIT_API_KEY and settings.LIVEKIT_API_SECRET):
        raise HTTPException(503, "LiveKit is not configured (LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET in .env)")
    if not settings.SARVAM_API_KEY:
        # Sarvam does the speech-to-text, and is the backup voice when Cartesia is missing or down.
        raise HTTPException(503, "Speech is not configured (Sarvam_key in .env)")
    # Rooms still starting count too (reserved below), or simultaneous requests could all pass these checks.
    if len(_sessions.keys() | _invitee_of.keys()) >= MAX_SESSIONS:
        raise HTTPException(429, f"Too many voice sessions running (max {MAX_SESSIONS})")

    room = f"voice-{uuid.uuid4().hex[:12]}"
    # Reserved before the first await, so a second request with the same code sees this one (_admit).
    _invitee_of[room] = invitee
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
    # Everything from the reservation until the task exists releases it on failure (a SQLite error included),
    # or the code stays locked out and the room counts against MAX_SESSIONS until a restart.
    try:
        await asyncio.gather(bot.connect(), synthesizer.start())
        store = usage_store()
        meter = Meter(store, store.start_session(invitee), invitee, load_prices())
        task = asyncio.create_task(_run(bot, synthesizer, meter))
    except BaseException as exc:
        _invitee_of.pop(room, None)
        await asyncio.gather(synthesizer.close(), bot.aclose(), return_exceptions=True)
        if not isinstance(exc, Exception):
            raise  # cancelled (client gone, shutdown): nothing to report
        log.exception("Could not start voice session %s", room)
        raise HTTPException(502, f"Could not start the voice session: {exc}") from exc

    _sessions[room] = task

    def forget(_task) -> None:
        _sessions.pop(room, None)
        _invitee_of.pop(room, None)

    task.add_done_callback(forget)
    log.info("Voice session %s for %s", room, invitee)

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


async def _run(bot: LiveKitBot, synthesizer: FallbackSynthesizer, meter: Meter) -> None:
    started = time.monotonic()
    try:
        joined = asyncio.create_task(bot.user_joined.wait())
        left_early = asyncio.create_task(bot.user_left.wait())
        await asyncio.wait({joined, left_early}, timeout=USER_JOIN_TIMEOUT_S, return_when=asyncio.FIRST_COMPLETED)
        joined.cancel()
        left_early.cancel()
        if not bot.user_joined.is_set() or bot.user_left.is_set():
            log.info("No user mic in %s (left early or none within %ss)", bot.room_name, USER_JOIN_TIMEOUT_S)
            return
        brain = Brain(meter=meter)
        voice = VoiceSession(
            bot,
            synthesizer,
            lambda: SarvamStreamingRecognizer(settings.SARVAM_API_KEY),
            brain.respond,
            on_heard=brain.heard,
            meter=meter,
            max_duration_s=settings.MAX_SESSION_MINUTES * 60,  # > 0, checked at startup (app/main.py)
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
        # Two participants (the user and the bot) for as long as the bot was in the room.
        meter.add("livekit_participant_minutes", 2 * (time.monotonic() - started) / 60)
        usage = meter.flush()
        if meter.store:
            meter.store.end_session(meter.session_id)
        log.info("Session %s ended for %s; usage since the last turn %s; totals %s", bot.room_name, meter.invitee, usage, meter.totals)
