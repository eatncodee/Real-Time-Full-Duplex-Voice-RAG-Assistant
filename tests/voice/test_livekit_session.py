import jwt
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.routes import livekit_voice
from app.voice.livekit_bot import participant_token


def test_participant_token_grants_only_its_room():
    token = participant_token(api_key="key", api_secret="secret-" + "x" * 32, room="voice-abc", identity="user-1", name="You")
    claims = jwt.decode(token, "secret-" + "x" * 32, algorithms=["HS256"])
    assert claims["iss"] == "key"
    assert claims["sub"] == "user-1"
    assert claims["name"] == "You"
    assert claims["video"]["room"] == "voice-abc"
    assert claims["video"]["roomJoin"] is True
    assert claims["exp"] - claims["nbf"] == 3600


CODE = "test-invite-code-123"


@pytest.fixture
def client(tmp_path):
    # Its own patch context, undone after the app shuts down; tests' own monkeypatching is undone before that
    # (shutdown cancels whatever is in _sessions, and some tests put placeholders there).
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(settings, "INVITE_CODES", f"tester:{CODE}")
        patch.setattr(settings, "USAGE_DB_PATH", str(tmp_path / "usage.db"))
        patch.setattr(livekit_voice, "_failed", livekit_voice.FailedAttempts())
        with TestClient(app, headers={"X-Invite-Code": CODE}) as c:
            yield c


def a_meter():
    from app.services.usage import Meter

    return Meter(None, "session-1", "tester", {})


def test_session_needs_livekit_settings(client, monkeypatch):
    monkeypatch.setattr(settings, "LIVEKIT_URL", None)
    response = client.post("/voice/session")
    assert response.status_code == 503
    assert "LIVEKIT_URL" in response.json()["detail"]


def test_session_needs_speech_keys(client, monkeypatch):
    monkeypatch.setattr(settings, "LIVEKIT_URL", "wss://example.livekit.cloud")
    monkeypatch.setattr(settings, "LIVEKIT_API_KEY", "key")
    monkeypatch.setattr(settings, "LIVEKIT_API_SECRET", "secret")
    monkeypatch.setattr(settings, "SARVAM_API_KEY", None)
    response = client.post("/voice/session")
    assert response.status_code == 503
    assert "Sarvam_key" in response.json()["detail"]


def test_session_is_refused_when_too_many_are_running(client, monkeypatch):
    monkeypatch.setattr(settings, "LIVEKIT_URL", "wss://example.livekit.cloud")
    monkeypatch.setattr(settings, "LIVEKIT_API_KEY", "key")
    monkeypatch.setattr(settings, "LIVEKIT_API_SECRET", "secret")
    monkeypatch.setattr(settings, "SARVAM_API_KEY", "sarvam")
    monkeypatch.setattr(settings, "CARTESIA_API_KEY", "cartesia")
    monkeypatch.setattr(livekit_voice, "_sessions", {f"room-{i}": object() for i in range(livekit_voice.MAX_SESSIONS)})
    response = client.post("/voice/session")
    assert response.status_code == 429


def test_failed_start_leaves_no_bot_behind(client, monkeypatch):
    monkeypatch.setattr(settings, "LIVEKIT_URL", "wss://example.livekit.cloud")
    monkeypatch.setattr(settings, "LIVEKIT_API_KEY", "key")
    monkeypatch.setattr(settings, "LIVEKIT_API_SECRET", "secret")
    monkeypatch.setattr(settings, "SARVAM_API_KEY", "sarvam")
    monkeypatch.setattr(settings, "CARTESIA_API_KEY", "cartesia")
    closed = []

    class Bot:
        def __init__(self, **kwargs):
            pass

        async def connect(self):
            pass

        async def aclose(self):
            closed.append("bot")

    class Synth:
        def __init__(self, key):
            pass

        async def start(self):
            raise RuntimeError("cartesia down")

        async def close(self):
            closed.append("synth")

    monkeypatch.setattr(livekit_voice, "LiveKitBot", Bot)
    monkeypatch.setattr(livekit_voice, "CartesiaStreamingSynthesizer", Synth)

    response = client.post("/voice/session")

    assert response.status_code == 502
    assert sorted(closed) == ["bot", "synth"]
    assert livekit_voice._sessions == {}


async def test_bot_leaves_at_once_when_the_user_leaves_before_their_mic_arrives(monkeypatch):
    # Browser test finding: a user who left before publishing a mic kept the bot in the room for 30 s.
    import asyncio
    import time

    class Bot:
        room_name = "voice-test"
        user_joined = asyncio.Event()
        user_left = asyncio.Event()
        closed = False

        async def aclose(self):
            Bot.closed = True

    class Synth:
        async def close(self):
            pass

    Bot.user_left.set()
    started = time.perf_counter()
    await livekit_voice._run(Bot(), Synth(), a_meter())
    assert time.perf_counter() - started < 1
    assert Bot.closed


async def test_cancelling_a_running_session_closes_its_stt_sockets_before_the_bot(monkeypatch):
    # Review finding: on app shutdown the session task kept running with a Sarvam socket open.
    import asyncio

    from app.voice.fakes import FakeRecognizer, FakeSynthesizer

    order = []

    class Recognizer(FakeRecognizer):
        async def close(self):
            order.append("stt")
            await super().close()

    class Bot:
        room_name = "voice-test"
        on_audio = None

        def __init__(self):
            self.user_joined = asyncio.Event()
            self.user_left = asyncio.Event()
            self.user_joined.set()

        async def send(self, topic, data=None):
            pass

        async def play(self, pcm):
            pass

        async def wait_for_playout(self):
            pass

        async def aclose(self):
            order.append("bot")

    monkeypatch.setattr(livekit_voice, "SarvamStreamingRecognizer", lambda _key: Recognizer())
    run = asyncio.create_task(livekit_voice._run(Bot(), FakeSynthesizer(), a_meter()))
    await asyncio.sleep(0.05)  # greeting done, listening with the next socket open

    run.cancel()
    await asyncio.gather(run, return_exceptions=True)

    assert order == ["stt", "bot"]
    leftovers = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    assert leftovers == []


def test_status_reports_live_sessions(client, monkeypatch):
    monkeypatch.setattr(livekit_voice, "_sessions", {"room-a": object(), "room-b": object()})
    body = client.get("/voice/status").json()
    assert body["sessions"] == 2
    assert body["tasks"] >= 1


# --- Access, limits and spending ----------------------------------------------------------------------------


class StartingBot:
    """A LiveKitBot stand-in whose connect() succeeds; the session it starts then waits for a user."""

    connect_delay_s = 0.0

    def __init__(self, **kwargs):
        import asyncio

        self.room_name = kwargs["room_name"]
        self.user_joined = asyncio.Event()
        self.user_left = asyncio.Event()

    async def connect(self):
        import asyncio

        await asyncio.sleep(self.connect_delay_s)

    async def aclose(self):
        pass


@pytest.fixture
def startable(monkeypatch):
    from app.voice.fakes import FakeSynthesizer

    monkeypatch.setattr(settings, "LIVEKIT_URL", "wss://example.livekit.cloud")
    monkeypatch.setattr(settings, "LIVEKIT_API_KEY", "key")
    monkeypatch.setattr(settings, "LIVEKIT_API_SECRET", "secret-" + "x" * 32)
    monkeypatch.setattr(settings, "SARVAM_API_KEY", "sarvam")
    monkeypatch.setattr(livekit_voice, "LiveKitBot", StartingBot)
    monkeypatch.setattr(livekit_voice, "_synthesizer", FakeSynthesizer)
    monkeypatch.setattr(livekit_voice, "USER_JOIN_TIMEOUT_S", 0.2)


def test_without_invite_codes_the_voice_api_is_closed(client, monkeypatch):
    monkeypatch.setattr(settings, "INVITE_CODES", None)
    response = client.post("/voice/session")
    assert response.status_code == 503
    assert "INVITE_CODES" in response.json()["detail"]


def test_a_missing_or_wrong_code_is_refused_before_anything_about_the_setup_is_revealed(client, monkeypatch):
    monkeypatch.setattr(settings, "LIVEKIT_URL", None)  # would be a 503 naming LIVEKIT_URL
    assert client.post("/voice/session", headers={"X-Invite-Code": ""}).status_code == 401
    response = client.post("/voice/session", headers={"X-Invite-Code": "wrong-code-123456"})
    assert response.status_code == 401
    assert "LIVEKIT" not in response.text


def test_guessing_codes_gets_an_ip_blocked_even_for_the_right_code(client):
    from app.voice.access import MAX_FAILED_ATTEMPTS

    for _ in range(MAX_FAILED_ATTEMPTS):
        client.post("/voice/session", headers={"X-Invite-Code": "guess-guess-guess"})
    response = client.post("/voice/session")
    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) > 0


def test_a_valid_code_starts_a_session_and_records_it(client, startable):
    response = client.post("/voice/session")
    assert response.status_code == 200, response.text
    assert livekit_voice.usage_store().sessions_today("tester") == 1


def test_one_session_at_a_time_per_invite_code(client, startable):
    assert client.post("/voice/session").status_code == 200
    response = client.post("/voice/session")
    assert response.status_code == 429
    assert "already have a voice session" in response.json()["detail"]


async def test_two_simultaneous_requests_with_one_code_start_only_one_session(client, startable):
    # The check runs before the connects; without the reservation both requests would pass it.
    import asyncio

    import httpx

    StartingBot.connect_delay_s = 0.2
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test", headers={"X-Invite-Code": CODE}) as http:
            responses = await asyncio.gather(http.post("/voice/session"), http.post("/voice/session"))
    finally:
        StartingBot.connect_delay_s = 0.0
    assert sorted(r.status_code for r in responses) == [200, 429]


def test_the_daily_session_limit_per_code(client, startable, monkeypatch):
    monkeypatch.setattr(settings, "SESSIONS_PER_DAY_PER_INVITE", 2)
    store = livekit_voice.usage_store()
    store.start_session("tester")
    store.start_session("tester")
    response = client.post("/voice/session")
    assert response.status_code == 429
    assert "Daily session limit" in response.json()["detail"]


def test_the_daily_spending_cap_blocks_new_sessions(client, startable, monkeypatch):
    from app.services.usage import Meter

    monkeypatch.setattr(settings, "DAILY_SPEND_CAP_USD", 1.0)
    store = livekit_voice.usage_store()
    meter = Meter(store, store.start_session("someone-else"), "someone-else", {"stt_seconds": 0.5})
    meter.add("stt_seconds", 2)
    meter.flush()

    response = client.post("/voice/session")
    assert response.status_code == 429
    assert "spending limit" in response.json()["detail"]


async def test_a_finished_session_records_its_livekit_minutes_and_end(tmp_path):
    import asyncio

    from app.services.usage import Meter, UsageStore

    store = UsageStore(str(tmp_path / "usage.db"))
    meter = Meter(store, store.start_session("tester"), "tester", {"livekit_participant_minutes": 0.01})

    class Bot:
        room_name = "voice-test"
        user_joined = asyncio.Event()
        user_left = asyncio.Event()

        async def aclose(self):
            pass

    class Synth:
        async def close(self):
            pass

    Bot.user_left.set()
    await livekit_voice._run(Bot(), Synth(), meter)

    assert meter.totals["livekit_participant_minutes"] > 0
    assert store.spent_today() > 0
    (ended,) = store._db.execute("SELECT ended_at FROM sessions").fetchone()
    assert ended is not None


def test_a_failure_after_connecting_releases_the_code_and_closes_everything(client, startable, monkeypatch):
    # Review finding: a SQLite error after the reservation locked the code out until restart and leaked the room.
    from app.services.usage import UsageStore

    closed = []
    monkeypatch.setattr(StartingBot, "aclose", lambda self: closed.append("bot") or _done())

    def broken(self, invitee):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(UsageStore, "start_session", broken)
    response = client.post("/voice/session")
    assert response.status_code == 502
    assert livekit_voice._invitee_of == {} and livekit_voice._sessions == {}
    assert closed == ["bot"]

    monkeypatch.undo()
    monkeypatch.setattr(settings, "LIVEKIT_URL", "wss://example.livekit.cloud")
    monkeypatch.setattr(settings, "LIVEKIT_API_KEY", "key")
    monkeypatch.setattr(settings, "LIVEKIT_API_SECRET", "secret-" + "x" * 32)
    monkeypatch.setattr(settings, "SARVAM_API_KEY", "sarvam")
    monkeypatch.setattr(livekit_voice, "LiveKitBot", StartingBot)
    from app.voice.fakes import FakeSynthesizer

    monkeypatch.setattr(livekit_voice, "_synthesizer", FakeSynthesizer)
    assert client.post("/voice/session").status_code == 200  # not "already have a voice session"


async def _done():
    return None


def test_a_session_limit_of_zero_minutes_is_refused_at_startup(monkeypatch):
    import app.main

    monkeypatch.setattr(settings, "INVITE_CODES", None)
    monkeypatch.setattr(settings, "MAX_SESSION_MINUTES", 0)
    with pytest.raises(ValueError, match="MAX_SESSION_MINUTES"):
        app.main.check_voice_access()
