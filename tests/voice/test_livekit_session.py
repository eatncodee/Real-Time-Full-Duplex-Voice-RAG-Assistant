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


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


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
    await livekit_voice._run(Bot(), Synth())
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
    run = asyncio.create_task(livekit_voice._run(Bot(), FakeSynthesizer()))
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
