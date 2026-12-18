#!/usr/bin/env python3
"""Opens N voice sessions at once with scripted users, waits for each greeting, then has every user leave.

Passes when the server is back to its starting state: GET /voice/status shows 0 sessions and no more asyncio
tasks than before, and LiveKit has no participants left in those rooms.

Needs the API running:  uv run uvicorn app.main:app --port 8000
Run:                    uv run python latency_tests/livekit_cleanup_check.py [N]
"""

import asyncio
import json
import os
import sys
import urllib.request
from pathlib import Path

from livekit import api, rtc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings  # noqa: E402

API = "http://localhost:8000"
# POST /voice/session needs an invite code (INVITE_CODES in the server's .env), and allows one session at a
# time per code: VOICE_INVITE_CODES="code1,code2,…" gives each simulated user its own.
CODES = (os.environ.get("VOICE_INVITE_CODES") or os.environ.get("VOICE_INVITE_CODE", "")).split(",")


def get(path: str) -> dict:
    return json.loads(urllib.request.urlopen(f"{API}{path}", timeout=30).read())


def post(path: str, code: str) -> dict:
    request = urllib.request.Request(f"{API}{path}", method="POST", headers={"X-Invite-Code": code})
    return json.loads(urllib.request.urlopen(request, timeout=60).read())


async def user(n: int) -> str:
    session = await asyncio.to_thread(post, "/voice/session", CODES[n % len(CODES)])
    room = rtc.Room()
    listening = asyncio.Event()

    def on_state(reader, _identity):
        async def read():
            if json.loads(await reader.read_all())["state"] == "listening":
                listening.set()

        asyncio.ensure_future(read())

    room.register_text_stream_handler("state", on_state)
    await room.connect(session["url"], session["token"])
    mic = rtc.AudioSource(16000, 1)
    await room.local_participant.publish_track(
        rtc.LocalAudioTrack.create_audio_track("mic", mic), rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
    )
    await asyncio.wait_for(listening.wait(), 40)
    print(f"user {n}: greeted in {session['room']}, leaving")
    await room.disconnect()
    return session["room"]


async def main() -> None:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    before = await asyncio.to_thread(get, "/voice/status")
    print(f"before: {before}")
    rooms = await asyncio.gather(*(user(n) for n in range(count)))
    status = None
    for _ in range(30):
        await asyncio.sleep(1)
        status = await asyncio.to_thread(get, "/voice/status")
        if status["sessions"] == 0 and status["tasks"] <= before["tasks"]:
            break
    print(f"after:  {status}")

    lk = api.LiveKitAPI(settings.LIVEKIT_URL.replace("wss://", "https://"), settings.LIVEKIT_API_KEY, settings.LIVEKIT_API_SECRET)
    left = {}
    for room in rooms:
        participants = (await lk.room.list_participants(api.ListParticipantsRequest(room=room))).participants
        if participants:
            left[room] = [p.identity for p in participants]
    await lk.aclose()
    print(f"participants still in those rooms: {left or 'none'}")

    ok = status["sessions"] == 0 and status["tasks"] <= before["tasks"] and not left
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    asyncio.run(main())
