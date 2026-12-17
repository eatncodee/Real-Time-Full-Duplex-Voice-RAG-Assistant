"""Phase 2 probe: proves both audio directions through LiveKit before VAD/STT exist.

The bot speaks a greeting through Cartesia on its track, then plays the user's mic back ~1 s late.
Phase 3 replaces this with the real session.
"""

import asyncio
import logging

from livekit import rtc

from app.voice.livekit_bot import LiveKitBot
from app.voice.stt.base import SAMPLE_RATE as MIC_SAMPLE_RATE
from app.voice.tts.base import SAMPLE_RATE as BOT_SAMPLE_RATE
from app.voice.tts.base import SpeechSynthesizer

log = logging.getLogger(__name__)

GREETING = "Hello! I can hear you now. Say something and I'll repeat it back."
ECHO_DELAY_S = 1.0


async def run_echo_session(bot: LiveKitBot, synthesizer: SpeechSynthesizer) -> None:
    await bot.send("state", {"state": "speaking"})
    reply = synthesizer.new_reply()
    await reply.push(GREETING)
    await reply.end()
    async for chunk in reply.chunks():
        await bot.play(chunk.pcm)
    await bot.wait_for_playout()
    await bot.send("state", {"state": "listening"})

    resampler = rtc.AudioResampler(MIC_SAMPLE_RATE, BOT_SAMPLE_RATE)
    delayed: asyncio.Queue[tuple[float, bytes]] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    async def capture(pcm: bytes) -> None:
        frame = rtc.AudioFrame(pcm, MIC_SAMPLE_RATE, 1, len(pcm) // 2)
        for out in resampler.push(frame):
            await delayed.put((loop.time() + ECHO_DELAY_S, bytes(out.data)))

    bot.on_audio = capture
    while not bot.user_left.is_set():
        try:
            due, pcm = await asyncio.wait_for(delayed.get(), timeout=0.5)
        except TimeoutError:
            continue
        await asyncio.sleep(max(0.0, due - loop.time()))
        await bot.play(pcm)
