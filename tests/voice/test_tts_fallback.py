import pytest

from app.voice.fakes import FakeSynthesizer
from app.voice.tts.base import TtsError
from app.voice.tts.fallback import FallbackSynthesizer


class Provider(FakeSynthesizer):
    def __init__(self, name, *, down=False):
        super().__init__()
        self.name = name
        self.down = down
        self.starts = 0

    async def start(self):
        self.starts += 1
        if self.down:
            raise TtsError(f"{self.name}: HTTP 402")
        await super().start()


async def test_the_first_provider_that_connects_speaks():
    cartesia, sarvam = Provider("cartesia"), Provider("sarvam")
    tts = FallbackSynthesizer(cartesia, sarvam)
    await tts.start()
    assert tts.name == "cartesia"
    tts.new_reply()
    assert len(cartesia.replies) == 1 and not sarvam.replies


async def test_a_provider_that_cannot_connect_is_skipped():
    # Live: Cartesia answered HTTP 402 when its credits ran out (docs/progress.md, Phase 7).
    tts = FallbackSynthesizer(Provider("cartesia", down=True), Provider("sarvam"))
    await tts.start()
    assert tts.name == "sarvam"


async def test_after_a_failed_reply_the_reconnect_tries_the_other_provider_first():
    # A provider can accept the connection and still fail every reply; picking it again would fail every turn.
    cartesia, sarvam = Provider("cartesia"), Provider("sarvam")
    tts = FallbackSynthesizer(cartesia, sarvam)
    await tts.start()
    await tts.close()  # the session's reconnect after a failed reply
    await tts.start()
    assert tts.name == "sarvam"
    await tts.close()  # Sarvam failed a reply too: back to Cartesia first
    await tts.start()
    assert tts.name == "cartesia"


async def test_the_failed_provider_is_still_tried_when_nothing_else_works():
    cartesia, sarvam = Provider("cartesia"), Provider("sarvam")
    tts = FallbackSynthesizer(cartesia, sarvam)
    await tts.start()
    await tts.close()
    sarvam.down = True
    await tts.start()
    assert tts.name == "cartesia"


async def test_no_provider_at_all_is_a_tts_error_naming_each_failure():
    tts = FallbackSynthesizer(Provider("cartesia", down=True), Provider("sarvam", down=True))
    with pytest.raises(TtsError, match="cartesia: HTTP 402.*sarvam: HTTP 402"):
        await tts.start()
    with pytest.raises(TtsError, match="before start"):
        tts.new_reply()
