"""Several TTS providers in order of preference; the first that connects speaks.

start() tries each in turn. The session calls close() then start() after a reply fails (session.py
`_reconnect_tts`); that start() tries the provider that was speaking only after the others, so one that accepts
connections but fails every reply (no credit, an outage behind a working socket) is not picked again and again.
"""

import logging

from app.voice.tts.base import Reply, TtsError

log = logging.getLogger(__name__)


class FallbackSynthesizer:
    def __init__(self, *providers):
        if not providers:
            raise ValueError("at least one TTS provider is needed")
        self._providers = providers
        self.active = None
        self._last_failed = None

    @property
    def name(self) -> str | None:
        return getattr(self.active, "name", None)

    async def start(self) -> None:
        errors = []
        order = [p for p in self._providers if p is not self._last_failed]
        if self._last_failed is not None:
            order.append(self._last_failed)
        self._last_failed = None
        for provider in order:
            try:
                await provider.start()
            except TtsError as exc:
                log.warning("TTS provider %s unavailable: %s", getattr(provider, "name", provider), exc)
                errors.append(str(exc))
                continue
            if self.active is not provider:
                log.info("Speaking with %s", getattr(provider, "name", provider))
            self.active = provider
            return
        self.active = None
        raise TtsError("No TTS provider is available: " + "; ".join(errors))

    def new_reply(self) -> Reply:
        if self.active is None:
            raise TtsError("new_reply() before start()")
        return self.active.new_reply()

    async def close(self) -> None:
        # close() is how the session starts a reconnect after a failed reply, so the speaking provider is
        # the one that failed. At the end of a call this is harmless: nothing starts again.
        self._last_failed = self.active
        self.active = None
        for provider in self._providers:
            try:
                await provider.close()
            except Exception:  # noqa: BLE001 - closing the others must still happen
                log.warning("Closing TTS provider %s failed", getattr(provider, "name", provider), exc_info=True)
