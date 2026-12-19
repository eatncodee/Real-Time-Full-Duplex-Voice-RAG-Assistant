"""Who may start a voice session: invite codes from INVITE_CODES in .env, one named code per person.

Every session spends paid API credit (Sarvam, Cartesia, Gemini, LiveKit), so with no codes configured the
voice API is closed, not open.
"""

import hmac
import time
from collections import deque

# A wrong code costs nothing, but guessing must stay slow: this many failures per IP per window, then 429.
MAX_FAILED_ATTEMPTS = 10
FAILED_WINDOW_S = 600


def parse_invite_codes(raw: str | None) -> dict[str, str]:
    """INVITE_CODES="alice:code-one,bob:code-two" → {"code-one": "alice", "code-two": "bob"}."""
    codes: dict[str, str] = {}
    for entry in (raw or "").split(","):
        name, _, code = entry.strip().partition(":")
        if not name or not code.strip():
            continue
        if len(code.strip()) < 12:
            # Short codes can be guessed even at 10 tries per 10 minutes per IP.
            raise ValueError(f"Invite code for {name!r} is shorter than 12 characters")
        codes[code.strip()] = name.strip()
    return codes


def who(code: str | None, codes: dict[str, str]) -> str | None:
    """The name a code belongs to, or None. Compares every code in constant time, so timing reveals nothing."""
    found = None
    for known, name in codes.items():
        if hmac.compare_digest((code or "").encode(), known.encode()):
            found = name
    return found


class FailedAttempts:
    """Wrong-code attempts per client IP in a sliding window. In memory: a restart forgives everyone."""

    def __init__(self, limit: int = MAX_FAILED_ATTEMPTS, window_s: float = FAILED_WINDOW_S):
        self.limit = limit
        self.window_s = window_s
        self._at: dict[str, deque[float]] = {}

    def _recent(self, ip: str) -> deque[float]:
        attempts = self._at.get(ip, deque())
        while attempts and time.monotonic() - attempts[0] > self.window_s:
            attempts.popleft()
        if not attempts:
            self._at.pop(ip, None)  # forgiven (or never seen): keep no entry, so the map can't grow forever
        return attempts

    def blocked_for(self, ip: str) -> float:
        """Seconds until this IP may try again; 0 if it may now."""
        attempts = self._recent(ip)
        if len(attempts) < self.limit:
            return 0.0
        return max(0.0, self.window_s - (time.monotonic() - attempts[0]))

    def record(self, ip: str) -> None:
        attempts = self._recent(ip)
        attempts.append(time.monotonic())
        self._at[ip] = attempts
