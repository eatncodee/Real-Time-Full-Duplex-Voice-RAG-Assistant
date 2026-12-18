"""What each voice session uses and costs, kept in SQLite so limits and spending survive restarts.

Usage is counted in provider units (seconds of STT audio, characters of TTS, LLM tokens, embedding tokens,
LiveKit participant-minutes) and priced with the per-unit prices in .env (`PRICES`). Prices are not hard-coded:
they change, and a wrong built-in price would make the spending cap lie. An unset price counts as 0, and the
app warns about it at startup.

Days are UTC days.
"""

import logging
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime

log = logging.getLogger(__name__)

# kind of usage → the .env variable with its price in USD per unit. Keep in sync with .env.example.
PRICES = {
    "stt_seconds": "PRICE_STT_PER_SECOND_USD",
    "tts_chars:cartesia": "PRICE_CARTESIA_PER_CHAR_USD",
    "tts_chars:sarvam": "PRICE_SARVAM_TTS_PER_CHAR_USD",
    "llm_input_tokens": "PRICE_LLM_INPUT_PER_TOKEN_USD",
    "llm_output_tokens": "PRICE_LLM_OUTPUT_PER_TOKEN_USD",
    "embedding_tokens": "PRICE_EMBEDDING_PER_TOKEN_USD",
    "livekit_participant_minutes": "PRICE_LIVEKIT_PER_PARTICIPANT_MINUTE_USD",
}


def load_prices(environ=os.environ) -> dict[str, float]:
    prices = {}
    for kind, variable in PRICES.items():
        raw = environ.get(variable)
        prices[kind] = float(raw) if raw else 0.0
    return prices


def unpriced(prices: dict[str, float]) -> list[str]:
    return [PRICES[kind] for kind, price in prices.items() if not price]


def today() -> str:
    return datetime.now(UTC).date().isoformat()


class UsageStore:
    """sessions: one row per voice session. usage: units and cost, added as a session goes."""

    def __init__(self, path: str):
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, invitee TEXT NOT NULL, day TEXT NOT NULL,
                    started_at REAL NOT NULL, ended_at REAL
                );
                CREATE TABLE IF NOT EXISTS usage (
                    session_id TEXT NOT NULL REFERENCES sessions(id), invitee TEXT NOT NULL, day TEXT NOT NULL,
                    kind TEXT NOT NULL, units REAL NOT NULL, cost_usd REAL NOT NULL, at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS usage_day ON usage(day);
                CREATE INDEX IF NOT EXISTS sessions_invitee_day ON sessions(invitee, day);
                """
            )

    def start_session(self, invitee: str) -> str:
        session_id = uuid.uuid4().hex
        with self._lock:
            self._db.execute(
                "INSERT INTO sessions (id, invitee, day, started_at) VALUES (?, ?, ?, ?)", (session_id, invitee, today(), time.time())
            )
        return session_id

    def end_session(self, session_id: str) -> None:
        with self._lock:
            self._db.execute("UPDATE sessions SET ended_at = ? WHERE id = ?", (time.time(), session_id))

    def sessions_today(self, invitee: str) -> int:
        with self._lock:
            (count,) = self._db.execute("SELECT COUNT(*) FROM sessions WHERE invitee = ? AND day = ?", (invitee, today())).fetchone()
        return count

    def add(self, session_id: str, invitee: str, rows: list[tuple[str, float, float]]) -> None:
        """rows: (kind, units, cost_usd)."""
        now, day = time.time(), today()
        with self._lock:
            self._db.executemany(
                "INSERT INTO usage (session_id, invitee, day, kind, units, cost_usd, at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(session_id, invitee, day, kind, units, cost, now) for kind, units, cost in rows],
            )

    def spent_today(self) -> float:
        with self._lock:
            (total,) = self._db.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM usage WHERE day = ?", (today(),)).fetchone()
        return total

    def report(self, days: int = 7) -> list[tuple]:
        """(day, invitee, sessions, cost_usd) for the last `days` days with any sessions, newest first."""
        with self._lock:
            return self._db.execute(
                """
                SELECT s.day, s.invitee, COUNT(DISTINCT s.id), COALESCE(SUM(u.cost_usd), 0)
                FROM sessions s LEFT JOIN usage u ON u.session_id = s.id
                GROUP BY s.day, s.invitee ORDER BY s.day DESC, s.invitee LIMIT ?
                """,
                (days * 100,),
            ).fetchall()

    def report_kinds(self, day: str) -> list[tuple]:
        """(kind, units, cost_usd) totals for one day."""
        with self._lock:
            return self._db.execute(
                "SELECT kind, SUM(units), SUM(cost_usd) FROM usage WHERE day = ? GROUP BY kind ORDER BY kind", (day,)
            ).fetchall()

    def close(self) -> None:
        with self._lock:
            self._db.close()


@dataclass
class Meter:
    """One session's usage. add() as things happen; flush() writes what is new to the store (per turn)."""

    store: UsageStore | None
    session_id: str
    invitee: str
    prices: dict[str, float]
    _pending: dict[str, float] = field(default_factory=dict)
    totals: dict[str, float] = field(default_factory=dict)
    # add() is also called from worker threads (embedding searches run in asyncio.to_thread).
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, kind: str, units: float) -> None:
        if units > 0:
            with self._lock:
                self._pending[kind] = self._pending.get(kind, 0.0) + units

    def cost(self, kind: str, units: float) -> float:
        return units * self.prices.get(kind, 0.0)

    def flush(self) -> dict:
        """Writes the usage since the last flush; returns it as {kind: units, "cost_usd": …} for logging."""
        with self._lock:
            pending, self._pending = self._pending, {}
        if not pending:
            return {}
        rows = [(kind, units, self.cost(kind, units)) for kind, units in pending.items()]
        for kind, units in pending.items():
            self.totals[kind] = self.totals.get(kind, 0.0) + units
        if self.store:
            try:
                self.store.add(self.session_id, self.invitee, rows)
            except sqlite3.Error:
                # Losing a usage row must not end the conversation; the cap then undercounts, so say so loudly.
                log.exception("Could not record usage for session %s", self.session_id)
        return {**{kind: round(units, 3) for kind, units in pending.items()}, "cost_usd": round(sum(c for _, _, c in rows), 6)}
