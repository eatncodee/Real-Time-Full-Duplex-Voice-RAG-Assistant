import pytest

from app.services.usage import PRICES, Meter, UsageStore, load_prices, unpriced
from app.voice.access import FailedAttempts, parse_invite_codes, who


def test_invite_codes_are_parsed_by_name():
    codes = parse_invite_codes(" alice:alice-code-0001 , bob:bob-code-00002,, broken")
    assert codes == {"alice-code-0001": "alice", "bob-code-00002": "bob"}
    assert parse_invite_codes(None) == {} and parse_invite_codes("") == {}


def test_short_invite_codes_are_refused():
    with pytest.raises(ValueError, match="alice"):
        parse_invite_codes("alice:short")


def test_who_matches_only_an_exact_code():
    codes = {"alice-code-0001": "alice"}
    assert who("alice-code-0001", codes) == "alice"
    assert who("alice-code-000", codes) is None
    assert who("", codes) is None
    assert who(None, codes) is None


def test_failed_attempts_block_an_ip_after_the_limit_and_forgive_after_the_window(monkeypatch):
    import app.voice.access as access

    now = [1000.0]
    monkeypatch.setattr(access.time, "monotonic", lambda: now[0])
    failed = FailedAttempts(limit=3, window_s=60)
    for _ in range(3):
        assert failed.blocked_for("1.2.3.4") == 0
        failed.record("1.2.3.4")
    assert failed.blocked_for("1.2.3.4") == 60
    assert failed.blocked_for("5.6.7.8") == 0  # other IPs unaffected
    now[0] += 61
    assert failed.blocked_for("1.2.3.4") == 0


def test_prices_come_from_the_environment_and_unset_ones_are_reported():
    prices = load_prices({"PRICE_STT_PER_SECOND_USD": "0.0001", "PRICE_CARTESIA_PER_CHAR_USD": ""})
    assert prices["stt_seconds"] == 0.0001
    assert prices["tts_chars:cartesia"] == 0.0
    assert "PRICE_CARTESIA_PER_CHAR_USD" in unpriced(prices)
    assert "PRICE_STT_PER_SECOND_USD" not in unpriced(prices)
    assert set(prices) == set(PRICES)


def test_a_meter_writes_priced_usage_once_per_flush(tmp_path):
    store = UsageStore(str(tmp_path / "usage.db"))
    session = store.start_session("alice")
    meter = Meter(store, session, "alice", {"stt_seconds": 0.01, "tts_chars:sarvam": 0.001})
    meter.add("stt_seconds", 3)
    meter.add("stt_seconds", 2)
    meter.add("tts_chars:sarvam", 100)
    meter.add("tts_chars:sarvam", 0)  # nothing to record

    assert meter.flush() == {"stt_seconds": 5, "tts_chars:sarvam": 100, "cost_usd": 0.15}
    assert meter.flush() == {}  # already written
    assert store.spent_today() == pytest.approx(0.15)
    assert meter.totals == {"stt_seconds": 5, "tts_chars:sarvam": 100}

    meter.add("stt_seconds", 1)
    meter.flush()
    assert store.spent_today() == pytest.approx(0.16)
    assert store.sessions_today("alice") == 1 and store.sessions_today("bob") == 0
    day, invitee, sessions, cost = store.report()[0]
    assert (invitee, sessions, round(cost, 2)) == ("alice", 1, 0.16)
    assert dict((k, round(u, 1)) for k, u, _ in store.report_kinds(day)) == {"stt_seconds": 6, "tts_chars:sarvam": 100}


def test_usage_survives_a_restart(tmp_path):
    path = str(tmp_path / "usage.db")
    store = UsageStore(path)
    meter = Meter(store, store.start_session("alice"), "alice", {"stt_seconds": 1.0})
    meter.add("stt_seconds", 2)
    meter.flush()
    store.close()

    again = UsageStore(path)
    assert again.spent_today() == 2.0
    assert again.sessions_today("alice") == 1


def test_a_meter_is_safe_to_add_to_from_threads(tmp_path):
    import threading

    meter = Meter(None, "s", "alice", {})
    threads = [threading.Thread(target=lambda: [meter.add("embedding_tokens", 1) for _ in range(10_000)]) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert meter.flush()["embedding_tokens"] == 40_000


def test_env_example_lists_every_price_and_access_setting():
    from pathlib import Path

    example = (Path(__file__).resolve().parents[1] / ".env.example").read_text()
    for variable in [*PRICES.values(), "INVITE_CODES", "DAILY_SPEND_CAP_USD", "SESSIONS_PER_DAY_PER_INVITE", "MAX_SESSION_MINUTES"]:
        assert f"{variable}=" in example, variable


def test_forgiven_ips_are_not_kept(monkeypatch):
    import app.voice.access as access

    now = [1000.0]
    monkeypatch.setattr(access.time, "monotonic", lambda: now[0])
    failed = FailedAttempts(limit=3, window_s=60)
    failed.blocked_for("9.9.9.9")  # a lookup alone records nothing
    failed.record("1.2.3.4")
    now[0] += 61
    failed.blocked_for("1.2.3.4")
    assert failed._at == {}
