#!/usr/bin/env python3
"""What the voice sessions used and cost: per UTC day and invite code, then today's totals by kind of usage.

Reads USAGE_DB_PATH (default ./usage.db). Costs use the PRICE_* values in .env at the time each turn ran.

Run:  uv run python scripts/usage_report.py [days]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings  # noqa: E402
from app.services.usage import UsageStore, today  # noqa: E402


def main() -> None:
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    if not Path(settings.USAGE_DB_PATH).exists():
        print(f"No usage recorded yet ({settings.USAGE_DB_PATH} does not exist)")
        return
    store = UsageStore(settings.USAGE_DB_PATH)
    rows = store.report(days)
    print(f"{'day':<12}{'invitee':<20}{'sessions':>9}{'cost USD':>12}")
    for day, invitee, sessions, cost in rows:
        print(f"{day:<12}{invitee:<20}{sessions:>9}{cost:>12.4f}")
    print(f"\nToday ({today()}), by kind:")
    for kind, units, cost in store.report_kinds(today()):
        print(f"  {kind:<32}{units:>14.1f}{cost:>12.4f}")
    cap = settings.DAILY_SPEND_CAP_USD
    print(f"\nSpent today: {store.spent_today():.4f} USD" + (f" of a {cap:g} USD cap" if cap is not None else " (no cap set)"))


if __name__ == "__main__":
    main()
