"""Calendar arithmetic primitives (pure, allocation-free)."""
from __future__ import annotations

import calendar as _cal
from datetime import date


def is_leap(year: int) -> bool:
    return _cal.isleap(year)


def days_in_month(year: int, month: int) -> int:
    return _cal.monthrange(year, month)[1]


def is_month_end(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and is_month_end(d)


def add_months(d: date, months: int, eom: bool = False) -> date:
    """Shift ``d`` by ``months`` calendar months.

    Days beyond the target month's length are clamped (31 Jan + 1M = 28/29 Feb).
    With ``eom`` and ``d`` on a month end, the result is pinned to month end
    (28 Feb + 1M = 31 Mar), which is the ISDA end-of-month rule.
    """
    total = d.year * 12 + (d.month - 1) + months
    year, month = divmod(total, 12)
    month += 1
    last = days_in_month(year, month)
    if eom and is_month_end(d):
        return date(year, month, last)
    return date(year, month, min(d.day, last))
