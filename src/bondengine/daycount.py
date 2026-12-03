"""Day-count fractions, exact in Decimal.

Implemented per ISDA 2006 Definitions §4.16 and the ICMA Rule 251:

* ACT/360, ACT/365F                         - simple actual-day ratios
* ACT/ACT-ISDA                              - split by calendar year (365 vs 366)
* ACT/ACT-ICMA                              - actual days over (freq x days in the
                                              notional coupon period); handles short
                                              and long stubs via quasi-coupon dates
* 30/360-US (Bond Basis), 30E/360 (Eurobond), 30E/360-ISDA
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from fractions import Fraction
from typing import Optional

from .conventions import ZERO, DayCount, decimal_context
from .dates import add_months, is_last_day_of_feb, is_leap


def _thirty_360(y1: int, m1: int, d1: int, y2: int, m2: int, d2: int) -> Decimal:
    return Decimal(360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)) / Decimal(360)


def _act_act_isda(start: date, end: date) -> Decimal:
    total = ZERO
    y = start.year
    cursor = start
    while cursor < end:
        year_end = date(y + 1, 1, 1)
        seg_end = min(end, year_end)
        basis = 366 if is_leap(y) else 365
        total += Decimal((seg_end - cursor).days) / Decimal(basis)
        cursor = seg_end
        y += 1
    return total


def icma_fraction(start: date, end: date, anchor: date, frequency: int, eom: bool) -> Decimal:
    """ACT/ACT-ICMA fraction of [start, end] measured on the notional coupon grid.

    ``anchor`` is a regular (quasi-)coupon date >= ``end``; notional coupon dates are
    ``anchor - k * (12/frequency)`` months. Each notional period contributes
    ``overlap_days / (frequency * period_days)``. This single routine handles
    regular periods, short stubs, long stubs and partial (accrued) periods.
    """
    if end <= start:
        return ZERO
    if anchor < end:
        raise ValueError("ICMA anchor must be on or after the period end")
    months = 12 // frequency
    total = Fraction(0)  # exact rational accumulation; one rounding at the end
    k = 0
    hi = anchor
    while True:
        lo = add_months(anchor, -(k + 1) * months, eom)
        ov_hi = min(end, hi)
        ov_lo = max(start, lo)
        if ov_hi > ov_lo:
            total += Fraction((ov_hi - ov_lo).days, frequency * (hi - lo).days)
        if lo <= start:
            return Decimal(total.numerator) / Decimal(total.denominator)
        hi = lo
        k += 1


@decimal_context
def year_fraction(
    start: date,
    end: date,
    convention: DayCount,
    *,
    frequency: Optional[int] = None,
    anchor: Optional[date] = None,
    eom: bool = False,
    maturity: Optional[date] = None,
) -> Decimal:
    """Year fraction from ``start`` to ``end`` (negative if end < start)."""
    if end < start:
        return -year_fraction(
            end, start, convention, frequency=frequency, anchor=anchor, eom=eom, maturity=maturity
        )
    if end == start:
        return ZERO
    days = (end - start).days

    if convention is DayCount.ACT_360:
        return Decimal(days) / Decimal(360)
    if convention is DayCount.ACT_365F:
        return Decimal(days) / Decimal(365)
    if convention is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(start, end)
    if convention is DayCount.ACT_ACT_ICMA:
        if not frequency:
            raise ValueError("ACT/ACT-ICMA requires a coupon frequency")
        return icma_fraction(start, end, anchor or end, frequency, eom)

    y1, m1, d1 = start.year, start.month, start.day
    y2, m2, d2 = end.year, end.month, end.day
    if convention is DayCount.THIRTY_360_US:
        if d1 == 31:
            d1 = 30
        if d2 == 31 and d1 >= 30:
            d2 = 30
        return _thirty_360(y1, m1, d1, y2, m2, d2)
    if convention is DayCount.THIRTY_E_360:
        d1 = min(d1, 30)
        d2 = min(d2, 30)
        return _thirty_360(y1, m1, d1, y2, m2, d2)
    if convention is DayCount.THIRTY_E_360_ISDA:
        if d1 == 31 or is_last_day_of_feb(start):
            d1 = 30
        if d2 == 31 or (is_last_day_of_feb(end) and end != maturity):
            d2 = 30
        return _thirty_360(y1, m1, d1, y2, m2, d2)
    raise ValueError(f"unsupported day count {convention}")
