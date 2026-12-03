"""Coupon schedule generation.

Dates are generated *backward from maturity* on a fixed monthly grid, each date
computed directly from the maturity anchor (maturity - k*m months) rather than
iteratively, so month-end clamping can never drift (31-Aug -> 28-Feb -> 28-Aug
is the classic iterative bug). Any irregular period therefore sits at the front.

Accrual dates are unadjusted; payment dates are rolled with the bond's
business-day convention and holiday calendar.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .holiday_calendar import HolidayCalendar
from .conventions import StubType
from .dates import add_months
from .termsheet import Bond, TermSheetError


@dataclass(frozen=True)
class Period:
    accrual_start: date
    accrual_end: date
    payment_date: date
    regular: bool


def coupon_dates(bond: Bond) -> list[date]:
    """Unadjusted coupon (accrual end) dates, ascending, ending at maturity."""
    if bond.frequency == 0:
        return [bond.maturity_date]
    months = 12 // bond.frequency
    stop = bond.first_coupon_date
    dates = [bond.maturity_date]
    k = 1
    while True:
        d = add_months(bond.maturity_date, -k * months, bond.eom)
        if d <= bond.issue_date or (stop is not None and d < stop):
            break
        dates.append(d)
        k += 1
    if stop is not None and dates[-1] != stop:
        raise TermSheetError(
            f"{bond.bond_id}: first_coupon_date {stop} is not on the coupon grid implied by maturity"
        )
    dates.reverse()
    if bond.frequency and stop is None and bond.stub is StubType.LONG_FRONT and len(dates) > 1:
        notional_start = add_months(dates[0], -months, bond.eom)
        if notional_start != bond.issue_date:
            dates = dates[1:]  # merge short stub into the next period -> long first coupon
    return dates


def build_schedule(bond: Bond, calendar: HolidayCalendar) -> tuple[Period, ...]:
    ends = coupon_dates(bond)
    starts = [bond.issue_date] + ends[:-1]
    periods = []
    for i, (s, e) in enumerate(zip(starts, ends)):
        if bond.frequency == 0:
            regular = True
        else:
            regular = add_months(e, -12 // bond.frequency, bond.eom) == s
        periods.append(Period(s, e, calendar.adjust(e, bond.payment_bdc), regular))
    return tuple(periods)
