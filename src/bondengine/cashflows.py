"""Cash-flow generation (coupons + principal) from a term sheet and schedule."""
from __future__ import annotations

import functools
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from .holiday_calendar import HolidayCalendar
from .conventions import HUNDRED, ZERO, decimal_context
from .daycount import year_fraction
from .schedule import Period, build_schedule
from .termsheet import Bond, TermSheetError


@dataclass(frozen=True)
class CashFlow:
    accrual_start: date
    accrual_end: date
    payment_date: date
    year_fraction: Decimal
    notional: Decimal  # outstanding notional during the accrual period
    coupon: Decimal
    principal: Decimal

    @property
    def amount(self) -> Decimal:
        return self.coupon + self.principal


def bond_year_fraction(bond: Bond, start: date, end: date, anchor: date) -> Decimal:
    """Year fraction under the bond's own day count (ICMA anchored on ``anchor``)."""
    return year_fraction(
        start,
        end,
        bond.day_count,
        frequency=bond.frequency or bond.compounding,
        anchor=anchor,
        eom=bond.eom,
        maturity=bond.maturity_date,
    )


@functools.lru_cache(maxsize=65536)
@decimal_context
def build_cashflows(bond: Bond, calendar: HolidayCalendar) -> tuple[CashFlow, ...]:
    """Full life-cycle cash flows. Pure and memoised (Bond/Calendar are immutable)."""
    periods: tuple[Period, ...] = build_schedule(bond, calendar)
    amort = dict(bond.amortization)
    ends = {p.accrual_end for p in periods}
    missing = [d for d in amort if d not in ends]
    if missing:
        raise TermSheetError(f"{bond.bond_id}: amortization dates {missing} are not coupon dates")

    outstanding = bond.face
    flows = []
    last = len(periods) - 1
    for i, p in enumerate(periods):
        yf = bond_year_fraction(bond, p.accrual_start, p.accrual_end, p.accrual_end)
        coupon = bond.coupon_rate * yf * outstanding
        if i == last:
            principal = outstanding * bond.redemption / HUNDRED
        else:
            principal = bond.face * amort.get(p.accrual_end, ZERO)
        flows.append(
            CashFlow(p.accrual_start, p.accrual_end, p.payment_date, yf, outstanding, coupon, principal)
        )
        if i != last:
            outstanding -= principal
    return tuple(flows)
