"""Callable bonds: yield-to-call and yield-to-worst.

Each future call date defines a *workout bond*: the same instrument truncated
at the call date and redeemed at the call price. Because call dates sit on the
coupon grid, a workout bond's cash flows are an exact prefix of the original's
(asserted below), so accrued interest is identical and only the redemption leg
differs.

* ``yield_to_worst(clean)``: the investor's worst-case yield is the minimum over
  {maturity} U {future calls} of the yield each workout implies for that price.
* ``price_from_ytw(y)``: a yield quoted "to worst" maps to the *lowest* workout
  price at that yield. The two are exact inverses, which is property-tested.

The model is deterministic (exercise at the worst date for the investor); it
does not value the call option stochastically. That is the market convention
for quoting callable bonds; option-adjusted spread would need a rate model.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal

from .cashflows import build_cashflows
from .conventions import decimal_context
from .holiday_calendar import HolidayCalendar
from .pricing import Analytics, PricingError, analytics, position, solve_yield
from .termsheet import Bond, TermSheetError


@dataclass(frozen=True)
class Workout:
    kind: str  # "MATURITY" | "CALL"
    workout_date: date
    redemption: Decimal  # per 100 of outstanding notional
    analytics: Analytics


def workout_bonds(bond: Bond, calendar: HolidayCalendar, settle: date) -> list[tuple[str, date, Decimal, Bond]]:
    """The maturity workout plus one truncated bond per call date after ``settle``."""
    out = [("MATURITY", bond.maturity_date, bond.redemption, bond)]
    if not bond.call_schedule:
        return out
    full = build_cashflows(bond, calendar)
    for call_date, call_price in bond.call_schedule:
        if call_date <= settle:
            continue
        derived = replace(
            bond,
            bond_id=f"{bond.bond_id}@{call_date.isoformat()}",
            maturity_date=call_date,
            redemption=call_price,
            amortization=tuple(a for a in bond.amortization if a[0] < call_date),
            call_schedule=(),
            benchmark=False,
        )
        flows = build_cashflows(derived, calendar)
        prefix = [(f.accrual_start, f.accrual_end) for f in full[: len(flows)]]
        if prefix != [(f.accrual_start, f.accrual_end) for f in flows]:
            raise TermSheetError(f"{bond.bond_id}: call date {call_date} is not on the coupon schedule")
        out.append(("CALL", call_date, call_price, derived))
    return out


@decimal_context
def yield_to_worst(bond: Bond, calendar: HolidayCalendar, settle: date, clean: Decimal) -> tuple[Workout, list[Workout]]:
    workouts = []
    for kind, wdate, red, wb in workout_bonds(bond, calendar, settle):
        pos = position(wb, calendar, settle)
        y, it = solve_yield(pos, Decimal(clean) + pos.accrued)
        workouts.append(Workout(kind, wdate, red, analytics(pos, y, it)))
    worst = min(workouts, key=lambda w: (w.analytics.ytm, w.workout_date))
    return worst, workouts


@decimal_context
def price_from_ytw(bond: Bond, calendar: HolidayCalendar, settle: date, y: Decimal) -> tuple[Workout, list[Workout]]:
    """Clean price consistent with a yield-to-worst quote: the minimum workout price."""
    workouts = []
    for kind, wdate, red, wb in workout_bonds(bond, calendar, settle):
        pos = position(wb, calendar, settle)
        workouts.append(Workout(kind, wdate, red, analytics(pos, Decimal(y))))
    worst = min(workouts, key=lambda w: (w.analytics.dirty, w.workout_date))
    if worst.analytics.dirty <= 0:
        raise PricingError(f"{bond.bond_id}: non-positive price at yield {y}")
    return worst, workouts


def is_callable(bond: Bond) -> bool:
    return bool(bond.call_schedule)


__all__ = ["Workout", "workout_bonds", "yield_to_worst", "price_from_ytw", "is_callable"]
