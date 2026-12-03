"""Reference (Decimal, 34-digit) bond pricing and risk analytics.

Yield convention ("street"): flows are discounted at ``(1 + y/f)^(-t_k)`` where
``f`` is the compounding frequency and ``t_k`` the time to the k-th flow in
coupon periods::

    t_1 = f * YF(settle, end_1)          (YF under the bond's day count)
    t_k = t_{k-1} + f * YF(start_k, end_k)

For ACT/ACT-ICMA this gives exactly ``fraction + (k-1)``, the textbook formula.

Discounting uses ``exp(-t * ln(1 + y/f))`` with one ``ln`` per yield and one
``exp`` per flow, so price, first and second derivatives come from a single pass.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta
from decimal import Decimal
from typing import Optional

from .holiday_calendar import HolidayCalendar
from .cashflows import CashFlow, bond_year_fraction, build_cashflows
from .conventions import ONE, ZERO, decimal_context
from .termsheet import Bond


# Settlement amounts (dirty, accrued, clean) are fixed-point at 1e-24 per unit of
# face. With <= 4 integer digits that is <= 28 significant digits, so the identity
# clean + accrued == dirty holds *exactly* in any Decimal context with prec >= 28.
MONEY_QUANTUM = Decimal("1e-24")


class PricingError(ValueError):
    pass


class SettlementError(PricingError):
    pass


class YieldSolveError(PricingError):
    pass


@dataclass(frozen=True)
class Position:
    """A bond positioned at a settlement date: what the buyer receives."""

    bond: Bond
    settle: date
    flows: tuple[CashFlow, ...]
    times: tuple[Decimal, ...]  # in compounding periods
    accrued: Decimal
    ex_coupon: bool
    current: CashFlow  # the accrual period containing ``settle``
    steps: tuple[Decimal, ...] = ()  # t_1, then t_k - t_{k-1}: few distinct values

    @property
    def f(self) -> int:
        return self.bond.compounding


@dataclass(frozen=True)
class Analytics:
    bond_id: str
    settle: date
    ytm: Decimal
    clean: Decimal
    dirty: Decimal
    accrued: Decimal
    macaulay_duration: Decimal  # years
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal  # price change per 1bp, per bond face
    yield_elasticity: Decimal  # (dP/P)/(dy/y)
    ex_coupon: bool
    next_coupon_date: date
    n_flows: int
    iterations: int = 0


@decimal_context
def position(bond: Bond, calendar: HolidayCalendar, settle: date) -> Position:
    if settle < bond.issue_date:
        raise SettlementError(f"{bond.bond_id}: settlement {settle} precedes issue {bond.issue_date}")
    if settle >= bond.maturity_date:
        raise SettlementError(f"{bond.bond_id}: settlement {settle} on/after maturity")

    all_flows = build_cashflows(bond, calendar)
    # A flow whose accrual end == settle belongs to the seller.
    future = [cf for cf in all_flows if cf.accrual_end > settle]
    current = future[0]
    f = bond.compounding

    accrued_yf = bond_year_fraction(bond, current.accrual_start, settle, current.accrual_end)
    accrued = bond.coupon_rate * accrued_yf * current.notional

    ex_coupon = False
    if bond.ex_coupon_days and bond.coupon_rate > ZERO:
        ex_date = current.accrual_end - timedelta(days=bond.ex_coupon_days)
        if settle >= ex_date:
            ex_coupon = True
            # Buyer does not receive the coupon; seller is owed nothing -> negative accrued.
            remaining_yf = bond_year_fraction(bond, settle, current.accrual_end, current.accrual_end)
            accrued = -bond.coupon_rate * remaining_yf * current.notional
            future[0] = replace(current, coupon=ZERO)

    accrued = accrued.quantize(MONEY_QUANTUM)
    times = []
    t = Decimal(f) * bond_year_fraction(bond, settle, current.accrual_end, current.accrual_end)
    times.append(t)
    for cf in future[1:]:
        t = t + Decimal(f) * cf.year_fraction
        times.append(t)

    steps = [times[0]] + [b - a for a, b in zip(times, times[1:])]
    return Position(bond, settle, tuple(future), tuple(times), accrued, ex_coupon, current, tuple(steps))


def _discount_factors(pos: Position, log_base: Decimal) -> list[Decimal]:
    """DF_k = DF_{k-1} * exp(-step_k * ln(base)).

    Period lengths take only a handful of distinct values (exactly 1 for
    ACT/ACT-ICMA and regular 30/360; {181..184}/365*f for ACT/365F), so the
    ``exp`` calls are memoised per step: a 360-flow bond needs ~1-5 ``exp`` and
    360 multiplications instead of 360 ``exp``. Accumulated relative rounding
    is bounded by n * 1e-34, i.e. still ~1e-31 for the longest bonds.
    """
    cache: dict[Decimal, Decimal] = {}
    dfs = []
    df = ONE
    for step in pos.steps:
        e = cache.get(step)
        if e is None:
            e = (-step * log_base).exp()
            cache[step] = e
        df = df * e
        dfs.append(df)
    return dfs


def _base(y: Decimal, f: int) -> Decimal:
    base = ONE + y / Decimal(f)
    if base <= ZERO:
        raise PricingError(f"yield {y} implies non-positive discount base for frequency {f}")
    return base


@decimal_context
def dirty_and_derivative(pos: Position, y: Decimal) -> tuple[Decimal, Decimal]:
    """Dirty price and dP/dy in one pass."""
    f = pos.f
    base = _base(y, f)
    log_base = base.ln()
    price = ZERO
    weighted = ZERO
    for cf, t, df in zip(pos.flows, pos.times, _discount_factors(pos, log_base)):
        pv = cf.amount * df
        price += pv
        weighted += t * pv
    return price, -weighted / (Decimal(f) * base)


@decimal_context
def dirty_from_yield(pos: Position, y: Decimal) -> Decimal:
    return dirty_and_derivative(pos, y)[0]


@decimal_context
def analytics(pos: Position, y: Decimal, iterations: int = 0) -> Analytics:
    f = Decimal(pos.f)
    base = _base(y, pos.f)
    log_base = base.ln()
    price = ZERO
    s1 = ZERO
    s2 = ZERO
    for cf, t, df in zip(pos.flows, pos.times, _discount_factors(pos, log_base)):
        pv = cf.amount * df
        price += pv
        s1 += t * pv
        s2 += t * (t + ONE) * pv
    if price <= ZERO:
        raise PricingError(f"{pos.bond.bond_id}: non-positive dirty price")
    dirty = price.quantize(MONEY_QUANTUM)
    macaulay = s1 / (f * price)
    modified = macaulay / base
    convexity = s2 / (f * f * price * base * base)
    dv01 = modified * price / Decimal(10000)
    return Analytics(
        bond_id=pos.bond.bond_id,
        settle=pos.settle,
        ytm=y,
        clean=dirty - pos.accrued,  # exact: both operands are fixed-point at MONEY_QUANTUM
        dirty=dirty,
        accrued=pos.accrued,
        macaulay_duration=macaulay,
        modified_duration=modified,
        convexity=convexity,
        dv01=dv01,
        yield_elasticity=-modified * y,
        ex_coupon=pos.ex_coupon,
        next_coupon_date=pos.current.accrual_end,
        n_flows=len(pos.flows),
        iterations=iterations,
    )


# --- yield solving -----------------------------------------------------------------

YIELD_TOL = Decimal("1e-18")
MAX_ITER = 200
Y_MAX = Decimal(10)  # 1000% p.a. - anything beyond is treated as a bad quote
Y_MIN_PER_F = Decimal("0.5")  # lower bound -0.5*f, i.e. 1 + y/f >= 0.5


def _initial_guess(pos: Position, target_dirty: Decimal) -> Decimal:
    """Bond-dealer approximation: (coupon + pull-to-par per year) / average price."""
    years = pos.times[-1] / Decimal(pos.f)
    principal = sum((cf.principal for cf in pos.flows), ZERO)
    coupons = sum((cf.coupon for cf in pos.flows), ZERO)
    clean = target_dirty - pos.accrued
    if years <= ZERO or principal + clean <= ZERO:
        return Decimal("0.05")
    guess = (coupons / years + (principal - clean) / years) / ((principal + clean) / 2)
    return min(max(guess, Decimal("-0.2")), Decimal(2))


@decimal_context
def solve_yield(pos: Position, target_dirty: Decimal, guess: Optional[Decimal] = None) -> tuple[Decimal, int]:
    """Safeguarded Newton (Newton-bisection hybrid).

    The dirty price of an option-free bond with non-negative flows is strictly
    decreasing and convex in yield, so the root is unique when it exists. Newton
    converges quadratically; any step that leaves the current bracket is replaced
    by bisection, which makes convergence unconditional.

    Feasibility (P(hi) <= target <= P(lo)) is checked *lazily*: an iterate with
    P(x) > target proves the low side, one with P(x) < target the high side. A
    bracket end is priced only if a step escapes the bracket while that side is
    still unproven, which in practice never happens from a sensible guess. That
    saves two full pricing passes per solve (~30% of tick latency).
    """
    if not target_dirty.is_finite() or target_dirty <= ZERO:
        raise YieldSolveError(f"{pos.bond.bond_id}: dirty price must be positive, got {target_dirty}")
    f = Decimal(pos.f)
    lo = -f * Y_MIN_PER_F  # same feasible region as the float64 batch engine
    hi = Y_MAX
    lo_proven = hi_proven = False

    def infeasible(bound: Decimal, price: Decimal) -> YieldSolveError:
        return YieldSolveError(
            f"{pos.bond.bond_id}: dirty price {target_dirty} unattainable: price at yield bound "
            f"{bound} is {price:.6f} (yields searched in [{-f * Y_MIN_PER_F}, {Y_MAX}])"
        )

    x = guess if guess is not None and lo < guess < hi else _initial_guess(pos, target_dirty)
    x = min(max(x, lo + YIELD_TOL), hi - YIELD_TOL)
    for it in range(1, MAX_ITER + 1):
        p, dp = dirty_and_derivative(pos, x)
        err = p - target_dirty
        if err == ZERO:
            return x, it
        if err > ZERO:  # price too high -> yield too low
            lo, lo_proven = x, True
        else:
            hi, hi_proven = x, True
        nxt = x - err / dp if dp != ZERO else (lo + hi) / 2
        if not (lo < nxt < hi):
            if not hi_proven:
                p_hi = dirty_from_yield(pos, hi)
                if p_hi > target_dirty:
                    raise infeasible(hi, p_hi)
                hi_proven = True
            if not lo_proven:
                p_lo = dirty_from_yield(pos, lo)
                if p_lo < target_dirty:
                    raise infeasible(lo, p_lo)
                lo_proven = True
            nxt = (lo + hi) / 2
        if abs(nxt - x) <= YIELD_TOL:
            return nxt, it
        x = nxt
    raise YieldSolveError(f"{pos.bond.bond_id}: yield solver did not converge in {MAX_ITER} iterations")


class BondPricer:
    """Facade binding a bond to its calendar."""

    def __init__(self, bond: Bond, calendar: HolidayCalendar):
        self.bond = bond
        self.calendar = calendar

    def settlement_date(self, trade_date: date) -> date:
        return self.calendar.add_business_days(trade_date, self.bond.settlement_days)

    def position(self, settle: date) -> Position:
        return position(self.bond, self.calendar, settle)

    @decimal_context
    def from_yield(self, settle: date, y: Decimal) -> Analytics:
        return analytics(self.position(settle), Decimal(y))

    @decimal_context
    def from_clean(self, settle: date, clean: Decimal) -> Analytics:
        pos = self.position(settle)
        y, it = solve_yield(pos, Decimal(clean) + pos.accrued)
        return analytics(pos, y, it)

    @decimal_context
    def from_dirty(self, settle: date, dirty: Decimal) -> Analytics:
        pos = self.position(settle)
        y, it = solve_yield(pos, Decimal(dirty))
        return analytics(pos, y, it)
