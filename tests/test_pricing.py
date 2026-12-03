"""Pricing, accrued interest, yield solving and risk measures."""
from __future__ import annotations

from datetime import date
from decimal import Decimal, getcontext, localcontext

import pytest

from bondengine import SettlementError, WEEKENDS_ONLY, YieldSolveError
from bondengine.pricing import BondPricer, dirty_from_yield, solve_yield

from .conftest import make_bond, pricer

EPS = Decimal("1e-24")  # settlement amounts are fixed-point at 1e-24


def annuity_price(c: Decimal, y: Decimal, n: int, f: int, face: Decimal = Decimal(100)) -> Decimal:
    """Independent closed form for a bond on a coupon date."""
    with localcontext() as ctx:
        ctx.prec = 40
        v = 1 / (1 + y / f)
        cpn = face * c / f
        return cpn * (1 - v**n) / (y / f) + face * v**n


def test_par_bond_on_coupon_date_is_exactly_par():
    a = pricer().from_yield(date(2025, 1, 15), Decimal("0.05"))
    assert abs(a.dirty - 100) < EPS and a.accrued == 0


@pytest.mark.parametrize("y", ["0.0001", "0.03", "0.0731", "0.15", "0.40"])
@pytest.mark.parametrize("dc", ["ACT/ACT-ICMA", "30/360-US", "30E/360"])
def test_matches_closed_form_annuity(y, dc):
    # On a coupon date, every regular-period convention gives t_k = k exactly.
    p = pricer(day_count=dc, issue_date="2020-01-15", maturity_date="2030-01-15")
    a = p.from_yield(date(2025, 1, 15), Decimal(y))
    assert abs(a.dirty - annuity_price(Decimal("0.05"), Decimal(y), 10, 2)) <= Decimal("1e-24")


def test_zero_coupon_closed_form():
    p = pricer(coupon_rate="0", frequency=0, day_count="ACT/365F", issue_date="2024-01-01", maturity_date="2034-01-01")
    settle = date(2026, 6, 30)
    y = Decimal("0.07")
    t = Decimal((date(2034, 1, 1) - settle).days) / 365
    with localcontext() as ctx:
        ctx.prec = 34
        expected = 100 / (1 + y) ** t
    assert abs(p.from_yield(settle, y).dirty - expected) <= Decimal("1e-24")


def test_clean_plus_accrued_equals_dirty_exactly():
    p = pricer()
    for settle in [date(2025, 1, 15), date(2025, 3, 3), date(2025, 7, 14), date(2029, 12, 31)]:
        a = p.from_yield(settle, Decimal("0.0612"))
        assert a.clean + a.accrued == a.dirty


def test_accrued_interest_known_value():
    # 5% semi ACT/ACT-ICMA, 47 of 181 days into the period
    a = pricer().from_yield(date(2025, 3, 3), Decimal("0.05"))
    assert abs(a.accrued - Decimal("2.5") * Decimal(47) / Decimal(181)) < EPS


def test_accrued_monotone_within_period_and_resets():
    p = pricer()
    vals = [p.position(date(2025, 1, 15 + k)).accrued for k in range(0, 15)]
    assert vals[0] == 0 and all(b > a for a, b in zip(vals, vals[1:]))
    assert p.position(date(2025, 7, 15)).accrued == 0


def test_flow_on_settlement_date_belongs_to_seller():
    pos = pricer().position(date(2025, 7, 15))
    assert pos.flows[0].accrual_end == date(2026, 1, 15)


@pytest.mark.parametrize("settle", [date(2025, 1, 15), date(2025, 4, 30), date(2029, 7, 16)])
@pytest.mark.parametrize("y", ["-0.004", "0.0", "0.05", "0.2499", "1.5"])
def test_yield_roundtrip(settle, y):
    p = pricer()
    a = p.from_yield(settle, Decimal(y))
    b = p.from_clean(settle, a.clean)
    assert abs(b.ytm - Decimal(y)) < Decimal("1e-20")


def test_price_strictly_decreasing_and_convex_in_yield():
    pos = pricer().position(date(2026, 2, 3))
    ys = [Decimal(k) / 1000 for k in range(-20, 300, 7)]
    ps = [dirty_from_yield(pos, y) for y in ys]
    assert all(b < a for a, b in zip(ps, ps[1:]))
    assert all(ps[i - 1] + ps[i + 1] - 2 * ps[i] > 0 for i in range(1, len(ps) - 1))


def test_duration_and_convexity_match_finite_differences():
    p = pricer(maturity_date="2045-01-15", coupon_rate="0.0725")
    settle, y, h = date(2026, 5, 20), Decimal("0.068"), Decimal("1e-8")
    pos = p.position(settle)
    a = p.from_yield(settle, y)
    up, dn = dirty_from_yield(pos, y + h), dirty_from_yield(pos, y - h)
    fd_mod = -(up - dn) / (2 * h) / a.dirty
    fd_conv = (up + dn - 2 * a.dirty) / (h * h) / a.dirty
    assert abs(fd_mod - a.modified_duration) < Decimal("1e-12")
    assert abs(fd_conv - a.convexity) < Decimal("1e-5")
    assert abs(a.dv01 - a.modified_duration * a.dirty / 10000) < EPS
    assert a.yield_elasticity == -a.modified_duration * y


def test_zero_coupon_macaulay_equals_maturity():
    p = pricer(coupon_rate="0", frequency=0, day_count="ACT/365F", maturity_date="2035-01-15")
    settle = date(2025, 1, 15)
    a = p.from_yield(settle, Decimal("0.05"))
    assert abs(a.macaulay_duration - Decimal((date(2035, 1, 15) - settle).days) / 365) < Decimal("1e-28")


def test_pull_to_par_near_maturity():
    p = pricer()
    far = p.from_yield(date(2025, 1, 15), Decimal("0.30"))
    near = p.from_yield(date(2030, 1, 14), Decimal("0.30"))
    assert abs(far.clean - 100) > 40 and abs(near.clean - 100) < Decimal("0.1")


def test_ex_coupon_negative_accrued_and_coupon_dropped():
    p = pricer(ex_coupon_days=10)
    settle = date(2025, 7, 8)  # 7 days before 15-Jul
    pos = p.position(settle)
    assert pos.ex_coupon and pos.accrued < 0 and pos.flows[0].coupon == 0
    assert abs(pos.accrued + Decimal("2.5") * Decimal(7) / Decimal(181)) < EPS
    cum = p.position(date(2025, 7, 4))
    assert not cum.ex_coupon and cum.accrued > 0
    a = p.from_yield(settle, Decimal("0.05"))
    assert a.clean + a.accrued == a.dirty


def test_ex_coupon_on_final_period_keeps_principal():
    pos = pricer(ex_coupon_days=10).position(date(2030, 1, 10))
    assert pos.flows[-1].principal == 100 and pos.flows[-1].coupon == 0


def test_negative_yield_supported():
    a = pricer(coupon_rate="0.001", frequency=1, maturity_date="2030-01-15").from_yield(date(2025, 1, 15), Decimal("-0.005"))
    assert a.clean > 100


@pytest.mark.parametrize("settle", [date(2019, 12, 31), date(2030, 1, 15), date(2031, 1, 1)])
def test_settlement_outside_life_rejected(settle):
    with pytest.raises(SettlementError):
        pricer().position(settle)


@pytest.mark.parametrize("clean", ["-0.65", "-5", "1e9", "NaN"])
def test_unachievable_prices_raise(clean):
    with pytest.raises(YieldSolveError):
        pricer().from_clean(date(2025, 3, 3), Decimal(clean))


def test_solver_converges_for_extreme_long_monthly_bond():
    p = pricer(issue_date="2025-01-31", maturity_date="2075-01-31", frequency=12, day_count="ACT/365F", coupon_rate="0.11")
    settle = date(2026, 12, 4)
    for y in ["0.0001", "0.11", "0.95", "4.0"]:
        a = p.from_yield(settle, Decimal(y))
        b = p.from_dirty(settle, a.dirty)
        assert abs(b.ytm - Decimal(y)) < Decimal("1e-18") and b.iterations < 60


def test_global_decimal_context_is_not_used():
    """Callers mutating the global context must not change engine results."""
    p = pricer()
    ref = p.from_yield(date(2025, 3, 3), Decimal("0.061")).dirty
    old = getcontext().prec
    try:
        getcontext().prec = 5
        assert p.from_yield(date(2025, 3, 3), Decimal("0.061")).dirty == ref
    finally:
        getcontext().prec = old


def test_settlement_date_uses_calendar():
    from bondengine.holiday_calendar import HolidayCalendar

    b = make_bond(settlement_days=2)
    cal = HolidayCalendar("H", frozenset({date(2026, 12, 7)}))
    assert BondPricer(b, cal).settlement_date(date(2026, 12, 4)) == date(2026, 12, 9)
    assert BondPricer(b, WEEKENDS_ONLY).settlement_date(date(2026, 12, 4)) == date(2026, 12, 8)


def test_solve_yield_honours_guess_and_bracket():
    pos = pricer().position(date(2025, 3, 3))
    target = dirty_from_yield(pos, Decimal("0.0333"))
    y1, _ = solve_yield(pos, target, guess=Decimal("0.0334"))
    y2, _ = solve_yield(pos, target, guess=Decimal("9.9"))
    assert abs(y1 - Decimal("0.0333")) < Decimal("1e-25") and abs(y2 - Decimal("0.0333")) < Decimal("1e-25")
