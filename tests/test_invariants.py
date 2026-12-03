"""Property-based invariant verification over randomly generated term sheets.

Hypothesis explores the convention space (every day count x frequency x stub x
EOM x ex-coupon x amortisation x settlement date x yield) and shrinks any
counter-example to a minimal failing bond. These are the system's
non-negotiable invariants.
"""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import numpy as np
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from bondengine import WEEKENDS_ONLY, Bond, BondPricer, TermSheetError
from bondengine.cashflows import build_cashflows
from bondengine.conventions import DayCount
from bondengine.dates import add_months
from bondengine.pricing import dirty_from_yield
from bondengine.vectorized import BatchBook, CashflowMatrix, dirty_prices, solve_yields

SETTINGS = settings(max_examples=250, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@st.composite
def bonds(draw):
    freq = draw(st.sampled_from([0, 1, 2, 4, 12]))
    issue = draw(st.dates(min_value=date(2000, 1, 1), max_value=date(2030, 12, 31)))
    tenor_m = draw(st.integers(min_value=3, max_value=30 * 12 if freq != 12 else 15 * 12))
    eom = draw(st.booleans())
    maturity = add_months(issue, tenor_m) + timedelta(days=draw(st.integers(0, 40)))
    spec = {
        "bond_id": "H",
        "issue_date": issue.isoformat(),
        "maturity_date": maturity.isoformat(),
        "coupon_rate": "0" if freq == 0 else str(Decimal(draw(st.integers(0, 2000))) / 10000),
        "frequency": freq,
        "day_count": draw(st.sampled_from([d.value for d in DayCount])),
        "eom": eom,
        "stub": draw(st.sampled_from(["SHORT_FRONT", "LONG_FRONT"])),
        "ex_coupon_days": draw(st.sampled_from([0, 0, 7, 15])) if freq else 0,
    }
    if freq and tenor_m >= 36 and draw(st.booleans()):
        m = 12 // freq
        spec["amortization"] = [{"date": add_months(maturity, -m * (tenor_m // (2 * m)), eom).isoformat(), "fraction": "0.4"}]
    try:
        bond = Bond.from_dict(spec)
        build_cashflows(bond, WEEKENDS_ONLY)
    except TermSheetError:
        assume(False)
    frac = draw(st.floats(min_value=0.0, max_value=0.999))
    settle = bond.issue_date + timedelta(days=int((bond.maturity_date - bond.issue_date).days * frac))
    assume(bond.issue_date <= settle < bond.maturity_date)
    return bond, settle


yields = st.decimals(min_value=Decimal("-0.02"), max_value=Decimal("0.60"), places=6)


@SETTINGS
@given(bonds(), yields)
def test_price_yield_roundtrip(bs, y):
    bond, settle = bs
    p = BondPricer(bond, WEEKENDS_ONLY)
    a = p.from_yield(settle, y)
    b = p.from_clean(settle, a.clean)
    assert abs(b.ytm - y) < Decimal("1e-18")


@SETTINGS
@given(bonds(), yields)
def test_dirty_equals_clean_plus_accrued_exactly(bs, y):
    bond, settle = bs
    a = BondPricer(bond, WEEKENDS_ONLY).from_yield(settle, y)
    assert a.clean + a.accrued == a.dirty


@SETTINGS
@given(bonds(), yields, st.decimals(min_value=Decimal("0.00001"), max_value=Decimal("0.05"), places=5))
def test_price_strictly_decreasing_in_yield(bs, y, dy):
    bond, settle = bs
    pos = BondPricer(bond, WEEKENDS_ONLY).position(settle)
    assert dirty_from_yield(pos, y + dy) < dirty_from_yield(pos, y)


@SETTINGS
@given(bonds(), yields)
def test_risk_measures_sane(bs, y):
    bond, settle = bs
    a = BondPricer(bond, WEEKENDS_ONLY).from_yield(settle, y)
    years_left = Decimal((bond.maturity_date - settle).days) / Decimal(365)
    assert a.dirty > 0 and a.convexity > 0 and a.dv01 > 0
    # Macaulay duration is a PV-weighted average time: bounded by the last flow
    assert 0 < a.macaulay_duration <= years_left * Decimal("1.0151") + Decimal("0.01")


@SETTINGS
@given(bonds())
def test_principal_conservation(bs):
    bond, _ = bs
    cf = build_cashflows(bond, WEEKENDS_ONLY)
    assert sum(c.principal for c in cf) == bond.face
    assert all(c.coupon >= 0 for c in cf)
    assert all(a.accrual_end == b.accrual_start for a, b in zip(cf, cf[1:]))
    assert cf[0].accrual_start == bond.issue_date and cf[-1].accrual_end == bond.maturity_date


@SETTINGS
@given(bonds())
def test_period_times_strictly_increasing(bs):
    bond, settle = bs
    pos = BondPricer(bond, WEEKENDS_ONLY).position(settle)
    assert pos.times[0] >= 0 and all(b > a for a, b in zip(pos.times, pos.times[1:]))
    # accrued never exceeds one full coupon of the current period
    assert abs(pos.accrued) <= pos.current.coupon + Decimal("1e-24")


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(st.tuples(bonds(), yields), min_size=1, max_size=12))
def test_vectorised_engine_parity_with_decimal(items):
    positions, ys = [], []
    for (bond, settle), y in items:
        positions.append(BondPricer(bond, WEEKENDS_ONLY).position(settle))
        ys.append(y)
    ref = np.array([float(dirty_from_yield(p, y)) for p, y in zip(positions, ys)])
    yv = np.array([float(y) for y in ys])
    cfm = CashflowMatrix.from_positions(positions)
    got = dirty_prices(cfm, yv)
    assert np.all(np.abs(got - ref) <= 1e-9 * np.maximum(1.0, ref))
    book = BatchBook(positions, bucket_size=3)
    assert np.array_equal(book.dirty_prices(yv), book.dirty_prices(yv))
    assert np.all(np.abs(book.dirty_prices(yv) - ref) <= 1e-9 * np.maximum(1.0, ref))
    ysol, _ = solve_yields(cfm, ref)
    ok = np.isfinite(ysol)
    assert np.all(np.abs(ysol[ok] - yv[ok]) <= 1e-9)
    # anything the float engine declares infeasible must be outside its bracket [-0.5f, 10]
    assert np.all(ok | (yv < -0.5 * cfm.freq))


@SETTINGS
@given(bonds(), yields)
def test_determinism_bitwise(bs, y):
    bond, settle = bs
    p1 = BondPricer(bond, WEEKENDS_ONLY).from_yield(settle, y)
    build_cashflows.cache_clear()
    p2 = BondPricer(Bond.from_dict(bond.to_dict()), WEEKENDS_ONLY).from_yield(settle, y)
    assert p1 == p2


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(st.tuples(bonds(), yields), min_size=2, max_size=10))
def test_bucketed_book_solve_and_grid_match_single_matrix(items):
    positions = [BondPricer(b, WEEKENDS_ONLY).position(s) for (b, s), _ in items]
    yv = np.array([float(y) for _, y in items])
    single = CashflowMatrix.from_positions(positions)
    book = BatchBook(positions, bucket_size=2)  # forces several buckets + reordering
    target = dirty_prices(single, yv)
    y_book, _ = book.solve_yields(target)
    y_single, _ = solve_yields(single, target)
    assert np.allclose(y_book, y_single, atol=1e-10, equal_nan=True)
    shifts = np.array([-100.0, 0.0, 100.0])
    grid = book.scenario_grid(yv, shifts)
    assert np.allclose(grid[:, 1], target, rtol=1e-12)
    assert np.all(grid[:, 0] > grid[:, 1]) and np.all(grid[:, 1] > grid[:, 2])  # price falls as yield rises
