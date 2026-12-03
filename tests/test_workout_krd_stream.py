"""Callable bonds (yield-to-worst), key-rate durations and live tick replay."""
from __future__ import annotations

import math
from datetime import date, datetime
from decimal import Decimal

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bondengine import WEEKENDS_ONLY, Bond, BondPricer, TermSheetError
from bondengine.curve import KEY_TENORS, ZeroCurve, act365, effective_duration, key_rate_durations
from bondengine.dates import add_months
from bondengine.holiday_calendar import CalendarRegistry
from bondengine.market_data import Reject, Rejection, ValidationConfig
from bondengine.stream import LiveBook, synthetic_tape
from bondengine.workout import price_from_ytw, workout_bonds, yield_to_worst

from .conftest import make_bond

SETTLE = date(2026, 12, 4)


def callable_bond(**kw) -> Bond:
    spec = dict(
        bond_id="C", issue_date="2025-11-15", maturity_date="2035-11-15", coupon_rate="0.08",
        frequency=2, day_count="30/360-US",
        call_schedule=[{"date": "2028-11-15", "price": "101"}, {"date": "2030-11-15", "price": "100"}],
    )
    spec.update(kw)
    return make_bond(**spec)


# ---- yield to worst ------------------------------------------------------------------

def test_premium_bond_worst_is_call_discount_bond_worst_is_maturity():
    b = callable_bond()
    prem, _ = yield_to_worst(b, WEEKENDS_ONLY, SETTLE, Decimal("108"))
    disc, _ = yield_to_worst(b, WEEKENDS_ONLY, SETTLE, Decimal("92"))
    assert prem.kind == "CALL" and disc.kind == "MATURITY"
    ytm = BondPricer(b, WEEKENDS_ONLY).from_clean(SETTLE, Decimal("108")).ytm
    assert prem.analytics.ytm < ytm


def test_workout_cashflows_are_a_prefix_and_share_accrued():
    b = callable_bond()
    full = BondPricer(b, WEEKENDS_ONLY).position(SETTLE)
    for kind, wdate, red, wb in workout_bonds(b, WEEKENDS_ONLY, SETTLE):
        pos = BondPricer(wb, WEEKENDS_ONLY).position(SETTLE)
        assert pos.accrued == full.accrued
        assert [f.coupon for f in pos.flows[:-1]] == [f.coupon for f in full.flows[: len(pos.flows) - 1]]
        assert pos.flows[-1].principal == red  # face 100: redemption per 100 == cash


def test_past_calls_ignored():
    b = callable_bond(call_schedule=[{"date": "2026-05-15", "price": "100"}, {"date": "2030-11-15", "price": "100"}])
    kinds = [w[1] for w in workout_bonds(b, WEEKENDS_ONLY, SETTLE)]
    assert date(2026, 5, 15) not in kinds and date(2030, 11, 15) in kinds


def test_call_off_coupon_grid_rejected():
    b = callable_bond(call_schedule=[{"date": "2029-01-01", "price": "100"}])
    with pytest.raises(TermSheetError):
        workout_bonds(b, WEEKENDS_ONLY, SETTLE)


@pytest.mark.parametrize(
    "sched,extra",
    [
        ([{"date": "2036-01-01", "price": "100"}], {}),
        ([{"date": "2030-11-15", "price": "0"}], {}),
        ([{"date": "2030-11-15", "price": "100"}, {"date": "2028-11-15", "price": "100"}], {}),
        ([{"date": "2030-11-15", "price": "100"}], {"benchmark": True}),
        ("not-a-list", {}),
    ],
)
def test_invalid_call_schedules(sched, extra):
    with pytest.raises(TermSheetError):
        callable_bond(call_schedule=sched, **extra)


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    st.integers(1, 40),  # coupon in 25bp steps
    st.sampled_from([1, 2, 4]),
    st.integers(2, 25),  # years to maturity
    st.decimals(min_value=Decimal("60"), max_value=Decimal("130"), places=3),
    st.decimals(min_value=Decimal("95"), max_value=Decimal("105"), places=2),
)
def test_ytw_properties(c, freq, years, clean, call_px):
    mat = add_months(date(2026, 6, 15), 12 * years)
    calls = [add_months(mat, -12 * k) for k in range(1, years) if add_months(mat, -12 * k) > SETTLE][:4]
    b = make_bond(
        bond_id="P", issue_date="2025-06-15", maturity_date=mat.isoformat(), coupon_rate=str(Decimal(c) / 400),
        frequency=freq, day_count="ACT/ACT-ICMA",
        call_schedule=[{"date": d.isoformat(), "price": str(call_px)} for d in sorted(calls)],
    )
    worst, allw = yield_to_worst(b, WEEKENDS_ONLY, SETTLE, clean)
    ytm = next(w for w in allw if w.kind == "MATURITY").analytics.ytm
    assert worst.analytics.ytm <= ytm  # a call can only hurt the investor
    # exact inverse: the price implied by a YTW quote has that YTW
    px, _ = price_from_ytw(b, WEEKENDS_ONLY, SETTLE, worst.analytics.ytm)
    assert abs(px.analytics.clean - clean) < Decimal("1e-15")
    again, _ = yield_to_worst(b, WEEKENDS_ONLY, SETTLE, px.analytics.clean)
    assert abs(again.analytics.ytm - worst.analytics.ytm) < Decimal("1e-18")


# ---- key-rate durations ----------------------------------------------------------------

CURVE = ZeroCurve(date(2026, 12, 3), (0.5, 2.0, 5.0, 10.0, 30.0), (0.055, 0.059, 0.063, 0.067, 0.071))


def _bumped_value(pos, z, key_j, d):
    """Independent oracle: reprice with the zero curve shifted by d * tent_j(t)."""
    keys = np.asarray(KEY_TENORS)
    tent = lambda t: float(np.interp(t, keys, np.eye(keys.size)[key_j]))  # noqa: E731
    def df(t):
        return math.exp(-(CURVE.zero_rate(t) + z + d * tent(t)) * t)
    t_s = act365(CURVE.ref_date, pos.settle)
    return sum(float(cf.amount) * df(act365(CURVE.ref_date, cf.payment_date)) for cf in pos.flows) / df(t_s)


@pytest.mark.parametrize("mat", ["2028-03-15", "2033-09-30", "2056-01-15"])
def test_krd_matches_bump_and_reprice_and_sums_to_duration(mat):
    pos = BondPricer(make_bond(issue_date="2025-03-15", maturity_date=mat, coupon_rate="0.07"), WEEKENDS_ONLY).position(SETTLE)
    z = 0.012
    krd = key_rate_durations(CURVE, pos, z)
    v0 = _bumped_value(pos, z, 0, 0.0)
    h = 1e-5
    for j, (_, k) in enumerate(krd):
        fd = (_bumped_value(pos, z, j, -h) - _bumped_value(pos, z, j, h)) / (2 * h * v0)
        assert abs(fd - k) < 1e-6
    assert abs(sum(k for _, k in krd) - effective_duration(CURVE, pos, z, bump=1e-6)) < 1e-6
    assert all(k >= -1e-12 for _, k in krd)  # positive flows: no negative exposures


# ---- live replay -------------------------------------------------------------------------

def _universe():
    bonds = {}
    for i, (mat, cpn) in enumerate([("2029-01-15", "0.06"), ("2031-07-15", "0.07"), ("2045-01-15", "0.075")]):
        b = make_bond(bond_id=f"L{i}", issue_date="2024-01-15", maturity_date=mat, coupon_rate=cpn)
        bonds[b.bond_id] = b
    return bonds


AS_OF = datetime(2026, 12, 3, 17, 0)


def test_tape_is_deterministic_and_replay_matches_batch_pricing():
    bonds, cals = _universe(), CalendarRegistry()
    t1 = synthetic_tape(bonds, cals, date(2026, 12, 3), AS_OF, 400, seed=5)
    t2 = synthetic_tape(bonds, cals, date(2026, 12, 3), AS_OF, 400, seed=5)
    assert t1 == t2
    warm = LiveBook(bonds, cals, date(2026, 12, 3), ValidationConfig(as_of=AS_OF))
    cold = LiveBook(bonds, cals, date(2026, 12, 3), ValidationConfig(as_of=AS_OF), warm_start=False)
    warm.replay(t1)
    cold.replay(t1)
    assert warm.stats.accepted == cold.stats.accepted and warm.stats.rejected == cold.stats.rejected
    assert np.mean(warm.stats.iterations) < np.mean(cold.stats.iterations)
    for bid, st_w in warm.state.items():
        # warm start changes the path, never the answer
        assert abs(st_w.last_yield - cold.state[bid].last_yield) < Decimal("1e-18")
        last = [r for r in t1 if r["bond_id"] == bid and r["source"] == "TAPE"][-1]
        mid = (Decimal(last["bid"]) + Decimal(last["ask"])) / 2
        ref = BondPricer(bonds[bid], WEEKENDS_ONLY).from_clean(date(2026, 12, 4), mid)
        assert abs(ref.ytm - st_w.last_yield) < Decimal("1e-18")


def test_out_of_order_and_bad_ticks_rejected_without_state_change():
    bonds, cals = _universe(), CalendarRegistry()
    book = LiveBook(bonds, cals, date(2026, 12, 3), ValidationConfig(as_of=AS_OF))
    tick = {"bond_id": "L0", "timestamp": "2026-12-03T15:00:00", "bid": "101.0", "ask": "101.1",
            "quote_type": "PRICE", "source": "X"}
    first = book.on_tick(1, tick)
    late = book.on_tick(2, dict(tick, timestamp="2026-12-03T14:00:00", bid="90", ask="90.1"))
    crossed = book.on_tick(3, dict(tick, timestamp="2026-12-03T16:00:00", bid="102", ask="101"))
    assert not isinstance(first, Rejection)
    assert isinstance(late, Rejection) and late.reason is Reject.SUPERSEDED
    assert isinstance(crossed, Rejection) and crossed.reason is Reject.CROSSED
    assert book.state["L0"].last == first  # rejected ticks never mutate state
