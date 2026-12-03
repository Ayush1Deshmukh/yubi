"""Curve bootstrapping, Z-spread and demand-elasticity estimation."""
from __future__ import annotations

import math
from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from bondengine import WEEKENDS_ONLY, BondPricer
from bondengine.curve import BootstrapInstrument, ZeroCurve, bootstrap, z_spread, _pv_on_curve
from bondengine.elasticity import ElasticityError, fit_demand, yield_elasticity_of_demand
from bondengine.synthetic import demand_observations

from .conftest import make_bond

REF = date(2026, 12, 3)


def _benchmarks():
    specs = [
        ("B1", "2025-06-15", "2027-06-15", "0.05"),
        ("B2", "2024-03-01", "2029-03-01", "0.06"),
        ("B3", "2023-09-10", "2033-09-10", "0.065"),
        ("B4", "2021-12-31", "2051-12-31", "0.07"),
    ]
    yields = ["0.055", "0.06", "0.064", "0.069"]
    out = []
    for (bid, iss, mat, c), y in zip(specs, yields):
        b = make_bond(bond_id=bid, issue_date=iss, maturity_date=mat, coupon_rate=c, day_count="30/360-US")
        p = BondPricer(b, WEEKENDS_ONLY)
        s = p.settlement_date(REF)
        out.append(BootstrapInstrument(b, WEEKENDS_ONLY, s, float(p.from_yield(s, Decimal(y)).dirty)))
    return out


def test_bootstrap_reprices_every_instrument():
    insts = _benchmarks()
    curve = bootstrap(REF, insts)
    for inst in insts:
        pos = BondPricer(inst.bond, WEEKENDS_ONLY).position(inst.settle)
        assert abs(_pv_on_curve(curve, pos) - inst.dirty) < 1e-8
        assert abs(z_spread(curve, pos, inst.dirty)) < 1e-9


def test_bootstrap_is_order_independent():
    insts = _benchmarks()
    c1 = bootstrap(REF, insts)
    c2 = bootstrap(REF, list(reversed(insts)))
    assert c1 == c2


def test_discount_factors_positive_and_decreasing_for_positive_rates():
    curve = bootstrap(REF, _benchmarks())
    ts = np.linspace(0.01, 40, 400)
    dfs = [curve.df(t) for t in ts]
    assert all(0 < d <= 1 for d in dfs) and all(b < a for a, b in zip(dfs, dfs[1:]))


def test_z_spread_roundtrip_and_sign():
    curve = bootstrap(REF, _benchmarks())
    risky = make_bond(bond_id="R", issue_date="2025-01-15", maturity_date="2031-01-15", coupon_rate="0.085")
    p = BondPricer(risky, WEEKENDS_ONLY)
    s = p.settlement_date(REF)
    pos = p.position(s)
    dirty_at_150 = _pv_on_curve(curve, pos, 0.015)
    assert abs(z_spread(curve, pos, dirty_at_150) - 0.015) < 1e-12
    assert z_spread(curve, pos, _pv_on_curve(curve, pos, -0.002)) < 0


def test_curve_validation():
    with pytest.raises(ValueError):
        ZeroCurve(REF, (1.0, 0.5), (0.05, 0.05))
    with pytest.raises(ValueError):
        ZeroCurve(REF, (), ())
    flat = ZeroCurve(REF, (1.0, 10.0), (0.05, 0.05))
    assert math.isclose(flat.df(5.0), math.exp(-0.25)) and flat.df(0) == 1.0
    assert math.isclose(flat.zero_rate(50), 0.05)


# ---- elasticity --------------------------------------------------------------------

def test_elasticity_recovers_truth_and_ci_coverage():
    covered, ests = 0, []
    trials = 300
    for seed in range(trials):
        rng = np.random.Generator(np.random.PCG64(seed))
        p, q = demand_observations(rng, 200, -12.0, 1500.0, 0.15)
        fit = fit_demand(p, q)
        ests.append(fit.elasticity)
        covered += fit.ci95_low <= -12.0 <= fit.ci95_high
    # unbiased, and the robust 95% interval has ~95% frequentist coverage
    assert abs(np.mean(ests) + 12.0) < 0.1
    assert 0.92 <= covered / trials <= 0.98


def test_clearing_price_inverts_demand_curve():
    rng = np.random.Generator(np.random.PCG64(1))
    fit = fit_demand(*demand_observations(rng, 300, -9.0, 800.0, 0.1))
    for qty in [200.0, 800.0, 3000.0]:
        assert math.isclose(fit.quantity_at(fit.clearing_price(qty)), qty, rel_tol=1e-12)
    # downward sloping: more size clears only at a lower price
    assert fit.clearing_price(3000.0) < fit.clearing_price(200.0)


def test_elasticity_input_validation():
    with pytest.raises(ElasticityError):
        fit_demand([100.0] * 50, list(range(1, 51)))  # no price variation
    with pytest.raises(ElasticityError):
        fit_demand([99.0, 100.0], [1.0, 2.0])  # too few
    with pytest.raises(ElasticityError):
        fit_demand([1.0, 2.0], [1.0])
    # non-finite / non-positive rows are filtered, not propagated
    rng = np.random.Generator(np.random.PCG64(3))
    p, q = demand_observations(rng, 100, -10.0, 1000.0, 0.1)
    p = np.append(p, [np.nan, -1.0, 100.0])
    q = np.append(q, [5.0, 5.0, 0.0])
    assert fit_demand(p, q).n == 100


def test_upward_sloping_demand_has_no_clearing_price():
    rng = np.random.Generator(np.random.PCG64(5))
    p, q = demand_observations(rng, 100, 3.0, 1000.0, 0.05)
    fit = fit_demand(p, q)
    with pytest.raises(ElasticityError):
        fit.clearing_price(100.0)


def test_yield_elasticity_chain_rule():
    a = BondPricer(make_bond(), WEEKENDS_ONLY).from_yield(date(2025, 1, 15), Decimal("0.05"))
    eps_y = yield_elasticity_of_demand(-10.0, float(a.yield_elasticity))
    assert eps_y > 0  # higher yield (lower price) -> more demand
    assert math.isclose(eps_y, 10.0 * float(a.modified_duration) * 0.05)
