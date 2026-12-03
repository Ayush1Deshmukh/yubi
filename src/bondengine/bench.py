"""Reproducible micro/macro benchmarks. Results go to stdout and bench.json.

Timings are environment-dependent and are therefore kept OUT of the hashed
pipeline outputs; the parity numbers are deterministic.
"""
from __future__ import annotations

import json
import os
import platform
import time
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np

from .holiday_calendar import WEEKENDS_ONLY
from .cashflows import build_cashflows
from .pricing import BondPricer, PricingError, analytics, dirty_from_yield, solve_yield
from .synthetic import _random_bond
from .termsheet import Bond, TermSheetError
from .vectorized import BatchBook, CashflowMatrix, dirty_prices


def _pct(xs: list[float], p: float) -> float:
    return float(np.percentile(np.asarray(xs), p))


def run_bench(n: int = 5000, seed: int = 7, trade_date: date = date(2026, 12, 3), scenarios: int = 101) -> dict:
    rng = np.random.Generator(np.random.PCG64(seed))
    bonds = []
    i = 0
    while len(bonds) < n:
        try:
            bonds.append(Bond.from_dict(_random_bond(rng, i, trade_date)))
        except TermSheetError:
            pass
        i += 1

    # 1. schedule + cash-flow generation (Decimal), cold cache
    build_cashflows.cache_clear()
    t0 = time.perf_counter()
    positions = []
    for b in bonds:
        try:
            pricer = BondPricer(b, WEEKENDS_ONLY)
            positions.append(pricer.position(pricer.settlement_date(trade_date)))
        except PricingError:
            pass
    t_cf = time.perf_counter() - t0
    n_pos = len(positions)

    yields = [Decimal(repr(round(float(v), 6))) for v in rng.uniform(0.0, 0.15, n_pos)]
    dirty = [dirty_from_yield(p, y) for p, y in zip(positions, yields)]

    # 2. Decimal price->yield latency (settlement-grade path)
    lat_solve = []
    for p, d in zip(positions, dirty):
        s = time.perf_counter()
        solve_yield(p, d)
        lat_solve.append((time.perf_counter() - s) * 1e6)
    # 3. Decimal full analytics latency
    lat_an = []
    for p, y in zip(positions[:2000], yields[:2000]):
        s = time.perf_counter()
        analytics(p, y)
        lat_an.append((time.perf_counter() - s) * 1e6)

    # 4. vectorised engine (flow-count bucketed)
    book = BatchBook(positions)
    yv = np.array([float(y) for y in yields])
    dv = np.array([float(d) for d in dirty])
    reps = 20
    s = time.perf_counter()
    for _ in range(reps):
        pv = book.dirty_prices(yv)
    t_vec_price = (time.perf_counter() - s) / reps
    s = time.perf_counter()
    ysol, iters = book.solve_yields(dv)
    t_vec_solve = time.perf_counter() - s
    shifts = np.linspace(-500, 500, scenarios)
    s = time.perf_counter()
    grid = book.scenario_grid(yv, shifts)
    t_grid = time.perf_counter() - s

    # baseline: one dense matrix padded to the longest bond
    dense = CashflowMatrix.from_positions(positions)
    s = time.perf_counter()
    for _ in range(reps):
        dirty_prices(dense, yv)
    t_dense = (time.perf_counter() - s) / reps

    faces = np.array([float(p.bond.face) for p in positions])
    price_parity = float(np.max(np.abs(pv - dv) / faces * 100))
    yield_parity = float(np.nanmax(np.abs(ysol - yv)))
    mono_ok = bool(np.all(np.diff(grid, axis=1) < 0))
    true_cells = sum(len(p.flows) for p in positions)

    total_decimal_solve_s = sum(lat_solve) / 1e6
    out = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "machine": platform.machine(),
            "system": platform.system(),
            "cpu_count": os.cpu_count(),
        },
        "params": {"n_bonds": n_pos, "seed": seed, "trade_date": trade_date.isoformat(), "scenarios": scenarios,
                   "max_flows_per_bond": int(dense.amounts.shape[1])},
        "cashflow_build": {"total_s": round(t_cf, 4), "per_bond_us": round(t_cf / n_pos * 1e6, 2)},
        "decimal_yield_solve_us": {"p50": round(_pct(lat_solve, 50), 2), "p95": round(_pct(lat_solve, 95), 2),
                                   "p99": round(_pct(lat_solve, 99), 2), "max": round(max(lat_solve), 2),
                                   "throughput_per_s": round(n_pos / total_decimal_solve_s, 1)},
        "decimal_analytics_us": {"p50": round(_pct(lat_an, 50), 2), "p99": round(_pct(lat_an, 99), 2)},
        "vectorized": {
            "price_batch_ms": round(t_vec_price * 1e3, 3),
            "prices_per_s": round(n_pos / t_vec_price, 0),
            "yield_solve_batch_ms": round(t_vec_solve * 1e3, 3),
            "yield_solve_iterations": iters,
            "yields_per_s": round(n_pos / t_vec_solve, 0),
            "scenario_grid_ms": round(t_grid * 1e3, 3),
            "scenario_prices_per_s": round(n_pos * scenarios / t_grid, 0),
            "speedup_vs_decimal_solve": round(total_decimal_solve_s / t_vec_solve, 1),
            "dense_price_batch_ms": round(t_dense * 1e3, 3),
            "bucketing_speedup": round(t_dense / t_vec_price, 2),
            "padding_overhead_dense": round(dense.amounts.size / true_cells, 2),
            "padding_overhead_bucketed": round(book.padded_cells / true_cells, 3),
        },
        "parity": {"max_abs_price_diff_per_100": price_parity, "max_abs_yield_diff": yield_parity,
                   "grid_strictly_monotone": mono_ok},
    }
    return out


def main(out: Path, n: int, seed: int) -> dict:
    res = run_bench(n=n, seed=seed)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    return res
