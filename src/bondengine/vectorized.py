"""High-throughput float64 batch engine (NumPy).

The Decimal engine is the source of truth for a single settlement-grade price.
For portfolio-scale work (re-pricing 10^4-10^5 bonds under 10^2 scenarios,
solving thousands of yields per tick) we pack the *same* cash flows and
period-times into dense, zero-padded matrices and evaluate with SIMD kernels.

Ragged books (a 1y bond has 2 flows, a 30y monthly bond 360) would waste most
of a single padded matrix, so ``BatchBook`` sorts bonds by flow count and splits
them into buckets, each padded only to its own maximum: memory and FLOPs then
track the true number of flows rather than ``n_bonds * max_flows``.

Schedule generation stays in the Decimal engine (done once per bond/settle and
memoised), so both paths share identical cash flows; tests assert price parity
with the Decimal engine to < 1e-9 per 100 face.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .pricing import Position

F_LO = -0.5  # lower yield bound as a multiple of f (keeps exp() finite in float64)
Y_HI = 10.0
DEFAULT_BUCKET = 256


@dataclass(frozen=True)
class CashflowMatrix:
    bond_ids: tuple[str, ...]
    amounts: np.ndarray  # (n, m) zero-padded
    times: np.ndarray  # (n, m) in compounding periods, zero-padded
    freq: np.ndarray  # (n,)
    accrued: np.ndarray  # (n,)
    principal: np.ndarray  # (n,) total remaining principal (for initial guesses)
    coupons: np.ndarray  # (n,) total remaining coupons

    @classmethod
    def from_positions(cls, positions: Sequence[Position]) -> "CashflowMatrix":
        n = len(positions)
        m = max((len(p.flows) for p in positions), default=0)
        amounts = np.zeros((n, m), dtype=np.float64)
        times = np.zeros((n, m), dtype=np.float64)
        principal = np.zeros(n)
        coupons = np.zeros(n)
        for i, p in enumerate(positions):
            k = len(p.flows)
            amounts[i, :k] = [float(cf.amount) for cf in p.flows]
            times[i, :k] = [float(t) for t in p.times]
            principal[i] = float(sum(cf.principal for cf in p.flows))
            coupons[i] = float(sum(cf.coupon for cf in p.flows))
        freq = np.array([p.f for p in positions], dtype=np.float64)
        accrued = np.array([float(p.accrued) for p in positions], dtype=np.float64)
        return cls(tuple(p.bond.bond_id for p in positions), amounts, times, freq, accrued, principal, coupons)

    def __len__(self) -> int:
        return len(self.bond_ids)

    @property
    def years(self) -> np.ndarray:
        return self.times.max(axis=1) / self.freq


def price_and_derivative(cfm: CashflowMatrix, yields: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dirty price and dP/dy for one yield per bond (shape (n,))."""
    base = 1.0 + yields / cfm.freq
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        log_base = np.log(base)
        pv = cfm.amounts * np.exp(-cfm.times * log_base[:, None])
    price = pv.sum(axis=1)
    deriv = -(cfm.times * pv).sum(axis=1) / (cfm.freq * base)
    return price, deriv


def dirty_prices(cfm: CashflowMatrix, yields: np.ndarray) -> np.ndarray:
    return price_and_derivative(cfm, np.asarray(yields, dtype=np.float64))[0]


def scenario_grid(cfm: CashflowMatrix, base_yields: np.ndarray, shifts_bp: np.ndarray) -> np.ndarray:
    """Dirty prices for every bond under every parallel yield shift -> (n, s)."""
    out = np.empty((len(cfm), shifts_bp.size), dtype=np.float64)
    for j, s in enumerate(shifts_bp):
        out[:, j] = dirty_prices(cfm, base_yields + s * 1e-4)
    return out


def solve_yields(
    cfm: CashflowMatrix, target_dirty: np.ndarray, rtol: float = 1e-13, max_iter: int = 100
) -> tuple[np.ndarray, int]:
    """Vectorised safeguarded Newton; NaN where the price is unattainable.

    Converged when the step is below ``rtol`` or the price residual is below
    ``rtol`` relative to price -- the latter matters in float64 because long
    bonds' 300-term sums carry ~1e-14 relative noise, so a pure step criterion
    can bounce in the last ulps and never trigger.
    """
    target = np.asarray(target_dirty, dtype=np.float64)
    lo = F_LO * cfm.freq
    hi = np.full_like(lo, Y_HI)
    p_lo = dirty_prices(cfm, lo)
    p_hi = dirty_prices(cfm, hi)
    feasible = (target > 0) & (p_hi <= target) & (target <= p_lo)
    years = np.maximum(cfm.years, 1e-6)
    clean = target - cfm.accrued
    with np.errstate(divide="ignore", invalid="ignore"):
        x = (cfm.coupons / years + (cfm.principal - clean) / years) / ((cfm.principal + clean) / 2)
    x = np.where(np.isfinite(x), np.clip(x, -0.2, 2.0), 0.05)
    x = np.clip(x, lo + 1e-9, hi - 1e-9)
    it = 0
    for it in range(1, max_iter + 1):
        p, dp = price_and_derivative(cfm, x)
        err = p - target
        # Residual convergence must freeze x *before* the bracket update: once x is
        # the root to within float noise, the Newton step is ~0, so nxt == x == lo
        # and the bracket guard below would wrongly bisect it away.
        at_root = np.abs(err) <= rtol * np.abs(target)
        lo = np.where(err > 0, x, lo)
        hi = np.where(err <= 0, x, hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            nxt = x - err / dp
        bad = ~np.isfinite(nxt) | (nxt <= lo) | (nxt >= hi)
        nxt = np.where(at_root, x, np.where(bad, 0.5 * (lo + hi), nxt))
        done = at_root | (np.abs(nxt - x) <= rtol * (1.0 + np.abs(x)))
        x = nxt
        if np.all(done | ~feasible):
            break
    return np.where(feasible, x, np.nan), it


class BatchBook:
    """Flow-count-bucketed collection of ``CashflowMatrix`` objects."""

    def __init__(self, positions: Sequence[Position], bucket_size: int = DEFAULT_BUCKET):
        order = sorted(range(len(positions)), key=lambda i: (len(positions[i].flows), i))
        self.n = len(positions)
        self.buckets: list[tuple[np.ndarray, CashflowMatrix]] = []
        for s in range(0, len(order), bucket_size):
            idx = np.array(order[s : s + bucket_size], dtype=np.int64)
            self.buckets.append((idx, CashflowMatrix.from_positions([positions[i] for i in idx])))

    @property
    def padded_cells(self) -> int:
        return sum(c.amounts.size for _, c in self.buckets)

    def dirty_prices(self, yields: np.ndarray) -> np.ndarray:
        out = np.empty(self.n)
        for idx, cfm in self.buckets:
            out[idx] = dirty_prices(cfm, yields[idx])
        return out

    def solve_yields(self, target_dirty: np.ndarray) -> tuple[np.ndarray, int]:
        out = np.empty(self.n)
        worst = 0
        for idx, cfm in self.buckets:
            out[idx], it = solve_yields(cfm, target_dirty[idx])
            worst = max(worst, it)
        return out, worst

    def scenario_grid(self, base_yields: np.ndarray, shifts_bp: np.ndarray) -> np.ndarray:
        out = np.empty((self.n, shifts_bp.size))
        for idx, cfm in self.buckets:
            out[idx] = scenario_grid(cfm, base_yields[idx], shifts_bp)
        return out
