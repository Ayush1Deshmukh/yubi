"""Zero curve: bootstrapping from benchmark bonds, interpolation, Z-spread.

Representation: pillars of (t_years, continuously-compounded zero rate) on an
ACT/365F clock from the valuation date. Interpolation is linear in ``r(t)*t``
(i.e. log-linear in discount factors => piecewise-flat instantaneous forwards),
with flat zero-rate extrapolation on both ends.

The curve runs in float64: its inputs (market quotes) carry ~6 significant
digits, so 34-digit arithmetic would add cost without information. Repricing
error of every bootstrap instrument is asserted < 1e-8 per 100 face in tests.
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Sequence

import numpy as np

from .holiday_calendar import HolidayCalendar
from .pricing import PricingError, position


def act365(start: date, end: date) -> float:
    return (end - start).days / 365.0


@dataclass(frozen=True)
class ZeroCurve:
    ref_date: date
    times: tuple[float, ...]
    rates: tuple[float, ...]
    currency: str = "INR"

    def __post_init__(self) -> None:
        if not self.times or len(self.times) != len(self.rates):
            raise ValueError("curve requires matching, non-empty pillars")
        if any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ValueError("curve pillars must be strictly increasing")
        if self.times[0] <= 0:
            raise ValueError("curve pillars must be at t > 0")

    def zero_rate(self, t: float) -> float:
        ts, rs = self.times, self.rates
        if t <= ts[0]:
            return rs[0]
        if t >= ts[-1]:
            return rs[-1]
        i = bisect.bisect_right(ts, t)
        t0, t1 = ts[i - 1], ts[i]
        w = (t - t0) / (t1 - t0)
        rt = (1 - w) * rs[i - 1] * t0 + w * rs[i] * t1
        return rt / t

    def df(self, t: float) -> float:
        if t <= 0:
            return 1.0
        return math.exp(-self.zero_rate(t) * t)

    def df_date(self, d: date) -> float:
        return self.df(act365(self.ref_date, d))


def _pv_on_curve(curve: ZeroCurve, pos, spread: float = 0.0) -> float:
    """Dirty value at ``pos.settle`` of the buyer's flows, discounted on ``curve`` + spread."""
    t_s = act365(curve.ref_date, pos.settle)
    df_s = curve.df(t_s) * math.exp(-spread * t_s)
    pv = 0.0
    for cf in pos.flows:
        t = act365(curve.ref_date, cf.payment_date)
        pv += float(cf.amount) * curve.df(t) * math.exp(-spread * t)
    return pv / df_s


def _bisect(fn, lo: float, hi: float, iters: int = 200) -> float:
    f_lo = fn(lo)
    if f_lo * fn(hi) > 0:
        raise PricingError("root not bracketed")
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        f_mid = fn(mid)
        if f_mid == 0 or hi - lo < 1e-16:
            return mid
        if (f_mid > 0) == (f_lo > 0):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class BootstrapInstrument:
    bond: object  # Bond
    calendar: HolidayCalendar
    settle: date
    dirty: float


def bootstrap(ref_date: date, instruments: Sequence[BootstrapInstrument], currency: str = "INR") -> ZeroCurve:
    """Sequential bootstrap: one pillar per instrument at its maturity.

    Each step solves a 1-D monotone problem (PV strictly decreasing in the new
    pillar rate) by bisection, so it cannot diverge. Instruments sharing a
    maturity with an earlier one are skipped (first by sort order wins).
    """
    insts = sorted(instruments, key=lambda i: (i.bond.maturity_date, i.bond.bond_id))
    times: list[float] = []
    rates: list[float] = []
    for inst in insts:
        pos = position(inst.bond, inst.calendar, inst.settle)
        # Pillar on the *adjusted* final payment date, not the contractual maturity:
        # if maturity falls on a holiday the last flow is paid later, and a pillar at
        # maturity would leave that flow in the next segment, so it would move when
        # later pillars are added and break exact repricing.
        t_mat = act365(ref_date, pos.flows[-1].payment_date)
        if times and t_mat <= times[-1] + 1e-12:
            continue

        def residual(r: float) -> float:
            c = ZeroCurve(ref_date, tuple(times + [t_mat]), tuple(rates + [r]), currency)
            return _pv_on_curve(c, pos) - inst.dirty

        r = _bisect(residual, -0.5, 2.0)
        times.append(t_mat)
        rates.append(r)
    if not times:
        raise PricingError(f"no instruments to bootstrap {currency} curve")
    return ZeroCurve(ref_date, tuple(times), tuple(rates), currency)


def z_spread(curve: ZeroCurve, pos, dirty: Decimal | float, tol: float = 1e-14) -> float:
    """Constant continuously-compounded spread over ``curve`` that reprices ``dirty``.

    V(z) = sum a_k DF_k exp(-z (t_k - t_s)) / DF_s is strictly decreasing and convex
    in z (all t_k > t_s), so a bracketed Newton converges unconditionally. Curve
    discount factors are computed once; each iteration is a single numpy pass.
    """
    target = float(dirty)
    t_s = act365(curve.ref_date, pos.settle)
    tau = np.array([act365(curve.ref_date, cf.payment_date) for cf in pos.flows]) - t_s
    w = np.array([float(cf.amount) * curve.df_date(cf.payment_date) for cf in pos.flows]) / curve.df(t_s)

    def value(z: float) -> tuple[float, float]:
        pv = w * np.exp(-z * tau)
        return float(pv.sum()), float(-(tau * pv).sum())

    lo, hi = -0.5, 5.0
    if not (value(hi)[0] <= target <= value(lo)[0]):
        raise PricingError(f"{pos.bond.bond_id}: Z-spread outside [{lo}, {hi}]")
    z = 0.0
    for _ in range(100):
        v, dv = value(z)
        err = v - target
        if abs(err) <= tol * target:
            return z
        if err > 0:
            lo = z
        else:
            hi = z
        nxt = z - err / dv if dv != 0 else 0.5 * (lo + hi)
        if not (lo < nxt < hi):
            nxt = 0.5 * (lo + hi)
        if abs(nxt - z) < 1e-16:
            return nxt
        z = nxt
    return z


KEY_TENORS = (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0)


def key_rate_durations(
    curve: ZeroCurve, pos, z: float = 0.0, tenors: Sequence[float] = KEY_TENORS
) -> list[tuple[float, float]]:
    """Ho (1992) key-rate durations, computed analytically.

    Key rate j shifts the zero curve by a tent function: 1 at tenor j, linear to
    0 at the neighbouring key tenors, flat beyond the first/last key. The tents
    sum to 1 at every t, so a joint +d on all key rates is a parallel shift and
    the KRDs sum *exactly* to the effective duration (asserted in tests).

    With pv_k = a_k DF_k / DF_s and tent weights T_j(t)::

        KRD_j = sum_k pv_k T_j(t_k) t_k / V  -  T_j(t_s) t_s

    one vectorised pass per bond: O(flows x keys), no re-pricing.
    """
    keys = np.asarray(tenors, dtype=np.float64)
    t_s = act365(curve.ref_date, pos.settle)
    tk = np.array([act365(curve.ref_date, cf.payment_date) for cf in pos.flows])
    amt = np.array([float(cf.amount) for cf in pos.flows])
    df = np.array([curve.df(t) for t in tk]) * np.exp(-z * tk)
    df_s = curve.df(t_s) * math.exp(-z * t_s)
    pv = amt * df / df_s
    value = float(pv.sum())
    eye = np.eye(keys.size)
    tents_k = np.stack([np.interp(tk, keys, eye[j]) for j in range(keys.size)], axis=1)  # (flows, keys)
    tents_s = np.array([np.interp(t_s, keys, eye[j]) for j in range(keys.size)])
    krd = (pv * tk) @ tents_k / value - tents_s * t_s
    return [(float(k), float(v)) for k, v in zip(keys, krd)]


def effective_duration(curve: ZeroCurve, pos, z: float = 0.0, bump: float = 1e-4) -> float:
    """Parallel zero-rate shift duration (equivalently, a bump of the spread)."""
    base = _pv_on_curve(curve, pos, z)
    return (_pv_on_curve(curve, pos, z - bump) - _pv_on_curve(curve, pos, z + bump)) / (2 * bump * base)
