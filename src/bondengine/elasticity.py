"""Price elasticity of demand for bonds.

Model (constant elasticity)::

    ln Q_i = a + eps * ln P_i + u_i

estimated by OLS with heteroskedasticity-robust (HC1 / White) standard errors,
because demand dispersion typically grows with size. ``eps`` is the price
elasticity of demand: a 1% higher price changes quantity demanded by eps %.

Bonds trade on yield, so we also map it through the pricing engine's
yield-elasticity of price ``E_y = (dP/P)/(dy/y) = -D_mod * y``::

    (dQ/Q)/(dy/y) = eps * E_y

and invert the fitted curve to find the clearing price for a target issue size
(``P* = exp((ln Q* - a)/eps)``), then the yield the engine assigns to that price.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

# two-sided 95% normal quantile; with n >= 30 the t-correction is < 4%
Z_95 = 1.959963984540054


class ElasticityError(ValueError):
    pass


@dataclass(frozen=True)
class DemandFit:
    n: int
    intercept: float
    elasticity: float
    se_hc1: float
    ci95_low: float
    ci95_high: float
    r2: float

    def quantity_at(self, price: float) -> float:
        return math.exp(self.intercept + self.elasticity * math.log(price))

    def clearing_price(self, target_quantity: float) -> float:
        if target_quantity <= 0:
            raise ElasticityError("target quantity must be positive")
        if self.elasticity >= 0:
            raise ElasticityError("non-negative elasticity: demand curve is not downward sloping")
        return math.exp((math.log(target_quantity) - self.intercept) / self.elasticity)

    def to_dict(self) -> dict:
        return asdict(self)


def fit_demand(prices: Sequence[float], quantities: Sequence[float]) -> DemandFit:
    p = np.asarray(prices, dtype=np.float64)
    qn = np.asarray(quantities, dtype=np.float64)
    if p.shape != qn.shape or p.ndim != 1:
        raise ElasticityError("prices and quantities must be equal-length 1-D sequences")
    mask = np.isfinite(p) & np.isfinite(qn) & (p > 0) & (qn > 0)
    p, qn = p[mask], qn[mask]
    n = p.size
    if n < 10:
        raise ElasticityError(f"need at least 10 valid observations, got {n}")
    x = np.log(p)
    y = np.log(qn)
    if np.ptp(x) < 1e-12:
        raise ElasticityError("no price variation: elasticity is unidentified")
    X = np.column_stack([np.ones(n), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    xtx_inv = np.linalg.inv(X.T @ X)
    meat = (X * resid[:, None] ** 2).T @ X
    cov = xtx_inv @ meat @ xtx_inv * (n / (n - 2))  # HC1 small-sample scaling
    se = float(math.sqrt(cov[1, 1]))
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((resid**2).sum()) / ss_tot if ss_tot > 0 else 0.0
    eps = float(beta[1])
    return DemandFit(n, float(beta[0]), eps, se, eps - Z_95 * se, eps + Z_95 * se, r2)


def yield_elasticity_of_demand(price_elasticity: float, yield_elasticity_of_price: float) -> float:
    """Chain rule: (dQ/Q)/(dy/y) = eps_P * (dP/P)/(dy/y)."""
    return price_elasticity * yield_elasticity_of_price
