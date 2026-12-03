"""Seeded synthetic data generator for stress / out-of-sample evaluation.

Produces a random bond universe spanning every supported convention, quotes
consistent with randomly drawn yields (so prices are achievable), a fraction of
deliberately adversarial quotes, and demand observations drawn from a known
constant-elasticity curve (so the estimator's recovery can be measured).
Everything derives from one ``numpy.random.Generator(PCG64(seed))``.
"""
from __future__ import annotations

import csv
import math
import json
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np

from .holiday_calendar import WEEKENDS_ONLY
from .conventions import DayCount
from .dates import add_months
from .pricing import BondPricer, PricingError
from .termsheet import Bond, TermSheetError

DAYCOUNTS = [d.value for d in DayCount]
FREQS = [1, 2, 4, 12, 0]
FREQ_P = [0.2, 0.45, 0.15, 0.05, 0.15]


def _random_bond(rng: np.random.Generator, i: int, trade_date: date) -> dict:
    freq = int(rng.choice(FREQS, p=FREQ_P))
    tenor_years = int(rng.integers(1, 31))
    age_months = int(rng.integers(0, 120))
    issue = add_months(trade_date, -age_months)
    issue = issue - timedelta(days=int(rng.integers(0, 28)))
    maturity = add_months(issue, tenor_years * 12)
    if rng.random() < 0.15:  # month-end maturities exercise the EOM rule
        maturity = add_months(date(maturity.year, maturity.month, 1), 1) - timedelta(days=1)
    while maturity <= trade_date + timedelta(days=10):
        maturity = add_months(maturity, 12)
    spec = {
        "bond_id": f"SYN{i:06d}",
        "issue_date": issue.isoformat(),
        "maturity_date": maturity.isoformat(),
        "coupon_rate": "0" if freq == 0 else str(Decimal(int(rng.integers(0, 1500))) / Decimal(10000)),
        "frequency": freq,
        "day_count": str(rng.choice(DAYCOUNTS)),
        "currency": "INR",
        "eom": bool(rng.random() < 0.7),
        "stub": "LONG_FRONT" if rng.random() < 0.2 else "SHORT_FRONT",
        "settlement_days": int(rng.integers(0, 3)),
        "ex_coupon_days": int(rng.choice([0, 0, 0, 7, 15])) if freq else 0,
    }
    if freq and rng.random() < 0.1:  # sinking fund: two amortisations on coupon dates
        months = 12 // freq
        n_periods = tenor_years * freq
        if n_periods >= 6:
            k1, k2 = n_periods // 3, 2 * n_periods // 3
            spec["amortization"] = [
                {"date": add_months(maturity, -k1 * months, spec["eom"]).isoformat(), "fraction": "0.25"},
                {"date": add_months(maturity, -k2 * months, spec["eom"]).isoformat(), "fraction": "0.25"},
            ]
    return spec


def base_curve(years: float) -> float:
    """Smooth Nelson-Siegel-style sovereign yield curve used to draw quotes."""
    return 0.055 + 0.015 * (1.0 - math.exp(-years / 5.0))


def generate(out_dir: Path, n: int, seed: int, trade_date: date, adversarial_rate: float = 0.05) -> dict:
    rng = np.random.Generator(np.random.PCG64(seed))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    as_of = datetime.combine(trade_date, datetime.min.time()).replace(hour=17)

    termsheets, quotes = [], []
    for i in range(n):
        spec = _random_bond(rng, i, trade_date)
        try:
            bond = Bond.from_dict(spec)
            pricer = BondPricer(bond, WEEKENDS_ONLY)
            settle = pricer.settlement_date(trade_date)
            years = (bond.maturity_date - trade_date).days / 365.0
            is_benchmark = rng.random() < 0.05
            spread = 0.0 if is_benchmark else float(rng.uniform(-0.01, 0.08))
            y = Decimal(repr(round(base_curve(years) + spread, 6)))
            clean = pricer.from_yield(settle, y).clean
        except (TermSheetError, PricingError):
            continue
        if is_benchmark:
            spec["benchmark"] = True
        termsheets.append(spec)
        half = Decimal(repr(round(float(clean) * float(rng.uniform(0.0002, 0.0025)), 6)))
        ts = as_of - timedelta(minutes=int(rng.integers(1, 600)))
        if rng.random() < 0.3:  # yield-quoted
            quotes.append([spec["bond_id"], ts.isoformat(), str(y + Decimal("0.0002")), str(y - Decimal("0.0002")), "YIELD", "SYN"])
        else:
            quotes.append([spec["bond_id"], ts.isoformat(), str(round(clean - half, 6)), str(round(clean + half, 6)), "PRICE", "SYN"])

    # adversarial injections
    n_adv = int(len(quotes) * adversarial_rate)
    for k in range(n_adv):
        base = quotes[int(rng.integers(0, len(quotes)))]
        kind = k % 6
        if kind == 0:
            quotes.append([base[0], base[1], "101.0", "99.0", "PRICE", "ADV-CROSSED"])
        elif kind == 1:
            quotes.append([base[0], (as_of - timedelta(days=9)).isoformat(), "99", "100", "PRICE", "ADV-STALE"])
        elif kind == 2:
            quotes.append([base[0], base[1], "NaN", "100", "PRICE", "ADV-NAN"])
        elif kind == 3:
            quotes.append([base[0], base[1], "-5", "-4", "PRICE", "ADV-NEG"])
        elif kind == 4:
            quotes.append([f"GHOST{k}", base[1], "99", "100", "PRICE", "ADV-UNKNOWN"])
        else:
            quotes.append([base[0], (as_of + timedelta(hours=2)).isoformat(), "99", "100", "PRICE", "ADV-FUTURE"])
    order = rng.permutation(len(quotes))
    quotes = [quotes[i] for i in order]

    (out_dir / "termsheets.json").write_text(json.dumps(termsheets, indent=1) + "\n")
    with open(out_dir / "quotes.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["bond_id", "timestamp", "bid", "ask", "quote_type", "source"])
        w.writerows(quotes)
    (out_dir / "config.json").write_text(
        json.dumps({"as_of": as_of.isoformat(), "trade_date": trade_date.isoformat(), "max_quote_age_hours": 24}, indent=1)
        + "\n"
    )
    return {"bonds": len(termsheets), "quotes": len(quotes), "adversarial": n_adv}


def demand_observations(
    rng: np.random.Generator, n: int, elasticity: float, q_at_par: float, noise: float
) -> tuple[np.ndarray, np.ndarray]:
    """Draw (price, quantity) from ln Q = a + eps ln P + u with heteroskedastic u."""
    prices = rng.uniform(96.0, 104.0, n)
    a = np.log(q_at_par) - elasticity * np.log(100.0)
    sigma = noise * (0.5 + (prices - 96.0) / 8.0)  # dispersion grows with price
    qty = np.exp(a + elasticity * np.log(prices) + rng.normal(0.0, 1.0, n) * sigma)
    return prices, qty
