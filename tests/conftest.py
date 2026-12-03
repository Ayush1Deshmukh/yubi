from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import decimal

import pytest

# Expected values in tests are computed with plain Decimal arithmetic; give it the
# engine's precision so test-side rounding never masquerades as an engine error.
decimal.getcontext().prec = 34

from bondengine import Bond, BondPricer, WEEKENDS_ONLY

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"


def make_bond(**overrides) -> Bond:
    spec = {
        "bond_id": "T",
        "issue_date": "2020-01-15",
        "maturity_date": "2030-01-15",
        "coupon_rate": "0.05",
        "frequency": 2,
        "day_count": "ACT/ACT-ICMA",
    }
    spec.update(overrides)
    return Bond.from_dict(spec)


def pricer(**overrides) -> BondPricer:
    return BondPricer(make_bond(**overrides), WEEKENDS_ONLY)


@pytest.fixture
def sample_dir() -> Path:
    return SAMPLE


D = Decimal
d = date
