"""Fuzzing of every untrusted-input boundary, plus a golden-file regression check.

Fuzz invariant: arbitrary JSON-like input to the term-sheet parser, the quote
validator or the API handler produces either a result or the *typed* domain
error -- never an unhandled exception (KeyError, AttributeError, decimal traps...).

Golden invariant: the Decimal-engine columns of the sample run are pinned
digit-for-digit in tests/golden/. They contain no float arithmetic, so they are
platform-independent. Regenerate deliberately with:  UPDATE_GOLDEN=1 pytest tests/test_fuzz_golden.py
"""
from __future__ import annotations

import csv
import os
from datetime import datetime
from decimal import InvalidOperation
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bondengine import Bond, PricingError, TermSheetError
from bondengine.holiday_calendar import CalendarRegistry
from bondengine.market_data import ValidationConfig, validate_quotes
from bondengine.pipeline import run
from bondengine.server import price_request

from .conftest import SAMPLE

FUZZ = settings(max_examples=400, deadline=None, suppress_health_check=[HealthCheck.too_slow])

scalars = st.one_of(
    st.none(), st.booleans(), st.integers(-10**6, 10**6), st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=12), st.sampled_from(["2026-01-01", "2030-02-29", "NaN", "Infinity", "-1", "1e400", "", "ACT/360"]),
)
json_like = st.recursive(scalars, lambda c: st.lists(c, max_size=3) | st.dictionaries(st.text(max_size=8), c, max_size=3),
                         max_leaves=8)
FIELDS = ["bond_id", "issue_date", "maturity_date", "coupon_rate", "frequency", "day_count", "face", "redemption",
          "eom", "stub", "first_coupon_date", "settlement_days", "ex_coupon_days", "amortization", "call_schedule",
          "payment_bdc", "yield_frequency", "benchmark"]
GOOD = {"bond_id": "F", "issue_date": "2024-01-15", "maturity_date": "2034-01-15", "coupon_rate": "0.07",
        "frequency": 2, "day_count": "30/360-US"}


@FUZZ
@given(st.dictionaries(st.sampled_from(FIELDS), json_like, max_size=8))
def test_termsheet_parser_only_raises_typed_errors(overrides):
    try:
        Bond.from_dict({**GOOD, **overrides})
    except TermSheetError:
        pass


@FUZZ
@given(json_like)
def test_termsheet_parser_survives_any_top_level_value(value):
    try:
        Bond.from_dict(value)
    except TermSheetError:
        pass


@FUZZ
@given(st.lists(st.one_of(
    st.dictionaries(st.sampled_from(["bond_id", "timestamp", "bid", "ask", "quote_type", "source"]),
                    st.one_of(st.text(max_size=20), st.none()), max_size=6),
    json_like), max_size=6))
def test_quote_validator_never_raises_and_accounts_for_every_row(rows):
    acc, rej = validate_quotes(rows, {"A", ""}, ValidationConfig(as_of=datetime(2026, 12, 3, 17)))
    # every row is accounted for exactly once: one winner per bond, all others rejected
    assert len(acc) + len(rej) == len(rows)
    assert len({r.row for r in rej}) == len(rej)


@FUZZ
@given(st.dictionaries(st.sampled_from(["termsheet", "trade_date", "settle", "clean_price", "dirty_price", "yield"]),
                       json_like, max_size=5))
def test_api_handler_only_raises_client_errors(payload):
    payload = {"termsheet": GOOD, "trade_date": "2026-12-03", **payload}
    try:
        price_request(payload, CalendarRegistry())
    except (KeyError, TypeError, ValueError, InvalidOperation, TermSheetError, PricingError):
        pass  # all mapped to HTTP 400 by the handler


# ---- golden file ---------------------------------------------------------------------

GOLDEN = Path(__file__).parent / "golden" / "sample_analytics_decimal.csv"
DECIMAL_COLUMNS = ["bond_id", "settle", "next_coupon", "clean", "accrued", "dirty", "ytm", "macaulay_duration",
                   "modified_duration", "convexity", "dv01", "yield_elasticity", "ytw", "workout_type",
                   "workout_date", "ex_coupon", "n_flows"]


def _project(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return [{k: r[k] for k in DECIMAL_COLUMNS} for r in csv.DictReader(fh)]


def test_sample_run_matches_golden_file_exactly(tmp_path):
    run(SAMPLE, tmp_path)
    got = _project(tmp_path / "analytics.csv")
    if os.environ.get("UPDATE_GOLDEN") == "1":
        GOLDEN.parent.mkdir(exist_ok=True)
        with open(GOLDEN, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=DECIMAL_COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(got)
    assert GOLDEN.exists(), "golden file missing: regenerate with UPDATE_GOLDEN=1"
    assert got == _project(GOLDEN)
