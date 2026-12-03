"""Quote validation: every adversarial input is rejected with an explicit reason."""
from __future__ import annotations

import random
from decimal import Decimal
from datetime import datetime, timedelta, timezone

import pytest

from bondengine.market_data import QuoteType, Reject, ValidationConfig, validate_quotes

IST = timezone(timedelta(hours=5, minutes=30))
AS_OF = datetime(2026, 12, 3, 17, 0, tzinfo=IST)
CFG = ValidationConfig(as_of=AS_OF)
KNOWN = {"A", "B"}


def row(bond="A", ts="2026-12-03T16:00:00+05:30", bid="99.5", ask="99.6", qt="PRICE", src="S"):
    return {"bond_id": bond, "timestamp": ts, "bid": bid, "ask": ask, "quote_type": qt, "source": src}


@pytest.mark.parametrize(
    "r,reason",
    [
        (row(bid="100", ask="99"), Reject.CROSSED),
        (row(bid="0", ask="99"), Reject.NON_POSITIVE),
        (row(bid="-1", ask="99"), Reject.NON_POSITIVE),
        (row(bid="NaN", ask="99"), Reject.MALFORMED),
        (row(bid="Infinity", ask="99"), Reject.MALFORMED),
        (row(bid="", ask="99"), Reject.MALFORMED),
        (row(bid="abc", ask="99"), Reject.MALFORMED),
        (row(ts="yesterday"), Reject.MALFORMED),
        (row(ts="2026-12-03T16:00:00"), Reject.MALFORMED),  # naive vs aware as_of
        (row(qt="SPREAD"), Reject.MALFORMED),
        (row(bond="ZZZ"), Reject.UNKNOWN_BOND),
        (row(ts="2026-12-01T16:00:00+05:30"), Reject.STALE),
        (row(ts="2026-12-03T18:00:00+05:30"), Reject.FUTURE_TIMESTAMP),
        (row(bid="80", ask="99"), Reject.WIDE_SPREAD),
        (row(bid="5000", ask="5001"), Reject.OUT_OF_BOUNDS),
        (row(bid="0.05", ask="0.06", qt="YIELD"), Reject.CROSSED),
        (row(bid="0.30", ask="0.05", qt="YIELD"), Reject.WIDE_SPREAD),
        (row(bid="2.5", ask="2.4", qt="YIELD"), Reject.OUT_OF_BOUNDS),
    ],
)
def test_rejections(r, reason):
    acc, rej = validate_quotes([r], KNOWN, CFG)
    assert not acc and len(rej) == 1 and rej[0].reason is reason


def test_valid_price_and_yield_quotes_accepted():
    acc, rej = validate_quotes([row(), row(bond="B", bid="0.0712", ask="0.0708", qt="YIELD")], KNOWN, CFG)
    assert not rej and acc["A"].mid == Decimal("99.55") and acc["B"].quote_type is QuoteType.YIELD


def test_latest_quote_wins_and_others_superseded():
    rows = [
        row(ts="2026-12-03T10:00:00+05:30", bid="99.0", ask="99.1"),
        row(ts="2026-12-03T16:30:00+05:30", bid="99.4", ask="99.5"),
        row(ts="2026-12-03T12:00:00+05:30", bid="99.2", ask="99.3"),
    ]
    acc, rej = validate_quotes(rows, KNOWN, CFG)
    assert str(acc["A"].bid) == "99.4"
    assert sorted(r.reason for r in rej) == [Reject.SUPERSEDED, Reject.SUPERSEDED]


def test_validation_is_order_independent():
    rows = [row(ts=f"2026-12-03T1{h}:00:00+05:30", bid=f"99.{h}", ask=f"99.{h}5", src=s)
            for h in range(6) for s in ("X", "Y")] + [row(bond="Q"), row(bid="100", ask="1")]
    base, _ = validate_quotes(rows, KNOWN, CFG)
    for seed in range(20):
        shuffled = rows[:]
        random.Random(seed).shuffle(shuffled)
        acc, rej = validate_quotes(shuffled, KNOWN, CFG)
        assert {k: (v.bid, v.ask, v.source) for k, v in acc.items()} == {
            k: (v.bid, v.ask, v.source) for k, v in base.items()
        }
        assert sorted(r.reason.value for r in rej) == sorted(
            r.reason.value for r in validate_quotes(rows, KNOWN, CFG)[1]
        )


def test_no_quote_is_silently_dropped():
    rows = [row(), row(bid="x"), row(bond="Q"), row(ts="2026-12-03T16:30:00+05:30"), row(bid="100", ask="99")]
    acc, rej = validate_quotes(rows, KNOWN, CFG)
    assert len(acc) + len(rej) == len(rows)
