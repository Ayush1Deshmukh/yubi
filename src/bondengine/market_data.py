"""Market-data ingestion with defensive validation.

Every quote is either accepted or rejected with an explicit reason code; nothing
is silently dropped. Processing is order-independent: duplicates are resolved by
(timestamp, source, row) so shuffled input yields identical output.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path
from typing import Iterable, Mapping, Optional


class QuoteType(str, Enum):
    PRICE = "PRICE"  # clean price per 100 face
    YIELD = "YIELD"  # yield to maturity, decimal


class Reject(str, Enum):
    MALFORMED = "MALFORMED"
    UNKNOWN_BOND = "UNKNOWN_BOND"
    NON_POSITIVE = "NON_POSITIVE"
    CROSSED = "CROSSED"
    WIDE_SPREAD = "WIDE_SPREAD"
    STALE = "STALE"
    FUTURE_TIMESTAMP = "FUTURE_TIMESTAMP"
    OUT_OF_BOUNDS = "OUT_OF_BOUNDS"
    SUPERSEDED = "SUPERSEDED"
    UNPRICEABLE = "UNPRICEABLE"


@dataclass(frozen=True)
class Quote:
    row: int
    bond_id: str
    timestamp: datetime
    bid: Decimal
    ask: Decimal
    quote_type: QuoteType
    source: str

    @property
    def mid(self) -> Decimal:
        return (self.bid + self.ask) / 2


@dataclass(frozen=True)
class Rejection:
    row: int
    bond_id: str
    reason: Reject
    detail: str


@dataclass(frozen=True)
class ValidationConfig:
    as_of: datetime
    max_age: timedelta = timedelta(hours=24)
    max_rel_spread_price: Decimal = Decimal("0.05")  # 5% of mid
    max_abs_spread_yield: Decimal = Decimal("0.02")  # 200bp
    price_bounds: tuple[Decimal, Decimal] = (Decimal("1"), Decimal("1000"))
    yield_bounds: tuple[Decimal, Decimal] = (Decimal("-0.10"), Decimal("1.00"))


def _parse_decimal(raw: str) -> Optional[Decimal]:
    try:
        d = Decimal(raw.strip())
    except (InvalidOperation, AttributeError):
        return None
    return d if d.is_finite() else None


def read_quotes_csv(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def check_row(
    i: int, row: Mapping[str, str], known_bonds: set[str] | dict, cfg: ValidationConfig
) -> Quote | Rejection:
    """Validate one raw quote row. Pure; shared by batch validation and live replay."""
    bond_id = (row.get("bond_id") or "").strip()

    def rej(reason: Reject, detail: str) -> Rejection:
        return Rejection(i, bond_id, reason, detail)

    try:
        ts = datetime.fromisoformat((row.get("timestamp") or "").strip())
        qt = QuoteType((row.get("quote_type") or "PRICE").strip().upper())
    except (ValueError, AttributeError) as exc:
        return rej(Reject.MALFORMED, str(exc))
    bid = _parse_decimal(row.get("bid", ""))
    ask = _parse_decimal(row.get("ask", ""))
    if bid is None or ask is None:
        return rej(Reject.MALFORMED, f"bid/ask not finite numbers: {row.get('bid')!r}/{row.get('ask')!r}")
    if bond_id not in known_bonds:
        return rej(Reject.UNKNOWN_BOND, "no term sheet")
    if (ts.tzinfo is None) != (cfg.as_of.tzinfo is None):
        return rej(Reject.MALFORMED, "timestamp timezone-awareness differs from as_of")
    if ts > cfg.as_of:
        return rej(Reject.FUTURE_TIMESTAMP, f"{ts.isoformat()} > as_of")
    if cfg.as_of - ts > cfg.max_age:
        return rej(Reject.STALE, f"age {cfg.as_of - ts}")

    if qt is QuoteType.PRICE:
        if bid <= 0 or ask <= 0:
            return rej(Reject.NON_POSITIVE, f"bid={bid} ask={ask}")
        if bid > ask:
            return rej(Reject.CROSSED, f"bid {bid} > ask {ask}")
        lo, hi = cfg.price_bounds
        if not (lo <= bid and ask <= hi):
            return rej(Reject.OUT_OF_BOUNDS, f"price outside [{lo}, {hi}]")
        mid = (bid + ask) / 2
        if (ask - bid) / mid > cfg.max_rel_spread_price:
            return rej(Reject.WIDE_SPREAD, f"rel spread {(ask - bid) / mid:.4f}")
    else:
        # Yield quotes: the bid (buyer) yield is the HIGHER yield.
        if bid < ask:
            return rej(Reject.CROSSED, f"bid yield {bid} < ask yield {ask}")
        lo, hi = cfg.yield_bounds
        if not (lo <= ask and bid <= hi):
            return rej(Reject.OUT_OF_BOUNDS, f"yield outside [{lo}, {hi}]")
        if bid - ask > cfg.max_abs_spread_yield:
            return rej(Reject.WIDE_SPREAD, f"yield spread {bid - ask}")

    return Quote(i, bond_id, ts, bid, ask, qt, (row.get("source") or "").strip())


def validate_quotes(
    rows: Iterable[Mapping[str, str]],
    known_bonds: set[str],
    cfg: ValidationConfig,
) -> tuple[dict[str, Quote], list[Rejection]]:
    accepted: dict[str, list[Quote]] = {}
    rejected: list[Rejection] = []
    for i, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            rejected.append(Rejection(i, "", Reject.MALFORMED, "row is not a mapping"))
            continue
        res = check_row(i, row, known_bonds, cfg)
        if isinstance(res, Rejection):
            rejected.append(res)
        else:
            accepted.setdefault(res.bond_id, []).append(res)

    best: dict[str, Quote] = {}
    for bond_id in sorted(accepted):
        ranked = sorted(accepted[bond_id], key=lambda q: (q.timestamp, q.source, q.bid, q.ask, -q.row), reverse=True)
        best[bond_id] = ranked[0]
        for q in ranked[1:]:
            rejected.append(Rejection(q.row, bond_id, Reject.SUPERSEDED, f"newer quote row {ranked[0].row}"))
    rejected.sort(key=lambda r: (r.row, r.reason.value))
    return best, rejected
