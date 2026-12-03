"""Term-sheet model: an immutable, validated description of a fixed-rate bond."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping, Optional

from .conventions import (
    HUNDRED,
    ONE,
    ZERO,
    VALID_FREQUENCIES,
    BusinessDayConvention,
    DayCount,
    StubType,
)


class TermSheetError(ValueError):
    """Raised when a term sheet is internally inconsistent."""


def _dec(value: Any, name: str) -> Decimal:
    if isinstance(value, float):
        # floats are converted through repr() so 0.07 stays 0.07, not 0.0700000000000000066...
        value = repr(value)
    try:
        d = Decimal(str(value))
    except (InvalidOperation, TypeError):
        raise TermSheetError(f"{name}: not a number: {value!r}") from None
    if not d.is_finite():
        raise TermSheetError(f"{name}: must be finite, got {value!r}")
    return d


def _int(value: Any, name: str) -> int:
    """Strict integer: rejects 2.5, "2.5", True; accepts 2, "2", 2.0."""
    if isinstance(value, bool):
        raise TermSheetError(f"{name}: expected an integer, got {value!r}")
    try:
        d = Decimal(str(value))
    except InvalidOperation:
        raise TermSheetError(f"{name}: expected an integer, got {value!r}") from None
    if not d.is_finite() or d != d.to_integral_value():
        raise TermSheetError(f"{name}: expected an integer, got {value!r}")
    return int(d)


def _bool(value: Any, name: str) -> bool:
    """Strict boolean: bool("false") is True in Python, so strings are parsed explicitly."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "1", "yes", "y"}:
        return True
    if isinstance(value, str) and value.strip().lower() in {"false", "0", "no", "n", ""}:
        return False
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise TermSheetError(f"{name}: expected a boolean, got {value!r}")


def _date(value: Any, name: str) -> date:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        raise TermSheetError(f"{name}: invalid ISO date {value!r}") from None


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal  # annual, decimal (0.0725 == 7.25%)
    frequency: int  # coupons per year; 0 == zero-coupon
    day_count: DayCount
    currency: str = "INR"
    face: Decimal = HUNDRED
    redemption: Decimal = HUNDRED  # % of outstanding notional repaid at maturity
    calendar: str = "WEEKENDS_ONLY"
    payment_bdc: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    eom: bool = True
    stub: StubType = StubType.SHORT_FRONT
    first_coupon_date: Optional[date] = None
    settlement_days: int = 1
    ex_coupon_days: int = 0  # calendar days before coupon date where trades go ex
    amortization: tuple[tuple[date, Decimal], ...] = ()  # (date, fraction of original face)
    benchmark: bool = False  # eligible as a curve-building instrument
    yield_frequency: Optional[int] = None  # compounding for zero-coupons (default annual)
    # Issuer call schedule: (call date, call price per 100 of outstanding notional).
    # Call dates must fall on coupon dates (validated when the schedule is built).
    call_schedule: tuple[tuple[date, Decimal], ...] = ()
    extra: Mapping[str, Any] = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self) -> None:
        if not self.bond_id:
            raise TermSheetError("bond_id is required")
        if self.maturity_date <= self.issue_date:
            raise TermSheetError(f"{self.bond_id}: maturity must be after issue")
        if self.frequency not in VALID_FREQUENCIES:
            raise TermSheetError(f"{self.bond_id}: frequency must be one of {VALID_FREQUENCIES}")
        if self.coupon_rate < ZERO or self.coupon_rate > ONE:
            raise TermSheetError(f"{self.bond_id}: coupon_rate must be in [0, 1] (decimal)")
        if self.frequency == 0 and self.coupon_rate != ZERO:
            raise TermSheetError(f"{self.bond_id}: zero-coupon bond must have coupon_rate 0")
        if self.face <= ZERO:
            raise TermSheetError(f"{self.bond_id}: face must be positive")
        if self.redemption <= ZERO:
            raise TermSheetError(f"{self.bond_id}: redemption must be positive")
        if self.settlement_days < 0 or self.ex_coupon_days < 0:
            raise TermSheetError(f"{self.bond_id}: settlement/ex-coupon days must be >= 0")
        if self.yield_frequency is not None and self.yield_frequency not in VALID_FREQUENCIES[1:]:
            raise TermSheetError(f"{self.bond_id}: invalid yield_frequency")
        if self.first_coupon_date is not None and not (
            self.issue_date < self.first_coupon_date <= self.maturity_date
        ):
            raise TermSheetError(f"{self.bond_id}: first_coupon_date outside (issue, maturity]")
        total = ZERO
        prev: Optional[date] = None
        for d, frac in self.amortization:
            if not (self.issue_date < d < self.maturity_date):
                raise TermSheetError(f"{self.bond_id}: amortization date {d} outside (issue, maturity)")
            if prev is not None and d <= prev:
                raise TermSheetError(f"{self.bond_id}: amortization dates must be strictly increasing")
            if frac <= ZERO:
                raise TermSheetError(f"{self.bond_id}: amortization fractions must be positive")
            total += frac
            prev = d
        if total >= ONE:
            raise TermSheetError(f"{self.bond_id}: amortization must leave a positive final notional")
        prev = None
        for d, px in self.call_schedule:
            if not (self.issue_date < d < self.maturity_date):
                raise TermSheetError(f"{self.bond_id}: call date {d} outside (issue, maturity)")
            if prev is not None and d <= prev:
                raise TermSheetError(f"{self.bond_id}: call dates must be strictly increasing")
            if px <= ZERO:
                raise TermSheetError(f"{self.bond_id}: call price must be positive")
            prev = d
        if self.call_schedule and self.benchmark:
            raise TermSheetError(f"{self.bond_id}: callable bonds cannot be curve benchmarks")

    @property
    def compounding(self) -> int:
        """Compounding frequency used by the street yield convention."""
        return self.frequency or self.yield_frequency or 1

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Bond":
        try:
            bond_id = str(raw["bond_id"])
            if not isinstance(raw, Mapping):
                raise TermSheetError(f"term sheet must be an object, got {type(raw).__name__}")
            for key in ("amortization", "call_schedule"):
                if not isinstance(raw.get(key, []), list) or not all(
                    isinstance(x, Mapping) for x in raw.get(key, [])
                ):
                    raise TermSheetError(f"{key} must be a list of objects")
            amort = tuple(
                (_date(a["date"], "amortization.date"), _dec(a["fraction"], "amortization.fraction"))
                for a in raw.get("amortization", [])
            )
            known = set(cls.__dataclass_fields__)
            return cls(
                bond_id=bond_id,
                issue_date=_date(raw["issue_date"], "issue_date"),
                maturity_date=_date(raw["maturity_date"], "maturity_date"),
                coupon_rate=_dec(raw.get("coupon_rate", 0), "coupon_rate"),
                frequency=_int(raw.get("frequency", 2), "frequency"),
                day_count=DayCount(raw.get("day_count", "30/360-US")),
                currency=str(raw.get("currency", "INR")),
                face=_dec(raw.get("face", 100), "face"),
                redemption=_dec(raw.get("redemption", 100), "redemption"),
                calendar=str(raw.get("calendar", "WEEKENDS_ONLY")),
                payment_bdc=BusinessDayConvention(raw.get("payment_bdc", "FOLLOWING")),
                eom=_bool(raw.get("eom", True), "eom"),
                stub=StubType(raw.get("stub", "SHORT_FRONT")),
                first_coupon_date=(
                    _date(raw["first_coupon_date"], "first_coupon_date")
                    if raw.get("first_coupon_date")
                    else None
                ),
                settlement_days=_int(raw.get("settlement_days", 1), "settlement_days"),
                ex_coupon_days=_int(raw.get("ex_coupon_days", 0), "ex_coupon_days"),
                amortization=amort,
                benchmark=_bool(raw.get("benchmark", False), "benchmark"),
                yield_frequency=(
                    _int(raw["yield_frequency"], "yield_frequency") if raw.get("yield_frequency") else None
                ),
                call_schedule=tuple(
                    (_date(c["date"], "call_schedule.date"), _dec(c["price"], "call_schedule.price"))
                    for c in raw.get("call_schedule", [])
                ),
                extra={k: v for k, v in raw.items() if k not in known},
            )
        except KeyError as exc:
            raise TermSheetError(f"missing required field {exc.args[0]!r}") from None
        except (TypeError, AttributeError) as exc:
            raise TermSheetError(f"{getattr(raw, 'get', lambda *_: '?')('bond_id', '?')}: malformed field: {exc}") from None
        except ValueError as exc:
            if isinstance(exc, TermSheetError):
                raise
            raise TermSheetError(f"{raw.get('bond_id', '?')}: {exc}") from None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "bond_id": self.bond_id,
            "issue_date": self.issue_date.isoformat(),
            "maturity_date": self.maturity_date.isoformat(),
            "coupon_rate": str(self.coupon_rate),
            "frequency": self.frequency,
            "day_count": self.day_count.value,
            "currency": self.currency,
            "face": str(self.face),
            "redemption": str(self.redemption),
            "calendar": self.calendar,
            "payment_bdc": self.payment_bdc.value,
            "eom": self.eom,
            "stub": self.stub.value,
            "settlement_days": self.settlement_days,
            "ex_coupon_days": self.ex_coupon_days,
            "benchmark": self.benchmark,
        }
        if self.first_coupon_date:
            out["first_coupon_date"] = self.first_coupon_date.isoformat()
        if self.amortization:
            out["amortization"] = [
                {"date": d.isoformat(), "fraction": str(f)} for d, f in self.amortization
            ]
        if self.yield_frequency:
            out["yield_frequency"] = self.yield_frequency
        if self.call_schedule:
            out["call_schedule"] = [{"date": d.isoformat(), "price": str(p)} for d, p in self.call_schedule]
        return out
