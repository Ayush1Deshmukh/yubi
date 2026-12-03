"""Market conventions and the deterministic numeric context.

Every Decimal operation in the reference engine runs under ``DECIMAL_CTX``
(34 significant digits == IEEE 754 decimal128, banker's rounding). Using an
explicit local context instead of the global one makes the engine thread-safe
and immune to callers that mutate ``decimal.getcontext()``.
"""
from __future__ import annotations

import functools
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from enum import Enum
from typing import Callable, TypeVar

DECIMAL_CTX = Context(prec=34, rounding=ROUND_HALF_EVEN)

F = TypeVar("F", bound=Callable)


def decimal_context(fn: F) -> F:
    """Run ``fn`` inside the engine's fixed Decimal context."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with localcontext(DECIMAL_CTX):
            return fn(*args, **kwargs)

    return wrapper  # type: ignore[return-value]


ZERO = Decimal(0)
ONE = Decimal(1)
HUNDRED = Decimal(100)
BP = Decimal("0.0001")


class DayCount(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"
    THIRTY_360_US = "30/360-US"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360-ISDA"


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


class StubType(str, Enum):
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"


VALID_FREQUENCIES = (0, 1, 2, 4, 12)  # 0 == zero-coupon


def q(value: Decimal, places: int) -> Decimal:
    """Deterministic HALF_EVEN quantisation for reported outputs."""
    with localcontext(DECIMAL_CTX):
        return value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_EVEN)
