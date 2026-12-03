"""Day-count conventions against the published ISDA 2006 / ICMA worked examples."""
from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from bondengine.conventions import DayCount as DC
from bondengine.dates import add_months
from bondengine.daycount import year_fraction


def close(a: Decimal, b: str, tol: str = "5e-9") -> bool:
    return abs(a - Decimal(b)) <= Decimal(tol)


# ISDA "EMU and market conventions" examples (values quoted to 8 dp)
@pytest.mark.parametrize(
    "start,end,conv,kw,expected",
    [
        # Example 1: regular semi-annual period spanning a leap year boundary
        (date(2003, 11, 1), date(2004, 5, 1), DC.ACT_ACT_ISDA, {}, "0.49772438"),
        (date(2003, 11, 1), date(2004, 5, 1), DC.ACT_ACT_ICMA, {"frequency": 2}, "0.50000000"),
        (date(2003, 11, 1), date(2004, 5, 1), DC.ACT_365F, {}, "0.49863014"),
        (date(2003, 11, 1), date(2004, 5, 1), DC.ACT_360, {}, "0.50555556"),
        # Example 2: short first period, annual, notional period 1998-07-01..1999-07-01
        (date(1999, 2, 1), date(1999, 7, 1), DC.ACT_ACT_ISDA, {}, "0.41095890"),
        (date(1999, 2, 1), date(1999, 7, 1), DC.ACT_ACT_ICMA, {"frequency": 1}, "0.41095890"),
        # Example 3: long first period, semi-annual
        (date(2002, 8, 15), date(2003, 7, 15), DC.ACT_ACT_ISDA, {}, "0.91506849"),
        (date(2002, 8, 15), date(2003, 7, 15), DC.ACT_ACT_ICMA, {"frequency": 2}, "0.91576087"),
        # Example 5: regular period across a year end into a leap year
        (date(1999, 7, 30), date(2000, 1, 30), DC.ACT_ACT_ISDA, {}, "0.50389251"),
        (date(1999, 7, 30), date(2000, 1, 30), DC.ACT_ACT_ICMA, {"frequency": 2}, "0.50000000"),
    ],
)
def test_isda_reference_examples(start, end, conv, kw, expected):
    assert close(year_fraction(start, end, conv, **kw), expected)


@pytest.mark.parametrize(
    "start,end,conv,days",
    [
        (date(2007, 1, 31), date(2007, 3, 31), DC.THIRTY_360_US, 60),
        (date(2007, 1, 30), date(2007, 3, 31), DC.THIRTY_360_US, 60),
        (date(2007, 1, 29), date(2007, 3, 31), DC.THIRTY_360_US, 62),  # D2 kept at 31
        (date(2007, 2, 28), date(2007, 3, 31), DC.THIRTY_E_360, 32),
        (date(2007, 2, 28), date(2007, 3, 31), DC.THIRTY_E_360_ISDA, 30),
        (date(2008, 2, 29), date(2008, 8, 31), DC.THIRTY_E_360_ISDA, 180),
        (date(2007, 8, 31), date(2008, 2, 29), DC.THIRTY_E_360, 179),
        (date(2007, 8, 31), date(2008, 2, 29), DC.THIRTY_E_360_ISDA, 180),
    ],
)
def test_thirty_360_variants(start, end, conv, days):
    assert year_fraction(start, end, conv) == Decimal(days) / Decimal(360)


def test_30e360_isda_feb_maturity_exception():
    # end-of-Feb is NOT adjusted to 30 when it is the maturity date
    yf_mat = year_fraction(date(2008, 8, 31), date(2009, 2, 28), DC.THIRTY_E_360_ISDA, maturity=date(2009, 2, 28))
    yf_mid = year_fraction(date(2008, 8, 31), date(2009, 2, 28), DC.THIRTY_E_360_ISDA)
    assert yf_mat == Decimal(178) / 360 and yf_mid == Decimal(180) / 360


@pytest.mark.parametrize("conv", list(DC))
def test_antisymmetry_and_zero(conv):
    a, b = date(2021, 3, 17), date(2024, 11, 2)
    kw = {"frequency": 2, "anchor": b} if conv is DC.ACT_ACT_ICMA else {}
    assert year_fraction(a, a, conv, **kw) == 0
    kw_rev = {"frequency": 2, "anchor": b} if conv is DC.ACT_ACT_ICMA else {}
    assert year_fraction(b, a, conv, **kw_rev) == year_fraction(a, b, conv, **kw).copy_negate()


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
def test_icma_regular_periods_are_exact(freq):
    end = date(2031, 8, 31)
    for k in range(1, 3 * freq):
        start = add_months(end, -k * 12 // freq, eom=True)
        yf = year_fraction(start, end, DC.ACT_ACT_ICMA, frequency=freq, anchor=end, eom=True)
        assert yf == Decimal(k) / Decimal(freq)


def test_icma_is_additive_inside_a_period():
    s, m, e = date(2024, 1, 15), date(2024, 4, 2), date(2024, 7, 15)
    kw = {"frequency": 2, "anchor": e}
    assert year_fraction(s, m, DC.ACT_ACT_ICMA, **kw) + year_fraction(m, e, DC.ACT_ACT_ICMA, **kw) == Decimal("0.5")


def test_act_act_isda_full_years():
    assert year_fraction(date(2023, 1, 1), date(2025, 1, 1), DC.ACT_ACT_ISDA) == 2
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), DC.ACT_ACT_ISDA) == 1


def test_icma_requires_frequency():
    with pytest.raises(ValueError):
        year_fraction(date(2024, 1, 1), date(2024, 6, 1), DC.ACT_ACT_ICMA)


def test_add_months_eom_and_clamp():
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2023, 1, 31), 1) == date(2023, 2, 28)
    assert add_months(date(2023, 2, 28), 1, eom=True) == date(2023, 3, 31)
    assert add_months(date(2023, 2, 28), 1, eom=False) == date(2023, 3, 28)
    assert add_months(date(2024, 3, 31), -13, eom=True) == date(2023, 2, 28)
