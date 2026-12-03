"""Schedule generation, cash flows and term-sheet validation."""
from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from bondengine import WEEKENDS_ONLY, TermSheetError
from bondengine.cashflows import build_cashflows
from bondengine.conventions import BusinessDayConvention as BDC
from bondengine.holiday_calendar import CalendarRegistry, HolidayCalendar
from bondengine.schedule import build_schedule, coupon_dates

from .conftest import make_bond


def test_regular_semiannual_schedule():
    b = make_bond()
    dates = coupon_dates(b)
    assert len(dates) == 20 and dates[0] == date(2020, 7, 15) and dates[-1] == date(2030, 1, 15)
    periods = build_schedule(b, WEEKENDS_ONLY)
    assert all(p.regular for p in periods)
    assert all(a.accrual_end == b2.accrual_start for a, b2 in zip(periods, periods[1:]))


def test_eom_rule_does_not_drift():
    # iterative month-stepping would drift 31-Aug -> 28-Feb -> 28-Aug; anchoring must not
    b = make_bond(issue_date="2020-08-31", maturity_date="2030-08-31", eom=True)
    for d in coupon_dates(b):
        assert d.day in (28, 29, 31) and (d.month in (2, 8))
        assert d.day == 31 or d.month == 2


def test_short_front_stub():
    b = make_bond(issue_date="2024-03-01", maturity_date="2029-06-15")
    periods = build_schedule(b, WEEKENDS_ONLY)
    assert periods[0].accrual_start == date(2024, 3, 1) and periods[0].accrual_end == date(2024, 6, 15)
    assert not periods[0].regular and all(p.regular for p in periods[1:])


def test_long_front_stub_merges_first_period():
    short = build_schedule(make_bond(issue_date="2024-03-01", maturity_date="2029-06-15"), WEEKENDS_ONLY)
    long = build_schedule(
        make_bond(issue_date="2024-03-01", maturity_date="2029-06-15", stub="LONG_FRONT"), WEEKENDS_ONLY
    )
    assert len(long) == len(short) - 1
    assert long[0].accrual_end == date(2024, 12, 15)
    cf = build_cashflows(make_bond(issue_date="2024-03-01", maturity_date="2029-06-15", stub="LONG_FRONT"), WEEKENDS_ONLY)
    # long stub coupon > a regular coupon of 2.5
    assert cf[0].coupon > Decimal("2.5") and cf[1].coupon == Decimal("2.5")


def test_first_coupon_date_off_grid_rejected():
    with pytest.raises(TermSheetError):
        coupon_dates(make_bond(issue_date="2024-03-01", maturity_date="2029-06-15", first_coupon_date="2024-07-01"))


def test_payment_dates_rolled_accruals_unadjusted():
    hol = HolidayCalendar("H", frozenset({date(2027, 1, 15)}))  # Friday holiday
    b = make_bond(issue_date="2025-07-15", maturity_date="2027-01-15", payment_bdc="FOLLOWING")
    last = build_schedule(b, hol)[-1]
    assert last.accrual_end == date(2027, 1, 15) and last.payment_date == date(2027, 1, 18)


def test_modified_following_stays_in_month():
    cal = HolidayCalendar("X")
    # 2027-07-31 is a Saturday -> following would be August -> modified following rolls back
    assert cal.adjust(date(2027, 7, 31), BDC.MODIFIED_FOLLOWING) == date(2027, 7, 30)
    assert cal.adjust(date(2027, 7, 31), BDC.FOLLOWING) == date(2027, 8, 2)
    assert cal.adjust(date(2027, 7, 31), BDC.PRECEDING) == date(2027, 7, 30)
    assert cal.add_business_days(date(2027, 7, 30), 1) == date(2027, 8, 2)


def test_zero_coupon_single_flow():
    cf = build_cashflows(make_bond(coupon_rate="0", frequency=0, day_count="ACT/365F"), WEEKENDS_ONLY)
    assert len(cf) == 1 and cf[0].coupon == 0 and cf[0].principal == 100


def test_amortizing_principal_sums_to_face_exactly():
    b = make_bond(
        issue_date="2025-01-31", maturity_date="2030-01-31", frequency=4, day_count="ACT/365F",
        amortization=[{"date": "2028-01-31", "fraction": "0.3"}, {"date": "2029-01-31", "fraction": "0.3"}],
    )
    cf = build_cashflows(b, WEEKENDS_ONLY)
    assert sum(c.principal for c in cf) == Decimal(100)
    assert cf[-1].notional == Decimal(40)
    # coupons accrue on the outstanding notional
    after = [c for c in cf if c.accrual_start >= date(2029, 1, 31)]
    assert all(c.notional == 40 for c in after)


def test_amortization_must_land_on_coupon_dates():
    b = make_bond(amortization=[{"date": "2025-03-01", "fraction": "0.2"}])
    with pytest.raises(TermSheetError):
        build_cashflows(b, WEEKENDS_ONLY)


@pytest.mark.parametrize(
    "override",
    [
        {"maturity_date": "2019-01-01"},
        {"coupon_rate": "-0.01"},
        {"coupon_rate": "1.5"},
        {"frequency": 3},
        {"day_count": "ACT/999"},
        {"coupon_rate": "0.05", "frequency": 0},
        {"face": "0"},
        {"coupon_rate": "NaN"},
        {"issue_date": "2020-13-01"},
        {"amortization": [{"date": "2025-01-15", "fraction": "0.6"}, {"date": "2026-01-15", "fraction": "0.4"}]},
        {"amortization": [{"date": "2026-01-15", "fraction": "0.1"}, {"date": "2025-01-15", "fraction": "0.1"}]},
        {"first_coupon_date": "2031-01-01"},
        {"settlement_days": -1},
    ],
)
def test_invalid_termsheets_rejected(override):
    with pytest.raises(TermSheetError):
        build_cashflows(make_bond(**override), WEEKENDS_ONLY)


def test_missing_field_rejected():
    from bondengine import Bond

    with pytest.raises(TermSheetError):
        Bond.from_dict({"bond_id": "X", "issue_date": "2020-01-01"})


def test_float_coupon_input_is_not_binary_polluted():
    b = make_bond(coupon_rate=0.07)
    assert b.coupon_rate == Decimal("0.07")


def test_calendar_registry_unknown_and_roundtrip(tmp_path):
    reg = CalendarRegistry.from_mapping({"Z": {"holidays": ["2027-01-01"], "weekend": [4, 5]}})
    assert not reg.get("Z").is_business_day(date(2027, 1, 1))
    assert not reg.get("Z").is_business_day(date(2027, 1, 8))  # Friday weekend
    with pytest.raises(KeyError):
        reg.get("NOPE")


@pytest.mark.parametrize("raw,expected", [("false", False), ("True", True), (0, False), (True, True), ("no", False)])
def test_string_booleans_parsed_strictly(raw, expected):
    # bool("false") is True in Python; the parser must not fall for it
    assert make_bond(eom=raw).eom is expected


@pytest.mark.parametrize("field,value", [("eom", "maybe"), ("frequency", 2.5), ("frequency", "2.5"),
                                         ("frequency", True), ("settlement_days", "1.5")])
def test_non_integral_or_ambiguous_values_rejected(field, value):
    with pytest.raises(TermSheetError):
        make_bond(**{field: value})


def test_integral_strings_accepted():
    assert make_bond(frequency="4", settlement_days=2.0).frequency == 4
