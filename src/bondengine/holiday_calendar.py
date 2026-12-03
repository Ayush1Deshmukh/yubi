"""Holiday calendars and business-day adjustment."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable, Mapping

from .conventions import BusinessDayConvention

_MAX_SCAN = 366  # a calendar with >1y of consecutive holidays is malformed


@dataclass(frozen=True)
class HolidayCalendar:
    name: str
    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend: frozenset[int] = frozenset({5, 6})  # Mon=0 .. Sun=6

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def _roll(self, d: date, step: int) -> date:
        for _ in range(_MAX_SCAN):
            if self.is_business_day(d):
                return d
            d += timedelta(days=step)
        raise ValueError(f"calendar {self.name}: no business day within {_MAX_SCAN} days")

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        if convention is BusinessDayConvention.UNADJUSTED:
            return d
        if convention is BusinessDayConvention.FOLLOWING:
            return self._roll(d, 1)
        if convention is BusinessDayConvention.PRECEDING:
            return self._roll(d, -1)
        if convention is BusinessDayConvention.MODIFIED_FOLLOWING:
            fwd = self._roll(d, 1)
            return fwd if fwd.month == d.month else self._roll(d, -1)
        raise ValueError(f"unknown convention {convention}")

    def add_business_days(self, d: date, n: int) -> date:
        step = 1 if n >= 0 else -1
        remaining = abs(n)
        while remaining:
            d += timedelta(days=step)
            if self.is_business_day(d):
                remaining -= 1
        return d


WEEKENDS_ONLY = HolidayCalendar("WEEKENDS_ONLY")


class CalendarRegistry:
    """Immutable name -> calendar lookup, loaded from data rather than code."""

    def __init__(self, calendars: Iterable[HolidayCalendar] = ()):
        self._by_name: dict[str, HolidayCalendar] = {WEEKENDS_ONLY.name: WEEKENDS_ONLY}
        for cal in calendars:
            self._by_name[cal.name] = cal

    def get(self, name: str) -> HolidayCalendar:
        try:
            return self._by_name[name]
        except KeyError:
            raise KeyError(f"unknown calendar '{name}'") from None

    def names(self) -> list[str]:
        return sorted(self._by_name)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Mapping]) -> "CalendarRegistry":
        cals = []
        for name, spec in raw.items():
            hols = frozenset(date.fromisoformat(h) for h in spec.get("holidays", []))
            weekend = frozenset(spec.get("weekend", [5, 6]))
            cals.append(HolidayCalendar(name, hols, weekend))
        return cls(cals)

    @classmethod
    def from_file(cls, path: Path) -> "CalendarRegistry":
        return cls.from_mapping(json.loads(Path(path).read_text()))
