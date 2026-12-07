from __future__ import annotations
from datetime import datetime, date
from typing import Sequence

# Energy prices NT$/kWh keyed by (summer, day_type, period).
_PRICES: dict[tuple[bool, str, str], float] = {
    (True, "weekday", "peak"): 9.39,
    (True, "weekday", "partial_peak"): 5.85,
    (True, "weekday", "offpeak"): 2.53,
    (True, "saturday", "partial_peak"): 2.60,
    (True, "saturday", "offpeak"): 2.53,
    (True, "offpeak_day", "offpeak"): 2.53,
    (False, "weekday", "partial_peak"): 5.47,
    (False, "weekday", "offpeak"): 2.32,
    (False, "saturday", "partial_peak"): 2.41,
    (False, "saturday", "offpeak"): 2.32,
    (False, "offpeak_day", "offpeak"): 2.32,
}

_DEMAND_RATE = {True: 223.60, False: 166.90}


def is_summer(dt: datetime) -> bool:
    """High-voltage season: May 16 – Oct 15 inclusive."""
    md = (dt.month, dt.day)
    return (5, 16) <= md <= (10, 15)


def classify_day_type(dt: datetime, holidays: set[date]) -> str:
    if dt.date() in holidays:
        return "offpeak_day"
    wd = dt.weekday()  # 0=Mon .. 6=Sun
    if wd == 6:
        return "offpeak_day"
    if wd == 5:
        return "saturday"
    return "weekday"


def period_for_hour(h: int, day_type: str, summer: bool) -> str:
    if day_type == "offpeak_day":
        return "offpeak"
    if day_type == "saturday":
        if summer:
            return "partial_peak" if 9 <= h < 24 else "offpeak"
        return "partial_peak" if (6 <= h < 11 or 14 <= h < 24) else "offpeak"
    # weekday
    if summer:
        if 16 <= h < 22:
            return "peak"
        if 9 <= h < 16 or 22 <= h < 24:
            return "partial_peak"
        return "offpeak"
    if 6 <= h < 11 or 14 <= h < 24:
        return "partial_peak"
    return "offpeak"


def period_for(dt: datetime, day_type: str, summer: bool) -> str:
    return period_for_hour(dt.hour, day_type, summer)


def price_for(period: str, summer: bool, day_type: str) -> float:
    return _PRICES[(summer, day_type, period)]


def demand_rate(summer: bool) -> float:
    return _DEMAND_RATE[summer]


def build_schedules(
    timestamps: Sequence[datetime], holidays: set[date]
) -> tuple[tuple[float, ...], tuple[str, ...], tuple[str, ...], tuple[bool, ...]]:
    prices: list[float] = []
    periods: list[str] = []
    day_types: list[str] = []
    summers: list[bool] = []
    for ts in timestamps:
        summer = is_summer(ts)
        dtype = classify_day_type(ts, holidays)
        period = period_for(ts, dtype, summer)
        prices.append(price_for(period, summer, dtype))
        periods.append(period)
        day_types.append(dtype)
        summers.append(summer)
    return tuple(prices), tuple(periods), tuple(day_types), tuple(summers)


def build_billing_schedules(
    timestamps: Sequence[datetime], holidays: set[date]
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Per-slot (billing_month_ordinal, demand_rate NT$/kW) for Config's v2 fields.

    Month ordinals are 0-based and rebased to the first timestamp so a run
    starting in any month yields 0, 1, 2, ... The demand rate is per-slot
    (summer/non-summer); scoring applies the month's FIRST slot's rate to the
    whole month (spec's first-day rule). `holidays` is unused but kept for
    signature symmetry with build_schedules.
    """
    if not timestamps:
        return (), ()
    t0 = timestamps[0]
    base = t0.year * 12 + (t0.month - 1)
    months = tuple(ts.year * 12 + (ts.month - 1) - base for ts in timestamps)
    rates = tuple(demand_rate(is_summer(ts)) for ts in timestamps)
    return months, rates


def build_schedules_from_columns(day_types, summers, hours):
    """Per-slot (prices, periods) from v3 dataset columns (no datetimes)."""
    prices, periods = [], []
    for dtype, summer, h in zip(day_types, summers, hours):
        p = period_for_hour(h, dtype, summer)
        periods.append(p)
        prices.append(price_for(p, summer, dtype))
    return tuple(prices), tuple(periods)


def build_billing_from_columns(years, months, summers):
    """Per-slot (billing month ordinal, demand rate) from v3 columns.

    Ordinal = (year-1)*12 + month-1: strictly non-decreasing over a
    chronological panel, as datamodel validation requires. Scoring applies
    the month's FIRST slot's rate to the whole month (existing convention).
    """
    ordinals = tuple((y - 1) * 12 + (m - 1) for y, m in zip(years, months))
    rates = tuple(demand_rate(bool(s)) for s in summers)
    return ordinals, rates
