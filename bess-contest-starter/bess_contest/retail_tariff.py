"""Published US retail tariff scenarios, independent of hidden building loads.

Only the structured components supported here enter the model: single-tier kWh
energy, monthly flat/TOU kW demand and monthly/daily fixed charges. Source parsing
and applicability selection belong to the organizer data pipeline. Demand uses
maximum *hourly* imports; the public tables are a representative scenario, not a
reconstruction of an unknown customer contract.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from datetime import date
import math
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bess_contest.datamodel import Config


def _nonnegative(value, name: str) -> None:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0):
        raise ValueError(f"{name} must be a finite nonnegative number")


def _rates(values, name: str, *, length: int | None = None, allow_empty=False) -> None:
    if not isinstance(values, tuple):
        raise ValueError(f"{name} must be an immutable tuple")
    if length is not None and len(values) != length:
        raise ValueError(f"{name} must have {length} values")
    if not values and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    for value in values:
        _nonnegative(value, name)


def _schedule(values, name: str, count: int) -> None:
    if not isinstance(values, tuple) or len(values) != 12:
        raise ValueError(f"{name} must be a 12 by 24 tuple schedule")
    for row in values:
        if not isinstance(row, tuple) or len(row) != 24:
            raise ValueError(f"{name} must be a 12 by 24 tuple schedule")
        if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < count for v in row):
            raise ValueError(f"{name} contains an invalid period index")


@dataclass(frozen=True)
class RetailTariff:
    utility_name: str
    utility_eia_id: str
    rate_name: str
    rate_label: str
    source_url: str
    source_sha256: str
    source_snapshot: str
    energy_rates: tuple[float, ...]
    energy_weekday: tuple[tuple[int, ...], ...]
    energy_weekend: tuple[tuple[int, ...], ...]
    flat_demand_rates: tuple[float, ...]
    demand_rates: tuple[float, ...] = ()
    demand_weekday: tuple[tuple[int, ...], ...] = ()
    demand_weekend: tuple[tuple[int, ...], ...] = ()
    fixed_charge_monthly: float = 0.0
    fixed_charge_daily: float = 0.0
    effective_start: str | None = None
    effective_end: str | None = None
    utility_tariff_url: str | None = None
    currency: str = "USD"
    demand_measurement: str = "hourly_max"
    # A reference assignment identifies an organizer-defined scenario. The
    # utility/rate fields above identify its SOURCE, not this site's supplier.
    reference_region: str | None = None
    reference_id: str | None = None
    reference_notes: tuple[str, ...] = ()

    def __post_init__(self):
        for name in ("utility_name", "utility_eia_id", "rate_name", "rate_label",
                     "source_url", "source_sha256", "source_snapshot"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a nonempty string")
        if not re.fullmatch(r"[0-9a-f]{64}", self.source_sha256):
            raise ValueError("source_sha256 must be a lowercase SHA256 digest")
        if self.currency != "USD":
            raise ValueError("retail tariff currency must be USD")
        if self.demand_measurement != "hourly_max":
            raise ValueError("retail tariff demand_measurement must be hourly_max")
        for name in ("effective_start", "effective_end"):
            value = getattr(self, name)
            if value is not None:
                try:
                    date.fromisoformat(value)
                except (ValueError, TypeError):
                    raise ValueError(f"{name} must be an ISO calendar date") from None
        if self.effective_start and self.effective_end and self.effective_start > self.effective_end:
            raise ValueError("effective_end must not precede effective_start")
        if self.utility_tariff_url is not None and (
                not isinstance(self.utility_tariff_url, str) or not self.utility_tariff_url.strip()):
            raise ValueError("utility_tariff_url must be a nonempty string when supplied")
        _rates(self.energy_rates, "energy_rates")
        _rates(self.flat_demand_rates, "flat_demand_rates", length=12)
        _schedule(self.energy_weekday, "energy_weekday", len(self.energy_rates))
        _schedule(self.energy_weekend, "energy_weekend", len(self.energy_rates))
        _rates(self.demand_rates, "demand_rates", allow_empty=True)
        if self.demand_rates:
            _schedule(self.demand_weekday, "demand_weekday", len(self.demand_rates))
            _schedule(self.demand_weekend, "demand_weekend", len(self.demand_rates))
        elif self.demand_weekday != () or self.demand_weekend != ():
            raise ValueError("demand_weekday/weekend must be empty without demand_rates")
        _nonnegative(self.fixed_charge_monthly, "fixed_charge_monthly")
        _nonnegative(self.fixed_charge_daily, "fixed_charge_daily")
        if not isinstance(self.reference_notes, tuple) or any(
                not isinstance(note, str) or not note.strip() for note in self.reference_notes):
            raise ValueError("reference_notes must be an immutable tuple of nonempty strings")
        if self.reference_region is not None or self.reference_id is not None or self.reference_notes:
            if not isinstance(self.reference_region, str) or not re.fullmatch('[A-Z]{2}', self.reference_region):
                raise ValueError('reference_region must be a two-letter state reference region')
            if not isinstance(self.reference_id, str) or not self.reference_id.strip() or not self.reference_notes:
                raise ValueError('reference_id and reference_notes are required with reference_region')


_RATE_FIELDS = ("energy_rates", "flat_demand_rates", "demand_rates")
_SCHEDULE_FIELDS = ("energy_weekday", "energy_weekend", "demand_weekday", "demand_weekend")


def to_dict(tariff: RetailTariff) -> dict:
    """JSON/YAML-safe public tariff, with all immutable arrays as plain lists."""
    if not isinstance(tariff, RetailTariff):
        raise ValueError("retail_tariff must be a RetailTariff")
    result = asdict(tariff)
    for name in _RATE_FIELDS:
        result[name] = list(result[name])
    for name in _SCHEDULE_FIELDS:
        result[name] = [list(row) for row in result[name]]
    result['reference_notes'] = list(tariff.reference_notes)
    return result


def from_dict(payload: dict) -> RetailTariff:
    """One parser shared by dataset loading and sandbox initialization."""
    if not isinstance(payload, dict):
        raise ValueError("retail_tariff must be a mapping")
    unknown = set(payload) - {f.name for f in fields(RetailTariff)}
    if unknown:
        raise ValueError(f"unknown retail_tariff fields: {sorted(unknown)}")
    kwargs = dict(payload)
    try:
        for name in _RATE_FIELDS:
            if name in kwargs:
                kwargs[name] = tuple(kwargs[name])
        for name in _SCHEDULE_FIELDS:
            if name in kwargs:
                kwargs[name] = tuple(tuple(row) for row in kwargs[name])
        if 'reference_notes' in kwargs:
            kwargs['reference_notes'] = tuple(kwargs['reference_notes'])
        return RetailTariff(**kwargs)
    except TypeError as exc:
        raise ValueError(f"invalid retail_tariff: {exc}") from exc


def billing_metadata(config: Config) -> dict:
    """Attach US interpretation to stored results; legacy shapes stay unchanged."""
    tariff = config.retail_tariff
    if tariff is None:
        return {}
    result = {
        'billing_currency': 'USD',
        'billing_method': 'us_regional_reference' if tariff.reference_region else 'us_retail',
        'demand_measurement': tariff.demand_measurement,
        'tariff_name': tariff.rate_name,
        'tariff_source_utility': tariff.utility_name,
        'tariff_source_label': tariff.rate_label,
        'tariff_effective_start': tariff.effective_start,
        'tariff_effective_end': tariff.effective_end,
    }
    if tariff.reference_region:
        result.update(tariff_reference_region=tariff.reference_region,
                      tariff_reference_id=tariff.reference_id,
                      tariff_reference_notes=list(tariff.reference_notes))
    return result


def build_schedules(tariff: RetailTariff, months, hours, days_of_week):
    """Compile public local-standard calendar patterns, independent of loads.

    Weekdays are Monday=0 through Sunday=6; URDB weekend rows apply Saturday and
    Sunday. No holiday or daylight-saving exceptions are inferred from Taiwan's
    day_type/is_summer columns. Period labels describe each month's energy price
    ordering; the numeric price and full tariff are the billing authority.
    """
    if not len(months) == len(hours) == len(days_of_week):
        raise ValueError("retail calendar columns must have the same length")
    labels_by_month = []
    for m in range(12):
        values = sorted({tariff.energy_rates[i] for row in
                         (tariff.energy_weekday[m], tariff.energy_weekend[m]) for i in row})
        labels_by_month.append({price: ("offpeak" if price == values[0]
                                       else "peak" if price == values[-1] else "partial_peak")
                                for price in values})
    prices, labels, demand_rates, demand_ids = [], [], [], []
    for m, h, dow in zip(months, hours, days_of_week):
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (m, h, dow)) or not (
                1 <= m <= 12 and 0 <= h < 24 and 0 <= dow < 7):
            raise ValueError("retail calendar requires month 1-12, hour 0-23, weekday 0-6")
        energy = tariff.energy_weekend if dow >= 5 else tariff.energy_weekday
        value = tariff.energy_rates[energy[m - 1][h]]
        prices.append(value)
        labels.append(labels_by_month[m - 1][value])
        period = -1
        rate = tariff.flat_demand_rates[m - 1]
        if tariff.demand_rates:
            demand = tariff.demand_weekend if dow >= 5 else tariff.demand_weekday
            period = demand[m - 1][h]
            rate += tariff.demand_rates[period]
        demand_ids.append(period)
        demand_rates.append(rate)
    return tuple(prices), tuple(labels), tuple(demand_rates), tuple(demand_ids)


def validate_config(config: Config) -> None:
    """US-only invariants; never extend or reinterpret legacy configuration."""
    if not isinstance(config.last_year_retail_bills, tuple):
        raise ValueError("last_year_retail_bills must be an immutable tuple")
    tariff = config.retail_tariff
    if tariff is None:
        if config.demand_period_schedule or config.last_year_retail_bills:
            raise ValueError("retail_tariff is required for US billing fields")
        return
    if not isinstance(tariff, RetailTariff):
        raise ValueError("retail_tariff must be a RetailTariff")
    if config.slot_length_h != 1.0:
        raise ValueError("hourly_max retail billing requires one-hour slots")
    if config.contract_capacity_kw:
        raise ValueError("retail billing does not use Taiwan contract_capacity_kw")
    if config.last_year_bills:
        raise ValueError("retail billing must not include Taiwan last_year_bills")
    if config.grid_export_limit_kw or config.feed_in_price:
        raise ValueError("retail billing currently supports no export compensation")
    if config.horizon_slots <= 0:
        raise ValueError("retail billing requires positive horizon_slots")
    for name in ("price_schedule", "period_schedule", "billing_month_schedule",
                 "demand_rate_schedule", "demand_period_schedule"):
        if not isinstance(getattr(config, name), tuple):
            raise ValueError(f"{name} must be an immutable tuple")
        if len(getattr(config, name)) != config.horizon_slots:
            raise ValueError(f"{name} must have exactly horizon_slots values")
    for name in ("price_schedule", "demand_rate_schedule"):
        _rates(getattr(config, name), name)
    if any(isinstance(m, bool) or not isinstance(m, int) or m < 0 for m in config.billing_month_schedule):
        raise ValueError("retail billing_month_schedule needs nonnegative month ordinals")
    if any(p not in ("offpeak", "partial_peak", "peak") for p in config.period_schedule):
        raise ValueError("retail period_schedule contains an invalid label")
    allowed_periods = range(len(tariff.demand_rates)) if tariff.demand_rates else (-1,)
    for period in config.demand_period_schedule:
        if isinstance(period, bool) or not isinstance(period, int) or period not in allowed_periods:
            raise ValueError("retail demand_period_schedule contains an invalid period")
    bills = config.last_year_retail_bills
    if bills:
        if len(bills) != 12 or any(
                not isinstance(row, tuple) or len(row) != 7 for row in bills):
            raise ValueError("last_year_retail_bills must contain 12 immutable seven-element rows")
        months = [row[0] for row in bills]
        if any(isinstance(m, bool) or not isinstance(m, int) for m in months) or sorted(months) != list(range(1, 13)):
            raise ValueError("last_year_retail_bills must cover months 1-12 exactly once")
        for row in bills:
            for value in row[1:]:
                _nonnegative(value, "last_year_retail_bills")
            if not math.isclose(sum(row[3:6]), row[6], rel_tol=1e-8, abs_tol=0.02):
                raise ValueError("last_year_retail_bills total must equal energy + demand + fixed")


def demand_groups(config: Config) -> tuple[tuple[tuple[int, ...], float], ...]:
    """Every separately billed monthly peak and its USD/kW rate.

    Month ordinals are (year-1)*12 + month-1, including after segment slicing.
    Zero-price components can be dropped from both scoring and the oracle LP.
    """
    tariff = config.retail_tariff
    if tariff is None:
        raise ValueError("demand_groups requires a retail_tariff")
    groups = []
    months = config.billing_month_schedule
    i = 0
    while i < len(months):
        j = i + 1
        while j < len(months) and months[j] == months[i]:
            j += 1
        flat = tariff.flat_demand_rates[months[i] % 12]
        if flat:
            groups.append((tuple(range(i, j)), flat))
        for period in sorted(set(config.demand_period_schedule[i:j])):
            if period >= 0 and tariff.demand_rates[period]:
                groups.append((tuple(t for t in range(i, j) if config.demand_period_schedule[t] == period),
                               tariff.demand_rates[period]))
        i = j
    return tuple(groups)


def fixed_cost(config: Config) -> float:
    """Monthly fees per represented month; daily fees per elapsed slot-hours.

    Real datasets contain complete hourly months. Tiny/partial scenarios pay the
    monthly fee once and prorate daily fees by their represented duration.
    """
    tariff = config.retail_tariff
    if tariff is None:
        raise ValueError("fixed_cost requires a retail_tariff")
    return (len(set(config.billing_month_schedule)) * tariff.fixed_charge_monthly
            + config.horizon_slots * config.slot_length_h / 24.0 * tariff.fixed_charge_daily)
