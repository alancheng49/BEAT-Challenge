from __future__ import annotations
from dataclasses import dataclass, field
import math
from bess_contest.retail_tariff import RetailTariff, validate_config as validate_retail_config

#: The sandbox's per-run wall clock, in seconds. It lives here rather than on
#: `sandbox.runner.Limits` because the downloadable kit ships `datamodel.py` and
#: never ships the `sandbox` package -- `runner.py` has to be able to tell a
#: participant what the budget is, and `test_starter_never_ships_hidden_material`
#: bans the module that would otherwise hold it. `Limits.wall_clock_s` defaults
#: to this value, so an event that overrides the limit still overrides one number.
SANDBOX_WALL_CLOCK_S = 180

#: Slots in ONE scored run: the whole graded scenario, Y8-Y11 hourly. A submission
#: is run once over all of it under a single `wall_clock_s` watchdog; the public
#: (Y8-Y9) and private (Y10-Y11) figures are split out of that one run's RESULT
#: afterwards, by `worker.process_job` -> `scoring_io.aggregate_segments`. The
#: public slice's own 17520 slots are therefore NOT what the budget divides by --
#: using them halves the printed per-act() budget and doubles the apparent headroom
#: of the projection, which is the opposite of what this number exists to do.
#: Written as a literal because it is a measured property of the shipped dataset
#: (`scripts/validate_contest_dataset.py` asserts the parquet against it), not an
#: arithmetic identity to be recomputed from years x hours.
#:
#: Used only to turn the wall clock into a per-act() budget a local run can be
#: compared against. Training is Y1-Y7, so a local run has its own, different
#: length and cannot stand in for this one.
SCORED_SLOTS = 35064

DayType = str   # "weekday" | "saturday" | "offpeak_day"
Period = str    # "peak" | "partial_peak" | "offpeak"

#: Allowed values of `Config.floor_area_class` (spec amendment 16-21, real-deployment
#: site sheet): coarse floor-area bins, never the exact area -- see the amendment for
#: why (narrows a hidden building toward identification).
FLOOR_AREA_CLASSES = ("<25k", "25k-50k", "50k-100k", "100k-200k", "200k-500k", ">=500k")

# Metadata identifying the public carbon scenario. A profile is present in full,
# or not supplied at all on a legacy scenario.
CARBON_METADATA_FIELDS = ("carbon_source", "carbon_reference_year", "carbon_region",
                          "carbon_profile_id", "carbon_method")


@dataclass(frozen=True)
class Config:
    capacity_kwh: float = 500.0
    power_max_kw: float = 250.0
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95
    soc_min_frac: float = 0.10
    soc_max_frac: float = 1.00
    initial_soc_frac: float = 0.50
    slot_length_h: float = 0.25
    horizon_slots: int = 0
    demand_charge_rate: float = 0.0
    grid_import_limit_kw: float = 1.0e9
    grid_export_limit_kw: float = 0.0
    feed_in_price: float = 0.0
    # False = causal information model: act() must nowcast the current slot
    # (load/pv/net arrive as NaN). True leaks the slot's realized average.
    reveal_current_slot: bool = False
    price_schedule: tuple[float, ...] = ()
    period_schedule: tuple[str, ...] = ()
    contract_capacity_kw: float = 0.0
    billing_month_schedule: tuple[int, ...] = ()
    demand_rate_schedule: tuple[float, ...] = ()
    # Real-deployment site sheet + last year's bills (spec amendments 16-21): what an
    # engineer commissioning a NEW site would know, nothing that reveals the future.
    # All optional and independently settable; None / () means "not supplied", and
    # a scenario that supplies none of them hashes and behaves exactly as before
    # these fields existed (see compute_config_hash / _base_config_fields).
    building_type: str | None = None
    climate_zone: str | None = None
    state: str | None = None
    floor_area_class: str | None = None
    latitude_deg: int | None = None
    longitude_deg: int | None = None
    pv_kwp: float | None = None
    # Rows (month, peak_kwh, partial_peak_kwh, saturday_partial_peak_kwh, offpeak_kwh,
    # max_demand_kw) -- the lines a Taipower high-voltage TOU bill prints -- for the
    # SAME building a year earlier (a different weather year, same site/PV/contract) --
    # a guide, not a forecast. Empty, or exactly 12 rows covering months 1-12 once each.
    last_year_bills: tuple[tuple[int, float, float, float, float, float], ...] = ()
    # Published scenario parameters, like price_schedule: these are known typical
    # month-hour values, not a forecast of the hidden year's realized grid mix.
    carbon_intensity_schedule_kg_per_kwh: tuple[float, ...] = ()
    carbon_source: str | None = None
    carbon_reference_year: int | None = None
    carbon_region: str | None = None
    carbon_profile_id: str | None = None
    carbon_method: str | None = None
    # Optional published US tariff scenario. Legacy configs omit these fields
    # from hashes and sandbox messages. All calendar schedules are public.
    retail_tariff: RetailTariff | None = None
    demand_period_schedule: tuple[int, ...] = ()
    # month, imported_kWh, maximum_kW, energy_USD, demand_USD, fixed_USD, total_USD
    last_year_retail_bills: tuple[tuple[int, float, float, float, float, float, float], ...] = ()

    def __post_init__(self):
        if self.charge_efficiency <= 0 or self.discharge_efficiency <= 0:
            raise ValueError("charge_efficiency and discharge_efficiency must be > 0")
        if self.slot_length_h <= 0:
            raise ValueError("slot_length_h must be > 0")
        if self.capacity_kwh <= 0:
            raise ValueError("capacity_kwh must be > 0")
        if self.soc_min_frac > self.soc_max_frac:
            raise ValueError("soc_min_frac must be <= soc_max_frac")
        if self.contract_capacity_kw < 0:
            raise ValueError("contract_capacity_kw must be >= 0")
        carbon = self.carbon_intensity_schedule_kg_per_kwh
        declared = any(getattr(self, name) is not None for name in CARBON_METADATA_FIELDS)
        if carbon or declared:
            if not carbon or len(carbon) != self.horizon_slots:
                raise ValueError("carbon schedule must have exactly horizon_slots values")
            if any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) or v < 0 for v in carbon):
                raise ValueError("carbon schedule values must be finite nonnegative numbers")
            for name in CARBON_METADATA_FIELDS:
                val = getattr(self, name)
                if name == "carbon_reference_year":
                    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                        raise ValueError("carbon_reference_year must be a positive integer")
                elif not isinstance(val, str) or not val.strip():
                    raise ValueError(f"{name} is required with a carbon schedule")
            if self.carbon_method != "month_hour":
                raise ValueError("carbon_method must be month_hour for a known typical profile")
        if bool(self.billing_month_schedule) != bool(self.demand_rate_schedule):
            raise ValueError("billing_month_schedule and demand_rate_schedule must be set together")
        if self.billing_month_schedule:
            if len(self.billing_month_schedule) != len(self.demand_rate_schedule):
                raise ValueError("billing_month_schedule and demand_rate_schedule must have the same length")
            if any(b > a for a, b in zip(self.billing_month_schedule[1:], self.billing_month_schedule)):
                raise ValueError("billing_month_schedule must be non-decreasing")
        if self.floor_area_class is not None and self.floor_area_class not in FLOOR_AREA_CLASSES:
            raise ValueError(
                f"floor_area_class must be one of {FLOOR_AREA_CLASSES}, "
                f"got {self.floor_area_class!r}")
        for name, val in (("latitude_deg", self.latitude_deg), ("longitude_deg", self.longitude_deg)):
            if val is not None and (isinstance(val, bool) or not isinstance(val, int)):
                raise ValueError(f"{name} must be an int (whole degrees), got {val!r}")
        if self.last_year_bills:
            if len(self.last_year_bills) != 12:
                raise ValueError(
                    "last_year_bills must have exactly 12 rows (one per month), "
                    f"got {len(self.last_year_bills)}")
            # Row shape before row[0]: a row that is too short to be a real
            # (month, peak_kwh, partial_peak_kwh, saturday_partial_peak_kwh, offpeak_kwh,
            # max_demand_kw) tuple
            # must be rejected here, not by indexing into it and getting an IndexError
            # (or, for a too-long row, silently reading past what was meant).
            for row in self.last_year_bills:
                if len(row) != 6:
                    raise ValueError(
                        "last_year_bills rows must each have exactly 6 elements "
                        "(month, peak_kwh, partial_peak_kwh, saturday_partial_peak_kwh, "
                        "offpeak_kwh, max_demand_kw), "
                        f"got {row!r}")
            months = [row[0] for row in self.last_year_bills]
            if sorted(months) != list(range(1, 13)):
                raise ValueError(
                    "last_year_bills must cover months 1-12 exactly once each, "
                    f"got months {months}")
        validate_retail_config(self)


@dataclass(frozen=True)
class Observation:
    timestamp: str
    slot_index: int
    slot_of_day: int
    hour: int
    minute: int
    day: int
    month: int
    day_of_week: int
    is_weekend: bool
    is_summer: bool
    day_type: str
    slot_length_h: float
    energy_price: float
    period: str
    demand_charge_rate: float
    contract_capacity_kw: float
    price_schedule: tuple[float, ...]
    period_schedule: tuple[str, ...]
    soc_kwh: float
    soc_frac: float
    load_kw: float
    pv_kw: float
    net_load_kw: float
    load_history_kw: tuple[float, ...]
    pv_history_kw: tuple[float, ...]
    net_load_history_kw: tuple[float, ...]
    grid_import_history_kw: tuple[float, ...]
    bess_power_history_kw: tuple[float, ...]
    soc_history_kwh: tuple[float, ...]
    running_peak_import_kw: float
    cumulative_energy_cost: float
    # Observed weather (spec amendments 16-21, real-deployment information set): one
    # feature with two components, not two independently optional ones -- spec
    # amendment 17 and loader.build_v3_config's pairing check mean temp_c/ghi_wm2 are
    # always both present or both absent on a real scenario. The per-quantity NaN / ()
    # handling here (and in protocol.py) is defensive only, not a claim that either can
    # show up alone. Absent, they are NaN / () exactly as load_kw/pv_kw would be absent
    # -- the same current-slot-NaN + 24h-history shape. Defaults matter (ruling R-D): an
    # obs payload that simply omits these keys -- what the wire sends for a weatherless
    # scenario, so an older sandbox image never sees an unknown key -- must still build
    # via Observation(**kwargs).
    temp_c: float = float("nan")
    ghi_wm2: float = float("nan")
    temp_history_c: tuple[float, ...] = ()
    ghi_history_wm2: tuple[float, ...] = ()
    carbon_intensity_kg_per_kwh: float = float("nan")
    carbon_intensity_schedule_kg_per_kwh: tuple[float, ...] = ()


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    timestamps: tuple[str, ...]
    load_kw: tuple[float, ...]
    pv_kw: tuple[float, ...]
    day_types: tuple[str, ...]
    is_summer_flags: tuple[bool, ...]
    config: Config
    config_hash: str
    is_public: bool
    # v3 (abstract-calendar) fields; None on legacy scenarios.
    years: tuple[int, ...] | None = None
    months: tuple[int, ...] | None = None
    days: tuple[int, ...] | None = None
    hours: tuple[int, ...] | None = None
    days_of_week: tuple[int, ...] | None = None
    segments: tuple[tuple[str, int, int], ...] | None = None
    # Observed weather (spec amendments 16-21): optional per-slot columns. Spec
    # amendment 17 treats temp_c/ghi_wm2 as ONE feature with two components, not two
    # independently optional ones -- loader.build_v3_config rejects a v4 timeseries
    # that carries one without the other, so in practice they are always both None or
    # both set. None means "no weather" -- compute_config_hash_v3 extends the hash
    # only when set, and simulator.run surfaces each on Observation exactly like
    # load_kw/pv_kw (24h history, current slot NaN while reveal_current_slot is
    # False). A scenario that never supplies them keeps today's hash and behaviour
    # exactly (same rule Config's site-sheet fields follow).
    temp_c: tuple[float, ...] | None = None
    ghi_wm2: tuple[float, ...] | None = None


@dataclass
class Trace:
    applied_bess_kw: list[float] = field(default_factory=list)
    grid_import_kw: list[float] = field(default_factory=list)
    soc_kwh: list[float] = field(default_factory=list)
    curtailed_pv_kw: list[float] = field(default_factory=list)
    energy_cost: list[float] = field(default_factory=list)
    period: list[str] = field(default_factory=list)
    act_seconds: list[float] = field(default_factory=list)


@dataclass
class Score:
    total_bill: float
    energy_cost: float
    demand_cost: float
    peak_import_kw: float
    savings_pct: float | None = None
    base_cost: float = 0.0
    surcharge_cost: float = 0.0
    carbon_kg: float = 0.0


@dataclass
class RunResult:
    ok: bool
    score: Score | None
    trace: Trace | None
    failure_reason: str | None
    scenario_id: str
    config_hash: str
