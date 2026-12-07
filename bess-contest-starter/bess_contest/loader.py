# bess_contest/loader.py
from __future__ import annotations
import hashlib
import os
from datetime import datetime, date
import pandas as pd
import yaml
from bess_contest.datamodel import CARBON_METADATA_FIELDS, Config, Scenario
from bess_contest import tariff, retail_tariff


def compute_config_hash(
    cfg: Config, scenario_id: str, n: int,
    load_kw: tuple[float, ...], pv_kw: tuple[float, ...],
) -> str:
    key = (
        scenario_id, n, cfg.capacity_kwh, cfg.power_max_kw, cfg.charge_efficiency,
        cfg.discharge_efficiency, cfg.soc_min_frac, cfg.soc_max_frac, cfg.initial_soc_frac,
        cfg.slot_length_h, cfg.demand_charge_rate, cfg.grid_import_limit_kw,
        cfg.grid_export_limit_kw, cfg.feed_in_price, cfg.reveal_current_slot,
        tuple(cfg.price_schedule), tuple(cfg.period_schedule),
        tuple(load_kw), tuple(pv_kw),  # spec §3.1: the hash covers the load/PV time series too
    )
    # v2 billing fields extend the key ONLY when active, so every legacy
    # scenario.yaml's stored hash (computed before these fields existed)
    # still validates byte-for-byte.
    if cfg.contract_capacity_kw or cfg.billing_month_schedule:
        key = key + (cfg.contract_capacity_kw,
                     tuple(cfg.billing_month_schedule), tuple(cfg.demand_rate_schedule))
    # Site sheet + last year's bills (spec amendments 16-21) extend the key ONLY when
    # at least one is set, so every scenario.yaml written before this task -- and
    # every v4 scenario that simply never supplies them -- still hashes exactly as
    # it did before these fields existed.
    if (cfg.building_type is not None or cfg.climate_zone is not None or
            cfg.state is not None or cfg.floor_area_class is not None or
            cfg.latitude_deg is not None or cfg.longitude_deg is not None or
            cfg.pv_kwp is not None or cfg.last_year_bills):
        key = key + (cfg.building_type, cfg.climate_zone, cfg.state, cfg.floor_area_class,
                     cfg.latitude_deg, cfg.longitude_deg, cfg.pv_kwp,
                     tuple(cfg.last_year_bills))
    if cfg.carbon_intensity_schedule_kg_per_kwh:
        key = key + (tuple(cfg.carbon_intensity_schedule_kg_per_kwh),
                     tuple(getattr(cfg, name) for name in CARBON_METADATA_FIELDS))
    if cfg.retail_tariff is not None:
        key = key + (cfg.retail_tariff, tuple(cfg.demand_period_schedule),
                     tuple(cfg.last_year_retail_bills))
    return hashlib.sha256(repr(key).encode()).hexdigest()[:16]


def _base_config_fields(cfg: Config) -> dict:
    out = {
        "capacity_kwh": cfg.capacity_kwh, "power_max_kw": cfg.power_max_kw,
        "charge_efficiency": cfg.charge_efficiency, "discharge_efficiency": cfg.discharge_efficiency,
        "soc_min_frac": cfg.soc_min_frac, "soc_max_frac": cfg.soc_max_frac,
        "initial_soc_frac": cfg.initial_soc_frac, "slot_length_h": cfg.slot_length_h,
        "grid_import_limit_kw": cfg.grid_import_limit_kw, "grid_export_limit_kw": cfg.grid_export_limit_kw,
        "feed_in_price": cfg.feed_in_price, "reveal_current_slot": cfg.reveal_current_slot,
    }
    if cfg.contract_capacity_kw:
        out["contract_capacity_kw"] = cfg.contract_capacity_kw
    if cfg.building_type is not None:
        out["building_type"] = cfg.building_type
    if cfg.climate_zone is not None:
        out["climate_zone"] = cfg.climate_zone
    if cfg.state is not None:
        out["state"] = cfg.state
    if cfg.floor_area_class is not None:
        out["floor_area_class"] = cfg.floor_area_class
    if cfg.latitude_deg is not None:
        out["latitude_deg"] = cfg.latitude_deg
    if cfg.longitude_deg is not None:
        out["longitude_deg"] = cfg.longitude_deg
    if cfg.pv_kwp is not None:
        out["pv_kwp"] = cfg.pv_kwp
    if cfg.last_year_bills:
        # Converted to plain lists for an explicit, stable YAML shape (a block
        # sequence of sequences, the same shape every other schedule field in this
        # function already produces) rather than relying on yaml.safe_dump's own
        # tuple handling, and to match what build_v3_config converts back into a
        # tuple of tuples when it reads scenario.yaml.
        out["last_year_bills"] = [list(row) for row in cfg.last_year_bills]
    for name in CARBON_METADATA_FIELDS:
        if getattr(cfg, name) is not None:
            out[name] = getattr(cfg, name)
    if cfg.retail_tariff is not None:
        out["retail_tariff"] = retail_tariff.to_dict(cfg.retail_tariff)
        if cfg.last_year_retail_bills:
            out["last_year_retail_bills"] = [list(row) for row in cfg.last_year_retail_bills]
    return out


# Segment vocabulary as of format 4 (2026-07-28), aligned with Kaggle:
#   training (Y1-Y7)    downloadable, tuned on locally, NEVER scored server-side
#   public   (Y8-Y9)    hidden, scored on every submission, drives the live board
#   private  (Y10-Y11)  hidden, scored on every submission, revealed at the end
# In format 3 the name `public` meant Y1-Y7. Reading a format-3 file with
# format-4 code would silently treat the downloadable years as the hidden
# leaderboard slice, so format 3 is refused outright rather than migrated.
SEGMENT_NAMES = frozenset({"training", "public", "private"})


def load_scenario(path: str) -> Scenario:
    with open(os.path.join(path, "scenario.yaml")) as fh:
        meta = yaml.safe_load(fh)
    df = pd.read_parquet(os.path.join(path, "timeseries.parquet"))
    fmt = int(meta.get("format", 2))
    if fmt == 4:
        return _load_v4(path, meta, df)
    if fmt == 3:
        raise ValueError(
            f"{path}: scenario format 3 predates the 2026-07-28 segment rename "
            "(`public` used to mean Y1-Y7, it now means Y8-Y9). Organizers: "
            "rebuild with scripts/build_contest_dataset.py. Participants: "
            "re-download the training dataset.")
    timestamps = [datetime.fromisoformat(str(t)) for t in df["timestamp"].tolist()]
    holidays = {date.fromisoformat(h) for h in meta.get("holidays", [])}
    price, period, day_types, summers = tariff.build_schedules(timestamps, holidays)
    n = len(timestamps)
    base = dict(meta["config"])
    contract = float(base.pop("contract_capacity_kw", 0.0))
    demand = tariff.demand_rate(summers[0])
    if contract:
        months, rates = tariff.build_billing_schedules(timestamps, holidays)
        cfg = Config(horizon_slots=n, demand_charge_rate=demand,
                     price_schedule=price, period_schedule=period,
                     contract_capacity_kw=contract,
                     billing_month_schedule=months, demand_rate_schedule=rates, **base)
    else:
        cfg = Config(horizon_slots=n, demand_charge_rate=demand,
                     price_schedule=price, period_schedule=period, **base)
    scenario_id = meta["scenario_id"]
    load_kw = tuple(float(x) for x in df["load_kw"].tolist())
    pv_kw = tuple(float(x) for x in df["pv_kw"].tolist())
    config_hash = compute_config_hash(cfg, scenario_id, n, load_kw, pv_kw)
    if config_hash != meta["config_hash"]:
        raise ValueError(f"config_hash mismatch: file={meta['config_hash']} recomputed={config_hash}")
    return Scenario(
        scenario_id=scenario_id,
        timestamps=tuple(str(t.isoformat()) for t in timestamps),
        load_kw=load_kw, pv_kw=pv_kw,
        day_types=day_types, is_summer_flags=summers,
        config=cfg, config_hash=config_hash, is_public=bool(meta["is_public"]),
    )


def build_v3_config(config_fields: dict, df) -> tuple[Config, dict]:
    """v3 Config + column tuples from a v3 timeseries frame. Single source of
    truth shared by load_scenario and the dataset writer, so stored and
    recomputed config hashes always agree."""
    if not len(df):
        raise ValueError("v3 timeseries frame is empty")
    cols = {
        "years": tuple(int(x) for x in df["year"]),
        "months": tuple(int(x) for x in df["month"]),
        "days": tuple(int(x) for x in df["day"]),
        "hours": tuple(int(x) for x in df["hour"]),
        "days_of_week": tuple(int(x) for x in df["day_of_week"]),
        "day_types": tuple(str(x) for x in df["day_type"]),
        "summers": tuple(bool(x) for x in df["is_summer"]),
    }
    price, period = tariff.build_schedules_from_columns(
        cols["day_types"], cols["summers"], cols["hours"])
    b_months, b_rates = tariff.build_billing_from_columns(
        cols["years"], cols["months"], cols["summers"])
    base = dict(config_fields)
    if "demand_period_schedule" in base:
        raise ValueError("demand_period_schedule is compiled from the public retail_tariff")
    retail = base.get("retail_tariff")
    demand_periods = ()
    if retail is not None:
        if not isinstance(retail, retail_tariff.RetailTariff):
            retail = retail_tariff.from_dict(retail)
        base["retail_tariff"] = retail
        price, period, b_rates, demand_periods = retail_tariff.build_schedules(
            retail, cols["months"], cols["hours"], cols["days_of_week"])
    if "last_year_retail_bills" in base:
        try:
            base["last_year_retail_bills"] = tuple(tuple(row) for row in base["last_year_retail_bills"])
        except TypeError as exc:
            raise ValueError("last_year_retail_bills must be a sequence of bill rows") from exc
    if "carbon_intensity_schedule_kg_per_kwh" in base:
        raise ValueError("carbon schedule must be supplied in timeseries.parquet")
    if "carbon_intensity_kg_per_kwh" in df.columns:
        base["carbon_intensity_schedule_kg_per_kwh"] = tuple(
            float(x) for x in df["carbon_intensity_kg_per_kwh"])
    if base.get("last_year_bills"):
        # scenario.yaml stores rows as YAML lists; Config.last_year_bills is a tuple
        # of tuples (so it is hashable and equality-comparable like every other
        # schedule field).
        base["last_year_bills"] = tuple(tuple(row) for row in base["last_year_bills"])
    # contract_capacity_kw rides through from scenario.yaml: 0 keeps the old
    # monthly-peak billing, >0 switches scoring to capacity charge + tiered energy.
    cfg = Config(horizon_slots=len(df),
                 demand_charge_rate=b_rates[0] if retail is not None else tariff.demand_rate(cols["summers"][0]),
                 price_schedule=price, period_schedule=period,
                 billing_month_schedule=b_months, demand_rate_schedule=b_rates,
                 demand_period_schedule=demand_periods,
                 **base)
    # Observed weather (spec amendments 16-21): optional per-slot columns -- see the
    # pairing check below for why they are two columns but ONE optional feature.
    # Absent -> None, so compute_config_hash_v3 and _load_v4 treat "no weather" exactly
    # as before this task existed -- the same hash-neutral-when-absent rule the Config
    # site-sheet fields follow. A real timeseries has no gaps, so a present column with
    # a NaN in it is a data error, not an "unrevealed" slot (that concept belongs to
    # Observation, built later, never to the stored scenario).
    for col in ("temp_c", "ghi_wm2"):
        if col in df.columns:
            vals = df[col]
            if vals.isna().any():
                raise ValueError(f"{col} column must not contain NaN")
            cols[col] = tuple(float(x) for x in vals)
        else:
            cols[col] = None
    # Spec amendment 17: observed weather is ONE concept with two components, not two
    # independently optional columns -- a building either carries its weather or it
    # doesn't. A timeseries with one but not the other is a data error (e.g. a half-
    # written dataset), so it is rejected rather than silently loaded as "no weather
    # for the missing half, NaN forever".
    have_temp, have_ghi = cols["temp_c"] is not None, cols["ghi_wm2"] is not None
    if have_temp != have_ghi:
        present, missing = ("temp_c", "ghi_wm2") if have_temp else ("ghi_wm2", "temp_c")
        raise ValueError(f"{missing} column is required when {present} is present")
    return cfg, cols


def compute_config_hash_v3(cfg: Config, scenario_id: str, n: int,
                           load_kw, pv_kw, cols: dict, segments) -> str:
    base = compute_config_hash(cfg, scenario_id, n, tuple(load_kw), tuple(pv_kw))
    key = (base, cols["years"], cols["months"], cols["days"], cols["hours"],
           cols["days_of_week"], cols["day_types"], cols["summers"],
           tuple(segments))
    # Observed weather (spec amendments 16-21): extend the key ONLY when at least one
    # column is present, so a v4 scenario that never supplies weather -- including
    # every scenario built before this task, `contest11y-v4/graded` included -- hashes
    # exactly as it did before (same rule compute_config_hash already applies to the
    # Config site-sheet fields).
    temp_c, ghi_wm2 = cols.get("temp_c"), cols.get("ghi_wm2")
    if temp_c is not None or ghi_wm2 is not None:
        key = key + (temp_c, ghi_wm2)
    return hashlib.sha256(repr(key).encode()).hexdigest()[:16]


def _load_v4(path: str, meta: dict, df) -> Scenario:
    if list(df["slot"]) != list(range(len(df))):
        raise ValueError("v4 timeseries: slot column must be 0..n-1")
    unknown = set(meta["segments"]) - SEGMENT_NAMES
    if unknown:
        raise ValueError(f"{path}: unknown segment name(s) {sorted(unknown)}; "
                         f"expected a subset of {sorted(SEGMENT_NAMES)}")
    cfg, cols = build_v3_config(meta["config"], df)
    n = len(df)
    load_kw = tuple(float(x) for x in df["load_kw"])
    pv_kw = tuple(float(x) for x in df["pv_kw"])
    segments = tuple((str(k), int(v[0]), int(v[1]))
                     for k, v in sorted(meta["segments"].items()))
    config_hash = compute_config_hash_v3(cfg, meta["scenario_id"], n,
                                         load_kw, pv_kw, cols, segments)
    if config_hash != meta["config_hash"]:
        raise ValueError(f"config_hash mismatch: file={meta['config_hash']} "
                         f"recomputed={config_hash}")
    timestamps = tuple(
        f"Y{y:02d}-{m:02d}-{d:02d}T{h:02d}:00"
        for y, m, d, h in zip(cols["years"], cols["months"], cols["days"], cols["hours"]))
    return Scenario(
        scenario_id=meta["scenario_id"], timestamps=timestamps,
        load_kw=load_kw, pv_kw=pv_kw,
        day_types=cols["day_types"], is_summer_flags=cols["summers"],
        config=cfg, config_hash=config_hash, is_public=bool(meta["is_public"]),
        years=cols["years"], months=cols["months"], days=cols["days"],
        hours=cols["hours"], days_of_week=cols["days_of_week"], segments=segments,
        temp_c=cols["temp_c"], ghi_wm2=cols["ghi_wm2"])
