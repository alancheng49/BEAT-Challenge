# bess_contest/simulator.py
from __future__ import annotations
import math
import time
from collections import deque
from datetime import datetime
from typing import Callable
from bess_contest.datamodel import Config, Observation, Scenario, Trace, RunResult


def clip_power(p_req: float, soc_kwh: float, load_kw: float, pv_kw: float, config: Config) -> float:
    """Clip a requested BESS power (kW, +charge/-discharge) to the feasible set.

    Order (each step only reduces magnitude):
      1. power limit  2. SoC limit  3. no-export  4. grid-import limit
    """
    dt = config.slot_length_h
    soc_min = config.soc_min_frac * config.capacity_kwh
    soc_max = config.soc_max_frac * config.capacity_kwh

    # 1. power limit
    p = max(-config.power_max_kw, min(config.power_max_kw, p_req))

    # 2. SoC limit
    if p > 0:  # charge
        headroom = soc_max - soc_kwh
        max_charge = headroom / (dt * config.charge_efficiency) if config.charge_efficiency > 0 else 0.0
        p = min(p, max(0.0, max_charge))
    elif p < 0:  # discharge
        available = soc_kwh - soc_min
        max_discharge = available * config.discharge_efficiency / dt
        p = max(p, -max(0.0, max_discharge))

    # 3. no-export: the battery can never cause grid export
    if p < 0:
        max_discharge_for_load = max(0.0, load_kw - pv_kw)
        p = max(p, -max_discharge_for_load)

    # 4. grid-import limit (charging only)
    if p > 0:
        max_charge_for_grid = config.grid_import_limit_kw - (load_kw - pv_kw)
        p = min(p, max(0.0, max_charge_for_grid))

    return p


def step(
    p_req: float, soc_kwh: float, load_kw: float, pv_kw: float, config: Config
) -> tuple[float, float, float, float]:
    """Apply one slot. Returns (applied_kw, grid_import_kw, new_soc_kwh, curtailed_pv_kw)."""
    dt = config.slot_length_h
    applied = clip_power(p_req, soc_kwh, load_kw, pv_kw, config)
    grid_import = max(0.0, load_kw - pv_kw + applied)
    curtailed_pv = max(0.0, pv_kw - load_kw - max(0.0, applied))
    if applied >= 0:
        new_soc = soc_kwh + applied * dt * config.charge_efficiency
    else:
        new_soc = soc_kwh - (-applied) * dt / config.discharge_efficiency
    return applied, grid_import, new_soc, curtailed_pv


def _lookback_slots(slot_length_h: float) -> int:
    """History windows cover 24 hours regardless of slot length."""
    return max(1, round(24.0 / slot_length_h))


def _parse_ts(ts: str):
    return datetime.fromisoformat(ts)


def _weather_now(series: tuple[float, ...] | None, t: int, reveal: bool) -> float:
    """Observation's current-slot weather value (spec amendments 16-21): NaN if the
    scenario carries no weather for this quantity at all, or if the current slot is
    not revealed yet -- the same current-slot-NaN rule load_kw/pv_kw follow below."""
    return series[t] if series is not None and reveal else float("nan")


def run(
    strategy_factory: Callable[["Config"], object],
    scenario: Scenario,
    *,
    sanitize_errors: bool = False,
) -> RunResult:
    cfg = scenario.config
    dt = cfg.slot_length_h
    n = cfg.horizon_slots

    # Determinism: seed numpy from the scenario's stable config_hash (a sha256 hex,
    # NOT Python's per-process-salted hash()) so scores reproduce across processes.
    try:
        import numpy as _np
        _np.random.seed(int(scenario.config_hash, 16) % (2**32))
    except Exception:
        pass

    def _fail(reason: str) -> RunResult:
        return RunResult(ok=False, score=None, trace=None, failure_reason=reason,
                         scenario_id=scenario.scenario_id, config_hash=scenario.config_hash)

    def _err(exc: Exception, where: str) -> str:
        if sanitize_errors:
            return f"{type(exc).__name__} in {where}"
        return f"{type(exc).__name__} in {where}: {exc}"

    # Instantiate the strategy (catch __init__ errors).
    try:
        strat = strategy_factory(cfg)
    except Exception as exc:  # noqa: BLE001
        return _fail(_err(exc, "__init__"))

    soc = cfg.initial_soc_frac * cfg.capacity_kwh
    load0, pv0 = scenario.load_kw[0], scenario.pv_kw[0]
    net0 = load0 - pv0
    # Back-fill 24h history with slot-0-derived values.
    lookback = _lookback_slots(dt)
    load_hist = deque([load0] * lookback, maxlen=lookback)
    pv_hist = deque([pv0] * lookback, maxlen=lookback)
    net_hist = deque([net0] * lookback, maxlen=lookback)
    grid_hist = deque([max(0.0, net0)] * lookback, maxlen=lookback)
    bess_hist = deque([0.0] * lookback, maxlen=lookback)
    soc_hist = deque([soc] * lookback, maxlen=lookback)
    # Observed weather (spec amendments 16-21): optional, independent of each other,
    # and mirrors load/pv exactly -- 24h history back-filled from slot 0, current slot
    # NaN while reveal_current_slot is False. None on the scenario -> no deque at all,
    # and the Observation field stays NaN/() at every slot.
    temp_hist = (deque([scenario.temp_c[0]] * lookback, maxlen=lookback)
                if scenario.temp_c is not None else None)
    ghi_hist = (deque([scenario.ghi_wm2[0]] * lookback, maxlen=lookback)
               if scenario.ghi_wm2 is not None else None)

    running_peak = 0.0
    cum_cost = 0.0
    trace = Trace()

    for t in range(n):
        load = scenario.load_kw[t]
        pv = scenario.pv_kw[t]
        if scenario.hours is not None:            # v3: calendar from columns
            hour, minute = scenario.hours[t], 0
            day, month = scenario.days[t], scenario.months[t]
            dow = scenario.days_of_week[t]
        else:                                     # legacy: parse ISO timestamp
            ts = _parse_ts(scenario.timestamps[t])
            hour, minute, day, month, dow = ts.hour, ts.minute, ts.day, ts.month, ts.weekday()
        reveal = cfg.reveal_current_slot
        bm = cfg.billing_month_schedule
        if bm and t > 0 and bm[t] != bm[t - 1]:
            running_peak = 0.0
        obs = Observation(
            timestamp=scenario.timestamps[t],
            slot_index=t,
            slot_of_day=int((hour * 60 + minute) // (dt * 60)),
            hour=hour, minute=minute, day=day, month=month,
            day_of_week=dow, is_weekend=dow >= 5,
            is_summer=scenario.is_summer_flags[t], day_type=scenario.day_types[t],
            slot_length_h=dt,
            energy_price=cfg.price_schedule[t], period=cfg.period_schedule[t],
            demand_charge_rate=(cfg.demand_rate_schedule[t] if cfg.retail_tariff is not None
                                else cfg.demand_charge_rate),
            contract_capacity_kw=cfg.contract_capacity_kw,
            price_schedule=cfg.price_schedule, period_schedule=cfg.period_schedule,
            soc_kwh=soc, soc_frac=soc / cfg.capacity_kwh if cfg.capacity_kwh else 0.0,
            load_kw=load if reveal else float("nan"),
            pv_kw=pv if reveal else float("nan"),
            net_load_kw=(load - pv) if reveal else float("nan"),
            load_history_kw=tuple(load_hist), pv_history_kw=tuple(pv_hist),
            net_load_history_kw=tuple(net_hist), grid_import_history_kw=tuple(grid_hist),
            bess_power_history_kw=tuple(bess_hist), soc_history_kwh=tuple(soc_hist),
            running_peak_import_kw=running_peak, cumulative_energy_cost=cum_cost,
            temp_c=_weather_now(scenario.temp_c, t, reveal),
            ghi_wm2=_weather_now(scenario.ghi_wm2, t, reveal),
            temp_history_c=tuple(temp_hist) if temp_hist is not None else (),
            ghi_history_wm2=tuple(ghi_hist) if ghi_hist is not None else (),
            carbon_intensity_kg_per_kwh=(cfg.carbon_intensity_schedule_kg_per_kwh[t]
                if cfg.carbon_intensity_schedule_kg_per_kwh else Observation.carbon_intensity_kg_per_kwh),
            carbon_intensity_schedule_kg_per_kwh=cfg.carbon_intensity_schedule_kg_per_kwh,
        )

        t0 = time.perf_counter()
        try:
            p_req = strat.act(obs)
        except Exception as exc:  # noqa: BLE001
            return _fail(_err(exc, f"act at slot {t}"))
        act_s = time.perf_counter() - t0

        try:
            p_req = float(p_req)
        except Exception:  # noqa: BLE001 -- arbitrary strategy return -> clean failure, never a crash
            return _fail(f"act returned a non-numeric value at slot {t}")
        if not math.isfinite(p_req):
            return _fail(f"act returned a non-finite value at slot {t}")

        applied, grid_import, soc, curtailed = step(p_req, soc, load, pv, cfg)
        energy_cost = grid_import * dt * cfg.price_schedule[t]
        running_peak = max(running_peak, grid_import)
        cum_cost += energy_cost

        trace.applied_bess_kw.append(applied)
        trace.grid_import_kw.append(grid_import)
        trace.soc_kwh.append(soc)
        trace.curtailed_pv_kw.append(curtailed)
        trace.energy_cost.append(energy_cost)
        trace.period.append(cfg.period_schedule[t])
        trace.act_seconds.append(act_s)

        load_hist.append(load); pv_hist.append(pv); net_hist.append(load - pv)
        grid_hist.append(grid_import); bess_hist.append(applied); soc_hist.append(soc)
        if temp_hist is not None:
            temp_hist.append(scenario.temp_c[t])
        if ghi_hist is not None:
            ghi_hist.append(scenario.ghi_wm2[t])

    return RunResult(ok=True, score=None, trace=trace, failure_reason=None,
                     scenario_id=scenario.scenario_id, config_hash=scenario.config_hash)
