from __future__ import annotations
import dataclasses
import math
from bess_contest.datamodel import CARBON_METADATA_FIELDS, Config, Scenario, Trace, Score
from bess_contest import simulator as sim
from bess_contest import retail_tariff


#: 超約用電, 台電電價表 §七(二)2: the month's peak demand above the contract is
#: billed as EXTRA 基本電費 -- the excess kW up to +10% of the contract at
#: OVER_TIER2 x the capacity rate, anything beyond at OVER_TIER3 x. It never
#: touches 流動電費: a kWh costs its TOU price whether or not you are over.
OVER_CONTRACT_BAND_FRAC = 0.10
OVER_TIER2 = 2.0
OVER_TIER3 = 3.0

# Retained for pre-profile scenarios (Taiwan grid, MOEA 2023).
EMISSION_FACTOR_KG_PER_KWH = 0.494


def carbon_metadata(config: Config) -> dict:
    """Persist the method with new results; legacy result shapes stay unchanged."""
    if not config.carbon_intensity_schedule_kg_per_kwh:
        return {}
    return {**{name: getattr(config, name) for name in CARBON_METADATA_FIELDS},
            "carbon_method": "hourly_profile"}


def _carbon_kg(trace: Trace, config: Config) -> float:
    schedule = config.carbon_intensity_schedule_kg_per_kwh
    if not schedule:
        return sum(trace.grid_import_kw) * config.slot_length_h * EMISSION_FACTOR_KG_PER_KWH
    if len(trace.grid_import_kw) != len(schedule):
        raise ValueError("carbon schedule and import trace must have the same length")
    return sum(kw * factor for kw, factor in zip(trace.grid_import_kw, schedule)) * config.slot_length_h


def _over_contract_surcharge(peak_kw: float, contract: float, rate: float) -> float:
    """Extra 基本電費 for a month whose peak demand exceeded the contract.

    基本電費 = (contract + 2 x excess_within_10% + 3 x excess_beyond) x rate,
    of which this returns the surcharge part. The excess kW are billed at the
    full 2x/3x -- they carry no 1x of their own, because the base charge covers
    only the contracted kW.

    Only the month's single highest demand matters: one bad slot costs exactly
    what a whole month over the line would.
    """
    excess = max(0.0, peak_kw - contract)
    if excess <= 0.0:
        return 0.0
    tier2 = min(excess, OVER_CONTRACT_BAND_FRAC * contract)
    tier3 = excess - tier2
    return (tier2 * OVER_TIER2 + tier3 * OVER_TIER3) * rate


def _score_monthly(trace: Trace, config: Config) -> Score:
    months = config.billing_month_schedule
    rates = config.demand_rate_schedule
    contract = config.contract_capacity_kw
    energy_cost = float(sum(trace.energy_cost))
    base = surcharge = 0.0
    i, n = 0, len(months)
    while i < n:
        j = i
        while j < n and months[j] == months[i]:
            j += 1
        rate = rates[i]  # first-day rule: the month's first slot's rate bills the month
        peak_m = max(trace.grid_import_kw[i:j]) if trace.grid_import_kw[i:j] else 0.0
        if contract > 0:
            # Contracted capacity is bought outright, used or not; going over it
            # surcharges the month's PEAK kW, never the energy.
            base += contract * rate
            surcharge += _over_contract_surcharge(peak_m, contract, rate)
        else:
            base += peak_m * rate    # no contract: bill the month's actual peak
        i = j
    peak = max(trace.grid_import_kw) if trace.grid_import_kw else 0.0
    return Score(
        total_bill=energy_cost + base + surcharge,
        energy_cost=energy_cost,
        demand_cost=base + surcharge,
        peak_import_kw=peak,
        base_cost=base, surcharge_cost=surcharge,
    )


def score_trace(trace: Trace, config: Config) -> Score:
    if config.retail_tariff is not None:
        if len(trace.grid_import_kw) != config.horizon_slots or len(trace.energy_cost) != config.horizon_slots:
            raise ValueError("retail trace must have exactly horizon_slots values")
        energy = float(sum(trace.energy_cost))
        demand = sum(max(trace.grid_import_kw[t] for t in indices) * rate
                     for indices, rate in retail_tariff.demand_groups(config))
        return Score(total_bill=energy + demand + retail_tariff.fixed_cost(config),
                     energy_cost=energy, demand_cost=demand, base_cost=demand,
                     peak_import_kw=max(trace.grid_import_kw, default=0.0),
                     carbon_kg=_carbon_kg(trace, config))
    if config.billing_month_schedule:
        return dataclasses.replace(_score_monthly(trace, config), carbon_kg=_carbon_kg(trace, config))
    energy_cost = float(sum(trace.energy_cost))
    peak = max(trace.grid_import_kw) if trace.grid_import_kw else 0.0
    demand_cost = peak * config.demand_charge_rate
    return Score(
        total_bill=energy_cost + demand_cost,
        energy_cost=energy_cost,
        demand_cost=demand_cost,
        peak_import_kw=peak,
        carbon_kg=_carbon_kg(trace, config),
    )


def with_savings(score: Score, no_bess_bill: float) -> Score:
    pct = None if no_bess_bill == 0 else (no_bess_bill - score.total_bill) / no_bess_bill * 100.0
    return Score(
        total_bill=score.total_bill, energy_cost=score.energy_cost,
        demand_cost=score.demand_cost, peak_import_kw=score.peak_import_kw,
        savings_pct=pct, base_cost=score.base_cost, surcharge_cost=score.surcharge_cost,
        carbon_kg=score.carbon_kg,
    )


class _Idle:
    def __init__(self, config: Config): pass
    def act(self, obs) -> float: return 0.0


class _GreedyTOU:
    """Charge during offpeak (until nearly full), discharge at full power during
    peak/partial (until nearly empty). Under a demand charge the offpeak charge is
    capped (gated) at the greater of the running import peak and the recent (24h)
    no-BESS net-load peak, so charging is bounded by what a no-BESS horizon would
    already show rather than being pushed to full power. This does not guarantee the
    running peak itself is never exceeded."""
    #: Causal-mode nowcast bias (kW), mirroring the reference strategies: an
    #: underestimated net load lets the charge gate spike a new monthly peak.
    NOWCAST_MARGIN_KW = 50.0

    def __init__(self, config: Config):
        self.pmax = config.power_max_kw
        self.hi = config.soc_max_frac
        self.lo = config.soc_min_frac

    def act(self, obs) -> float:
        soc_frac = obs.soc_frac
        if obs.period == "offpeak" and soc_frac < self.hi:
            if obs.demand_charge_rate <= 0:
                return self.pmax                       # no demand penalty: charge freely
            # Cap charge at the greater of the running peak and the recent no-BESS net-load
            # peak, keeping the induced import bounded by the no-BESS horizon peak rather
            # than strictly below the running peak (avoids an outsized demand spike).
            # CAUSAL CHARGE GATES ARE PV-FREE (2026-08-02, measured on the graded
            # years): import = load - pv + charge, and pv can collapse within the
            # hour (clouds on a 1,890 kWp array move net by hundreds of kW), so a
            # net-based estimate under-gates and the monthly peak ratchets up --
            # net-gated greedy LOST 8% to idle. Estimate load alone, assume pv=0.
            net = obs.net_load_kw
            if math.isnan(net):
                net = max(obs.load_history_kw[-1],
                          obs.load_history_kw[0]) + self.NOWCAST_MARGIN_KW
            cap = max(obs.running_peak_import_kw, max(obs.net_load_history_kw))
            return max(0.0, min(self.pmax, cap - net))
        if obs.period in ("peak", "partial_peak") and soc_frac > self.lo:
            return -self.pmax
        return 0.0


def baseline_no_bess_trace(scenario: Scenario) -> Trace:
    """The idle (no-BESS) dispatch trace. Callers slice it per segment with
    score_segments; baseline_no_bess() is its whole-horizon score."""
    r = sim.run(_Idle, scenario)
    assert r.ok and r.trace is not None
    return r.trace


def baseline_no_bess(scenario: Scenario) -> Score:
    return score_trace(baseline_no_bess_trace(scenario), scenario.config)


def baseline_greedy_tou(scenario: Scenario) -> Score:
    r = sim.run(_GreedyTOU, scenario)
    assert r.ok and r.trace is not None
    return score_trace(r.trace, scenario.config)


def optimal_contract(scenario: Scenario, candidates=None) -> tuple[int, float]:
    """Whole-kW contract minimizing the no-BESS bill on this scenario.

    Runs the idle baseline ONCE; the no-BESS trace is contract-independent, so
    each candidate is just a re-scoring of the same trace.
    """
    import math
    r = sim.run(_Idle, scenario)
    assert r.ok and r.trace is not None
    if candidates is None:
        max_load = max(scenario.load_kw)
        candidates = range(math.ceil(0.5 * max_load), math.floor(1.2 * max_load) + 1)
    best_kw, best_bill = None, float("inf")
    for c in candidates:
        cfg = dataclasses.replace(scenario.config, contract_capacity_kw=float(c))
        bill = score_trace(r.trace, cfg).total_bill
        if bill < best_bill:
            best_kw, best_bill = int(c), bill
    return best_kw, best_bill


def _slice_trace(trace: Trace, a: int, b: int) -> Trace:
    return Trace(
        applied_bess_kw=trace.applied_bess_kw[a:b],
        grid_import_kw=trace.grid_import_kw[a:b],
        soc_kwh=trace.soc_kwh[a:b],
        curtailed_pv_kw=trace.curtailed_pv_kw[a:b],
        energy_cost=trace.energy_cost[a:b],
        period=trace.period[a:b],
        act_seconds=trace.act_seconds[a:b],
    )


def _slice_config(config: Config, a: int, b: int) -> Config:
    return dataclasses.replace(
        config, horizon_slots=b - a,
        price_schedule=config.price_schedule[a:b],
        period_schedule=config.period_schedule[a:b],
        billing_month_schedule=config.billing_month_schedule[a:b],
        demand_rate_schedule=config.demand_rate_schedule[a:b],
        demand_period_schedule=config.demand_period_schedule[a:b],
        carbon_intensity_schedule_kg_per_kwh=config.carbon_intensity_schedule_kg_per_kwh[a:b],
    )


def score_segments(trace: Trace, config: Config, segments) -> dict[str, Score]:
    """Per-segment Scores from ONE continuous trace.

    segments: iterable of (name, start, end), end-exclusive — e.g.
    Scenario.segments. Slicing keeps month boundaries because the v3 split
    falls on year boundaries.
    """
    months = config.billing_month_schedule
    for name, a, b in segments:
        if months and 0 < a < len(months) and months[a - 1] == months[a]:
            raise ValueError(f"segment {name!r} starts mid-billing-month at slot {a}")
    return {name: score_trace(_slice_trace(trace, a, b), _slice_config(config, a, b))
            for name, a, b in segments}
