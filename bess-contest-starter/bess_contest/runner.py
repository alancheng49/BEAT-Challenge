# bess_contest/runner.py
from __future__ import annotations
import argparse
import importlib.util
import json
import os
import sys
import time


def act_budget_ms(n_slots: int | None = None) -> float:
    """Milliseconds one `act()` may average inside the sandbox.

    Read from `datamodel` rather than written down here, so an event that changes
    the wall clock moves what the runner tells participants.
    """
    from bess_contest import datamodel
    if n_slots is None:
        n_slots = datamodel.SCORED_SLOTS
    return datamodel.SANDBOX_WALL_CLOCK_S * 1000.0 / n_slots


def load_strategy_from_file(path: str) -> type:
    spec = importlib.util.spec_from_file_location("_submitted_strategy", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "Strategy"):
        raise ValueError("submitted file must define a class named `Strategy`")
    return getattr(module, "Strategy")


def _carbon_result(score, scenario) -> dict:
    # Keep numeric imports deferred so --sandbox-limits can pin BLAS first.
    from bess_contest.scoring import carbon_metadata
    cfg = scenario.config
    years = cfg.horizon_slots * cfg.slot_length_h / 8760.0
    metadata = carbon_metadata(cfg) or {
        "carbon_method": "annual_fixed", "carbon_source": "MOEA 2023",
        "carbon_reference_year": 2023, "carbon_region": "TW",
    }
    return {"carbon_kg": score.carbon_kg,
            "carbon_t_per_year": score.carbon_kg / 1000.0 / years, **metadata}


def _billing_result(score, scenario) -> dict:
    from bess_contest.retail_tariff import billing_metadata
    metadata = billing_metadata(scenario.config)
    if not metadata:
        return {}
    return dict(metadata, fixed_cost=max(0., score.total_bill - score.energy_cost - score.demand_cost))


def run_strategy_file(strategy_path: str, scenario_dir: str) -> dict:
    # Deferred: --sandbox-limits can only pin BLAS threads if these are still
    # unimported when main() sets OMP/OPENBLAS/MKL_NUM_THREADS. loader pulls in
    # pandas (and pandas pulls in numpy), and simulator/scoring do numeric work
    # of their own -- OpenBLAS and MKL size their thread pool once, at library
    # init, and ignore the env vars afterwards. Do not hoist these back to the
    # top of the file; that silently breaks the flag. See act_budget_ms's
    # sibling test, test_importing_the_runner_does_not_preload_numpy.
    from bess_contest import loader, scoring
    from bess_contest import simulator as sim
    scenario = loader.load_scenario(scenario_dir)
    try:
        strat_cls = load_strategy_from_file(strategy_path)
    except Exception as exc:  # noqa: BLE001 -- a malformed submission is a clean failure, not a crash
        return {"ok": False, "failure_reason": f"{type(exc).__name__}: {exc}"}
    result = sim.run(strat_cls, scenario)
    if not result.ok:
        return {"ok": False, "failure_reason": result.failure_reason}
    score = scoring.score_trace(result.trace, scenario.config)
    no_bess = scoring.baseline_no_bess(scenario)
    score = scoring.with_savings(score, no_bess.total_bill)
    return {
        "ok": True,
        "failure_reason": None,
        "total_bill": score.total_bill,
        "energy_cost": score.energy_cost,
        "demand_cost": score.demand_cost,
        "peak_import_kw": score.peak_import_kw,
        "savings_pct": score.savings_pct,
        "no_bess_bill": no_bess.total_bill,
        **_carbon_result(score, scenario),
        **_billing_result(score, scenario),
        "max_act_ms": max(result.trace.act_seconds) * 1000.0 if result.trace.act_seconds else 0.0,
        "total_act_s": sum(result.trace.act_seconds),
        "mean_act_ms": (sum(result.trace.act_seconds) / len(result.trace.act_seconds) * 1000.0
                        if result.trace.act_seconds else 0.0),
    }


def run_strategy_set(strategy_path: str, set_dir: str, *, budget_s: float | None = None) -> dict:
    """Score one strategy on every building of a scenario set, in manifest order, a
    fresh Strategy per building -- the shape the server scores (spec 2026-10-21 §3).

    Stops at the first failing building: the result keeps the buildings scored so far,
    names the failure, and carries no mean. `budget_s` only flags buildings whose wall
    time exceeded it; the server's per-building budget is the Rules page's figure.
    """
    from bess_contest import scenario_set, scoring
    from bess_contest import simulator as sim
    out: dict = {"ok": True, "set_id": None, "set_hash": None, "kind": None,
                 "buildings": {}, "mean_savings_pct": None, "failed": None}
    try:
        s = scenario_set.load_set(set_dir)
    except scenario_set.SetError as exc:
        out["ok"] = False
        out["failed"] = {"building": None, "role": None, "failure_reason": str(exc)}
        return out
    out.update(set_id=s.set_id, set_hash=s.set_hash, kind=s.kind)
    try:
        strat_cls = load_strategy_from_file(strategy_path)
    except Exception as exc:  # noqa: BLE001 -- a malformed submission is a clean failure, not a crash
        out["ok"] = False
        out["failed"] = {"building": None, "role": None,
                         "failure_reason": f"{type(exc).__name__}: {exc}"}
        return out
    for b in s.buildings:
        scenario = scenario_set.load_building(s, b)
        t0 = time.perf_counter()
        result = sim.run(strat_cls, scenario)
        wall = time.perf_counter() - t0
        if not result.ok:
            out["ok"] = False
            out["failed"] = {"building": b.name, "role": b.role,
                             "failure_reason": result.failure_reason or "unknown failure"}
            return out
        score = scoring.score_trace(result.trace, scenario.config)
        no_bess = scoring.baseline_no_bess(scenario)
        score = scoring.with_savings(score, no_bess.total_bill)
        acts = result.trace.act_seconds
        out["buildings"][b.name] = {
            "role": b.role,
            "total_bill": score.total_bill,
            "no_bess_bill": no_bess.total_bill,
            "savings_pct": score.savings_pct,
            "peak_import_kw": score.peak_import_kw,
            "energy_cost": score.energy_cost,
            "demand_cost": score.demand_cost,
            **_carbon_result(score, scenario),
            **_billing_result(score, scenario),
            "mean_act_ms": (sum(acts) / len(acts) * 1000.0) if acts else 0.0,
            "max_act_ms": (max(acts) * 1000.0) if acts else 0.0,
            "total_act_s": sum(acts),
            "wall_s": wall,
            "over_budget": budget_s is not None and wall > budget_s,
        }
    pcts = [v["savings_pct"] for v in out["buildings"].values()]
    out["mean_savings_pct"] = sum(pcts) / len(pcts)
    return out


def _print_set_result(res: dict, budget_s: float | None) -> None:
    if res["set_id"] is not None:
        print(f"Set {res['set_id']} ({res['set_hash']}, {res['kind']}) -- "
              f"{len(res['buildings'])} building(s) scored")
    if res["buildings"]:
        currencies = {b.get('billing_currency', 'NTD') for b in res['buildings'].values()}
        currency = 'USD' if currencies == {'USD'} else 'NT$' if currencies == {'NTD'} else ''
        bill_label = f'bill {currency}'.strip()
        print(f"{'building':<9}{'role':<10}{'savings':>9}{bill_label:>15}{'peak kW':>10}{'CO2e t/yr':>12}"
              f"{'act ms':>9}{'wall s':>8}")
        for name, b in res["buildings"].items():
            flag = "   OVER BUDGET" if b["over_budget"] else ""
            bill_text = f"{b['total_bill']:,.0f}"
            if len(currencies) > 1:
                bill_text += ' ' + b.get('billing_currency', 'NTD')
            print(f"{name:<9}{b['role']:<10}{b['savings_pct']:>8.2f}%{bill_text:>15}"
                  f"{b['peak_import_kw']:>10.1f}{b['carbon_t_per_year']:>12.1f}"
                  f"{b['mean_act_ms']:>9.2f}{b['wall_s']:>8.1f}{flag}")
    if res["ok"]:
        print(f"Mean savings: {res['mean_savings_pct']:.2f} %  (equal weight per building)")
        if budget_s is not None:
            over = [n for n, b in res["buildings"].items() if b["over_budget"]]
            if over:
                print(f"WARNING: {len(over)} building(s) over the {budget_s:g} s per-building "
                      f"budget: {', '.join(over)} -- the server fails the whole upload for one.")
            else:
                print(f"Every building finished inside the {budget_s:g} s per-building budget "
                      f"(act() time plus the local simulator; the server also pays container "
                      f"start-up and one round-trip per slot).")
    else:
        f = res["failed"]
        if f["building"] is None:
            print(f"FAILED: {f['failure_reason']}")
            if "not a scenario set" in f["failure_reason"]:
                print("  (for a single scenario directory use --scenario instead of --set)")
        else:
            print(f"FAILED on {f['building']} ({f['role']}): {f['failure_reason']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a BESS strategy against a scenario or a scenario set.")
    parser.add_argument("--strategy", required=True, help="path to a .py file defining `Strategy`")
    parser.add_argument("--scenario", help="scenario directory (timeseries.parquet + scenario.yaml)")
    parser.add_argument("--set", dest="set_dir",
                        help="scenario-set directory (manifest.yaml + one directory per building); "
                             "scores every building, a fresh Strategy each, and prints the mean")
    parser.add_argument("--budget-s", type=float, default=None,
                        help="per-building wall-clock budget to warn against (the Rules page states "
                             "the event's figure; it is a warning here, a failure on the server)")
    parser.add_argument("--json", help="write the result dict to this JSON path")
    parser.add_argument("--sandbox-limits", action="store_true",
                        help="pin BLAS to one thread, as the scoring sandbox does")
    args = parser.parse_args(argv)
    if bool(args.scenario) == bool(args.set_dir):
        parser.error("exactly one of --scenario or --set is required")

    if args.sandbox_limits:
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = "1"

    if args.set_dir:
        res = run_strategy_set(args.strategy, args.set_dir, budget_s=args.budget_s)
        if args.json:
            with open(args.json, "w") as fh:
                json.dump(res, fh, indent=2)
        _print_set_result(res, args.budget_s)
        return 0 if res["ok"] else 1

    res = run_strategy_file(args.strategy, args.scenario)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=2)

    if not res["ok"]:
        print(f"FAILED: {res['failure_reason']}")
        return 1
    currency = 'USD' if res.get('billing_currency') == 'USD' else 'NT$'
    print(f"Total bill:   {currency} {res['total_bill']:.2f}")
    print(f"  energy:     {currency} {res['energy_cost']:.2f}")
    print(f"  demand:     {currency} {res['demand_cost']:.2f}  (peak {res['peak_import_kw']:.1f} kW)")
    if 'fixed_cost' in res:
        print(f"  fixed:      {currency} {res['fixed_cost']:.2f}")
    print(f"No-BESS bill: {currency} {res['no_bess_bill']:.2f}")
    print(f"Savings:      {res['savings_pct']:.2f} %")
    print(f"Carbon:       {res['carbon_t_per_year']:.1f} t CO2e/yr "
          f"({res['carbon_source']}, reference year {res['carbon_reference_year']}, "
          f"{res['carbon_method']})")
    from bess_contest import datamodel
    budget = act_budget_ms()
    wall = datamodel.SANDBOX_WALL_CLOCK_S
    # act() time ONLY. The scored run also pays container startup and one RPC
    # round-trip per slot out of the same wall clock, so this figure is a floor,
    # never a headroom estimate -- say so, rather than printing a bare "fits" that
    # a strategy sitting just under the line would be killed for believing.
    projected = res["mean_act_ms"] * datamodel.SCORED_SLOTS / 1000.0
    print(f"act():        max {res['max_act_ms']:.2f} ms, avg {res['mean_act_ms']:.2f} ms")
    print(f"Sandbox budget: {wall} s per scored run "
          f"(~{budget:.1f} ms/act over {datamodel.SCORED_SLOTS:,} slots)")
    print(f"  at this rate your act() calls alone would use {projected:.1f} s "
          f"of the {wall} s" + (" -- this will time out." if projected > wall else "."))
    if projected <= wall:
        print("  Container startup and one round-trip per slot come out of that budget too.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
