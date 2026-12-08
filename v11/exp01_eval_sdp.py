"""Experiment 1: Head-to-head Evaluation & Direct Bill-Savings Optimization of 1D Bellman SDP
against v10 LP across Fold 0 (16 bldgs), South->North (12 bldgs), and Full 64-bldg 4-fold OOF.

Usage (on Colab Pro):
  # 1. Screen 6 SDP configurations on Fold 0 + South->North (~3-5 min on 8-12 vCPU)
  python v11/exp01_eval_sdp.py screen --workers 8 --out-dir /content/drive/MyDrive/BEAT_v11_outputs

  # 2. Directly optimize SDP parameters on bill savings (Fold 0 + South->North check)
  python v11/exp01_eval_sdp.py opt --workers 8 --out-dir /content/drive/MyDrive/BEAT_v11_outputs

  # 3. Full 64-building 4-fold Unseen OOF + South->North verification
  python v11/exp01_eval_sdp.py cv64 --config-json /content/drive/MyDrive/BEAT_v11_outputs/best_sdp_cfg.json --workers 8 --out-dir /content/drive/MyDrive/BEAT_v11_outputs
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STARTER_DIR = os.path.join(REPO_DIR, "bess-contest-starter")
TRAINING_DIR = os.path.join(STARTER_DIR, "training")
BASELINE_DIR = os.path.join(REPO_DIR, "baseline_v10")
FOLDS_PATH = os.path.join(BASELINE_DIR, "folds.json")
V10_STRAT_PATH = os.path.join(BASELINE_DIR, "my_strategy.py")

sys.path.insert(0, STARTER_DIR)
sys.path.insert(0, os.path.join(REPO_DIR, "v11"))

from bess_contest import loader, scoring, simulator as sim
from sdp_controller import BellmanSDPStrategy, SDPConfig

VA_SOUTH = ["b13", "b15", "b29", "b31", "b35", "b37", "b45", "b53", "b55", "b57", "b61", "b63"]

# Worker-local cache to avoid reloading scenarios/weights repeatedly across sweeps
_W_CACHE: dict = {}
_SC_CACHE: dict = {}
_NO_BESS_CACHE: dict = {}
_V10_MOD = None
_V11_FEAT = None


def _get_forecaster_cls(model_family: str):
    global _V10_MOD, _V11_FEAT
    if model_family == "v11":
        if _V11_FEAT is None:
            import features_v11 as _f11
            _V11_FEAT = _f11
        return _V11_FEAT.BuildingStateV11, _V11_FEAT.prepare_fast_trees, _V11_FEAT.fast_predict
    if _V10_MOD is None:
        spec = importlib.util.spec_from_file_location("v10_base_mod", V10_STRAT_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _V10_MOD = mod
    return _V10_MOD._BuildingStateV7, _V10_MOD._prepare_fast_trees, _V10_MOD._fast_predict


def _load_prepared_weights(w_path: str, model_family: str):
    key = (w_path, model_family)
    if key not in _W_CACHE:
        _, prep_fn, _ = _get_forecaster_cls(model_family)
        with np.load(w_path, allow_pickle=False) as d:
            raw = {k: d[k] for k in d.files}
        _W_CACHE[key] = prep_fn(raw)
    return _W_CACHE[key]


def _eval_one_building(args):
    bname, w_path, model_family, controller_kind, cfg_dict = args
    if bname not in _SC_CACHE:
        sc = loader.load_scenario(os.path.join(TRAINING_DIR, bname))
        _SC_CACHE[bname] = sc
        _NO_BESS_CACHE[bname] = scoring.baseline_no_bess(sc)
    sc = _SC_CACHE[bname]
    nb = _NO_BESS_CACHE[bname]
    W = _load_prepared_weights(w_path, model_family)
    state_cls, _, fp_fn = _get_forecaster_cls(model_family)

    if controller_kind == "lp":
        # Evaluate v10's LP controller paired with either v10 or v11 forecaster (2x2 ablation!)
        _get_forecaster_cls("v10")
        v10_mod = _V10_MOD

        class _LPWrapper(v10_mod.Strategy):
            def __init__(self, cfg):
                os.environ["BEAT_WEIGHTS"] = w_path
                super().__init__(cfg)
                self.W = W
                if model_family == "v11":
                    self.st = state_cls(cfg, W["prior_shapes"])
                    self.S_scale = max(self.st.S, 1.0)
                    self.pv_kwp = self.st.pv_kwp

        def factory(cfg):
            return _LPWrapper(cfg)
    else:
        scfg = SDPConfig(**cfg_dict)

        def factory(cfg):
            return BellmanSDPStrategy(cfg, W, state_cls, fp_fn, scfg)

    t0 = time.perf_counter()
    res = sim.run(factory, sc)
    wall_s = time.perf_counter() - t0
    if not res.ok or res.trace is None:
        return bname, -999.0, 0.0, 0.0, 999.0, 999.0, wall_s, res.failure_reason
    s = scoring.with_savings(scoring.score_trace(res.trace, sc.config), nb.total_bill)
    e_sav = (nb.energy_cost - s.energy_cost) / nb.total_bill * 100.0
    d_sav = (nb.demand_cost - s.demand_cost) / nb.total_bill * 100.0
    acts_ms = np.asarray(res.trace.act_seconds, dtype=np.float64) * 1000.0
    return (
        bname,
        float(s.savings_pct),
        float(e_sav),
        float(d_sav),
        float(np.mean(acts_ms)),
        float(np.percentile(acts_ms, 95)),
        float(wall_s),
        None,
    )


def eval_split(pool, bnames, w_map, model_family, scfg: SDPConfig, controller_kind: str = "sdp"):
    cfg_dict = dataclasses.asdict(scfg)
    tasks = [(b, w_map[b], model_family, controller_kind, cfg_dict) for b in bnames]
    rows = list(pool.map(_eval_one_building, tasks))
    out = {}
    for b, sav, es, ds, ms_m, ms_p95, ws, err in rows:
        out[b] = dict(savings_pct=sav, e_sav=es, d_sav=ds, act_ms_mean=ms_m, act_ms_p95=ms_p95, wall_s=ws, error=err)
    return out


def summarize(tag: str, res: dict, base_scores: dict | None = None):
    vals = np.array([v["savings_pct"] for v in res.values()], dtype=np.float64)
    es = np.mean([v["e_sav"] for v in res.values()])
    ds = np.mean([v["d_sav"] for v in res.values()])
    ms_m = np.mean([v["act_ms_mean"] for v in res.values()])
    ms_p95 = np.max([v["act_ms_p95"] for v in res.values()])
    n_err = sum(1 for v in res.values() if v["error"] is not None)
    mean_v = float(np.mean(vals))
    med_v = float(np.median(vals))
    min_v = float(np.min(vals))
    diff_str = ""
    if base_scores:
        diffs = [res[b]["savings_pct"] - base_scores[b] for b in res if b in base_scores]
        if diffs:
            w = sum(d > 1e-4 for d in diffs)
            l = sum(d < -1e-4 for d in diffs)
            t = len(diffs) - w - l
            diff_str = f" | vs v10: {np.mean(diffs):+.3f}% ({w}W/{l}L/{t}T)"
    print(
        f"  [{tag:20s}] mean={mean_v:6.3f}% med={med_v:5.2f}% min={min_v:5.2f}% "
        f"(E={es:+.2f}%, D={ds:+.2f}%) | act={ms_m:.2f}ms (p95={ms_p95:.2f}ms) err={n_err}{diff_str}",
        flush=True,
    )
    return mean_v


def _parse_baseline_json(path: str) -> dict[str, float]:
    out: dict[str, float] = {}
    if not os.path.exists(path):
        return out
    d = json.load(open(path))
    if isinstance(d, dict) and isinstance(d.get("rows"), list):
        for r in d["rows"]:
            if isinstance(r, dict) and "name" in r and "savings_pct" in r:
                out[str(r["name"])] = float(r["savings_pct"])
        return out
    if isinstance(d, dict):
        for k, v in d.items():
            if k.startswith("b") and isinstance(v, (int, float)):
                out[k] = float(v)
            elif k.startswith("b") and isinstance(v, dict) and "savings_pct" in v:
                out[k] = float(v["savings_pct"])
    return out


def load_v10_baselines():
    return (
        _parse_baseline_json(os.path.join(BASELINE_DIR, "v10_v7c42_cv64.json")),
        _parse_baseline_json(os.path.join(BASELINE_DIR, "v10_v7c42_south.json")),
    )


def resolve_weights(weights_dir: str, prefix: str, folds):
    w_f0 = {b: os.path.join(weights_dir, f"{prefix}_fold0.npz") for b in folds[0]}
    w_south = {b: os.path.join(weights_dir, f"{prefix}_south.npz") for b in VA_SOUTH}
    w_cv64 = {}
    for fid, blist in enumerate(folds):
        wp = os.path.join(weights_dir, f"{prefix}_fold{fid}.npz")
        for b in blist:
            w_cv64[b] = wp
    return w_f0, w_south, w_cv64


def screen_presets():
    return [
        ("v111_base_b10",   SDPConfig(G=25, H=36, beta=1.00, beta_fut_ratio=1.00, split_pv_p=0.06, use_chg_gate=True)),
        ("v111_bf080",      SDPConfig(G=25, H=36, beta=1.00, beta_fut_ratio=0.80, split_pv_p=0.06, use_chg_gate=True)),
        ("v111_bf065",      SDPConfig(G=25, H=36, beta=1.00, beta_fut_ratio=0.65, split_pv_p=0.06, use_chg_gate=True)),
        ("v111_lowB_085",   SDPConfig(G=25, H=36, beta=0.85, beta_fut_ratio=0.85, split_pv_p=0.06, use_chg_gate=True)),
        ("v111_noSplitPV",  SDPConfig(G=25, H=36, beta=1.00, beta_fut_ratio=0.85, split_pv_p=0.00, use_chg_gate=True)),
        ("v111_strongPV",   SDPConfig(G=25, H=36, beta=1.00, beta_fut_ratio=0.85, split_pv_p=0.10, use_chg_gate=True)),
        ("v111_win2h_chg",  SDPConfig(G=25, H=36, beta=1.00, beta_fut_ratio=0.85, split_pv_p=0.06, win2h_chg_w=0.80, c_rate_cap=0.25)),
        ("v111_H48_G33",    SDPConfig(G=33, H=48, beta=1.00, beta_fut_ratio=0.85, split_pv_p=0.06, use_chg_gate=True)),
    ]


def run_coordinate_opt(pool, folds, w_f0, w_south, model_family, init_cfg: SDPConfig, base_cv64, base_south, out_dir):
    """Direct Decision-Focused coordinate search optimizing real Fold 0 savings with South->North guard."""
    print("\n=== DIRECT BILL-SAVINGS OPTIMIZATION (Coordinate Search on Fold 0 + South->North Guard) ===", flush=True)
    best_cfg = dataclasses.replace(init_cfg)
    r_f0 = eval_split(pool, folds[0], w_f0, model_family, best_cfg)
    r_so = eval_split(pool, VA_SOUTH, w_south, model_family, best_cfg)
    best_f0 = summarize("init_F0", r_f0, base_cv64)
    best_so = summarize("init_South", r_so, base_south)
    # Composite selection criterion protects out-of-distribution generalization (South->North!)
    best_obj = 0.50 * best_f0 + 0.50 * best_so

    grid_specs = [
        ("beta",           [0.75, 0.88, 1.00, 1.15, 1.30]),
        ("beta_fut_ratio", [0.55, 0.70, 0.85, 1.00, 1.15]),
        ("ufut_scale",     [0.55, 0.70, 0.85, 1.00, 1.15]),
        ("u0_scale",       [0.85, 0.95, 1.05, 1.15, 1.25]),
        ("split_pv_p",     [0.00, 0.03, 0.06, 0.10, 0.14]),
        ("c_rate_cap",     [0.30, 0.42, 0.50, 0.70, 1.00]),
        ("ramp_guard_chg", [0.85, 0.95, 1.00, 1.08]),
        ("fut_floor_frac", [0.55, 0.65, 0.78]),
        ("win2h_chg_w",    [0.00, 0.72, 0.85]),
        ("pv_trust",       [0.62, 0.78, 0.90, 1.00]),
        ("k_chg0",         [1.05, 1.30, 1.55]),
        ("chg_guard_beta", [1.00, 1.40, 1.90]),
        ("tail_mult",      [1.10, 1.25, 1.45]),
        ("hold_w",         [0.0002, 0.0005, 0.002, 0.008]),
        ("G",              [25, 33]),
        ("H",              [36, 48]),
    ]

    history = []
    for round_id in range(2):
        improved_any = False
        print(f"\n--- Coordinate Sweep Round {round_id + 1} (obj={best_obj:.4f} | F0={best_f0:.3f}%, South={best_so:.3f}%) ---", flush=True)
        for pname, candidates in grid_specs:
            cur_val = getattr(best_cfg, pname)
            for cand in candidates:
                if cand == cur_val:
                    continue
                try_cfg = dataclasses.replace(best_cfg, **{pname: cand})
                rf = eval_split(pool, folds[0], w_f0, model_family, try_cfg)
                rs = eval_split(pool, VA_SOUTH, w_south, model_family, try_cfg)
                mf = float(np.mean([v["savings_pct"] for v in rf.values()]))
                ms = float(np.mean([v["savings_pct"] for v in rs.values()]))
                obj = 0.50 * mf + 0.50 * ms
                tag = f"{pname}={cand}"
                mark = " *** NEW BEST!" if obj > best_obj + 1e-4 else ""
                print(f"  {tag:24s} -> F0={mf:6.3f}% | South={ms:6.3f}% | obj={obj:6.4f}{mark}", flush=True)
                history.append(dict(param=pname, val=cand, f0=mf, south=ms, obj=obj))
                if obj > best_obj + 1e-4:
                    best_obj, best_f0, best_so = obj, mf, ms
                    best_cfg = try_cfg
                    cur_val = cand
                    improved_any = True
                    os.makedirs(out_dir, exist_ok=True)
                    with open(os.path.join(out_dir, f"best_sdp_cfg_{model_family}.json"), "w") as f:
                        json.dump(dataclasses.asdict(best_cfg), f, indent=2)
        if not improved_any:
            break

    print(f"\n=== OPT COMPLETE: F0={best_f0:.3f}%, South={best_so:.3f}%, obj={best_obj:.4f} ===", flush=True)
    print(json.dumps(dataclasses.asdict(best_cfg), indent=2), flush=True)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"opt_history_{model_family}.json"), "w") as f:
        json.dump(dict(best_cfg=dataclasses.asdict(best_cfg), best_f0=best_f0, best_south=best_so, history=history), f, indent=2)
    return best_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=["screen", "opt", "cv64", "lp_ablation"])
    ap.add_argument("--model-family", choices=["v10", "v11"], default="v10")
    ap.add_argument("--weights-dir", default=os.path.join(BASELINE_DIR, "cv_weights_v7"))
    ap.add_argument("--weights-prefix", default="weights_v7c42")
    ap.add_argument("--config-json", default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    ap.add_argument("--out-dir", default=os.path.join(REPO_DIR, "outputs"))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(FOLDS_PATH) as f:
        folds = json.load(f)
    base_cv64, base_south = load_v10_baselines()
    w_f0, w_south, w_cv64 = resolve_weights(args.weights_dir, args.weights_prefix, folds)

    print(f"=== BEAT v11 SDP Evaluator | suite={args.suite} | family={args.model_family} | workers={args.workers} ===", flush=True)
    t_start = time.perf_counter()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.suite == "screen":
            summary = []
            best_obj = -1e9
            best_cfg = None
            for name, scfg in screen_presets():
                print(f"\n--- Preset: {name} ---", flush=True)
                rf = eval_split(pool, folds[0], w_f0, args.model_family, scfg)
                rs = eval_split(pool, VA_SOUTH, w_south, args.model_family, scfg)
                mf = summarize(f"{name}_F0", rf, base_cv64)
                ms = summarize(f"{name}_So", rs, base_south)
                obj = 0.50 * mf + 0.50 * ms
                summary.append(dict(name=name, f0=mf, south=ms, obj=obj, cfg=dataclasses.asdict(scfg), detail_f0=rf, detail_south=rs))
                if obj > best_obj:
                    best_obj = obj
                    best_cfg = scfg
            tag_sfx = f"_{args.tag}" if args.tag else ""
            out_p = os.path.join(args.out_dir, f"screen_{args.model_family}{tag_sfx}.json")
            with open(out_p, "w") as f:
                json.dump(summary, f, indent=2)
            with open(os.path.join(args.out_dir, f"best_sdp_cfg_{args.model_family}{tag_sfx}.json"), "w") as f:
                json.dump(dataclasses.asdict(best_cfg), f, indent=2)
            print(f"\nSaved screen results -> {out_p} ({time.perf_counter()-t_start:.1f}s)", flush=True)

        elif args.suite == "opt":
            init_cfg = SDPConfig()
            if args.config_json and os.path.exists(args.config_json):
                raw_cfg = json.load(open(args.config_json))
                valid_keys = {f.name for f in dataclasses.fields(SDPConfig)}
                init_cfg = SDPConfig(**{k: v for k, v in raw_cfg.items() if k in valid_keys})
            run_coordinate_opt(pool, folds, w_f0, w_south, args.model_family, init_cfg, base_cv64, base_south, args.out_dir)

        elif args.suite == "lp_ablation":
            scfg = SDPConfig()
            rf = eval_split(pool, folds[0], w_f0, args.model_family, scfg, controller_kind="lp")
            rs = eval_split(pool, VA_SOUTH, w_south, args.model_family, scfg, controller_kind="lp")
            mf = summarize(f"LP+{args.model_family}_F0", rf, base_cv64)
            ms = summarize(f"LP+{args.model_family}_So", rs, base_south)
            out_p = os.path.join(args.out_dir, f"lp_ablation_{args.model_family}.json")
            with open(out_p, "w") as f:
                json.dump(dict(f0=mf, south=ms, detail_f0=rf, detail_south=rs), f, indent=2)
            print(f"\nSaved LP ablation -> {out_p} ({time.perf_counter()-t_start:.1f}s)", flush=True)

        elif args.suite == "cv64":
            scfg = SDPConfig()
            if args.config_json and os.path.exists(args.config_json):
                raw_cfg = json.load(open(args.config_json))
                valid_keys = {f.name for f in dataclasses.fields(SDPConfig)}
                scfg = SDPConfig(**{k: v for k, v in raw_cfg.items() if k in valid_keys})
            all_b = [b for fl in folds for b in fl]
            r64 = eval_split(pool, all_b, w_cv64, args.model_family, scfg)
            rso = eval_split(pool, VA_SOUTH, w_south, args.model_family, scfg)
            print("\n=== FULL 64-BUILDING 4-FOLD UNSEEN OOF ===", flush=True)
            for fid, fl in enumerate(folds):
                summarize(f"Fold {fid}", {b: r64[b] for b in fl}, base_cv64)
            m64 = summarize("ALL 64 OOF", r64, base_cv64)
            mso = summarize("South->North", rso, base_south)
            # Print top 8 gainers & top 5 losers vs v10
            if base_cv64:
                diffs = sorted([(r64[b]["savings_pct"] - base_cv64[b], b, r64[b]["savings_pct"], base_cv64[b]) for b in all_b if b in base_cv64])
                print("\n  Biggest Losers vs v10:", [(b, f"{d:+.2f}% ({v:.2f} vs {bv:.2f})") for d, b, v, bv in diffs[:6]], flush=True)
                print("  Biggest Gainers vs v10:", [(b, f"{d:+.2f}% ({v:.2f} vs {bv:.2f})") for d, b, v, bv in diffs[-8:][::-1]], flush=True)
            out_p = os.path.join(args.out_dir, f"cv64_{args.model_family}.json")
            with open(out_p, "w") as f:
                json.dump(dict(mean64=m64, south=mso, cfg=dataclasses.asdict(scfg), detail64=r64, detail_south=rso), f, indent=2)
            print(f"\nSaved cv64 results -> {out_p} ({time.perf_counter()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
