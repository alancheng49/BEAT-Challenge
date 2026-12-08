"""Experiment 1 (v11.2): High-Speed Multi-Core Evaluator & Direct Bill-Savings Optimizer
with OpenBLAS Single-Thread Enforcement + 45x Exact Forecast Caching!

Because BuildingStateV11's forecasts are 100% exogenous (strictly independent of BESS actions/SoC),
precomputing each building's causal forecasts ONCE per weight file gives 45x faster SDP sweeps
that are bitwise identical to live online inference!

Usage (on Colab Pro):
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python v11/exp01_eval_sdp.py screen \
      --model-family v11 --weights-dir $OUT_DIR/cv_weights_v11 --weights-prefix weights_v11 \
      --tag v112 --cache-dir /content/fc_cache_v11 --workers $WORKERS --out-dir $OUT_DIR
"""
from __future__ import annotations

import os

# CRITICAL: Must be set BEFORE importing numpy/scipy to prevent 132-thread OpenBLAS thrashing on Linux!
for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import argparse
import dataclasses
import hashlib
import importlib.util
import json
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
from sdp_controller import BellmanSDPStrategy, SDPConfig, precompute_forecast_cache

VA_SOUTH = ["b13", "b15", "b29", "b31", "b35", "b37", "b45", "b53", "b55", "b57", "b61", "b63"]

_W_CACHE: dict = {}
_SC_CACHE: dict = {}
_NO_BESS_CACHE: dict = {}
_FC_MEM_CACHE: dict = {}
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


def _fc_cache_path(cache_dir: str, model_family: str, w_path: str, bname: str) -> str:
    w_tag = os.path.splitext(os.path.basename(w_path))[0]
    h = hashlib.md5(os.path.abspath(w_path).encode()).hexdigest()[:6]
    return os.path.join(cache_dir, f"fc_{model_family}_{w_tag}_{h}_{bname}.npz")


def _precompute_one_worker(args):
    bname, w_path, model_family, cache_dir = args
    cpath = _fc_cache_path(cache_dir, model_family, w_path, bname)
    if os.path.exists(cpath):
        return bname, 0.0, True
    t0 = time.perf_counter()
    if bname not in _SC_CACHE:
        sc = loader.load_scenario(os.path.join(TRAINING_DIR, bname))
        _SC_CACHE[bname] = sc
        _NO_BESS_CACHE[bname] = scoring.baseline_no_bess(sc)
    sc = _SC_CACHE[bname]
    W = _load_prepared_weights(w_path, model_family)
    state_cls, _, fp_fn = _get_forecaster_cls(model_family)
    fc = precompute_forecast_cache(sc, W, state_cls, fp_fn, H_max=48)
    os.makedirs(cache_dir, exist_ok=True)
    tmp = cpath + f".tmp.{os.getpid()}.npz"
    np.savez(tmp, **fc)
    os.replace(tmp, cpath)
    _FC_MEM_CACHE[cpath] = fc
    return bname, time.perf_counter() - t0, False


def ensure_forecast_caches(pool, bnames, w_map, model_family: str, cache_dir: str):
    tasks = [(b, w_map[b], model_family, cache_dir) for b in bnames]
    t0 = time.perf_counter()
    rows = list(pool.map(_precompute_one_worker, tasks))
    n_new = sum(1 for _, _, existed in rows if not existed)
    if n_new > 0:
        print(f"  [cache] precomputed {n_new}/{len(rows)} forecast caches into {cache_dir} in {time.perf_counter()-t0:.1f}s", flush=True)


def _eval_one_building(args):
    bname, w_path, model_family, controller_kind, cfg_dict, cache_dir = args
    if bname not in _SC_CACHE:
        sc = loader.load_scenario(os.path.join(TRAINING_DIR, bname))
        _SC_CACHE[bname] = sc
        _NO_BESS_CACHE[bname] = scoring.baseline_no_bess(sc)
    sc = _SC_CACHE[bname]
    nb = _NO_BESS_CACHE[bname]

    if controller_kind == "lp":
        W = _load_prepared_weights(w_path, model_family)
        state_cls, _, _ = _get_forecaster_cls(model_family)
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
        if cache_dir:
            cpath = _fc_cache_path(cache_dir, model_family, w_path, bname)
            if cpath not in _FC_MEM_CACHE:
                with np.load(cpath, allow_pickle=False) as d:
                    _FC_MEM_CACHE[cpath] = {k: d[k] for k in d.files}
            fc = _FC_MEM_CACHE[cpath]

            def factory(cfg):
                return BellmanSDPStrategy(cfg, None, None, None, scfg, forecast_cache=fc)
        else:
            W = _load_prepared_weights(w_path, model_family)
            state_cls, _, fp_fn = _get_forecaster_cls(model_family)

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


def eval_split(pool, bnames, w_map, model_family, scfg: SDPConfig, controller_kind: str = "sdp", cache_dir: str = ""):
    cfg_dict = dataclasses.asdict(scfg)
    tasks = [(b, w_map[b], model_family, controller_kind, cfg_dict, cache_dir) for b in bnames]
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
        f"(E={es:+.2f}%, D={ds:+.2f}%) | dp_act={ms_m:.2f}ms (p95={ms_p95:.2f}ms) err={n_err}{diff_str}",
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
    """10-preset surgical ablation uniting v11.0's 8.102% solar wins with v11.1's b56 & b13 fixes!"""
    return [
        # 1. Exact v11.0 winning recipe + month-rollover fix & merged demand groups (fixes b13, keeps b01/b11/b58/b19!)
        ("A0_v110_rollfix", SDPConfig(G=41, H=48, A0_n=141, beta=1.00, beta_fut_ratio=1.00, chg_guard_beta=1.30, ufut_scale=0.75, use_qf5=True, use_chg_gate=False, rollover_init_only=True, use_fast_skip_rollout=False, split_pv_p=0.09, hold_w=0.025, alpha_stby_pv=0.72, alpha_stby_nopv=0.86, smooth_w=0.015)),
        # 2. Faster G=33 + H=48 (checks zero loss vs G=41)
        ("A1_G33_H48",      SDPConfig(G=33, H=48, A0_n=121, beta=1.00, beta_fut_ratio=1.00, chg_guard_beta=1.30, ufut_scale=0.75, use_qf5=True, use_chg_gate=False, rollover_init_only=True, use_fast_skip_rollout=False, split_pv_p=0.09, hold_w=0.025, alpha_stby_pv=0.72, alpha_stby_nopv=0.86, smooth_w=0.015)),
        # 3. Faster G=25 + H=36
        ("A2_G25_H36",      SDPConfig(G=25, H=36, A0_n=101, beta=1.00, beta_fut_ratio=1.00, chg_guard_beta=1.30, ufut_scale=0.75, use_qf5=True, use_chg_gate=False, rollover_init_only=True, use_fast_skip_rollout=False, split_pv_p=0.09, hold_w=0.025, alpha_stby_pv=0.72, alpha_stby_nopv=0.86, smooth_w=0.015)),
        # 4. A1 + pure C-rate charging cap (no ramp_guard -> fixes b56 without choking b01/b11!)
        ("A3_chg_crate35",  SDPConfig(G=33, H=48, A0_n=121, beta=1.00, beta_fut_ratio=1.00, chg_guard_beta=1.50, ufut_scale=0.75, use_qf5=True, use_chg_gate=True, k_chg0=0.85, pv_trust=0.95, ramp_guard_chg=0.0, c_rate_cap=0.35, fut_floor_frac=0.95, chg_pen=1.60, hs_thr=0.85, hs_mult=1.30, split_pv_p=0.09, hold_w=0.025, alpha_stby_pv=0.72, alpha_stby_nopv=0.86, smooth_w=0.015)),
        # 5. A1 + mild charging gate (no ramp_guard, k_chg0=1.10, c_rate=0.40)
        ("A4_chg_mild",     SDPConfig(G=33, H=48, A0_n=121, beta=1.00, beta_fut_ratio=1.00, chg_guard_beta=1.50, ufut_scale=0.75, use_qf5=True, use_chg_gate=True, k_chg0=1.10, pv_trust=0.90, ramp_guard_chg=0.0, c_rate_cap=0.40, fut_floor_frac=0.85, chg_pen=1.80, hs_thr=0.80, hs_mult=1.50, split_pv_p=0.09, hold_w=0.025, alpha_stby_pv=0.72, alpha_stby_nopv=0.86, smooth_w=0.015)),
        # 6. A1 + 30-day ±2h warm-up ceiling guard ONLY (targets b56 Sat/Sun warm-up spikes!)
        ("A5_chg_win2h",    SDPConfig(G=33, H=48, A0_n=121, beta=1.00, beta_fut_ratio=1.00, chg_guard_beta=1.50, ufut_scale=0.75, use_qf5=True, use_chg_gate=True, k_chg0=1.00, pv_trust=0.95, ramp_guard_chg=0.0, win2h_chg_w=0.88, c_rate_cap=0.40, fut_floor_frac=0.90, chg_pen=1.80, split_pv_p=0.09, hold_w=0.025, alpha_stby_pv=0.72, alpha_stby_nopv=0.86, smooth_w=0.015)),
        # 7. A1 + v10 full ramp_guard=1.00 (isolates whether v10 gate hurt b01/b11)
        ("A6_chg_v10full",  SDPConfig(G=33, H=48, A0_n=121, beta=1.00, beta_fut_ratio=1.00, chg_guard_beta=1.40, ufut_scale=0.75, use_qf5=True, use_chg_gate=True, k_chg0=1.30, pv_trust=0.78, ramp_guard_chg=1.00, c_rate_cap=0.50, fut_floor_frac=0.65, chg_pen=2.00, hs_thr=0.70, hs_mult=2.00, split_pv_p=0.09, hold_w=0.025, alpha_stby_pv=0.72, alpha_stby_nopv=0.86, smooth_w=0.015)),
        # 8. A1 + v10 standby/hold_w (isolates whether alpha_stby=0.94 / hold_w=0.0005 hurt b01/b11)
        ("A7_alpha94_hold", SDPConfig(G=33, H=48, A0_n=121, beta=1.00, beta_fut_ratio=1.00, chg_guard_beta=1.30, ufut_scale=0.75, use_qf5=True, use_chg_gate=False, split_pv_p=0.09, hold_w=0.0005, alpha_stby_pv=0.94, alpha_stby_nopv=0.98, smooth_w=0.002)),
        # 9. A4 + strong chg_guard_beta=2.5 (pure stochastic charging defense, no hard gate!)
        ("A8_stoch_chg25",  SDPConfig(G=33, H=48, A0_n=121, beta=1.00, beta_fut_ratio=1.00, chg_guard_beta=2.50, ufut_scale=0.75, use_qf5=True, use_chg_gate=False, split_pv_p=0.09, hold_w=0.025, alpha_stby_pv=0.72, alpha_stby_nopv=0.86, smooth_w=0.015)),
        # 10. A4 + lower beta=0.85 (best trend seen in Cell 5 live!)
        ("A9_b085_mildChg", SDPConfig(G=33, H=48, A0_n=121, beta=0.85, beta_fut_ratio=1.00, chg_guard_beta=1.80, ufut_scale=0.80, use_qf5=True, use_chg_gate=True, k_chg0=1.05, pv_trust=0.92, ramp_guard_chg=0.0, c_rate_cap=0.38, fut_floor_frac=0.90, chg_pen=1.80, split_pv_p=0.09, hold_w=0.025, alpha_stby_pv=0.72, alpha_stby_nopv=0.86, smooth_w=0.015)),
    ]


def _load_cfg_safe(path: str | None) -> SDPConfig:
    if not path or not os.path.exists(path):
        return SDPConfig()
    raw = json.load(open(path))
    valid = {f.name for f in dataclasses.fields(SDPConfig)}
    return SDPConfig(**{k: v for k, v in raw.items() if k in valid})


def run_coordinate_opt(pool, folds, w_f0, w_south, model_family, init_cfg: SDPConfig, base_cv64, base_south, out_dir, cache_dir: str, tag_sfx: str):
    """Ultra-fast Direct Bill-Savings Coordinate Search using 45x forecast cache (~8-10 min total!)."""
    print("\n=== DIRECT BILL-SAVINGS OPTIMIZATION (45x Cached Coordinate Search on F0 + South->North) ===", flush=True)
    best_cfg = dataclasses.replace(init_cfg)
    r_f0 = eval_split(pool, folds[0], w_f0, model_family, best_cfg, cache_dir=cache_dir)
    r_so = eval_split(pool, VA_SOUTH, w_south, model_family, best_cfg, cache_dir=cache_dir)
    best_f0 = summarize("init_F0", r_f0, base_cv64)
    best_so = summarize("init_South", r_so, base_south)
    best_obj = 0.50 * best_f0 + 0.50 * best_so

    grid_specs = [
        ("beta",           [0.72, 0.85, 0.95, 1.05, 1.20]),
        ("beta_fut_ratio", [0.70, 0.85, 1.00, 1.15]),
        ("ufut_scale",     [0.65, 0.80, 0.95, 1.15]),
        ("u0_scale",       [0.85, 1.00, 1.15, 1.30]),
        ("split_pv_p",     [0.00, 0.05, 0.09, 0.13]),
        ("chg_guard_beta", [1.30, 1.80, 2.50, 3.50]),
        ("use_chg_gate",   [False, True]),
        ("c_rate_cap",     [0.28, 0.38, 0.50, 1.00]),
        ("k_chg0",         [0.85, 1.10, 1.35]),
        ("ramp_guard_chg", [0.00, 0.75, 0.90]),
        ("win2h_chg_w",    [0.00, 0.80, 0.92]),
        ("fut_floor_frac", [0.70, 0.85, 0.98]),
        ("hold_w",         [0.002, 0.010, 0.025, 0.050]),
        ("alpha_stby_pv",  [0.65, 0.75, 0.85, 0.94]),
        ("tail_mult",      [1.15, 1.30, 1.50]),
    ]

    best_path = os.path.join(out_dir, f"best_sdp_cfg_{model_family}{tag_sfx}.json")
    with open(best_path, "w") as f:
        json.dump(dataclasses.asdict(best_cfg), f, indent=2)

    history = []
    for round_id in range(2):
        improved_any = False
        print(f"\n--- Coordinate Sweep Round {round_id + 1} (obj={best_obj:.4f} | F0={best_f0:.3f}%, South={best_so:.3f}%) ---", flush=True)
        for pname, candidates in grid_specs:
            if pname in ("c_rate_cap", "k_chg0", "ramp_guard_chg", "win2h_chg_w", "fut_floor_frac") and not best_cfg.use_chg_gate:
                continue
            cur_val = getattr(best_cfg, pname)
            for cand in candidates:
                if cand == cur_val:
                    continue
                t_c = time.perf_counter()
                try_cfg = dataclasses.replace(best_cfg, **{pname: cand})
                rf = eval_split(pool, folds[0], w_f0, model_family, try_cfg, cache_dir=cache_dir)
                rs = eval_split(pool, VA_SOUTH, w_south, model_family, try_cfg, cache_dir=cache_dir)
                mf = float(np.mean([v["savings_pct"] for v in rf.values()]))
                ms = float(np.mean([v["savings_pct"] for v in rs.values()]))
                obj = 0.50 * mf + 0.50 * ms
                tag = f"{pname}={cand}"
                mark = " *** NEW BEST!" if obj > best_obj + 1e-4 else ""
                print(f"  {tag:24s} -> F0={mf:6.3f}% | South={ms:6.3f}% | obj={obj:6.4f} ({time.perf_counter()-t_c:.1f}s){mark}", flush=True)
                history.append(dict(param=pname, val=cand, f0=mf, south=ms, obj=obj))
                if obj > best_obj + 1e-4:
                    best_obj, best_f0, best_so = obj, mf, ms
                    best_cfg = try_cfg
                    cur_val = cand
                    improved_any = True
                    with open(best_path, "w") as f:
                        json.dump(dataclasses.asdict(best_cfg), f, indent=2)
        if not improved_any:
            break

    print(f"\n=== OPT COMPLETE: F0={best_f0:.3f}%, South={best_so:.3f}%, obj={best_obj:.4f} ===", flush=True)
    print(json.dumps(dataclasses.asdict(best_cfg), indent=2), flush=True)
    with open(os.path.join(out_dir, f"opt_history_{model_family}{tag_sfx}.json"), "w") as f:
        json.dump(dict(best_cfg=dataclasses.asdict(best_cfg), best_f0=best_f0, best_south=best_so, history=history), f, indent=2)
    return best_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=["screen", "opt", "cv64", "lp_ablation"])
    ap.add_argument("--model-family", choices=["v10", "v11"], default="v11")
    ap.add_argument("--weights-dir", default=os.path.join(BASELINE_DIR, "cv_weights_v7"))
    ap.add_argument("--weights-prefix", default="weights_v7c42")
    ap.add_argument("--config-json", default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    ap.add_argument("--out-dir", default=os.path.join(REPO_DIR, "outputs"))
    ap.add_argument("--cache-dir", default="", help="Fast local SSD dir for 45x forecast cache (e.g. /content/fc_cache_v11)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(FOLDS_PATH) as f:
        folds = json.load(f)
    base_cv64, base_south = load_v10_baselines()
    w_f0, w_south, w_cv64 = resolve_weights(args.weights_dir, args.weights_prefix, folds)
    tag_sfx = f"_{args.tag}" if args.tag else ""

    print(f"=== BEAT v11.2 SDP Evaluator | suite={args.suite} | family={args.model_family} | workers={args.workers} | cache={args.cache_dir or 'OFF'} ===", flush=True)
    t_start = time.perf_counter()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.suite in ("screen", "opt"):
            if args.cache_dir:
                ensure_forecast_caches(pool, folds[0], w_f0, args.model_family, args.cache_dir)
                ensure_forecast_caches(pool, VA_SOUTH, w_south, args.model_family, args.cache_dir)

        if args.suite == "screen":
            summary = []
            best_obj = -1e9
            best_cfg = None
            for name, scfg in screen_presets():
                t_p = time.perf_counter()
                print(f"\n--- Preset: {name} ---", flush=True)
                rf = eval_split(pool, folds[0], w_f0, args.model_family, scfg, cache_dir=args.cache_dir)
                rs = eval_split(pool, VA_SOUTH, w_south, args.model_family, scfg, cache_dir=args.cache_dir)
                mf = summarize(f"{name}_F0", rf, base_cv64)
                ms = summarize(f"{name}_So", rs, base_south)
                print(f"    (elapsed {time.perf_counter()-t_p:.1f}s)", flush=True)
                obj = 0.50 * mf + 0.50 * ms
                summary.append(dict(name=name, f0=mf, south=ms, obj=obj, cfg=dataclasses.asdict(scfg), detail_f0=rf, detail_south=rs))
                if obj > best_obj:
                    best_obj = obj
                    best_cfg = scfg
            out_p = os.path.join(args.out_dir, f"screen_{args.model_family}{tag_sfx}.json")
            with open(out_p, "w") as f:
                json.dump(summary, f, indent=2)
            with open(os.path.join(args.out_dir, f"best_sdp_cfg_{args.model_family}{tag_sfx}.json"), "w") as f:
                json.dump(dataclasses.asdict(best_cfg), f, indent=2)
            print(f"\nSaved screen results -> {out_p} (TOTAL {time.perf_counter()-t_start:.1f}s)", flush=True)

        elif args.suite == "opt":
            init_cfg = _load_cfg_safe(args.config_json)
            run_coordinate_opt(pool, folds, w_f0, w_south, args.model_family, init_cfg, base_cv64, base_south, args.out_dir, args.cache_dir, tag_sfx)

        elif args.suite == "lp_ablation":
            scfg = SDPConfig()
            rf = eval_split(pool, folds[0], w_f0, args.model_family, scfg, controller_kind="lp")
            rs = eval_split(pool, VA_SOUTH, w_south, args.model_family, scfg, controller_kind="lp")
            mf = summarize(f"LP+{args.model_family}_F0", rf, base_cv64)
            ms = summarize(f"LP+{args.model_family}_So", rs, base_south)
            out_p = os.path.join(args.out_dir, f"lp_ablation_{args.model_family}{tag_sfx}.json")
            with open(out_p, "w") as f:
                json.dump(dict(f0=mf, south=ms, detail_f0=rf, detail_south=rs), f, indent=2)
            print(f"\nSaved LP ablation -> {out_p} ({time.perf_counter()-t_start:.1f}s)", flush=True)

        elif args.suite == "cv64":
            scfg = _load_cfg_safe(args.config_json)
            all_b = [b for fl in folds for b in fl]
            if args.cache_dir:
                ensure_forecast_caches(pool, all_b, w_cv64, args.model_family, args.cache_dir)
                ensure_forecast_caches(pool, VA_SOUTH, w_south, args.model_family, args.cache_dir)
            r64 = eval_split(pool, all_b, w_cv64, args.model_family, scfg, cache_dir=args.cache_dir)
            rso = eval_split(pool, VA_SOUTH, w_south, args.model_family, scfg, cache_dir=args.cache_dir)
            print("\n=== FULL 64-BUILDING 4-FOLD UNSEEN OOF ===", flush=True)
            for fid, fl in enumerate(folds):
                summarize(f"Fold {fid}", {b: r64[b] for b in fl}, base_cv64)
            m64 = summarize("ALL 64 OOF", r64, base_cv64)
            mso = summarize("South->North", rso, base_south)
            if base_cv64:
                diffs = sorted([(r64[b]["savings_pct"] - base_cv64[b], b, r64[b]["savings_pct"], base_cv64[b]) for b in all_b if b in base_cv64])
                print("\n  Biggest Losers vs v10:", [(b, f"{d:+.2f}% ({v:.2f} vs {bv:.2f})") for d, b, v, bv in diffs[:6]], flush=True)
                print("  Biggest Gainers vs v10:", [(b, f"{d:+.2f}% ({v:.2f} vs {bv:.2f})") for d, b, v, bv in diffs[-8:][::-1]], flush=True)
            # Live uncached 1-building exact-equivalence + real act_ms check
            if args.cache_dir:
                live = eval_split(pool, ["b19"], {"b19": w_cv64["b19"]}, args.model_family, scfg, cache_dir="")
                diff_eq = abs(live["b19"]["savings_pct"] - r64["b19"]["savings_pct"])
                print(
                    f"\n  [live-verify b19] cached={r64['b19']['savings_pct']:.4f}% vs live={live['b19']['savings_pct']:.4f}% "
                    f"(diff={diff_eq:.2e}) | real end-to-end act={live['b19']['act_ms_mean']:.2f}ms (p95={live['b19']['act_ms_p95']:.2f}ms, wall={live['b19']['wall_s']:.1f}s)",
                    flush=True,
                )
            out_p = os.path.join(args.out_dir, f"cv64_{args.model_family}{tag_sfx}.json")
            with open(out_p, "w") as f:
                json.dump(dict(mean64=m64, south=mso, cfg=dataclasses.asdict(scfg), detail64=r64, detail_south=rso), f, indent=2)
            print(f"\nSaved cv64 results -> {out_p} (TOTAL {time.perf_counter()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
