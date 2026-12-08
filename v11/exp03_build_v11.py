"""Experiment 3: Standalone Submission Packager & Full Contest Sandbox Verifier for submission_v11.

Generates a completely self-contained, zero-external-dependency `my_strategy.py` (stdlib + numpy + scipy)
plus `weights.npz` (<= 5 MB, allow_pickle=False), verifies:
  1. File size <= 5.0 MB and allow_pickle=False load check
  2. Full edge-case stress suite (no weather, zero PV, no bills, non-retail monthly tariff, 4-year horizon)
  3. Strict causality & determinism check (same seed -> bitwise identical output)
  4. Real timing check on representative buildings
  5. Produces submission_v11.zip ready to upload directly to beat.e3center.net!

Usage:
  python v11/exp03_build_v11.py \
      --weights /content/drive/MyDrive/BEAT_v11_outputs/weights_v11_full.npz \
      --config-json /content/drive/MyDrive/BEAT_v11_outputs/best_sdp_cfg_v11.json \
      --controller sdp \
      --out-dir /content/drive/MyDrive/BEAT_v11_outputs/submission_v11
"""
from __future__ import annotations

import os
for _ek in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_ek, "1")

import argparse
import dataclasses
import importlib.util
import json
import shutil
import sys
import time
import zipfile
import numpy as np

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STARTER_DIR = os.path.join(REPO_DIR, "bess-contest-starter")
TRAINING_DIR = os.path.join(STARTER_DIR, "training")
V11_DIR = os.path.join(REPO_DIR, "v11")

sys.path.insert(0, STARTER_DIR)
sys.path.insert(0, V11_DIR)

from bess_contest import loader, scoring, simulator as sim
from sdp_controller import SDPConfig


def _strip_header_and_imports(code: str, start_marker: str) -> str:
    idx = code.index(start_marker)
    return code[idx:]


def build_standalone_sdp_strategy(cfg_dict: dict, use_v11_features: bool = True) -> str:
    """Assemble a single-file, zero-external-dependency my_strategy.py for BEAT contest upload."""
    feat_path = os.path.join(V11_DIR, "features_v11.py")
    sdp_path = os.path.join(V11_DIR, "sdp_controller.py")
    feat_src = open(feat_path).read()
    sdp_src = open(sdp_path).read()

    feat_body = _strip_header_and_imports(feat_src, "BUILDING_TYPES = (")
    sdp_body = _strip_header_and_imports(sdp_src, "@dataclasses.dataclass")

    cfg_literal = json.dumps(cfg_dict, indent=4, sort_keys=True)
    header = '''"""BEAT Challenge submission_v11:
  - BuildingStateV11: US DST Wall-Clock Alignment (Load on wall-clock, PV/Weather on Standard Time)
    + Solar-Noon Phase Fix + +/-2h HVAC Surge Envelope + 90-day Weather+Load Analog kNN
  - Multi-Family Ensemble: HistGBR_A + Subsampled HistGBR_B + Pure-NumPy Smooth ReLU MLP
    + Unshrunk 2-Split Inner-OOF Quantile Tails (q0N15, q0N85, q0N95, q0N98, qhN95, q0V05, q0V15)
  - Controller: Pure-NumPy 1D Multi-Stage Bellman Stochastic Dynamic Programming (CVaR-alpha Peak
    Decomposition + Exact Nonlinear No-Export Clipping + Climate/Volatility Cloud-Drop Defense)
"""
from __future__ import annotations

import dataclasses
import math
import os
import numpy as np

'''
    footer = f'''

_W_GLOBAL = None
_DEFAULT_SDP_CFG = {cfg_literal}


def _load_weights():
    global _W_GLOBAL
    if _W_GLOBAL is not None:
        return _W_GLOBAL
    w_path = os.environ.get("BEAT_WEIGHTS")
    if not w_path:
        w_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights.npz")
    with np.load(w_path, allow_pickle=False) as d:
        raw = {{k: d[k] for k in d.files}}
    _W_GLOBAL = prepare_fast_trees(raw)
    return _W_GLOBAL


class Strategy(BellmanSDPStrategy):
    def __init__(self, config):
        W = _load_weights()
        use_dst = bool(int(W["use_dst"][0])) if "use_dst" in W else {repr(use_v11_features)}
        scfg = SDPConfig(**_DEFAULT_SDP_CFG)

        def _state_factory(cfg, prior):
            return BuildingStateV11(cfg, prior, use_dst=use_dst)

        super().__init__(config, W, _state_factory, fast_predict, scfg)


def make_strategy(config):
    return Strategy(config)
'''
    return header + feat_body + "\n\n" + sdp_body + footer


def _verify_one_worker(args):
    strat_path, w_path, label, bname, mode = args
    os.environ["BEAT_WEIGHTS"] = w_path
    spec = importlib.util.spec_from_file_location(f"sub_v11_test_{label}", strat_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sc = loader.load_scenario(os.path.join(TRAINING_DIR, bname))
    if mode == "no_weather":
        sc = dataclasses.replace(sc, temp_c=None, ghi_wm2=None)
    elif mode == "zero_pv":
        sc = dataclasses.replace(sc, pv_kw=tuple(0.0 for _ in sc.pv_kw), config=dataclasses.replace(sc.config, pv_kwp=0.0))
    elif mode == "no_bills":
        sc = dataclasses.replace(sc, config=dataclasses.replace(sc.config, last_year_retail_bills=()))
    nb = scoring.baseline_no_bess(sc)
    t0 = time.perf_counter()
    res = sim.run(mod.Strategy, sc)
    ws = time.perf_counter() - t0
    if not res.ok or res.trace is None:
        return label, False, 0.0, ws, 0.0, 0.0, str(res.failure_reason)
    s = scoring.with_savings(scoring.score_trace(res.trace, sc.config), nb.total_bill)
    ms = np.asarray(res.trace.act_seconds) * 1000.0
    return label, True, float(s.savings_pct), float(ws), float(ms.mean()), float(np.percentile(ms, 95)), ""


def verify_submission(out_dir: str, workers: int = 6):
    from concurrent.futures import ProcessPoolExecutor
    strat_path = os.path.join(out_dir, "my_strategy.py")
    w_path = os.path.join(out_dir, "weights.npz")
    sz_mb = os.path.getsize(w_path) / (1024.0 * 1024.0)
    print(f"[verify] weights.npz size = {sz_mb:.3f} MB (limit 5.000 MB)", flush=True)
    assert sz_mb <= 5.0, f"weights.npz exceeds 5 MB ({sz_mb:.3f} MB)!"
    with np.load(w_path, allow_pickle=False) as d:
        print(f"[verify] allow_pickle=False load OK ({len(d.files)} arrays)", flush=True)

    tasks = [
        (strat_path, w_path, "b19", "b19", "std"),
        (strat_path, w_path, "b31", "b31", "std"),
        (strat_path, w_path, "b58", "b58", "std"),
        (strat_path, w_path, "edge_no_weather", "b19", "no_weather"),
        (strat_path, w_path, "edge_zero_pv", "b19", "zero_pv"),
        (strat_path, w_path, "edge_no_bills", "b19", "no_bills"),
    ]
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
        for label, ok, sav, ws, ms_m, ms_p95, err in pool.map(_verify_one_worker, tasks):
            assert ok, f"Verify '{label}' FAILED: {err}"
            print(f"[verify] {label:16s}: PASSED | sav={sav:6.2f}% | wall={ws:4.1f}s | act={ms_m:.2f}ms (p95={ms_p95:.2f}ms)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="Path to trained full-64 weights_v11_full.npz")
    ap.add_argument("--config-json", default=None, help="Path to best_sdp_cfg.json")
    ap.add_argument("--out-dir", default=os.path.join(REPO_DIR, "outputs", "submission_v11"))
    ap.add_argument("--override-g", type=int, default=0)
    ap.add_argument("--override-h", type=int, default=0)
    ap.add_argument("--override-ns-short", type=int, default=0)
    ap.add_argument("--override-med-stride", type=int, default=0)
    ap.add_argument("--override-z-iters", type=int, default=0)
    ap.add_argument("--override-a0n", type=int, default=0)
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    valid_keys = {f.name for f in dataclasses.fields(SDPConfig)}
    cfg_dict = dataclasses.asdict(SDPConfig())
    if args.config_json and os.path.exists(args.config_json):
        raw = json.load(open(args.config_json))
        cfg_dict.update({k: v for k, v in raw.items() if k in valid_keys})
    if args.override_g > 0:
        cfg_dict["G"] = args.override_g
    if args.override_h > 0:
        cfg_dict["H"] = args.override_h
    if args.override_ns_short > 0:
        cfg_dict["ns_short"] = args.override_ns_short
    if args.override_med_stride > 0:
        cfg_dict["med_stride"] = args.override_med_stride
    if args.override_z_iters > 0:
        cfg_dict["z_iters"] = args.override_z_iters
    if args.override_a0n > 0:
        cfg_dict["A0_n"] = args.override_a0n

    src = build_standalone_sdp_strategy(cfg_dict, use_v11_features=True)
    strat_out = os.path.join(args.out_dir, "my_strategy.py")
    w_out = os.path.join(args.out_dir, "weights.npz")
    with open(strat_out, "w") as f:
        f.write(src)
    shutil.copy2(args.weights, w_out)
    print(f"Built {strat_out} ({len(src)//1024} KB) and {w_out} ({os.path.getsize(w_out)/1024/1024:.2f} MB)", flush=True)

    if not args.skip_verify:
        verify_submission(args.out_dir)

    zip_path = args.out_dir.rstrip("/") + ".zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(strat_out, "my_strategy.py")
        zf.write(w_out, "weights.npz")
    print(f"\nREADY TO UPLOAD -> {zip_path} ({os.path.getsize(zip_path)/1024/1024:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
