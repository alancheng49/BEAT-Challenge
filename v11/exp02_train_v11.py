"""Experiment 2: Train v11 Forecaster (Universal US DST Wall-Clock Alignment + Split Load/PV Tail Quantiles)
with Colab Pro GPU-accelerated PyTorch MLP + Multi-Core HistGBR, exporting pure NumPy weights.npz (< 3.5 MB).

Usage (on Colab Pro):
  # Fast verification: Fold 0 + South->North (~5-8 min on L4/A100 + 8-12 vCPU)
  python v11/exp02_train_v11.py both --workers 8 --out-dir /content/drive/MyDrive/BEAT_v11_outputs/cv_weights_v11

  # Full 4-fold CV + South->North
  python v11/exp02_train_v11.py cv --workers 8 --out-dir /content/drive/MyDrive/BEAT_v11_outputs/cv_weights_v11

  # Full 64-building production weights
  python v11/exp02_train_v11.py full --workers 8 --out-dir /content/drive/MyDrive/BEAT_v11_outputs
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STARTER_DIR = os.path.join(REPO_DIR, "bess-contest-starter")
TRAINING_DIR = os.path.join(STARTER_DIR, "training")
FOLDS_PATH = os.path.join(REPO_DIR, "baseline_v10", "folds.json")

sys.path.insert(0, STARTER_DIR)
sys.path.insert(0, os.path.join(REPO_DIR, "v11"))

from bess_contest import loader
from features_v11 import (
    BuildingStateV11,
    compute_prior_shapes_v11,
    export_hgb_to_arrays,
    export_mlp_weights_to_arrays,
    fast_predict,
    prepare_fast_trees,
)

VA_SOUTH = ["b13", "b15", "b29", "b31", "b35", "b37", "b45", "b53", "b55", "b57", "b61", "b63"]


def fit_hgb(X, y, sw, n_trees, loss="squared_error", quantile=None, lr=0.052, min_leaf=50, l2=2.0, max_bins=255, max_features=1.0, seed=42):
    kwargs = dict(
        loss=loss, max_iter=n_trees, max_depth=6, max_leaf_nodes=64,
        min_samples_leaf=min_leaf, l2_regularization=l2, learning_rate=lr,
        max_bins=max_bins, max_features=max_features, early_stopping=False, random_state=seed,
    )
    if quantile is not None:
        kwargs["quantile"] = quantile
    m = HistGradientBoostingRegressor(**kwargs)
    m.fit(X, y, sample_weight=sw)
    return m


def fit_mlp_fast(X, y, sw, hidden=(128, 64), alpha=0.10, max_iter=42, seed=42, use_gpu=True):
    """Train smooth ReLU MLP on GPU via PyTorch if available (10-30x faster on Colab), else sklearn."""
    mu = X.mean(axis=0).astype(np.float32)
    sd = np.maximum(X.std(axis=0), 1e-4).astype(np.float32)
    invsd = (1.0 / sd).astype(np.float32)
    Xz = np.clip((X - mu) * invsd, -8.0, 8.0).astype(np.float32)

    if use_gpu:
        try:
            import torch
            import torch.nn as nn
            if torch.cuda.is_available():
                torch.manual_seed(seed)
                np.random.seed(seed)
                device = torch.device("cuda")
                n = len(Xz)
                perm = np.random.RandomState(seed).permutation(n)
                n_val = max(256, int(0.08 * n))
                va_idx, tr_idx = perm[:n_val], perm[n_val:]

                Xtr = torch.from_numpy(Xz[tr_idx]).to(device)
                ytr = torch.from_numpy(y[tr_idx].astype(np.float32)).to(device)
                wtr = torch.from_numpy(sw[tr_idx].astype(np.float32)).to(device)
                wtr = wtr / (wtr.mean() + 1e-8)

                Xva = torch.from_numpy(Xz[va_idx]).to(device)
                yva = torch.from_numpy(y[va_idx].astype(np.float32)).to(device)
                wva = torch.from_numpy(sw[va_idx].astype(np.float32)).to(device)
                wva = wva / (wva.mean() + 1e-8)

                dims = [Xz.shape[1], *hidden, 1]
                layers = []
                for i in range(len(dims) - 1):
                    layers.append(nn.Linear(dims[i], dims[i + 1]))
                    if i < len(dims) - 2:
                        layers.append(nn.ReLU())
                net = nn.Sequential(*layers).to(device)
                # Weight decay scaled to match sklearn L2 alpha / N_batch
                opt = torch.optim.AdamW(net.parameters(), lr=1.8e-3, weight_decay=float(alpha) * 1e-2)
                bs = 2048
                best_loss = float("inf")
                best_state = None
                no_imp = 0
                ntr = len(tr_idx)
                for _ep in range(max_iter):
                    net.train()
                    idx_ep = torch.randperm(ntr, device=device)
                    for st_i in range(0, ntr, bs):
                        bi = idx_ep[st_i : st_i + bs]
                        pred = net(Xtr[bi]).squeeze(-1)
                        loss = torch.mean(wtr[bi] * (pred - ytr[bi]) ** 2)
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                    net.eval()
                    with torch.no_grad():
                        vp = net(Xva).squeeze(-1)
                        vloss = float(torch.mean(wva * (vp - yva) ** 2).item())
                    if vloss < best_loss - 1e-6:
                        best_loss = vloss
                        best_state = [p.detach().cpu().numpy().copy() for p in net.parameters()]
                        no_imp = 0
                    else:
                        no_imp += 1
                        if no_imp >= 6:
                            break
                if best_state is None:
                    best_state = [p.detach().cpu().numpy().copy() for p in net.parameters()]
                # PyTorch Linear weights are (out, in); transpose to (in, out) for h @ W + B!
                coefs = [best_state[2 * i].T.astype(np.float32) for i in range(len(dims) - 1)]
                intercepts = [best_state[2 * i + 1].astype(np.float32) for i in range(len(dims) - 1)]
                return coefs, intercepts, mu, invsd
        except Exception as exc:
            print(f"      [warn] PyTorch GPU MLP fallback to sklearn: {exc}", flush=True)

    mlp = MLPRegressor(
        hidden_layer_sizes=hidden, activation="relu", solver="adam",
        alpha=alpha, batch_size=1024, learning_rate_init=1.5e-3,
        max_iter=max_iter, early_stopping=True, validation_fraction=0.08,
        n_iter_no_change=6, random_state=seed,
    )
    mlp.fit(Xz, y, sample_weight=sw)
    return mlp.coefs_, mlp.intercepts_, mu, invsd


def _extract_point_samples(args):
    bname, prior_shapes, dense, use_dst = args
    sc = loader.load_scenario(os.path.join(TRAINING_DIR, bname))
    cfg = sc.config
    N = cfg.horizon_slots
    L_true = np.asarray(sc.load_kw, dtype=np.float64)
    V_true = np.asarray(sc.pv_kw, dtype=np.float64)
    has_w = sc.temp_c is not None and sc.ghi_wm2 is not None
    T_true = np.asarray(sc.temp_c, dtype=np.float64) if has_w else None
    G_true = np.asarray(sc.ghi_wm2, dtype=np.float64) if has_w else None

    st = BuildingStateV11(cfg, prior_shapes, use_dst=use_dst)
    st.init_calendar(sc.hours[0], sc.days_of_week[0], sc.months[0], sc.days[0])
    S, K = st.S, st.K

    XL0_l, yL0p_l, yL0s_l, wL0_l = [], [], [], []
    XV0_l, yV0_l, wV0_l = [], [], []
    XL1_l, yL1_l, wL1_l = [], [], []
    XL2_l, yL2_l, wL2_l = [], [], []
    XL3_l, yL3_l, wL3_l = [], [], []
    XV1_l, yV1_l, wV1_l = [], [], []
    XV2_l, yV2_l, wV2_l = [], [], []

    hs_0 = np.array([0], dtype=np.int32)
    hs_01 = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    hs_all = np.array([0, 1, 2, 3, 4, 6, 9, 10, 12, 16, 22, 24, 28, 34, 36, 44, 51], dtype=np.int32)
    idx_L1_01 = np.array([1, 2, 3], dtype=np.int32)
    idx_V1_01 = np.array([1, 2, 3, 4], dtype=np.int32)
    idx_L2_all = np.array([4, 5, 6, 8], dtype=np.int32)
    idx_L3_all = np.array([9, 10, 12, 14, 15, 16], dtype=np.int32)
    idx_V2_all = np.array([5, 7, 9, 11, 13, 15, 16], dtype=np.int32)

    s0 = 1 if dense else 2
    s1 = 4 if dense else 6
    s2 = 8 if dense else 12

    for t in range(N):
        if t == 0:
            st.record_slot(0, L_true[0], V_true[0], T_true[0] if has_w else None, G_true[0] if has_w else None)
        else:
            st.record_slot(t, L_true[t - 1], V_true[t - 1], T_true[t - 1] if has_w else None, G_true[t - 1] if has_w else None)
        if t < 2:
            continue

        do2 = (t % s2 == 0) and (t + 51 < N)
        do1 = (t % s1 == 0) and (t + 4 < N)
        do0 = (t % s0 == 0) or (st.L[t - 1] > 0.60 * S)
        if not (do0 or do1 or do2):
            continue

        hs = hs_all if do2 else (hs_01 if do1 else hs_0)
        XL, XV, base_L, prof_L, _, _, _, _, _, _ = st.build_features(t, hs)

        if do0:
            x_lvl = min(1.5, max(0.0, max(float(base_L[0]), float(prof_L[0])) / S))
            XL0_l.append(XL[:1])
            yL0p_l.append((L_true[t] - base_L[0]) / S)
            yL0s_l.append((L_true[t] - prof_L[0]) / S)
            wL0_l.append(1.0 + 3.5 * (x_lvl ** 2))
            if st.pv_kwp > 0 and st.sin_elev[t] > -0.08:
                XV0_l.append(XV[:1])
                yV0_l.append(V_true[t] / K)
                wV0_l.append(1.0 + 2.5 * (min(1.5, max(0.0, float(prof_L[0]) / S)) ** 2))

        if do1:
            h_sub = hs[idx_L1_01]
            x_lvl = np.clip(np.maximum(base_L[idx_L1_01], prof_L[idx_L1_01]) / S, 0.0, 1.5)
            XL1_l.append(XL[idx_L1_01])
            yL1_l.append((L_true[t + h_sub] - base_L[idx_L1_01]) / S)
            wL1_l.append(1.0 + 3.0 * (x_lvl ** 2))
            if st.pv_kwp > 0:
                hv = hs[idx_V1_01]
                m_day = st.sin_elev[t + hv] > -0.08
                if np.any(m_day):
                    sel = idx_V1_01[m_day]
                    XV1_l.append(XV[sel])
                    yV1_l.append(V_true[t + hs[sel]] / K)
                    wV1_l.append(1.0 + 2.0 * np.power(np.clip(prof_L[sel] / S, 0.0, 1.5), 2))

        if do2:
            for idx_s, Xl, yl, wl in [(idx_L2_all, XL2_l, yL2_l, wL2_l), (idx_L3_all, XL3_l, yL3_l, wL3_l)]:
                h_sub = hs[idx_s]
                x_lvl = np.clip(np.maximum(base_L[idx_s], prof_L[idx_s]) / S, 0.0, 1.5)
                Xl.append(XL[idx_s])
                yl.append((L_true[t + h_sub] - base_L[idx_s]) / S)
                wl.append(1.0 + 3.0 * (x_lvl ** 2))
            if st.pv_kwp > 0:
                hv = hs[idx_V2_all]
                m_day = st.sin_elev[t + hv] > -0.08
                if np.any(m_day):
                    sel = idx_V2_all[m_day]
                    XV2_l.append(XV[sel])
                    yV2_l.append(V_true[t + hs[sel]] / K)
                    wV2_l.append(1.0 + 2.0 * np.power(np.clip(prof_L[sel] / S, 0.0, 1.5), 2))

    def _catX(lst, ncol):
        return np.vstack(lst) if lst else np.zeros((0, ncol), dtype=np.float32)

    def _cat1(lst):
        return np.concatenate([np.atleast_1d(a) for a in lst]).astype(np.float32) if lst else np.zeros(0, dtype=np.float32)

    return (
        _catX(XL0_l, BuildingStateV11.N_XL), _cat1(yL0p_l), _cat1(yL0s_l), _cat1(wL0_l),
        _catX(XV0_l, BuildingStateV11.N_XV), _cat1(yV0_l), _cat1(wV0_l),
        _catX(XL1_l, BuildingStateV11.N_XL), _cat1(yL1_l), _cat1(wL1_l),
        _catX(XL2_l, BuildingStateV11.N_XL), _cat1(yL2_l), _cat1(wL2_l),
        _catX(XL3_l, BuildingStateV11.N_XL), _cat1(yL3_l), _cat1(wL3_l),
        _catX(XV1_l, BuildingStateV11.N_XV), _cat1(yV1_l), _cat1(wV1_l),
        _catX(XV2_l, BuildingStateV11.N_XV), _cat1(yV2_l), _cat1(wV2_l),
    )


def _predict_h_load(W, hs, XL, base_L, S):
    out = np.empty(len(hs), dtype=np.float64)
    m1 = hs <= 3
    m2 = (hs >= 4) & (hs <= 12)
    m3 = hs >= 13
    if np.any(m1):
        out[m1] = fast_predict(W, "h1L_", XL[m1]) * S + base_L[m1]
    if np.any(m2):
        out[m2] = fast_predict(W, "h2L_", XL[m2]) * S + base_L[m2]
    if np.any(m3):
        out[m3] = fast_predict(W, "h3L_", XL[m3]) * S + base_L[m3]
    return np.maximum(0.0, out)


def _predict_h_pv(W, hs, XV, elev, K):
    out = np.zeros(len(hs), dtype=np.float64)
    md1 = (elev > -0.08) & (hs <= 4)
    md2 = (elev > -0.08) & (hs >= 5)
    if np.any(md1):
        out[md1] = np.maximum(0.0, fast_predict(W, "h1V_", XV[md1]) * K)
    if np.any(md2):
        out[md2] = np.maximum(0.0, fast_predict(W, "h2V_", XV[md2]) * K)
    return out


def _extract_tail_and_eval(args):
    bname, W_raw, prior_shapes, stride, use_dst = args
    W = prepare_fast_trees(W_raw)
    sc = loader.load_scenario(os.path.join(TRAINING_DIR, bname))
    cfg = sc.config
    N = cfg.horizon_slots
    L_true = np.asarray(sc.load_kw, dtype=np.float64)
    V_true = np.asarray(sc.pv_kw, dtype=np.float64)
    net_true = L_true - V_true
    has_w = sc.temp_c is not None and sc.ghi_wm2 is not None
    T_true = np.asarray(sc.temp_c, dtype=np.float64) if has_w else None
    G_true = np.asarray(sc.ghi_wm2, dtype=np.float64) if has_w else None

    st = BuildingStateV11(cfg, prior_shapes, use_dst=use_dst)
    st.init_calendar(sc.hours[0], sc.days_of_week[0], sc.months[0], sc.days[0])
    S, K = st.S, st.K

    hs_0 = np.array([0], dtype=np.int32)
    hs_0fut = np.array([0, 1, 2, 3, 5, 8, 14, 24, 36, 48], dtype=np.int32)
    XQ0_l, yQ0_l, wQ0_l = [], [], []
    XQV0_l, yQV0_l, wQV0_l = [], [], []
    XQh_l, yQh_l, wQh_l = [], [], []

    L0_pred = np.zeros(N, dtype=np.float64)
    V0_pred = np.zeros(N, dtype=np.float64)
    N0_pred = np.zeros(N, dtype=np.float64)

    fut_step = max(stride * 2, 6)
    for t in range(N):
        if t == 0:
            st.record_slot(0, L_true[0], V_true[0], T_true[0] if has_w else None, G_true[0] if has_w else None)
        else:
            st.record_slot(t, L_true[t - 1], V_true[t - 1], T_true[t - 1] if has_w else None, G_true[t - 1] if has_w else None)

        do_fut = (t >= 2) and (t % fut_step == 0) and (t + 49 < N)
        hs = hs_0fut if do_fut else hs_0
        XL, XV, base_L, prof_L, clr_V, std_V, kt1, ktd, ktm3, ex = st.build_features(t, hs)

        l0_p = float(fast_predict(W, "n0Lp_", XL[:1])[0]) * S + float(base_L[0])
        l0_s = float(fast_predict(W, "n0Ls_", XL[:1])[0]) * S + float(prof_L[0])
        l0_raw = max(0.0, 0.65 * l0_p + 0.35 * l0_s)
        st.fc0_L_glob[t] = l0_raw
        # Unshrunk Stage-2 inner-OOF (RES_W=0.0 verified best on v7c42!)
        l0_h = l0_raw
        if st.pv_kwp > 0 and st.sin_elev[t] > -0.08:
            v0_h = max(0.0, float(fast_predict(W, "n0V_", XV[:1])[0]) * K)
        else:
            v0_h = 0.0
        n0_h = l0_h - v0_h
        st.fc0_net[t] = n0_h
        L0_pred[t] = l0_h; V0_pred[t] = v0_h; N0_pred[t] = n0_h

        if t < 2:
            continue

        err0 = net_true[t] - n0_h
        if (t % stride == 0 or n0_h > 0.55 * S) and t + 49 < N:
            ex0 = tuple(a[:1] if isinstance(a, np.ndarray) else a for a in ex)
            XQ0, _, _ = st.build_tail_features(
                t, hs_0, np.array([n0_h]), np.array([l0_h]), np.array([v0_h]),
                prof_L[:1], clr_V[:1], std_V[:1], kt1, ktd, ktm3, ex0,
            )
            XQ0_l.append(XQ0)
            yQ0_l.append(err0 / S)
            wQ0_l.append(1.0 + 4.0 * (min(1.5, max(0.0, n0_h / S)) ** 2))
            if st.pv_kwp > 0 and v0_h > 0.03 * K:
                # Positive = PV cloud collapse below forecast!
                XQV0_l.append(XQ0)
                yQV0_l.append((v0_h - V_true[t]) / K)
                wQV0_l.append(1.0 + 3.0 * (min(1.5, max(0.0, l0_h / S)) ** 2))

        if do_fut:
            hs_f = hs[1:]
            lf_h = _predict_h_load(W, hs_f, XL[1:], base_L[1:], S)
            vf_h = _predict_h_pv(W, hs_f, XV[1:], st.sin_elev[t + hs_f], K) if st.pv_kwp > 0 else np.zeros(len(hs_f))
            nf_h = lf_h - vf_h
            errf = net_true[t + hs_f] - nf_h
            exf = tuple(a[1:] if isinstance(a, np.ndarray) else a for a in ex)
            XQf, _, _ = st.build_tail_features(t, hs_f, nf_h, lf_h, vf_h, prof_L[1:], clr_V[1:], std_V[1:], kt1, ktd, ktm3, exf)
            XQh_l.append(XQf)
            yQh_l.append(errf / S)
            wQh_l.append(1.0 + 3.5 * np.power(np.clip(nf_h / S, 0.0, 1.5), 2))

    months = np.asarray(sc.months, dtype=np.int32)
    l_mae_pk, v_mae_pk, n_mae_pk, n_p05_pk, n_p95_pk, n_bias_pk = [], [], [], [], [], []
    for m in range(1, 13):
        idx = np.where(months == m)[0]
        pk = max(float(np.max(net_true[idx])), 1.0)
        top = idx[np.argsort(net_true[idx])[-20:]]
        l_mae_pk.append(float(np.mean(np.abs(L_true[top] - L0_pred[top])) / pk))
        v_mae_pk.append(float(np.mean(np.abs(V_true[top] - V0_pred[top])) / pk))
        ne = (net_true[top] - N0_pred[top]) / pk
        n_mae_pk.append(float(np.mean(np.abs(ne))))
        n_p05_pk.append(float(np.percentile(ne, 5)))
        n_p95_pk.append(float(np.percentile(ne, 95)))
        n_bias_pk.append(float(np.mean(ne)))

    XQ0 = np.vstack(XQ0_l) if XQ0_l else np.zeros((0, BuildingStateV11.N_XQ), dtype=np.float32)
    yQ0 = np.array(yQ0_l, dtype=np.float32)
    wQ0 = np.array(wQ0_l, dtype=np.float32)
    XQV0 = np.vstack(XQV0_l) if XQV0_l else np.zeros((0, BuildingStateV11.N_XQ), dtype=np.float32)
    yQV0 = np.array(yQV0_l, dtype=np.float32)
    wQV0 = np.array(wQV0_l, dtype=np.float32)
    XQh = np.vstack(XQh_l) if XQh_l else np.zeros((0, BuildingStateV11.N_XQ), dtype=np.float32)
    yQh = np.concatenate(yQh_l).astype(np.float32) if yQh_l else np.zeros(0, dtype=np.float32)
    wQh = np.concatenate(wQh_l).astype(np.float32) if wQh_l else np.zeros(0, dtype=np.float32)
    stats = (
        float(np.mean(np.abs(net_true[2:] - N0_pred[2:]) / S)),
        float(np.mean(l_mae_pk)),
        float(np.mean(v_mae_pk)),
        float(np.mean(n_mae_pk)),
        float(np.mean(n_p05_pk)),
        float(np.mean(n_p95_pk)),
        float(np.mean(n_bias_pk)),
    )
    return XQ0, yQ0, wQ0, XQV0, yQV0, wQV0, XQh, yQh, wQh, stats


def train_point_suite_v11(train_bnames, prior_shapes, pool, use_dst=True, use_gpu=True, scale_trees=1.0, max_bins=255, dense=True, full_ens=True, tag=""):
    ts = time.perf_counter()
    parts = pool.map(_extract_point_samples, [(b, prior_shapes, dense, use_dst) for b in train_bnames])
    XL0 = np.vstack([p[0] for p in parts]); yL0p = np.concatenate([p[1] for p in parts]); yL0s = np.concatenate([p[2] for p in parts]); wL0 = np.concatenate([p[3] for p in parts])
    XV0 = np.vstack([p[4] for p in parts]); yV0 = np.concatenate([p[5] for p in parts]); wV0 = np.concatenate([p[6] for p in parts])
    XL1 = np.vstack([p[7] for p in parts]); yL1 = np.concatenate([p[8] for p in parts]); wL1 = np.concatenate([p[9] for p in parts])
    XL2 = np.vstack([p[10] for p in parts]); yL2 = np.concatenate([p[11] for p in parts]); wL2 = np.concatenate([p[12] for p in parts])
    XL3 = np.vstack([p[13] for p in parts]); yL3 = np.concatenate([p[14] for p in parts]); wL3 = np.concatenate([p[15] for p in parts])
    XV1 = np.vstack([p[16] for p in parts]); yV1 = np.concatenate([p[17] for p in parts]); wV1 = np.concatenate([p[18] for p in parts])
    XV2 = np.vstack([p[19] for p in parts]); yV2 = np.concatenate([p[20] for p in parts]); wV2 = np.concatenate([p[21] for p in parts])
    if tag:
        print(f"    [{tag}] extracted in {time.perf_counter()-ts:.1f}s (XL0={len(XL0)}, XV0={len(XV0)})", flush=True)

    W = {}
    load_specs = [
        ("n0Lp_", XL0, yL0p, wL0, int(380 * scale_trees), 0.42, 42),
        ("n0Ls_", XL0, yL0s, wL0, int(380 * scale_trees), 0.40, 137),
        ("h1L_",  XL1, yL1,  wL1, int(300 * scale_trees), 0.40, 137),
        ("h2L_",  XL2, yL2,  wL2, int(260 * scale_trees), 0.40, 137),
        ("h3L_",  XL3, yL3,  wL3, int(240 * scale_trees), 0.40, 137),
    ]
    for prefix, X, y, sw, nt, wb_val, mseed in load_specs:
        t1 = time.perf_counter()
        base = prefix[:-1]
        mA = fit_hgb(X, y, sw, nt, max_bins=max_bins, seed=42)
        W.update(export_hgb_to_arrays(mA, prefix))
        if full_ens:
            mB = fit_hgb(X, y, sw, int(nt * 1.05), lr=0.045, min_leaf=35, l2=6.0, max_bins=max_bins, max_features=0.45, seed=137)
            W.update(export_hgb_to_arrays(mB, base + "B_"))
            coefs, intercepts, mu, invsd = fit_mlp_fast(X, y, sw, hidden=(128, 64), alpha=0.10, max_iter=42, seed=mseed, use_gpu=use_gpu)
            W.update(export_mlp_weights_to_arrays(coefs, intercepts, mu, invsd, base + "M_"))
            W[base + "wb"] = np.array([wb_val], dtype=np.float32)
            W[base + "wm"] = np.array([0.15], dtype=np.float32)
        if tag:
            print(f"      fit {prefix} ({len(X)}x{X.shape[1]}, T={nt}, ens={full_ens}) in {time.perf_counter()-t1:.1f}s", flush=True)

    pv_specs = [
        ("n0V_", XV0, yV0, wV0, int(280 * scale_trees)),
        ("h1V_", XV1, yV1, wV1, int(240 * scale_trees)),
        ("h2V_", XV2, yV2, wV2, int(220 * scale_trees)),
    ]
    for prefix, X, y, sw, nt in pv_specs:
        t1 = time.perf_counter()
        base = prefix[:-1]
        mA = fit_hgb(X, y, sw, nt, max_bins=max_bins, seed=42)
        W.update(export_hgb_to_arrays(mA, prefix))
        if full_ens:
            mB = fit_hgb(X, y, sw, nt, lr=0.045, min_leaf=35, l2=5.0, max_bins=max_bins, max_features=0.50, seed=137)
            W.update(export_hgb_to_arrays(mB, base + "B_"))
            W[base + "wb"] = np.array([0.48], dtype=np.float32)
        if tag:
            print(f"      fit {prefix} ({len(X)}x{X.shape[1]}, T={nt}, ens={full_ens}) in {time.perf_counter()-t1:.1f}s", flush=True)
    return W


def train_one_split(split_name, train_bnames, val_bnames, scenarios_by_name, pool, out_path, use_dst=True, use_gpu=True):
    t0 = time.perf_counter()
    prior_shapes = compute_prior_shapes_v11([scenarios_by_name[b] for b in train_bnames], use_dst=use_dst)

    W = train_point_suite_v11(
        train_bnames, prior_shapes, pool, use_dst=use_dst, use_gpu=use_gpu,
        scale_trees=1.0, max_bins=255, dense=True, full_ens=True, tag=f"{split_name}-S1",
    )

    inner_A = train_bnames[0::2]
    inner_B = train_bnames[1::2]
    XQ0_all, yQ0_all, wQ0_all = [], [], []
    XQV0_all, yQV0_all, wQV0_all = [], [], []
    XQh_all, yQh_all, wQh_all = [], [], []
    for idx_in, (tr_sub, va_sub) in enumerate([(inner_A, inner_B), (inner_B, inner_A)]):
        pr_sub = compute_prior_shapes_v11([scenarios_by_name[b] for b in tr_sub], use_dst=use_dst)
        W_sub = train_point_suite_v11(
            tr_sub, pr_sub, pool, use_dst=use_dst, use_gpu=use_gpu,
            scale_trees=0.55, max_bins=128, dense=False, full_ens=False, tag=f"{split_name}-in{idx_in}",
        )
        tparts = pool.map(_extract_tail_and_eval, [(b, W_sub, pr_sub, 2, use_dst) for b in va_sub])
        XQ0_all.extend([p[0] for p in tparts]); yQ0_all.extend([p[1] for p in tparts]); wQ0_all.extend([p[2] for p in tparts])
        XQV0_all.extend([p[3] for p in tparts]); yQV0_all.extend([p[4] for p in tparts]); wQV0_all.extend([p[5] for p in tparts])
        XQh_all.extend([p[6] for p in tparts]); yQh_all.extend([p[7] for p in tparts]); wQh_all.extend([p[8] for p in tparts])

    XQ0 = np.vstack(XQ0_all); yQ0 = np.concatenate(yQ0_all); wQ0 = np.concatenate(wQ0_all)
    XQV0 = np.vstack(XQV0_all); yQV0 = np.concatenate(yQV0_all); wQV0 = np.concatenate(wQV0_all)
    XQh = np.vstack(XQh_all); yQh = np.concatenate(yQh_all); wQh = np.concatenate(wQh_all)

    tail_specs = [
        ("q0N15_", XQ0,  yQ0,  wQ0,  160, 0.15, False),
        ("q0N85_", XQ0,  yQ0,  wQ0,  200, 0.85, False),
        ("q0N95_", XQ0,  yQ0,  wQ0,  240, 0.95, True),
        ("q0N98_", XQ0,  yQ0,  wQ0,  220, 0.98, True),
        ("qhN95_", XQh,  yQh,  wQh,  240, 0.95, True),
        # Split PV cloud-drop quantiles (yQV0 = (V_hat - V_true)/K > 0 when clouds collapse PV!)
        ("q0V15_", XQV0, yQV0, wQV0, 160, 0.85, False),
        ("q0V05_", XQV0, yQV0, wQV0, 160, 0.95, False),
    ]
    for prefix, X, y, sw, nt, q, do_bag in tail_specs:
        if len(X) < 100:
            continue
        t1 = time.perf_counter()
        base = prefix[:-1]
        mA = fit_hgb(X, y, sw, nt, loss="quantile", quantile=q, lr=0.05, min_leaf=65, l2=2.5, max_features=1.0, seed=42)
        W.update(export_hgb_to_arrays(mA, prefix))
        if do_bag:
            mB = fit_hgb(X, y, sw, nt, loss="quantile", quantile=q, lr=0.048, min_leaf=60, l2=2.5, max_features=0.80, seed=137)
            W.update(export_hgb_to_arrays(mB, base + "B_"))
            W[base + "wb"] = np.array([0.48], dtype=np.float32)
        print(f"      fit {prefix} (n={len(X)}, q={q}, bag={do_bag}) in {time.perf_counter()-t1:.1f}s", flush=True)

    W["prior_shapes"] = prior_shapes
    W["use_dst"] = np.array([1 if use_dst else 0], dtype=np.int32)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez_compressed(out_path, **W)
    fsize_kb = os.path.getsize(out_path) / 1024.0

    if val_bnames:
        vres = pool.map(_extract_tail_and_eval, [(b, W, prior_shapes, 12, use_dst) for b in val_bnames])
        st_arr = np.array([r[9] for r in vres])
        m_all, l_pk, v_pk, n_pk, p05_pk, p95_pk, bias_pk = st_arr.mean(axis=0)
        print(
            f"[v11 {split_name} dst={use_dst}] done in {time.perf_counter()-t0:.1f}s | {out_path} ({fsize_kb:.1f} KB, {len(W)} keys) | "
            f"all_N0={m_all:.4f} | Top20-Pk: L={l_pk:.4f}, V={v_pk:.4f}, NET={n_pk:.4f}, p05={p05_pk:+.4f}, p95={p95_pk:+.4f}, bias={bias_pk:+.4f}",
            flush=True,
        )
        return st_arr

    print(f"[v11 {split_name} dst={use_dst}] done in {time.perf_counter()-t0:.1f}s | {out_path} ({fsize_kb:.1f} KB, {len(W)} keys)", flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fold0", "south", "both", "cv", "full"])
    ap.add_argument("--out-dir", default=os.path.join(REPO_DIR, "outputs", "cv_weights_v11"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    ap.add_argument("--no-dst", action="store_true")
    ap.add_argument("--no-gpu", action="store_true")
    args = ap.parse_args()

    use_dst = not args.no_dst
    use_gpu = not args.no_gpu
    bnames = sorted(d for d in os.listdir(TRAINING_DIR) if os.path.isdir(os.path.join(TRAINING_DIR, d)) and d.startswith("b"))
    scenarios_by_name = {b: loader.load_scenario(os.path.join(TRAINING_DIR, b)) for b in bnames}
    with open(FOLDS_PATH) as f:
        folds = json.load(f)

    south_states = {"AZ", "NV", "CA", "TX", "FL", "GA"}
    tr_south = [b for b in bnames if scenarios_by_name[b].config.retail_tariff.reference_region in south_states]
    prefix = "weights_v11" if use_dst else "weights_v11_nodst"

    print(f"=== BEAT v11 Trainer | mode={args.mode} | dst={use_dst} | gpu={use_gpu} | workers={args.workers} ===", flush=True)
    with Pool(args.workers) as pool:
        if args.mode in ("fold0", "both"):
            val_b = folds[0]
            tr_b = [b for b in bnames if b not in set(val_b)]
            train_one_split("fold0", tr_b, val_b, scenarios_by_name, pool, os.path.join(args.out_dir, f"{prefix}_fold0.npz"), use_dst, use_gpu)
        if args.mode in ("south", "both"):
            train_one_split("south", tr_south, VA_SOUTH, scenarios_by_name, pool, os.path.join(args.out_dir, f"{prefix}_south.npz"), use_dst, use_gpu)
        if args.mode == "cv":
            all_st = []
            for fid in range(4):
                val_b = folds[fid]
                tr_b = [b for b in bnames if b not in set(val_b)]
                all_st.append(
                    train_one_split(f"fold{fid}", tr_b, val_b, scenarios_by_name, pool, os.path.join(args.out_dir, f"{prefix}_fold{fid}.npz"), use_dst, use_gpu)
                )
            st = np.vstack(all_st).mean(axis=0)
            print(f"\n=== 4-FOLD 64-BLDG v11 OOF ===\n  all_N0={st[0]:.4f} | Top20-Pk: L={st[1]:.4f}, V={st[2]:.4f}, NET={st[3]:.4f}", flush=True)
            train_one_split("south", tr_south, VA_SOUTH, scenarios_by_name, pool, os.path.join(args.out_dir, f"{prefix}_south.npz"), use_dst, use_gpu)
        if args.mode == "full":
            train_one_split("full64", bnames, [], scenarios_by_name, pool, os.path.join(args.out_dir, f"{prefix}_full.npz"), use_dst, use_gpu)


if __name__ == "__main__":
    main()
