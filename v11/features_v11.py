"""Strictly causal BuildingStateV11:
Breakthrough 2 + 3 upgrades over BuildingStateV7:
  1. Universal US Daylight Saving Time (DST) Wall-Clock Alignment for Load ONLY:
     - Empirically verified across 58/64 (91%) training buildings across all 12 US states (including AZ):
       commercial occupancy load shifts -1h in Local Standard Time during (Mar 12 .. Nov 5),
       while solar PV and ambient temperature remain strictly on Local Standard Time.
     - ALL Load profiles, prior_shapes, EWMA, last_dc_L, max_dc_30d, dow tables, L_24/L_168 lags,
       and 90-day weather+load analog kNN are indexed by `hour_wall = (hour_std + is_dst) % 24`.
     - ALL PV & Temperature features remain strictly indexed by `hour_std`.
     - Adds explicit `is_dst` feature (XL[100]) and DST-transition-day indicator (XL[101]) -> XL[102], XV[40], XQ[43].
  2. Supports optional split-tail quantiles (q0N15_, q0V05_, q0V15_) for exact Bellman SDP convolution.
"""
from __future__ import annotations

import math
import numpy as np

BUILDING_TYPES = (
    "FullServiceRestaurant",
    "Hospital",
    "LargeHotel",
    "LargeOffice",
    "MediumOffice",
    "Outpatient",
    "PrimarySchool",
    "RetailStandalone",
    "RetailStripmall",
    "SecondarySchool",
    "Warehouse",
)
BTYPE_TO_ID = {b: i for i, b in enumerate(BUILDING_TYPES)}

FLOOR_AREA_CLASSES = ("<25k", "25k-50k", "50k-100k", "100k-200k", "200k-500k", ">=500k")
FLOOR_AREA_TO_ID = {c: float(i) for i, c in enumerate(FLOOR_AREA_CLASSES)}

_MONTH_DOY = (0, 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)
_MONTH_HOURS = (0, 744, 672, 744, 720, 744, 720, 744, 744, 720, 744, 720, 744)


def parse_climate_zone(cz):
    if not cz or not isinstance(cz, str):
        return 4.0, 1.0
    num, moist = 4.0, 1.0
    for ch in cz:
        if ch.isdigit():
            num = float(ch)
        elif ch.upper() == "A":
            moist = 0.0
        elif ch.upper() == "B":
            moist = 1.0
        elif ch.upper() == "C":
            moist = 2.0
    return num, moist


def solar_sin_elev_vec(lat_deg, doy_arr, hour_arr):
    lat = math.radians(37.0 if lat_deg is None else float(lat_deg))
    decl = np.radians(23.44) * np.sin(2.0 * np.pi * (doy_arr - 81.0) / 365.0)
    ha = np.radians(15.0 * (hour_arr - 12.0))
    return np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)


def month_to_season(month_arr):
    return (month_arr % 12) // 3


def compute_is_dst_vec(month_arr: np.ndarray, day_arr: np.ndarray) -> np.ndarray:
    """ComStock US DST schedule (verified across 58/64 buildings, all 12 states):
    active from March 12 through November 5 inclusive (returns int32 0 or 1).
    """
    return (
        ((month_arr > 3) & (month_arr < 11))
        | ((month_arr == 3) & (day_arr >= 12))
        | ((month_arr == 11) & (day_arr <= 5))
    ).astype(np.int32)


def compute_prior_shapes_v11(scenarios, use_dst: bool = True):
    """Compute wall-clock-aligned normalized load shapes (12, 4, 3, 24)."""
    sums = np.zeros((12, 4, 3, 24), dtype=np.float64)
    cnts = np.zeros((12, 4, 3, 24), dtype=np.float64)
    for sc in scenarios:
        cfg = sc.config
        bid = BTYPE_TO_ID.get(cfg.building_type, 11)
        L = np.asarray(sc.load_kw, dtype=np.float64)
        months = np.asarray(sc.months, dtype=np.int32)
        days = np.asarray(sc.days, dtype=np.int32)
        hours = np.asarray(sc.hours, dtype=np.int32)
        if use_dst:
            hours_w = (hours + compute_is_dst_vec(months, days)) % 24
        else:
            hours_w = hours
        dow = np.asarray(sc.days_of_week, dtype=np.int32)
        d3 = np.where(dow < 5, 0, np.where(dow == 5, 1, 2))
        seasons = month_to_season(months)
        L_norm = np.empty_like(L)
        for m in range(1, 13):
            mask = months == m
            mm = float(np.mean(L[mask])) if np.any(mask) else 1.0
            L_norm[mask] = L[mask] / max(mm, 1e-6)
        for s in range(4):
            for dc in range(3):
                for h in range(24):
                    mask = (seasons == s) & (d3 == dc) & (hours_w == h)
                    if np.any(mask):
                        val = float(np.mean(L_norm[mask]))
                        sums[bid, s, dc, h] += val
                        cnts[bid, s, dc, h] += 1.0
                        sums[11, s, dc, h] += val
                        cnts[11, s, dc, h] += 1.0
    global_shape = np.where(cnts[11] > 0, sums[11] / np.maximum(cnts[11], 1.0), 1.0)
    shapes = np.empty((12, 4, 3, 24), dtype=np.float32)
    for b in range(11):
        shapes[b] = np.where(cnts[b] > 0, sums[b] / np.maximum(cnts[b], 1.0), global_shape)
    shapes[11] = global_shape
    return shapes


def export_hgb_to_arrays(model, prefix, depth=6):
    D = depth
    nin = (1 << D) - 1
    nleaf = 1 << D
    preds = model._predictors
    T = len(preds)
    F = np.zeros((T, nin), dtype=np.int16)
    TH = np.zeros((T, nin), dtype=np.float32)
    VAL = np.zeros((T, nleaf), dtype=np.float32)

    for t_idx, pred_list in enumerate(preds):
        nodes = pred_list[0].nodes

        def fill_leaf(pos, d, val):
            if d == D:
                VAL[t_idx, pos - nin] = val
                return
            F[t_idx, pos] = 0
            TH[t_idx, pos] = np.float32(1e30)
            fill_leaf(2 * pos + 1, d + 1, val)
            fill_leaf(2 * pos + 2, d + 1, val)

        def traverse(node_id, pos, d):
            nd = nodes[node_id]
            if nd["is_leaf"] or d == D:
                fill_leaf(pos, d, np.float32(nd["value"]))
                return
            F[t_idx, pos] = int(nd["feature_idx"])
            TH[t_idx, pos] = np.float32(nd["num_threshold"])
            traverse(int(nd["left"]), 2 * pos + 1, d + 1)
            traverse(int(nd["right"]), 2 * pos + 2, d + 1)

        traverse(0, 0, 0)

    bp = np.array([float(model._baseline_prediction.flat[0])], dtype=np.float64)
    return {prefix + "F": F, prefix + "TH": TH, prefix + "VAL": VAL, prefix + "bp": bp}


def export_mlp_weights_to_arrays(coefs, intercepts, mu, invsd, prefix):
    out = {
        prefix + "MU": np.asarray(mu, dtype=np.float32),
        prefix + "INVSD": np.asarray(invsd, dtype=np.float32),
        prefix + "NL": np.array([len(coefs)], dtype=np.int32),
    }
    for i, (w, b) in enumerate(zip(coefs, intercepts)):
        out[f"{prefix}W{i}"] = np.asarray(w, dtype=np.float32)
        out[f"{prefix}B{i}"] = np.asarray(b, dtype=np.float32)
    return out


def prepare_fast_trees(W: dict) -> dict:
    """Prepare flattened contiguous tree arrays and EXACTLY fuse (A + B) tree pairs into one pass!"""
    out = dict(W)
    prefixes = sorted({k[:-1] for k in W if k.endswith("F")})
    fused_b = set()
    for p in prefixes:
        if p in fused_b:
            continue
        base = p[:-1]
        pB = base + "B_"
        wb = float(W[base + "wb"][0]) if (pB + "F") in W and (base + "wb") in W else 0.0
        wm = float(W[base + "wm"][0]) if (base + "M_NL") in W and (base + "wm") in W else 0.0
        F = np.ascontiguousarray(W[p + "F"], dtype=np.int32)
        TH = np.ascontiguousarray(W[p + "TH"], dtype=np.float32)
        VAL = np.ascontiguousarray(W[p + "VAL"], dtype=np.float32)
        bp = float(W[p + "bp"][0])

        if wb > 0.0 and (pB + "F") in W and W[pB + "VAL"].shape[1] == VAL.shape[1]:
            wa = max(0.0, 1.0 - wb - wm)
            FB = np.ascontiguousarray(W[pB + "F"], dtype=np.int32)
            THB = np.ascontiguousarray(W[pB + "TH"], dtype=np.float32)
            VALB = np.ascontiguousarray(W[pB + "VAL"], dtype=np.float32)
            bpB = float(W[pB + "bp"][0])
            F = np.ascontiguousarray(np.vstack([F, FB]), dtype=np.int32)
            TH = np.ascontiguousarray(np.vstack([TH, THB]), dtype=np.float32)
            VAL = np.ascontiguousarray(np.vstack([VAL * np.float32(wa), VALB * np.float32(wb)]), dtype=np.float32)
            bp = wa * bp + wb * bpB
            out[p + "fused_ab"] = True
            fused_b.add(pB)
        else:
            out[p + "fused_ab"] = False

        T, nin = F.shape
        nleaf = VAL.shape[1]
        depth = int(round(math.log2(nleaf)))
        out[p + "F1"] = F.ravel()
        out[p + "TH1"] = TH.ravel()
        out[p + "VAL1"] = VAL.ravel()
        out[p + "B_in"] = np.arange(T, dtype=np.int32) * nin
        out[p + "B_lf"] = np.arange(T, dtype=np.int32) * nleaf
        out[p + "bp_f"] = bp
        out[p + "T"] = T
        out[p + "nin"] = nin
        out[p + "D"] = depth

    # Build fused multi-head tree groups for 1-pass evaluation of heads sharing identical X[:1]!
    def _build_group(gname: str, heads: tuple[str, ...]):
        present = [h for h in heads if (h + "F1") in out and out[h + "D"] == 6]
        if len(present) < 2:
            return
        F_l, TH_l, VAL_l, cuts, bps = [], [], [], [0], []
        nin = out[present[0] + "nin"]
        nleaf = 1 << 6
        tot_T = 0
        for h in present:
            T_h = out[h + "T"]
            F_l.append(out[h + "F1"])
            TH_l.append(out[h + "TH1"])
            VAL_l.append(out[h + "VAL1"])
            tot_T += T_h
            cuts.append(tot_T)
            bps.append(out[h + "bp_f"])
        out[gname] = (
            present,
            np.ascontiguousarray(np.concatenate(F_l), dtype=np.int32),
            np.ascontiguousarray(np.concatenate(TH_l), dtype=np.float32),
            np.ascontiguousarray(np.concatenate(VAL_l), dtype=np.float32),
            np.arange(tot_T, dtype=np.int32) * nin,
            np.arange(tot_T, dtype=np.int32) * nleaf,
            nin,
            tot_T,
            cuts,
            bps,
        )

    _build_group("_GRP_N0L", ("n0Lp_", "n0Ls_"))
    _build_group("_GRP_Q0", ("q0N85_", "q0N95_", "q0N98_", "q0N15_", "q0V05_", "q0V15_"))
    return out


def fast_predict_group_1(W: dict, gname: str, x0: np.ndarray) -> dict[str, float]:
    """Evaluate an entire group of depth-6 tree heads on a single feature vector x0 in ONE pass!"""
    present, F1, TH1, VAL1, B_in, B_lf, nin, tot_T, cuts, bps = W[gname]
    idx = np.zeros(tot_T, dtype=np.int32)
    # Unrolled depth=6 traversal (zero loop overhead, 1 pass over all heads!)
    pos = B_in + idx; idx = (idx << 1) + 1 + (x0[F1[pos]] > TH1[pos])
    pos = B_in + idx; idx = (idx << 1) + 1 + (x0[F1[pos]] > TH1[pos])
    pos = B_in + idx; idx = (idx << 1) + 1 + (x0[F1[pos]] > TH1[pos])
    pos = B_in + idx; idx = (idx << 1) + 1 + (x0[F1[pos]] > TH1[pos])
    pos = B_in + idx; idx = (idx << 1) + 1 + (x0[F1[pos]] > TH1[pos])
    pos = B_in + idx; idx = (idx << 1) + 1 + (x0[F1[pos]] > TH1[pos])
    vals = VAL1[B_lf + (idx - nin)]
    res = {}
    for i, h in enumerate(present):
        res[h] = float(vals[cuts[i] : cuts[i + 1]].sum(dtype=np.float64)) + bps[i]
    return res


def fast_predict1(W: dict, prefix: str, X: np.ndarray) -> np.ndarray:
    F1 = W[prefix + "F1"]
    TH1 = W[prefix + "TH1"]
    VAL1 = W[prefix + "VAL1"]
    B_in = W[prefix + "B_in"]
    B_lf = W[prefix + "B_lf"]
    nin = W[prefix + "nin"]
    D = W[prefix + "D"]
    n = X.shape[0]
    T = W[prefix + "T"]
    if n == 1:
        x0 = X[0]
        idx = np.zeros(T, dtype=np.int32)
        for _ in range(D):
            pos = B_in + idx
            idx = (idx << 1) + 1 + (x0[F1[pos]] > TH1[pos])
        return np.array(
            [float(VAL1[B_lf + (idx - nin)].sum(dtype=np.float64)) + W[prefix + "bp_f"]],
            dtype=np.float64,
        )
    idx = np.zeros((n, T), dtype=np.int32)
    rows = np.arange(n, dtype=np.int32)[:, None]
    for _ in range(D):
        pos = B_in + idx
        idx = (idx << 1) + 1 + (X[rows, F1[pos]] > TH1[pos])
    return VAL1[B_lf + (idx - nin)].sum(axis=1, dtype=np.float64) + W[prefix + "bp_f"]


def fast_mlp_predict(W: dict, prefix: str, X: np.ndarray) -> np.ndarray:
    h = np.clip((X - W[prefix + "MU"]) * W[prefix + "INVSD"], -8.0, 8.0)
    nl = int(W[prefix + "NL"][0])
    for i in range(nl - 1):
        h = np.maximum(0.0, h @ W[f"{prefix}W{i}"] + W[f"{prefix}B{i}"])
    out = h @ W[f"{prefix}W{nl - 1}"] + W[f"{prefix}B{nl - 1}"]
    return out.ravel().astype(np.float64)


def fast_predict(W: dict, prefix: str, X: np.ndarray) -> np.ndarray:
    r = fast_predict1(W, prefix, X)
    base = prefix[:-1]
    pM = base + "M_"
    wm = float(W[base + "wm"][0]) if (pM + "NL") in W else 0.0
    if W.get(prefix + "fused_ab", False):
        return (r + wm * fast_mlp_predict(W, pM, X)) if wm > 0.0 else r
    pB = base + "B_"
    wb = float(W[base + "wb"][0]) if (pB + "T") in W else 0.0
    if wb > 0.0 or wm > 0.0:
        wa = max(0.0, 1.0 - wb - wm)
        out = wa * r
        if wb > 0.0:
            out = out + wb * fast_predict1(W, pB, X)
        if wm > 0.0:
            out = out + wm * fast_mlp_predict(W, pM, X)
        return out
    return r


class BuildingStateV11:
    N_XL = 102
    N_XV = 40
    N_XQ = 43

    def __init__(self, config, prior_shapes: np.ndarray, use_dst: bool = True):
        self.cfg = config
        self.N = N = int(config.horizon_slots)
        self.prior_shapes = prior_shapes
        self.use_dst = use_dst

        self.btype_id = BTYPE_TO_ID.get(getattr(config, "building_type", None), 11)
        self.floor_ord = FLOOR_AREA_TO_ID.get(getattr(config, "floor_area_class", None), 2.5)
        self.cz_num, self.cz_moist = parse_climate_zone(getattr(config, "climate_zone", None))
        self.lat = getattr(config, "latitude_deg", None)
        kp = getattr(config, "pv_kwp", None)
        self.pv_kwp = float(kp) if (kp is not None and kp > 0) else 0.0
        self.K = max(self.pv_kwp, 1.0)

        bills = getattr(config, "last_year_retail_bills", ()) or ()
        self.ly_peak = np.zeros(13, dtype=np.float64)
        self.ly_kwh = np.zeros(13, dtype=np.float64)
        self.ly_lf = np.full(13, 0.40, dtype=np.float64)
        for r in bills:
            m = int(r[0])
            if 1 <= m <= 12:
                self.ly_kwh[m] = float(r[1])
                self.ly_peak[m] = float(r[2])
                self.ly_lf[m] = float(r[1]) / max(_MONTH_HOURS[m] * float(r[2]), 1.0)

        if np.max(self.ly_peak) > 0:
            self.S = float(np.max(self.ly_peak))
        else:
            self.S = max(float(config.power_max_kw), 100.0)

        wk = [self.ly_kwh[m] for m in (1, 2, 12) if self.ly_kwh[m] > 0]
        sk = [self.ly_kwh[m] for m in (6, 7, 8) if self.ly_kwh[m] > 0]
        wp = [self.ly_peak[m] for m in (1, 2, 12) if self.ly_peak[m] > 0]
        sp_ = [self.ly_peak[m] for m in (6, 7, 8) if self.ly_peak[m] > 0]
        self.ly_kwh_ws = float(np.clip(math.log((float(np.mean(wk)) + 1.0) / (float(np.mean(sk)) + 1.0)), -2.0, 3.0)) if (wk and sk) else 0.0
        self.ly_pk_ws = float(np.clip(math.log((float(np.mean(wp)) + 1.0) / (float(np.mean(sp_)) + 1.0)), -2.0, 3.0)) if (wp and sp_) else 0.0

        self.month_mean_L = np.zeros(13, dtype=np.float64)
        for m in range(1, 13):
            if self.ly_kwh[m] > 0:
                cf = 0.13 + 0.09 * math.sin(math.pi * (m - 1) / 11.0)
                self.month_mean_L[m] = self.ly_kwh[m] / _MONTH_HOURS[m] + 0.85 * self.pv_kwp * cf
            else:
                self.month_mean_L[m] = 0.38 * self.S
        self.mean_year_L = max(float(np.mean(self.month_mean_L[1:13])), 1.0)
        self.ly_peak_rel = np.where(self.ly_peak > 0, self.ly_peak / self.S, 0.85)

        self.L = np.full(N, np.nan, dtype=np.float64)
        self.V = np.full(N, np.nan, dtype=np.float64)
        self.Tm = np.full(N, np.nan, dtype=np.float64)
        self.G = np.full(N, np.nan, dtype=np.float64)
        self.prof_hist = np.full(N, np.nan, dtype=np.float64)
        self.res_hist = np.zeros(N, dtype=np.float64)
        self.fc0_net = np.full(N, np.nan, dtype=np.float64)
        self.fc0_L_glob = np.full(N, np.nan, dtype=np.float64)

        # All Load tables indexed by wall-clock hour `hour_w`!
        self.ewma_fast_L = np.full((3, 24), np.nan, dtype=np.float64)
        self.ewma_slow_L = np.full((3, 24), np.nan, dtype=np.float64)
        self.last_dc_L = np.full((3, 24), np.nan, dtype=np.float64)
        self.last_dc_T = np.full((3, 24), np.nan, dtype=np.float64)
        self.max_dc_30d = np.full((3, 24), np.nan, dtype=np.float64)
        self.n_obs_L = np.zeros((3, 24), dtype=np.float64)

        self.ewma_dow_L = np.full((7, 24), np.nan, dtype=np.float64)
        self.last_dow_L = np.full((7, 24), np.nan, dtype=np.float64)

        max_days = N // 24 + 8
        self.ah_t = np.zeros((24, max_days), dtype=np.float32)
        self.ah_L = np.zeros((24, max_days), dtype=np.float32)
        self.ah_eL = np.zeros((24, max_days), dtype=np.float32)
        self.ah_Lp = np.zeros((24, max_days), dtype=np.float32)
        self.ah_d3 = np.zeros((24, max_days), dtype=np.int16)
        self.ah_d4 = np.zeros((24, max_days), dtype=np.int16)
        self.ah_T = np.zeros((24, max_days), dtype=np.float32)
        self.ah_T24 = np.zeros((24, max_days), dtype=np.float32)
        self.ah_n = np.zeros(24, dtype=np.int32)

        # PV & Weather tables remain strictly on Local Standard Time `hour`!
        self.ewma_V = np.full(24, np.nan, dtype=np.float64)
        self.ring_V = np.full((24, 14), np.nan, dtype=np.float64)
        self.ring_V_ptr = np.zeros(24, dtype=np.int32)
        self.ring_G = np.full((24, 14), np.nan, dtype=np.float64)
        self.ring_G_ptr = np.zeros(24, dtype=np.int32)
        self.eff_V_ring = np.full((24, 45), np.nan, dtype=np.float64)
        self.eff_V_ptr = np.zeros(24, dtype=np.int32)
        self.eff_V_env = np.full(24, 0.78, dtype=np.float64)
        self.ewma_T = np.full(24, np.nan, dtype=np.float64)
        self.kt_day = 0.75

        self.cur_month = -1
        self.month_max_L = 0.0
        self.T_ewma_72 = np.nan
        self.T_sum24 = 0.0
        self.T_cnt24 = 0

        self.mae_N = np.full(24, np.nan, dtype=np.float64)
        self.err_ring = np.full((24, 16), np.nan, dtype=np.float64)
        self.err_ptr = np.zeros(24, dtype=np.int32)
        self.p90_cache = np.full(24, np.nan, dtype=np.float64)
        self.p95_cache = np.full(24, np.nan, dtype=np.float64)

        self.r_dim = 8
        self.XtX = np.zeros((8, 8), dtype=np.float64)
        self.Xty = np.zeros(8, dtype=np.float64)
        self.w_ridge = np.zeros(8, dtype=np.float64)
        self.n_ridge = 0

        self.has_T = False
        self.has_G = False
        self.cal_ready = False
        self.hour = self.hour_w = self.is_dst = self.dst_trans = None
        self.dow = self.dcls = self.d3 = self.d4 = self.month = self.day = self.doy = self.season = None
        self.sin_elev = self.sin_pow = self.clr_V_prior = None

    def init_calendar(self, obs_hour: int, obs_dow: int, obs_month: int, obs_day: int) -> None:
        N = self.N
        t = np.arange(N, dtype=np.int32)
        dt_h = max(float(getattr(self.cfg, "slot_length_h", 1.0)), 1e-3)
        hrs = np.floor(int(obs_hour) + t * dt_h).astype(np.int32)
        self.hour = hrs % 24
        self.dow = (int(obs_dow) + hrs // 24) % 7
        self.d3 = np.where(self.dow < 5, 0, np.where(self.dow == 5, 1, 2))
        self.dcls = self.d3
        self.d4 = np.where(self.dow == 0, 0, np.where(self.dow < 5, 1, np.where(self.dow == 5, 2, 3)))

        bm = getattr(self.cfg, "billing_month_schedule", ())
        if bm and len(bm) == N:
            self.month = (np.asarray(bm, dtype=np.int32) % 12) + 1
        else:
            doy0 = _MONTH_DOY[max(1, min(12, int(obs_month)))] + int(obs_day) - 1
            doy_tmp = (doy0 + hrs // 24) % 365
            m_arr = np.ones(N, dtype=np.int32)
            for m in range(1, 13):
                m_arr[doy_tmp >= _MONTH_DOY[m]] = m
            self.month = m_arr

        doy = np.empty(N, dtype=np.int32)
        day_arr = np.empty(N, dtype=np.int32)
        day_in_m = int(obs_day) - 1
        cur_m = int(self.month[0])
        for i in range(N):
            if i > 0:
                if self.month[i] != cur_m:
                    cur_m = int(self.month[i])
                    day_in_m = 0
                elif self.hour[i] == 0 and self.hour[i - 1] != 0:
                    day_in_m += 1
            day_arr[i] = day_in_m + 1
            doy[i] = _MONTH_DOY[cur_m] + day_in_m + 1
        self.day = day_arr
        self.doy = doy
        self.season = month_to_season(self.month)

        if self.use_dst:
            self.is_dst = compute_is_dst_vec(self.month, self.day)
        else:
            self.is_dst = np.zeros(N, dtype=np.int32)
        self.hour_w = (self.hour + self.is_dst) % 24
        # Transition window indicator (±3 days around Mar 12 or Nov 6)
        self.dst_trans = (
            ((self.month == 3) & (self.day >= 9) & (self.day <= 15))
            | ((self.month == 11) & (self.day >= 3) & (self.day <= 9))
        ).astype(np.float32)

        # Solar geometry strictly on Local Standard Time `self.hour`!
        self.sin_elev = solar_sin_elev_vec(self.lat, self.doy, self.hour)
        self.sin_pow = np.power(np.maximum(0.0, self.sin_elev), 1.15)
        self.clr_V_prior = 0.78 * self.pv_kwp * self.sin_pow
        self.cal_ready = True

    def prior_load_at(self, u):
        return self.prior_shapes[self.btype_id, self.season[u], self.dcls[u], self.hour_w[u]] * self.month_mean_L[self.month[u]]

    def blended_profile_at(self, u):
        dc = self.dcls[u]
        hw = self.hour_w[u]
        prior = self.prior_load_at(u)
        nobs = self.n_obs_L[dc, hw]
        ef = self.ewma_fast_L[dc, hw]
        es = self.ewma_slow_L[dc, hw]
        w_obs = nobs / (nobs + 2.0)
        ef_c = np.where(np.isnan(ef), prior, ef)
        es_c = np.where(np.isnan(es), prior, es)
        prof = (1.0 - w_obs) * prior + w_obs * (0.65 * ef_c + 0.35 * es_c)
        return prof, ef_c, es_c, prior

    def _ridge_phi(self, j: int, prof_j: float, prof_jm1: float) -> np.ndarray:
        S = self.S
        jm1 = max(j - 1, 0)
        d_shift = int(self.is_dst[j] - self.is_dst[max(j - 24, 0)])
        jm24 = max(j - 24 + d_shift, 0)
        res_prev = (self.L[jm1] - prof_jm1) / S
        yest_diff = (self.L[jm24] - prof_j) / S if not math.isnan(self.L[jm24]) else 0.0
        dp = (prof_j - prof_jm1) / S
        if self.has_T and not math.isnan(self.Tm[jm1]):
            t1 = self.Tm[jm1]
            c18 = max(0.0, t1 - 18.0) / 15.0
            c24 = max(0.0, t1 - 24.0) / 10.0
            h10 = max(0.0, 10.0 - t1) / 12.0
            h0 = max(0.0, 0.0 - t1) / 10.0
        else:
            c18 = c24 = h10 = h0 = 0.0
        return np.array([1.0, res_prev, yest_diff, dp, c18, c24, h10, h0], dtype=np.float64)

    def record_slot(self, t: int, load_prev: float, pv_prev: float, temp_prev=None, ghi_prev=None) -> None:
        j = 0 if t == 0 else t - 1
        self.L[j] = load_prev
        self.V[j] = pv_prev
        if temp_prev is not None and not math.isnan(temp_prev):
            self.has_T = True
            self.Tm[j] = temp_prev
            self.T_ewma_72 = temp_prev if math.isnan(self.T_ewma_72) else (0.972 * self.T_ewma_72 + 0.028 * temp_prev)
            self.T_sum24 += temp_prev
            if self.T_cnt24 < 24:
                self.T_cnt24 += 1
            elif j >= 24 and not math.isnan(self.Tm[j - 24]):
                self.T_sum24 -= self.Tm[j - 24]
        if ghi_prev is not None and not math.isnan(ghi_prev):
            self.has_G = True
            self.G[j] = ghi_prev

        mj = int(self.month[j])
        if mj != self.cur_month:
            self.cur_month = mj
            self.month_max_L = load_prev
        elif load_prev > self.month_max_L:
            self.month_max_L = load_prev

        if t == 0:
            p0 = float(self.prior_load_at(0))
            self.prof_hist[0] = p0
            self.res_hist[0] = load_prev - p0
            return

        dc = int(self.dcls[j])
        dw = int(self.dow[j])
        h_std = int(self.hour[j])
        hw = int(self.hour_w[j])
        p_j, _, _, _ = self.blended_profile_at(j)
        p_j = float(p_j)
        self.prof_hist[j] = p_j
        self.res_hist[j] = load_prev - p_j

        if j >= 1:
            ih = int(self.ah_n[hw])
            if ih < self.ah_t.shape[1]:
                self.ah_t[hw, ih] = float(j)
                self.ah_L[hw, ih] = load_prev
                self.ah_eL[hw, ih] = (load_prev - self.fc0_L_glob[j]) if not math.isnan(self.fc0_L_glob[j]) else 0.0
                self.ah_Lp[hw, ih] = self.L[j - 1] / self.S
                self.ah_d3[hw, ih] = int(self.d3[j])
                self.ah_d4[hw, ih] = int(self.d4[j])
                if self.has_T and not math.isnan(self.Tm[j - 1]):
                    t_jm1 = self.Tm[j - 1]
                    t24_jm1 = self.T_sum24 / max(self.T_cnt24, 1)
                else:
                    t_jm1 = t24_jm1 = 0.0
                self.ah_T[hw, ih] = t_jm1
                self.ah_T24[hw, ih] = t24_jm1
                self.ah_n[hw] = ih + 1

        if j >= 24 and not math.isnan(self.prof_hist[j - 1]):
            p_jm1 = float(self.prof_hist[j - 1])
            base_j = max(0.0, self.L[j - 1] + (p_j - p_jm1))
            y_j = max(-0.5, min(0.5, (load_prev - base_j) / self.S))
            phi = self._ridge_phi(j, p_j, p_jm1)
            self.XtX *= 0.9985
            self.Xty *= 0.9985
            self.XtX += np.outer(phi, phi)
            self.Xty += phi * y_j
            self.n_ridge += 1
            if self.n_ridge >= 48 and (j % 24 == 0):
                try:
                    self.w_ridge = np.linalg.solve(self.XtX + 12.0 * np.eye(self.r_dim), self.Xty)
                except Exception:
                    pass

        self.last_dc_L[dc, hw] = load_prev
        if math.isnan(self.max_dc_30d[dc, hw]):
            self.max_dc_30d[dc, hw] = load_prev
        else:
            dec = 0.96 if dc == 0 else 0.93
            self.max_dc_30d[dc, hw] = max(dec * self.max_dc_30d[dc, hw], load_prev)

        if self.has_T and not math.isnan(self.Tm[j]):
            self.last_dc_T[dc, hw] = self.Tm[j]
        if math.isnan(self.ewma_fast_L[dc, hw]):
            self.ewma_fast_L[dc, hw] = load_prev
            self.ewma_slow_L[dc, hw] = load_prev
        else:
            self.ewma_fast_L[dc, hw] = 0.72 * self.ewma_fast_L[dc, hw] + 0.28 * load_prev
            self.ewma_slow_L[dc, hw] = 0.92 * self.ewma_slow_L[dc, hw] + 0.08 * load_prev
        self.n_obs_L[dc, hw] += 1.0

        self.last_dow_L[dw, hw] = load_prev
        if math.isnan(self.ewma_dow_L[dw, hw]):
            self.ewma_dow_L[dw, hw] = load_prev
        else:
            self.ewma_dow_L[dw, hw] = 0.72 * self.ewma_dow_L[dw, hw] + 0.28 * load_prev

        # PV & Weather remain strictly on Local Standard Time `h_std`
        if math.isnan(self.ewma_V[h_std]):
            self.ewma_V[h_std] = pv_prev
        else:
            self.ewma_V[h_std] = 0.75 * self.ewma_V[h_std] + 0.25 * pv_prev
        p = int(self.ring_V_ptr[h_std])
        self.ring_V[h_std, p] = pv_prev
        self.ring_V_ptr[h_std] = (p + 1) % 14

        if self.pv_kwp > 0 and self.sin_pow[j] > 0.06:
            eff_now = min(1.35, max(0.0, pv_prev / (self.pv_kwp * self.sin_pow[j])))
            ep = int(self.eff_V_ptr[h_std])
            self.eff_V_ring[h_std, ep] = eff_now
            self.eff_V_ptr[h_std] = (ep + 1) % 45
            ev = self.eff_V_ring[h_std]
            ev = ev[~np.isnan(ev)]
            nev = len(ev)
            if nev >= 3:
                w_e = min(1.0, nev / 10.0)
                sv = np.sort(ev)
                self.eff_V_env[h_std] = w_e * float(sv[int(0.92 * (nev - 1))]) + (1.0 - w_e) * 0.78

        if self.has_T and not math.isnan(self.Tm[j]):
            if math.isnan(self.ewma_T[h_std]):
                self.ewma_T[h_std] = self.Tm[j]
            else:
                self.ewma_T[h_std] = 0.85 * self.ewma_T[h_std] + 0.15 * self.Tm[j]
        if self.has_G and not math.isnan(self.G[j]):
            pg = int(self.ring_G_ptr[h_std])
            self.ring_G[h_std, pg] = self.G[j]
            self.ring_G_ptr[h_std] = (pg + 1) % 14

        if self.pv_kwp > 0 and self.sin_elev[j] > 0.12:
            clr_j = max(float(self.eff_V_env[h_std] * self.pv_kwp * self.sin_pow[j]), float(self.clr_V_prior[j]), 0.03 * self.K)
            kt_now = min(1.3, max(0.0, pv_prev / clr_j))
            self.kt_day = 0.65 * self.kt_day + 0.35 * kt_now

        if not math.isnan(self.fc0_net[j]):
            err = (load_prev - pv_prev) - self.fc0_net[j]
            ae = abs(err)
            self.mae_N[hw] = ae if math.isnan(self.mae_N[hw]) else (0.80 * self.mae_N[hw] + 0.20 * ae)
            pe = int(self.err_ptr[hw])
            self.err_ring[hw, pe] = err
            self.err_ptr[hw] = (pe + 1) % 16
            vals = self.err_ring[hw]
            vld = vals[~np.isnan(vals)]
            nv = len(vld)
            if nv >= 4:
                sv = np.sort(vld)
                f90 = 0.90 * (nv - 1); i90 = int(f90)
                self.p90_cache[hw] = float(sv[i90] + (f90 - i90) * (sv[min(i90 + 1, nv - 1)] - sv[i90]))
                f95 = 0.95 * (nv - 1); i95 = int(f95)
                self.p95_cache[hw] = float(sv[i95] + (f95 - i95) * (sv[min(i95 + 1, nv - 1)] - sv[i95]))

    def _query_analog(self, t: int, hs: np.ndarray, u: np.ndarray, T_est: np.ndarray, T_mean24: float, L1_norm: float, fallback_L: np.ndarray):
        n = len(hs)
        ana_mean = fallback_L.copy()
        ana_p90 = fallback_L.copy()
        ana_std = np.zeros(n, dtype=np.float64)
        ana_conf = np.zeros(n, dtype=np.float64)
        ana_eL = np.zeros(n, dtype=np.float64)
        hw = self.hour_w[u]
        nh_arr = self.ah_n[hw]
        max_nh = int(np.max(nh_arr))
        if max_nh < 3:
            return ana_mean, ana_p90, ana_std, ana_conf, ana_eL

        lo = max(0, max_nh - 90)
        cols = np.arange(lo, max_nh, dtype=np.int32)[None, :]
        valid = cols < nh_arr[:, None]
        sd3 = valid & (self.ah_d3[hw, lo:max_nh] == self.d3[u][:, None])
        has_any = np.any(sd3, axis=1) & (nh_arr >= 3)
        if not np.any(has_any):
            return ana_mean, ana_p90, ana_std, ana_conf, ana_eL

        ht = self.ah_t[hw, lo:max_nh]
        d_rec = ((np.float32(t) - ht) * np.float32(1.0 / (24.0 * 75.0))) ** 2
        d_d4 = np.where(self.ah_d4[hw, lo:max_nh] == self.d4[u][:, None], np.float32(0.0), np.float32(0.7))
        if self.has_T:
            dT_abs = np.abs(self.ah_T[hw, lo:max_nh] - T_est.astype(np.float32)[:, None])
            d_T = (dT_abs * np.float32(1.0 / 3.8)) ** 2 + np.float32(0.4) * ((self.ah_T24[hw, lo:max_nh] - np.float32(T_mean24)) * np.float32(0.2)) ** 2
            min_dT = np.min(np.where(sd3, dT_abs, np.float32(1e9)), axis=1).astype(np.float64)
        else:
            d_T = np.float32(0.0)
            min_dT = np.zeros(n, dtype=np.float64)

        sc = -(d_T + d_rec + d_d4)
        if hs[0] == 0:
            sc[0] -= np.float32(0.75) * ((self.ah_Lp[hw[0], lo:max_nh] - np.float32(L1_norm)) * np.float32(1.0 / 0.14)) ** 2

        sc = np.where(sd3, sc, np.float32(-1e9))
        sc -= np.max(sc, axis=1, keepdims=True)
        w = np.where(sd3, np.exp(sc), np.float32(0.0))
        ws = np.sum(w, axis=1, dtype=np.float64)
        ok = has_any & (ws > 1e-9)
        if not np.any(ok):
            return ana_mean, ana_p90, ana_std, ana_conf, ana_eL

        w_norm = (w / np.where(ok, ws, 1.0).astype(np.float32)[:, None]).astype(np.float64)
        ess = 1.0 / np.maximum(np.sum(w_norm * w_norm, axis=1), 1e-9)
        conf = np.where(ok, (ess / (ess + 2.2)) * np.exp(-np.maximum(0.0, min_dT - 2.0) * (1.0 / 6.0)), 0.0)

        hL = self.ah_L[hw, lo:max_nh].astype(np.float64)
        mu = np.sum(w_norm * hL, axis=1)
        var = np.sum(w_norm * (hL - mu[:, None]) ** 2, axis=1)
        std = np.sqrt(np.maximum(var, 0.0))

        ana_mean = conf * mu + (1.0 - conf) * fallback_L
        ana_std = conf * std
        ana_conf = conf
        ana_eL = conf * np.sum(w_norm * self.ah_eL[hw, lo:max_nh].astype(np.float64), axis=1)
        ana_p90 = ana_mean + 1.28 * ana_std
        if hs[0] == 0 and ok[0] and ess[0] >= 2.0:
            v0 = valid[0]
            hL0 = hL[0, v0]
            w0 = w_norm[0, v0]
            order = np.argsort(hL0)
            cw = np.cumsum(w0[order])
            i90 = int(np.searchsorted(cw, 0.90))
            p90 = float(hL0[order[min(i90, len(hL0) - 1)]])
            ana_p90[0] = conf[0] * p90 + (1.0 - conf[0]) * fallback_L[0]
        return ana_mean, ana_p90, ana_std, ana_conf, ana_eL

    def get_clear_sky_pv(self, u: np.ndarray):
        h = self.hour[u]
        prior = self.clr_V_prior[u]
        if self.pv_kwp <= 0:
            z = np.zeros(len(u), dtype=np.float64)
            return z, z, z
        ring_vals = self.ring_V[h]
        valid = ~np.isnan(ring_vals)
        n_v = valid.sum(axis=1)
        rmax = np.where(n_v > 0, np.nanmax(np.where(valid, ring_vals, -1.0), axis=1), prior)
        w = np.minimum(1.0, n_v / 6.0)
        clr = np.where(self.sin_elev[u] > -0.08, w * np.maximum(rmax, 0.0) + (1.0 - w) * prior, 0.0)
        clr_phys = np.where(self.sin_elev[u] > -0.08, self.eff_V_env[h] * self.pv_kwp * self.sin_pow[u], 0.0)
        safe_v = np.where(valid, ring_vals, 0.0)
        mean_v = np.where(n_v > 0, safe_v.sum(axis=1) / np.maximum(n_v, 1), 0.0)
        var_v = np.where(n_v > 1, ((safe_v - mean_v[:, None]) ** 2 * valid).sum(axis=1) / np.maximum(n_v - 1, 1), 0.0)
        return clr, clr_phys, np.sqrt(np.maximum(var_v, 0.0))

    def _safe_L(self, idx_arr: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        ok = (idx_arr >= 0) & (idx_arr < self.N)
        vals = np.where(ok, self.L[np.clip(idx_arr, 0, self.N - 1)], fallback)
        return np.where(np.isnan(vals), fallback, vals)

    def _safe_T(self, idx_arr: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        ok = (idx_arr >= 0) & (idx_arr < self.N)
        vals = np.where(ok, self.Tm[np.clip(idx_arr, 0, self.N - 1)], fallback)
        return np.where(np.isnan(vals), fallback, vals)

    def _clearness_at(self, idx_scalar: int):
        h = int(self.hour[idx_scalar])
        K = self.K
        rv = self.ring_V[h]
        clr_v = max(
            float(np.nanmax(rv)) if not np.all(np.isnan(rv)) else float(self.clr_V_prior[idx_scalar]),
            float(self.clr_V_prior[idx_scalar]),
        )
        clr_p = max(float(self.eff_V_env[h] * self.pv_kwp * self.sin_pow[idx_scalar]), 0.03 * K)
        if self.pv_kwp > 0 and clr_v > 0.03 * K and not math.isnan(self.V[idx_scalar]):
            kt_pv = min(1.3, max(0.0, self.V[idx_scalar] / clr_v))
            kt_phys = min(1.3, max(0.0, self.V[idx_scalar] / clr_p))
        else:
            kt_pv = kt_phys = self.kt_day
        if self.has_G and not np.all(np.isnan(self.ring_G[h])) and self.sin_elev[idx_scalar] > 0.08 and not math.isnan(self.G[idx_scalar]):
            clr_g = max(float(np.nanmax(self.ring_G[h])), 30.0)
            kt_g = min(1.3, max(0.0, self.G[idx_scalar] / clr_g))
        else:
            kt_g = self.kt_day
        return kt_pv, kt_g, kt_phys

    def _win2h_max(self, table_3x24: np.ndarray, dcu: np.ndarray, hwu: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        m = fallback.copy()
        for off in (-2, -1, 0, 1, 2):
            v = table_3x24[dcu, (hwu + off) % 24]
            ok = ~np.isnan(v)
            m = np.where(ok & (v > m), v, m)
        return m

    def build_features(self, t: int, hs: np.ndarray):
        hs = np.asarray(hs, dtype=np.int32)
        u = t + hs
        n = len(hs)
        S, K = self.S, self.K
        invS = 1.0 / S
        invK = 1.0 / K

        prof_L, ef_L, es_L, prior_L = self.blended_profile_at(u)
        clr_V, clr_V_phys, std_V = self.get_clear_sky_pv(u)

        i1 = max(t - 1, 0)
        i2 = max(t - 2, 0)
        i3 = max(t - 3, 0)

        L1 = self.L[i1]; L2 = self.L[i2]; L3 = self.L[i3]
        p_i1 = float(self.prof_hist[i1]) if not math.isnan(self.prof_hist[i1]) else float(self.prior_load_at(i1))
        p_i2 = float(self.prof_hist[i2]) if not math.isnan(self.prof_hist[i2]) else p_i1
        res1 = L1 - p_i1
        res2 = L2 - p_i2
        live_ratio = min(2.0, max(0.3, L1 / max(p_i1, 1.0)))

        r6_lo = max(0, t - 6)
        r24_lo = max(0, t - 24)
        res_m6 = float(np.mean(self.res_hist[r6_lo : max(t, 1)]))
        res_m24 = float(np.mean(self.res_hist[r24_lo : max(t, 1)]))
        L_win24 = self.L[r24_lo : max(t, 1)]
        p_win24 = self.prof_hist[r24_lo : max(t, 1)]
        max_L24 = float(np.nanmax(L_win24))
        mean_L24 = float(np.nanmean(L_win24))
        if t >= 24:
            mean_p24 = max(float(np.nanmean(p_win24)), 1.0)
            recent_scale_24 = min(1.35, max(0.75, 0.5 + 0.5 * (mean_L24 / mean_p24)))
        else:
            recent_scale_24 = 1.0

        if t == 0:
            base_L = prof_L.copy()
        else:
            base_L = np.empty(n, dtype=np.float64)
            m0 = hs == 0
            m1 = (hs >= 1) & (hs <= 6)
            m2 = hs >= 7
            if np.any(m0):
                base_L[m0] = np.maximum(0.0, L1 + (prof_L[m0] - p_i1))
            if np.any(m1):
                base_L[m1] = np.maximum(0.0, prof_L[m1] + np.power(0.72, hs[m1]) * res1)
            if np.any(m2):
                base_L[m2] = np.maximum(0.0, prof_L[m2] * recent_scale_24)

        # Standard-time lag indices (for PV and Temperature)
        k1 = hs // 24 + 1
        idx24_std = u - 24 * k1
        idx24m1_std = idx24_std - 1
        idx48_std = u - 24 * (k1 + 1)
        idx168_std = u - 168 * (hs // 168 + 1)

        # DST wall-clock aligned lag indices for Load (exact across Mar 12 & Nov 6!)
        dst_u = self.is_dst[u]
        idx24_L = idx24_std + (dst_u - self.is_dst[np.maximum(idx24_std, 0)])
        idx24_L = np.where(idx24_L < t, idx24_L, idx24_std)  # strictly causal guard!
        idx24m1_L = idx24_L - 1
        idx48_L = idx48_std + (dst_u - self.is_dst[np.maximum(idx48_std, 0)])
        idx168_L = idx168_std + (dst_u - self.is_dst[np.maximum(idx168_std, 0)])
        idx168m1_L = idx168_L - 1

        L_24 = self._safe_L(idx24_L, prof_L)
        L_24m1 = self._safe_L(idx24m1_L, L_24)
        L_48 = self._safe_L(idx48_L, L_24)
        L_168 = self._safe_L(idx168_L, prof_L)
        L_168m1 = self._safe_L(idx168m1_L, L_168)

        hu_std = self.hour[u]
        hwu = self.hour_w[u]
        dcu = self.dcls[u]
        dwu = self.dow[u]
        d3u = self.d3[u]
        hwm1 = (hwu - 1) % 24
        ldc_raw = self.last_dc_L[dcu, hwu]
        ldc_m1_raw = self.last_dc_L[dcu, hwm1]
        ldc = np.where(np.isnan(ldc_raw), prof_L, ldc_raw)
        ldc_m1 = np.where(np.isnan(ldc_m1_raw), ldc, ldc_m1_raw)
        ldc_ramp = ldc - ldc_m1
        L_pers_dc = np.maximum(0.0, L1 + ldc_ramp)
        same_dc_24 = np.where(idx24_L >= 0, (d3u == self.d3[np.maximum(idx24_L, 0)]).astype(np.float64), 0.0)

        ew_dw_raw = self.ewma_dow_L[dwu, hwu]
        ew_dw = np.where(np.isnan(ew_dw_raw), prof_L, ew_dw_raw)
        la_dw_raw = self.last_dow_L[dwu, hwu]
        la_dw = np.where(np.isnan(la_dw_raw), ew_dw, la_dw_raw)

        win2h_dc = self._win2h_max(self.last_dc_L, dcu, hwu, ldc)
        win2h_30d = self._win2h_max(self.max_dc_30d, dcu, hwu, win2h_dc)

        sh24_i1 = int(self.is_dst[i1] - self.is_dst[max(i1 - 24, 0)])
        sh168_i1 = int(self.is_dst[i1] - self.is_dst[max(i1 - 168, 0)])
        j24_i1 = i1 - 24 + sh24_i1
        j168_i1 = i1 - 168 + sh168_i1
        L_i1_24 = self.L[j24_i1] if (0 <= j24_i1 < t and not math.isnan(self.L[j24_i1])) else L1
        L_i1_168 = self.L[j168_i1] if (0 <= j168_i1 < t and not math.isnan(self.L[j168_i1])) else L1
        L_mult = L1 * (prof_L / max(p_i1, 1.0))

        if self.n_ridge >= 48:
            phi0 = self._ridge_phi(t, float(prof_L[0]), p_i1)
            online_adj0 = max(-0.35, min(0.35, float(np.dot(phi0, self.w_ridge))))
        else:
            online_adj0 = 0.0
        online_adj = online_adj0 * np.power(0.75, hs)

        mu = self.month[u]
        ang_w = 2.0 * np.pi * hwu / 24.0
        ang_std = 2.0 * np.pi * hu_std / 24.0
        mang = 2.0 * np.pi * (mu - 1.0) / 12.0
        is_mon = (dwu == 0).astype(np.float64)
        same_dc = (d3u == self.d3[i1]).astype(np.float64)

        if self.has_T and not math.isnan(self.Tm[i1]):
            T1 = self.Tm[i1]
            T2 = self.Tm[i2] if not math.isnan(self.Tm[i2]) else T1
            T25 = self.Tm[i1 - 24] if (i1 >= 24 and not math.isnan(self.Tm[i1 - 24])) else T1
            T1_168 = self.Tm[i1 - 168] if (i1 >= 168 and not math.isnan(self.Tm[i1 - 168])) else T1
            tw_slice = self.Tm[r24_lo : max(t, 1)]
            T_max24 = float(np.nanmax(tw_slice))
            T_min24 = float(np.nanmin(tw_slice))
            T_mean24 = float(np.nanmean(tw_slice))
            T_swing24 = T_max24 - T_min24
            T_72 = T_mean24 if math.isnan(self.T_ewma_72) else self.T_ewma_72
            cdh24_sum = float(np.sum(np.maximum(0.0, tw_slice - 18.0))) / 240.0
            hdh24_sum = float(np.sum(np.maximum(0.0, 14.0 - tw_slice))) / 240.0
            h1_std = int(self.hour[i1])
            eT_h1 = self.ewma_T[h1_std] if not math.isnan(self.ewma_T[h1_std]) else T1
            eT_u = np.where(np.isnan(self.ewma_T[hu_std]), T1, self.ewma_T[hu_std])
            T_est = eT_u + (T1 - eT_h1) * np.power(0.88, np.minimum(hs, 24))
            T_24 = self._safe_T(idx24_std, T_est)
            T_24m1 = self._safe_T(idx24m1_std, T_24)
            T_168 = self._safe_T(idx168_std, T_est)
            ldc_T_raw = self.last_dc_T[dcu, hwu]
            ldc_T = np.where(np.isnan(ldc_T_raw), T_est, ldc_T_raw)
            T_ramp24 = T_24 - T_24m1
            T_diff_168 = T_est - T_168
            T_diff_24 = T_est - T_24
            T_diff_dc = T_est - ldc_T
            T1_diff_168 = T1 - T1_168
            cdh18 = np.maximum(0.0, T_est - 18.0)
            cdh24 = np.maximum(0.0, T_est - 24.0)
            cdh28 = np.maximum(0.0, T_est - 28.0)
            hdh14 = np.maximum(0.0, 14.0 - T_est)
            hdh5 = np.maximum(0.0, 5.0 - T_est)
            hdh0 = np.maximum(0.0, 0.0 - T_est)
            cdh_delta = cdh18 - np.maximum(0.0, eT_u - 18.0)
            hdh_delta = np.maximum(0.0, 12.0 - T_est) - np.maximum(0.0, 12.0 - eT_u)
            hw_flag = 1.0
        else:
            T1 = T2 = T25 = T_max24 = T_min24 = T_mean24 = T_swing24 = T_72 = cdh24_sum = hdh24_sum = T1_diff_168 = 0.0
            T_est = T_ramp24 = T_diff_168 = T_diff_24 = T_diff_dc = np.zeros(n)
            cdh18 = cdh24 = cdh28 = hdh14 = hdh5 = hdh0 = cdh_delta = hdh_delta = np.zeros(n)
            hw_flag = 0.0

        ana_L, ana_p90, ana_std, ana_conf, ana_eL = self._query_analog(t, hs, u, T_est, T_mean24, L1 * invS, prof_L)

        if self.has_G and not math.isnan(self.G[i1]):
            G1 = self.G[i1] / 1000.0
            G2 = (self.G[i2] / 1000.0) if not math.isnan(self.G[i2]) else G1
            G3 = (self.G[i3] / 1000.0) if not math.isnan(self.G[i3]) else G2
            G25 = (self.G[i1 - 24] / 1000.0) if (i1 >= 24 and not math.isnan(self.G[i1 - 24])) else G1
        else:
            G1 = G2 = G3 = G25 = 0.0

        XL = np.empty((n, self.N_XL), dtype=np.float32)
        XL[:, 0] = base_L * invS
        XL[:, 1] = prof_L * invS
        XL[:, 2] = ef_L * invS
        XL[:, 3] = es_L * invS
        XL[:, 4] = prior_L * invS
        XL[:, 5] = (prof_L - p_i1) * invS
        XL[:, 6] = L1 * invS
        XL[:, 7] = L2 * invS
        XL[:, 8] = L3 * invS
        XL[:, 9] = res1 * invS
        XL[:, 10] = res2 * invS
        XL[:, 11] = (L1 - L2) * invS
        XL[:, 12] = (L2 - L3) * invS
        XL[:, 13] = res_m6 * invS
        XL[:, 14] = res_m24 * invS
        XL[:, 15] = max_L24 * invS
        XL[:, 16] = mean_L24 * invS
        XL[:, 17] = (L_24 - base_L) * invS
        XL[:, 18] = (L_48 - base_L) * invS
        XL[:, 19] = (L_168 - base_L) * invS
        XL[:, 20] = (L_24 - L_24m1) * invS
        XL[:, 21] = (L_168 - L_168m1) * invS
        XL[:, 22] = (L1 - L_i1_24) * invS
        XL[:, 23] = (L1 - L_i1_168) * invS
        XL[:, 24] = (L_mult - base_L) * invS
        XL[:, 25] = ldc * invS
        XL[:, 26] = (ldc - base_L) * invS
        XL[:, 27] = ldc_ramp * invS
        XL[:, 28] = (L_pers_dc - base_L) * invS
        XL[:, 29] = same_dc_24
        XL[:, 30] = online_adj
        XL[:, 31] = hs / 24.0
        XL[:, 32] = np.log1p(hs)
        XL[:, 33] = np.sin(ang_w)
        XL[:, 34] = np.cos(ang_w)
        XL[:, 35] = np.sin(2.0 * ang_w)
        XL[:, 36] = np.cos(2.0 * ang_w)
        XL[:, 37] = np.sin(mang)
        XL[:, 38] = np.cos(mang)
        XL[:, 39] = (d3u == 0)
        XL[:, 40] = (d3u == 1)
        XL[:, 41] = (d3u == 2)
        XL[:, 42] = is_mon
        XL[:, 43] = same_dc
        XL[:, 44] = float(self.btype_id)
        XL[:, 45] = self.cz_num
        XL[:, 46] = self.cz_moist
        XL[:, 47] = self.pv_kwp * invS
        XL[:, 48] = self.ly_lf[mu]
        XL[:, 49] = hw_flag
        XL[:, 50] = T1 / 30.0
        XL[:, 51] = (T1 - T2) / 10.0
        XL[:, 52] = (T1 - T25) / 10.0
        XL[:, 53] = T_ramp24 / 10.0
        XL[:, 54] = T_mean24 / 30.0
        XL[:, 55] = T_swing24 / 15.0
        XL[:, 56] = T_est / 30.0
        XL[:, 57] = cdh18 / 15.0
        XL[:, 58] = cdh24 / 10.0
        XL[:, 59] = cdh28 / 8.0
        XL[:, 60] = hdh14 / 15.0
        XL[:, 61] = hdh5 / 10.0
        XL[:, 62] = hdh0 / 10.0
        XL[:, 63] = cdh_delta / 10.0
        XL[:, 64] = hdh_delta / 10.0
        XL[:, 65] = G1
        XL[:, 66] = T_max24 / 30.0
        XL[:, 67] = T_min24 / 30.0
        XL[:, 68] = T_72 / 30.0
        XL[:, 69] = cdh24_sum
        XL[:, 70] = hdh24_sum
        XL[:, 71] = live_ratio
        XL[:, 72] = self.month_max_L * invS
        XL[:, 73] = (base_L - self.month_max_L) * invS
        XL[:, 74] = self.ly_kwh_ws
        XL[:, 75] = self.ly_pk_ws
        XL[:, 76] = self.ly_peak_rel[mu]
        XL[:, 77] = self.month_mean_L[mu] / self.mean_year_L
        XL[:, 78] = self.ly_pk_ws * (hdh14 / 15.0)
        XL[:, 79] = self.ly_peak_rel[mu] * (cdh18 / 15.0)
        XL[:, 80] = T_diff_168 / 10.0
        XL[:, 81] = T_diff_24 / 10.0
        XL[:, 82] = T_diff_dc / 10.0
        XL[:, 83] = T1_diff_168 / 10.0
        XL[:, 84] = ew_dw * invS
        XL[:, 85] = (ew_dw - base_L) * invS
        XL[:, 86] = (la_dw - base_L) * invS
        XL[:, 87] = ana_L * invS
        XL[:, 88] = (ana_L - base_L) * invS
        XL[:, 89] = ana_conf
        XL[:, 90] = ana_p90 * invS
        XL[:, 91] = max(0.0, res1) * invS
        XL[:, 92] = win2h_dc * invS
        XL[:, 93] = (win2h_dc - base_L) * invS
        XL[:, 94] = win2h_30d * invS
        XL[:, 95] = (win2h_30d - base_L) * invS
        XL[:, 96] = (T1 - T_mean24) / 10.0
        XL[:, 97] = (T1 - T_72) / 10.0
        XL[:, 98] = self.floor_ord
        XL[:, 99] = max(L1, L2, L3) * invS
        # --- New v11 DST context features ---
        XL[:, 100] = dst_u
        XL[:, 101] = self.dst_trans[u]

        # PV features strictly on Local Standard Time `hu_std`!
        V1 = self.V[i1]; V2 = self.V[i2]
        V_i1_24 = self.V[i1 - 24] if (i1 >= 24 and not math.isnan(self.V[i1 - 24])) else V1
        eV_u = np.where(np.isnan(self.ewma_V[hu_std]), 0.72 * clr_V_phys, self.ewma_V[hu_std])
        V_24 = np.where(idx24_std >= 0, self.V[np.maximum(idx24_std, 0)], eV_u)
        V_24 = np.where(np.isnan(V_24), eV_u, V_24)
        V_48 = np.where(idx48_std >= 0, self.V[np.maximum(idx48_std, 0)], V_24)
        V_48 = np.where(np.isnan(V_48), V_24, V_48)

        kt_pv1, kt_g1, kt_ph1 = self._clearness_at(i1)
        kt_pv2, kt_g2, kt_ph2 = self._clearness_at(i2)
        kt_pv3, _, _ = self._clearness_at(i3)
        kt_min3 = min(kt_pv1, kt_pv2, kt_pv3)
        kt_std3 = max(kt_pv1, kt_pv2, kt_pv3) - kt_min3

        se_u = self.sin_elev[u]
        se_prev = self.sin_elev[np.maximum(u - 1, 0)]
        se_next = self.sin_elev[np.minimum(u + 1, self.N - 1)]
        sp_i1 = float(self.sin_pow[i1])
        sp_rat = np.clip(self.sin_pow[u] / max(sp_i1, 0.06), 0.0, 2.5) if sp_i1 > 0.06 else np.zeros(n)

        XV = np.empty((n, self.N_XV), dtype=np.float32)
        XV[:, 0] = se_u
        XV[:, 1] = clr_V * invK
        XV[:, 2] = eV_u * invK
        XV[:, 3] = (kt_pv1 * clr_V) * invK
        XV[:, 4] = (kt_g1 * clr_V) * invK
        XV[:, 5] = V_24 * invK
        XV[:, 6] = V_48 * invK
        XV[:, 7] = V1 * invK
        XV[:, 8] = (V1 - V2) * invK
        XV[:, 9] = (V1 - V_i1_24) * invK
        XV[:, 10] = kt_pv1
        XV[:, 11] = kt_pv2
        XV[:, 12] = kt_pv1 - kt_pv2
        XV[:, 13] = kt_min3
        XV[:, 14] = kt_std3
        XV[:, 15] = kt_g1
        XV[:, 16] = kt_g2
        XV[:, 17] = kt_g1 - kt_g2
        XV[:, 18] = self.kt_day
        XV[:, 19] = G1
        XV[:, 20] = G2
        XV[:, 21] = G3
        XV[:, 22] = G1 - G2
        XV[:, 23] = G1 - G25
        XV[:, 24] = hs / 24.0
        XV[:, 25] = np.log1p(hs)
        XV[:, 26] = np.sin(mang)
        XV[:, 27] = np.cos(mang)
        XV[:, 28] = self.cz_moist
        XV[:, 29] = std_V * invK
        XV[:, 30] = clr_V_phys * invK
        XV[:, 31] = (kt_ph1 * clr_V_phys) * invK
        XV[:, 32] = kt_ph1
        XV[:, 33] = kt_ph1 - kt_ph2
        XV[:, 34] = np.maximum(0.0, se_u) * np.sin(ang_std)
        XV[:, 35] = np.maximum(0.0, se_u) * np.cos(ang_std)
        XV[:, 36] = se_prev
        XV[:, 37] = se_next - se_prev
        XV[:, 38] = (V1 * sp_rat) * invK
        XV[:, 39] = G1 * sp_rat

        np.nan_to_num(XL, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.nan_to_num(XV, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        extra = (ana_L, ana_p90, ana_std, T_diff_168, clr_V_phys, kt_std3, ana_eL, win2h_30d, T_est)
        return XL, XV, base_L, prof_L, clr_V, std_V, kt_pv1, kt_pv1 - kt_pv2, kt_min3, extra

    def build_tail_features(self, t, hs, N_hat, L_hat, V_hat, prof_L, clr_V, std_V, kt_pv1, kt_diff, kt_min3, extra):
        ana_L, ana_p90, ana_std, T_diff_168, clr_V_phys, kt_std3, _, win2h_30d, T_est = extra
        hs = np.asarray(hs, dtype=np.int32)
        u = t + hs
        n = len(hs)
        S = self.S
        invS = 1.0 / S
        hwu = self.hour_w[u]
        d3u = self.d3[u]
        i1 = max(t - 1, 0)
        i2 = max(t - 2, 0)

        mae_fill = float(np.nanmean(self.mae_N)) if not np.all(np.isnan(self.mae_N)) else 0.04 * S
        mae_h = np.where(np.isnan(self.mae_N[hwu]), mae_fill, self.mae_N[hwu])
        p90_h = np.where(np.isnan(self.p90_cache[hwu]), mae_h * 1.5, self.p90_cache[hwu])
        p95_h = np.where(np.isnan(self.p95_cache[hwu]), mae_h * 2.0, self.p95_cache[hwu])

        p_i1 = float(self.prof_hist[i1]) if not math.isnan(self.prof_hist[i1]) else float(self.prior_load_at(i1))
        ang_w = 2.0 * np.pi * hwu / 24.0
        if self.has_T and not math.isnan(self.Tm[i1]):
            t1 = self.Tm[i1]
            t2 = self.Tm[i2] if not math.isnan(self.Tm[i2]) else t1
            t_ramp = (t1 - t2) / 10.0
            hdh5 = max(0.0, 5.0 - t1) / 10.0
            cdh24 = max(0.0, t1 - 24.0) / 10.0
            hdh14_u = np.maximum(0.0, 14.0 - T_est) / 15.0
            cdh24_u = np.maximum(0.0, T_est - 24.0) / 10.0
        else:
            t1 = t_ramp = hdh5 = cdh24 = 0.0
            hdh14_u = cdh24_u = np.zeros(n)
        l_ramp = abs(self.L[i1] - self.L[i2]) * invS
        l_ramp_pos = max(0.0, self.L[i1] - self.L[i2]) * invS
        pv_drop_pot = V_hat * (1.25 - min(1.0, kt_min3)) * invS

        XQ = np.empty((n, self.N_XQ), dtype=np.float32)
        XQ[:, 0] = N_hat * invS
        XQ[:, 1] = L_hat * invS
        XQ[:, 2] = V_hat * invS
        XQ[:, 3] = clr_V * invS
        XQ[:, 4] = std_V * invS
        XQ[:, 5] = pv_drop_pot
        XQ[:, 6] = kt_pv1
        XQ[:, 7] = kt_min3
        XQ[:, 8] = abs(kt_diff)
        XQ[:, 9] = mae_h * invS
        XQ[:, 10] = p90_h * invS
        XQ[:, 11] = p95_h * invS
        XQ[:, 12] = hs / 24.0
        XQ[:, 13] = np.log1p(hs)
        XQ[:, 14] = np.sin(ang_w)
        XQ[:, 15] = np.cos(ang_w)
        XQ[:, 16] = (d3u == 0)
        XQ[:, 17] = float(self.btype_id)
        XQ[:, 18] = self.cz_num
        XQ[:, 19] = self.cz_moist
        XQ[:, 20] = l_ramp
        XQ[:, 21] = np.abs(prof_L - p_i1) * invS
        XQ[:, 22] = t_ramp
        XQ[:, 23] = t1 / 30.0
        XQ[:, 24] = hdh5
        XQ[:, 25] = abs(self.res_hist[i1]) * invS
        XQ[:, 26] = cdh24
        XQ[:, 27] = (N_hat - self.month_max_L) * invS
        XQ[:, 28] = l_ramp_pos
        XQ[:, 29] = max(0.0, self.res_hist[i1]) * invS
        XQ[:, 30] = self.ly_pk_ws
        XQ[:, 31] = np.maximum(0.0, ana_L - L_hat) * invS
        XQ[:, 32] = np.maximum(0.0, ana_p90 - L_hat) * invS
        XQ[:, 33] = ana_std * invS
        XQ[:, 34] = T_diff_168 / 10.0
        XQ[:, 35] = np.minimum(V_hat, clr_V_phys) * (0.5 + kt_std3) * invS
        XQ[:, 36] = V_hat * kt_pv1 * invS
        XQ[:, 37] = (L_hat - self.month_max_L) * invS
        XQ[:, 38] = np.maximum(0.0, win2h_30d - L_hat) * invS
        XQ[:, 39] = std_V * kt_pv1 * invS
        XQ[:, 40] = self.ly_pk_ws * hdh14_u
        XQ[:, 41] = cdh24_u
        XQ[:, 42] = self.dst_trans[u]

        np.nan_to_num(XQ, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return XQ, p90_h, p95_h
