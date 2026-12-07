"""BEAT Challenge Strategy v10 (v7 ML Engine) — Breakthrough A++:
  - BuildingStateV7 (strictly causal: t=0 heating bill ratios, solar-noon phase & persistence,
    ±2h HVAC warm-up/surge envelope, lag-T & cold-front deltas, 7x24 DOW + 3-class profiles,
    fast online Weather+Lprev analog-day kNN & online per-building residual adaptation).
  - Cross-Family Point Ensemble (HistGBR + Feature-Subsampled HistGBR + Quantile-0.55 + Smooth ReLU MLP)
    giving smooth linear extrapolation under unseen climate shifts alongside crisp tabular tree accuracy.
  - Variance-Reduced Direct Quantile Tail Ensemble (q0N85/95/98 + qhN95) aligned with online residual adaptation.
  - Self-contained: stdlib + numpy + scipy only; loads raw NumPy arrays (allow_pickle=False).
"""
from __future__ import annotations

import math
import os
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

try:
    import scipy.optimize._highspy._core as _h
except Exception:
    _h = None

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
_INF = 1e30

_WEIGHTS_CACHE: dict[str, dict] = {}


def _parse_climate_zone(cz) -> tuple[float, float]:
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


def _solar_sin_elev_vec(lat_deg, doy_arr: np.ndarray, hour_arr: np.ndarray) -> np.ndarray:
    lat = math.radians(37.0 if lat_deg is None else float(lat_deg))
    decl = np.radians(23.44) * np.sin(2.0 * np.pi * (doy_arr - 81.0) / 365.0)
    ha = np.radians(15.0 * (hour_arr - 12.0))
    return np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)


def _month_to_season(month_arr: np.ndarray) -> np.ndarray:
    return (month_arr % 12) // 3


def _prepare_fast_trees(W: dict) -> dict:
    out = dict(W)
    prefixes = sorted({k[:-1] for k in W if k.endswith("F")})
    for p in prefixes:
        F = np.ascontiguousarray(W[p + "F"], dtype=np.int32)
        TH = np.ascontiguousarray(W[p + "TH"], dtype=np.float32)
        VAL = np.ascontiguousarray(W[p + "VAL"], dtype=np.float32)
        T, nin = F.shape
        nleaf = VAL.shape[1]
        depth = int(round(math.log2(nleaf)))
        out[p + "F1"] = F.ravel()
        out[p + "TH1"] = TH.ravel()
        out[p + "VAL1"] = VAL.ravel()
        out[p + "B_in"] = np.arange(T, dtype=np.int32) * nin
        out[p + "B_lf"] = np.arange(T, dtype=np.int32) * nleaf
        out[p + "bp_f"] = float(W[p + "bp"][0])
        out[p + "T"] = T
        out[p + "nin"] = nin
        out[p + "D"] = depth
    return out


def _load_weights() -> dict | None:
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        "/submission/weights.bin",
        os.environ.get("BEAT_WEIGHTS", ""),
        os.path.join(here, "weights.npz"),
        os.path.join(here, "weights.bin"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            if path in _WEIGHTS_CACHE:
                return _WEIGHTS_CACHE[path]
            try:
                with np.load(path, allow_pickle=False) as z:
                    raw = {k: z[k] for k in z.files}
                prep = _prepare_fast_trees(raw)
                _WEIGHTS_CACHE[path] = prep
                return prep
            except Exception:
                continue
    return None


def _fast_predict1(W: dict, prefix: str, X: np.ndarray) -> np.ndarray:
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


def _fast_mlp_predict(W: dict, prefix: str, X: np.ndarray) -> np.ndarray:
    h = np.clip((X - W[prefix + "MU"]) * W[prefix + "INVSD"], -8.0, 8.0)
    nl = int(W[prefix + "NL"][0])
    for i in range(nl - 1):
        h = np.maximum(0.0, h @ W[f"{prefix}W{i}"] + W[f"{prefix}B{i}"])
    out = h @ W[f"{prefix}W{nl - 1}"] + W[f"{prefix}B{nl - 1}"]
    return out.ravel().astype(np.float64)


def _fast_predict(W: dict, prefix: str, X: np.ndarray) -> np.ndarray:
    r = _fast_predict1(W, prefix, X)
    base = prefix[:-1]
    pB = base + "B_"
    pQ = base + "Q_"
    pM = base + "M_"
    wb = float(W[base + "wb"][0]) if (pB + "T") in W else 0.0
    wq = float(W[base + "wq"][0]) if (pQ + "T") in W else 0.0
    wm = float(W[base + "wm"][0]) if (pM + "NL") in W else 0.0
    if wb > 0.0 or wq > 0.0 or wm > 0.0:
        wa = max(0.0, 1.0 - wb - wq - wm)
        out = wa * r
        if wb > 0.0:
            out = out + wb * _fast_predict1(W, pB, X)
        if wq > 0.0:
            out = out + wq * _fast_predict1(W, pQ, X)
        if wm > 0.0:
            out = out + wm * _fast_mlp_predict(W, pM, X)
        return out
    return r


def _waterfill_floor(vals: np.ndarray, E_avail: float, P_max: float) -> float:
    if len(vals) == 0:
        return 0.0
    v = np.sort(vals)[::-1]
    if v[0] <= 0.0:
        return 0.0
    lb_p = float(v[0] - P_max)
    rem = E_avail
    z = float(v[0])
    for m in range(1, len(v) + 1):
        nxt = float(v[m]) if m < len(v) else 0.0
        need = m * (z - nxt)
        if need <= rem:
            rem -= need
            z = nxt
        else:
            z -= rem / m
            break
    return max(0.0, lb_p, z)


class _BuildingStateV7:
    """Strictly causal O(1)-buffered state matching BuildingStateV7 in features_v7.py."""

    N_XL = 100
    N_XV = 40
    N_XQ = 42

    def __init__(self, config, prior_shapes: np.ndarray):
        self.cfg = config
        self.N = N = int(config.horizon_slots)
        self.prior_shapes = prior_shapes

        self.btype_id = BTYPE_TO_ID.get(getattr(config, "building_type", None), 11)
        self.floor_ord = FLOOR_AREA_TO_ID.get(getattr(config, "floor_area_class", None), 2.5)
        self.cz_num, self.cz_moist = _parse_climate_zone(getattr(config, "climate_zone", None))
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
        self.ah_d3 = np.zeros((24, max_days), dtype=np.int8)
        self.ah_d4 = np.zeros((24, max_days), dtype=np.int8)
        self.ah_T = np.zeros((24, max_days), dtype=np.float32)
        self.ah_T24 = np.zeros((24, max_days), dtype=np.float32)
        self.ah_n = np.zeros(24, dtype=np.int32)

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
        self.hour = self.dow = self.dcls = self.d3 = self.d4 = self.month = self.doy = self.season = None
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
        day_in_m = int(obs_day) - 1
        cur_m = int(self.month[0])
        for i in range(N):
            if i > 0:
                if self.month[i] != cur_m:
                    cur_m = int(self.month[i])
                    day_in_m = 0
                elif self.hour[i] == 0 and self.hour[i - 1] != 0:
                    day_in_m += 1
            doy[i] = _MONTH_DOY[cur_m] + day_in_m + 1
        self.doy = doy
        self.season = _month_to_season(self.month)
        self.sin_elev = _solar_sin_elev_vec(self.lat, self.doy, self.hour)
        self.sin_pow = np.power(np.maximum(0.0, self.sin_elev), 1.15)
        self.clr_V_prior = 0.78 * self.pv_kwp * self.sin_pow
        self.cal_ready = True

    def prior_load_at(self, u):
        return self.prior_shapes[self.btype_id, self.season[u], self.dcls[u], self.hour[u]] * self.month_mean_L[self.month[u]]

    def blended_profile_at(self, u):
        dc = self.dcls[u]
        h = self.hour[u]
        prior = self.prior_load_at(u)
        nobs = self.n_obs_L[dc, h]
        ef = self.ewma_fast_L[dc, h]
        es = self.ewma_slow_L[dc, h]
        w_obs = nobs / (nobs + 2.0)
        ef_c = np.where(np.isnan(ef), prior, ef)
        es_c = np.where(np.isnan(es), prior, es)
        prof = (1.0 - w_obs) * prior + w_obs * (0.65 * ef_c + 0.35 * es_c)
        return prof, ef_c, es_c, prior

    def _ridge_phi(self, j: int, prof_j: float, prof_jm1: float) -> np.ndarray:
        S = self.S
        jm1 = max(j - 1, 0)
        jm24 = max(j - 24, 0)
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
        h = int(self.hour[j])
        p_j, _, _, _ = self.blended_profile_at(j)
        p_j = float(p_j)
        self.prof_hist[j] = p_j
        self.res_hist[j] = load_prev - p_j

        if j >= 1:
            ih = int(self.ah_n[h])
            if ih < self.ah_t.shape[1]:
                self.ah_t[h, ih] = np.float32(j)
                self.ah_L[h, ih] = np.float32(load_prev)
                self.ah_eL[h, ih] = np.float32((load_prev - self.fc0_L_glob[j]) if not math.isnan(self.fc0_L_glob[j]) else 0.0)
                self.ah_Lp[h, ih] = np.float32(self.L[j - 1] / self.S)
                self.ah_d3[h, ih] = int(self.d3[j])
                self.ah_d4[h, ih] = int(self.d4[j])
                if self.has_T and not math.isnan(self.Tm[j - 1]):
                    t_jm1 = self.Tm[j - 1]
                    t24_jm1 = self.T_sum24 / max(self.T_cnt24, 1)
                else:
                    t_jm1 = t24_jm1 = 0.0
                self.ah_T[h, ih] = np.float32(t_jm1)
                self.ah_T24[h, ih] = np.float32(t24_jm1)
                self.ah_n[h] = ih + 1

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

        self.last_dc_L[dc, h] = load_prev
        if math.isnan(self.max_dc_30d[dc, h]):
            self.max_dc_30d[dc, h] = load_prev
        else:
            dec = 0.96 if dc == 0 else 0.93
            self.max_dc_30d[dc, h] = max(dec * self.max_dc_30d[dc, h], load_prev)

        if self.has_T and not math.isnan(self.Tm[j]):
            self.last_dc_T[dc, h] = self.Tm[j]
        if math.isnan(self.ewma_fast_L[dc, h]):
            self.ewma_fast_L[dc, h] = load_prev
            self.ewma_slow_L[dc, h] = load_prev
        else:
            self.ewma_fast_L[dc, h] = 0.72 * self.ewma_fast_L[dc, h] + 0.28 * load_prev
            self.ewma_slow_L[dc, h] = 0.92 * self.ewma_slow_L[dc, h] + 0.08 * load_prev
        self.n_obs_L[dc, h] += 1.0

        self.last_dow_L[dw, h] = load_prev
        if math.isnan(self.ewma_dow_L[dw, h]):
            self.ewma_dow_L[dw, h] = load_prev
        else:
            self.ewma_dow_L[dw, h] = 0.72 * self.ewma_dow_L[dw, h] + 0.28 * load_prev

        if math.isnan(self.ewma_V[h]):
            self.ewma_V[h] = pv_prev
        else:
            self.ewma_V[h] = 0.75 * self.ewma_V[h] + 0.25 * pv_prev
        p = int(self.ring_V_ptr[h])
        self.ring_V[h, p] = pv_prev
        self.ring_V_ptr[h] = (p + 1) % 14

        if self.pv_kwp > 0 and self.sin_pow[j] > 0.06:
            eff_now = min(1.35, max(0.0, pv_prev / (self.pv_kwp * self.sin_pow[j])))
            ep = int(self.eff_V_ptr[h])
            self.eff_V_ring[h, ep] = eff_now
            self.eff_V_ptr[h] = (ep + 1) % 45
            ev = self.eff_V_ring[h]
            ev = ev[~np.isnan(ev)]
            nev = len(ev)
            if nev >= 3:
                w_e = min(1.0, nev / 10.0)
                sv = np.sort(ev)
                self.eff_V_env[h] = w_e * float(sv[int(0.92 * (nev - 1))]) + (1.0 - w_e) * 0.78

        if self.has_T and not math.isnan(self.Tm[j]):
            if math.isnan(self.ewma_T[h]):
                self.ewma_T[h] = self.Tm[j]
            else:
                self.ewma_T[h] = 0.85 * self.ewma_T[h] + 0.15 * self.Tm[j]
        if self.has_G and not math.isnan(self.G[j]):
            pg = int(self.ring_G_ptr[h])
            self.ring_G[h, pg] = self.G[j]
            self.ring_G_ptr[h] = (pg + 1) % 14

        if self.pv_kwp > 0 and self.sin_elev[j] > 0.12:
            clr_j = max(float(self.eff_V_env[h] * self.pv_kwp * self.sin_pow[j]), float(self.clr_V_prior[j]), 0.03 * self.K)
            kt_now = min(1.3, max(0.0, pv_prev / clr_j))
            self.kt_day = 0.65 * self.kt_day + 0.35 * kt_now

        if not math.isnan(self.fc0_net[j]):
            err = (load_prev - pv_prev) - self.fc0_net[j]
            ae = abs(err)
            self.mae_N[h] = ae if math.isnan(self.mae_N[h]) else (0.80 * self.mae_N[h] + 0.20 * ae)
            pe = int(self.err_ptr[h])
            self.err_ring[h, pe] = err
            self.err_ptr[h] = (pe + 1) % 16
            vals = self.err_ring[h]
            vld = vals[~np.isnan(vals)]
            nv = len(vld)
            if nv >= 4:
                sv = np.sort(vld)
                f90 = 0.90 * (nv - 1); i90 = int(f90)
                self.p90_cache[h] = float(sv[i90] + (f90 - i90) * (sv[min(i90 + 1, nv - 1)] - sv[i90]))
                f95 = 0.95 * (nv - 1); i95 = int(f95)
                self.p95_cache[h] = float(sv[i95] + (f95 - i95) * (sv[min(i95 + 1, nv - 1)] - sv[i95]))

    def _query_analog(self, t: int, hs: np.ndarray, u: np.ndarray, T_est: np.ndarray, T_mean24: float, L1_norm: float, fallback_L: np.ndarray):
        n = len(hs)
        ana_mean = fallback_L.copy()
        ana_p90 = fallback_L.copy()
        ana_std = np.zeros(n, dtype=np.float64)
        ana_conf = np.zeros(n, dtype=np.float64)
        ana_eL = np.zeros(n, dtype=np.float64)
        hu = self.hour[u]
        nh_arr = self.ah_n[hu]
        max_nh = int(np.max(nh_arr))
        if max_nh < 3:
            return ana_mean, ana_p90, ana_std, ana_conf, ana_eL

        lo = max(0, max_nh - 90)
        cols = np.arange(lo, max_nh, dtype=np.int32)[None, :]
        valid = cols < nh_arr[:, None]
        sd3 = valid & (self.ah_d3[hu, lo:max_nh] == self.d3[u][:, None])
        has_any = np.any(sd3, axis=1) & (nh_arr >= 3)
        if not np.any(has_any):
            return ana_mean, ana_p90, ana_std, ana_conf, ana_eL

        ht = self.ah_t[hu, lo:max_nh]
        d_rec = ((np.float32(t) - ht) * np.float32(1.0 / (24.0 * 75.0))) ** 2
        d_d4 = np.where(self.ah_d4[hu, lo:max_nh] == self.d4[u][:, None], np.float32(0.0), np.float32(0.7))
        if self.has_T:
            dT_abs = np.abs(self.ah_T[hu, lo:max_nh] - T_est.astype(np.float32)[:, None])
            d_T = (dT_abs * np.float32(1.0 / 3.8)) ** 2 + np.float32(0.4) * ((self.ah_T24[hu, lo:max_nh] - np.float32(T_mean24)) * np.float32(0.2)) ** 2
            min_dT = np.min(np.where(sd3, dT_abs, np.float32(1e9)), axis=1).astype(np.float64)
        else:
            d_T = np.float32(0.0)
            min_dT = np.zeros(n, dtype=np.float64)

        sc = -(d_T + d_rec + d_d4)
        if hs[0] == 0:
            sc[0] -= np.float32(0.75) * ((self.ah_Lp[hu[0], lo:max_nh] - np.float32(L1_norm)) * np.float32(1.0 / 0.14)) ** 2

        sc = np.where(sd3, sc, np.float32(-1e9))
        sc -= np.max(sc, axis=1, keepdims=True)
        w = np.where(sd3, np.exp(sc), np.float32(0.0))
        ws = np.sum(w, axis=1, dtype=np.float64)
        ok = has_any & (ws > 1e-9)
        if not np.any(ok):
            return ana_mean, ana_p90, ana_std, ana_conf, ana_eL

        ws_safe = np.where(ok, ws, 1.0).astype(np.float32)
        w_norm = w / ws_safe[:, None]
        ess = 1.0 / np.maximum(np.sum(w_norm * w_norm, axis=1, dtype=np.float64), 1e-9)
        conf = np.where(ok, (ess / (ess + 2.2)) * np.exp(-np.maximum(0.0, min_dT - 2.0) * (1.0 / 6.0)), 0.0)

        hL = self.ah_L[hu, lo:max_nh]
        mu = np.sum(w_norm * hL, axis=1, dtype=np.float64)
        var = np.sum(w_norm * (hL - mu.astype(np.float32)[:, None]) ** 2, axis=1, dtype=np.float64)
        std = np.sqrt(np.maximum(var, 0.0))

        ana_mean = conf * mu + (1.0 - conf) * fallback_L
        ana_std = conf * std
        ana_conf = conf
        ana_eL = conf * np.sum(w_norm * self.ah_eL[hu, lo:max_nh], axis=1, dtype=np.float64)
        ana_p90 = ana_mean + 1.28 * ana_std
        if hs[0] == 0 and ok[0] and ess[0] >= 2.0:
            v0 = valid[0]
            hL0 = hL[0, v0]
            w0 = w_norm[0, v0]
            order = np.argsort(hL0)
            cw = np.cumsum(w0[order], dtype=np.float64)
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
        ok = idx_arr >= 0
        vals = np.where(ok, self.L[np.maximum(idx_arr, 0)], fallback)
        return np.where(np.isnan(vals), fallback, vals)

    def _safe_T(self, idx_arr: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        ok = idx_arr >= 0
        vals = np.where(ok, self.Tm[np.maximum(idx_arr, 0)], fallback)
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

    def _win2h_max(self, table_3x24: np.ndarray, dcu: np.ndarray, hu: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        m = fallback.copy()
        for off in (-2, -1, 0, 1, 2):
            v = table_3x24[dcu, (hu + off) % 24]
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

        k1 = hs // 24 + 1
        idx24 = u - 24 * k1
        idx24m1 = idx24 - 1
        idx48 = u - 24 * (k1 + 1)
        idx168 = u - 168 * (hs // 168 + 1)
        idx168m1 = idx168 - 1

        L_24 = self._safe_L(idx24, prof_L)
        L_24m1 = self._safe_L(idx24m1, L_24)
        L_48 = self._safe_L(idx48, L_24)
        L_168 = self._safe_L(idx168, prof_L)
        L_168m1 = self._safe_L(idx168m1, L_168)

        hu = self.hour[u]
        dcu = self.dcls[u]
        dwu = self.dow[u]
        d3u = self.d3[u]
        hm1 = (hu - 1) % 24
        ldc_raw = self.last_dc_L[dcu, hu]
        ldc_m1_raw = self.last_dc_L[dcu, hm1]
        ldc = np.where(np.isnan(ldc_raw), prof_L, ldc_raw)
        ldc_m1 = np.where(np.isnan(ldc_m1_raw), ldc, ldc_m1_raw)
        ldc_ramp = ldc - ldc_m1
        L_pers_dc = np.maximum(0.0, L1 + ldc_ramp)
        same_dc_24 = np.where(idx24 >= 0, (d3u == self.d3[np.maximum(idx24, 0)]).astype(np.float64), 0.0)

        ew_dw_raw = self.ewma_dow_L[dwu, hu]
        ew_dw = np.where(np.isnan(ew_dw_raw), prof_L, ew_dw_raw)
        la_dw_raw = self.last_dow_L[dwu, hu]
        la_dw = np.where(np.isnan(la_dw_raw), ew_dw, la_dw_raw)

        win2h_dc = self._win2h_max(self.last_dc_L, dcu, hu, ldc)
        win2h_30d = self._win2h_max(self.max_dc_30d, dcu, hu, win2h_dc)

        L_i1_24 = self.L[i1 - 24] if (i1 >= 24 and not math.isnan(self.L[i1 - 24])) else L1
        L_i1_168 = self.L[i1 - 168] if (i1 >= 168 and not math.isnan(self.L[i1 - 168])) else L1
        L_mult = L1 * (prof_L / max(p_i1, 1.0))

        if self.n_ridge >= 48:
            phi0 = self._ridge_phi(t, float(prof_L[0]), p_i1)
            online_adj0 = max(-0.35, min(0.35, float(np.dot(phi0, self.w_ridge))))
        else:
            online_adj0 = 0.0
        online_adj = online_adj0 * np.power(0.75, hs)

        mu = self.month[u]
        ang = 2.0 * np.pi * hu / 24.0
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
            h1 = int(self.hour[i1])
            eT_h1 = self.ewma_T[h1] if not math.isnan(self.ewma_T[h1]) else T1
            eT_u = np.where(np.isnan(self.ewma_T[hu]), T1, self.ewma_T[hu])
            T_est = eT_u + (T1 - eT_h1) * np.power(0.88, np.minimum(hs, 24))
            T_24 = self._safe_T(idx24, T_est)
            T_24m1 = self._safe_T(idx24m1, T_24)
            T_168 = self._safe_T(idx168, T_est)
            ldc_T_raw = self.last_dc_T[dcu, hu]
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
        XL[:, 33] = np.sin(ang)
        XL[:, 34] = np.cos(ang)
        XL[:, 35] = np.sin(2.0 * ang)
        XL[:, 36] = np.cos(2.0 * ang)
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

        V1 = self.V[i1]; V2 = self.V[i2]
        V_i1_24 = self.V[i1 - 24] if (i1 >= 24 and not math.isnan(self.V[i1 - 24])) else V1
        eV_u = np.where(np.isnan(self.ewma_V[hu]), 0.72 * clr_V_phys, self.ewma_V[hu])
        V_24 = np.where(idx24 >= 0, self.V[np.maximum(idx24, 0)], eV_u)
        V_24 = np.where(np.isnan(V_24), eV_u, V_24)
        V_48 = np.where(idx48 >= 0, self.V[np.maximum(idx48, 0)], V_24)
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
        XV[:, 34] = np.maximum(0.0, se_u) * np.sin(ang)
        XV[:, 35] = np.maximum(0.0, se_u) * np.cos(ang)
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
        hu = self.hour[u]
        d3u = self.d3[u]
        i1 = max(t - 1, 0)
        i2 = max(t - 2, 0)

        mae_fill = float(np.nanmean(self.mae_N)) if not np.all(np.isnan(self.mae_N)) else 0.04 * S
        mae_h = np.where(np.isnan(self.mae_N[hu]), mae_fill, self.mae_N[hu])
        p90_h = np.where(np.isnan(self.p90_cache[hu]), mae_h * 1.5, self.p90_cache[hu])
        p95_h = np.where(np.isnan(self.p95_cache[hu]), mae_h * 2.0, self.p95_cache[hu])

        p_i1 = float(self.prof_hist[i1]) if not math.isnan(self.prof_hist[i1]) else float(self.prior_load_at(i1))
        ang = 2.0 * np.pi * hu / 24.0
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
        XQ[:, 14] = np.sin(ang)
        XQ[:, 15] = np.cos(ang)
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

        np.nan_to_num(XQ, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return XQ, p90_h, p95_h


class Strategy:
    """BEAT Challenge Strategy v10: Breakthrough A++ (BuildingStateV7 + Cross-Family Tri-Ensemble + Online Adaptation + Direct Q95/Q98 LP)."""

    def __init__(self, config):
        self.cfg = config
        self.W = _load_weights()
        prior = (
            self.W["prior_shapes"]
            if (self.W is not None and "prior_shapes" in self.W)
            else np.ones((12, 4, 3, 24), dtype=np.float32)
        )
        self.st = _BuildingStateV7(config, prior)

        self.H = 48
        self.w_pers = 0.65
        self.k0 = 1.12
        self.k_near = 1.08
        self.k_far = 0.70
        self.tau_h = 9.0
        self.k_def = 1.45
        self.w_def = 0.04
        self.k_chg0 = 1.30
        self.pv_trust = 0.78
        self.chg_pen = 2.0
        self.ramp_guard_chg = 1.00
        self.fut_floor_frac = 0.65
        self.c_rate_cap = 0.50
        self.hold_w = 0.0005
        self.smooth_w = 0.002
        self.alpha_stby_pv = 0.94
        self.alpha_stby_nopv = 0.98
        self.online_mix = 0.25
        self.pv_skip = 1
        self.hs_thr = 0.7
        self.hs_mult = 2.0
        self.tvl = 0.9
        self.pv_look = 24
        self.pv_eps = 0.0
        self.online_res_w = float(os.environ.get("V10_RES_W", "0.45"))
        self.online_fut_w = float(os.environ.get("V10_FUT_W", "0.25"))

        hs = np.arange(self.H, dtype=np.float64)
        self._kvec = self.k_far + (self.k_near - self.k_far) * np.exp(-np.maximum(0.0, hs - 1.0) / self.tau_h)

        self.N = N = int(config.horizon_slots)
        self.dt = float(config.slot_length_h)
        self.ec = float(config.charge_efficiency)
        self.ed = float(config.discharge_efficiency)
        self.smin = float(config.soc_min_frac * config.capacity_kwh)
        self.smax = float(config.soc_max_frac * config.capacity_kwh)
        self.P = float(config.power_max_kw)
        self.E_full = max(0.0, (self.smax - self.smin) * self.ed)
        self.price = np.asarray(config.price_schedule, dtype=np.float64)
        self.pv_kwp = self.st.pv_kwp
        self.S_scale = max(self.st.S, self.P, 100.0)

        tar = getattr(config, "retail_tariff", None)
        bm = getattr(config, "billing_month_schedule", ())
        dps = getattr(config, "demand_period_schedule", ())
        rates: list[float] = []
        key2id: dict[tuple[int, int], int] = {}
        self.slot_comps: list[list[int]] = [[] for _ in range(N)]
        if tar is not None and bm and len(bm) == N:
            for ti in range(N):
                m = int(bm[ti])
                fr = float(tar.flat_demand_rates[m % 12]) if tar.flat_demand_rates else 0.0
                if fr > 0.0:
                    k = (m, -1)
                    if k not in key2id:
                        key2id[k] = len(rates)
                        rates.append(fr)
                    self.slot_comps[ti].append(key2id[k])
                if dps and len(dps) == N:
                    dp = int(dps[ti])
                    if 0 <= dp < len(tar.demand_rates) and tar.demand_rates[dp] > 0.0:
                        k = (m, dp)
                        if k not in key2id:
                            key2id[k] = len(rates)
                            rates.append(float(tar.demand_rates[dp]))
                        self.slot_comps[ti].append(key2id[k])
        else:
            dr = float(getattr(config, "demand_charge_rate", 0.0) or 0.0)
            if dr > 0.0:
                slots_per_m = max(1, int(round(730.0 / max(self.dt, 1e-3))))
                for ti in range(N):
                    m = ti // slots_per_m
                    k = (m, -1)
                    if k not in key2id:
                        key2id[k] = len(rates)
                        rates.append(dr)
                    self.slot_comps[ti].append(key2id[k])

        self.rates = np.asarray(rates, dtype=np.float64)
        self.has_demand = len(rates) > 0
        self.sofar = np.zeros(len(rates), dtype=np.float64)

        self._highs = None
        if _h is not None:
            try:
                self._highs = _h._Highs()
                self._highs.setOptionValue("output_flag", False)
                self._highs.setOptionValue("presolve", "off")
                self._highs.setOptionValue("threads", 1)
            except Exception:
                self._highs = None

        self._med_t = -999
        self._med_N = None
        self._med_u95 = None

    def _pred_load_fut(self, W: dict, hs_sub: np.ndarray, XL_sub: np.ndarray, base_sub: np.ndarray, S: float) -> np.ndarray:
        out = np.empty(len(hs_sub), dtype=np.float64)
        m1 = hs_sub <= 3
        m2 = (hs_sub >= 4) & (hs_sub <= 12)
        m3 = hs_sub >= 13
        if np.any(m1):
            out[m1] = _fast_predict(W, "h1L_", XL_sub[m1]) * S + base_sub[m1]
        if np.any(m2):
            out[m2] = _fast_predict(W, "h2L_", XL_sub[m2]) * S + base_sub[m2]
        if np.any(m3):
            out[m3] = _fast_predict(W, "h3L_", XL_sub[m3]) * S + base_sub[m3]
        return np.maximum(0.0, out)

    def _pred_pv_fut(self, W: dict, hs_sub: np.ndarray, XV_sub: np.ndarray, elev_sub: np.ndarray, K: float) -> np.ndarray:
        out = np.zeros(len(hs_sub), dtype=np.float64)
        md1 = (elev_sub > -0.08) & (hs_sub <= 4)
        md2 = (elev_sub > -0.08) & (hs_sub >= 5)
        if np.any(md1):
            out[md1] = np.maximum(0.0, _fast_predict(W, "h1V_", XV_sub[md1]) * K)
        if np.any(md2):
            out[md2] = np.maximum(0.0, _fast_predict(W, "h2V_", XV_sub[md2]) * K)
        return out

    def _forecast(self, t: int, M: int, obs):
        st = self.st
        W = self.W
        S, K = st.S, st.K

        if W is None or ("h3L_F1" not in W):
            hs = np.arange(M, dtype=np.int32)
            _, _, base_L, _, clr_V, _, kt1, _, _, _ = st.build_features(t, hs)
            Vh = np.where(st.sin_elev[t + hs] > -0.08, kt1 * clr_V, 0.0) if st.pv_kwp > 0 else np.zeros(M)
            Nh = np.maximum(0.0, base_L) - np.maximum(0.0, Vh)
            u0 = 0.06 * S
            return Nh, float(max(0.0, base_L[0])), float(max(0.0, Vh[0])), np.full(M, 0.08 * S), u0, 1.35 * u0

        need_med = (self._med_N is None) or (t - self._med_t >= 4) or (t + M > self._med_t + len(self._med_N))
        if need_med:
            Hc = min(M + 4, self.N - t)
            hs = np.arange(Hc, dtype=np.int32)
            XL, XV, base_L, prof_L, clr_V, std_V, kt1, ktd, ktm3, ex = st.build_features(t, hs)
            Lh = np.empty(Hc, dtype=np.float64)
            l0_p = float(_fast_predict(W, "n0Lp_", XL[:1])[0]) * S + float(base_L[0])
            l0_s = float(_fast_predict(W, "n0Ls_", XL[:1])[0]) * S + float(prof_L[0])
            l0_raw = max(0.0, self.w_pers * l0_p + (1.0 - self.w_pers) * l0_s)
            st.fc0_L_glob[t] = l0_raw
            ana_eL = ex[6]
            Lh[0] = max(0.0, l0_raw + self.online_res_w * float(ana_eL[0]))
            if Hc > 1:
                Lh[1:] = self._pred_load_fut(W, hs[1:], XL[1:], base_L[1:], S)
                if self.online_fut_w > 0.0:
                    Lh[1:] = np.maximum(0.0, Lh[1:] + self.online_fut_w * ana_eL[1:])
            Vh = np.zeros(Hc, dtype=np.float64)
            if st.pv_kwp > 0:
                elev = st.sin_elev[t + hs]
                if elev[0] > -0.08:
                    Vh[0] = max(0.0, float(_fast_predict(W, "n0V_", XV[:1])[0]) * K)
                if Hc > 1:
                    Vh[1:] = self._pred_pv_fut(W, hs[1:], XV[1:], elev[1:], K)
            Nh = Lh - Vh
            XQ, _, p95_h = st.build_tail_features(t, hs, Nh, Lh, Vh, prof_L, clr_V, std_V, kt1, ktd, ktm3, ex)
            u85_0 = max(0.0, float(_fast_predict(W, "q0N85_", XQ[:1])[0]) * S)
            u95_0 = max(0.0, float(_fast_predict(W, "q0N95_", XQ[:1])[0]) * S)
            u98_0 = max(0.0, float(_fast_predict(W, "q0N98_", XQ[:1])[0]) * S)
            u95 = np.zeros(Hc, dtype=np.float64)
            u95[0] = u95_0
            if Hc > 1:
                u95[1:] = np.maximum(0.0, _fast_predict(W, "qhN95_", XQ[1:]) * S)
            self._med_t = t
            self._med_N = Nh
            self._med_u95 = u95
            Nh_use = Nh[:M].copy()
            u95_use = u95[:M].copy()
            L0_cur, V0_cur = float(Lh[0]), float(Vh[0])
            p95_0 = float(p95_h[0])
        else:
            shift = t - self._med_t
            ns = min(4, M)
            hs = np.arange(ns, dtype=np.int32)
            XL, XV, base_L, prof_L, clr_V, std_V, kt1, ktd, ktm3, ex = st.build_features(t, hs)
            Nh_use = np.empty(M, dtype=np.float64)
            u95_use = np.empty(M, dtype=np.float64)
            if M > ns:
                Nh_use[ns:M] = self._med_N[shift + ns : shift + M]
                u95_use[ns:M] = self._med_u95[shift + ns : shift + M]
            Lh = np.empty(ns, dtype=np.float64)
            l0_p = float(_fast_predict(W, "n0Lp_", XL[:1])[0]) * S + float(base_L[0])
            l0_s = float(_fast_predict(W, "n0Ls_", XL[:1])[0]) * S + float(prof_L[0])
            l0_raw = max(0.0, self.w_pers * l0_p + (1.0 - self.w_pers) * l0_s)
            st.fc0_L_glob[t] = l0_raw
            ana_eL = ex[6]
            Lh[0] = max(0.0, l0_raw + self.online_res_w * float(ana_eL[0]))
            if ns > 1:
                Lh[1:] = self._pred_load_fut(W, hs[1:], XL[1:], base_L[1:], S)
                if self.online_fut_w > 0.0:
                    Lh[1:] = np.maximum(0.0, Lh[1:] + self.online_fut_w * ana_eL[1:])
            Vh = np.zeros(ns, dtype=np.float64)
            if st.pv_kwp > 0:
                elev = st.sin_elev[t + hs]
                if elev[0] > -0.08:
                    Vh[0] = max(0.0, float(_fast_predict(W, "n0V_", XV[:1])[0]) * K)
                if ns > 1:
                    Vh[1:] = self._pred_pv_fut(W, hs[1:], XV[1:], elev[1:], K)
            Nh_use[:ns] = Lh - Vh
            XQ, _, p95_h = st.build_tail_features(t, hs, Nh_use[:ns], Lh, Vh, prof_L, clr_V, std_V, kt1, ktd, ktm3, ex)
            u85_0 = max(0.0, float(_fast_predict(W, "q0N85_", XQ[:1])[0]) * S)
            u95_0 = max(0.0, float(_fast_predict(W, "q0N95_", XQ[:1])[0]) * S)
            u98_0 = max(0.0, float(_fast_predict(W, "q0N98_", XQ[:1])[0]) * S)
            u95_use[0] = u95_0
            if ns > 1:
                u95_use[1:ns] = np.maximum(0.0, _fast_predict(W, "qhN95_", XQ[1:]) * S)
            L0_cur, V0_cur = float(Lh[0]), float(Vh[0])
            p95_0 = float(p95_h[0])

        st.fc0_net[t] = Nh_use[0]
        u0_ml = max(u95_0, u85_0 * 1.15)
        u0_on = max(0.0, p95_0)
        u0 = (1.0 - self.online_mix) * u0_ml + self.online_mix * max(u0_ml, u0_on)
        u0_hi = max(u98_0, 1.25 * u0)

        if not math.isnan(obs.load_kw) and not math.isnan(obs.pv_kw):
            L0_cur = float(obs.load_kw)
            V0_cur = float(obs.pv_kw)
            Nh_use[0] = L0_cur - V0_cur
            u0 = 0.0
            u0_hi = 0.0

        return Nh_use, L0_cur, V0_cur, u95_use, u0, u0_hi

    def _solve_lp(self, cost, lb, ub, A_csc, row_lo, row_hi, M: int) -> float:
        if self._highs is not None:
            lp = _h.HighsLp()
            lp.num_col_ = len(cost)
            lp.num_row_ = len(row_lo)
            lp.col_cost_ = cost
            lp.col_lower_ = lb
            lp.col_upper_ = ub
            lp.row_lower_ = row_lo
            lp.row_upper_ = row_hi
            lp.a_matrix_.format_ = _h.MatrixFormat.kColwise
            lp.a_matrix_.start_ = A_csc.indptr
            lp.a_matrix_.index_ = A_csc.indices
            lp.a_matrix_.value_ = A_csc.data
            self._highs.passModel(lp)
            self._highs.run()
            if self._highs.getModelStatus() == _h.HighsModelStatus.kOptimal:
                x = np.asarray(self._highs.getSolution().col_value, dtype=np.float64)
                return float(x[0] - x[M])
            return 0.0

        eq_mask = row_lo == row_hi
        ge_mask = ~eq_mask
        A_csr = A_csc.tocsr()
        A_eq = A_csr[eq_mask] if np.any(eq_mask) else None
        b_eq = row_lo[eq_mask] if np.any(eq_mask) else None
        A_ub = -A_csr[ge_mask] if np.any(ge_mask) else None
        b_ub = -row_lo[ge_mask] if np.any(ge_mask) else None
        bounds = [(float(lb[i]), None if ub[i] >= _INF * 0.5 else float(ub[i])) for i in range(len(cost))]
        res = linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if res.success and res.x is not None:
            return float(res.x[0] - res.x[M])
        return 0.0

    def act(self, obs) -> float:
        t = int(obs.slot_index)
        if not self.st.cal_ready:
            self.st.init_calendar(obs.hour, obs.day_of_week, obs.month, obs.day)

        t_prev = obs.temp_history_c[-1] if obs.temp_history_c else None
        g_prev = obs.ghi_history_wm2[-1] if obs.ghi_history_wm2 else None
        self.st.record_slot(t, float(obs.load_history_kw[-1]), float(obs.pv_history_kw[-1]), t_prev, g_prev)

        if t >= 1:
            g = float(obs.grid_import_history_kw[-1])
            for k in self.slot_comps[t - 1]:
                if g > self.sofar[k]:
                    self.sofar[k] = g

        M = min(self.H, self.N - t)
        f_nom, L0, V0, u_fut, u0, u0_hi = self._forecast(t, M, obs)
        pr_m = self.price[t : t + M]
        dt = self.dt

        pv_room = self.pv_skip and M > 1 and bool(np.any(f_nom[1 : min(M, self.pv_look)] < -self.pv_eps * self.S_scale))
        if self.has_demand and f_nom[0] > 0.0 and not pv_room:
            alpha = self.alpha_stby_pv if self.pv_kwp > 0 else self.alpha_stby_nopv
            s_tgt_chk = self.smin + alpha * (self.smax - self.smin)
            soc_cur = float(obs.soc_kwh)
            if soc_cur >= s_tgt_chk - 1e-2:
                p_min = float(np.min(pr_m))
                p_max = float(np.max(pr_m))
                if p_max * self.ec * self.ed <= p_min + 1e-9:
                    pk_chk = f_nom[0] + max(self.k_def * u0_hi, self.k0 * u0)
                    sc0 = self.slot_comps[t]
                    if sc0 and all(pk_chk < self.sofar[k] for k in sc0):
                        if soc_cur >= self.smax - 1e-2:
                            return 0.0
                        min_sf = min(self.sofar[k] for k in sc0)
                        if M <= 1 or float(np.max(f_nom[1:] + self._kvec[1:M] * u_fut[1:])) < min_sf:
                            return 0.0

        comps: dict[int, list[int]] = {}
        for i in range(M):
            for k in self.slot_comps[t + i]:
                comps.setdefault(k, []).append(i)
        ks = list(comps)
        K = len(ks)
        cidx = [np.asarray(comps[k], dtype=np.int32) for k in ks]
        cr = self.rates[ks] if K else np.zeros(0)
        cs = self.sofar[ks] if K else np.zeros(0)
        a0 = [j for j in range(K) if 0 in comps[ks[j]]]
        n_a0 = len(a0)
        has_c0_gate = (n_a0 > 0) and (u0 > 0.0 or self.pv_trust < 1.0 or self.ramp_guard_chg > 0.0)
        def_marg = self.k_def * u0_hi
        use_def = (n_a0 > 0) and (u0 > 0.0) and (self.w_def > 1e-6) and (def_marg > self.k0 * u0)

        c_over_idx = 5 * M
        z_start = 5 * M + (1 if has_c0_gate else 0)
        e_start = z_start + K
        nv = e_start + (n_a0 if use_def else 0)

        cost = np.zeros(nv, dtype=np.float64)
        ps = max(float(np.mean(pr_m)), 0.05)
        cost[:M] = self.smooth_w * ps * np.maximum(0.0, f_nom) / self.S_scale * dt
        cost[2 * M : 3 * M] = pr_m * dt

        if self.has_demand:
            alpha = self.alpha_stby_pv if self.pv_kwp > 0 else self.alpha_stby_nopv
            s_tgt = self.smin + alpha * (self.smax - self.smin)
            hold = self.hold_w * ps
            cost[3 * M : 4 * M] = -hold * dt
            tot_dt_prev = (M - 1) * dt
            cost[4 * M - 1] -= (self.tvl if pv_room else 1.0) * float(np.min(pr_m)) / self.ec - hold * tot_dt_prev + 0.001 * ps
            cost[5 * M - 1] -= float(np.mean(pr_m)) * self.ed
        else:
            s_tgt = self.smin
            cost[5 * M - 1] -= float(np.mean(pr_m)) * self.ed

        if has_c0_gate:
            cost[c_over_idx] = self.chg_pen * float(sum(cr[j] for j in a0))
        if K:
            cost[z_start : z_start + K] = cr
        if use_def:
            for idx_a, j in enumerate(a0):
                cost[e_start + idx_a] = self.w_def * cr[j]

        marg_d = np.empty(M, dtype=np.float64)
        marg_d[0] = self.k0 * u0
        if M > 1:
            marg_d[1:] = self._kvec[1:M] * u_fut[1:]

        lb = np.zeros(nv, dtype=np.float64)
        ub = np.full(nv, _INF, dtype=np.float64)
        ub[:M] = self.P
        ub[M : 2 * M] = self.P
        ub[3 * M : 4 * M] = max(0.0, s_tgt - self.smin)
        ub[4 * M : 5 * M] = max(0.0, self.smax - s_tgt)

        safe_c0 = self.P
        if has_c0_gate:
            if u0 <= 0.0:
                N_chg0 = f_nom[0]
            else:
                kc = self.k_chg0
                if self.hs_thr < 1.0 and (float(obs.soc_kwh) - self.smin) > self.hs_thr * (self.smax - self.smin):
                    kc = self.k_chg0 * self.hs_mult
                N_chg0 = max(f_nom[0] + kc * u0, L0 + 0.85 * u0 - self.pv_trust * V0)
                if self.ramp_guard_chg > 0.0 and obs.load_history_kw:
                    lh = obs.load_history_kw
                    hl = max(lh[0], lh[min(1, len(lh) - 1)], lh[-1])
                    N_chg0 = max(N_chg0, self.ramp_guard_chg * hl - self.pv_trust * V0)
            for j in a0:
                fut_i = cidx[j][(cidx[j] >= 1) & (cidx[j] < 24)]
                fl = self.fut_floor_frac * _waterfill_floor(f_nom[fut_i], self.E_full, self.P) if len(fut_i) else 0.0
                z_cap = max(float(cs[j]), fl)
                safe_c0 = min(safe_c0, max(0.0, z_cap - N_chg0))
            if self.c_rate_cap < 1.0 and u0 > 0.0:
                free_pv0 = max(0.0, -(f_nom[0] + 0.3 * u0))
                safe_c0 = min(safe_c0, max(free_pv0, self.c_rate_cap * (self.smax - self.smin)))
            ub[c_over_idx] = self.P
        if K:
            lb[z_start : z_start + K] = cs

        I = np.arange(M, dtype=np.int32)
        rl, cl, vl, lol, hil = [], [], [], [], []
        ro = 0
        rl.append(np.concatenate([I, I, I]))
        cl.append(np.concatenate([2 * M + I, I, M + I]))
        vl.append(np.concatenate([np.ones(M), -np.ones(M), np.ones(M)]))
        lol.append(f_nom)
        hil.append(np.full(M, _INF))
        ro += M

        rs = ro + I
        rl.append(np.concatenate([rs, rs, rs, rs, rs[1:], rs[1:]]))
        cl.append(np.concatenate([3 * M + I, 4 * M + I, I, M + I, 3 * M + I[:-1], 4 * M + I[:-1]]))
        vl.append(
            np.concatenate([
                np.ones(M), np.ones(M),
                np.full(M, -self.ec * dt), np.full(M, dt / self.ed),
                np.full(M - 1, -1.0), np.full(M - 1, -1.0),
            ])
        )
        los = np.zeros(M)
        los[0] = max(0.0, float(obs.soc_kwh) - self.smin)
        lol.append(los)
        hil.append(los.copy())
        ro += M

        if has_c0_gate:
            rl.append(np.array([ro, ro], dtype=np.int32))
            cl.append(np.array([c_over_idx, 0], dtype=np.int32))
            vl.append(np.array([1.0, -1.0]))
            lol.append(np.array([-safe_c0]))
            hil.append(np.array([_INF]))
            ro += 1

        if K:
            mem = np.concatenate(cidx)
            kk = np.repeat(np.arange(K, dtype=np.int32), [len(x) for x in cidx])
            nM = len(mem)
            r1 = ro + np.arange(nM, dtype=np.int32)
            rl.append(np.concatenate([r1, r1, r1]))
            cl.append(np.concatenate([z_start + kk, mem, M + mem]))
            vl.append(np.concatenate([np.ones(nM), -np.ones(nM), np.ones(nM)]))
            lol.append(f_nom[mem] + marg_d[mem])
            hil.append(np.full(nM, _INF))
            ro += nM

        if use_def:
            def_rhs = f_nom[0] + def_marg
            a0_arr = np.asarray(a0, dtype=np.int32)
            rdef = ro + np.arange(n_a0, dtype=np.int32)
            rl.append(np.concatenate([rdef, rdef, rdef, rdef]))
            cl.append(
                np.concatenate([
                    z_start + a0_arr,
                    e_start + np.arange(n_a0, dtype=np.int32),
                    np.zeros(n_a0, dtype=np.int32),
                    np.full(n_a0, M, dtype=np.int32),
                ])
            )
            vl.append(np.concatenate([np.ones(n_a0), np.ones(n_a0), -np.ones(n_a0), np.ones(n_a0)]))
            lol.append(np.full(n_a0, def_rhs))
            hil.append(np.full(n_a0, _INF))
            ro += n_a0

        A = sp.csc_array((np.concatenate(vl), (np.concatenate(rl), np.concatenate(cl))), shape=(ro, nv))
        p_req = self._solve_lp(cost, lb, ub, A, np.concatenate(lol), np.concatenate(hil), M)
        if not math.isfinite(p_req):
            return 0.0
        return float(max(-self.P, min(self.P, p_req)))
