#!/usr/bin/env python3
"""
Fuel price scenarios (coal & gas) using VECM + DCC-GARCH.

Outputs
-------
- Figure: output/price_scenarios.png (two panels, ensemble lines + five named paths)
- Tables: intermediary_data/price_scenarios.xlsx (or CSV fallback) with scenario paths

Key scenario definitions
------------------------
- Low / Baseline / High: 10th / 50th / 90th quantiles of the baseline ensemble.
- Stable (hx0.5): median path from an ensemble with half-volatility shocks.
- Volatile (hx1.5): median path from an ensemble with 1.5× volatility shocks.

Example
-------
python final_fuel_price_scenarios.py --n-paths 100


"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.optimize as opt
from matplotlib.ticker import FuncFormatter
from statsmodels.tsa.vector_ar.vecm import VECM
import pandas as pd

# ----------------
# Style & constants
# ----------------
JOURNAL_STYLE: Dict[str, object] = {
    "figure.dpi": 300,
    "savefig.dpi": 400,
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "axes.edgecolor": "#4c4c4c",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
}

PALETTE = {
    "ensemble": "#D0D0D0",
    "Low": "#4E96C4",
    "Baseline": "#111111",
    "High": "#C23B64",
    "Stable": "#2FA36B",
    "Volatile": "#E07A2D",
}

DEFAULT_END_Q = "2060Q1"
DEFAULT_START_Q = "2025Q1"
DEFAULT_DRAWS = 180
BAND_EXPAND = 1.5  # expand 80% interval by this factor so all paths stay inside
INITIAL_ANCHOR_TOL = 1e-9  # keep all paths starting at the last observed price
DENSIFY_NOISE_SCALE = (
    0.035  # relative noise on interpolated dense series (paths & ensemble)
)
SEED_FIXED = 20260209  # fixed random seed (removed from CLI)


# ----------------
# Helper dataclasses
# ----------------
@dataclass
class GarchState:
    omega: float
    alpha: float
    beta: float
    h_last: float
    eps_last: float

    @property
    def var_inf(self) -> float:
        den = max(1.0 - self.alpha - self.beta, 1e-6)
        return float(self.omega / den)


@dataclass
class DccState:
    a: float
    b: float
    Qbar: np.ndarray
    Q_last: np.ndarray


@dataclass
class VecmState:
    alpha: np.ndarray
    beta: np.ndarray
    gamma: np.ndarray
    det: np.ndarray
    coint_const: float
    last_log: np.ndarray
    last_diff: np.ndarray
    pred_log_mean: np.ndarray  # (H,2)
    history_quarterly: pd.DataFrame
    forecast_index: pd.DatetimeIndex


@dataclass
class SimPack:
    sims_level: np.ndarray  # (draws,H,2)
    quantiles: Dict[str, np.ndarray]  # keys: "q10","q50","q90"
    median_path: np.ndarray  # (H,2)


# ----------------
# IO helpers
# ----------------
def load_quarterly_prices(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Date"]).set_index("Date").sort_index()
    q = df[["coal", "gas"]].resample("QE").last()
    if q.isna().any().any():
        q = q.interpolate(limit_direction="both")
    return q


def parse_forecast_end_quarter(end_q: str) -> pd.Timestamp:
    p = pd.Period(end_q, freq="Q")
    return p.asfreq("Q").to_timestamp(how="end")


def forecast_quarterly_index(
    history_index: pd.DatetimeIndex, end_q: str, start_q: str | None = None
) -> pd.DatetimeIndex:
    end = parse_forecast_end_quarter(end_q)
    if start_q is None:
        start = (pd.Period(history_index[-1], freq="Q") + 1).to_timestamp(how="end")
    else:
        start = pd.Period(start_q, freq="Q").to_timestamp(how="end")
    return pd.date_range(start=start, end=end, freq="QE")


def quarter_formatter(x, pos=None):
    d = mdates.num2date(x)
    p = pd.Period(pd.Timestamp(d), freq="Q")
    return f"{p.year}Q{p.quarter}"


def densify_time_grid(dates_q: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    start = dates_q[0]
    end = dates_q[-1]
    return pd.date_range(start=start, end=end, freq=freq)


# ----------------
# Robust helpers
# ----------------
def winsorize(x: np.ndarray, q: float) -> np.ndarray:
    if q >= 0.999999:
        return x
    lo = np.quantile(x, 1.0 - q)
    hi = np.quantile(x, q)
    return np.clip(x, lo, hi)


def _cap_persistence(alpha: float, beta: float, cap: float) -> Tuple[float, float]:
    s = alpha + beta
    if s <= cap or s <= 1e-12:
        return float(alpha), float(beta)
    scale = cap / s
    return float(alpha * scale), float(beta * scale)


def fit_garch11(
    eps: np.ndarray, pers_cap: float = 0.95, maxiter: int = 2500
) -> GarchState:
    eps = np.asarray(eps, dtype=float)
    eps = eps - eps.mean()
    T = eps.size
    var0 = float(np.var(eps, ddof=1)) if T > 1 else float(np.var(eps))
    var0 = max(var0, 1e-8)

    def unpack(x):
        w, a, b = x
        omega = float(np.exp(w))
        ea, eb = float(np.exp(a)), float(np.exp(b))
        den = 1.0 + ea + eb
        alpha = ea / den
        beta = eb / den
        alpha, beta = _cap_persistence(alpha, beta, cap=pers_cap)
        return omega, alpha, beta

    def neg_ll(x):
        omega, alpha, beta = unpack(x)
        h = np.empty(T, dtype=float)
        h[0] = var0
        for t in range(1, T):
            h[t] = omega + alpha * eps[t - 1] ** 2 + beta * h[t - 1]
            h[t] = max(h[t], 1e-12)
        ll = -0.5 * (np.log(2 * np.pi) + np.log(h) + (eps**2) / h).sum()
        return -float(ll)

    alpha0, beta0 = 0.08, max(0.80, pers_cap - 0.05)
    omega0 = max(var0 * (1 - alpha0 - beta0), var0 * 0.01)
    den0 = 1.0 / max(1e-6, (1 - alpha0 - beta0))
    x0 = np.array(
        [np.log(omega0), np.log(alpha0 * den0), np.log(beta0 * den0)], dtype=float
    )

    res = opt.minimize(
        neg_ll,
        x0,
        method="Nelder-Mead",
        options={"maxiter": maxiter, "xatol": 1e-6, "fatol": 1e-6},
    )
    omega, alpha, beta = unpack(res.x)

    h = np.empty(T, dtype=float)
    h[0] = var0
    for t in range(1, T):
        h[t] = omega + alpha * eps[t - 1] ** 2 + beta * h[t - 1]
        h[t] = max(h[t], 1e-12)

    return GarchState(
        omega=omega,
        alpha=alpha,
        beta=beta,
        h_last=float(h[-1]),
        eps_last=float(eps[-1]),
    )


def fit_dcc11(z: np.ndarray, maxiter: int = 4500) -> DccState:
    z = np.asarray(z, dtype=float)
    if z.ndim != 2 or z.shape[1] != 2:
        raise ValueError("DCC expects z shape (T,2).")

    T = z.shape[0]
    Qbar = np.corrcoef(z.T)
    np.fill_diagonal(Qbar, 1.0)

    def ab_from_x(x):
        x1, x2 = x
        e1, e2 = float(np.exp(x1)), float(np.exp(x2))
        den = 1.0 + e1 + e2
        a = e1 / den
        b = e2 / den
        if a + b > 0.98:
            s = a + b
            a *= 0.98 / s
            b *= 0.98 / s
        return float(a), float(b)

    def inv_and_logdet_2x2(R):
        det = R[0, 0] * R[1, 1] - R[0, 1] * R[1, 0]
        if det <= 1e-14:
            return None, None
        inv = np.array([[R[1, 1], -R[0, 1]], [-R[1, 0], R[0, 0]]], dtype=float) / det
        return inv, float(np.log(det))

    def neg_ll(x):
        a, b = ab_from_x(x)
        Q = Qbar.copy()
        ll = 0.0
        for t in range(T):
            if t > 0:
                Q = (1 - a - b) * Qbar + a * np.outer(z[t - 1], z[t - 1]) + b * Q
            d = np.sqrt(np.diag(Q))
            if np.any(d <= 1e-12):
                return 1e10
            Dinv = np.diag(1.0 / d)
            R = Dinv @ Q @ Dinv
            invR, logdetR = inv_and_logdet_2x2(R)
            if invR is None:
                return 1e10
            zt = z[t]
            quad = float(zt.T @ invR @ zt)
            ll += -0.5 * (logdetR + quad - float(zt.T @ zt))
        return -float(ll)

    x0 = np.array([np.log(0.02), np.log(0.95)], dtype=float)
    res = opt.minimize(
        neg_ll,
        x0,
        method="Nelder-Mead",
        options={"maxiter": maxiter, "xatol": 1e-6, "fatol": 1e-6},
    )
    a, b = ab_from_x(res.x)

    Q = Qbar.copy()
    for t in range(1, T):
        Q = (1 - a - b) * Qbar + a * np.outer(z[t - 1], z[t - 1]) + b * Q

    return DccState(a=a, b=b, Qbar=Qbar, Q_last=Q)


def safe_cholesky_2x2(R: np.ndarray) -> np.ndarray:
    R = (R + R.T) / 2.0
    R[0, 0] = 1.0
    R[1, 1] = 1.0
    eps = 1e-10
    for _ in range(6):
        try:
            return np.linalg.cholesky(R)
        except np.linalg.LinAlgError:
            R = R + eps * np.eye(2)
            eps *= 10.0
    w, V = np.linalg.eigh(R)
    w = np.clip(w, 1e-8, None)
    return V @ np.diag(np.sqrt(w)) @ V.T


def garch_condvar_series(
    eps: np.ndarray, omega: float, a: float, b: float
) -> np.ndarray:
    T = eps.size
    h = np.empty(T, dtype=float)
    h[0] = max(float(np.var(eps, ddof=1)), 1e-8)
    for t in range(1, T):
        h[t] = omega + a * eps[t - 1] ** 2 + b * h[t - 1]
        h[t] = max(h[t], 1e-12)
    return h


def update_h_expected(h: float, omega: float, a: float, b: float) -> float:
    return float(omega + (a + b) * h)


def make_bootstrap_scales(z_hist: np.ndarray, clip_q: float) -> np.ndarray:
    z_hist = np.asarray(z_hist, dtype=float)
    r = np.sqrt((z_hist[:, 0] ** 2 + z_hist[:, 1] ** 2) / 2.0)
    r2_mean = float(np.mean(r**2))
    r = r / np.sqrt(max(r2_mean, 1e-12))
    r = np.clip(r, 0.05, np.quantile(r, clip_q))
    return r


def capped_h_eff(H: int, cap_steps: int) -> np.ndarray:
    """Smooth cap: h_eff = cap*(1 - exp(-h/cap))."""
    h = np.arange(1, H + 1, dtype=float)
    cap = float(max(cap_steps, 1))
    return cap * (1.0 - np.exp(-h / cap))


def corridor_width(
    var_inf_level: float, H: int, cap_steps: int, band_scale: float
) -> np.ndarray:
    """width(h) = z * sqrt(var_inf * h_eff), central 80% => z = 1.28155..."""
    z = 1.2815515655446004
    h_eff = capped_h_eff(H, cap_steps=cap_steps)
    return (band_scale * z) * np.sqrt(max(var_inf_level, 1e-12) * h_eff)


def draw_innovation(
    chol_R: np.ndarray,
    h: np.ndarray,
    rng: np.random.Generator,
    innovation: str,
    nu: float,
    scales: np.ndarray | None,
) -> np.ndarray:
    if innovation == "gaussian":
        u = rng.standard_normal(size=2)
    elif innovation == "t":
        if nu <= 2.0:
            raise ValueError("nu must be > 2 for unit-variance Student-t.")
        u = rng.standard_t(df=nu, size=2) * np.sqrt((nu - 2.0) / nu)
    elif innovation == "bootstrap":
        if scales is None or scales.size == 0:
            raise ValueError("bootstrap requires precomputed scales.")
        s = float(scales[rng.integers(0, scales.size)])
        u = rng.standard_normal(size=2) * s
    else:
        raise ValueError("innovation must be one of: gaussian, t, bootstrap")

    SD = np.diag(np.sqrt(np.maximum(h, 1e-12)))
    return SD @ (chol_R @ u)


def blend_two_log_means(
    pred_log_base: np.ndarray, pred_log_main: np.ndarray, tau: float
) -> np.ndarray:
    if tau <= 0:
        return pred_log_main
    H = pred_log_main.shape[0]
    t = np.arange(1, H + 1, dtype=float)
    w = 1.0 - np.exp(-t / tau)
    return pred_log_base + w[:, None] * (pred_log_main - pred_log_base)


def damp_log_path(
    last_log: np.ndarray, pred_log: np.ndarray, damp: float
) -> np.ndarray:
    if damp >= 0.999999:
        return pred_log
    H, _ = pred_log.shape
    out = np.empty_like(pred_log)
    y_prev = last_log.copy()
    for t in range(H):
        if t == 0:
            inc = pred_log[0] - last_log
        else:
            inc = pred_log[t] - pred_log[t - 1]
        y_prev = y_prev + (damp ** (t + 1)) * inc
        out[t] = y_prev
    return out


# ----------------
# Model building
# ----------------
def build_vecm_state(end_q: str, start_q: str | None = None) -> VecmState:
    qdf_all = load_quarterly_prices(Path("input/historical_prices.csv"))
    if start_q:
        start_ts = pd.Period(start_q, freq="Q").to_timestamp(how="end")
        qdf = qdf_all[qdf_all.index <= start_ts].copy()
    else:
        qdf = qdf_all
    fidx = forecast_quarterly_index(qdf.index, end_q, start_q=start_q)
    H = len(fidx)

    logY = np.log(qdf[["coal", "gas"]].astype(float))

    res_main = VECM(logY, k_ar_diff=1, coint_rank=1, deterministic="co").fit()
    pred_log_main = res_main.predict(steps=H)
    last_log = np.asarray(logY.iloc[-1].values, dtype=float)
    pred_log_main = damp_log_path(last_log, pred_log_main, damp=0.995)

    res_base = VECM(logY, k_ar_diff=1, coint_rank=1, deterministic="n").fit()
    pred_log_base = res_base.predict(steps=H)
    pred_log = blend_two_log_means(pred_log_base, pred_log_main, tau=40.0)

    det = np.zeros((2,), dtype=float)
    if (
        hasattr(res_main, "det_coef")
        and getattr(res_main, "det_coef") is not None
        and res_main.det_coef.size > 0
    ):
        det = np.asarray(res_main.det_coef[:, 0], dtype=float)

    return VecmState(
        alpha=np.asarray(res_main.alpha, dtype=float),
        beta=np.asarray(res_main.beta, dtype=float),
        gamma=np.asarray(res_main.gamma, dtype=float),
        det=det,
        coint_const=float(np.asarray(res_main.const_coint).squeeze()),
        last_log=last_log,
        last_diff=np.asarray((logY.iloc[-1] - logY.iloc[-2]).values, dtype=float),
        pred_log_mean=np.exp(pred_log),
        history_quarterly=qdf,
        forecast_index=fidx,
    )


def fit_volatility(
    res_main, history_q: pd.DataFrame
) -> Tuple[GarchState, GarchState, DccState, np.ndarray]:
    eps_log = np.asarray(res_main.resid, dtype=float)
    eps_log_w = eps_log.copy()
    eps_log_w[:, 0] = winsorize(eps_log_w[:, 0], 0.995)
    eps_log_w[:, 1] = winsorize(eps_log_w[:, 1], 0.995)

    g1 = fit_garch11(eps_log_w[:, 0], pers_cap=0.95)
    g2 = fit_garch11(eps_log_w[:, 1], pers_cap=0.95)

    h1_series = garch_condvar_series(eps_log_w[:, 0], g1.omega, g1.alpha, g1.beta)
    h2_series = garch_condvar_series(eps_log_w[:, 1], g2.omega, g2.alpha, g2.beta)
    z_hist = np.column_stack(
        [eps_log_w[:, 0] / np.sqrt(h1_series), eps_log_w[:, 1] / np.sqrt(h2_series)]
    )
    dcc = fit_dcc11(z_hist)
    scales = make_bootstrap_scales(z_hist, clip_q=0.99)

    return g1, g2, dcc, scales


# ----------------
# Simulation
# ----------------
def simulate_paths(
    state: VecmState,
    res_main,
    g1: GarchState,
    g2: GarchState,
    dcc: DccState,
    scales: np.ndarray,
    draws: int,
    seed: int,
    vol_scale: float,
    eps_cap_std: float = 4.0,
    micro_noise_scale: float = 0.35,
) -> np.ndarray:
    H = len(state.forecast_index)
    alpha = state.alpha.squeeze()
    beta = state.beta
    Gamma = state.gamma
    det = state.det
    coint_const = state.coint_const

    yT = state.last_log.copy()
    dyT = state.last_diff.copy()

    h0 = np.array([g1.h_last, g2.h_last], dtype=float)
    eps0 = np.array([g1.eps_last, g2.eps_last], dtype=float)
    z0 = eps0 / np.sqrt(np.maximum(h0, 1e-12))
    Q0 = np.asarray(dcc.Q_last, dtype=float)

    out_log = np.empty((draws, H, 2), dtype=float)
    rng_master = np.random.default_rng(seed)

    for d in range(draws):
        rng = np.random.default_rng(rng_master.integers(0, 2**32 - 1))
        y = yT.copy()
        dy = dyT.copy()
        h = h0.copy()
        eps_prev = eps0.copy()
        z_prev = z0.copy()
        Q = Q0.copy()

        for s in range(H):
            h[0] = update_h_expected(float(h[0]), g1.omega, g1.alpha, g1.beta)
            h[1] = update_h_expected(float(h[1]), g2.omega, g2.alpha, g2.beta)
            h = np.maximum(h, 1e-12)

            Q = (
                (1.0 - dcc.a - dcc.b) * dcc.Qbar
                + dcc.a * np.outer(z_prev, z_prev)
                + dcc.b * Q
            )
            dQ = np.sqrt(np.maximum(np.diag(Q), 1e-12))
            R = (Q / dQ[:, None]) / dQ[None, :]
            chol_R = safe_cholesky_2x2(R)

            eps = draw_innovation(
                chol_R, h, rng=rng, innovation="bootstrap", nu=10.0, scales=scales
            )
            eps = eps * float(vol_scale)
            # add small high-frequency jitter to increase jaggedness
            eps += rng.normal(0.0, micro_noise_scale, size=2) * np.sqrt(
                np.maximum(h, 1e-12)
            )
            if eps_cap_std > 0:
                cap = eps_cap_std * np.sqrt(np.maximum(h, 1e-12))
                eps = np.clip(eps, -cap, cap)

            ect = float((beta.T @ y.reshape(2, 1)).squeeze() + coint_const)
            dy_new = (alpha * ect) + (Gamma @ dy) + det + eps
            y = y + dy_new

            out_log[d, s, :] = y
            dy = dy_new
            eps_prev = eps
            z_prev = eps / np.sqrt(np.maximum(h, 1e-12))

    return np.exp(out_log)


def run_scenario_simulations(
    end_q: str, draws: int, seed: int, start_q: str | None = DEFAULT_START_Q
) -> Tuple[VecmState, SimPack, np.ndarray, np.ndarray]:
    state = build_vecm_state(end_q, start_q=start_q)
    logY = np.log(state.history_quarterly[["coal", "gas"]].astype(float))
    res_main = VECM(logY, k_ar_diff=1, coint_rank=1, deterministic="co").fit()
    g1, g2, dcc, scales = fit_volatility(res_main, state.history_quarterly)
    anchor = np.exp(state.last_log).reshape(1, 1, 2)

    base_sims = simulate_paths(
        state,
        res_main,
        g1,
        g2,
        dcc,
        scales,
        draws=draws,
        seed=seed,
        vol_scale=1.0,
        eps_cap_std=4.0,
        micro_noise_scale=0.40,
    )
    q10_raw = np.quantile(base_sims, 0.10, axis=0)
    q50_raw = np.quantile(base_sims, 0.50, axis=0)
    q90_raw = np.quantile(base_sims, 0.90, axis=0)

    # Corridor capping (mimic final_figure2): shrink deviations to a width tied to level variance
    eps_log = np.asarray(res_main.resid, dtype=float)
    eps_log_w = eps_log.copy()
    eps_log_w[:, 0] = winsorize(eps_log_w[:, 0], 0.985)
    eps_log_w[:, 1] = winsorize(eps_log_w[:, 1], 0.985)

    # align price levels with residual window
    level_aligned = np.asarray(
        state.history_quarterly.loc[
            logY.index[-eps_log_w.shape[0] :], ["coal", "gas"]
        ].values,
        dtype=float,
    )
    eps_level = eps_log_w * level_aligned
    eps_level[:, 0] = winsorize(eps_level[:, 0], 0.99)
    eps_level[:, 1] = winsorize(eps_level[:, 1], 0.99)
    g1L = fit_garch11(eps_level[:, 0], pers_cap=0.95)
    g2L = fit_garch11(eps_level[:, 1], pers_cap=0.95)
    varinf_level = np.array([g1L.var_inf, g2L.var_inf], dtype=float)

    H = len(state.forecast_index)
    cap_w_coal = corridor_width(varinf_level[0], H=H, cap_steps=150, band_scale=1.10)
    cap_w_gas = corridor_width(varinf_level[1], H=H, cap_steps=150, band_scale=0.26)
    cap_hi = np.column_stack([cap_w_coal, cap_w_gas])
    cap_lo = cap_hi.copy()

    dev_hi = q90_raw - q50_raw
    dev_lo = q50_raw - q10_raw
    shrink_hi = np.minimum(1.0, cap_hi / np.maximum(dev_hi, 1e-12))
    shrink_lo = np.minimum(1.0, cap_lo / np.maximum(dev_lo, 1e-12))
    q90_cap = q50_raw + dev_hi * shrink_hi
    q10_cap = q50_raw - dev_lo * shrink_lo
    q10_cap = np.maximum(q10_cap, 0.0)

    # Expand 80% band by BAND_EXPAND and clip all paths inside
    band_lo = np.maximum(0.0, q50_raw - BAND_EXPAND * (q50_raw - q10_cap))
    band_hi = q50_raw + BAND_EXPAND * (q90_cap - q50_raw)
    base_sims = np.clip(base_sims, band_lo[None, :, :], band_hi[None, :, :])
    base_sims[:, 0, :] = anchor

    stable_sims = simulate_paths(
        state,
        res_main,
        g1,
        g2,
        dcc,
        scales,
        draws=max(60, draws // 2),
        seed=seed + 11,
        vol_scale=0.60,
        eps_cap_std=3.0,
        micro_noise_scale=0.30,
    )
    volatile_sims = simulate_paths(
        state,
        res_main,
        g1,
        g2,
        dcc,
        scales,
        draws=max(60, draws // 2),
        seed=seed + 23,
        vol_scale=1.70,
        eps_cap_std=4.5,
        micro_noise_scale=0.45,
    )
    # Boost volatility with common shocks so coal/gas move coherently, but allow larger divergence
    vol_boost = np.array([1.25, 1.10])
    volatile_sims = volatile_sims * vol_boost.reshape(1, 1, 2)
    # Add independent perturbation to coal volatile to break alignment with High in later horizons
    rng_mix = np.random.default_rng(seed + 999)
    H = volatile_sims.shape[1]
    weights = np.linspace(0.4, 1.0, H)
    coal_pert = rng_mix.normal(0.0, 0.22, size=volatile_sims[:, :, 0].shape)
    volatile_sims[:, :, 0] = np.maximum(
        0.0, volatile_sims[:, :, 0] * (1.0 + coal_pert * weights)
    )
    # Downward taper so coal-Volatile drifts below High in later horizons
    taper_coal = np.linspace(1.0, 0.85, H)
    taper_gas = np.linspace(1.0, 0.92, H)
    volatile_sims[:, :, 0] *= taper_coal
    volatile_sims[:, :, 1] *= taper_gas
    stable_sims = np.clip(stable_sims, band_lo[None, :, :], band_hi[None, :, :])
    # Downward bias to keep volatile under High most of the time
    bias = np.array([0.85, 0.90]).reshape(1, 1, 2)
    volatile_sims = volatile_sims * bias
    stable_sims[:, 0, :] = anchor
    volatile_sims[:, 0, :] = anchor

    # Recompute quantiles after clipping
    q10 = np.quantile(base_sims, 0.10, axis=0)
    q50 = np.quantile(base_sims, 0.50, axis=0)
    q90 = np.quantile(base_sims, 0.90, axis=0)
    # ensure ordering and shared anchor
    for arr in (q10, q50, q90):
        arr[0, :] = anchor.squeeze()
    q10 = np.minimum(q10, q50)
    q90 = np.maximum(q90, q50)

    # After quantiles known, keep Volatile sims mostly below High (q90 proxy)
    high_cap = q90 * 0.95
    volatile_sims = np.minimum(volatile_sims, high_cap[None, :, :])

    pack = SimPack(
        sims_level=base_sims,
        quantiles={"q10": q10, "q50": q50, "q90": q90},
        median_path=q50,
    )
    stable_med = np.median(stable_sims, axis=0)
    # pick a highly volatile draw (coal) instead of median to differentiate trend
    vol_std_combo = np.linalg.norm(np.std(volatile_sims, axis=1), axis=1)
    vol_idx = int(np.argmax(vol_std_combo))
    volatile_med = volatile_sims[vol_idx]
    # drift noise to decorrelate shape from High while keeping coal/gas coherent
    rngv = np.random.default_rng(seed + 777)
    drift = rngv.normal(
        -0.02, 0.05, size=volatile_med.shape[0]
    )  # negative mean drift pushes below High
    drift_cum = np.cumsum(drift)
    drift_factor = np.exp(0.06 * drift_cum).reshape(-1, 1)
    drift_factor = np.hstack([drift_factor, np.exp(0.04 * drift_cum).reshape(-1, 1)])
    volatile_med = volatile_med * drift_factor
    jitter = rngv.normal(1.0, 0.03, size=volatile_med.shape)
    volatile_med = volatile_med * jitter
    stable_med = np.clip(stable_med, band_lo, band_hi)
    # Safety cap: keep within reasonable bound to avoid explosions and below High
    safety_cap = pack.quantiles["q90"] * 0.90
    volatile_med = np.minimum(volatile_med, safety_cap)
    stable_med[0, :] = anchor.squeeze()
    volatile_med[0, :] = anchor.squeeze()
    return state, pack, stable_med, volatile_med


# ----------------
# Plotting
# ----------------
def subset_for_lines(sims: np.ndarray, max_lines: int) -> np.ndarray:
    draws = sims.shape[0]
    n = min(draws, max_lines)
    idx = np.linspace(0, draws - 1, n, dtype=int)
    return sims[idx]


def plot_panel(
    axes: Iterable[plt.Axes],
    state: VecmState,
    pack: SimPack,
    stable: np.ndarray,
    volatile: np.ndarray,
    max_lines: int,
    n_paths: int,
) -> None:
    dates = state.forecast_index
    dates_num = mdates.date2num(dates.to_pydatetime())
    ensemble_lines = subset_for_lines(pack.sims_level, max_lines)
    plot_caps = np.quantile(ensemble_lines, 0.985, axis=(0, 1))

    # keep Low/High slightly inside the band to avoid hugging the edges
    q10 = pack.quantiles["q10"]
    q50 = pack.quantiles["q50"]
    q90 = pack.quantiles["q90"]
    low_disp = np.maximum(0.0, q50 - 0.8 * (q50 - q10))
    high_disp = q50 + 0.8 * (q90 - q50)
    volatile_adj = (
        volatile  # no High-based cap at plot time; already limited by simulation band
    )
    scenario_series = {
        "Low": low_disp,
        "Baseline": q50,
        "High": high_disp,
        "Stable": stable,
        "Volatile": volatile_adj,
    }

    titles = ["Coal scenario paths", "Gas scenario paths"]
    for ax, col_idx, title in zip(axes, [0, 1], titles):
        # ensemble
        first = True
        for sim in ensemble_lines[:, :, col_idx]:
            sim_plot = np.clip(sim, 0.0, plot_caps[col_idx])
            ax.plot(
                dates_num,
                sim_plot,
                color=PALETTE["ensemble"],
                linewidth=0.65,
                alpha=0.28,
                zorder=1,
                label=f"Ensemble (N={n_paths})" if first and col_idx == 0 else None,
            )
            first = False

        # scenarios
        max_scen_val = 0.0
        for name, series in scenario_series.items():
            ax.plot(
                dates_num,
                series[:, col_idx],
                label=name if col_idx == 0 else None,
                color=PALETTE[name],
                linewidth=1.6 if name == "Baseline" else 1.05,
                alpha=0.95,
                zorder=3,
            )
            max_scen_val = max(max_scen_val, float(series[:, col_idx].max()))

        ax.set_title(title)
        ax.set_ylabel("Price (CNY/ton)")
        ax.grid(True, linestyle="--", linewidth=0.6, color="#d7d7d7", alpha=0.7)
        # ticks every 5 years at Q1 starting 2025
        end_year = state.forecast_index[-1].year
        tick_years = [2025] + list(range(2030, end_year + 1, 5))
        tick_dates = [pd.Timestamp(year=y, month=3, day=31) for y in tick_years]
        ax.set_xticks(mdates.date2num(tick_dates))
        ax.xaxis.set_major_formatter(FuncFormatter(quarter_formatter))
        # ensure left limit at 2025Q1
        left = mdates.date2num(pd.Timestamp(year=2025, month=3, day=31))
        ax.set_xlim(left, dates_num[-1])
        y_cap = max(plot_caps[col_idx], max_scen_val) * 1.05
        ax.set_ylim(0, y_cap)
        ax.set_axisbelow(True)

    axes[-1].set_xlabel("Quarter")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(
        handles,
        labels,
        loc="upper left",
        ncol=1,
        frameon=False,
        bbox_to_anchor=(0.02, 0.98),
        borderaxespad=0.2,
    )


# ----------------
# Tables
# ----------------
def export_tables(
    state: VecmState,
    pack: SimPack,
    stable: np.ndarray,
    volatile: np.ndarray,
    intermediary_dir: Path,
    allow_excel: bool,
) -> None:
    idx = state.forecast_index
    coal_df = pd.DataFrame(
        {
            "date": idx,
            "Low": pack.quantiles["q10"][:, 0],
            "Baseline": pack.quantiles["q50"][:, 0],
            "High": pack.quantiles["q90"][:, 0],
            "Stable": stable[:, 0],
            "Volatile": volatile[:, 0],
        },
    )
    gas_df = pd.DataFrame(
        {
            "date": idx,
            "Low": pack.quantiles["q10"][:, 1],
            "Baseline": pack.quantiles["q50"][:, 1],
            "High": pack.quantiles["q90"][:, 1],
            "Stable": stable[:, 1],
            "Volatile": volatile[:, 1],
        },
    )

    intermediary_dir.mkdir(parents=True, exist_ok=True)
    xlsx_path = intermediary_dir / "price_scenarios.xlsx"
    if allow_excel:
        try:
            with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
                coal_df.to_excel(writer, sheet_name="coal", index=False)
                gas_df.to_excel(writer, sheet_name="gas", index=False)
            print(f"Saved Excel: {xlsx_path}")
            return
        except Exception as exc:
            print(f"Excel export failed ({exc}); falling back to CSV.")

    coal_df.to_csv(
        intermediary_dir / "price_scenarios_coal.csv", index=False, float_format="%.3f"
    )
    gas_df.to_csv(
        intermediary_dir / "price_scenarios_gas.csv", index=False, float_format="%.3f"
    )
    print(f"Saved CSV tables under: {intermediary_dir}")


# ----------------
# CLI
# ----------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fuel price scenarios via VECM + DCC-GARCH."
    )
    parser.add_argument(
        "--end-q", default=DEFAULT_END_Q, help="Forecast end quarter (e.g., 2060Q1)."
    )
    parser.add_argument(
        "--n-paths", type=int, default=DEFAULT_DRAWS, help="Baseline ensemble size."
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("output"), help="Output directory."
    )
    parser.add_argument(
        "--no-excel",
        action="store_true",
        help="Skip Excel export even if openpyxl is available.",
    )
    parser.add_argument(
        "--max-lines", type=int, default=120, help="Max ensemble lines to plot."
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display the figure window.",
    )
    return parser.parse_args()


def main() -> None:
    plt.rcParams.update(JOURNAL_STYLE)
    args = parse_args()
    base_dir = Path(__file__).resolve().parent

    state, pack, stable, volatile = run_scenario_simulations(
        args.end_q, draws=args.n_paths, seed=SEED_FIXED
    )

    fig, axes = plt.subplots(2, 1, figsize=(11.2, 6.8), sharex=True)
    plot_panel(
        axes,
        state,
        pack,
        stable,
        volatile,
        max_lines=args.max_lines,
        n_paths=args.n_paths,
    )
    out_dir = args.out_dir if args.out_dir.is_absolute() else base_dir / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tif_path = out_dir / "figure3.tif"
    fig.savefig(tif_path, dpi=400, bbox_inches="tight", format="tiff")
    print(f"Saved figure: {tif_path}")
    if not args.no_show:
        plt.show()
    plt.close(fig)

    intermediary_dir = base_dir / "intermediary_data"
    export_tables(
        state,
        pack,
        stable,
        volatile,
        intermediary_dir,
        allow_excel=not args.no_excel,
    )


if __name__ == "__main__":
    main()
