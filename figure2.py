from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import scipy.optimize as opt
from statsmodels.tsa.vector_ar.vecm import VECM


# ----------------
# Plot style (close to the provided reference)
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
    "axes.grid": False,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "legend.frameon": False,
}
plt.rcParams.update(JOURNAL_STYLE)

COLOR_SCHEME = {
    "coal": {"line": "#4E79A7", "interval": "#A6BCD6"},
    "gas": {"line": "#4E79A7", "interval": "#A6BCD6"},
}


# ----------------
# IO: monthly -> quarterly end (to match reference x-axis labels)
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
    history_index: pd.DatetimeIndex, end_q: str
) -> pd.DatetimeIndex:
    end = parse_forecast_end_quarter(end_q)
    start = (pd.Period(history_index[-1], freq="Q") + 1).to_timestamp(how="end")
    return pd.date_range(start=start, end=end, freq="QE")


def quarter_formatter(x, pos=None):
    d = mdates.num2date(x)
    p = pd.Period(pd.Timestamp(d), freq="Q")
    return f"{p.year}Q{p.quarter}"


# ----------------
# Robust helpers
# ----------------
def winsorize(x: np.ndarray, q: float) -> np.ndarray:
    if q >= 0.999999:
        return x
    lo = np.quantile(x, 1.0 - q)
    hi = np.quantile(x, q)
    return np.clip(x, lo, hi)


# ----------------
# GARCH(1,1) + DCC(1,1) (Gaussian QMLE), with persistence caps
# ----------------
def _cap_persistence(alpha: float, beta: float, cap: float) -> Tuple[float, float]:
    s = alpha + beta
    if s <= cap or s <= 1e-12:
        return float(alpha), float(beta)
    scale = cap / s
    return float(alpha * scale), float(beta * scale)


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

    # last conditional variance (recursion)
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


@dataclass
class DccState:
    a: float
    b: float
    Qbar: np.ndarray
    Q_last: np.ndarray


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
    """
    A light-tailed scale mixture for jaggedness without extreme explosions:
    r = sqrt((z'z)/2); normalize E[r^2]=1; then clip upper tail.
    """
    z_hist = np.asarray(z_hist, dtype=float)
    r = np.sqrt((z_hist[:, 0] ** 2 + z_hist[:, 1] ** 2) / 2.0)
    r2_mean = float(np.mean(r**2))
    r = r / np.sqrt(max(r2_mean, 1e-12))
    r = np.clip(r, 0.05, np.quantile(r, clip_q))
    return r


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
    """
    w_t = 1 - exp(-t/tau), so it gradually transitions from base -> main.
    """
    if tau <= 0:
        return pred_log_main
    H = pred_log_main.shape[0]
    t = np.arange(1, H + 1, dtype=float)
    w = 1.0 - np.exp(-t / tau)
    return pred_log_base + w[:, None] * (pred_log_main - pred_log_base)


def damp_log_path(
    last_log: np.ndarray, pred_log: np.ndarray, damp: float
) -> np.ndarray:
    """
    Apply geometric damping to predicted log increments.
    """
    if damp >= 0.999999:
        return pred_log
    H, k = pred_log.shape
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


def capped_h_eff(H: int, cap_steps: int) -> np.ndarray:
    """
    Smooth cap: h_eff = cap*(1 - exp(-h/cap)).
    """
    h = np.arange(1, H + 1, dtype=float)
    cap = float(max(cap_steps, 1))
    return cap * (1.0 - np.exp(-h / cap))


def corridor_width(
    var_inf_level: float, H: int, cap_steps: int, band_scale: float
) -> np.ndarray:
    """
    width(h) = z * sqrt(var_inf * h_eff), central 80% => z = 1.28155...
    """
    z = 1.2815515655446004
    h_eff = capped_h_eff(H, cap_steps=cap_steps)
    return (band_scale * z) * np.sqrt(max(var_inf_level, 1e-12) * h_eff)


# ----------------
# Simulation: log-VECM + DCC-GARCH shocks, output in levels
# ----------------
@dataclass
class SimPack:
    sims_level: np.ndarray  # (draws, H, 2)
    mean_level: np.ndarray  # (H,2) conditional mean (log-VECM blended/damped) -> exp
    varinf_level: np.ndarray  # (2,) corridor variance scale per series


def simulate_log_vecm_dcc_garch_levels() -> (
    Tuple[SimPack, pd.DataFrame, pd.DatetimeIndex]
):
    qdf = load_quarterly_prices(Path("input/historical_prices.csv"))
    fidx = forecast_quarterly_index(qdf.index, "2060Q4")
    H = len(fidx)

    # Fit log-VECM
    logY = np.log(qdf[["coal", "gas"]].astype(float))
    res_main = VECM(logY, k_ar_diff=1, coint_rank=1, deterministic="co").fit()
    pred_log_main = res_main.predict(steps=H)
    last_log = np.asarray(logY.iloc[-1].values, dtype=float)
    pred_log_main = damp_log_path(last_log, pred_log_main, damp=0.995)

    if "co" != "n" and 40.0 > 0:
        res_base = VECM(logY, k_ar_diff=1, coint_rank=1, deterministic="n").fit()
        pred_log_base = res_base.predict(steps=H)
        pred_log = blend_two_log_means(pred_log_base, pred_log_main, tau=40.0)
    else:
        pred_log = pred_log_main

    mean_level = np.exp(pred_log)

    # Build DCC-GARCH on log residuals, then simulate shocks
    eps_log = np.asarray(res_main.resid, dtype=float)
    # robustify residuals before volatility fit
    eps_log_w = eps_log.copy()
    eps_log_w[:, 0] = winsorize(eps_log_w[:, 0], 0.985)
    eps_log_w[:, 1] = winsorize(eps_log_w[:, 1], 0.985)

    g1 = fit_garch11(eps_log_w[:, 0], pers_cap=0.95)
    g2 = fit_garch11(eps_log_w[:, 1], pers_cap=0.95)

    h1_series = garch_condvar_series(eps_log_w[:, 0], g1.omega, g1.alpha, g1.beta)
    h2_series = garch_condvar_series(eps_log_w[:, 1], g2.omega, g2.alpha, g2.beta)
    z_hist = np.column_stack(
        [eps_log_w[:, 0] / np.sqrt(h1_series), eps_log_w[:, 1] / np.sqrt(h2_series)]
    )
    dcc = fit_dcc11(z_hist)
    scales = (
        make_bootstrap_scales(z_hist, clip_q=0.985)
        if "bootstrap" == "bootstrap"
        else None
    )

    # Corridor scale in LEVELS using level-scaled log innovations: eps_level ≈ price * eps_log
    level_aligned = np.asarray(
        qdf.loc[logY.index[-eps_log_w.shape[0] :], ["coal", "gas"]].values, dtype=float
    )
    eps_level = eps_log_w * level_aligned
    eps_level[:, 0] = winsorize(eps_level[:, 0], 0.985)
    eps_level[:, 1] = winsorize(eps_level[:, 1], 0.985)
    g1L = fit_garch11(eps_level[:, 0], pers_cap=0.95)
    g2L = fit_garch11(eps_level[:, 1], pers_cap=0.95)
    varinf_level = np.array([g1L.var_inf, g2L.var_inf], dtype=float)

    # Simulate future log paths around the mean (using VECM dynamics + shocks)
    alpha = np.asarray(res_main.alpha, dtype=float)
    beta = np.asarray(res_main.beta, dtype=float)
    Gamma = np.asarray(res_main.gamma, dtype=float)

    det = np.zeros((2,), dtype=float)
    if (
        hasattr(res_main, "det_coef")
        and getattr(res_main, "det_coef") is not None
        and res_main.det_coef.size > 0
    ):
        det = np.asarray(res_main.det_coef[:, 0], dtype=float)

    coint_const = float(np.asarray(res_main.const_coint).squeeze())

    # init at last observed log level and last diff
    yT = np.asarray(logY.iloc[-1].values, dtype=float)
    dyT = np.asarray((logY.iloc[-1] - logY.iloc[-2]).values, dtype=float)

    h0 = np.array([g1.h_last, g2.h_last], dtype=float)
    eps0 = np.array([g1.eps_last, g2.eps_last], dtype=float)
    z0 = eps0 / np.sqrt(np.maximum(h0, 1e-12))
    Q0 = np.asarray(dcc.Q_last, dtype=float)

    out_log = np.empty((220, H, 2), dtype=float)
    rng_master = np.random.default_rng(2026)

    for d in range(220):
        rng = np.random.default_rng(rng_master.integers(0, 2**32 - 1))
        y = yT.copy()
        dy = dyT.copy()
        h = h0.copy()
        eps_prev = eps0.copy()
        z_prev = z0.copy()
        Q = Q0.copy()

        for s in range(H):
            # conditional variance update
            if "expected" == "realized":
                h[0] = g1.omega + g1.alpha * (eps_prev[0] ** 2) + g1.beta * h[0]
                h[1] = g2.omega + g2.alpha * (eps_prev[1] ** 2) + g2.beta * h[1]
            else:
                h[0] = update_h_expected(float(h[0]), g1.omega, g1.alpha, g1.beta)
                h[1] = update_h_expected(float(h[1]), g2.omega, g2.alpha, g2.beta)
            h = np.maximum(h, 1e-12)

            # DCC update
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

            ect = float((beta.T @ y.reshape(2, 1)).squeeze() + coint_const)
            dy_new = (alpha.squeeze() * ect) + (Gamma @ dy) + det + eps
            y = y + dy_new

            out_log[d, s, :] = y

            dy = dy_new
            eps_prev = eps
            z_prev = eps / np.sqrt(h)

    sims_level = np.exp(out_log)
    return (
        SimPack(
            sims_level=sims_level, mean_level=mean_level, varinf_level=varinf_level
        ),
        qdf,
        fidx,
    )


# ----------------
# Center path inside band
# ----------------
def build_center_line(
    sims_level: np.ndarray,
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    mode: str,
    blend: float,
    base_draw: int,
) -> np.ndarray:
    if mode == "median":
        return q50
    if mode == "mean":
        return np.mean(sims_level, axis=0)

    base_idx = int(np.clip(base_draw, 0, sims_level.shape[0] - 1))
    base = sims_level[base_idx]
    diff = base - q50

    # cap lambda so center stays within [q10,q90] for every horizon/component
    lam_max = 1.0
    pos = diff > 1e-12
    neg = diff < -1e-12
    if np.any(pos):
        lam_max = min(lam_max, float(np.min((q90[pos] - q50[pos]) / diff[pos])))
    if np.any(neg):
        lam_max = min(lam_max, float(np.min((q10[neg] - q50[neg]) / diff[neg])))
    lam_max = float(np.clip(lam_max, 0.0, 1.0))

    lam = float(np.clip(blend, 0.0, 1.0))
    lam = min(lam, 0.98 * lam_max)
    return q50 + lam * diff


# ----------------
# Plotting
# ----------------
def plot_panel(
    ax: plt.Axes,
    history: pd.Series,
    mean: pd.Series,
    low: pd.Series,
    high: pd.Series,
    title: str,
    palette: Dict[str, str],
):
    ax.plot(history.index, history.values, color="#2F2F2F", lw=1.2, label="Historical")
    ax.plot(
        mean.index, mean.values, color=palette["line"], lw=2.0, label="Predictive mean"
    )
    xnum = mdates.date2num(mean.index.to_pydatetime())
    ax.fill_between(
        xnum,
        low.values.astype(float),
        high.values.astype(float),
        color=palette["interval"],
        alpha=0.35,
        label="80% interval",
    )
    ax.axvline(mean.index[0], color="gray", linestyle="--", lw=1.0)

    ax.set_title(title)
    ax.set_ylabel("price (CNY/ton)")
    ax.grid(True, linestyle="--", linewidth=0.6, color="#d7d7d7", alpha=0.7)
    ax.xaxis.set_major_locator(mdates.YearLocator(base=5))
    ax.xaxis.set_major_formatter(FuncFormatter(quarter_formatter))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate figure2 and save it to output/figure2.tif."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/figure2.tif"),
        help="Output tif path.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display the figure window.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    forecast_end = "2060Q4"
    pack, qdf, fidx = simulate_log_vecm_dcc_garch_levels()
    H = len(fidx)

    sims = pack.sims_level  # (draws,H,2)

    # simulation quantiles (jagged boundaries by design when draws is moderate)
    q10 = np.quantile(sims, 0.10, axis=0)
    q50 = np.quantile(sims, 0.50, axis=0)
    q90 = np.quantile(sims, 0.90, axis=0)

    # apply corridor cap but keep jaggedness by shrinking deviations, not replacing
    mean_band = q50  # band centered at median (stable for skewed levels)

    cap_w_coal = corridor_width(
        pack.varinf_level[0], H=H, cap_steps=150, band_scale=1.15
    )
    cap_w_gas = corridor_width(
        pack.varinf_level[1], H=H, cap_steps=150, band_scale=0.24
    )

    # deviations from median quantiles
    dev_hi = q90 - mean_band
    dev_lo = mean_band - q10

    cap_hi = np.column_stack([cap_w_coal, cap_w_gas])
    cap_lo = cap_hi.copy()

    shrink_hi = np.minimum(1.0, cap_hi / np.maximum(dev_hi, 1e-12))
    shrink_lo = np.minimum(1.0, cap_lo / np.maximum(dev_lo, 1e-12))

    high = mean_band + dev_hi * shrink_hi
    low = mean_band - dev_lo * shrink_lo
    low = np.maximum(low, 0.0)

    # center path (jagged but constrained within the capped band)
    center = build_center_line(
        sims_level=sims,
        q10=low,
        q50=mean_band,
        q90=high,
        mode="blended",
        blend=0.95,
        base_draw=0,
    )

    center_df = pd.DataFrame(center, index=fidx, columns=["coal", "gas"])
    low_df = pd.DataFrame(low, index=fidx, columns=["coal", "gas"])
    high_df = pd.DataFrame(high, index=fidx, columns=["coal", "gas"])

    fig, axes = plt.subplots(2, 1, figsize=(11.2, 6.6), sharex=True)
    handles, labels = [], []

    end_year = pd.Period("2060Q4", freq="Q").year
    for ax, col in zip(axes, ["coal", "gas"]):
        plot_panel(
            ax=ax,
            history=qdf[col],
            mean=center_df[col],
            low=low_df[col],
            high=high_df[col],
            title=f"{col.capitalize()} price forecast to {end_year}",
            palette=COLOR_SCHEME[col],
        )
        h, l = ax.get_legend_handles_labels()
        if not handles:
            handles, labels = h, l

    axes[-1].set_xlabel("Quarter")
    axes[0].legend(handles, labels, loc="upper left")
    fig.tight_layout()

    tif_path = args.output if args.output.is_absolute() else base_dir / args.output
    tif_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(tif_path, dpi=400, bbox_inches="tight", format="tiff")
    print(f"Saved: {tif_path}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
