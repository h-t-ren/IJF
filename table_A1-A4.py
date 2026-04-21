from __future__ import annotations

"""
Core outputs
------------
- Level RMSE, Level marginal CRPS (coal, gas + averaged)

Important DCC fix retained
--------------------------
Multi-step covariance uses MA propagation with time-varying innovation covariances:
  Var(e_{t+h}) = sum_{s=1..h} Psi_{h-s} Σ_{t+s} Psi_{h-s}'

Input CSV
---------
Columns: Date, coal, gas (monthly). Date is aligned to month-end.


"""

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scipy.optimize as opt
import argparse
from pathlib import Path
from types import SimpleNamespace

from statsmodels.tsa.api import VAR
from statsmodels.tsa.vector_ar.vecm import VECM
from statsmodels.tsa.vector_ar.var_model import forecast as var_forecast
from statsmodels.tsa.vector_ar.var_model import ma_rep, forecast_cov
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing


DEFAULT_CONFIG = SimpleNamespace(
    path="input/historical_prices.csv",
    segment_start="2004-08",
    segment_end="2025-06",
    estimation_window="rolling",
    window_len=240,
    deterministic="ci",
    k_ar_diff=1,
    rank=1,
    p_var=1,
    var_refit="rolling",
    max_h=180,
    horizons="12,36,60,84",
    draws=400,
    seed=20260205,
    arima="1,1,1",
    garch_maxiter=2000,
    dcc_maxiter=4000,
    output_csv="output/model_compare.csv",
)

MODEL_ORDER = ["VECM", "VECM-DCC-GARCH", "RW-D", "HDT", "ARMA", "VAR"]
FUEL_LABELS = {"coal": "Coal", "gas": "Gas"}
GAIN_ORDER = ["ARMA", "HDT", "RW-D", "VAR", "VECM"]


# -------------------------
# Proper scoring rules
# -------------------------
def crps_ensemble(samples: np.ndarray, y: float) -> float:
    """Univariate ensemble CRPS: E|X-y| - 0.5 E|X-X'| (O(n log n))."""
    x = np.sort(np.asarray(samples, dtype=float))
    n = x.size
    term1 = np.mean(np.abs(x - y))
    i = np.arange(1, n + 1)
    term2 = np.sum((2 * i - n - 1) * x) / (n * n)
    return float(term1 - term2)


# -------------------------
# Sampling utilities
# -------------------------
def lognormal_samples(
    mu_log: float, var_log: float, draws: int, rng: np.random.Generator
) -> np.ndarray:
    sigma = float(np.sqrt(max(var_log, 1e-12)))
    return np.exp(mu_log + sigma * rng.standard_normal(draws))


# -------------------------
# GARCH(1,1) + DCC(1,1) (2D) - Gaussian quasi MLE
# -------------------------
def fit_garch11(eps: np.ndarray, maxiter: int = 1200):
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

    alpha0, beta0 = 0.06, 0.92
    omega0 = max(var0 * (1 - alpha0 - beta0), var0 * 0.01)
    den0 = 1.0 / (1 - alpha0 - beta0)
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

    z = eps / np.sqrt(h)
    return {
        "omega": omega,
        "alpha": alpha,
        "beta": beta,
        "eps_last": float(eps[-1]),
        "h_last": float(h[-1]),
        "z_hist": np.asarray(z, dtype=float),
    }


def garch_step_update(omega, alpha, beta, eps_last, h_last, eps_new):
    h_new = omega + alpha * (eps_last**2) + beta * h_last
    h_new = max(h_new, 1e-12)
    return float(eps_new), float(h_new)


def garch_var_forecast_all(omega, alpha, beta, eps_last, h_last, H: int):
    """Forecast conditional variance for steps 1..H."""
    ab = alpha + beta
    h1 = omega + alpha * (eps_last**2) + beta * h_last
    h1 = max(h1, 1e-12)
    out = np.empty(H, dtype=float)
    out[0] = h1
    for k in range(2, H + 1):
        if ab < 0.999:
            out[k - 1] = omega * (1 - ab ** (k - 1)) / (1 - ab) + (ab ** (k - 1)) * h1
        else:
            out[k - 1] = h1
    return out


def fit_dcc11(z: np.ndarray, maxiter: int = 3000):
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
        return a, b

    def inv_and_logdet_2x2(R):
        a11, a12 = R[0, 0], R[0, 1]
        a21, a22 = R[1, 0], R[1, 1]
        det = a11 * a22 - a12 * a21
        if det <= 1e-14:
            return None, None
        inv = np.array([[a22, -a12], [-a21, a11]], dtype=float) / det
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

    return {"a": a, "b": b, "Qbar": Qbar, "Q_last": Q}


def dcc_step_update(dcc_state, z_new: np.ndarray):
    a, b, Qbar = dcc_state["a"], dcc_state["b"], dcc_state["Qbar"]
    Q = dcc_state["Q_last"]
    Q_new = (1 - a - b) * Qbar + a * np.outer(z_new, z_new) + b * Q
    dcc_state["Q_last"] = Q_new
    return dcc_state


def dcc_forecast_R_all(dcc_state, z_last: np.ndarray, H: int):
    """Forecast correlation matrices R_{t+s} for s=1..H."""
    a, b, Qbar = dcc_state["a"], dcc_state["b"], dcc_state["Qbar"]
    Q_t = dcc_state["Q_last"]
    z_last = np.asarray(z_last, dtype=float).reshape(
        2,
    )

    Q1 = (1 - a - b) * Qbar + a * np.outer(z_last, z_last) + b * Q_t
    out = np.empty((H, 2, 2), dtype=float)
    for s in range(1, H + 1):
        Qs = Qbar + (a + b) ** (s - 1) * (Q1 - Qbar)
        d = np.sqrt(np.diag(Qs))
        d = np.maximum(d, 1e-12)
        R = (Qs / d[:, None]) / d[None, :]
        R = (R + R.T) / 2.0
        R[0, 0] = 1.0
        R[1, 1] = 1.0
        out[s - 1] = R
    return out


# -------------------------
# Holt damped-trend recursion (state-space lite)
# -------------------------
def holt_damped_init_and_sigma2(y_train: np.ndarray):
    hw = ExponentialSmoothing(
        y_train,
        trend="add",
        damped_trend=True,
        seasonal=None,
        initialization_method="estimated",
    ).fit(optimized=True)

    alpha = float(hw.params["smoothing_level"])
    beta = float(hw.params["smoothing_trend"])
    phi = float(hw.params["damping_trend"])
    l = float(hw.params["initial_level"])
    b = float(hw.params["initial_trend"])

    resids = []
    l_prev, b_prev = l, b
    for t in range(len(y_train)):
        yhat = l_prev + phi * b_prev
        resids.append(float(y_train[t] - yhat))
        l_new = alpha * float(y_train[t]) + (1 - alpha) * (l_prev + phi * b_prev)
        b_new = beta * (l_new - l_prev) + (1 - beta) * phi * b_prev
        l_prev, b_prev = l_new, b_new

    sigma2 = float(np.var(resids, ddof=1)) if len(resids) > 2 else float(np.var(resids))
    sigma2 = max(sigma2, 1e-10)
    return {
        "alpha": alpha,
        "beta": beta,
        "phi": phi,
        "l": l_prev,
        "b": b_prev,
        "sigma2": sigma2,
    }


def holt_damped_update(state, y_new: float):
    alpha, beta, phi = state["alpha"], state["beta"], state["phi"]
    l_prev, b_prev = state["l"], state["b"]
    l_new = alpha * y_new + (1 - alpha) * (l_prev + phi * b_prev)
    b_new = beta * (l_new - l_prev) + (1 - beta) * phi * b_prev
    state["l"], state["b"] = float(l_new), float(b_new)
    return state


def holt_damped_forecast_mu_var(state, h: int):
    l, b, phi = state["l"], state["b"], state["phi"]
    if abs(phi - 1.0) < 1e-8:
        mu = l + b * h
    else:
        mu = l + b * (phi * (1 - phi**h) / (1 - phi))
    var = float(state["sigma2"] * h)
    return float(mu), float(max(var, 1e-12))


# -------------------------
# Data helpers
# -------------------------
def load_prices(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path)
    if "Date" not in raw.columns:
        raise ValueError("CSV must contain a 'Date' column.")
    raw["Date"] = pd.to_datetime(raw["Date"])
    raw = raw.sort_values("Date").set_index("Date").asfreq("M")
    prices = raw[["coal", "gas"]].astype(float)
    if prices.isna().any().any():
        prices = prices.interpolate(limit_direction="both")
    return prices


def restrict_segment(
    prices: pd.DataFrame, segment_start: str, segment_end: str
) -> pd.DataFrame:
    if not segment_start and not segment_end:
        return prices
    seg = prices.copy()
    if segment_start:
        s = pd.to_datetime(segment_start + "-01") + pd.offsets.MonthEnd(0)
        seg = seg.loc[s:]
    if segment_end:
        e = pd.to_datetime(segment_end + "-01") + pd.offsets.MonthEnd(0)
        seg = seg.loc[:e]
    return seg


# -------------------------
# Covariance propagation for DCC innovations
# -------------------------
def propagate_cov_timevarying(Psi: np.ndarray, Sigmas: np.ndarray) -> np.ndarray:
    """
    Var(e_{t+h}) = sum_{s=1..h} Psi_{h-s} Σ_{t+s} Psi_{h-s}'
    Psi: (H,k,k), Psi[0]=I
    Sigmas: (H,k,k), Sigmas[s-1]=Σ_{t+s}
    """
    H = Sigmas.shape[0]
    k = Sigmas.shape[1]
    out = np.zeros((H, k, k), dtype=float)
    for h in range(1, H + 1):
        C = np.zeros((k, k), dtype=float)
        for s in range(1, h + 1):
            P = Psi[h - s]
            C += P @ Sigmas[s - 1] @ P.T
        out[h - 1] = (C + C.T) / 2.0
    return out


def get_estimation_sample(
    y_log: pd.DataFrame, t: int, mode: str, window_len: int
) -> pd.DataFrame:
    """Return estimation sample ending at position t (inclusive) from y_log (DataFrame)."""
    if mode == "expanding":
        return y_log.iloc[: t + 1]
    if mode == "rolling":
        start = max(0, t + 1 - window_len)
        return y_log.iloc[start : t + 1]
    raise ValueError("mode must be 'expanding' or 'rolling'")


def build_accuracy_table(
    tab: pd.DataFrame, metric: str, horizons: list[int]
) -> pd.DataFrame:
    rows = []
    for fuel_key in ["coal", "gas"]:
        for model in MODEL_ORDER:
            if model not in tab.index:
                continue
            row = {"Model": model, "Fuel": FUEL_LABELS[fuel_key]}
            for h in horizons:
                row[f"{metric} h={h}"] = tab.loc[model, (fuel_key, h)]
            row["Avg."] = tab.loc[model, (f"{fuel_key}_avg", "avg")]
            rows.append(row)
    return pd.DataFrame(rows)


def build_gains_table(tab: pd.DataFrame) -> pd.DataFrame:
    target = "VECM-DCC-GARCH"
    rows = []
    for fuel_key in ["coal", "gas"]:
        row = {"Fuel": FUEL_LABELS[fuel_key]}
        ours = tab.loc[target, (f"{fuel_key}_avg", "avg")]
        for model in GAIN_ORDER:
            base = tab.loc[model, (f"{fuel_key}_avg", "avg")]
            gain = (
                np.nan if base == 0 or pd.isna(base) else (base - ours) / base * 100.0
            )
            row[model] = gain
        rows.append(row)
    return pd.DataFrame(rows)


def save_excel_table(df: pd.DataFrame, path: Path, sheet_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=sheet_name, index=False)


def format_gain_percentages(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if col == "Fuel":
            continue
        out[col] = out[col].map(lambda x: "" if pd.isna(x) else f"{x:.1f}%")
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Tables A1-A4 and save them as Excel files under output/."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(DEFAULT_CONFIG.path),
        help="Historical price CSV input path.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("output"),
        help="Directory for table_A1.xlsx through table_A4.xlsx.",
    )
    return parser.parse_args()


# -------------------------
# Main evaluation
# -------------------------
def main():
    cli_args = parse_args()
    base_dir = Path(__file__).resolve().parent
    args = SimpleNamespace(**vars(DEFAULT_CONFIG))
    args.path = str(cli_args.input if cli_args.input.is_absolute() else base_dir / cli_args.input)
    out_dir = cli_args.out_dir if cli_args.out_dir.is_absolute() else base_dir / cli_args.out_dir
    args.output_csv = str(out_dir / "model_compare.csv")

    horizons = [int(x) for x in args.horizons.split(",") if x.strip()]
    if max(horizons) > args.max_h:
        raise ValueError("max(horizons) cannot exceed --max_h.")
    arima_order = tuple(int(x) for x in args.arima.split(","))
    if len(arima_order) != 3:
        raise ValueError("--arima must be 'p,d,q'")

    prices = load_prices(args.path)
    prices = restrict_segment(prices, args.segment_start, args.segment_end)

    y = np.log(prices)
    MAX_H = int(args.max_h)
    if len(y) <= MAX_H + 60:
        raise ValueError(
            "Not enough observations for the requested max_h. Reduce --max_h or use a longer segment."
        )

    train = y.iloc[:-MAX_H].copy()
    test = y.iloc[-MAX_H:].copy()
    if len(train) < 48:
        raise ValueError(
            "Training sample too short (<48 months) after segment restriction."
        )

    series_names = ["coal", "gas"]
    rng = np.random.default_rng(args.seed)

    # Baselines on initial training
    var_fixed = VAR(train).fit(args.p_var)
    covs_var_fixed = var_fixed.forecast_cov(steps=MAX_H)  # (H,2,2)

    arma_res = {
        col: ARIMA(train[col].values, order=arima_order, trend="t").fit(
            method="innovations_mle"
        )
        for col in series_names
    }

    rw_params = {}
    for col in series_names:
        d = train[col].diff().dropna()
        rw_params[col] = {"drift": float(d.mean()), "innov_var": float(d.var(ddof=1))}

    hdt_state = {
        col: holt_damped_init_and_sigma2(train[col].values) for col in series_names
    }

    # Initial VECM (estimation window at initial train end)
    init_t = len(train) - 1
    y_init_est = get_estimation_sample(
        y, init_t, args.estimation_window, args.window_len
    )
    vecm0 = VECM(
        y_init_est,
        k_ar_diff=args.k_ar_diff,
        coint_rank=args.rank,
        deterministic=args.deterministic,
    ).fit()
    u0 = np.asarray(vecm0.resid, dtype=float)

    g1 = fit_garch11(u0[:, 0], maxiter=args.garch_maxiter)
    g2 = fit_garch11(u0[:, 1], maxiter=args.garch_maxiter)
    z_hist = np.column_stack([g1["z_hist"], g2["z_hist"]])
    dcc_state = fit_dcc11(z_hist, maxiter=args.dcc_maxiter)
    z_last = z_hist[-1].copy()
    garch_state = {
        "coal": {
            "omega": g1["omega"],
            "alpha": g1["alpha"],
            "beta": g1["beta"],
            "eps_last": g1["eps_last"],
            "h_last": g1["h_last"],
        },
        "gas": {
            "omega": g2["omega"],
            "alpha": g2["alpha"],
            "beta": g2["beta"],
            "eps_last": g2["eps_last"],
            "h_last": g2["h_last"],
        },
    }

    models = ["VECM", "VECM-DCC-GARCH", "VAR", "ARMA", "RW-D", "HDT"]

    acc = {
        (m, s, h): {"se_sum": 0.0, "crps_sum": 0.0, "n": 0}
        for m in models
        for s in series_names
        for h in horizons
    }

    y_full = y.values
    train_end_pos = len(train) - 1

    min_h = min(horizons)
    max_origin = MAX_H - min_h

    for origin_i in range(max_origin + 1):
        t = train_end_pos + origin_i

        # --- estimation sample for VECM at this origin ---
        y_est = get_estimation_sample(y, t, args.estimation_window, args.window_len)
        if len(y_est) < 48:
            continue

        try:
            vecm = VECM(
                y_est,
                k_ar_diff=args.k_ar_diff,
                coint_rank=args.rank,
                deterministic=args.deterministic,
            ).fit()
        except Exception:
            continue

        mu_vecm = vecm.predict(steps=MAX_H)  # (H,2)
        Psi = ma_rep(vecm.var_rep, maxn=MAX_H)  # Psi[0]=I
        covs_vecm = forecast_cov(Psi, vecm.sigma_u, MAX_H)  # (H,2,2), cumulative

        # --- DCC-GARCH time-varying innovation covariances ---
        H = MAX_H
        v_coal = garch_var_forecast_all(**garch_state["coal"], H=H)
        v_gas = garch_var_forecast_all(**garch_state["gas"], H=H)
        R_all = dcc_forecast_R_all(dcc_state, z_last=z_last, H=H)

        Sigmas = np.empty((H, 2, 2), dtype=float)
        for s in range(H):
            D = np.diag([v_coal[s], v_gas[s]])
            SD = np.sqrt(D)
            Sigmas[s] = SD @ R_all[s] @ SD
            Sigmas[s] = (Sigmas[s] + Sigmas[s].T) / 2.0

        covs_dcc = propagate_cov_timevarying(Psi, Sigmas)  # (H,2,2)

        # --- VAR mean (optionally refit) ---
        if args.var_refit == "fixed":
            var_res = var_fixed
            covs_var = covs_var_fixed
        else:
            y_var_est = get_estimation_sample(
                y,
                t,
                "expanding" if args.var_refit == "expanding" else "rolling",
                args.window_len,
            )
            if len(y_var_est) <= args.p_var + 5:
                var_res = var_fixed
                covs_var = covs_var_fixed
            else:
                try:
                    var_res = VAR(y_var_est).fit(args.p_var)
                except Exception:
                    var_res = var_fixed
                covs_var = var_res.forecast_cov(steps=MAX_H)

        # VAR mean forecast at origin
        y_last_var = y_full[t - args.p_var + 1 : t + 1, :]
        mu_var = var_forecast(y_last_var, var_res.coefs, var_res.intercept, steps=MAX_H)

        # --- ARMA (updated by append) ---
        mu_arma = np.zeros((MAX_H, 2), dtype=float)
        var_arma = np.zeros((MAX_H, 2), dtype=float)
        for j, col in enumerate(series_names):
            fc = arma_res[col].get_forecast(steps=MAX_H)
            mu_arma[:, j] = fc.predicted_mean
            var_arma[:, j] = fc.var_pred_mean

        # --- RW-D ---
        mu_rw = np.zeros((MAX_H, 2), dtype=float)
        var_rw = np.zeros((MAX_H, 2), dtype=float)
        hs = np.arange(1, MAX_H + 1)
        for j, col in enumerate(series_names):
            last = float(y_full[t, j])
            drift = rw_params[col]["drift"]
            innov_var = rw_params[col]["innov_var"]
            mu_rw[:, j] = last + hs * drift
            var_rw[:, j] = hs * innov_var

        # --- HDT ---
        mu_hdt = np.zeros((MAX_H, 2), dtype=float)
        var_hdt = np.zeros((MAX_H, 2), dtype=float)
        for j, col in enumerate(series_names):
            for kstep in range(1, MAX_H + 1):
                mu_hdt[kstep - 1, j], var_hdt[kstep - 1, j] = (
                    holt_damped_forecast_mu_var(hdt_state[col], kstep)
                )

        # --- evaluate horizons ---
        for h in horizons:
            if origin_i > MAX_H - h:
                continue
            target = t + h
            obs_log = y_full[target, :]
            obs_level = np.exp(obs_log)

            # level RMSE/CRPS
            for j, col in enumerate(series_names):
                mu_map = {
                    "VECM": float(mu_vecm[h - 1, j]),
                    "VECM-DCC-GARCH": float(mu_vecm[h - 1, j]),  # same mean
                    "VAR": float(mu_var[h - 1, j]),
                    "ARMA": float(mu_arma[h - 1, j]),
                    "RW-D": float(mu_rw[h - 1, j]),
                    "HDT": float(mu_hdt[h - 1, j]),
                }
                var_map = {
                    "VECM": float(covs_vecm[h - 1][j, j]),
                    "VECM-DCC-GARCH": float(covs_dcc[h - 1][j, j]),
                    "VAR": float(covs_var[h - 1][j, j]),
                    "ARMA": float(var_arma[h - 1, j]),
                    "RW-D": float(var_rw[h - 1, j]),
                    "HDT": float(var_hdt[h - 1, j]),
                }

                for m in models:
                    mu_log = mu_map[m]
                    var_log = max(var_map[m], 1e-12)
                    pred_level = float(np.exp(mu_log))
                    se = float((obs_level[j] - pred_level) ** 2)
                    samp = lognormal_samples(mu_log, var_log, args.draws, rng)
                    crps = float(crps_ensemble(samp, obs_level[j]))

                    a = acc[(m, col, h)]
                    a["se_sum"] += se
                    a["crps_sum"] += crps
                    a["n"] += 1

        # --- update states ---
        if origin_i < max_origin:
            y_next = y_full[t + 1, :]

            # ARMA append
            for j, col in enumerate(series_names):
                arma_res[col] = arma_res[col].append([y_next[j]], refit=False)

            # HDT update
            for j, col in enumerate(series_names):
                hdt_state[col] = holt_damped_update(hdt_state[col], float(y_next[j]))

            # DCC update with 1-step VECM residual
            eps_new = y_next - mu_vecm[0, :]
            z_new = np.zeros(2, dtype=float)
            for j, col in enumerate(series_names):
                st = garch_state[col]
                eps_last, h_last = st["eps_last"], st["h_last"]
                eps_last, h_last = garch_step_update(
                    st["omega"],
                    st["alpha"],
                    st["beta"],
                    eps_last,
                    h_last,
                    float(eps_new[j]),
                )
                st["eps_last"], st["h_last"] = eps_last, h_last
                garch_state[col] = st
                z_new[j] = float(eps_last / np.sqrt(h_last))
            dcc_state = dcc_step_update(dcc_state, z_new=z_new)
            z_last = z_new.copy()

    # -------------------------
    # Assemble outputs
    # -------------------------
    level_rows = []
    for m in models:
        for s in series_names:
            for h in horizons:
                a = acc[(m, s, h)]
                n = a["n"]
                rmse = np.sqrt(a["se_sum"] / n) if n > 0 else np.nan
                crps = a["crps_sum"] / n if n > 0 else np.nan
                level_rows.append(
                    {
                        "Model": m,
                        "Series": s,
                        "Horizon": h,
                        "N": n,
                        "RMSE": rmse,
                        "CRPS": crps,
                    }
                )
    level_df = pd.DataFrame(level_rows)

    # -------- Print summaries (only RMSE & CRPS) --------
    print("=== Scheme A (Upgraded): Long-horizon rolling-origin evaluation ===")
    print(f"Data: {args.path}")
    print(
        f"Segment: {prices.index[0].date()} ~ {prices.index[-1].date()}  (n={len(prices)})"
    )
    print(
        f"Train:   {train.index[0].date()} ~ {train.index[-1].date()}  (n={len(train)})"
    )
    print(
        f"Holdout: {test.index[0].date()} ~ {test.index[-1].date()}   (n={len(test)})"
    )
    print(f"Horizons: {horizons}")
    print(
        f"VECM estimation_window={args.estimation_window}, window_len={args.window_len}, deterministic={args.deterministic}, k_ar_diff={args.k_ar_diff}, rank={args.rank}"
    )
    print(f"VAR refit mode: {args.var_refit}")
    print()

    rmse_tab = level_df.pivot_table(
        index="Model", columns=["Series", "Horizon"], values="RMSE"
    )
    crps_tab = level_df.pivot_table(
        index="Model", columns=["Series", "Horizon"], values="CRPS"
    )

    # Add simple averages across horizons per series
    for tab in (rmse_tab, crps_tab):
        coal_cols = [c for c in tab.columns if c[0] == "coal"]
        gas_cols = [c for c in tab.columns if c[0] == "gas"]
        tab[("coal_avg", "avg")] = tab[coal_cols].mean(axis=1)
        tab[("gas_avg", "avg")] = tab[gas_cols].mean(axis=1)

    print("=== RMSE (level) ===")
    print(rmse_tab.round(4))
    print()
    print("=== CRPS (level, marginal) ===")
    print(crps_tab.round(4))

    if args.output_csv:
        out_dir = Path(args.output_csv).parent
        table_a1 = build_accuracy_table(rmse_tab, "RMSE", horizons).round(2)
        table_a2 = build_accuracy_table(crps_tab, "CRPS", horizons).round(2)
        table_a3 = format_gain_percentages(build_gains_table(rmse_tab).round(1))
        table_a4 = format_gain_percentages(build_gains_table(crps_tab).round(1))

        table_a1_path = out_dir / "table_A1.xlsx"
        table_a2_path = out_dir / "table_A2.xlsx"
        table_a3_path = out_dir / "table_A3.xlsx"
        table_a4_path = out_dir / "table_A4.xlsx"

        save_excel_table(table_a1, table_a1_path, "Table A1")
        save_excel_table(table_a2, table_a2_path, "Table A2")
        save_excel_table(table_a3, table_a3_path, "Table A3")
        save_excel_table(table_a4, table_a4_path, "Table A4")

        print(f"\n[Saved] Table A1 -> {table_a1_path}")
        print(f"[Saved] Table A2 -> {table_a2_path}")
        print(f"[Saved] Table A3 -> {table_a3_path}")
        print(f"[Saved] Table A4 -> {table_a4_path}")


if __name__ == "__main__":
    main()
