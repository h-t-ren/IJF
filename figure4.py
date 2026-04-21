"""
政策情景下的碳价路径（Steady vs Transitional）
------------------------------------------------
生成 6 条“典型”价格路径：三种强度（Low/Baseline/High）× 两种稳定性（Steady/Transitional）。
使用简化的随机波动结构：对数方差按 AR(1) 演化，Transitional 在 2028-2032 放大波动，
Steady 额外抑制波动。结果导出图像到 ./output，中间数据导出到 ./intermediary_data。
"""

# -*- coding: utf-8 -*-
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.ticker import MaxNLocator

c2025 = 80.0
g = 0.05
years = np.arange(2025, 2061)
N_SIM = 800

phi0 = 0.60
s0_uncond = 35.0
omega0 = (1.0 - phi0) * np.log(s0_uncond**2)
# Narrow gaps so Transitional > Steady but less extreme
Delta_omega = 0.08
Delta_phi = 0.05

transitional_window = (2028, 2032)
m_multiplier = 2.0

# Volatility controls (Transitional > Steady, but closer)
TAU_STEADY = 0.06
TAU_TRANSITIONAL = 0.085
STEADY_VOL_SCALE = 1.00  # remove extra damping on Steady

rng_seeds = {
    ("Low", "Steady"): 111,
    ("Low", "Transitional"): 222,
    ("Baseline", "Steady"): 333,
    ("Baseline", "Transitional"): 444,
    ("High", "Steady"): 555,
    ("High", "Transitional"): 666,
}

# ----------------------------
# IJF-style plotting config
# ----------------------------
JOURNAL_STYLE = {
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
plt.rcParams.update(JOURNAL_STYLE)

LEVEL_COLORS = {"Low": "#2D8BBA", "Baseline": "#111111", "High": "#D1495B"}
REGIME_STYLE = {"Steady": ("-", 0.8), "Transitional": ("--", 0.8)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate figure4 and export policy_scenarios.xlsx."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/figure4.tif"),
        help="Output tif path.",
    )
    parser.add_argument(
        "--intermediary",
        type=Path,
        default=Path("intermediary_data/policy_scenarios.xlsx"),
        help="Output policy scenario workbook path.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display the figure window.",
    )
    return parser.parse_args()


def deterministic_path(anchor, g, years):
    """确定性增长路径：以 `anchor` 为 2025 基数，年增长率为 g。"""
    return anchor * (1.0 + g) ** (years - years[0])


# Set 2025 anchor prices explicitly
anchors = {"Low": 75 * 0.5, "Baseline": 75.0, "High": 75.0 * 1.5}
cstar = {k: deterministic_path(v, g, years) for k, v in anchors.items()}


def simulate_typical_path(
    c_ref, omega, phi, years, n_sim, seed, transitional=False, tau=0.10
):
    """基于对数方差 AR(1) 的蒙特卡罗，挑选“中位”偏离度的一条路径。

    参数:
    - c_ref: 同期的确定性参考（比如目标强度对应的平滑价格）。
    - omega, phi: log-variance 的常数项与 AR(1) 系数。
    - years: 年份数组（int）。
    - n_sim: 模拟条数，从中选与 c_ref 偏离平方和接近中位数的一条。
    - seed: 随机种子。
    - transitional: 若为 True，则在指定窗口（2028-2032）放大方差。
    - tau: 创新项标准差基线。
    """
    rng = np.random.default_rng(seed)
    T = len(years)
    u = rng.normal(0.0, tau, size=(n_sim, T))
    log_sig2 = np.zeros((n_sim, T))
    log_sig2[:, 0] = omega / (1.0 - phi)
    m_t = np.ones(T)
    if transitional:
        lo, hi = transitional_window
        m_t[(years >= lo) & (years <= hi)] = m_multiplier
    for t in range(1, T):
        log_sig2[:, t] = omega + phi * log_sig2[:, t - 1] + u[:, t]
    sig = np.sqrt(np.exp(log_sig2) * m_t)
    # Further dampen Steady scenarios
    if not transitional:
        sig = sig * STEADY_VOL_SCALE
    sims = c_ref[None, :] + rng.normal(0.0, 1.0, size=(n_sim, T)) * sig
    sims = np.maximum(sims, 0.0)
    d2 = np.sum((sims - c_ref[None, :]) ** 2, axis=1)
    target = np.median(d2)
    idx = np.argmin(np.abs(d2 - target))
    path = sims[idx, :]
    # Ensure the series starts at the scenario's initial price
    # without shifting the entire trajectory (avoids systematic offset).
    path[0] = c_ref[0]
    path = np.maximum(path, 0.0)
    return path


# Ensure Transitional has higher unconditional log-variance
# and greater persistence than Steady
steady_pars = {
    "omega": omega0 - Delta_omega,
    "phi": max(phi0 - Delta_phi, 0.01),  # calmer, less persistent
}
trans_pars = {
    "omega": omega0 + Delta_omega,
    "phi": min(phi0 + Delta_phi, 0.98),  # more persistent, higher base var
}

paths6 = {}
for level, det in cstar.items():
    key = (level, "Steady")
    paths6[key] = simulate_typical_path(
        det,
        steady_pars["omega"],
        steady_pars["phi"],
        years,
        N_SIM,
        rng_seeds[key],
        False,
        tau=TAU_STEADY,
    )
    key = (level, "Transitional")
    paths6[key] = simulate_typical_path(
        det,
        trans_pars["omega"],
        trans_pars["phi"],
        years,
        N_SIM,
        rng_seeds[key],
        True,
        tau=TAU_TRANSITIONAL,
    )

def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    output_path = args.output if args.output.is_absolute() else base_dir / args.output
    intermediary_path = (
        args.intermediary
        if args.intermediary.is_absolute()
        else base_dir / args.intermediary
    )

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    order = [
        ("Low", "Steady"),
        ("Low", "Transitional"),
        ("Baseline", "Steady"),
        ("Baseline", "Transitional"),
        ("High", "Steady"),
        ("High", "Transitional"),
    ]
    for key in order:
        level, regime = key
        ls, lw = REGIME_STYLE.get(regime, ("-", 2.0))
        color = LEVEL_COLORS.get(level, "#333333")
        ax.plot(
            years,
            paths6[key],
            linestyle=ls,
            linewidth=lw,
            color=color,
            label=f"{level}-{regime}",
        )

    ax.set_xlabel("Year")
    ax.set_ylabel("ETS CO$_2$ price c$_t$ (CNY/tCO$_2$)")
    ax.grid(True, linestyle="--", linewidth=0.6, color="#d7d7d7", alpha=0.7)
    ax.set_xlim(years[0], years[-1])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xticks(np.arange(years[0], years[-1] + 1, 5))
    ax.legend(loc="upper left", ncol=1)
    fig.tight_layout(rect=(0.02, 0.06, 0.98, 0.94))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    intermediary_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", format="tiff")

    wide = pd.DataFrame({"Year": years, **{f"{k[0]}_{k[1]}": paths6[k] for k in order}})
    with pd.ExcelWriter(intermediary_path, engine="openpyxl") as writer:
        wide.to_excel(writer, sheet_name="policy_scenarios", index=False)
    print(f"Saved: {output_path}")
    print(f"Saved: {intermediary_path}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
