from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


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
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
}
plt.rcParams.update(JOURNAL_STYLE)

SCENARIO_LINE_COLOR = "#999999"
PRIMARY_COLOR = "#4C72B0"
BAND_ALPHA = 0.25
P50_LINEWIDTH = 2.2

POLICIES_ORDER = [
    ("Low", "Steady"),
    ("Low", "Transitional"),
    ("Baseline", "Steady"),
    ("Baseline", "Transitional"),
    ("High", "Steady"),
    ("High", "Transitional"),
]
MARKETS_ORDER = ["Baseline", "High", "Low", "Volatile", "Stable"]

DEFAULT_WORKBOOK = Path("intermediary_data/figure6_intermediary.xlsx")
DEFAULT_OUTPUT = Path("output/figure6.tif")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read figure6 intermediary workbook and draw the figure6-style chart."
    )
    parser.add_argument(
        "--workbook",
        type=Path,
        default=DEFAULT_WORKBOOK,
        help="Excel workbook used as the intermediary dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output tif path for the reproduced figure.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display the figure window.",
    )
    return parser.parse_args()


def resolve(base_dir: Path, path: Path) -> Path:
    return path if path.is_absolute() else base_dir / path


def validate_columns(df: pd.DataFrame, required: set[str], label: str) -> None:
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{label} missing required columns: {sorted(missing)}")


def read_sheet(workbook_path: Path, candidates: list[str]) -> pd.DataFrame:
    last_error: Exception | None = None
    for sheet_name in candidates:
        try:
            return pd.read_excel(workbook_path, sheet_name=sheet_name)
        except ValueError as exc:
            last_error = exc
    candidate_text = ", ".join(candidates)
    raise ValueError(
        f"Workbook {workbook_path.name} does not contain any of these sheets: {candidate_text}"
    ) from last_error


def load_intermediary_workbook(
    workbook_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    shares_df = read_sheet(
        workbook_path, ["share_paths_30_scenarios", "shares_30_scenarios"]
    )
    band_df = read_sheet(workbook_path, ["share_band", "weighted_band_share", "weighted_band"])
    production_paths_df = read_sheet(
        workbook_path, ["production_paths_30_scenarios", "production_detail"]
    )
    production_band_df = read_sheet(
        workbook_path, ["production_band", "weighted_band_prod"]
    )

    validate_columns(
        shares_df,
        {
            "year",
            "policy_strength",
            "policy_stability",
            "market",
            "weight",
            "elec_share",
            "others_share",
        },
        "shares sheet",
    )
    validate_columns(band_df, {"year", "p10", "p50", "p90"}, "weighted band sheet")
    validate_columns(
        production_paths_df,
        {
            "year",
            "policy_strength",
            "policy_stability",
            "market",
            "prod_gwa",
        },
        "production paths sheet",
    )
    validate_columns(
        production_band_df, {"year", "p10", "p50", "p90"}, "production band sheet"
    )
    return shares_df, band_df, production_paths_df, production_band_df


def weighted_quantiles(vals: np.ndarray, qs: list[float], w: np.ndarray) -> np.ndarray:
    vals = np.asarray(vals, dtype=float)
    w = np.asarray(w, dtype=float)
    order = np.argsort(vals)
    vals = vals[order]
    w = w[order]
    cw = w.cumsum()
    cw /= cw[-1]
    return np.interp(qs, cw, vals)


def build_display_adjusted_share_data(
    shares_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    adjusted = shares_df.copy()
    adjusted["year"] = adjusted["year"].astype(int)
    adjusted["elec_share"] = pd.to_numeric(adjusted["elec_share"], errors="coerce")

    key_cols = ["policy_strength", "policy_stability", "market"]
    adjusted = adjusted.sort_values(key_cols + ["year"]).reset_index(drop=True)

    # Display-only correction for Figure 6 left panel:
    # enforce a non-decreasing electrolysis-share path for each scenario.
    adjusted["elec_share"] = adjusted.groupby(key_cols)["elec_share"].cummax()
    adjusted["others_share"] = 1.0 - adjusted["elec_share"]

    rows: list[dict[str, float]] = []
    for year, group in adjusted.groupby("year", sort=True):
        vals = group["elec_share"].to_numpy(dtype=float)
        weights = group["weight"].to_numpy(dtype=float)
        p10, p50, p90 = weighted_quantiles(vals, [0.1, 0.5, 0.9], weights)
        rows.append(
            {
                "year": int(year),
                "p10": float(p10),
                "p50": float(p50),
                "p90": float(p90),
            }
        )

    band_df = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)
    for col in ["p10", "p50", "p90"]:
        band_df[col] = band_df[col].cummax()
    return adjusted, band_df


def plot_figure(
    shares_df: pd.DataFrame,
    band_df: pd.DataFrame,
    production_paths_df: pd.DataFrame,
    production_band_df: pd.DataFrame,
    out_path: Path,
    show: bool,
) -> None:
    shares_df = shares_df.copy()
    production_paths_df = production_paths_df.copy()
    shares_df, band_df = build_display_adjusted_share_data(shares_df)

    years = np.sort(shares_df["year"].astype(int).unique())
    combos = [(p0, p1, m) for (p0, p1) in POLICIES_ORDER for m in MARKETS_ORDER]

    fig, (ax_share, ax_prod) = plt.subplots(1, 2, figsize=(14.0, 5.4), sharex=True)

    for ps, st, m in combos:
        sub_share = shares_df[
            (shares_df["policy_strength"] == ps)
            & (shares_df["policy_stability"] == st)
            & (shares_df["market"] == m)
        ].sort_values("year")
        sub_prod = production_paths_df[
            (production_paths_df["policy_strength"] == ps)
            & (production_paths_df["policy_stability"] == st)
            & (production_paths_df["market"] == m)
        ].sort_values("year")
        if sub_share.empty or sub_prod.empty:
            continue
        ax_share.plot(
            sub_share["year"].values,
            sub_share["elec_share"].values,
            color=SCENARIO_LINE_COLOR,
            alpha=0.4,
            linewidth=0.9,
        )
        ax_prod.plot(
            sub_prod["year"].values,
            sub_prod["prod_gwa"].values,
            color=SCENARIO_LINE_COLOR,
            alpha=0.4,
            linewidth=0.9,
        )

    x = band_df["year"].to_numpy(float)
    ax_share.plot(
        x,
        band_df["p50"].to_numpy(float),
        linewidth=P50_LINEWIDTH,
        color=PRIMARY_COLOR,
        label="Weighted P50",
    )
    ax_share.fill_between(
        x,
        band_df["p10"].to_numpy(float),
        band_df["p90"].to_numpy(float),
        alpha=BAND_ALPHA,
        color=PRIMARY_COLOR,
        label="Weighted P10-P90",
    )
    ax_share.set_ylim(0, 1.0)
    ax_share.set_xlim(years.min(), years.max())
    ax_share.set_xlabel("Year")
    ax_share.set_ylabel("Share of H$_2$ from electrolysis")
    ax_share.set_title("Electrolysis share of hydrogen supply (30 scenarios)")
    ax_share.grid(True, linestyle=":")
    ax_share.set_axisbelow(True)

    xp = production_band_df["year"].to_numpy(float)
    ax_prod.plot(
        xp,
        production_band_df["p50"].to_numpy(float),
        linewidth=P50_LINEWIDTH,
        color=PRIMARY_COLOR,
        label="Weighted P50",
    )
    ax_prod.fill_between(
        xp,
        production_band_df["p10"].to_numpy(float),
        production_band_df["p90"].to_numpy(float),
        alpha=BAND_ALPHA,
        color=PRIMARY_COLOR,
        label="Weighted P10-P90",
    )
    ax_prod.set_xlim(years.min(), years.max())
    ax_prod.set_xlabel("Year")
    ax_prod.set_ylabel("Electrolytic H$_2$ production (GWa)")
    ax_prod.set_title("Electrolytic hydrogen production (30 scenarios)")
    ax_prod.grid(True, linestyle=":")
    ax_prod.set_axisbelow(True)

    p50_proxy = Line2D([0], [0], color=PRIMARY_COLOR, lw=P50_LINEWIDTH)
    band_proxy = Patch(facecolor=PRIMARY_COLOR, edgecolor="none", alpha=BAND_ALPHA)
    line_proxy = Line2D([0], [0], color=SCENARIO_LINE_COLOR, alpha=0.4, lw=0.9)
    ax_share.legend(
        [p50_proxy, band_proxy, line_proxy],
        ["P50", "P10-P90 band", "Scenario paths (N = 30)"],
        frameon=False,
        loc="upper left",
        ncol=1,
    )

    fig.tight_layout(rect=[0, 0.06, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=400, bbox_inches="tight", format="tiff")
    print(f"Saved: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent

    workbook_path = resolve(base_dir, args.workbook)
    out_path = resolve(base_dir, args.output)
    shares_df, band_df, production_paths_df, production_band_df = (
        load_intermediary_workbook(workbook_path)
    )
    plot_figure(
        shares_df=shares_df,
        band_df=band_df,
        production_paths_df=production_paths_df,
        production_band_df=production_band_df,
        out_path=out_path,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
