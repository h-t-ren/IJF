from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


COL_GREY = "#999999"
COL_CCS = "#009E73"
COL_ELEC = "#0072B2"
BAR_EDGE = "#333333"
ERR_COL = "#1A1A1A"

DEFAULT_WORKBOOK = Path("intermediary_data/figure5_intermediary.xlsx")
DEFAULT_SHEET = "summary_long"
DEFAULT_OUTPUT = Path("output/figure5.tif")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read figure5 intermediary workbook and reproduce the figure5 chart."
    )
    parser.add_argument(
        "--workbook",
        type=Path,
        default=DEFAULT_WORKBOOK,
        help="Excel workbook containing figure5 intermediary data.",
    )
    parser.add_argument(
        "--sheet",
        default=DEFAULT_SHEET,
        help="Sheet name containing the long-form summary data.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output tif path.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display the figure window.",
    )
    return parser.parse_args()


def resolve(base_dir: Path, path: Path) -> Path:
    return path if path.is_absolute() else base_dir / path


def load_summary_from_workbook(workbook_path: Path, sheet_name: str) -> pd.DataFrame:
    if not workbook_path.exists():
        raise FileNotFoundError(f"Input workbook not found: {workbook_path}")

    df = pd.read_excel(workbook_path, sheet_name=sheet_name)
    required = {"Scenario", "Year", "Category", "P10", "P50", "P90"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns in {workbook_path.name}/{sheet_name}: {sorted(missing)}"
        )

    df = df.copy()
    df["Scenario"] = df["Scenario"].astype(str)
    df["Category"] = df["Category"].astype(str)
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    for col in ["P10", "P50", "P90"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Year", "P10", "P50", "P90"]).reset_index(drop=True)
    df["Year"] = df["Year"].astype(int)
    return df


def plot_panel(df_summary: pd.DataFrame, tif_path: Path, show: bool) -> None:
    years_sel = [2025, 2030, 2040, 2050, 2060]
    categories = ["Grey_share", "Fossil_CCS_share", "Electrolysis_share"]
    labels = ["Grey (Fossil, no CCS)", "Fossil + CCS", "Electrolysis"]
    colors = [COL_GREY, COL_ELEC, COL_CCS]

    preferred_order = [
        "High–Steady",
        "High–Transitional",
        "Baseline–Steady",
        "Baseline–Transitional",
        "Low–Steady",
        "Low–Transitional",
    ]
    scen_unique = list(df_summary["Scenario"].unique())
    order = [s for s in preferred_order if s in scen_unique]
    order += [s for s in sorted(scen_unique) if s not in order]
    order = order[:6]

    fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(12.0, 10.0), sharey=True)
    axes = axes.flatten()

    x = pd.Index(range(len(years_sel)), dtype=int).to_numpy()
    width = 0.22
    offsets = [-width, 0.0, width]

    for i, scen in enumerate(order):
        ax = axes[i]
        sub = df_summary[
            (df_summary["Scenario"] == scen) & (df_summary["Year"].isin(years_sel))
        ]

        p10 = pd.DataFrame(index=years_sel, columns=categories, dtype=float)
        p50 = pd.DataFrame(index=years_sel, columns=categories, dtype=float)
        p90 = pd.DataFrame(index=years_sel, columns=categories, dtype=float)

        for yr in years_sel:
            sub_y = sub[sub["Year"] == yr]
            for cat in categories:
                row = sub_y[sub_y["Category"] == cat]
                if row.empty:
                    continue
                p10.loc[yr, cat] = float(row.iloc[0]["P10"])
                p50.loc[yr, cat] = float(row.iloc[0]["P50"])
                p90.loc[yr, cat] = float(row.iloc[0]["P90"])

        ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
        ax.set_axisbelow(True)

        for ci, (label, color) in enumerate(zip(labels, colors)):
            centers = x + offsets[ci]
            p10_vals = p10[categories[ci]].to_numpy(dtype=float)
            p50_vals = p50[categories[ci]].to_numpy(dtype=float)
            p90_vals = p90[categories[ci]].to_numpy(dtype=float)
            lower = p50_vals - p10_vals
            upper = p90_vals - p50_vals

            ax.bar(
                centers,
                p50_vals,
                width,
                label=label,
                color=color,
                edgecolor=BAR_EDGE,
                linewidth=0.7,
                alpha=0.95,
                zorder=2,
            )
            ax.errorbar(
                centers,
                p50_vals,
                yerr=[lower, upper],
                fmt="none",
                ecolor=ERR_COL,
                elinewidth=1.6,
                capsize=4,
                capthick=1.6,
                zorder=5,
            )

        ax.set_xticks(x)
        ax.set_xticklabels([str(y) for y in years_sel])
        ax.set_ylim(0, 1.0)
        if i % 2 == 0:
            ax.set_ylabel("Share of Hydrogen production")
        ax.set_title(scen)

    for j in range(len(order), 6):
        fig.delaxes(axes[j])

    handles = [
        Patch(facecolor=COL_GREY, edgecolor=BAR_EDGE, label="Grey (Fossil, no CCS)"),
        Patch(facecolor=COL_ELEC, edgecolor=BAR_EDGE, label="Fossil + CCS"),
        Patch(facecolor=COL_CCS, edgecolor=BAR_EDGE, label="Electrolytic hydrogen"),
        Line2D(
            [0],
            [0],
            color=ERR_COL,
            lw=1.6,
            label="P10–P90 range across fuel prices scenarios",
        ),
    ]
    leg = fig.legend(
        handles=handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.6,
        bbox_to_anchor=(0.5, 0.985),
    )

    fig.tight_layout(rect=(0.04, 0.06, 0.96, 0.94))
    tif_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        tif_path,
        dpi=300,
        bbox_inches="tight",
        bbox_extra_artists=(leg,),
        format="tiff",
    )
    print(f"Saved panel figure: {tif_path}")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    workbook_path = resolve(base_dir, args.workbook)
    output_path = resolve(base_dir, args.output)

    df_summary = load_summary_from_workbook(workbook_path, args.sheet)
    plot_panel(df_summary, output_path, show=not args.no_show)


if __name__ == "__main__":
    main()
