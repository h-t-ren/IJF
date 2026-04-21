from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_WORKBOOK = Path("intermediary_data/figure8_intermediary.xlsx")
DEFAULT_OUTPUT = Path("output/figure8.tif")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read figure8 intermediary workbook and reproduce the figure8 chart."
    )
    parser.add_argument(
        "--workbook",
        type=Path,
        default=DEFAULT_WORKBOOK,
        help="Excel workbook containing figure8 intermediary data.",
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


def validate_columns(df: pd.DataFrame, required: set[str], label: str) -> None:
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{label} missing required columns: {sorted(missing)}")


def load_percentile_sheets(
    workbook_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    emissions_df = read_sheet(workbook_path, ["emissions_percentiles"])
    intensity_df = read_sheet(workbook_path, ["intensity_percentiles"])

    validate_columns(
        emissions_df,
        {"year", "p10_mtco2", "p50_mtco2", "p90_mtco2"},
        "emissions percentiles sheet",
    )
    validate_columns(
        intensity_df,
        {"year", "p10_kgco2_per_kgh2", "p50_kgco2_per_kgh2", "p90_kgco2_per_kgh2"},
        "intensity percentiles sheet",
    )

    emissions_df = emissions_df.copy()
    intensity_df = intensity_df.copy()

    numeric_cols_1 = ["year", "p10_mtco2", "p50_mtco2", "p90_mtco2"]
    numeric_cols_2 = [
        "year",
        "p10_kgco2_per_kgh2",
        "p50_kgco2_per_kgh2",
        "p90_kgco2_per_kgh2",
    ]
    for col in numeric_cols_1:
        emissions_df[col] = pd.to_numeric(emissions_df[col], errors="coerce")
    for col in numeric_cols_2:
        intensity_df[col] = pd.to_numeric(intensity_df[col], errors="coerce")

    emissions_df = emissions_df.dropna(subset=numeric_cols_1).sort_values("year")
    intensity_df = intensity_df.dropna(subset=numeric_cols_2).sort_values("year")

    emissions_df["year"] = emissions_df["year"].astype(int)
    intensity_df["year"] = intensity_df["year"].astype(int)
    return emissions_df.reset_index(drop=True), intensity_df.reset_index(drop=True)


def plot_from_intermediary(
    emissions_df: pd.DataFrame,
    intensity_df: pd.DataFrame,
    out_path: Path,
    show: bool,
) -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (10.5, 6.0),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": ":",
            "grid.alpha": 0.4,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
        }
    )

    years = emissions_df["year"].to_numpy()
    p10_co2 = emissions_df["p10_mtco2"].to_numpy(float)
    p50_co2 = emissions_df["p50_mtco2"].to_numpy(float)
    p90_co2 = emissions_df["p90_mtco2"].to_numpy(float)

    p10_h2 = intensity_df["p10_kgco2_per_kgh2"].to_numpy(float)
    p50_h2 = intensity_df["p50_kgco2_per_kgh2"].to_numpy(float)
    p90_h2 = intensity_df["p90_kgco2_per_kgh2"].to_numpy(float)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 8.0), sharex=True)

    (h_median,) = ax1.plot(years, p50_co2, linewidth=2.4)
    median_color = h_median.get_color()
    ax1.fill_between(years, p10_co2, p90_co2, alpha=0.18, linewidth=0)
    ax1.set_title("System CO$_2$ emissions")
    ax1.set_ylabel("MtCO$_2$")
    ax1.set_xlim(years[0], years[-1])

    from matplotlib.lines import Line2D

    legend_handles = [
        Line2D([0], [0], linewidth=2.4, color=median_color, label="P50"),
        Line2D([0], [0], linewidth=8, alpha=0.18, color=median_color, label="P10-P90"),
    ]
    ax1.legend(handles=legend_handles, frameon=False, loc="upper right", ncol=1)

    ax2.plot(years, p50_h2, linewidth=2.4)
    ax2.fill_between(years, p10_h2, p90_h2, alpha=0.18, linewidth=0)
    ax2.set_title("Hydrogen CO$_2$ intensity")
    ax2.set_ylabel("kgCO$_2$ per kg H$_2$")
    ax2.set_xlabel("Year")
    ax2.set_xlim(years[0], years[-1])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(rect=(0.04, 0.04, 0.98, 0.98))
    plt.savefig(out_path, dpi=300, bbox_inches="tight", format="tiff")
    print(f"Saved file: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    workbook_path = resolve(base_dir, args.workbook)
    output_path = resolve(base_dir, args.output)
    emissions_df, intensity_df = load_percentile_sheets(workbook_path)
    plot_from_intermediary(
        emissions_df=emissions_df,
        intensity_df=intensity_df,
        out_path=output_path,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
