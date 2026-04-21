from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle


DEFAULT_WORKBOOK = Path("intermediary_data/figure7_intermediary.xlsx")
DEFAULT_OUTPUT = Path("output/figure7.tif")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read figure7 intermediary workbook and reproduce the figure7 heatmap."
    )
    parser.add_argument(
        "--workbook",
        type=Path,
        default=DEFAULT_WORKBOOK,
        help="Excel workbook containing figure7 intermediary data.",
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


def load_heatmap_matrix(
    workbook_path: Path,
) -> tuple[np.ndarray, list[str], list[str]]:
    matrix_df = read_sheet(workbook_path, ["heatmap_matrix"])
    if "policy_scenario" not in matrix_df.columns:
        raise ValueError("heatmap_matrix sheet missing policy_scenario column")

    matrix_df = matrix_df.copy()
    matrix_df["policy_scenario"] = matrix_df["policy_scenario"].astype(str)
    policy_labels = matrix_df["policy_scenario"].tolist()
    market_labels = [str(col) for col in matrix_df.columns if col != "policy_scenario"]
    z = matrix_df[market_labels].to_numpy(dtype=float)
    return z, policy_labels, market_labels


def render_turning_year_heatmap(
    workbook_path: Path,
    out_tif: Path,
    show: bool,
) -> None:
    z, policy_labels, markets_order = load_heatmap_matrix(workbook_path)

    vmin, vmax = 2035, 2060
    cmap = plt.get_cmap("viridis")

    fig, ax = plt.subplots(figsize=(10.2, 5.6))
    im = ax.imshow(z, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower", aspect="auto")

    ax.set_xticks(np.arange(-0.5, len(markets_order), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(policy_labels), 1), minor=True)
    ax.grid(which="minor", color="#CCCCCC", linestyle="-", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)

    pol_labels = [label.replace("-", "_").lower() for label in policy_labels]
    mkt_labels = [m.lower() for m in markets_order]
    ax.set_yticks(np.arange(len(policy_labels)))
    ax.set_yticklabels(pol_labels)
    ax.set_xticks(np.arange(len(markets_order)))
    ax.set_xticklabels(mkt_labels)

    for i in range(len(policy_labels)):
        for j in range(len(markets_order)):
            val = z[i, j]
            if np.isnan(val):
                rect = Rectangle(
                    (j - 0.5, i - 0.5),
                    1,
                    1,
                    facecolor="#D9D9D9",
                    edgecolor="#666666",
                    hatch="///",
                    linewidth=1.0,
                )
                ax.add_patch(rect)
                ax.text(
                    j,
                    i,
                    "N/A",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="#222222",
                )
            else:
                mid = (vmin + vmax) / 2.0
                txt_color = "white" if val <= mid else "black"
                ax.text(
                    j,
                    i,
                    f"{int(val)}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=txt_color,
                )

    ax.set_xlabel("Fuel-price scenarios")
    ax.set_ylabel("Carbon policy scenarios")

    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label("Turning year (electrolytic hydrogen)")
    cbar.set_ticks([2035, 2040, 2045, 2050, 2055, 2060])
    cbar.ax.tick_params(length=6, width=1.2)
    for lbl in cbar.ax.get_yticklabels():
        if lbl.get_text() in {"2045", "2050"}:
            lbl.set_fontweight("bold")

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_tif, dpi=300, bbox_inches="tight", format="tiff")
    print(f"Saved: {out_tif}")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    workbook_path = resolve(base_dir, args.workbook)
    output_path = resolve(base_dir, args.output)
    render_turning_year_heatmap(workbook_path, output_path, show=not args.no_show)


if __name__ == "__main__":
    main()
