"""Plot sensitivity to the coordination price on the revised SF cohorts."""
import argparse
from pathlib import Path

import pandas as pd

from .plotting import plt, save_figure


def main():
    """Export a plot by site count and player count at a selected migration ratio."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/v2/E5/sigma_sensitivity.csv")
    parser.add_argument("--out", default="figures")
    parser.add_argument("--rho", type=float, default=2)
    args = parser.parse_args()
    data = pd.read_csv(Path(args.input))
    data = data[data.rho.eq(args.rho)]
    if data.empty:
        raise ValueError(f"rho={args.rho:g} is missing from the sensitivity sweep")
    fig, axes = plt.subplots(3, 3, figsize=(10, 8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.89, bottom=0.16, hspace=0.38)
    for row, m in enumerate((8, 16, 32)):
        for col, k in enumerate((2, 4, 8)):
            ax = axes[row, col]
            ax.axhline(1, color="#7a858b", linewidth=0.9, linestyle=":", zorder=0)
            condition = data[data.M.eq(m) & data.K.eq(k)]
            for (split, horizon), runs in condition.groupby(["split", "T"]):
                runs = runs.sort_values("sigma")
                ax.plot(runs.sigma, runs.ratio, color={"train": "#b95638", "test": "#215d82"}[split],
                        linestyle="--" if horizon == 30 else "-", marker="o", markersize=3,
                        label=f"{split.title()}, T = {horizon}")
            ax.set_title(f"{m} sites · {k} players", fontsize=10)
            ax.grid(axis="y", alpha=0.2)
    fig.suptitle(f"San Francisco coordination sensitivity · ρ = {args.rho:g}, hard cap 1")
    fig.supylabel("Mean cost ratio (MDP-single / MDP-MMLF)")
    fig.supxlabel("Sync cost coefficient (σ)", y=0.105)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.035),
               ncol=4, frameon=False)
    fig.text(0.5, 0.022, "Ratios divide mean cost units per player per slot. "
             f"n = {data.n.min()} matched concurrent cab groups per setting.", ha="center", fontsize=8)
    save_figure(fig, data, args.out, "fig_e5_sigma_sensitivity")


if __name__ == "__main__":
    main()
