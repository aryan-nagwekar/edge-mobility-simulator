"""Plot clockwise Fig. 6 migrations and distinct hosting locations."""
import argparse
from pathlib import Path

from .calibration import count_calibration, thresholds
from .load import load_results
from .plotting import plt, save_figure


def make_figure(rows, output):
    """Write the two-panel calibration, exact counts and first-matching ratios."""
    data = count_calibration(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.24, top=0.83, wspace=0.12)
    for ax, measure, label in zip(axes, ("migrations", "locations"),
                                  ("Migrations per lap", "Distinct hosting edges per lap")):
        for gamma, curve in data.groupby("gamma"):
            ax.plot(curve.rho, curve[measure], marker="o", markersize=3, label=f"γ = {gamma:g}")
        ax.set(xscale="symlog", xlabel="Migration-to-transmission cost ratio (ρ)", title=label,
               xticks=[0, 1, 2, 4, 8, 16, 30, 50], ylim=(-0.6, 17), yticks=[0, 1, 2, 4, 8, 12, 16])
        ax.set_xticklabels(["0", "1", "2", "4", "8", "16", "30", "50"])
    for index, level in enumerate((16, 4, 2, 1)):
        axes[1].axhline(level, linestyle=":", color="#686e76", linewidth=0.9, zorder=0,
                        label="EC+ Fig. 6 (locations)" if index == 0 else None)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.052),
               ncol=4, frameon=False)
    fig.suptitle("MDP-single calibration on one clockwise grid7 lap")
    fig.text(0.5, 0.025, "n = 1 deterministic lap per setting.", ha="center", fontsize=8)
    save_figure(fig, data, output, "fig1_migrations_vs_rho")
    thresholds(data).to_csv(Path(output) / "data" / "fig1_calibration_thresholds.csv", index=False)


def main():
    """Load E1 results and export the calibration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/E1.jsonl")
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()
    make_figure(load_results(args.input), args.out)


if __name__ == "__main__":
    main()
