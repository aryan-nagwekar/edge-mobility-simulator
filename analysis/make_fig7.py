"""Plot revised SF cost and migration rates by train/test split."""
import pandas as pd

from matplotlib.ticker import NullFormatter

from .plotting import COLORS, plot_intervals, plt, save_figure


def main():
    """Draw the revised 60-slot SF evaluation at 16 sites for one and eight players."""
    old = pd.read_csv("results/E5_revision/breakdown.csv")
    rows = pd.concat([old[old.K.eq(1)], pd.read_csv("results/v2/E5/breakdown.csv")])
    data = rows[
        rows.M.eq(16) & rows["T"].eq(60) & rows.K.isin([1, 8]) &
        rows.metric.isin(["total", "migrations"])].copy()
    fig, axes = plt.subplots(4, 2, figsize=(10, 9.4), sharex=True)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.92, bottom=0.14, hspace=0.43)
    for index, (k, metric) in enumerate(((1, "total"), (1, "migrations"),
                                         (8, "total"), (8, "migrations"))):
        for ax, split in zip(axes[index], ("train", "test")):
            panel = data[data.K.eq(k) & data.metric.eq(metric) & data.split.eq(split)]
            for strategy in COLORS:
                curve = panel[panel.strategy.eq(strategy)].sort_values("rho")
                if not curve.empty:
                    plot_intervals(ax, curve, "rho", strategy)
            ax.set_title(f"{split.title()} · {k} player" + ("s" if k > 1 else ""), fontsize=9)
            if split == "train":
                ax.set_ylabel("Cost units per\nplayer per slot" if metric == "total" else "Migrations per\nplayer per episode")
            ax.set_xscale("symlog", linthresh=0.5)
            ticks = (0, 0.5, 1, 2, 5, 10, 20, 50)
            ax.set_xticks(ticks, labels=[f"{tick:g}" for tick in ticks])
            ax.xaxis.set_minor_formatter(NullFormatter())
    fig.suptitle("San Francisco traces · 16 sites, 60 slots · hard cap 1")
    fig.supxlabel("Migration cost ratio (ρ)", y=0.087)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.032), ncol=6, frameon=False,
               fontsize=8)
    single_n = int(data.loc[data.K.eq(1), "n"].min())
    multi_n = int(data.loc[data.K.eq(8), "n"].min())
    fig.text(0.5, 0.018, f"n = {single_n:,} sessions for K = 1 and {multi_n} shared-window groups for K = 8, per split. "
             "Shading shows 95% intervals.", ha="center", fontsize=8)
    save_figure(fig, data, "figures", "fig7_sf_cost_and_migrations")


if __name__ == "__main__":
    main()
