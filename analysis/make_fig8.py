"""Plot lowest observed mean-cost strategies in the E6 cost-ratio grid."""
import matplotlib.colors as mpl_colors
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from .load import load_results
from .plotting import COLORS, plt, save_figure
from scipy.stats import t


def main():
    """Export E6 winners and the paired 95% interval against each runner-up."""
    rows = load_results("results/v2/E6/parquet")
    rows["player_cost"] = rows.cost_per_slot / rows.n_players
    groups = ["topology", "beta_dist", "rho", "sigma"]
    records = []
    for key, group in rows.groupby(groups):
        wide = group.pivot(index=["seed", "path_seed"], columns="strategy", values="player_cost")
        if wide.isna().any(axis=None):
            raise ValueError("E6 strategies must share the same paths")
        means = wide.mean().sort_values()
        winner, runner_up = means.index[:2]
        diff = wide[runner_up] - wide[winner]
        margin = t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
        records.append(dict(zip(groups, key), winner=winner, runner_up=runner_up, n=len(diff),
                            winner_mean=means[winner], runner_up_mean=means[runner_up],
                            paired_lower=diff.mean() - margin, paired_upper=diff.mean() + margin,
                            units="cost units per player per slot"))
    data = pd.DataFrame(records)
    names = [name for name in COLORS if name in set(data.winner)]
    index = {name: i for i, name in enumerate(names)}
    cmap = mpl_colors.ListedColormap([COLORS[name] for name in names])
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.83, bottom=0.24, hspace=0.34)
    for row, (topology, title) in enumerate((("grid7", "Grid7"), ("sf_map", "San Francisco"))):
        for col, beta in enumerate((0, 0.5)):
            subset = data[data.topology.eq(topology) & data.beta_dist.eq(beta)]
            grid = subset.pivot(index="sigma", columns="rho", values="winner")
            matrix = grid.map(index.get) if hasattr(grid, "map") else grid.applymap(index.get)
            ax = axes[row, col]
            ax.imshow(matrix.to_numpy(dtype=int), aspect="auto", origin="lower", cmap=cmap,
                      vmin=-0.5, vmax=len(names)-0.5, interpolation="nearest")
            for yi, sigma in enumerate(grid.index):
                for xi, rho in enumerate(grid.columns):
                    cell = subset[subset.sigma.eq(sigma) & subset.rho.eq(rho)].iloc[0]
                    if cell.paired_lower <= 0:
                        ax.plot(xi, yi, "w.", ms=3)
            ticks = np.arange(0, len(grid.columns), 4)
            ax.set_xticks(ticks, labels=[f"{grid.columns[i]:.2g}" for i in ticks])
            ax.set_yticks(range(len(grid.index)), labels=[f"{s:g}" for s in grid.index])
            ax.set_title(f"{title} · distance migration price {beta:g}", fontsize=9)
    fig.suptitle("Lowest observed mean cost · hard cap 1, normalized sync")
    fig.supxlabel("Migration cost ratio (ρ), log-spaced", y=0.14)
    fig.supylabel("Sync cost coefficient (σ)")
    fig.legend(handles=[Patch(color=COLORS[name], label=name) for name in names],
               loc="lower center", bbox_to_anchor=(0.5, 0.055), ncol=len(names), frameon=False, fontsize=8)
    fig.text(0.5, 0.025, f"Cost units per player per slot, n = {data.n.min()} paired seeds. "
             "Dots mark pointwise 95% runner-up intervals that include zero.", ha="center", fontsize=8)
    save_figure(fig, data, "figures", "fig8_cost_ratio_heatmap")


if __name__ == "__main__":
    main()
