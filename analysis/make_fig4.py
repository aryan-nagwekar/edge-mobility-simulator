"""Plot E3 scaling in total slot cost as the number of players grows."""
from .load import load_results, summarize
from .plotting import COLORS, plot_intervals, plt, save_figure


def main():
    """Export E3 load-off player scaling across topologies and cost ratios."""
    rows = load_results("results/v2/E3/runs.jsonl")
    rows = rows[rows.lambda_load.eq(0)]
    stats = summarize(rows, ["topology", "rho", "strategy", "n_players"], "cost_per_slot")
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.86, bottom=0.22, hspace=0.31)
    for row, topology in enumerate(("grid7", "grid11")):
        for col, rho in enumerate(sorted(stats.rho.unique())):
            ax = axes[row, col]
            data = stats[stats.topology.eq(topology) & stats.rho.eq(rho)]
            for strategy in COLORS:
                line = data[data.strategy.eq(strategy)].sort_values("n_players")
                if not line.empty:
                    plot_intervals(ax, line, "n_players", strategy)
            ax.set_title(f"{topology} · ρ = {rho:g}", fontsize=10)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xticks([1, 2, 4, 8, 16, 32], labels=["1", "2", "4", "8", "16", "32"])
    fig.suptitle("Placement cost as the player count grows")
    fig.supxlabel("Player count", y=0.118)
    fig.supylabel("Total cost per slot across all players (cost units)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.04), ncol=4, frameon=False)
    fig.text(0.5, 0.025, f"Hard cap 4, normalized sync, σ = 0.5. n = {stats.n.min()} paired seeds. Shading shows 95% t intervals.",
             ha="center", fontsize=8)
    save_figure(fig, stats, "figures", "fig4_cost_vs_players")


if __name__ == "__main__":
    main()
