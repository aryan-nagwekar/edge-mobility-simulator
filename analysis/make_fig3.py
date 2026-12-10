"""Plot E2 per-slot and cumulative episode costs."""
import argparse
from pathlib import Path

from .load import load_results, paired_differences, slot_table, summarize
from .plotting import COLORS, plot_intervals, plt, save_figure


def episode_summary(rows):
    """Return cost intervals, migration means and paired cost gaps for all E2 strategies."""
    totals = summarize(rows, ["strategy"], "total_cost").sort_values("mean")
    gaps = paired_differences(rows, "total_cost", "MDP-optimal").rename(
        columns={key: "gap_" + key for key in ("mean", "lower", "upper")})
    totals = totals.merge(gaps[["strategy", "gap_mean", "gap_lower", "gap_upper"]],
                          how="left", on="strategy")
    totals[["gap_mean", "gap_lower", "gap_upper"]] = totals[
        ["gap_mean", "gap_lower", "gap_upper"]].fillna(0)
    return totals.merge(rows.groupby("strategy").n_migrations.mean().rename("mean_migrations"),
                        on="strategy")


def make_figures(rows, output):
    """Export cost over time, total-cost bars, and paired gaps to MDP-optimal."""
    slots = slot_table(rows, ["strategy", "seed", "path_seed"])
    stats = summarize(slots, ["strategy", "slot"], "total_cost")
    figure, ax = plt.subplots(figsize=(9.5, 4.6))
    figure.subplots_adjust(bottom=0.29, left=0.085, right=0.99)
    for strategy in COLORS:
        plot_intervals(ax, stats[stats.strategy == strategy], "slot", strategy)
    ax.set(title="Two-player cost over time", xlabel="Time slot", ylabel="Total cost per slot (cost units)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)
    figure.text(0.5, 0.025, f"n = {stats.n.min()} paired mobility seeds. Shading shows pointwise 95% t intervals.",
                ha="center", fontsize=8)
    save_figure(figure, stats, output, "fig3_cost_over_time")

    totals = episode_summary(rows)
    figure, ax = plt.subplots(figsize=(8, 4.6))
    figure.subplots_adjust(left=0.20, right=0.98, bottom=0.20)
    ax.barh(totals.strategy, totals["mean"], color=[COLORS[name] for name in totals.strategy],
            xerr=totals.upper - totals["mean"], capsize=3)
    ax.invert_yaxis()
    ax.set(title="Two-player episode cost", xlabel="Total episode cost (cost units)")
    figure.text(0.5, 0.035, f"n = {totals.n.min()} paired mobility seeds. Error bars show 95% t intervals.",
                ha="center", fontsize=8)
    save_figure(figure, totals, output, "fig3_total_cost")
    figure, ax = plt.subplots(figsize=(10, 3.25))
    ax.axis("off")
    cells = [[row.strategy, f"{row.mean:.2f} [{row.lower:.2f}, {row.upper:.2f}]",
              f"{row.mean_migrations:.2f}",
              f"{row.gap_mean:+.2f} [{row.gap_lower:+.2f}, {row.gap_upper:+.2f}]"]
             for row in totals.itertuples()]
    table = ax.table(cellText=cells, colLabels=["Strategy", "Mean cost [95% CI]",
                    "Mean migrations", "Paired cost gap [95% CI]"], cellLoc="left",
                     colLoc="left", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.18, 1.55)
    for (i, j), cell in table.get_celld().items():
        cell.set_linewidth(0)
        cell.set_facecolor("#dde8f1" if not i else ("#f1f5f8" if i % 2 else "white"))
    ax.set_title("Figure 3 · Episode results by strategy", pad=10)
    figure.text(0.5, 0.018, f"n = {totals.n.min()} paired mobility seeds. "
                "Costs and gaps versus MDP-optimal are in model cost units.",
                ha="center", fontsize=8)
    save_figure(figure, totals, output, "fig3_episode_summary")
    paired = paired_differences(rows, "total_cost", "MDP-optimal")
    paired.to_csv(Path(output) / "data" / "fig3_paired_cost_gaps.csv", index=False)


def main():
    """Load E2 and export both cost figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/E2.jsonl")
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()
    make_figures(load_results(args.input), args.out)


if __name__ == "__main__":
    main()
