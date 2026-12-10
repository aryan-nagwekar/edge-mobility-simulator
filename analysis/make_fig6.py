"""Plot E4 solver wall time and convergence iterations by AP count."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

from .load import load_results
from .plotting import plt, save_figure


def make_figure(rows):
    """Export the timing table and two panels with one solve per plotted point."""
    columns = ["topology", "n_aps", "n_edges", "solver", "solver_time_s", "solver_iters"]
    data = rows[columns].copy()
    data["state_count_N_times_M"] = data.n_aps * data.n_edges
    slopes = []
    for method, samples in data.groupby("solver"):
        samples = samples.nlargest(4, "state_count_N_times_M")
        x = np.log10(samples.state_count_N_times_M)
        y = np.log10(samples.solver_time_s)
        slope, intercept = np.polyfit(x, y, 1)
        residual = y - (intercept + slope * x)
        slopes.append(dict(solver=method, slope=slope, intercept_log10=intercept,
                           n=len(x), r_squared=1 - (residual ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                           first_state_count=int(samples.state_count_N_times_M.min()),
                           last_state_count=int(samples.state_count_N_times_M.max())))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    fig.subplots_adjust(left=0.085, right=0.98, top=0.83, bottom=0.24, wspace=0.26)
    for ax, metric, title in zip(axes, ("solver_time_s", "solver_iters"),
                                 ("Solve wall time (s)", "Value-iteration steps")):
        for kind, selection in (("Ring grid", data.topology.ne("grid_full")),
                                ("Full grid", data.topology.eq("grid_full"))):
            for solver, curve in data[selection].groupby("solver"):
                curve = curve.sort_values("state_count_N_times_M")
                ax.plot(curve.state_count_N_times_M, curve[metric], marker="o",
                        color="#235b79" if kind == "Ring grid" else "#a95136",
                        linestyle="-" if solver == "vectorized" else "--", label=f"{kind} · {solver}")
        ax.set(xscale="log", xlabel="State count (N × M)", ylabel=title)
        ticks = (400, 1000, 3000, 10000, 20000)
        ax.set_xticks(ticks, labels=[str(tick) for tick in ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=0.18)
        if metric == "solver_time_s":
            ax.set_yscale("log")
            for fit, color in zip(slopes, ("#292d30", "#66747d")):
                scale = np.geomspace(fit["first_state_count"], fit["last_state_count"], 80)
                ax.plot(scale, 10 ** fit["intercept_log10"] * scale ** fit["slope"],
                        color=color, linestyle=":", lw=1.25,
                        label=f"{fit['solver']} fit · slope {fit['slope']:.2f}")
    fig.suptitle("Solver cost and convergence by topology size")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.062), ncol=4, frameon=False,
               fontsize=8)
    fig.text(0.5, 0.035, "n = 1 laptop solve per topology and method. Fits use the four largest state counts per method.",
             ha="center", fontsize=8)
    save_figure(fig, data, "figures", "fig6_solver_scaling")
    index = ["topology", "n_aps", "n_edges"]
    comparison = data.pivot(index=index, columns="solver", values=["solver_time_s", "solver_iters"])
    comparison.columns = ["_".join(col) for col in comparison.columns]
    comparison["naive_over_vectorized"] = comparison.solver_time_s_naive / comparison.solver_time_s_vectorized
    table = comparison.sort_index(level="n_aps").reset_index()
    table.insert(3, "state_count_N_times_M", table.n_aps * table.n_edges)
    table.to_csv(Path("figures/data/fig6_timing_table.csv"), index=False)
    pd.DataFrame(slopes).to_csv(Path("figures/data/fig6_loglog_fits.csv"), index=False)


def main():
    """Export the E4 timing figures and comparison table."""
    make_figure(load_results("results/E4_local.jsonl"))


if __name__ == "__main__":
    main()
