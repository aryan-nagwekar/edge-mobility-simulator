"""Draw paired E1 AP and edge trajectories for each rho."""
import argparse
from pathlib import Path

from edgesim.topology import grid7

from .calibration import biased_comparison, count_calibration
from .load import load_results, slot_table
from .plotting import plt, save_figure


def _path(ax, data, title):
    from matplotlib.patches import Rectangle

    for cells, color in ((grid7().aps, "#e7eef4"), (grid7().edges, "#f2e4cf")):
        for row, col in cells:
            ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1, facecolor=color,
                                   edgecolor="white", zorder=0))
    for prefix, color, marker, label in (("ap", "#21547d", "o", "Player AP"),
                                         ("edge", "#a4441e", "s", "Hosting edge")):
        x, y = data[f"{prefix}_col"], data[f"{prefix}_row"]
        ax.plot(x, y, color=color, marker=marker, markersize=3, linewidth=1.4,
                alpha=0.9, label=label)
        segments = list(dict.fromkeys(zip(x.iloc[:-1], y.iloc[:-1], x.iloc[1:], y.iloc[1:])))
        for x0, y0, x1, y1 in segments:
            if (x0, y0) != (x1, y1):
                middle = ((x0 + x1) / 2, (y0 + y1) / 2)
                ax.annotate("", (middle[0] + 0.14 * (x1 - x0), middle[1] + 0.14 * (y1 - y0)),
                            (middle[0] - 0.14 * (x1 - x0), middle[1] - 0.14 * (y1 - y0)),
                            arrowprops={"arrowstyle": "->", "color": color, "lw": 0.9})
        ax.scatter(x.iloc[0], y.iloc[0], facecolors="white", edgecolors=color,
                   marker=marker, s=64, linewidth=1.4, zorder=4)
        ax.scatter(x.iloc[-1], y.iloc[-1], color=color, marker="+", s=66, zorder=5)
    ax.set(aspect="equal", xlim=(-0.5, 6.5), ylim=(6.5, -0.5), xticks=range(7), yticks=range(7),
           xlabel="Grid column (cell)", ylabel="Grid row (cell)", title=title)


def make_figures(rows, output):
    """Write a two-panel path figure and slot-coordinate CSV for each rho."""
    samples, comparison = biased_comparison(rows, count_calibration(rows))
    selection = rows[(rows.strategy == "MDP-single") & (rows.gamma == 0.9) & (rows.seed == 0)]
    slots = slot_table(selection, ["mobility", "rho", "gamma", "seed"])
    topology = grid7()
    for field, id_field, xy in (("ap", "aps", topology.aps), ("edge", "edges", topology.edges)):
        slots[field + "_id"] = slots[id_field].map(lambda ids: ids[0])
        slots[[field + "_row", field + "_col"]] = xy[slots[field + "_id"].to_numpy()]
    columns = ["rho", "gamma", "mobility", "seed", "slot",
               "ap_id", "ap_row", "ap_col", "edge_id", "edge_row", "edge_col"]
    for rho, data in slots.groupby("rho"):
        figure, axes = plt.subplots(1, 2, figsize=(7, 4.1))
        figure.subplots_adjust(left=0.09, right=0.97, bottom=0.24, top=0.83, wspace=0.35)
        for ax, (mobility, label) in zip(axes, (("ring_clockwise", "Clockwise"),
                                               ("ring_biased", "Biased ring"))):
            panel = data[data.mobility == mobility].sort_values("slot")
            visits = panel.edge_id.to_numpy()
            migrations = (visits[1:] != visits[:-1]).sum()
            _path(ax, panel, f"{label} · {migrations} migrations")
        calibrated = rho == samples.rho.iloc[0] and samples.gamma.iloc[0] == 0.9
        label = "Fig. 6d comparison" if calibrated else "MDP-single placement"
        figure.suptitle(f"{label} · ρ = {rho:g}, γ = 0.9")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.06),
                      ncol=2, frameon=False)
        figure.text(0.5, 0.025, "n = 1 path per panel (seed 0). Open marker = start; + = finish.",
                    ha="center", fontsize=8)
        name = f"fig2_paths_rho_{rho:g}"
        save_figure(figure, data[columns], output, name)
        if calibrated:
            for suffix in ("pdf", "png"):
                path = Path(output)
                (path / f"fig2_fig6d_calibrated.{suffix}").write_bytes(
                    (path / f"{name}.{suffix}").read_bytes())
            data[columns].to_csv(Path(output) / "data" / "fig2_fig6d_calibrated.csv", index=False)
    comparison.to_csv(Path(output) / "data" / "fig2_fig6d_migrations.csv", index=False)


def main():
    """Load E1 and export the path panels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/E1.jsonl")
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()
    make_figures(load_results(args.input), args.out)


if __name__ == "__main__":
    main()
