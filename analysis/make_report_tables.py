"""Render source-backed E3 and exact joint-optimum tables for the report pack."""
from pathlib import Path

import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from .plotting import plt


def table_page(title, subtitle, headers, rows, widths, height, row_height=0.36):
    """Give each body row the same height across pages."""
    width = sum(widths)
    fig = plt.figure(figsize=(width, height), facecolor="white")
    fig.text(0.035, 1 - 0.36 / height, title, fontsize=18, weight="bold", color="#20344a")
    fig.text(0.035, 1 - 0.65 / height, subtitle, fontsize=9, color="#445462")
    ax = fig.add_axes([0.035, 0.06, 0.93, 0.94 - 0.84 / height])
    ax.axis("off")
    body_height = row_height * (len(rows) + 1) / (height * ax.get_position().height)
    table = ax.table(cellText=rows, colLabels=headers, colWidths=[item / width for item in widths],
                     cellLoc="center", bbox=(0, 1 - body_height, 1, body_height))
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    for (row, _), cell in table.get_celld().items():
        cell.set_linewidth(0.45)
        cell.set_edgecolor("#d8e2eb")
        cell.get_text().set_color("#20344a")
        if row == 0:
            cell.set_facecolor("#e1ecf5")
            cell.get_text().set_weight("bold")
        elif row % 2:
            cell.set_facecolor("#f5f8fb")
    return fig


def e3_tables(output):
    keys = ["topology", "n_players", "rho", "sigma", "cap"]
    paired = pd.read_csv("results/v2/E3/paired_cost.csv").set_index(keys + ["contrast"])
    peak = pd.read_csv("results/v2/E3/peak_occupancy.csv").set_index(keys + ["strategy"])
    infeasible = pd.read_csv("results/v2/E3/infeasible_settings.csv").set_index(keys)
    strategies = ["Never", "Always", "Myopic", "MDP-single", "MDP-MMLF", "MDP-Random"]
    with PdfPages(output / "table_e3_hard_capacity.pdf") as pdf:
        for (topology, players), group in paired.groupby(level=keys[:2]):
            rows = []
            for rho in sorted(group.index.get_level_values("rho").unique()):
                for sigma in sorted(group.index.get_level_values("sigma").unique()):
                    for cap in (1, 2, 4):
                        key = (topology, players, rho, sigma, cap)
                        setting = [f"{rho:g}", f"{sigma:g}", str(cap)]
                        if key in infeasible.index:
                            rows.append(setting + ["Infeasible", "Infeasible"] + ["—"] * 7)
                            continue
                        contrasts = []
                        for baseline in ("MDP-Random", "MDP-single"):
                            datum = paired.loc[(*key, "MDP-MMLF−" + baseline)]
                            contrasts.append(f"{datum['mean']:+.4f} [{datum.lower:+.4f}, {datum.upper:+.4f}]")
                        peaks = [str(peak.loc[(*key, strategy), "peak_max_players_per_edge"])
                                 for strategy in strategies]
                        overflow = peak.loc[(*key, "Never"), "overflow_rate"]
                        rows.append(setting + contrasts + peaks + [f"{overflow:.1%}"])
            fig = table_page(
                f"E3 · {topology}, {players} players · hard-cap extension",
                "n = 30 matched seeds per feasible setting. Gap [paired 95% CI] in cost units/player/slot. "
                "Strategy columns show peak players on one edge.",
                ["ρ", "σ", "Cap", "MMLF − Random", "MMLF − single", "Never", "Always", "Myopic",
                 "MDP-single", "MMLF", "Random", "Never overflow"],
                rows, [0.43, 0.43, 0.45, 2.46, 2.46, 0.72, 0.72, 0.72, 0.92, 0.72, 0.72, 1.34], 8.3,
            )
            pdf.savefig(fig)
            fig.savefig(output / f"table_e3_{topology}_k{players}.png", dpi=180)
            plt.close(fig)


def joint_table(output):
    data = pd.read_csv("results/capacity_audit/grid7_joint.csv")
    strategies = ["MDP-optimal", "MDP-MMLF", "MDP-Random", "MDP-single"]
    rows = []
    for (rho, sigma), group in data.groupby(["rho", "sigma"]):
        scores = group.set_index("strategy")
        rows.append([f"{rho:g}", f"{sigma:g}"] + [
            f"{scores.loc[name, 'exact_discounted_cost_per_player']:.3f} / "
            f"{scores.loc[name, 'simulated_discounted_cost_per_player']:.3f}" for name in strategies])
    fig = table_page(
        "Joint optimum · grid7, two players, hard cap 1",
        "Exact / simulated mean discounted cost units per player. n = 4,096 paired simulated episodes per setting.",
        ["ρ", "σ", *strategies], rows, [0.55, 0.55, 2.2, 2.2, 2.2, 2.2], 4.9,
    )
    for extension in ("pdf", "png"):
        fig.savefig(output / f"table_joint_optimum.{extension}", dpi=180)
    plt.close(fig)


def main():
    output = Path("report_pack/figures")
    output.mkdir(parents=True, exist_ok=True)
    e3_tables(output)
    joint_table(output)


if __name__ == "__main__":
    main()
