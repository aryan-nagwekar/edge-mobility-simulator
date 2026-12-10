"""Plot E3 paired MMLF cost gaps to independent and exact optimal placement."""
import pandas as pd

from .load import load_results, summarize
from .plotting import plt, save_figure


def main():
    """Export paired gap intervals using load-off E3 policies."""
    rows = load_results("results/v2/E3/runs.jsonl")
    rows = rows[rows.lambda_load.eq(0)].copy()
    rows["cost"] = rows.cost_per_slot / rows.n_players
    keys = ["topology", "rho", "n_players", "seed", "path_seed"]
    wide = rows.pivot(index=keys, columns="strategy", values="cost")
    values = []
    for reference in ("MDP-optimal", "MDP-single"):
        difference = (wide["MDP-MMLF"] - wide[reference]).dropna().rename("gap").reset_index()
        if reference == "MDP-optimal":
            difference = difference[difference.n_players.eq(2)]
        values.append(summarize(difference, keys[:3], "gap").assign(reference=reference))
    data = pd.concat(values)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.25, top=0.83, wspace=0.24)
    for ax, reference in zip(axes, ("MDP-optimal", "MDP-single")):
        selected = data[data.reference.eq(reference)]
        key = "topology" if reference == "MDP-optimal" else ["topology", "rho"]
        for group, curve in selected.groupby(key):
            topology, rho = (group, None) if reference == "MDP-optimal" else group
            x = curve.rho if reference == "MDP-optimal" else curve.n_players
            color = "#216180" if topology == "grid7" else "#ac573c"
            if reference == "MDP-single":
                ax.set_xscale("log", base=2)
                ax.set_xticks((1, 2, 4, 8, 16, 32), labels=("1", "2", "4", "8", "16", "32"))
            style = "-" if reference == "MDP-optimal" or rho == 2 else ":" if rho == 0.5 else "--"
            label = topology if reference == "MDP-optimal" else f"{topology}, ρ = {rho:g}"
            ax.plot(x, curve["mean"], marker="o", ms=3, color=color, linestyle=style, label=label)
            ax.fill_between(x, curve.lower, curve.upper, color=color, alpha=0.12)
        ax.axhline(0, color="#747e83", lw=0.8)
        ax.set_title(f"MMLF − {reference}" + (" · 2 players" if reference == "MDP-optimal" else ""))
        ax.set_xlabel("Migration cost ratio (ρ)" if reference == "MDP-optimal" else "Player count")
        ax.legend(fontsize=7, ncol=2, loc="best", frameon=False)
    fig.suptitle("Paired differences in placement cost")
    fig.supylabel("Cost difference (units per player per slot)", x=0.012)
    fig.text(0.5, 0.045, f"Negative values favor MMLF. n = {data.n.min()} paired seeds. "
             "Shading shows 95% t intervals.", ha="center", fontsize=8)
    save_figure(fig, data, "figures", "fig5_paired_mmlf_gaps")


if __name__ == "__main__":
    main()
