"""Consistent styling and exports for research figures."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


COLORS = {
    "Never": "#4e5664", "Always": "#b35626", "Myopic": "#996993",
    "MDP-single": "#287888", "MDP-optimal": "#1b4485", "MDP-Random": "#99720f",
    "MDP-MMLF": "#2e7644",
}


def save_figure(fig, frame, output, name):
    """Write the plotted table alongside PDF and 300-dpi PNG versions."""
    output = Path(output)
    (output / "data").mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "data" / f"{name}.csv", index=False)
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight", pad_inches=0.15)
    fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_intervals(ax, data, x, strategy):
    """Plot mean values and their available 95% intervals on the given axis."""
    color = COLORS[strategy]
    ax.plot(data[x], data["mean"], color=color, label=strategy)
    if data["lower"].notna().any():
        ax.fill_between(data[x], data["lower"], data["upper"], color=color, alpha=0.13)
