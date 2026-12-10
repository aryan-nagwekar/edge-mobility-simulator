"""Animate concurrent placement policies on a shared observed or clockwise AP path."""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from matplotlib.lines import Line2D

from edgesim.config import RunConfig
from edgesim.simulate import run_episode
from edgesim.topology import grid7, load_npz
from .plotting import plt

STRATEGIES = ("Never", "Always", "Myopic", "MDP-single", "MDP-MMLF", "MDP-Random", "MDP-optimal")


def animate(topology, rows, output, fps, title):
    """Export one shared-path view per strategy, with migrations and cumulative cost."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2))
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.11, top=0.83, wspace=0.18, hspace=0.32)
    position = fig.suptitle("", fontsize=15, y=0.95)
    frames = len(rows[0]["trace"])
    edge = topology.edges
    all_coords = np.vstack((topology.aps, edge))
    limits = all_coords.min(axis=0) - 0.6, all_coords.max(axis=0) + 0.6
    children = []
    for ax, result in zip(axes.flat, rows):
        ax.scatter(topology.aps[:, 1], topology.aps[:, 0], color="#cee0ed", s=8, zorder=0)
        ax.scatter(edge[:, 1], edge[:, 0], facecolors="none", edgecolors="#ad7b45",
                   s=26, marker="s", linewidth=0.8, zorder=1)
        ax.set(xlim=(limits[0][1], limits[1][1]), ylim=(limits[1][0], limits[0][0]),
               aspect="equal", xticks=[], yticks=[])
        ax.set_title(result["strategy"], fontsize=11)
        links = [ax.plot([], [], linewidth=1.3, color="#5b7486", zorder=2)[0]
                 for _ in result["trace"][0]["aps"]]
        player = ax.scatter([], [], color="#205780", s=38, zorder=3)
        host = ax.scatter([], [], color="#a7622c", s=41, marker="s", zorder=4)
        label = ax.text(0.5, -0.09, "", transform=ax.transAxes, ha="center", fontsize=8)
        totals = np.cumsum([row["total_cost"] for row in result["trace"]]) / result["n_players"]
        children.append((result["trace"], links, player, host, label, totals))
    unused = axes.flat[-1]
    unused.axis("off")
    handles = [Line2D([], [], color=color, marker=marker, linestyle="None", label=label)
               for color, marker, label in (("#205780", "o", "Player AP"),
                                             ("#a7622c", "s", "Hosting edge"),
                                             ("#c42f24", "s", "Edge changed this slot"))]
    unused.legend(handles=handles, loc="center", frameon=False, fontsize=9)
    fig.text(0.5, 0.023, "Cumulative model cost units per player. All strategies see the same AP path.",
             ha="center", fontsize=9)

    def update(frame):
        position.set_text(f"{title} · slot {frame + 1}/{frames}")
        for trace, links, client, host, label, totals in children:
            step = trace[frame]
            xy_a, xy_e = topology.aps[step["aps"]][:, ::-1], edge[step["edges"]][:, ::-1]
            client.set_offsets(xy_a)
            host.set_offsets(xy_e)
            host.set_color(["#c42f24" if moved else "#a7622c" for moved in step["migrated"]])
            for link, start, end in zip(links, xy_a, xy_e):
                link.set_data((start[0], end[0]), (start[1], end[1]))
            label.set_text(f"Cost per player  {totals[frame]:.1f}")
        return ()

    movie = FuncAnimation(fig, update, frames=frames, interval=1000/fps)
    if FFMpegWriter.isAvailable() and output.suffix.lower() != ".gif":
        actual = output.with_suffix(".mp4")
        movie.save(actual, writer=FFMpegWriter(fps=fps), dpi=110)
    else:
        actual = output.with_suffix(".gif")
        movie.save(actual, writer=PillowWriter(fps=fps), dpi=90)
    plt.close(fig)
    return actual


def main():
    """Create the grid animation by default, or play one processed SF trace."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="figures/placement_demo.mp4")
    parser.add_argument("--fps", type=int, default=3)
    parser.add_argument("--topology-path")
    parser.add_argument("--trace-split", default="test")
    parser.add_argument("--session-id")
    args = parser.parse_args()
    if args.topology_path:
        topology = load_npz(args.topology_path)
        options = dict(topology=topology.name, topology_path=args.topology_path, mobility="trace",
                       trace_split=args.trace_split, trace_session_id=args.session_id, T=60)
        title = "San Francisco trace"
    else:
        topology = grid7()
        options = dict(topology="grid7", mobility="ring_clockwise", T=25)
        title = "Clockwise grid7 lap"
    rows = [run_episode(RunConfig(strategy=strategy, rho=2, per_slot=True, **options))
            for strategy in STRATEGIES]
    for row in rows:
        if row["status"] != "ok":
            raise ValueError(row["error"])
    assert all([step["aps"] for step in row["trace"]] ==
               [step["aps"] for step in rows[0]["trace"]] for row in rows)
    print(animate(topology, rows, args.output, args.fps, title))


if __name__ == "__main__":
    main()
