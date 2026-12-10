"""Plot controlled single-node Mac scaling from recorded measurements."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .load import summarize
from .plotting import plt, save_figure


def validity_note(metadata, mode):
    """Return a short label for residual benchmark screening failures."""
    flags = metadata.get("validity", {}).get(mode, [])
    if not flags:
        return ""
    levels = ", ".join(f"E={e}" for e in flags)
    return f" Thresholds still exceeded at {levels}. See the validity table."


def strong(rows, metadata, output):
    """Export B1 speedup and efficiency with ideal and P-core-only reference lines."""
    profile = rows[rows["mode"].eq("strong")].copy()
    baseline = profile.loc[profile.E.eq(1), "wall_s"].mean()
    profile["speedup"] = baseline / profile.wall_s
    profile["efficiency"] = profile.speedup / profile.E
    speed = summarize(profile, ["E"], "speedup").assign(metric="speedup")
    efficiency = summarize(profile, ["E"], "efficiency").assign(metric="efficiency")
    measured = baseline / profile.groupby("E").wall_s.mean()
    speed["mean"] = speed.E.map(measured)
    efficiency["mean"] = efficiency.E.map(measured) / efficiency.E
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.25, wspace=0.25)
    levels = speed.E.to_numpy()
    tick_labels = [f"{level}\n{metadata['p_cores']}P+{metadata['e_cores']}E cores"
                   if level == 8 and metadata["e_cores"] else str(level) for level in levels]
    p_cores = metadata["p_cores"]
    e_cores = metadata["e_cores"]
    e_weight = ((measured.loc[p_cores + e_cores] - measured.loc[p_cores]) / e_cores
                if e_cores and {p_cores, p_cores + e_cores}.issubset(measured.index) else None)
    if e_weight is not None:
        weighted_ideal = np.minimum(levels, p_cores) + np.maximum(levels - p_cores, 0) * e_weight
    for ax, stats, metric in zip(axes, (speed, efficiency), ("Speedup vs E=1", "Efficiency")):
        ax.plot(stats.E, stats["mean"], marker="o", color="#1d6788", label="Measured")
        ax.fill_between(stats.E, stats.lower, stats.upper, alpha=0.15, color="#1d6788")
        ideal = levels if metric.startswith("Speedup") else np.ones_like(levels)
        ax.plot(levels, ideal, "--", color="#6f7781", label="Ideal")
        if metadata["e_cores"]:
            reference = np.minimum(levels, p_cores)
            if metric == "Efficiency":
                reference = reference / levels
            ax.plot(levels, reference, ":", color="#a04e32", label=f"Ideal using {p_cores} P-cores")
        if e_weight is not None:
            weighted_reference = weighted_ideal if metric.startswith("Speedup") else weighted_ideal / levels
            ax.plot(levels, weighted_reference, "-.", color="#5452a2",
                    label=f"Ideal given {p_cores}P + {e_cores}E at measured E-core weight")
        ax.set(xlabel="Workers (one core each)", ylabel=metric, xticks=levels)
        ax.set_xticklabels(tick_labels)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94),
               ncol=4, frameon=False, fontsize=8)
    fig.suptitle(f"B1 strong scaling · {metadata['platform']}")
    core_note = (f"Measured incremental E-core weight = {e_weight:.2f} P-core-equivalents. "
                 "Workers were not pinned." if e_weight is not None else "Workers were not pinned.")
    fig.text(0.5, 0.083, core_note, ha="center", fontsize=8)
    fig.text(0.5, 0.050, f"n = {speed.n.min()} repetitions per level, 95% t intervals. " +
             ("Speedup uses the mean E=1 wall time." + validity_note(metadata, "strong")), ha="center", fontsize=8)
    serial = rows[rows["mode"].eq("serial")].wall_s
    eight = profile[profile.E.eq(8)]
    eight_first = eight[eight.rep.eq(1)]
    if len(serial) == 1 and len(eight) == 3 and "mean_load_1m" in eight_first:
        overhead = baseline / serial.iloc[0] - 1
        load = eight_first.mean_load_1m.iloc[0]
        cv = eight.wall_s.std() / eight.wall_s.mean()
        fig.text(0.5, 0.017, f"E=1 Spark wall time: {overhead:+.1%} vs serial. "
                 f"E=8 rep 1 mean load: {load:.1f}, retained (wall-time CV {cv:.2%}).",
                 ha="center", fontsize=8)
    save_figure(fig, pd.concat([speed, efficiency]), output, "fig9_mac_strong_scaling")


def weak(rows, metadata, output):
    """Export B2 elapsed seconds per batch against an ideal flat reference."""
    data = summarize(rows[rows["mode"].eq("weak")], ["E"], "wall_s")
    fig, ax = plt.subplots(figsize=(7, 4.4))
    fig.subplots_adjust(bottom=0.22)
    ax.plot(data.E, data["mean"], marker="o", color="#1d6788", label="Measured")
    ax.fill_between(data.E, data.lower, data.upper, alpha=0.15, color="#1d6788")
    ax.axhline(data.loc[data.E.eq(1), "mean"].iloc[0], linestyle="--", color="#6f7781", label="Ideal")
    ax.set(title=f"B2 weak scaling · {metadata['platform']}", xlabel="Workers (one core each)",
           ylabel="Wall time (seconds per batch)", xticks=data.E)
    ax.set_xticklabels([f"{e} · {metadata['p_cores']}P+{metadata['e_cores']}E cores"
                        if e == 8 and metadata["e_cores"] else str(e) for e in data.E])
    ax.legend(frameon=False)
    fig.text(0.5, 0.04, f"400 runs per worker. n = {data.n.min()} repetitions per level, 95% t intervals."
             + validity_note(metadata, "weak"),
             ha="center", fontsize=8)
    save_figure(fig, data, output, "fig10_mac_weak_scaling")


def overhead(rows, metadata, output, pilot=False):
    """Export B3 actual elapsed seconds for the short workload."""
    data = rows[rows["mode"].eq("overhead")].copy()
    fig, ax = plt.subplots(figsize=(7, 4.4))
    fig.subplots_adjust(bottom=0.23)
    labels = [f"{e} workers" + (f" ({metadata['p_cores']}P+{metadata['e_cores']}E cores)"
              if e == 8 and metadata.get("e_cores") else "") + f"\n{layout}"
              for e, layout in zip(data.E, data.layout)]
    bars = ax.bar(labels, data.wall_s, color="#1d6788", width=0.45)
    ax.bar_label(bars, fmt="%.1f s", padding=4)
    ax.set_ylim(0, data.wall_s.max() * 1.22)
    label = "Uncontrolled B3 pilot" if pilot else "B3 short-sweep overhead"
    ax.set(title=f"{label} · {metadata['platform']}",
           ylabel="Wall time (seconds per 50-run batch)")
    caption = "n = 1 measured application per shown layout."
    if pilot:
        caption += " Measured before the controlled AC/idle trials."
    fig.text(0.5, 0.045, caption, ha="center", fontsize=8)
    save_figure(fig, data, output, "fig11_mac_overhead_pilot" if pilot else "fig11_mac_overhead")


def main():
    """Only render a figure when its required measurements are present."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, default=Path("bench/mac_validated"))
    parser.add_argument("--out", default="figures")
    parser.add_argument("--plot-pilot-overhead", action="store_true")
    args = parser.parse_args()
    if args.plot_pilot_overhead:
        pilots = pd.concat([pd.read_csv("bench/mac/results.csv"), pd.read_csv("bench/mac_hash/results.csv")])
        overhead(pilots, {"platform": "single-node, 8 physical cores"}, args.out, pilot=True)
        return
    metadata = json.loads((args.bench / "machine.json").read_text())
    rows = pd.read_csv(args.bench / "results.csv")
    validation = args.bench / "speedup_table.csv"
    if validation.is_file():
        audited = pd.read_csv(validation)
        metadata["validity"] = audited[audited.final_flags.notna()].groupby("mode").E.apply(list).to_dict()
    levels = set(metadata["executors"])
    for mode, render in (("strong", strong), ("weak", weak)):
        current = rows[rows["mode"].eq(mode)].groupby("E").rep.nunique()
        if set(current.index) == levels and current.ge(3).all():
            render(rows, metadata, args.out)
        else:
            print(f"{mode}: {int(current.sum())}/{3 * len(levels)} required repetitions")
    if rows["mode"].eq("overhead").any():
        overhead(rows, metadata, args.out)
    b1 = rows[rows["mode"].eq("strong")]
    if not b1.empty:
        columns = ["platform", "E", "rep", "n_runs", "wall_s", "episode_tasks",
                   "start_load_1m", "task_max_ms", "task_median_ms", "task_max_over_median"]
        b1.reindex(columns=columns).sort_values(["E", "rep"]).to_csv(args.bench / "B1_task_skew.csv", index=False)


if __name__ == "__main__":
    main()
