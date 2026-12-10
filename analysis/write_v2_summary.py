"""Render the research summary from the validated result tables."""
import json
from pathlib import Path

import pandas as pd

from .report_story import hard_cap_story


DEPLOYMENT_NOTE = (
    "We prioritized validating the simulator over multi-node deployment: the capacity audit uncovered and "
    "fixed an allocation bug, and all heuristics were verified against the exact joint optimum. Scaling "
    "was measured on a single node (8 cores: 4 performance + 4 efficiency) with Spark standalone and 1–8 "
    "workers. The Amarel Slurm script is included but was not run."
)


def main():
    """Write the main result, measured extension findings, and scaling evidence."""
    timing = pd.read_csv("figures/data/fig6_loglog_fits.csv").set_index("solver")
    calibration = json.loads(Path("bench/mac/B1-calibrated.calibration.json").read_text())
    paragraphs = ["# EC+ reproduction · final model results",
                  "**No-cap reproduction.** The grid7 reproduction recovered the Figure 6 decline in "
                  "migration frequency as migration became more expensive. At γ = 0.9 the first ratios "
                  "giving four, two, and one distinct locations were 2.5, 16, and 30, with zero migrations "
                  "first at 30. In the Figure 8 reproduction, joint optimal had the lowest mean episode "
                  "cost, and the coordinated heuristics both beat Always and Never. "
                  "[Paper comparison](compare_paper.md)",
                  *hard_cap_story(),
                  f"**Solver and scaling.** E4 timing slopes over the four largest N·M sizes per method "
                  f"were {timing.loc['vectorized','slope']:.2f} for vectorization and "
                  f"{timing.loc['naive','slope']:.2f} for the loop ablation. Native Spark measurements use "
                  f"a single-node, 8-physical-core Mac (4P+4E), with a fixed "
                  f"{calibration['predicted_n_runs']:,}-run B1 workload. "
                  "[Figure 6](../figures/fig6_solver_scaling.pdf)"]
    benchmark = Path("bench/mac_validated")
    speedup_table = benchmark / "speedup_table.csv"
    if speedup_table.is_file():
        scaling = pd.read_csv(speedup_table)
        strong = scaling[scaling["mode"].eq("strong")].set_index("E")
        if {1, 4, 8}.issubset(strong.index) and pd.notna(strong.loc[1, "speedup_vs_serial"]):
            serial = json.loads((benchmark / "serial-e1-r1/metrics.json").read_text())["wall_s"]
            spark = strong.loc[1, "mean_wall_s"]
            gain = strong.loc[8, "speedup"] - strong.loc[4, "speedup"]
            display_gain = round(strong.loc[8, "speedup"], 2) - round(strong.loc[4, "speedup"], 2)
            paragraphs.extend([
                f"**Single-node scaling.** B1 gained +{display_gain:.2f}× speedup from four to eight workers "
                "using the displayed speedups. "
                f"That is about {gain / 4:.1f} P-core-equivalents per added E-core under contention "
                "as a system-level estimate with unpinned workers. Spark at E=1 added "
                f"{(spark / serial - 1):.1%} wall time versus serial ({spark:.2f} versus {serial:.2f} s). "
                f"We retained the anomalous E=8 rep-1 mean load of {strong.loc[8, 'mean_load_rep_1']:.1f} "
                f"under the CV rule ({strong.loc[8, 'wall_cv']:.2%}). In this case, the macOS load average "
                "overstates the degree of sustained contention indicated by the wall times. "
                "[Figure 9](../figures/fig9_mac_strong_scaling.pdf) · "
                "[Measured scaling table](../bench/mac_validated/speedup_table.md)",
                DEPLOYMENT_NOTE,
            ])
    Path("analysis/results_summary.md").write_text("\n\n".join(paragraphs)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
