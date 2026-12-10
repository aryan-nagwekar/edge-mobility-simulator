"""Derive the research conclusions shared by the paper comparison and summary."""
import json
from pathlib import Path

import pandas as pd


def hard_cap_story(revision="results/v2/E5"):
    """Return the hard-cap findings, low-rho explanation, and short v1 note."""
    e3 = pd.read_csv("results/v2/E3/paired_cost.csv")
    order = e3[e3.contrast.eq("MDP-MMLF−MDP-Random")]
    ties = order.conclusion.eq("no significant difference").sum()
    joint = pd.read_csv("results/capacity_audit/grid7_joint.csv")
    exact = joint.pivot(index=["rho", "sigma"], columns="strategy", values="exact_discounted_cost_per_player")
    heuristic = exact[["MDP-MMLF", "MDP-Random"]]
    gaps = heuristic.div(exact["MDP-optimal"], axis=0).sub(1)
    middle = gaps.xs(0.5, level="sigma").to_numpy()
    high = gaps.xs(2, level="sigma").to_numpy()
    typical_high = gaps.xs(2, level="sigma").loc[[2, 4]].to_numpy()
    high_exact = exact.xs(2, level="sigma")
    assert all(high_exact[name].lt(high_exact["MDP-single"]).all() for name in heuristic.columns)
    paired = pd.read_csv(Path(revision) / "paired_differences.csv")
    sf = paired[paired.M.eq(16) & paired.K.eq(8) & paired["T"].eq(60) &
                paired.rho.eq(2) & paired.split.eq("test")]
    sf_gap = sf[sf.contrast.eq("MDP-MMLF−MDP-single")].iloc[0]
    sf_order = sf[sf.contrast.eq("MDP-MMLF−MDP-Random")].iloc[0]
    breakdown = pd.read_csv(Path(revision) / "breakdown.csv")
    baseline = breakdown[breakdown.M.eq(16) & breakdown.K.eq(8) & breakdown["T"].eq(60) &
                         breakdown.rho.eq(2) & breakdown.split.eq("test") &
                         breakdown.strategy.eq("MDP-single") & breakdown.metric.eq("total")]["mean"].iloc[0]
    direction = json.loads(Path("results/E5_revision/direction_persistence.json").read_text())
    return [
        "**MMLF and Random are close.** We do not reproduce the paper’s MMLF-over-Random ordering. "
        f"In the hard-cap E3 extension, {ties} of {len(order)} nominal paired intervals included zero. "
        "The two heuristics also track each other closely in the cap-one grid7 exact comparison. "
        "[Paired E3 comparisons](../results/v2/E3/paired_cost.csv)",

        "**The heuristic gap grows with σ.** Relative to the exact joint optimum, the discounted "
        f"cost gaps were {middle.min():.1%}–{middle.max():.1%} at σ = 0.5 and "
        f"{high.min():.1%}–{high.max():.1%} at σ = 2. At σ = 2 and ρ in {{2, 4}} they were "
        f"{typical_high.min():.1%}–{typical_high.max():.1%}. Both heuristics remained well below "
        "MDP-single in all three σ = 2 settings. [Exact and simulated comparison](../results/capacity_audit/grid7_joint.csv)",

        "**Hard-cap San Francisco result.** At 16 sites, eight players, ρ = 2, σ = 0.5, "
        "cap = 1 and 60 held-out slots, MMLF−MDP-single was "
        f"{sf_gap['mean']:+.4f} [{sf_gap.lower:+.4f}, {sf_gap.upper:+.4f}] cost units per player per slot, "
        f"about {abs(sf_gap['mean'])/baseline:.1%} of the MDP-single mean. MMLF−Random was "
        f"{sf_order['mean']:+.4f} [{sf_order.lower:+.4f}, {sf_order.upper:+.4f}], "
        "with no significant difference. Brackets show paired 95% intervals. "
        "[SF comparisons](../results/v2/E5/paired_differences.csv) · "
        "[Sigma sensitivity](../figures/fig_e5_sigma_sensitivity.pdf)",

        "**What changed.** The earlier 2.4× coordination result was an artifact of the v1 soft-cap "
        "model with unnormalized sync, which permitted widespread co-location. "
        "[Archived v1](../results/v1/MODEL.txt)",

        "**Low-ρ single-player behavior.** On 8,112 matched held-out sessions, γ = 0.99 narrowed the "
        "five positive average-cost gaps favoring Always. Discounted scoring at γ = 0.9 gave mixed "
        "results and reversed the ordering at 32 sites and ρ = 0.5 for the γ = 0.9 policy. "
        f"Observed direction persistence was {direction['observed_probability']:.1%}, versus "
        f"{direction['markov_probability']:.1%} under the fitted first-order model. Previous direction "
        "therefore provides predictive information beyond the current AP in this check. "
        "[Matched scoring](../results/E5_revision/low_rho_discounted_gaps.csv)",
    ]
