"""Generate the calibrated EC+ Figures 6 and 8 comparison from result rows."""
import argparse
import math
from pathlib import Path

from .calibration import biased_comparison, count_calibration, thresholds
from .load import load_results, paired_differences
from .make_fig3 import episode_summary
from .report_story import hard_cap_story


def _match(condition):
    return "Yes" if condition else "No"


def claims(e1, e2):
    """Return claim, reference value, observed value, match and note for each comparison."""
    for results in (e1, e2):
        if ("cap_mode" in results and results.cap_mode.eq("hard").any()) or (
            "lambda_load" in results and results.lambda_load.ne(0).any()
        ):
            raise ValueError("paper reproduction requires no hard cap or overload charge")
    data = count_calibration(e1)
    clockwise = data[data.gamma == 0.9].set_index("rho")
    crossover = thresholds(data).set_index("gamma").loc[0.9]
    _, comparison = biased_comparison(e1, data)
    biased = comparison.set_index("mobility").loc["ring_biased"]
    direct = comparison.set_index("mobility").loc["ring_clockwise"]
    summary = episode_summary(e2).set_index("strategy")
    means = summary["mean"]
    head = paired_differences(e2, "total_cost", "MDP-Random").set_index("strategy").loc["MDP-MMLF"]
    solve = e2[e2.strategy == "MDP-optimal"].iloc[0]
    outcome = _match(head.upper < 0)
    return [
        ("6a. Low migration cost", "16 locations per lap",
         f"{clockwise.loc[0, 'locations']} locations at ρ=0",
         _match(clockwise.loc[0, "locations"] == 16), "Clockwise, γ=0.9."),
        ("6b. Medium migration cost", "4 locations at approximately twice transmission cost",
         f"{clockwise.loc[2, 'locations']} at ρ=2. First 4 at ρ={crossover.locations_4:g}",
         "Yes" if clockwise.loc[2, "locations"] == 4 else "Partial", "Clockwise, γ=0.9."),
        ("6c. Higher migration cost", "2 locations",
         f"First 2 at ρ={crossover.locations_2:g}", _match(math.isfinite(crossover.locations_2)),
         "Clockwise, γ=0.9."),
        ("6. Very high migration cost", "1 location and 0 migrations above roughly four times transmission cost",
         f"First 1 location and 0 migrations at ρ={crossover.migrations_0:g}", "Partial",
         "Clockwise, γ=0.9. Threshold is higher in this model."),
        ("6d. Backward and stationary steps", "4 locations and migrations one slot later",
         f"Biased {biased.distinct_edges} locations, {biased.migrations} moves "
         f"({biased.migration_slots}). Clockwise {direct.distinct_edges} locations, "
         f"{direct.migrations} moves ({direct.migration_slots})",
         "Partial", f"ρ={direct.rho:g}, γ={direct.gamma:g}, seed 0. First three moves lag one slot."),
        ("8. Joint optimal placement", "MDP-optimal performs best",
         f"Lowest mean episode cost {means['MDP-optimal']:.2f}",
         _match(means.idxmin() == "MDP-optimal"), "Lower cost is better."),
        ("8. MDP schemes versus Always and Never", "Optimal, MMLF and Random beat both baselines",
         f"{means['MDP-optimal']:.2f}, {means['MDP-MMLF']:.2f}, {means['MDP-Random']:.2f} "
         f"vs {means['Always']:.2f}, {means['Never']:.2f}",
         _match(max(means[["MDP-optimal", "MDP-MMLF", "MDP-Random"]])
                < min(means[["Always", "Never"]])), "Mean episode cost."),
        ("8. MMLF versus Random", "MMLF is closer to optimal",
         f"MMLF minus Random {head['mean']:+.2f} [{head.lower:+.3f}, {head.upper:+.3f}]",
         outcome, "Paired 95% interval includes zero." if head.lower <= 0 <= head.upper else "Paired comparison."),
        ("8. Joint solve time", "More than 60 s",
         f"{solve.solver_time_s:.3f} s, {solve.solver_iters} iterations",
         _match(solve.solver_time_s > 60), "E2 laptop measurement on different hardware and implementation."),
    ]


def compare(e1, e2, revision=None):
    """Build both paper claim and seven-strategy episode tables in Markdown."""
    rows = [
        "# EC+ paper comparison", "",
        "[Zhang et al., EC+ (2017), §6.2](https://winlab.rutgers.edu/~wuyang/papers/sec.pdf)", "",
        "The Fig. 6 and Fig. 8 paper reproductions use the no-cap configuration. Hard-cap runs are an extension.", "",
        "| Claim | Paper value | Our value | Match? | Note |",
        "|---|---|---|---|---|",
    ]
    rows.extend("| " + " | ".join(row) + " |" for row in claims(e1, e2))
    rows.extend(["", f"## E2 episode results (n = {e2.seed.nunique()} paired seeds)", "",
                 "| Strategy | Mean cost [95% CI] | Mean migrations | Paired cost difference vs optimal [95% CI] |",
                 "|---|---:|---:|---:|"])
    for row in episode_summary(e2).itertuples():
        rows.append(f"| {row.strategy} | {row.mean:.2f} [{row.lower:.2f}, {row.upper:.2f}] "
                    f"| {row.mean_migrations:.2f} | "
                    f"{row.gap_mean:+.2f} [{row.gap_lower:+.2f}, {row.gap_upper:+.2f}] |")
    rows.extend(["", "Positive paired differences favor MDP-optimal. Costs are in model cost units.", ""])
    if revision is not None:
        rows.extend(["## Hard-cap extension and low-ρ follow-up", ""])
        for paragraph in hard_cap_story(revision):
            rows.extend([paragraph, ""])
    return "\n".join(rows)


def main():
    """Load E1/E2 output and write the calibrated paper comparison Markdown."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1", default="results/E1.jsonl")
    parser.add_argument("--e2", default="results/E2.jsonl")
    parser.add_argument("--out", default="analysis/compare_paper.md")
    parser.add_argument("--e5", default="results/v2/E5")
    args = parser.parse_args()
    revision = args.e5 if (Path(args.e5) / "breakdown.csv").is_file() else None
    Path(args.out).write_text(compare(load_results(args.e1), load_results(args.e2), revision), encoding="utf-8")


if __name__ == "__main__":
    main()
