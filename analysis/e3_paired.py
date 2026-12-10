"""Export E3 matched MMLF-minus-Random effects for every load and mobility setting."""
import argparse
from pathlib import Path

from .load import load_results, summarize


def paired_e3(rows):
    """Return paired cost-per-slot differences by full scenario with 95% t intervals."""
    dimensions = ["topology", "n_players", "rho", "sigma", "lambda_load", "cap"]
    selected = rows[rows.strategy.isin(["MDP-MMLF", "MDP-Random"])]
    paired = selected.pivot(index=dimensions + ["seed", "path_seed"], columns="strategy",
                            values="cost_per_slot")
    if paired.empty or paired.isna().any(axis=None):
        raise ValueError("both heuristics must share all paths in every reported setting")
    pairs = (paired["MDP-MMLF"] - paired["MDP-Random"]).rename("mmlf_minus_random").reset_index()
    return summarize(pairs, dimensions, "mmlf_minus_random")


def main():
    """Write the E3 paired comparison to CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    paired = paired_e3(load_results(args.input))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    paired.to_csv(out, index=False)
    print(f"{len(paired)} paired settings written to {out}")


if __name__ == "__main__":
    main()
