"""Extract clockwise calibration and a fixed-seed Fig. 6d comparison."""
import pandas as pd


def count_calibration(rows):
    """Return one MDP-single row per clockwise ratio and discount."""
    selection = rows[(rows.strategy == "MDP-single") & (rows.mobility == "ring_clockwise")]
    return pd.DataFrame(
        {"gamma": row.gamma, "rho": row.rho, "migrations": row.n_migrations,
         "locations": len({slot["edges"][0] for slot in row.trace})}
        for row in selection.itertuples()
    ).sort_values(["gamma", "rho"])


def thresholds(calibration):
    """Return the smallest swept ratio for each exact location or migration count."""
    records = []
    for gamma, curve in calibration.groupby("gamma"):
        records.append({"gamma": gamma,
                        **{f"locations_{count}": curve.loc[curve.locations == count, "rho"].min()
                           for count in (4, 2, 1)},
                        "migrations_0": curve.loc[curve.migrations == 0, "rho"].min()})
    return pd.DataFrame(records)


def biased_comparison(rows, calibration):
    """Choose the default discount and the first ratio yielding four clockwise locations."""
    choice = calibration[(calibration.gamma == 0.9) & (calibration.locations == 4)]
    if choice.empty:
        choice = calibration[calibration.locations == 4]
    chosen = choice.sort_values(["gamma", "rho"]).iloc[0]
    matched = rows[(rows.strategy == "MDP-single") & (rows.gamma == chosen.gamma)
                   & (rows.rho == chosen.rho)]
    samples = matched[matched.seed == 0]
    report = []
    for episode in samples.sort_values("mobility").itertuples():
        report.append({"mobility": episode.mobility, "rho": episode.rho, "gamma": episode.gamma,
                       "distinct_edges": len({slot["edges"][0] for slot in episode.trace}),
                       "migrations": episode.n_migrations,
                       "migration_slots": ", ".join(str(slot["slot"]) for slot in episode.trace
                                                    if slot["migrated"][0])})
    return samples, pd.DataFrame(report)
