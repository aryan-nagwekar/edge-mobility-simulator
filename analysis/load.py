"""Load serial JSONL or Spark Parquet results and summarize seed-level estimates."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def load_results(path):
    """Return successful result rows, rejecting duplicate or failed configurations."""
    path = Path(path)
    rows = (pd.read_json(path, lines=True, dtype={"config_id": str}) if path.suffix == ".jsonl"
            else pd.read_parquet(path, engine="pyarrow"))
    if "trace_json" in rows and rows.trace_json.notna().any():
        rows["trace"] = rows.trace_json.map(lambda value: json.loads(value) if value else None)
    failed = rows.loc[rows.status != "ok"]
    if rows.empty or not failed.empty or rows.config_id.duplicated().any():
        raise ValueError(f"results must be nonempty, successful and unique: {path}")
    return rows


def slot_table(rows, columns):
    """Return a row per slot with selected experiment-level grouping columns."""
    records = []
    for row in rows.to_dict("records"):
        group = {column: row[column] for column in columns}
        records.extend(dict(group, **slot) for slot in row["trace"])
    return pd.DataFrame(records)


def summarize(frame, keys, measure):
    """Compute means and two-sided 95% Student t intervals over independent seeds."""
    stats = frame.groupby(keys, sort=True, observed=True)[measure].agg(
        n="count", mean="mean", sd="std").reset_index()
    margin = t.ppf(0.975, stats.n - 1) * stats.sd / np.sqrt(stats.n)
    stats["lower"] = stats["mean"] - margin
    stats["upper"] = stats["mean"] + margin
    return stats


def paired_differences(rows, measure, reference):
    """Return seed-paired strategy minus reference means and 95% t intervals."""
    indexes = ["seed", "path_seed"]
    wide = rows.pivot(index=indexes, columns="strategy", values=measure)
    if wide.isna().any(axis=None):
        raise ValueError("each strategy must share the same seed and path seed")
    differences = wide.drop(columns=reference).sub(wide[reference], axis=0)
    return summarize(differences.stack().rename("difference").reset_index(),
                     ["strategy"], "difference")
