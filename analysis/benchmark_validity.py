"""Screen three-repetition Mac cohorts and export the accepted scaling table."""
import argparse
import json
import os
from pathlib import Path
import statistics

from spark_jobs.collect_metrics import scaling, write_csv


def cohorts(root):
    """Read strong and weak trial manifests for one benchmark pass."""
    found = {}
    for file in sorted(Path(root).glob("*/metrics.json")):
        row = json.loads(file.read_text())
        if row["mode"] in ("strong", "weak"):
            found.setdefault((row["mode"], row["E"]), []).append(row)
    return found


def assess(rows):
    """Calculate the mean wall time, sample CV and mean of trial-average loads."""
    if sorted(row["rep"] for row in rows) != [1, 2, 3]:
        raise ValueError("each screened cohort requires exactly repetitions 1, 2 and 3")
    if any(row.get("telemetry_interval_s") != 30 or row.get("n_load_samples", 0) < 1
           or row.get("mean_load_1m") is None for row in rows):
        raise ValueError("each screened trial needs 30-second load telemetry")
    mean_wall = statistics.mean(row["wall_s"] for row in rows)
    cv = statistics.stdev(row["wall_s"] for row in rows) / mean_wall
    load = statistics.mean(row["mean_load_1m"] for row in rows)
    reasons = []
    if cv > 0.10:
        reasons.append("wall-time CV > 10%")
    return dict(mean_wall_s=mean_wall, wall_cv=cv, mean_load_1m=load,
                reasons=reasons,
                load_flags=[row["rep"] for row in sorted(rows, key=lambda item: item["rep"])
                            if row["mean_load_1m"] > row["E"] + 3])


def flagged(root):
    """Return protocol and executor pairs whose initial cohorts need a rerun."""
    return {key: assessment["reasons"] for key, rows in cohorts(root).items()
            if (assessment := assess(rows))["reasons"]}


def trial_status(row, stage, selected):
    """Preserve each trial's actual load and its contextual flag independently of CV."""
    mean = row.get("mean_load_1m")
    return dict(mode=row["mode"], E=row["E"], rep=row["rep"], stage=stage,
                selected=selected, wall_s=row["wall_s"], mean_load_1m=mean,
                start_load_1m=row.get("start_load_1m"), n_load_samples=row.get("n_load_samples"),
                high_load_flag=mean > row["E"] + 3 if mean is not None else None,
                telemetry_dir=row.get("telemetry_dir"))


def publish(root):
    """Select full rerun cohorts, retain a validity audit, and export scaling tables."""
    root = Path(root)
    initial = cohorts(root)
    repeated = cohorts(root / "validation_reruns")
    machine = json.loads((root / "machine.json").read_text())
    expected = {(mode, count) for mode in ("strong", "weak") for count in machine["executors"]}
    if set(initial) != expected:
        raise ValueError("primary B1/B2 suite is incomplete")
    decisions, selected, trial_records = [], {}, []
    for key, original in sorted(initial.items()):
        first = assess(original)
        use_second = bool(first["reasons"])
        if use_second and key not in repeated:
            raise ValueError(f"missing required rerun for {key}")
        selected[key] = repeated[key] if use_second else original
        final = assess(selected[key])
        ordered = sorted(selected[key], key=lambda row: row["rep"])
        for stage, group in (("initial", original), ("rerun", repeated.get(key, []))):
            for trial in sorted(group, key=lambda row: row["rep"]):
                trial_records.append(trial_status(
                    trial, stage, stage == ("rerun" if use_second else "initial")))
        decisions.append(dict(mode=key[0], E=key[1], platform=machine["platform"],
                              n=3, selected_pass="rerun" if use_second else "initial",
                              initial_mean_wall_s=first["mean_wall_s"],
                              initial_wall_cv=first["wall_cv"], initial_mean_load_1m=first["mean_load_1m"],
                              initial_flags=" | ".join(first["reasons"]), mean_wall_s=final["mean_wall_s"],
                              wall_cv=final["wall_cv"], mean_load_1m=final["mean_load_1m"],
                              final_flags=" | ".join(final["reasons"]),
                              mean_load_rep_1=ordered[0]["mean_load_1m"],
                              mean_load_rep_2=ordered[1]["mean_load_1m"],
                              mean_load_rep_3=ordered[2]["mean_load_1m"],
                              initial_high_load_reps=",".join(map(str, first["load_flags"])),
                              selected_high_load_reps=",".join(map(str, final["load_flags"]))))
    baseline = {row["mode"]: row["mean_wall_s"] for row in decisions if row["E"] == 1}
    for row in decisions:
        s = baseline[row["mode"]] / row["mean_wall_s"]
        row["speedup"] = s * row["E"] if row["mode"] == "weak" else s
        row["efficiency"] = row["speedup"] / row["E"]
        row["reference_has_flags"] = bool(next(x["final_flags"] for x in decisions
                                               if x["mode"] == row["mode"] and x["E"] == 1))
    selected_pass = {(row["mode"], row["E"]): row["selected_pass"] for row in decisions}
    records = [dict(item, selected_pass=selected_pass[key],
                    high_load_flag=item["mean_load_1m"] > item["E"] + 3)
               for key, group in selected.items() for item in group]
    serial = []
    for file in sorted(root.glob("*/metrics.json")):
        item = json.loads(file.read_text())
        if item["mode"] in ("overhead", "serial"):
            auxiliary = trial_status(item, "initial", True)
            trial_records.append(auxiliary)
            records.append(dict(item, high_load_flag=auxiliary["high_load_flag"]))
            if item["mode"] == "serial" and item.get("mean_load_1m") is not None:
                serial.append(item)
    serial_rate = statistics.mean(item["n_runs"] / item["wall_s"] for item in serial) if serial else None
    for row in decisions:
        group = selected[row["mode"], row["E"]]
        runs = group[0]["n_runs"]
        if any(trial["n_runs"] != runs for trial in group):
            raise ValueError("all selected trials must use the same number of runs")
        row["speedup_vs_serial"] = runs / row["mean_wall_s"] / serial_rate if serial_rate else None
    write_csv(root / "speedup_table.csv", decisions)
    write_csv(root / "per_run_load.csv", trial_records)
    scaling(root, root / "results.csv", records=records)
    lines = ["# Mac scaling · " + machine["platform"], "",
             "B1 speedup uses mean E=1 wall time. B2 speedup is throughput relative to E=1.",
             "CV is the sample standard deviation of wall time divided by the mean. "
             "Only CV above 10% triggers a rerun. An individual mean load above E + 3 is flagged for context.",
             "Serial comparisons use throughput so the B2 workloads can differ in size.",
             "[All per-run loads](per_run_load.csv)", ""]
    for mode, title in (("strong", "B1 strong scaling"), ("weak", "B2 weak scaling")):
        lines.extend([f"## {title}", "", "| E | Mean wall (s) | Speedup vs E=1 | Speedup vs serial | Efficiency | CV | Mean loads (r1/r2/r3) | Cohort mean load | Rerun | Check |",
                      "|---:|---:|---:|---:|---:|---:|---|---:|---|---|"])
        for row in decisions:
            if row["mode"] == mode:
                check = row["final_flags"].replace(" | ", " and ") or "Pass"
                if row["reference_has_flags"]:
                    check += " (E=1 reference flagged)"
                if row["selected_high_load_reps"]:
                    check += f". Load > E + 3 in rep {row['selected_high_load_reps']}"
                serial_value = f"{row['speedup_vs_serial']:.3f}" if row["speedup_vs_serial"] is not None else "Pending"
                loads = " / ".join(str(row[f"mean_load_rep_{rep}"]) for rep in (1, 2, 3))
                rerun = "Yes" if row["selected_pass"] == "rerun" else "No"
                e = "8 (4P+4E cores)" if row["E"] == 8 and machine["e_cores"] == 4 else row["E"]
                lines.append(f"| {e} | {row['mean_wall_s']:.2f} | {row['speedup']:.3f} | {serial_value} | "
                             f"{row['efficiency']:.1%} | {row['wall_cv']:.1%} | {loads} | "
                             f"{row['mean_load_1m']:.2f} | {rerun} | {check} |")
        lines.append("")
    (root / "speedup_table.md").write_text("\n".join(lines)+"\n")
    if machine.get("require_ac"):
        write_docs(root, decisions)
    return decisions


def write_docs(root, decisions):
    """Insert measured scaling links and the screening result into the two project guides."""
    root = Path(root).resolve()
    project = Path.cwd()
    if project not in root.parents:
        return
    strong = [row for row in decisions if row["mode"] == "strong"]
    last = max(strong, key=lambda row: row["E"])
    reruns = sum(row["selected_pass"] == "rerun" for row in decisions)
    cv_flags = sum(bool(row["final_flags"]) for row in decisions)
    markers = ("<!-- mac-scaling-measured:start -->", "<!-- mac-scaling-measured:end -->")
    for doc in (project / "README.md", project / "docs/EXPERIMENTS.md"):
        rel = Path(os.path.relpath(root, doc.parent)).as_posix()
        content = (
            f"{markers[0]}\n"
            "### Measured Mac scaling\n\n"
            f"The single-node B1 run at E = {last['E']} ({'4P+4E cores' if last['E'] == 8 else 'one core per worker'}) "
            f"measured {last['speedup']:.2f}× speedup relative to the mean E = 1 time, "
            f"with {last['efficiency']:.1%} efficiency. Of the {len(decisions)} B1/B2 settings, "
            f"{reruns} triggered a CV rerun and {cv_flags} finished above 10% CV. "
            f"The [speedup and validity table]({rel}/speedup_table.md) includes per-trial loads. "
            f"See the [load audit]({rel}/per_run_load.csv) for flags "
            f"and the [per-application records]({rel}/results.csv) for task timings.\n"
            f"{markers[1]}"
        )
        old = doc.read_text()
        if markers[0] in old and markers[1] in old:
            start = old.index(markers[0])
            end = old.index(markers[1]) + len(markers[1])
            updated = old[:start] + content + old[end:]
        else:
            updated = old.rstrip() + "\n\n" + content + "\n"
        doc.write_text(updated)


def main():
    """Write the completed benchmark validity and scaling report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench")
    args = parser.parse_args()
    publish(args.bench)


if __name__ == "__main__":
    main()
