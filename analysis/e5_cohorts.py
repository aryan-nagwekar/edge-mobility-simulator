"""Freeze balanced single-session cohorts and concurrent SF cab groups."""
import argparse
import json
from pathlib import Path

import numpy as np

from edgesim.mobility import TraceMobility
from edgesim.rng import seed_for


def prepare(bundle, destination, groups):
    """Write the eligible counts, matched AP paths and cab/window provenance."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    bundle = Path(bundle)
    motion = {split: TraceMobility.from_files(bundle / f"sessions_{split}.jsonl",
                                             bundle / "P_train.npy", slot_s=120)
              for split in ("train", "test")}
    counts = []
    for T in (30, 60):
        eligible = {split: [row for row in item.sessions if len(row["aps"]) >= T]
                    for split, item in motion.items()}
        count = len(eligible["test"])
        if len(eligible["train"]) < count:
            raise ValueError("train split is too small to balance all eligible test sessions")
        rng = np.random.RandomState(seed_for(f"e5-balanced-T{T}", 0))
        cohorts = {"test": eligible["test"], "train": [
            eligible["train"][i] for i in np.sort(rng.choice(len(eligible["train"]), count, replace=False))
        ]}
        counts.append(dict(T=T, train_eligible=len(eligible["train"]), test_eligible=count,
                           train_sessions_used=count, test_sessions_used=count,
                           groups_per_split_per_k=groups))
        for split, item in motion.items():
            records = cohorts[split]
            for k in (1, 2, 4, 8):
                tag = f"T{T}_{split}_K{k}"
                if k == 1:
                    paths = np.asarray([row["aps"][:T] for row in records], dtype=np.int16).T[:, :, None]
                    cabs = [[row["cab"]] for row in records]
                    starts = [row["start_unix_s"] for row in records]
                else:
                    draws = [item.concurrent_episode(
                        k, T, np.random.RandomState(seed_for(f"e5-group-{split}-{T}-{k}", index)))
                             for index in range(groups)]
                    paths = np.stack([result[0] for result in draws], axis=1).astype(np.int16)
                    starts, cabs = map(list, zip(*[result[1:] for result in draws]))
                    if any(len(set(ids)) != k for ids in cabs):
                        raise ValueError("cab IDs must be distinct within each group")
                np.savez_compressed(destination / f"{tag}.npz", paths=paths, cabs=np.asarray(cabs),
                                    starts=np.asarray(starts))
    (destination / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts), flush=True)


def main():
    """Create the reusable SF cohort inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", default="data/processed/sf_map_m16")
    parser.add_argument("--out", default="results/E5_revision/cohorts")
    parser.add_argument("--groups", type=int, default=300)
    args = parser.parse_args()
    prepare(args.bundle, args.out, args.groups)


if __name__ == "__main__":
    main()
