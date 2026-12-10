"""Build portable NPZ topology and train/test sessions from taxi fixes or grid walks."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re

import numpy as np

from edgesim.mobility import grid_neighbors, random_walk_grid
from edgesim.topology import grid_full, manhattan
from traces.parse_sf import parse_sf
from traces.parse_tdrive import parse_tdrive


BOUNDS = {"sf": (37.70, 37.82, -122.52, -122.36),
          "tdrive": (39.75, 40.05, 116.20, 116.55)}
EARTH_RADIUS_M = 6_371_000


def project(points, bounds, cell_m):
    """Yield (Unix seconds, integer cell) for in-bounds latitude/longitude fixes."""
    south, north, west, east = bounds
    lat0, lon0 = (south + north) / 2, (west + east) / 2
    meters_per_degree = EARTH_RADIUS_M * math.pi / 180
    for timestamp, lat, lon in points:
        if south <= lat <= north and west <= lon <= east:
            y = (lat - lat0) * meters_per_degree
            x = (lon - lon0) * meters_per_degree * math.cos(math.radians(lat0))
            yield timestamp, (math.floor(y / cell_m), math.floor(x / cell_m))


def connected_cells(visits, min_points):
    """Return sorted qualifying cell coordinates in the largest 4-neighbour component."""
    cells = sorted(cell for cell, count in visits.items() if count >= min_points)
    neighbors = grid_neighbors(cells)
    seen = set()
    largest = []
    for index in range(len(cells)):
        if index in seen:
            continue
        component = [index]
        seen.add(index)
        for member in component:
            for neighbor in neighbors[member]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    component.append(neighbor)
        if len(component) > len(largest):
            largest = component
    return [cells[index] for index in sorted(largest)]


def select_edges(cells, weights, n_edges, rng):
    """Run weighted k-means in cell units and return distinct snapped AP IDs."""
    if not 1 <= n_edges <= len(cells):
        raise ValueError(f"requested {n_edges} edges but only {len(cells)} APs qualify")
    cells = np.asarray(cells, dtype=float)
    weights = np.asarray(weights, dtype=float)
    centers = [cells[rng.choice(len(cells), p=weights / weights.sum())]]
    nearest = np.full(len(cells), np.inf)
    while len(centers) < n_edges:
        nearest = np.minimum(nearest, np.square(cells - centers[-1]).sum(axis=1))
        mass = weights * nearest
        centers.append(cells[rng.choice(len(cells), p=mass / mass.sum())])
    centers = np.array(centers)
    for _ in range(100):
        distances = np.square(cells[:, None, :] - centers[None, :, :]).sum(axis=2)
        labels = distances.argmin(axis=1)
        updated = centers.copy()
        for index in range(n_edges):
            cluster = labels == index
            if cluster.any():
                updated[index] = np.average(cells[cluster], axis=0, weights=weights[cluster])
        if np.allclose(updated, centers, rtol=0, atol=1e-8):
            centers = updated
            break
        centers = updated
    distances = np.square(centers[:, None, :] - cells[None, :, :]).sum(axis=2)
    snapped = []
    for row in distances:
        ap = int(row.argmin())
        snapped.append(ap)
        distances[:, ap] = np.inf
    return np.asarray(snapped)


def resample(cab, fixes, cell_ids, slot_s, gap_s, min_slots):
    """Yield contiguous session records with Unix start seconds and one AP ID per slot."""
    segments = []
    current = {}
    latest = None
    for timestamp, cell in fixes:
        if latest is not None and timestamp - latest > gap_s:
            segments.append(current)
            current = {}
        current[timestamp // slot_s] = cell_ids.get(cell)
        latest = timestamp
    if current:
        segments.append(current)

    for segment in segments:
        start = None
        aps = []
        carried = 0
        last_ap = None
        for slot in range(min(segment), max(segment) + 1):
            last_ap = segment.get(slot, last_ap)
            if last_ap is None:
                if len(aps) >= min_slots:
                    yield {"cab": cab, "start_unix_s": start * slot_s, "aps": aps,
                           "carry_forward_slots": carried}
                start, aps, carried = None, [], 0
                continue
            if start is None:
                start = slot
            aps.append(last_ap)
            carried += slot not in segment
        if len(aps) >= min_slots:
            yield {"cab": cab, "start_unix_s": start * slot_s, "aps": aps,
                           "carry_forward_slots": carried}


def estimate_transition(cells, train, eps=1e-3):
    """Return the (N, N) AP matrix fit to training transitions with local smoothing."""
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("smoothing must be finite and positive")
    counts = np.zeros((len(cells), len(cells)))
    for index, neighbors in enumerate(grid_neighbors(cells)):
        counts[index, [index] + neighbors] = eps
    for session in train:
        path = session["aps"]
        np.add.at(counts, (path[:-1], path[1:]), 1)
    return counts / counts.sum(axis=1, keepdims=True)


def split_sessions(sessions, rng):
    """Shuffle cab IDs and partition whole cabs near a 70/30 ratio."""
    cabs = sorted({session["cab"] for session in sessions})
    if len(cabs) < 2:
        raise ValueError("at least two cabs must have qualifying sessions")
    split = max(1, int(len(cabs) * 0.7))
    train_ids = set(rng.permutation(cabs)[:split])
    return ([session for session in sessions if session["cab"] in train_ids],
            [session for session in sessions if session["cab"] not in train_ids])


def _taxi_data(args, rng):
    parser = parse_sf if args.source == "sf" else parse_tdrive
    raw_dir = args.raw_dir or Path("data/raw") / args.source
    pattern = re.compile(r"new_.+\.txt" if args.source == "sf" else r"[0-9]+\.txt")
    paths = sorted(path for path in raw_dir.rglob("*.txt") if pattern.fullmatch(path.name))
    if not paths:
        raise ValueError(f"no {args.source} cab files under {raw_dir}")
    if len({path.stem for path in paths}) != len(paths):
        raise ValueError(f"multiple files for the same taxi under {raw_dir}")
    bounds = BOUNDS[args.source]

    def fixes(path):
        return project(parser(path), bounds, args.cell_m)

    visits = Counter(cell for path in paths for _, cell in fixes(path))
    cells = connected_cells(visits, args.min_points)
    edge_ids = select_edges(cells, [visits[cell] for cell in cells], args.edges, rng)
    ids = {cell: index for index, cell in enumerate(cells)}
    sessions = [session for path in paths for session in resample(
        path.stem.removeprefix("new_"), fixes(path), ids, args.slot_s, args.gap_s, args.min_slots)]
    cells = np.asarray(cells)
    return cells, edge_ids, sessions


def _synthetic_data(args, rng):
    topology = grid_full(args.grid_size, args.edge_stride)
    motion = random_walk_grid(topology, args.p_stay)
    if args.synthetic_slots < args.min_slots:
        raise ValueError("synthetic path length must meet the minimum session length")
    sessions = [
        {"cab": f"synthetic_{index:04d}", "start_unix_s": 0,
         "aps": motion.sample_path(rng.randint(topology.n_aps), args.synthetic_slots, rng).tolist()}
        for index in range(args.synthetic_cabs)
    ]
    ids = {tuple(cell): index for index, cell in enumerate(topology.aps)}
    edge_ids = np.array([ids[tuple(edge)] for edge in topology.edges])
    return topology.aps, edge_ids, sessions


def build(args):
    """Write a processed dataset and return its measured summary dictionary."""
    if (not np.isfinite(args.cell_m) or args.cell_m <= 0
            or min(args.slot_s, args.gap_s, args.min_points, args.min_slots) < 1):
        raise ValueError("cell size, timing and minimum counts must be positive")
    rng = np.random.RandomState(args.seed)
    synthetic = args.source == "synthetic"
    cells, edge_ids, sessions = (_synthetic_data(args, rng) if synthetic else _taxi_data(args, rng))
    # Compare site counts on the same cabs, independently of k-means draws.
    split_rng = rng if synthetic else np.random.RandomState(args.seed)
    train, test = split_sessions(sessions, split_rng)
    transition = estimate_transition(cells, train, args.eps)
    edges = cells[edge_ids]
    xy_km = (cells[:, ::-1] + 0.5) * args.cell_m / 1000
    hop_ap = manhattan(cells, edges)
    hop_edge = manhattan(edges, edges)
    km_ap = np.linalg.norm(xy_km[:, None, :] - xy_km[edge_ids][None, :, :], axis=2)
    km_edge = km_ap[edge_ids]
    unit = "hops" if synthetic else "km"
    source = "synthetic_random_walk" if synthetic else args.source + "_map"
    metadata = dict(name=source, distance_unit=unit, available_metrics=["hops", "km"],
                    source=args.source, synthetic=synthetic, cell_m=args.cell_m,
                    slot_s=args.slot_s, seed=args.seed, eps=args.eps,
                    gap_s=args.gap_s, min_points=args.min_points, min_slots=args.min_slots,
                    bounds=BOUNDS.get(args.source))
    if synthetic:
        metadata.update(grid_size=args.grid_size, edge_stride=args.edge_stride, p_stay=args.p_stay)
    summary = dict(source=source, n_aps=len(cells), n_edges=len(edges), n_sessions=len(sessions),
                   n_train_sessions=len(train), n_test_sessions=len(test),
                   n_train_cabs=len({session["cab"] for session in train}),
                   n_test_cabs=len({session["cab"] for session in test}),
                   mean_session_slots=float(np.mean([len(session["aps"]) for session in sessions])),
                   p_sparsity=float(np.count_nonzero(transition == 0) / transition.size))
    for label, split in (("train", train), ("test", test)):
        total_slots = sum(len(session["aps"]) for session in split)
        summary[label + "_carry_forward_fraction"] = sum(
            session.get("carry_forward_slots", 0) for session in split
        ) / total_slots
    output = args.out or Path("data/processed") / source
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "topology.npz", ap_coords=cells, edge_coords=edges,
                        ap_ids=np.arange(len(cells)), edge_ids=np.arange(len(edges)),
                        edge_ap_ids=edge_ids, ap_xy_km=xy_km, edge_xy_km=xy_km[edge_ids],
                        D_ap_edge=hop_ap if synthetic else km_ap,
                        D_edge_edge=hop_edge if synthetic else km_edge,
                        D_ap_edge_hops=hop_ap, D_edge_edge_hops=hop_edge,
                        D_ap_edge_km=km_ap, D_edge_edge_km=km_edge,
                        metadata_json=json.dumps(metadata, sort_keys=True))
    np.save(output / "P_train.npy", transition, allow_pickle=False)
    for label, split in (("train", train), ("test", test)):
        with (output / f"sessions_{label}.jsonl").open("w", encoding="utf-8") as stream:
            for session in split:
                stream.write(json.dumps(session, sort_keys=True) + "\n")
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                                        encoding="utf-8")
    return summary


def main(argv=None):
    """Parse preprocessing options, write output files and print measured summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["sf", "tdrive", "synthetic"], required=True)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cell-m", type=float, default=500)
    parser.add_argument("--min-points", type=int, default=10)
    parser.add_argument("--edges", type=int, choices=[8, 16, 32, 64], default=16)
    parser.add_argument("--slot-s", type=int, default=120)
    parser.add_argument("--gap-s", type=int, default=600)
    parser.add_argument("--min-slots", type=int, default=30)
    parser.add_argument("--eps", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--grid-size", type=int, default=24)
    parser.add_argument("--edge-stride", type=int, default=6)
    parser.add_argument("--p-stay", type=float, default=0.3)
    parser.add_argument("--synthetic-cabs", type=int, default=100)
    parser.add_argument("--synthetic-slots", type=int, default=150)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(build(args), sort_keys=True))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
