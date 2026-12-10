"""Run discrete placement episodes and collect per-slot and aggregate costs."""
import os
import socket
import time

import numpy as np

from . import mobility
from .config import RunConfig
from .costs import CostModel
from .mdp import pair_cost, solve_cached
from .policies import (Always, MDPOptimalJoint, MDPMMLF, MDPRandom, MDPSingle, Myopic,
                       Never, Observation, assign_feasible)
from .rng import path_seed_for, seed_for
from .topology import grid_full, grid_ring, load_npz


_PROCESSED_CACHE = {}


def _prepare(config, data_root=None):
    source = config.topology_path
    if source:
        source = os.path.join(data_root or os.getcwd(), source)
        topology_key = (source, config.metric)
        if topology_key not in _PROCESSED_CACHE:
            _PROCESSED_CACHE[topology_key] = load_npz(source, config.metric)
        topology = _PROCESSED_CACHE[topology_key]
    elif config.topology == "grid_full":
        topology = grid_full(config.grid_size, config.edge_stride)
    elif config.topology.startswith("grid") and config.topology[4:].isdigit():
        topology = grid_ring(int(config.topology[4:]))
    else:
        raise ValueError("unknown topology {}".format(config.topology))

    if config.mobility == "trace":
        directory = os.path.dirname(source)
        trace_key = (directory, config.trace_split, config.trace_session_id)
        if trace_key not in _PROCESSED_CACHE:
            _PROCESSED_CACHE[trace_key] = mobility.TraceMobility.from_files(
                os.path.join(directory, "sessions_{}.jsonl".format(config.trace_split)),
                os.path.join(directory, "P_train.npy"), config.trace_session_id,
                int(topology.metadata["slot_s"]))
        motion = _PROCESSED_CACHE[trace_key]
    elif config.mobility == "random_walk_grid":
        motion = mobility.random_walk_grid(topology, config.p_stay)
    elif config.mobility in ("ring_clockwise", "ring_biased", "ring_uniform"):
        motion = getattr(mobility, config.mobility)(topology.n_aps)
    else:
        raise ValueError("unknown mobility {}".format(config.mobility))
    if motion.P.shape != (topology.n_aps, topology.n_aps):
        raise ValueError("mobility dimensions do not match topology")
    return topology, motion


def _paths(config, topology, motion, rng):
    if config.n0 is not None:
        starts = config.n0
    elif config.mobility == "ring_clockwise" and config.n_players == 1:
        starts = [0]
    else:
        starts = rng.randint(topology.n_aps, size=config.n_players)
    return np.column_stack([motion.sample_path(start, config.T, rng) for start in starts])


def _policy(config, motion, topology, costs, worlds, tx, mig, policy_seed):
    strategy = config.strategy
    hard_cap = config.cap if config.cap_mode == "hard" else None
    solution = None
    if strategy == "Never":
        policy = Never()
    elif strategy == "Always":
        policy = Always(topology, hard_cap)
    elif strategy == "Myopic":
        policy = Myopic(topology, motion, costs)
    elif strategy in ("MDP-single", "MDP-optimal", "MDP-MMLF", "MDP-Random"):
        if strategy == "MDP-optimal" and config.n_players > 2:
            raise ValueError("joint MDP supports at most two players")
        if strategy == "MDP-optimal" and config.n_players == 2:
            pair = pair_cost(topology, costs, worlds[0] == worlds[1])
            solution = solve_cached(motion.P, tx, mig, config.gamma, pair, config.joint_state_limit, hard_cap=hard_cap)
            policy = MDPOptimalJoint(solution)
        else:
            solution = solve_cached(motion.P, tx, mig, config.gamma, solver=config.solver)
            if strategy == "MDP-MMLF":
                policy = MDPMMLF(solution, topology, costs, worlds, prefer_stay=bool(mig.any()))
            elif strategy == "MDP-Random":
                policy = MDPRandom(solution, topology, costs, worlds, np.random.RandomState(policy_seed),
                                   prefer_stay=bool(mig.any()))
            else:
                policy = MDPSingle(solution, hard_cap, prefer_stay=bool(mig.any()))
    else:
        raise ValueError("unknown strategy {}".format(strategy))
    return policy, solution


def _episode(config, path_seed, policy_seed, data_root):
    rng = np.random.RandomState(path_seed)
    topology, motion = _prepare(config, data_root)
    costs = CostModel(config.alpha, config.rho * config.alpha, config.beta_dist,
                      config.sigma, config.lambda_load, config.cap, config.cap_mode, config.sync_mode)
    worlds = np.asarray(config.worlds if config.worlds is not None else [0] * config.n_players)
    tx = costs.transmission(topology)
    mig = costs.migration(topology)
    policy, solution = _policy(config, motion, topology, costs, worlds, tx, mig, policy_seed)
    if config.mobility == "trace":
        initial_ap = config.n0[0] if config.n0 is not None else None
        paths = motion.seeded_paths(config.n_players, config.T, path_seed, initial_ap)
    else:
        paths = _paths(config, topology, motion, rng)
    placements = topology.nearest_edges[paths[0]]
    if config.cap_mode == "hard" and config.strategy != "Never":
        placements = assign_feasible(tx[paths[0]][None], config.cap)[0]
    previous = placements
    policy.reset(Observation(placements, paths[0]))
    latency = np.empty(paths.shape, dtype=float)
    totals = np.zeros(4)
    migrations = 0
    peak_occupancy = 0
    overflow_slots = 0
    overflow_player_slots = 0
    pair_weights = costs.sync_weights(worlds)
    trace = []
    for slot, aps in enumerate(paths):
        moved = placements != previous
        sync, load = costs.interaction(topology, placements, worlds, pair_weights)
        slot_costs = (float(tx[aps, placements].sum()), float(mig[previous, placements].sum()),
                      sync, load)
        latency[slot] = config.base_ms + config.per_hop_ms * topology.ap_edge_hops[aps, placements]
        totals += slot_costs
        migrations += int(moved.sum())
        occupancy = np.bincount(placements)
        peak_occupancy = max(peak_occupancy, int(occupancy.max()))
        excess = int(np.maximum(0, occupancy - config.cap).sum())
        overflow_slots += excess > 0
        overflow_player_slots += excess
        if config.per_slot:
            trace.append(dict(slot=slot, aps=aps.tolist(), edges=placements.tolist(),
                              migrated=moved.tolist(), total_cost=sum(slot_costs),
                              tx_cost=slot_costs[0], mig_cost=slot_costs[1], sync_cost=sync,
                              load_cost=load, latency_ms=latency[slot].tolist()))
        if slot + 1 < config.T:
            previous, placements = placements, policy.act(Observation(placements, aps))
    total_cost = float(totals.sum())
    metrics = dict(n_aps=topology.n_aps, n_edges=topology.n_edges, total_cost=total_cost, cost_per_slot=total_cost / config.T,
                   tx_cost=float(totals[0]), mig_cost=float(totals[1]), sync_cost=float(totals[2]),
                   load_cost=float(totals[3]), n_migrations=migrations,
                   migrations_per_player=migrations / config.n_players,
                   max_players_per_edge=peak_occupancy,
                   overflow_rate=overflow_slots / config.T,
                   overflow_players_per_slot=overflow_player_slots / config.T,
                   mean_latency_ms=float(latency.mean()), p95_latency_ms=float(np.percentile(latency, 95)),
                   solver_time_s=solution.wall_s if solution else 0.0,
                   solver_iters=solution.iterations if solution else 0)
    if config.per_slot:
        metrics["trace"] = trace
    return metrics


def run_episode(cfg, data_root=None):
    """Run a RunConfig or JSON dict and return metrics in cost units, ms and seconds."""
    start = time.perf_counter()
    supplied = cfg.to_dict() if isinstance(cfg, RunConfig) else cfg
    keys = ("experiment", "topology", "mobility", "trace_split", "strategy", "rho",
            "beta_dist", "sigma", "gamma", "n_players", "seed", "T", "lambda_load",
            "cap", "cap_mode", "sync_mode", "solver", "grid_size", "edge_stride")
    row = {key: supplied.get(key) for key in keys} if isinstance(supplied, dict) else dict.fromkeys(keys)
    row.update(dict.fromkeys(("config_id", "path_seed", "policy_seed", "total_cost", "cost_per_slot", "tx_cost", "mig_cost",
                              "sync_cost", "load_cost", "n_migrations", "migrations_per_player", "max_players_per_edge",
                              "mean_latency_ms", "p95_latency_ms", "solver_time_s", "solver_iters",
                              "spark_partition", "overflow_rate", "overflow_players_per_slot", "error")))
    row["host"] = socket.gethostname()
    try:
        config = RunConfig.from_dict(supplied)
        row.update({key: getattr(config, key) for key in keys})
        row["config_id"] = config.config_id
        row["path_seed"] = path_seed_for(config)
        row["policy_seed"] = seed_for(config.config_id, config.seed)
        row.update(_episode(config, row["path_seed"], row["policy_seed"], data_root))
        row["status"] = "ok"
    except Exception as exc:
        row["status"] = "error"
        row["error"] = "{}: {}".format(type(exc).__name__, exc)
    row["sim_time_s"] = time.perf_counter() - start
    return row
