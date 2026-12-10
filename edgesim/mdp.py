"""Discounted Bellman solvers and policy evaluation in model cost units."""
from collections import namedtuple
import hashlib
import time

import numpy as np


Solution = namedtuple("Solution", "value policy iterations wall_s q")
_SOLUTION_CACHE = {}


def _threshold(gamma, tol):
    if not 0 < gamma < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("require discount in (0, 1) and positive finite tolerance")
    return tol * (1 - gamma) / (2 * gamma)


def greedy(q, prefer_stay=True):
    """Pick actions from costs (M, N, M), breaking ties by stay then edge ID."""
    minimum = q.min(axis=-1, keepdims=True)
    ties = np.abs(q - minimum) <= 1e-12
    actions = ties.argmax(axis=-1)
    if prefer_stay:
        current = np.arange(q.shape[0])
        stays = ties[current, :, current]
        actions = np.where(stays, current[:, None], actions)
    return actions


def value_iteration(transition, tx, migration, gamma=0.9, tol=1e-6):
    """Solve a single-player MDP with P (N,N), tx (N,M), and migration (M,M)."""
    start = time.perf_counter()
    threshold = _threshold(gamma, tol)
    value = np.zeros(tx.T.shape)
    iterations = 0
    while True:
        expected = np.dot(transition, tx + gamma * value.T)
        q = migration[:, None, :] + expected[None, :, :]
        updated = q.min(axis=2)
        iterations += 1
        if np.max(np.abs(updated - value)) < threshold:
            value = updated
            break
        value = updated
    q = migration[:, None, :] + np.dot(transition, tx + gamma * value.T)[None, :, :]
    if not migration.any():
        # With free migration the optimal continuation is independent of the hosting edge.
        immediate = np.dot(transition, tx)
        q = np.broadcast_to(
            immediate + gamma * np.dot(transition, value[0])[:, None], q.shape).copy()
        actions = greedy(np.broadcast_to(immediate, q.shape), prefer_stay=False)
    else:
        actions = greedy(q)
    return Solution(value, actions, iterations, time.perf_counter() - start, q)


def value_iteration_naive(transition, tx, migration, gamma=0.9, tol=1e-6):
    """Run the three-loop action/state ablation with P (N,N) and at most 100 APs."""
    n, m = tx.shape
    if n > 100:
        raise ValueError("naive value iteration is limited to 100 APs")
    start = time.perf_counter()
    threshold = _threshold(gamma, tol)
    value = np.zeros((m, n))
    iterations = 0

    def action_costs(previous):
        expected = np.dot(transition, tx + gamma * previous.T)
        q = np.empty((m, n, m))
        for edge in range(m):
            for ap in range(n):
                for action in range(m):
                    q[edge, ap, action] = migration[edge, action] + expected[ap, action]
        return q

    while True:
        q = action_costs(value)
        updated = q.min(axis=2)
        iterations += 1
        residual = np.max(np.abs(updated - value))
        value = updated
        if residual < threshold:
            break
    q = action_costs(value)
    immediate = np.broadcast_to(np.dot(transition, tx), q.shape)
    policy = greedy(q) if migration.any() else greedy(immediate, prefer_stay=False)
    return Solution(value, policy, iterations, time.perf_counter() - start, q)


def policy_evaluation(transition, tx, migration, policy, gamma=0.9):
    """Solve the dense single-player policy system and return V in (M,N) order."""
    n, m = tx.shape
    if (policy.shape != (m, n) or not np.issubdtype(policy.dtype, np.integer)
            or np.any(policy < 0) or np.any(policy >= m)):
        raise ValueError("policy must have shape (M,N) and contain valid edge IDs")
    current, ap = np.indices((m, n))
    actions = policy.ravel()
    future = actions[:, None] * n + np.arange(n)
    matrix = np.eye(m * n)
    rows = np.arange(m * n)
    matrix[rows[:, None], future] -= gamma * transition[ap.ravel()]
    immediate = migration[current, policy] + np.dot(transition, tx)[ap, policy]
    return np.linalg.solve(matrix, immediate.ravel()).reshape(m, n)


def pair_cost(topology, costs, same_world=True):
    """Return sync and load costs for the (M,M) choices of two next edges."""
    interaction = costs.sigma * topology.d_edge_edge if same_world else np.zeros_like(
        topology.d_edge_edge)
    different = 2 * max(0, 1 - costs.cap) * costs.lambda_load
    shared = max(0, 2 - costs.cap) * costs.lambda_load
    interaction += different
    interaction[np.diag_indices(topology.n_edges)] = shared
    return interaction


def _joint_expected(p1, p2, future):
    # Future indexes (edge1, edge2, next_ap1, next_ap2).
    return np.matmul(np.matmul(p1, future), p2.T)


def _joint_minimize(expected, migration, return_actions=False):
    # Minimize the additive migration terms in two passes. Block the largest temporaries.
    m, n = expected.shape[0], expected.shape[2]
    block = max(1, (64 * 1024 ** 2) // (8 * m * m * n * n))
    by_second = np.empty((m, m, n, n))
    second = np.empty((m, m, n, n), dtype=int) if return_actions else None
    reordered = expected.transpose(0, 2, 3, 1)
    for offset in range(0, m, block):
        bounds = slice(offset, offset + block)
        candidates = reordered[None, :, :, :, :] + migration[bounds, None, None, None, :]
        by_second[bounds] = candidates.min(axis=-1)
        if return_actions:
            second[bounds] = candidates.argmin(axis=-1)

    value = np.empty_like(expected)
    first = np.empty_like(value, dtype=int) if return_actions else None
    reordered = by_second.transpose(0, 2, 3, 1)
    for offset in range(0, m, block):
        bounds = slice(offset, offset + block)
        candidates = reordered[None, :, :, :, :] + migration[bounds, None, None, None, :]
        value[bounds] = candidates.min(axis=-1)
        if return_actions:
            first[bounds] = candidates.argmin(axis=-1)
    if not return_actions:
        return value

    m1, m2, n1, n2 = np.ogrid[:m, :m, :n, :n]
    a2 = second[m2, first, n1, n2]
    stays = np.abs(expected - value) <= 1e-12
    actions = np.stack((np.where(stays, m1, first), np.where(stays, m2, a2)), axis=-1)
    return actions


def joint_value_iteration_k2(p1, p2, tx, migration, interaction,
                             gamma=0.9, tol=1e-6, state_limit=2000000, hard_cap=None):
    """Solve the exact two-player MDP, returning (M,M,N,N) values and edge pairs."""
    start = time.perf_counter()
    threshold = _threshold(gamma, tol)
    n, m = tx.shape
    states = (n * m) ** 2
    if states > state_limit:
        raise ValueError("joint MDP needs {} states; configured limit is {}".format(
            states, state_limit))
    if p1.shape != (n, n) or p2.shape != (n, n):
        raise ValueError("both AP transition matrices must match the topology")
    if hard_cap is not None and m * hard_cap < 2:
        raise ValueError("players exceed total hard capacity")
    diagonal = np.arange(m) if hard_cap == 1 else None
    t = tx.T
    per_slot = t[:, None, :, None] + t[None, :, None, :] + interaction[:, :, None, None]
    value = np.zeros((m, m, n, n))
    iterations = 0
    while True:
        expected = _joint_expected(p1, p2, per_slot + gamma * value)
        if diagonal is not None:
            expected[diagonal, diagonal] = np.inf
        updated = _joint_minimize(expected, migration)
        iterations += 1
        if np.max(np.abs(updated - value)) < threshold:
            value = updated
            break
        value = updated
    expected = _joint_expected(p1, p2, per_slot + gamma * value)
    if diagonal is not None:
        expected[diagonal, diagonal] = np.inf
    policy = _joint_minimize(expected, migration, return_actions=True)
    return Solution(value, policy, iterations, time.perf_counter() - start, None)


def _fingerprint(arrays):
    return tuple((array.shape, hashlib.sha1(np.ascontiguousarray(array).tobytes()).digest())
                 for array in arrays)


def solve_cached(transition, tx, migration, gamma, interaction=None, state_limit=2000000, solver="vectorized", hard_cap=None):
    """Reuse single or joint solutions for identical matrices and discount in one process."""
    if interaction is None:
        key = (gamma, solver, _fingerprint((transition, tx, migration)))
        if key not in _SOLUTION_CACHE:
            solve = value_iteration_naive if solver == "naive" else value_iteration
            _SOLUTION_CACHE[key] = solve(transition, tx, migration, gamma)
    else:
        key = (gamma, state_limit, hard_cap, _fingerprint((transition, tx, migration, interaction)))
        if key not in _SOLUTION_CACHE:
            _SOLUTION_CACHE[key] = joint_value_iteration_k2(
                transition, transition, tx, migration, interaction, gamma,
                state_limit=state_limit, hard_cap=hard_cap)
    return _SOLUTION_CACHE[key]
