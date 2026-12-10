"""Baseline placement strategies under next-slot action timing."""
from collections import namedtuple

import numpy as np


Observation = namedtuple("Observation", "placements aps")


def best_action(scores, current=None):
    """Return rowwise minimum actions, preferring a feasible current edge at ties."""
    winner = scores.argmin(axis=-1)
    if current is None:
        return winner
    rows = np.arange(len(winner))
    tied = np.abs(scores[rows, current] - scores[rows, winner]) <= 1e-12
    return np.where(tied, current, winner)


def occupancy(previous, batch, edges):
    """Count each current placement in a batched assignment."""
    counts = np.zeros((batch, edges), dtype=int)
    if previous is not None:
        np.add.at(counts, (np.arange(batch)[:, None], previous), 1)
    return counts


def assign_feasible(scores, cap, current=None, previous=None, forced=None):
    """Assign (B,K,M) costs in player-ID order to feasible edges, returning (B,K)."""
    batch, players, edges = scores.shape
    if players > cap * edges:
        raise ValueError("players exceed total hard capacity")
    assignments = np.empty((batch, players), dtype=int)
    assigned = occupancy(previous, batch, edges)
    rows = np.arange(batch)
    for player in range(players):
        if previous is not None:
            assigned[rows, previous[:, player]] -= 1
        raw = scores[:, player]
        preferred = None if current is None else current[:, player]
        if forced is not None:
            forced[:, player] = assigned[rows, best_action(raw, preferred)] >= cap
        candidates = np.where(assigned < cap, raw, np.inf)
        chosen = best_action(candidates, preferred)
        assignments[:, player] = chosen
        assigned[rows, chosen] += 1
    return assignments


class Never:
    """Keep the placement used at the start of the episode."""

    def reset(self, state):
        """Remember the initial length-K placement vector."""
        self.initial = state.placements.copy()

    def act(self, observation):
        """Return the length-K initial placement vector."""
        return self.initial.copy()


class Always:
    """Target the nearest edge to the observed AP in the next slot."""

    def __init__(self, topology, hard_cap=None):
        self.nearest = topology.nearest_edges
        self.distance = topology.d_ap_edge
        self.hard_cap = hard_cap

    def reset(self, state):
        """Initialize from a length-K observation without storing episode state."""

    def act(self, observation):
        """Return the length-K nearest-edge choices for the observed APs."""
        if self.hard_cap is not None:
            return assign_feasible(self.distance[observation.aps][None], self.hard_cap, previous=observation.placements[None])[0]
        return self.nearest[observation.aps]


class Myopic:
    """Choose the next edge by immediate expected transmission plus migration."""

    def __init__(self, topology, mobility, costs):
        self.expected = np.dot(mobility.P, costs.transmission(topology))
        self.migration = costs.migration(topology)
        self.hard_cap = costs.cap if costs.cap_mode == "hard" else None

    def reset(self, state):
        """Initialize from a length-K observation without storing episode state."""

    def act(self, observation):
        """Return K greedy actions, preferring the current edge at equal cost."""
        scores = self.migration[observation.placements] + self.expected[observation.aps]
        if self.hard_cap is not None:
            return assign_feasible(scores[None], self.hard_cap, observation.placements[None], observation.placements[None])[0]
        return best_action(scores, observation.placements)



class MDPSingle:
    """Choose independently from the single-player MDP policy for each player."""

    def __init__(self, solution, hard_cap=None, prefer_stay=True):
        self.policy = solution.policy
        self.q = solution.q
        self.hard_cap = hard_cap
        self.prefer_stay = prefer_stay

    def reset(self, state):
        """Accept the initial length-K observation."""

    def act(self, observation):
        """Return K optimal single-player edge choices."""
        if self.hard_cap is not None:
            scores = self.q[observation.placements, observation.aps]
            current = observation.placements[None] if self.prefer_stay else None
            return assign_feasible(scores[None], self.hard_cap, current, observation.placements[None])[0]
        return self.policy[observation.placements, observation.aps]


class MDPOptimalJoint(MDPSingle):
    """Use the exact joint solution for two players."""

    def act(self, observation):
        """Return the two edge choices indexed by the current joint state."""
        m1, m2 = observation.placements
        n1, n2 = observation.aps
        return self.policy[m1, m2, n1, n2]


class _SequentialMDP:
    def __init__(self, solution, topology, costs, worlds, prefer_stay=True):
        self.solution = solution
        self.distance = topology.d_edge_edge
        self.sigma = costs.sigma
        self.load_price = costs.lambda_load
        self.cap = costs.cap
        self.sync_prices = costs.sync_weights(worlds)
        self.hard = costs.cap_mode == "hard"
        self.prefer_stay = prefer_stay

    def reset(self, state):
        """Accept the initial length-K observation."""

    def ordered_actions(self, observation, order, forced=None):
        """Return placements for B scenarios with (B,K) observations and player orders."""
        previous = observation.placements
        placements = previous.copy()
        scores = self.solution.q[previous, observation.aps]
        batch, players = previous.shape
        rows = np.arange(batch)
        ids = np.arange(players)
        assigned = occupancy(previous, batch, self.distance.shape[0]) if self.hard else None
        if self.hard and players > self.cap * self.distance.shape[0]:
            raise ValueError("players exceed total hard capacity")
        for column in range(players):
            player = order[:, column]
            current = previous[rows, player]
            others = ids[None, :] != player[:, None]
            action_cost = scores[rows, player].copy()
            if self.sigma and players > 1:
                action_cost += np.sum(
                    self.distance[placements] * self.sync_prices[player, :, None], axis=1)
            if self.load_price:
                count = np.zeros_like(action_cost)
                np.add.at(count, (rows[:, None], placements), others)
                excess = count - self.cap
                action_cost += self.load_price * (np.maximum(0, excess + 1) - np.maximum(0, excess))
            if self.hard:
                assigned[rows, current] -= 1
                if forced is not None:
                    target = self._choose(action_cost, rows, current)
                    forced[rows, player] = assigned[rows, target] >= self.cap
                action_cost[assigned >= self.cap] = np.inf
            best = self._choose(action_cost, rows, current)
            placements[rows, player] = best
            if self.hard:
                assigned[rows, best] += 1
        return placements

    def _choose(self, action_cost, rows, current):
        minimum = action_cost.min(axis=1)
        ties = np.abs(action_cost - minimum[:, None]) <= 1e-12
        best = ties.argmax(axis=1)
        if self.prefer_stay:
            best = np.where(ties[rows, current], current, best)
        return best

    def _act(self, observation, order):
        return self.ordered_actions(
            Observation(observation.placements[None, :], observation.aps[None, :]),
            order[None, :])[0]


class MDPMMLF(_SequentialMDP):
    """Place players in descending order of the estimated gain from migrating."""

    def player_order(self, observation):
        """Return player IDs ordered by likelihood for a (B,K) batch of states."""
        q = self.solution.q[observation.placements, observation.aps]
        staying = np.take_along_axis(q, observation.placements[:, :, None], axis=2)[:, :, 0]
        np.put_along_axis(q, observation.placements[:, :, None], np.inf, axis=2)
        return np.argsort(-(staying - q.min(axis=2)), axis=1, kind="mergesort")

    def act(self, observation):
        """Return K sequential choices in descending migration-likelihood order."""
        batched = Observation(observation.placements[None, :], observation.aps[None, :])
        return self.ordered_actions(batched, self.player_order(batched))[0]


class MDPRandom(_SequentialMDP):
    """Use a uniform random player order to choose sequential placements."""

    def __init__(self, solution, topology, costs, worlds, rng, prefer_stay=True):
        super(MDPRandom, self).__init__(solution, topology, costs, worlds, prefer_stay)
        self.rng = rng

    def act(self, observation):
        """Return K sequential edge choices in policy-RNG order."""
        return self._act(observation, self.rng.permutation(len(observation.aps)))
