"""Transmission, migration and multiplayer costs in model cost units."""
import numpy as np


class CostModel:
    """Price topology distances and edge occupancy in cost units."""

    def __init__(self, alpha=1.0, beta_fixed=0, beta_dist=0, sigma=None, lambda_load=0, cap=1, cap_mode="soft", sync_mode="pair_sum"):
        self.alpha = alpha
        self.beta_fixed = beta_fixed
        self.beta_dist = beta_dist
        self.sigma = 0.5 * alpha if sigma is None else sigma
        if cap_mode not in ("soft", "hard") or sync_mode not in ("pair_sum", "world_mean"):
            raise ValueError("invalid capacity or sync mode")
        self.lambda_load = lambda_load if cap_mode == "soft" else 0
        self.cap_mode = cap_mode
        self.sync_mode = sync_mode
        self.cap = cap
        rates = (alpha, beta_fixed, beta_dist, self.sigma, lambda_load, cap)
        if not np.all(np.isfinite(rates)) or min(rates) < 0 or alpha == 0:
            raise ValueError("cost parameters must be finite and nonnegative, with positive alpha")

    def transmission(self, topology):
        """Return the (N, M) transmission cost matrix."""
        return self.alpha * topology.d_ap_edge

    def migration(self, topology):
        """Return the (M, M) migration cost matrix with a zero diagonal."""
        matrix = self.beta_fixed + self.beta_dist * topology.d_edge_edge
        np.fill_diagonal(matrix, 0)
        return matrix

    def sync_weights(self, worlds):
        """Return (K,K) same-world pair prices in cost units per unit distance."""
        same_world = worlds[:, None] == worlds[None, :]
        weights = same_world.astype(float) * self.sigma
        if self.sync_mode == "world_mean":
            weights /= np.maximum(1, same_world.sum(axis=1) - 1)[:, None]
        np.fill_diagonal(weights, 0)
        return weights

    def interaction(self, topology, placements, worlds, pair_weights=None):
        """Return sync and overload costs for length-K placements and world IDs."""
        left, right = np.triu_indices(len(placements), k=1)
        weights = self.sync_weights(worlds) if pair_weights is None else pair_weights
        sync = (weights[left, right] * topology.d_edge_edge[
            placements[left], placements[right]]).sum()
        load = 0.0
        if self.lambda_load:
            counts = np.bincount(placements, minlength=topology.n_edges)
            load = self.lambda_load * np.maximum(0, counts - self.cap).sum()
        return float(sync), float(load)
