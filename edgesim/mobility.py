"""Markov AP transitions and playback of observed AP sessions."""
from collections import defaultdict
from functools import lru_cache
import json

import numpy as np


class MarkovMobility:
    """A row-stochastic (N, N) AP transition matrix."""

    def __init__(self, transition):
        self.P = np.asarray(transition, dtype=float)
        if (self.P.ndim != 2 or self.P.shape[0] != self.P.shape[1] or not self.P.size
                or not np.all(np.isfinite(self.P)) or np.any(self.P < 0)
                or not np.allclose(self.P.sum(axis=1), 1.0)):
            raise ValueError("P must be square with finite nonnegative rows summing to one")
        self.P = self.P / self.P.sum(axis=1, keepdims=True)

    def sample_path(self, n0, T, rng):
        """Sample T AP IDs, including the initial AP n0, using a RandomState."""
        if T < 1 or not 0 <= n0 < len(self.P):
            raise ValueError("path requires a valid starting AP and at least one slot")
        path = np.empty(T, dtype=int)
        path[0] = n0
        for slot in range(1, T):
            path[slot] = rng.choice(len(self.P), p=self.P[path[slot - 1]])
        return path


def ring_biased(n_aps, p_cw=0.6, p_ccw=0.1, p_stay=0.3):
    """Build ring mobility over n_aps ordered AP IDs using the given probabilities."""
    probabilities = np.asarray([p_cw, p_ccw, p_stay], dtype=float)
    if n_aps < 1 or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1.0):
        raise ValueError("ring mobility requires APs and probabilities summing to one")
    transition = np.zeros((n_aps, n_aps))
    ids = np.arange(n_aps)
    for offset, probability in zip((1, -1, 0), probabilities):
        transition[ids, (ids + offset) % n_aps] += probability
    return MarkovMobility(transition)


def ring_clockwise(n_aps):
    """Advance one AP clockwise per slot."""
    return ring_biased(n_aps, 1, 0, 0)


def ring_uniform(n_aps):
    """Give clockwise, counterclockwise and stationary moves equal probability."""
    return ring_biased(n_aps, 1.0 / 3, 1.0 / 3, 1.0 / 3)


def grid_neighbors(coordinates):
    """Return the 4-neighbour AP IDs for each integer cell coordinate."""
    cells = [tuple(cell) for cell in coordinates]
    ids = {cell: index for index, cell in enumerate(cells)}
    return [[ids[neighbor] for neighbor in (
        (row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
        if neighbor in ids] for row, col in cells]


def random_walk_grid(topology, p_stay=0.3):
    """Stay with probability p_stay or move uniformly to a 4-neighbour AP."""
    if not 0 <= p_stay <= 1:
        raise ValueError("p_stay must be in [0, 1]")
    transition = np.zeros((topology.n_aps, topology.n_aps))
    for index, neighbors in enumerate(grid_neighbors(topology.aps)):
        transition[index, index] = p_stay if neighbors else 1.0
        if neighbors:
            transition[index, neighbors] = (1 - p_stay) / len(neighbors)
    return MarkovMobility(transition)


class TraceMobility(MarkovMobility):
    """Play back AP slots from sessions and expose the training matrix P."""

    def __init__(self, sessions, transition, slot_s=None):
        super(TraceMobility, self).__init__(transition)
        self.sessions = list(sessions)
        self.slot_s = slot_s
        self.concurrent_windows = {}
        self.single_windows = {}
        for session in self.sessions:
            aps = np.asarray(session["aps"])
            if (aps.ndim != 1 or not aps.size or not np.issubdtype(aps.dtype, np.integer)
                    or np.any(aps < 0) or np.any(aps >= len(self.P))):
                raise ValueError("trace sessions must contain valid AP IDs")

    @classmethod
    def from_files(cls, sessions_path, transition_path, session_id=None, slot_s=None):
        """Load JSONL sessions and a NumPy training matrix, optionally selecting cab:start."""
        with open(sessions_path, encoding="utf-8") as stream:
            sessions = [json.loads(line) for line in stream if line.strip()]
        if session_id is not None:
            sessions = [session for session in sessions if session_id == "{}:{}".format(
                session["cab"], session["start_unix_s"])]
            if len(sessions) != 1:
                raise ValueError("expected one matching trace session: {}".format(session_id))
        return cls(sessions, np.load(transition_path, allow_pickle=False), slot_s)

    def sample_path(self, n0, T, rng):
        """Sample T consecutive observed slots, starting at n0 if specified."""
        if T < 1:
            raise ValueError("path requires at least one slot")
        if n0 is None:
            if T not in self.single_windows:
                self.single_windows[T] = np.cumsum(
                    [max(0, len(session["aps"]) - T + 1) for session in self.sessions])
            cumulative = self.single_windows[T]
            if not cumulative.size or not cumulative[-1]:
                raise ValueError("no observed path with {} slots".format(T))
            draw = rng.randint(cumulative[-1])
            index = np.searchsorted(cumulative, draw, side="right")
            offset = draw - (cumulative[index - 1] if index else 0)
            return np.asarray(self.sessions[index]["aps"][offset:offset + T], dtype=int)
        candidates = []
        for session in self.sessions:
            aps = session["aps"]
            candidates.extend((aps, start) for start in range(len(aps) - T + 1)
                              if aps[start] == n0)
        if not candidates:
            raise ValueError("no observed path with {} slots from AP {}".format(T, n0))
        aps, start = candidates[rng.randint(len(candidates))]
        return np.asarray(aps[start:start + T], dtype=int)


    @lru_cache(maxsize=768)
    def seeded_paths(self, players, slots, seed, n0=None):
        """Reuse deterministic trace windows as read-only (T,K) AP arrays."""
        rng = np.random.RandomState(seed)
        if players == 1:
            paths = self.sample_path(n0, slots, rng)[:, None]
        else:
            if n0 is not None:
                raise ValueError("concurrent trace playback chooses initial APs from observed locations")
            paths = self.concurrent_paths(players, slots, rng)
        paths.setflags(write=False)
        return paths

    def _eligible_windows(self, players, slots):
        key = (players, slots)
        if key in self.concurrent_windows:
            return self.concurrent_windows[key]
        events = defaultdict(list)
        candidates = []
        for session in self.sessions:
            if len(session["aps"]) < slots:
                continue
            start = session["start_unix_s"] // self.slot_s
            end = start + len(session["aps"]) - slots + 1
            cab = session["cab"]
            events[start].append((cab, 1))
            events[end].append((cab, -1))
            candidates.append((start, end, session))
        count = {}
        intervals, cumulative = [], []
        total = 0
        previous = None
        for boundary in sorted(events):
            if previous is not None and len(count) >= players:
                intervals.append(previous)
                total += boundary - previous
                cumulative.append(total)
            for cab, delta in events[boundary]:
                count[cab] = count.get(cab, 0) + delta
                if count[cab] == 0:
                    del count[cab]
            previous = boundary
        if not total:
            raise ValueError("no overlapping {}-slot window for {} distinct cabs".format(slots, players))
        bounds = np.asarray([(lower, upper) for lower, upper, _ in candidates])
        self.concurrent_windows[key] = (intervals, np.asarray(cumulative), bounds, candidates)
        return self.concurrent_windows[key]

    def concurrent_paths(self, players, slots, rng):
        """Sample a common start time and distinct cabs, returning AP IDs (T,K)."""
        return self.concurrent_episode(players, slots, rng)[0]

    def concurrent_episode(self, players, slots, rng):
        """Return AP paths (T,K), a shared Unix start time and K distinct cab IDs."""
        if not self.slot_s or slots < 1 or players < 1:
            raise ValueError("concurrent playback requires slot timing, players and slots")
        intervals, cumulative, bounds, candidates = self._eligible_windows(players, slots)
        draw = rng.randint(cumulative[-1])
        index = np.searchsorted(cumulative, draw, side="right")
        start = intervals[index] + draw - (cumulative[index - 1] if index else 0)
        by_cab = defaultdict(list)
        active = np.flatnonzero((bounds[:, 0] <= start) & (start < bounds[:, 1]))
        for candidate in active:
            lower, _, session = candidates[candidate]
            offset = start - lower
            by_cab[session["cab"]].append(session["aps"][offset:offset + slots])
        paths = []
        cabs = rng.choice(sorted(by_cab), size=players, replace=False).tolist()
        for cab in cabs:
            options = by_cab[cab]
            paths.append(options[rng.randint(len(options))])
        return np.asarray(paths, dtype=int).T, int(start * self.slot_s), cabs
