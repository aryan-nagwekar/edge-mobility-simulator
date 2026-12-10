"""JSON experiment configuration and stable run identity."""
import hashlib
import itertools
import json
import math


class RunConfig:
    """A JSON-compatible run specification with slot count T and seed index."""

    def __init__(self, experiment="local", topology="grid7", mobility="ring_clockwise",
                 trace_split=None, strategy="Always", rho=0.0, beta_dist=0.0,
                 sigma=0.5, gamma=0.9, n_players=1, seed=0, T=25, alpha=1.0,
                 lambda_load=0.0, cap=1, base_ms=5.0, per_hop_ms=2.0, n0=None,
                 worlds=None, topology_path=None, metric=None, grid_size=None,
                 edge_stride=4, p_stay=0.3, trace_session_id=None, per_slot=False,
                 joint_state_limit=2000000, solver="vectorized",
                 cap_mode="soft", sync_mode="pair_sum"):
        values = locals().copy()
        del values["self"]
        self.__dict__.update(values)
        self.validate()

    def validate(self):
        """Validate run scalars, initial AP IDs and shared-world labels."""
        for field in ("T", "n_players", "edge_stride", "joint_state_limit"):
            if type(getattr(self, field)) is not int or getattr(self, field) < 1:
                raise ValueError("{} must be a positive integer".format(field))
        if self.cap_mode not in ("soft", "hard"):
            raise ValueError("cap_mode must be soft or hard")
        if self.sync_mode not in ("pair_sum", "world_mean"):
            raise ValueError("sync_mode must be pair_sum or world_mean")
        if self.cap_mode == "hard" and self.cap < 1:
            raise ValueError("hard capacity must be at least one")
        if self.solver not in ("vectorized", "naive"):
            raise ValueError("solver must be vectorized or naive")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer index")
        for field in ("rho", "beta_dist", "sigma", "alpha", "lambda_load", "cap",
                      "base_ms", "per_hop_ms", "gamma", "p_stay"):
            value = getattr(self, field)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("{} must be finite and nonnegative".format(field))
        if not 0 < self.gamma < 1 or self.alpha <= 0 or self.p_stay > 1:
            raise ValueError("require gamma in (0, 1), alpha > 0 and p_stay in [0, 1]")
        if self.n0 is not None:
            if type(self.n0) is not list or len(self.n0) != self.n_players:
                raise ValueError("n0 must contain one AP ID per player")
            if any(type(ap) is not int or ap < 0 for ap in self.n0):
                raise ValueError("initial AP IDs must be nonnegative integers")
        if self.worlds is not None:
            if type(self.worlds) is not list or len(self.worlds) != self.n_players:
                raise ValueError("worlds must contain one world ID per player")
            if any(type(world) is not int for world in self.worlds):
                raise ValueError("world IDs must be integers")
        if type(self.cap) is not int:
            raise ValueError("cap must be an integer number of players")
        if self.trace_split not in (None, "train", "test"):
            raise ValueError("trace_split must be train or test")
        if self.trace_session_id is not None and (
            self.mobility != "trace" or not isinstance(self.trace_session_id, str)
        ):
            raise ValueError("trace_session_id requires trace mobility and a string ID")
        if self.mobility == "trace" and (self.trace_split is None or not self.topology_path):
            raise ValueError("trace mobility requires a topology path and a train or test split")
        if self.grid_size is not None and (type(self.grid_size) is not int or self.grid_size < 1):
            raise ValueError("grid_size must be a positive integer")

    def to_dict(self):
        """Return an independent dictionary for JSON serialization."""
        return {key: value[:] if isinstance(value, list) else value
                for key, value in self.__dict__.items()}

    @classmethod
    def from_dict(cls, values):
        """Construct a validated configuration from a JSON object."""
        return cls(**values)

    @property
    def config_id(self):
        """Return the first 16 hex characters of the canonical JSON SHA-1."""
        values = self.to_dict()
        # The original model's implicit switches keep its existing run identities.
        if values["cap_mode"] == "soft":
            del values["cap_mode"]
        if values["sync_mode"] == "pair_sum":
            del values["sync_mode"]
        canonical = json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:16]


def expand_experiment(spec):
    """Yield run configs from the Cartesian product of sorted JSON grid keys."""
    defaults = dict(spec.get("defaults", {}), experiment=spec["experiment"])
    grid = spec["grid"]
    for case in spec.get("cases", [{}]):
        axes = dict(grid, **case)
        keys = sorted(axes)
        for combination in itertools.product(*(axes[key] for key in keys)):
            yield RunConfig.from_dict(dict(defaults, **dict(zip(keys, combination))))
