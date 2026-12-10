"""Reproducible seeds independent of process and partition order."""
import hashlib
import json


def seed_for(config_id, seed_index):
    """Derive a nonnegative 31-bit RandomState seed from a config and index."""
    payload = config_id + str(seed_index)
    return int(hashlib.sha1(payload.encode("utf-8")).hexdigest(), 16) % (2 ** 31)


def path_seed_for(config):
    """Derive a 31-bit seed shared by strategies facing the same mobility conditions."""
    fields = ("topology", "topology_path", "grid_size", "edge_stride", "mobility",
              "p_stay", "trace_split", "trace_session_id", "n0", "n_players", "T")
    payload = json.dumps({key: getattr(config, key) for key in fields},
                         sort_keys=True, separators=(",", ":"))
    return seed_for(payload, config.seed)
