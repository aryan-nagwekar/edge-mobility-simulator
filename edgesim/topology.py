"""Grid topologies and portable map topology files."""
import json
import numbers

import numpy as np


class Topology:
    """AP and edge coordinates (N, 2) and (M, 2), with IDs equal to row indices."""

    def __init__(self, name, aps, edges, d_ap_edge, d_edge_edge,
                 unit="hops", central=None, metadata=None, ap_edge_hops=None):
        self.name = name
        self.aps = np.asarray(aps)
        self.edges = np.asarray(edges)
        self.d_ap_edge = np.asarray(d_ap_edge, dtype=float)
        self.d_edge_edge = np.asarray(d_edge_edge, dtype=float)
        self.unit = unit
        self.central = central
        self.metadata = dict(metadata or {})
        if not self.n_aps or not self.n_edges:
            raise ValueError("topology requires APs and edges")
        if self.aps.shape != (self.n_aps, 2) or self.edges.shape != (self.n_edges, 2):
            raise ValueError("coordinate arrays must have two columns")
        if unit not in ("hops", "km"):
            raise ValueError("distance unit must be hops or km")
        self.ap_edge_hops = np.asarray(
            self.d_ap_edge if ap_edge_hops is None and unit == "hops" else ap_edge_hops,
            dtype=float)
        for matrix, shape in (
            (self.d_ap_edge, (self.n_aps, self.n_edges)),
            (self.d_edge_edge, (self.n_edges, self.n_edges)),
            (self.ap_edge_hops, (self.n_aps, self.n_edges)),
        ):
            if matrix.shape != shape or not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
                raise ValueError("distance matrices must be finite, nonnegative and match topology")
        if not np.allclose(self.d_edge_edge, self.d_edge_edge.T) or np.any(
            np.diag(self.d_edge_edge) != 0
        ):
            raise ValueError("edge distances must be symmetric with a zero diagonal")
        self.nearest_edges = self.d_ap_edge.argmin(axis=1)

    @property
    def n_aps(self):
        """Return the number of APs."""
        return len(self.aps)

    @property
    def n_edges(self):
        """Return the number of placement sites."""
        return len(self.edges)


def _ring(first, last):
    return ([(first, col) for col in range(first, last + 1)]
            + [(row, last) for row in range(first + 1, last + 1)]
            + [(last, col) for col in range(last - 1, first - 1, -1)]
            + [(row, first) for row in range(last - 1, first, -1)])


def _grid(name, aps, edges, central=None):
    aps, edges = np.asarray(aps), np.asarray(edges)
    return Topology(name, aps, edges, manhattan(aps, edges),
                    manhattan(edges, edges), central=central)


def manhattan(left, right):
    """Return the (len(left), len(right)) Manhattan distances in cell hops."""
    return np.abs(np.asarray(left)[:, None, :] - np.asarray(right)[None, :, :]).sum(axis=2)


def grid_ring(k):
    """Build a two-ring grid of side k with distances in hops."""
    if k not in (7, 9, 11, 15, 21):
        raise ValueError("ring side must be 7, 9, 11, 15 or 21")
    return _grid("grid{}".format(k), _ring(0, k - 1), _ring(1, k - 2),
                 (k // 2, k // 2))


def grid7():
    """Build the 7 by 7 paper grid, numbered clockwise from each ring's top left."""
    return grid_ring(7)


def grid_full(k, stride):
    """Build a full k by k AP grid with edge sites every stride cells."""
    if any(not isinstance(x, numbers.Integral) or x < 1 for x in (k, stride)):
        raise ValueError("grid size and edge stride must be positive integers")
    aps = [(row, col) for row in range(k) for col in range(k)]
    edges = [(row, col) for row in range(0, k, stride) for col in range(0, k, stride)]
    return _grid("grid_full{}_stride{}".format(k, stride), aps, edges)


def load_npz(path, metric=None):
    """Read topology arrays from NPZ, optionally selecting hops or km."""
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(data["metadata_json"].item())
        selected = metadata["distance_unit"] if metric is None else metric
        if selected not in metadata["available_metrics"]:
            raise ValueError("distance metric {} unavailable in {}".format(selected, path))
        suffix = "" if selected == metadata["distance_unit"] else "_" + selected
        return Topology(metadata["name"], data["ap_coords"], data["edge_coords"],
                        data["D_ap_edge" + suffix], data["D_edge_edge" + suffix],
                        unit=selected, metadata=metadata, ap_edge_hops=data["D_ap_edge_hops"])
