"""Fixed electrode geometry graph: no labels or cohort statistics are used."""

import numpy as np


def electrode_graph(channels, montage="colin27_1005", neighbors=4, kind="spatial"):
    """Symmetric k-nearest-neighbor graph with self loops and D^-1/2 A D^-1/2."""
    import mne

    n = len(channels)
    if n < 2 or len(set(channels)) != n:
        raise ValueError("Need at least two unique electrode names")
    if kind == "identity":
        return np.eye(n, dtype=np.float32)
    if kind != "spatial" or not 1 <= int(neighbors) < n:
        raise ValueError("Use spatial/identity graph and 1 <= neighbors < channels")
    positions = mne.channels.make_standard_montage(montage).get_positions()["ch_pos"]
    missing = set(channels) - set(positions)
    if missing:
        raise ValueError(f"No montage coordinates for {sorted(missing)}")
    xyz = np.stack([positions[ch] for ch in channels])
    distances = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    adjacency = np.eye(n)
    for node, nearest in enumerate(np.argsort(distances, axis=1)[:, :int(neighbors)]):
        adjacency[node, nearest] = 1
    adjacency = np.maximum(adjacency, adjacency.T)
    degree = adjacency.sum(axis=1) ** -0.5
    return (degree[:, None] * adjacency * degree[None, :]).astype(np.float32)
