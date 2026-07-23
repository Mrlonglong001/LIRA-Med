"""Train-only EHR medication co-occurrence graph construction."""

from __future__ import annotations

import numpy as np


def build_train_ehr_adjacency(patients, num_medications: int) -> np.ndarray:
    """Build the binary medication co-occurrence graph from training patients."""
    adjacency = np.zeros((num_medications, num_medications), dtype=np.float32)
    for patient in patients:
        for visit in patient:
            medications = sorted({int(index) for index in visit[2]})
            for left_pos, left in enumerate(medications):
                for right in medications[left_pos + 1 :]:
                    adjacency[left, right] = 1.0
                    adjacency[right, left] = 1.0
    return adjacency


def graph_edge_count(adjacency: np.ndarray) -> int:
    """Return the number of undirected non-self edges."""
    binary = np.asarray(adjacency) > 0
    return int(np.triu(binary, k=1).sum())
