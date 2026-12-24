"""The NumPy version of the ``sort_rows`` kernel, run when no compiler is available."""

from __future__ import annotations

import numpy as np


def sort_rows(
    positions: np.ndarray,
    velocities: np.ndarray,
    weights: np.ndarray,
    ids: np.ndarray,
    extra: np.ndarray,
    order: np.ndarray,
) -> None:
    """Reorder the first ``len(order)`` columns of every field by the permutation ``order``."""
    end = order.shape[0]
    capacity = positions.shape[1]
    positions[:, :end] = positions[:, order]
    velocities[:, :end] = velocities[:, order]
    weights[:end] = weights[order]
    if ids.shape[0] == capacity:
        ids[:end] = ids[order]
    if extra.shape[1] == capacity:
        extra[:, :end] = extra[:, order]
