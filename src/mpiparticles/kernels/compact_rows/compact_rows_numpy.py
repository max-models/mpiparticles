"""The NumPy version of the ``compact_rows`` kernel, run when Pyccel is unavailable.

Same arguments and result as ``compact_rows_pyccel.py``.
"""

from __future__ import annotations

import numpy as np


def compact_rows(
    positions: np.ndarray,
    velocities: np.ndarray,
    weights: np.ndarray,
    ids: np.ndarray,
    extra: np.ndarray,
    alive: np.ndarray,
    start: int,
    stop: int,
    out: np.ndarray,
) -> None:
    """Keep the alive columns of ``start:stop`` from ``start`` on (see the Pyccel version)."""
    kept = np.flatnonzero(alive[start:stop]) + start
    count = int(kept.size)
    if count:
        target = slice(start, start + count)
        positions[:, target] = positions[:, kept]
        velocities[:, target] = velocities[:, kept]
        weights[target] = weights[kept]
        if ids.shape[0] == alive.shape[0]:
            ids[target] = ids[kept]
        if extra.shape[1] == alive.shape[0]:
            extra[:, target] = extra[:, kept]
    out[0] = count
