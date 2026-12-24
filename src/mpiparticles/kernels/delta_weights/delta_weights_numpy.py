"""The NumPy version of the ``delta_weights`` kernel, run when Pyccel is unavailable.

Same arguments and result as ``delta_weights_pyccel.py``.
"""

from __future__ import annotations

import numpy as np


def delta_weights(
    weights: np.ndarray,
    velocities: np.ndarray,
    log_f: np.ndarray,
    drift: np.ndarray,
    inverse_thermal: np.ndarray,
    log_peak: float,
    out: np.ndarray,
) -> None:
    """Write ``w (1 - f0(v) / f_p)`` into ``out`` (see the Pyccel version)."""
    square = np.zeros(weights.shape[0])
    for component in range(velocities.shape[0]):
        scaled = velocities[component] - drift[component]
        square += (scaled * inverse_thermal[component]) ** 2
    # a marker without a weight has no f either
    with np.errstate(over="ignore", invalid="ignore"):
        values = -weights * np.expm1(log_peak - 0.5 * square - log_f)
    out[:] = np.where(weights == 0.0, 0.0, values)
