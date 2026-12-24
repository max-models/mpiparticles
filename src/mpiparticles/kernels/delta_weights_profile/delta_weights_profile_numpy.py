"""The NumPy version of the ``delta_weights_profile`` kernel, run when Pyccel is unavailable.

Same arguments and result as ``delta_weights_profile_pyccel.py``.
"""

from __future__ import annotations

import numpy as np


def delta_weights_profile(
    weights: np.ndarray,
    positions: np.ndarray,
    velocities: np.ndarray,
    log_f: np.ndarray,
    drift: np.ndarray,
    inverse_thermal: np.ndarray,
    log_peak: float,
    cosines: np.ndarray,
    layout: np.ndarray,
    out: np.ndarray,
) -> None:
    """Write ``w (1 - f0(x, v) / f_p)`` into ``out`` (see the Pyccel version)."""
    count = weights.shape[0]
    factors = [np.ones(count), np.ones(count)]  # of the density and the temperature
    total = np.ones(count)
    for (amplitude, wavenumber, phase), (axis, kind, last) in zip(
        cosines, layout, strict=True
    ):
        # (a dead marker's position may be anything)
        with np.errstate(invalid="ignore"):
            total += amplitude * np.cos(
                wavenumber * positions[axis].astype(float) + phase
            )
        if last:
            factors[kind] *= total
            total = np.ones(count)
    density, temperature = factors
    square = np.zeros(count)
    for component in range(velocities.shape[0]):
        scaled = velocities[component] - drift[component]
        square += (scaled * inverse_thermal[component]) ** 2
    # a marker without a weight has no f either
    with np.errstate(over="ignore", invalid="ignore"):
        exponent = log_peak + np.log(density)
        exponent -= 0.5 * velocities.shape[0] * np.log(temperature)
        exponent -= 0.5 * square / temperature + log_f
        values = -weights * np.expm1(exponent)
    out[:] = np.where(weights == 0.0, 0.0, values)
