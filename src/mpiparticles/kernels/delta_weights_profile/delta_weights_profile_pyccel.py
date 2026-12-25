"""The delta-f weights of the markers for a Maxwellian background with cosine profiles.

The Pyccel version (CPU) of the ``delta_weights_profile`` kernel; ``delta_weights_profile_cuda.cu``
next to this file is the CUDA version (GPU), with the same arguments. ``delta_weights`` is the
kernel of a homogeneous background.
"""

from math import cos, expm1, log
from typing import TypeVar

# The markers' element type: float32 or float64, one compiled version each.
S = TypeVar("S", "float32", "float64")


def delta_weights_profile(
    weights: "S[:]",
    positions: "S[:,:]",
    velocities: "S[:,:]",
    log_f: "S[:]",
    drift: "float64[:]",
    inverse_thermal: "float64[:]",
    log_peak: float,
    cosines: "float64[:,:]",
    layout: "int64[:,:]",
    out: "S[:]",
) -> None:
    """Write ``w (1 - f0(x, v) / f_p)`` of every marker into ``out``.

    ``weights``, ``log_f`` (the logarithm of ``f_p``) and ``out`` are ``(N,)``, ``positions``
    ``(ndim, N)`` and ``velocities`` ``(nvel, N)``; ``drift`` and ``inverse_thermal``
    ``(nvel,)`` and ``log_peak`` (the logarithm of the peak of ``f0``) describe the background
    at the mean density and temperature. Row ``i`` of ``cosines`` is an amplitude, a wavenumber
    and a phase, of ``layout`` the axis, 0 for the density or 1 for the temperature, and 1 at the
    last cosine of an axis: the factors ``1 + sum`` of the axes multiply. Computed in float64
    for float32 markers too. A marker of weight zero gets zero.
    """
    nvel = velocities.shape[0]
    count = cosines.shape[0]
    # fmt: off
    #$ omp parallel for private(square, scaled, component, row, total, density, temperature, exponent) schedule(static)
    # fmt: on
    for marker in range(weights.shape[0]):
        if weights[marker] == 0.0:
            out[marker] = 0.0
        else:
            density = 1.0
            temperature = 1.0
            total = 1.0
            for row in range(count):
                total += cosines[row, 0] * cos(
                    cosines[row, 1] * positions[layout[row, 0], marker]
                    + cosines[row, 2]
                )
                if layout[row, 2] == 1:
                    if layout[row, 1] == 0:
                        density = density * total
                    else:
                        temperature = temperature * total
                    total = 1.0
            square = 0.0
            for component in range(nvel):
                scaled = velocities[component, marker] - drift[component]
                scaled = scaled * inverse_thermal[component]
                square += scaled * scaled
            exponent = log_peak + log(density) - 0.5 * nvel * log(temperature)
            exponent = exponent - 0.5 * square / temperature
            # (log_f in the assignment above would give a float32 marker's exponent
            # another type, which Pyccel does not compile)
            out[marker] = -weights[marker] * expm1(exponent - log_f[marker])
