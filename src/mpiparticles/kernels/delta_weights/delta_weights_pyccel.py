"""The delta-f weights of the markers for a Maxwellian background.

The Pyccel version (CPU) of the ``delta_weights`` kernel; ``delta_weights_cuda.cu`` next to
this file is the CUDA version (GPU), with the same arguments.
"""

from math import expm1
from typing import TypeVar

# The markers' element type: float32 or float64, one compiled version each.
S = TypeVar("S", "float32", "float64")


def delta_weights(
    weights: "S[:]",
    velocities: "S[:,:]",
    log_f: "S[:]",
    drift: "float64[:]",
    inverse_thermal: "float64[:]",
    log_peak: float,
    out: "S[:]",
) -> None:
    """Write ``w (1 - f0(v) / f_p)`` of every marker into ``out``.

    ``weights``, ``log_f`` (the logarithm of ``f_p``) and ``out`` are ``(N,)``,
    ``velocities`` ``(nvel, N)``; ``drift`` and ``inverse_thermal`` ``(nvel,)`` and
    ``log_peak`` (the logarithm of the peak of ``f0``) describe the background. The exponent
    is computed in float64 for float32 markers too. A marker of weight zero gets zero.
    """
    nvel = velocities.shape[0]
    # fmt: off
    #$ omp parallel for private(square, scaled, component) schedule(static)
    # fmt: on
    for marker in range(weights.shape[0]):
        if weights[marker] == 0.0:
            out[marker] = 0.0
        else:
            square = 0.0
            for component in range(nvel):
                scaled = velocities[component, marker] - drift[component]
                scaled = scaled * inverse_thermal[component]
                square += scaled * scaled
            out[marker] = -weights[marker] * expm1(
                log_peak - 0.5 * square - log_f[marker]
            )
