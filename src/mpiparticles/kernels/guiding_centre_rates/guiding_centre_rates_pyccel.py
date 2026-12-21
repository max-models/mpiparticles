"""The guiding-centre rates of every marker: ``dX/dt`` and ``dv_par/dt``.

The Pyccel version (CPU) of the ``guiding_centre_rates`` kernel; ``guiding_centre_rates_cuda.cu``
next to this file is the CUDA version (GPU), with the same arguments. Loaded by
`mpiparticles.kernels`; compiled with Pyccel with the block it imports
(``guiding_centre_pyccel.py``, inlined).

The marker arrays and the fields at the markers are float32 or float64 (one element type
``S`` per call); the arithmetic is float64 either way.
"""

from typing import TypeVar

from mpiparticles.kernels.guiding_centre_pyccel import gc_rates

# The markers' element type: float32 or float64, one compiled version each.
S = TypeVar("S", "float32", "float64")


def guiding_centre_rates(
    e_field: "S[:,:]",  # noqa: F821
    b_field: "S[:,:]",  # noqa: F821
    grad_b: "S[:,:]",  # noqa: F821
    curvature: "S[:,:]",  # noqa: F821
    v_par: "S[:]",  # noqa: F821
    mu: "S[:]",  # noqa: F821
    charge: float,
    mass: float,
    drift: "S[:,:]",  # noqa: F821
    accel: "S[:]",  # noqa: F821
) -> None:
    """Write ``dX/dt`` into ``drift`` ``(3, N)`` and ``dv_par/dt`` into ``accel`` ``(N,)``.

    The fields at the markers are ``(3, N)``: E, B (no zeros), grad |B| and the curvature
    ``(b . grad) b``; ``v_par`` and ``mu`` (the magnetic moment) are ``(N,)``.
    """
    num_markers = v_par.shape[0]
    # fmt: off
    #$ omp parallel for private(dx, dy, dz, dv) schedule(static)
    # fmt: on
    for marker in range(num_markers):
        dx, dy, dz, dv = gc_rates(
            float(e_field[0, marker]),
            float(e_field[1, marker]),
            float(e_field[2, marker]),
            float(b_field[0, marker]),
            float(b_field[1, marker]),
            float(b_field[2, marker]),
            float(grad_b[0, marker]),
            float(grad_b[1, marker]),
            float(grad_b[2, marker]),
            float(curvature[0, marker]),
            float(curvature[1, marker]),
            float(curvature[2, marker]),
            float(v_par[marker]),
            float(mu[marker]),
            charge,
            mass,
        )
        drift[0, marker] = dx
        drift[1, marker] = dy
        drift[2, marker] = dz
        accel[marker] = dv
