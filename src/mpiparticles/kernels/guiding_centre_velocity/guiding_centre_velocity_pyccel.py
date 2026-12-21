"""The velocities to store after a guiding-centre step.

The Pyccel version (CPU) of the ``guiding_centre_velocity`` kernel;
``guiding_centre_velocity_cuda.cu`` next to this file is the CUDA version (GPU), with the
same arguments. Loaded by `mpiparticles.kernels`; compiled with Pyccel with the block it
imports (``guiding_centre_pyccel.py``, inlined).

The marker arrays and fields at the markers are float32 or float64 (one element type ``S``
per call); the arithmetic is float64 either way.
"""

from typing import TypeVar

from mpiparticles.kernels.guiding_centre_pyccel import gc_velocity

# The markers' element type: float32 or float64, one compiled version each.
S = TypeVar("S", "float32", "float64")


def guiding_centre_velocity(
    velocities: "S[:,:]",  # noqa: F821
    b_old: "S[:,:]",  # noqa: F821
    b_new: "S[:,:]",  # noqa: F821
    v_par: "S[:]",  # noqa: F821
    mu: "S[:]",  # noqa: F821
    mass: float,
) -> None:
    """Replace the ``(3, N)`` velocities by ``v_par b + v_perp e_perp`` in the new field, in place.

    ``b_old`` and ``b_new`` are the magnetic field at the markers before and after the step
    ``(3, N)``; ``v_par`` the new parallel velocities and ``mu`` the magnetic moments ``(N,)``.
    """
    num_markers = v_par.shape[0]
    # fmt: off
    #$ omp parallel for private(vx, vy, vz) schedule(static)
    # fmt: on
    for marker in range(num_markers):
        vx, vy, vz = gc_velocity(
            float(velocities[0, marker]),
            float(velocities[1, marker]),
            float(velocities[2, marker]),
            float(b_old[0, marker]),
            float(b_old[1, marker]),
            float(b_old[2, marker]),
            float(b_new[0, marker]),
            float(b_new[1, marker]),
            float(b_new[2, marker]),
            float(v_par[marker]),
            float(mu[marker]),
            mass,
        )
        velocities[0, marker] = vx
        velocities[1, marker] = vy
        velocities[2, marker] = vz
