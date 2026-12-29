"""The NumPy version of the ``gc_mapped_rates`` kernel.

The reference of the C++ and CUDA versions (same arguments), run without a C++ compiler.
"""

from typing import TypeVar

from mpiparticles.kernels.guiding_centre import guiding_centre_star_rates

# the element type of the markers' arrays, for the C++ version too
S = TypeVar("S", "float32", "float64")  # noqa: F821


def gc_mapped_rates(
    e_field: "S[:,:]",  # noqa: F722
    b_field: "S[:,:]",  # noqa: F722
    grad_b: "S[:,:]",  # noqa: F722
    curl_unit_b: "S[:,:]",  # noqa: F722
    inverse_jacobian: "S[:,:,:]",  # noqa: F722
    v_par: "S[:]",  # noqa: F722
    mu: "S[:]",  # noqa: F722
    charge: float,
    mass: float,
    drift: "S[:,:]",  # noqa: F722
    accel: "S[:]",  # noqa: F722
    ratio: "S[:]",  # noqa: F722
) -> None:
    r"""Write the rates of guiding centres in the logical coordinates of a map.

    Parameters
    ----------
    e_field, b_field, grad_b, curl_unit_b : np.ndarray
        E, B (no zeros), grad |B| and curl (B / |B|) at the markers, ``(3, N)``, in one
        orthonormal right-handed frame.
    inverse_jacobian : np.ndarray
        $\partial\xi_i / \partial x_j$ at the markers, ``(ndim, 3, N)``, $x_j$ in that frame.
    v_par, mu : np.ndarray
        The parallel velocities and the magnetic moments, ``(N,)``.
    charge, mass : float
        The charge and the mass of the species.
    drift : np.ndarray
        Output: $d\xi/dt$, ``(ndim, N)``.
    accel : np.ndarray
        Output: $dv_\parallel/dt$, ``(N,)``.
    ratio : np.ndarray
        Output: $B^*_\parallel / |B|$, ``(N,)``.
    """
    velocity, accel[...], ratio[...] = guiding_centre_star_rates(
        e_field, b_field, grad_b, curl_unit_b, v_par, mu, charge, mass
    )
    for axis in range(drift.shape[0]):
        row = inverse_jacobian[axis]
        drift[axis] = row[0] * velocity[0] + row[1] * velocity[1] + row[2] * velocity[2]
