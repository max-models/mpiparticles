"""Pushing guiding centres: the drift-kinetic motion of strongly magnetized markers.

A guiding-centre marker keeps its full velocity ``v`` like any other (so loading, sources,
collisions and the kinetic energy treat it as usual): its parallel velocity is
``v_par = v . b`` and its magnetic moment ``mu = m v_perp^2 / (2 B)``, an invariant. A step
moves the guiding centre ``X`` and ``v_par`` by

    dX/dt     = v_par b + E x B / B^2 + (mu / (q B)) b x grad B + (m v_par^2 / (q B)) b x kappa,
    dv_par/dt = (q / m) E . b - (mu / m) b . grad B,

with ``kappa = (b . grad) b``, by a kick and a drift: ``v_par`` is kicked by the parallel and
mirror forces at the start, then ``X`` moves by the midpoint rule with the new ``v_par`` (the
fields at the start and at the midpoint). Along a uniform field this is the symplectic
kick-drift of a particle push: a bounce or a plasma oscillation along B keeps its energy
bounded, with no spurious growth or damping, and it is coupled to a field solve like the Boris
push (the field of the start of the step). Across the field the drifts have the midpoint
rule's second order in a given field. The step then stores ``v_par b + v_perp e_perp`` in the
new field with ``v_perp = sqrt(2 mu B / m)`` (the gyrophase carried along). Without the gyration
there is no ``omega_c dt`` limit; the polarization drift and finite-Larmor-radius effects
are left out.

:func:`guiding_centre_step` works on plain arrays, :func:`guiding_centre_push` on the
markers of a :class:`~mpiparticles.ParticleStore`. Both take the fields as a function of the
positions, ``fields(points) -> (E, B, grad_B, kappa)`` each ``(3, N)``: gathered from a grid
by the caller (mpifield) or prescribed. The markers may be float32 or float64; the fields at
the markers and the kernels take the markers' element type (float32 fields are cast to it).
In 1D and 2D the axes that are not simulated are ignorable: the drift along them is
dropped. The per-marker arithmetic is the blocks of
`mpiparticles.kernels.guiding_centre` (kernels ``guiding_centre_rates`` and
``guiding_centre_velocity``: Pyccel on the CPU, CUDA for CuPy arrays), which fused pushes of
other codes can include as well.
"""

from __future__ import annotations

from collections.abc import Callable

import cunumpy as xp
import scope_profiler as sp

from mpiparticles._profiling import PROFILE_TAGS
from mpiparticles._types import Array
from mpiparticles.kernels.guiding_centre_rates import kernel as rates_kernel
from mpiparticles.kernels.guiding_centre_velocity import kernel as velocity_kernel
from mpiparticles.store import ParticleStore

__all__ = [
    "GuidingCentreFields",
    "guiding_centre_push",
    "guiding_centre_step",
    "magnetic_moment",
]

#: ``fields(points)`` with ``points`` ``(ndim, N)``: E, B, grad |B| and the curvature
#: ``(b . grad) b`` at the points, each ``(3, N)``.
GuidingCentreFields = Callable[[Array], tuple[Array, Array, Array, Array]]


def magnetic_moment(velocities: Array, b_field: Array, mass: float) -> Array:
    """Return ``mu = m v_perp^2 / (2 B)`` of the ``(3, N)`` velocities in the field ``(3, N)``.

    Examples
    --------
    >>> import numpy as np
    >>> magnetic_moment(np.array([[1.0], [2.0], [0.0]]), np.array([[2.0], [0.0], [0.0]]), 1.0)
    array([1.])
    """
    module = xp.get_array_module(velocities)
    magnitude = module.sqrt(module.sum(b_field * b_field, axis=0))
    v_par = module.sum(velocities * b_field, axis=0) / magnitude
    v_perp_squared = module.maximum(
        module.sum(velocities * velocities, axis=0) - v_par * v_par, 0.0
    )
    return 0.5 * mass * v_perp_squared / magnitude


def _step_array(values: Array, module, dtype) -> Array:
    """Return ``values`` as a C-ordered array of ``dtype``, copied only where needed.

    Pyccel checks the strides, which a ``(3, 1)`` view can have of another shape; the
    buffers of a float32 store stay float32 (the kernels take one element type).
    """
    values = module.asarray(values)
    expected = tuple(
        int(module.prod(module.asarray(values.shape[a + 1 :]))) * values.itemsize
        for a in range(values.ndim)
    )
    if (
        values.dtype == dtype
        and values.flags.c_contiguous
        and tuple(values.strides) == expected
    ):
        return values
    out = module.empty(values.shape, dtype=dtype, order="C")
    out[...] = values
    return out


def _rates(here, v_par, mu, charge, mass, module, drift=None, accel=None):
    """Run ``rates_kernel`` in the fields ``here`` (C-ordered), into the buffers."""
    count = v_par.shape[0]
    drift = module.empty((3, count), dtype=v_par.dtype) if drift is None else drift
    accel = module.empty(count, dtype=v_par.dtype) if accel is None else accel
    rates_kernel(*here, v_par, mu, float(charge), float(mass), drift, accel)
    return drift, accel


@sp.profile("mpiparticles.guiding_centre_step", tags=PROFILE_TAGS)
def guiding_centre_step(
    positions: Array,
    velocities: Array,
    fields: GuidingCentreFields,
    dt: float,
    charge: float,
    mass: float,
) -> None:
    """Advance guiding centres by one kick-drift step, in place (see the module).

    Parameters
    ----------
    positions : array
        The guiding centres, ``(ndim, N)`` with ``ndim`` 1, 2 or 3, float32 or float64.
    velocities : array
        The stored velocities, ``(3, N)``, same element type as ``positions``: ``v_par``
        and ``mu`` are taken from them, and they are replaced by
        ``v_par b + v_perp e_perp`` in the field at the new position.
    fields : callable
        ``fields(points) -> (E, B, grad_B, kappa)``, each ``(3, N)`` at the ``(ndim, N)``
        points; ``B`` without zeros.
    dt : float
        The time step [s].
    charge, mass : float
        The charge [C] and mass [kg] of the species.

    Examples
    --------
    >>> import numpy as np
    >>> def uniform_fields(points):  # E_x = 1 V/m, B_z = 1 T: E x B drift of -1 m/s along y
    ...     n = points.shape[1]
    ...     e = np.tile([[1.0], [0.0], [0.0]], n)
    ...     b = np.tile([[0.0], [0.0], [1.0]], n)
    ...     return e, b, np.zeros((3, n)), np.zeros((3, n))
    >>> x, v = np.zeros((2, 1)), np.array([[3.0], [0.0], [0.0]])
    >>> guiding_centre_step(x, v, uniform_fields, dt=2.0, charge=1.0, mass=1.0)
    >>> x.ravel(), np.round(np.linalg.norm(v), 12)
    (array([ 0., -2.]), np.float64(3.0))
    """
    ndim = positions.shape[0]
    if velocities.shape[0] != 3:
        raise ValueError("guiding centres need three velocity components")
    if positions.shape[1] == 0:
        return
    module = xp.get_array_module(positions)
    if positions.dtype == velocities.dtype and positions.dtype in (
        module.float32,
        module.float64,
    ):
        dtype = positions.dtype
    else:
        dtype = module.float64
    stored = _step_array(velocities, module, dtype)
    work = _step_array(positions, module, dtype)
    here = tuple(_step_array(f, module, dtype) for f in fields(work))
    b_old = here[1]
    magnitude = module.sqrt(module.sum(b_old * b_old, axis=0))
    v_par = module.asarray(module.sum(stored * b_old, axis=0) / magnitude, dtype=dtype)
    mu = module.asarray(magnetic_moment(stored, b_old, mass), dtype=dtype)
    # the kick: v_par by the parallel and mirror forces at the start
    drift, accel = _rates(here, v_par, mu, charge, mass, module)
    v_par += dt * accel
    # the drift: the midpoint rule for X with the new v_par, in the given field
    _rates(here, v_par, mu, charge, mass, module, drift, accel)
    midpoint = work + 0.5 * dt * drift[:ndim]
    middle = tuple(_step_array(f, module, dtype) for f in fields(midpoint))
    _rates(middle, v_par, mu, charge, mass, module, drift, accel)
    work += dt * drift[:ndim]
    b_new = _step_array(fields(work)[1], module, dtype)
    velocity_kernel(stored, b_old, b_new, v_par, mu, float(mass))
    if stored is not velocities:
        velocities[...] = stored
    if work is not positions:
        positions[...] = work


@sp.profile("mpiparticles.guiding_centre_push", tags=PROFILE_TAGS)
def guiding_centre_push(
    store: ParticleStore,
    fields: GuidingCentreFields,
    dt: float,
    charge: float,
    mass: float,
) -> None:
    """Advance the alive markers of ``store`` by one guiding-centre step, in place.

    See :func:`guiding_centre_step`; the dead markers are not moved. The store needs three
    velocity components.

    Examples
    --------
    >>> import numpy as np
    >>> def mirror(points):  # B_x = 1 + x^2 along x: grad B = 2x along x
    ...     n = points.shape[1]
    ...     b = np.zeros((3, n)); b[0] = 1.0 + points[0] ** 2
    ...     g = np.zeros((3, n)); g[0] = 2.0 * points[0]
    ...     return np.zeros((3, n)), b, g, np.zeros((3, n))
    >>> store = ParticleStore(ndim=1, nvel=3)
    >>> _ = store.add(xp.asarray([[0.5]]), xp.asarray([[1.0], [1.0], [0.0]]))
    >>> guiding_centre_push(store, mirror, dt=0.01, charge=1.0, mass=1.0)
    """
    if store.nvel != 3:
        raise ValueError(
            f"guiding centres need three velocity components, the store has {store.nvel}"
        )
    length = store.length
    if length == 0:
        return
    module = xp.get_array_module(store.positions)
    rows = module.nonzero(store._alive[:length])[0]
    if rows.size == 0:
        return
    positions = _step_array(store.positions[:, rows], module, store.positions.dtype)
    velocities = _step_array(store.velocities[:, rows], module, store.velocities.dtype)
    guiding_centre_step(positions, velocities, fields, dt, charge, mass)
    store.positions[:, rows] = positions
    store.velocities[:, rows] = velocities
