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

:func:`mapped_guiding_centre_step` and :func:`mapped_guiding_centre_push` are for a strongly
curved field on a mesh that follows it, as in a tokamak: the positions are the logical
coordinates of a map, and the motion has ``B* = B + (m v_par / q) curl b``,

    dX/dt     = (v_par B* + E x b + (mu / q) b x grad B) / B*_par,
    dv_par/dt = -(B* / B*_par) . (mu grad B - q E) / m,         B*_par = b . B*,

so that the energy, the canonical momentum of a symmetry and the phase-space volume
``B*_par dX dv_par`` are constants of the equations, to all orders in the Larmor radius. In a
uniform field both steps are the same.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import cunumpy as xp
import scope_profiler as sp

from mpiparticles._profiling import PROFILE_TAGS
from mpiparticles._types import Array
from mpiparticles.kernels.gc_mapped_rates import kernel as mapped_rates_kernel
from mpiparticles.kernels.guiding_centre_rates import kernel as rates_kernel
from mpiparticles.kernels.guiding_centre_velocity import kernel as velocity_kernel
from mpiparticles.store import ParticleStore

__all__ = [
    "MIN_PARALLEL_FIELD",
    "GuidingCentreFields",
    "MappedGuidingCentreFields",
    "guiding_centre_push",
    "guiding_centre_step",
    "magnetic_moment",
    "mapped_guiding_centre_push",
    "mapped_guiding_centre_step",
]

#: ``fields(points)`` with ``points`` ``(ndim, N)``: E, B, grad |B| and the curvature
#: ``(b . grad) b`` at the points, each ``(3, N)``.
GuidingCentreFields = Callable[[Array], tuple[Array, Array, Array, Array]]

#: ``fields(points)`` with logical ``points`` ``(ndim, N)``: E, B, grad |B| and the curl of
#: ``b = B / |B|`` at the points, each ``(3, N)``, and the inverse Jacobian of the map,
#: ``(ndim, 3, N)``.
MappedGuidingCentreFields = Callable[[Array], tuple[Array, Array, Array, Array, Array]]

#: The smallest ``B*_par / |B|`` that `mapped_guiding_centre_step` accepts. The equations
#: hold where the ratio is near 1 and divide by it.
MIN_PARALLEL_FIELD = 0.1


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


def _working_arrays(positions, velocities):
    """Return the module, the element type and the C-ordered positions and velocities."""
    module = xp.get_array_module(positions)
    if positions.dtype == velocities.dtype and positions.dtype in (
        module.float32,
        module.float64,
    ):
        dtype = positions.dtype
    else:
        dtype = module.float64
    work = _step_array(positions, module, dtype)
    return module, dtype, work, _step_array(velocities, module, dtype)


def _parallel_state(stored, b_field, mass, module, dtype):
    """Return ``v_par`` and ``mu`` of the stored velocities in the field."""
    magnitude = module.sqrt(module.sum(b_field * b_field, axis=0))
    v_par = module.asarray(
        module.sum(stored * b_field, axis=0) / magnitude, dtype=dtype
    )
    return v_par, module.asarray(magnetic_moment(stored, b_field, mass), dtype=dtype)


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
    module, dtype, work, stored = _working_arrays(positions, velocities)
    here = tuple(_step_array(f, module, dtype) for f in fields(work))
    b_old = here[1]
    v_par, mu = _parallel_state(stored, b_old, mass, module, dtype)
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


def _mapped_fields(fields, points, module, dtype):
    """Return ``fields(points)`` as arrays for the kernel, their shapes checked."""
    values = tuple(_step_array(f, module, dtype) for f in fields(points))
    ndim, count = points.shape
    expected = ((3, count),) * 4 + ((ndim, 3, count),)
    if tuple(f.shape for f in values) != expected:
        raise ValueError(
            "fields(points) must return E, B, grad |B|, curl b and the inverse Jacobian of "
            f"shapes {expected}, got {tuple(f.shape for f in values)}"
        )
    return values


def _check_parallel_field(ratio, module) -> None:
    """Raise if ``B*_par`` of a marker is near zero, negative or not finite."""
    if float(module.min(ratio)) >= MIN_PARALLEL_FIELD:  # False for NaN
        return
    bad = module.nonzero(~(ratio >= MIN_PARALLEL_FIELD))[0]
    first = int(bad[0])
    raise ValueError(
        f"B*_par is below {MIN_PARALLEL_FIELD:g} B for {bad.size} of {ratio.shape[0]} "
        f"markers (marker {first}: {float(ratio[first]):.3g} B): v_par is too large for the "
        "curl of b there, and the guiding-centre equations do not hold; no marker was moved"
    )


@sp.profile("mpiparticles.mapped_guiding_centre_step", tags=PROFILE_TAGS)
def mapped_guiding_centre_step(
    positions: Array,
    velocities: Array,
    fields: MappedGuidingCentreFields,
    dt: float,
    charge: float,
    mass: float,
    iterations: int = 1,
) -> None:
    """Advance guiding centres with ``B*_par`` in logical coordinates, in place.

    The step is the kick-drift of :func:`guiding_centre_step`, with two evaluations of the
    acceleration in the kick (it depends on ``v_par`` through ``B*``) at the same fields. It
    is first order in ``dt``. In a static field that is symmetric about a midplane the errors
    of the energy and of the canonical toroidal momentum swing with the orbit and come back;
    only the momentum of passing markers also drifts, with about ``dt**3``: by 0.2 % of
    ``m v R`` in 310 transits of 32 steps each at a Larmor radius of 0.01 minor radii, and over
    20 times less with ``iterations=2``. In a field without that symmetry both also drift with about ``dt**2``, whatever
    ``iterations`` is.

    Parameters
    ----------
    positions : array
        The logical coordinates of the guiding centres, ``(ndim, N)`` with ``ndim`` 1, 2 or 3,
        float32 or float64 (float32 changes the energy error by less than 1e-5 of the energy
        in 1000 steps). Angles are not wrapped: a marker that crosses the seam goes on
        beyond the period, and ``fields`` must take such points (also those of the midpoint).
    velocities : array
        The stored velocities, ``(3, N)``, same element type as ``positions``, in the frame
        of the fields; replaced by ``v_par b + v_perp e_perp`` at the new position.
    fields : callable
        ``fields(points) -> (E, B, grad_B, curl_b, inverse_jacobian)`` at the logical points:
        the first four ``(3, N)`` with ``B`` without zeros, the last ``(ndim, 3, N)`` with
        ``d xi_i / d x_j``. The three components are those of any orthonormal right-handed
        frame, the same for all five: the Cartesian one, or a local one such as
        ``(R, phi, Z)``, with which the gyrophase turns.
    dt : float
        The time step [s].
    charge, mass : float
        The charge [C] and mass [kg] of the species.
    iterations : int
        The fixed-point iterations of the midpoint rule for the position, at least 1. Each
        evaluates ``fields`` once more: ``iterations + 2`` times in a step.

    Raises
    ------
    ValueError
        If ``B*_par`` of a marker is below `MIN_PARALLEL_FIELD` times ``|B|``; no marker is
        moved then.

    Examples
    --------
    >>> import numpy as np
    >>> def cylinder(points):  # B_z = 1 T and E_r = 1 V/m, logical (r, theta), frame (r, theta, z)
    ...     n, r = points.shape[1], points[0]
    ...     e = np.tile([[1.0], [0.0], [0.0]], n)
    ...     b = np.tile([[0.0], [0.0], [1.0]], n)
    ...     inverse = np.zeros((2, 3, n)); inverse[0, 0] = 1.0; inverse[1, 1] = 1.0 / r
    ...     return e, b, np.zeros((3, n)), np.zeros((3, n)), inverse
    >>> x, v = np.array([[2.0], [0.0]]), np.array([[3.0], [0.0], [0.0]])
    >>> mapped_guiding_centre_step(x, v, cylinder, dt=0.5, charge=1.0, mass=1.0)
    >>> x.ravel()  # the E x B drift of -1 m/s turns the marker at r = 2 m
    array([ 2.  , -0.25])
    """
    ndim, count = positions.shape
    if velocities.shape[0] != 3:
        raise ValueError("guiding centres need three velocity components")
    if iterations < 1:
        raise ValueError(f"the midpoint rule needs an iteration, got {iterations}")
    if count == 0:
        return
    module, dtype, work, stored = _working_arrays(positions, velocities)
    here = _mapped_fields(fields, work, module, dtype)
    b_old = here[1]
    v_par, mu = _parallel_state(stored, b_old, mass, module, dtype)
    drift = module.empty((ndim, count), dtype=dtype)
    accel, ratio = (module.empty(count, dtype=dtype) for _ in range(2))

    def rates(at, speed):
        mapped_rates_kernel(
            *at, speed, mu, float(charge), float(mass), drift, accel, ratio
        )

    # the kick, by the midpoint rule in v_par at the fields of the start
    rates(here, v_par)
    lowest = ratio.copy()
    rates(here, module.asarray(v_par + 0.5 * dt * accel, dtype=dtype))
    lowest = module.minimum(lowest, ratio)
    v_par += dt * accel
    # the drift: the midpoint rule for the position with the new v_par
    rates(here, v_par)
    _check_parallel_field(module.minimum(lowest, ratio), module)
    for _ in range(iterations):
        middle = _mapped_fields(fields, work + 0.5 * dt * drift, module, dtype)
        rates(middle, v_par)
        _check_parallel_field(ratio, module)
    moved = _step_array(work + dt * drift, module, dtype)
    b_new = _step_array(fields(moved)[1], module, dtype)
    velocity_kernel(stored, b_old, b_new, v_par, mu, float(mass))
    if stored is not velocities:
        velocities[...] = stored
    positions[...] = moved


def _push_alive(step, store, fields, dt, charge, mass) -> None:
    """Advance the alive markers of ``store`` with ``step``, in place."""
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
    step(positions, velocities, fields, dt, charge, mass)
    store.positions[:, rows] = positions
    store.velocities[:, rows] = velocities


@sp.profile("mpiparticles.guiding_centre_push", tags=PROFILE_TAGS)
def guiding_centre_push(
    store: ParticleStore,
    fields: GuidingCentreFields,
    dt: float,
    charge: float,
    mass: float,
    iterations: int = 1,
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
    _push_alive(guiding_centre_step, store, fields, dt, charge, mass)


@sp.profile("mpiparticles.mapped_guiding_centre_push", tags=PROFILE_TAGS)
def mapped_guiding_centre_push(
    store: ParticleStore,
    fields: MappedGuidingCentreFields,
    dt: float,
    charge: float,
    mass: float,
    iterations: int = 1,
) -> None:
    """Advance the alive markers of ``store`` in logical coordinates, in place.

    See :func:`mapped_guiding_centre_step`; the dead markers are not moved. The positions of
    the store are logical coordinates, and it needs three velocity components.

    Examples
    --------
    >>> import numpy as np
    >>> def stretched(points):  # x = 2 xi along B
    ...     n = points.shape[1]
    ...     b = np.zeros((3, n)); b[0] = 1.0
    ...     inverse = np.zeros((1, 3, n)); inverse[0, 0] = 0.5
    ...     return np.zeros((3, n)), b, np.zeros((3, n)), np.zeros((3, n)), inverse
    >>> store = ParticleStore(ndim=1, nvel=3)
    >>> _ = store.add(xp.asarray([[0.0]]), xp.asarray([[1.0], [1.0], [0.0]]))
    >>> mapped_guiding_centre_push(store, stretched, dt=0.5, charge=1.0, mass=1.0)
    >>> float(store.positions[0, 0])
    0.25
    """
    step = partial(mapped_guiding_centre_step, iterations=iterations)
    _push_alive(step, store, fields, dt, charge, mass)
