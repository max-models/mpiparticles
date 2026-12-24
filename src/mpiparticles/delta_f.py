r"""Markers that carry only ``f - f0``: the control variate for a known background ``f0``.

The noise of a marker sum goes with the markers' weights. If the distribution ``f`` stays
close to a known ``f0``, only the difference has to come from the markers, and the noise
scales with the perturbation instead of the density. Every marker keeps its full weight ``w``
and the logarithm of the value ``f_p`` that ``f`` had at the marker when it was loaded
(:func:`loading_log_f`). Without collisions and sources ``f`` is constant along an orbit
(Liouville), so at any later time

.. math::

    \delta w = w \left(1 - \frac{f_0(v)}{f_p}\right)

is the marker's part of ``f - f0`` (:func:`delta_weights`): nothing is integrated in time, and
the dynamics stay the full nonlinear ones. A sum over the markers with ``dw`` plus the known
integral of ``f0`` has the right mean for any ``f0``; a poor choice costs noise, not
correctness. It pays while ``|f - f0| << f``. When ``f0`` has a hotter or denser tail than
the load, a few markers there get large ``dw`` and the noise can exceed that of the full
weights.

The background is a homogeneous Maxwellian with a drift and a thermal speed ``sqrt(T/m)`` for
each velocity component. The logarithm is stored because the tails of ``f`` underflow in
float32, and ``dw`` comes from ``expm1`` of the difference of two logarithms, so a small
perturbation loses no digits. The round-off of ``dw / w`` is that of ``ln f`` itself: about
1e-14 in float64 and 1e-5 in float32, so a perturbation below 1e-4 needs float64 markers. In
float32 it grows with the drift over the thermal speed, as the velocity itself is rounded
(2e-5 for 1 eV electrons at 5e7 m/s).

Keep the logarithm in an extra column of the store, which follows the markers through
sorting, compaction and migration:

>>> import numpy as np
>>> from mpiparticles import ParticleStore, delta_weights, maxwellian_log_f
>>> background = dict(density=2.0, drift=(0.0,), thermal_speeds=(1.0,))
>>> velocities = np.array([[-1.0, 0.0, 2.0]])
>>> store = ParticleStore(ndim=1, nvel=1, track_ids=False, extra=("log_f",))
>>> log_f = maxwellian_log_f(velocities, **background)
>>> store.add(np.zeros((1, 3)), velocities, 1.0, extra={"log_f": log_f})
>>> store.velocities[0, 1] = 1.0  # a kick moves the marker to where f0 is smaller
>>> n = store.length  # compact() first, or zero the weights of dead markers
>>> dw = delta_weights(
...     store.weights[:n], store.velocities[:, :n], store.extra("log_f")[:n], **background
... )
>>> (dw.round(3) + 0.0).tolist()
[0.0, 0.393, 0.0]
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import cunumpy as xp
import numpy as np
import scope_profiler as sp
from methodcard import method
from plasma_params import InitialLoading

from mpiparticles._profiling import PROFILE_TAGS
from mpiparticles._types import Array
from mpiparticles.kernels.delta_weights import kernel as DELTA_WEIGHTS

__all__ = ["delta_weights", "loading_log_f", "maxwellian_log_f"]


def _maxwellian(
    nvel: int, density: float, drift: Sequence[float], thermal_speeds: Sequence[float]
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the drift, ``1 / v_th`` per component and the logarithm of the peak of ``f``."""
    if not (math.isfinite(density) and density > 0.0):
        raise ValueError(f"the density must be > 0 and finite, got {density}")
    drifts = np.asarray(drift, dtype=float).reshape(-1)
    speeds = np.asarray(thermal_speeds, dtype=float).reshape(-1)
    for name, values in (("drift", drifts), ("thermal_speeds", speeds)):
        if values.shape != (nvel,):
            raise ValueError(
                f"{name} needs one value per velocity component ({nvel}), got {values.size}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must be finite, got {values.tolist()}")
    if not np.all(speeds > 0.0):
        raise ValueError(
            "thermal_speeds must be > 0 (a cold component has no finite f), got "
            f"{speeds.tolist()}"
        )
    peak = math.log(density) - float(
        np.sum(np.log(speeds)) + 0.5 * nvel * math.log(2.0 * math.pi)
    )
    return drifts, 1.0 / speeds, peak


def maxwellian_log_f(
    velocities: Array,
    density: float,
    drift: Sequence[float],
    thermal_speeds: Sequence[float],
) -> Array:
    """Return ``ln f`` of a drifting Maxwellian at ``velocities``.

    Parameters
    ----------
    velocities : array, shape (nvel, n)
        Velocities [m/s].
    density : float
        Number density [1/m^3] (per area in the axes that are not resolved, or in any
        unit, as long as every ``ln f`` that is compared uses the same).
    drift, thermal_speeds : sequence of float, length nvel
        Mean velocity and ``sqrt(T/m)`` of each component [m/s].

    Returns
    -------
    array, shape (n,)
        ``ln f``, float64.
    """
    module = xp.get_array_module(velocities)
    if velocities.ndim != 2:
        raise ValueError(f"velocities must be (nvel, n), got {velocities.shape}")
    nvel = int(velocities.shape[0])
    drifts, inverse, peak = _maxwellian(nvel, density, drift, thermal_speeds)
    square = module.zeros(velocities.shape[1], dtype=float)
    for component in range(nvel):
        scaled = velocities[component].astype(float) - float(drifts[component])
        scaled *= float(inverse[component])
        square += scaled * scaled
    return peak - 0.5 * square


def loading_log_f(
    loading: InitialLoading,
    positions: Array,
    velocities: Array,
    lower: Sequence[float],
    upper: Sequence[float],
    density: float,
    thermal_speeds: Sequence[float],
) -> Array:
    """Return ``ln f`` of the distribution a load was drawn from, at its markers.

    The Maxwellian of the loading times its density perturbations, at the positions the
    markers have after the load. A ``jitter`` moves the markers after the density profile
    was drawn, which damps a perturbation of wavenumber ``k`` by
    ``exp(-(k jitter L)^2 / 2)``: that profile is used. Importance-sampled markers need the
    same value: ``f``, not the sampling density, since their weight is ``f / s`` already.

    Parameters
    ----------
    loading : plasma_params.InitialLoading
        The drift, the perturbations and the jitter.
    positions : array, shape (ndim, n)
        The loaded positions.
    velocities : array, shape (nvel, n)
        The loaded velocities.
    lower, upper : sequence of float, length ndim
        The loading box.
    density : float
        The mean number density of the load.
    thermal_speeds : sequence of float, length nvel
        ``sqrt(T/m)`` of each velocity component.

    Returns
    -------
    array, shape (n,)
        ``ln f``, float64, where ``positions`` are (host or device).

    Raises
    ------
    NotImplementedError
        If the loading's velocity distribution is not a Maxwellian.
    """
    # the plasma-params on PyPI (0.2.0) has the Maxwellian only, and no such attribute
    distribution = getattr(loading, "distribution", None)
    if distribution is not None and distribution.kind != "maxwellian":
        raise NotImplementedError(
            "ln f of a load is available for a Maxwellian, not for "
            f"{distribution.kind!r}"
        )
    module = xp.get_array_module(positions)
    nvel = int(velocities.shape[0])
    log_f = maxwellian_log_f(
        velocities, density, loading.drift_of(nvel), thermal_speeds
    )
    for axis in range(int(positions.shape[0])):
        along = [p for p in loading.perturbations if p.axis == axis]
        if not along:
            continue
        unit = positions[axis].astype(float) - float(lower[axis])
        unit /= float(upper[axis]) - float(lower[axis])
        profile = module.zeros_like(unit)
        for p in along:
            damping = math.exp(-0.5 * (p.wavenumber_factor * loading.jitter) ** 2)
            profile += (p.amplitude * damping) * module.cos(
                p.wavenumber_factor * unit + p.phase
            )
        log_f += module.log1p(profile)
    return log_f


@method(
    equations={
        "delta_weight": r"\delta w_p = w_p \left(1 - \frac{f_0(\mathbf v_p)}{f_p}\right)",
        "background": (
            r"f_0(\mathbf v) = n_0 \prod_i \frac{1}{\sqrt{2\pi}\, v_{\mathrm{th},i}}"
            r"\, e^{-(v_i - u_i)^2 / 2 v_{\mathrm{th},i}^2}"
        ),
    },
    assumptions=(
        "no collisions, sources or walls: f is constant along the markers' orbits",
        "a homogeneous Maxwellian background, a thermal speed per velocity component",
    ),
)
@sp.profile("mpiparticles.delta_weights", tags=PROFILE_TAGS)
def delta_weights(
    weights: Array,
    velocities: Array,
    log_f: Array,
    density: float,
    drift: Sequence[float],
    thermal_speeds: Sequence[float],
    out: Array | None = None,
) -> Array:
    """Return the weights of ``f - f0`` for a Maxwellian background ``f0``.

    A marker keeps its weight ``w`` and the value ``f_p`` of the distribution it was loaded
    with; its part of ``f - f0`` is ``w (1 - f0(v) / f_p)``, with ``log_f = ln f_p``. The integral
    of ``f0`` is the caller's to add. The weights stay as they are. A marker
    of weight zero (a dead one, after its weight was zeroed) gets zero.

    Parameters
    ----------
    weights : array, shape (n,)
        The full weights, float32 or float64.
    velocities : array, shape (nvel, n)
        The velocities now, of the same dtype.
    log_f : array, shape (n,)
        ``ln f`` at the load (:func:`loading_log_f`), of the same dtype.
    density : float
        The density of ``f0``, in the unit of ``log_f``.
    drift, thermal_speeds : sequence of float, length nvel
        Mean velocity and ``sqrt(T/m)`` of each component of ``f0``.
    out : array, shape (n,), optional
        Where to write the result (not ``weights``). Default: a new array.

    Returns
    -------
    array, shape (n,)
        The delta-f weights (``out`` if given).
    """
    count = int(weights.shape[0])
    if (
        weights.ndim != 1
        or velocities.ndim != 2
        or velocities.shape[1] != count
        or log_f.shape != (count,)
    ):
        raise ValueError(
            "delta_weights needs weights (n,), velocities (nvel, n) and log_f (n,), got "
            f"{weights.shape}, {velocities.shape} and {log_f.shape}"
        )
    dtype = weights.dtype
    if dtype.kind != "f" or not velocities.dtype == log_f.dtype == dtype:
        raise ValueError(
            "weights, velocities and log_f need one floating point dtype, got "
            f"{dtype}, {velocities.dtype} and {log_f.dtype}"
        )
    drifts, inverse, peak = _maxwellian(
        int(velocities.shape[0]), density, drift, thermal_speeds
    )
    module = xp.get_array_module(weights)
    if out is None:
        out = module.empty(count, dtype=dtype)
    elif out.shape != (count,) or out.dtype != dtype:
        raise ValueError(
            f"out must be ({count},) of {dtype}, got {out.shape}, {out.dtype}"
        )
    if count:
        DELTA_WEIGHTS(
            weights,
            velocities,
            log_f,
            module.asarray(drifts),
            module.asarray(inverse),
            peak,
            out,
        )
    return out
