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
weights. Where ``f0`` is more than twice as hot as the distribution the markers come from, the
variance of ``dw`` has no bound at all.

The background is a Maxwellian with a drift and a thermal speed ``sqrt(T/m)`` for each velocity
component, homogeneous or with a :class:`CosineProfile` of the density and the temperature,
taken at the markers' positions. ``f`` stays close to ``f0`` only if ``f0`` is a steady state
itself: with a profile, for guiding centres in a magnetic field across the gradient. The
logarithm is stored because the tails of ``f`` underflow in
float32, and ``dw`` comes from ``expm1`` of the difference of two logarithms, so a small
perturbation loses no digits. The round-off of ``dw / w`` is that of ``ln f`` itself: about
1e-14 in float64 and 1e-5 in float32, so a perturbation below 1e-4 needs float64 markers. In
float32 it grows with the drift over the thermal speed, as the velocity itself is rounded
(2e-5 for 1 eV electrons at 5e7 m/s), and with a profile the rounded position adds about
``1e-7`` times ``k x`` and the logarithmic gradients per wavenumber.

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
from dataclasses import dataclass, replace

import cunumpy as xp
import numpy as np
import scope_profiler as sp
from methodcard import method
from plasma_params import DensityPerturbation, InitialLoading

from mpiparticles._profiling import PROFILE_TAGS
from mpiparticles._types import Array
from mpiparticles.kernels.delta_weights import kernel as DELTA_WEIGHTS
from mpiparticles.kernels.delta_weights_profile import kernel as DELTA_WEIGHTS_PROFILE

__all__ = ["CosineProfile", "delta_weights", "loading_log_f", "maxwellian_log_f"]


@dataclass(frozen=True)
class CosineProfile:
    """Cosine profiles of the density and the temperature of a Maxwellian, in a box.

    Each profile is a factor on the mean value: ``1 + sum a cos(2 pi m (x - lo) / L + phi)``
    over the cosines along one axis; the factors of several axes multiply. A position outside
    the box takes the value of the periodic cosine. The temperature factor multiplies the
    temperature of every velocity component.

    Attributes
    ----------
    lower, upper : sequence of float, length ndim
        The box the cosines refer to.
    density, temperature : sequence of plasma_params.DensityPerturbation
        The cosines (``amplitude``, ``mode``, ``axis``, ``phase``; the temperature's are
        `plasma_params.TemperaturePerturbation`). Default: uniform.
    """

    lower: Sequence[float]
    upper: Sequence[float]
    density: Sequence[DensityPerturbation] = ()
    temperature: Sequence[DensityPerturbation] = ()

    def __post_init__(self) -> None:
        """Store tuples and check that both profiles are positive and fit the box."""
        for name in ("lower", "upper"):
            object.__setattr__(self, name, tuple(float(v) for v in getattr(self, name)))
        for name in ("density", "temperature"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        ndim = len(self.lower)
        if len(self.upper) != ndim:
            raise ValueError(
                f"lower and upper need as many values, got {ndim} and {len(self.upper)}"
            )
        for name in ("density", "temperature"):
            cosines = getattr(self, name)
            for axis in sorted({p.axis for p in cosines}):
                if axis >= ndim:
                    raise ValueError(
                        f"a {name} profile along axis {axis}, the box has {ndim}"
                    )
                if not self.upper[axis] > self.lower[axis]:
                    raise ValueError(
                        f"a {name} profile along axis {axis} needs a non-zero length"
                    )
                total = sum(abs(p.amplitude) for p in cosines if p.axis == axis)
                if not total < 1.0:
                    raise ValueError(
                        f"the {name} cosines along axis {axis} add up to |amplitude| "
                        f"{total} >= 1 (negative {name})"
                    )

    @classmethod
    def of_loading(
        cls, loading: InitialLoading, lower: Sequence[float], upper: Sequence[float]
    ) -> CosineProfile:
        """Return the profiles of the markers of ``loading`` in the box from ``lower`` to ``upper``.

        A ``jitter`` moves the markers after the density profile was drawn, which damps a
        cosine of wavenumber ``k`` by ``exp(-(k jitter L)^2 / 2)``; the temperature belongs to
        the final position and stays as it is.

        Parameters
        ----------
        loading : plasma_params.InitialLoading
            Its density and temperature perturbations are the cosines.
        lower, upper : sequence of float, length ndim
            The loading box.

        Returns
        -------
        CosineProfile
            Without a cosine where the loading has no perturbation.
        """
        return cls(
            lower,
            upper,
            tuple(
                replace(
                    p,
                    amplitude=p.amplitude
                    * math.exp(-0.5 * (p.wavenumber_factor * loading.jitter) ** 2),
                )
                for p in loading.perturbations
            ),
            # the plasma-params on PyPI (0.2.0) has no temperature profile
            getattr(loading, "temperature_perturbations", ()),
        )

    def tables(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the cosines as the arrays of the ``delta_weights_profile`` kernel.

        ``(amplitude, wavenumber, phase)`` of each cosine for the position itself, and its
        ``(axis, 0 for the density or 1 for the temperature, 1 at the last of an axis)``.

        Returns
        -------
        tuple of numpy.ndarray, shape (cosines, 3)
            The float64 and the int64 table.
        """
        rows, layout = [], []
        for kind, cosines in enumerate((self.density, self.temperature)):
            ordered = sorted(cosines, key=lambda p: p.axis)
            for i, p in enumerate(ordered):
                lower = self.lower[p.axis]
                k = p.wavenumber_factor / (self.upper[p.axis] - lower)
                last = i + 1 == len(ordered) or ordered[i + 1].axis != p.axis
                rows.append((p.amplitude, k, p.phase - k * lower))
                layout.append((p.axis, kind, int(last)))
        return (
            np.array(rows, dtype=np.float64).reshape(-1, 3),
            np.array(layout, dtype=np.int64).reshape(-1, 3),
        )

    def _check(self, positions: Array) -> None:
        """Raise unless ``positions`` are ``(ndim, n)`` in the dimensions of the box."""
        if positions.ndim != 2 or positions.shape[0] != len(self.lower):
            raise ValueError(
                f"the profile's box has {len(self.lower)} axes, positions need the shape "
                f"({len(self.lower)}, n), got {positions.shape}"
            )

    def factors(self, positions: Array) -> tuple[Array, Array]:
        """Return the factors on the density and the temperature at ``positions``.

        Parameters
        ----------
        positions : array, shape (ndim, n)
            Positions, in the unit of the box.

        Returns
        -------
        tuple of array, shape (n,)
            The two factors, float64, where ``positions`` are (host or device).
        """
        self._check(positions)
        module = xp.get_array_module(positions)
        factors = [module.ones(positions.shape[1]), module.ones(positions.shape[1])]
        total = module.ones(positions.shape[1])
        for (amplitude, k, phase), (axis, kind, last) in zip(
            *(table.tolist() for table in self.tables()), strict=True
        ):
            total += amplitude * module.cos(k * positions[axis].astype(float) + phase)
            if last:
                factors[kind] *= total
                total = module.ones(positions.shape[1])
        return factors[0], factors[1]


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
    positions: Array | None = None,
    profile: CosineProfile | None = None,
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
    positions : array, shape (ndim, n), optional
        Positions, needed with a ``profile``.
    profile : CosineProfile, optional
        Profiles of the density and the temperature, whose mean values ``density`` and
        ``thermal_speeds`` are then.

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
    if profile is None:
        return peak - 0.5 * square
    if positions is None or positions.shape[-1] != velocities.shape[1]:
        raise ValueError("a profile needs the positions of the markers, (ndim, n)")
    factor, heat = profile.factors(positions)
    return (peak + module.log(factor) - 0.5 * nvel * module.log(heat)) - (
        0.5 * square / heat
    )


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

    The Maxwellian of the loading with its density and temperature perturbations, at the
    positions the markers have after the load (:meth:`CosineProfile.of_loading`, also for the
    effect of a ``jitter``). Importance-sampled markers need the same value: ``f``, not the
    sampling density, since their weight is ``f / s`` already.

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
        ``sqrt(T/m)`` of each velocity component, at the mean temperature.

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
    return maxwellian_log_f(
        velocities,
        density,
        loading.drift_of(int(velocities.shape[0])),
        thermal_speeds,
        positions,
        CosineProfile.of_loading(loading, lower, upper),
    )


@method(
    equations={
        "delta_weight": r"\delta w_p = w_p \left(1 - \frac{f_0(\mathbf x_p, \mathbf v_p)}{f_p}\right)",
        "background": (
            r"f_0(\mathbf x, \mathbf v) = n_0\, g_n(\mathbf x) \prod_i "
            r"\frac{1}{\sqrt{2\pi g_T(\mathbf x)}\, v_{\mathrm{th},i}}"
            r"\, e^{-(v_i - u_i)^2 / 2 g_T(\mathbf x) v_{\mathrm{th},i}^2}"
        ),
        "profile": (
            r"g(\mathbf x) = \prod_{\text{axes}} \left(1 + \sum_j a_j "
            r"\cos\left(\frac{2\pi m_j (x - x_0)}{L} + \varphi_j\right)\right)"
        ),
    },
    assumptions=(
        "no collisions, sources or walls: f is constant along the markers' orbits",
        "a Maxwellian background, a thermal speed per velocity component, homogeneous or with "
        "cosine profiles of its density and temperature",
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
    positions: Array | None = None,
    profile: CosineProfile | None = None,
) -> Array:
    """Return the weights of ``f - f0`` for a Maxwellian background ``f0``.

    A marker keeps its weight ``w`` and the value ``f_p`` of the distribution it was loaded
    with; its part of ``f - f0`` is ``w (1 - f0(x, v) / f_p)``, with ``log_f = ln f_p``. The integral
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
    positions : array, shape (ndim, n), optional
        The positions now, of the same dtype; needed with a ``profile``.
    profile : CosineProfile, optional
        Profiles of the density and the temperature of ``f0``, whose mean values ``density``
        and ``thermal_speeds`` are then. Default: a homogeneous background.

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
    # (a compiled kernel takes no empty table, and without a cosine the profile is uniform)
    if profile is None or not (profile.density or profile.temperature):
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
    if positions is None or positions.shape[-1] != count or positions.dtype != dtype:
        raise ValueError(
            f"a profile needs the positions of the {count} markers, in {dtype}"
        )
    profile._check(positions)
    if count:
        cosines, layout = profile.tables()
        DELTA_WEIGHTS_PROFILE(
            weights,
            positions,
            velocities,
            log_f,
            module.asarray(drifts),
            module.asarray(inverse),
            peak,
            module.asarray(cosines),
            module.asarray(layout),
            out,
        )
    return out
