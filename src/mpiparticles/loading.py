"""Sampling the markers of a species at the start of a run.

`sample_species` draws positions in a `LoadingRegion` with the density perturbation of
`InitialLoading`, velocities from its drift, per-component temperatures, temperature profile and
quiet start, and
the uniform marker weight derived from the species' weight or number density. It works per
rank: with a `Decomposition` every rank builds the whole configured load from one shared
stream and keeps the markers of its region, so the seed gives the same global markers on one
rank and on several; with ``share=(rank, size)`` the load is split by count.

The same sampling as a single function is in `invert_profile` (the inverse of the cumulative
density on one axis), `invert_linear_profile` (the same for a density tabulated at points) and the `quiet_start` of `mpiparticles.sampling`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from plasma_params import (
    DensityPerturbation,
    Domain,
    InitialLoading,
    LoadingRegion,
    RandomParams,
    Species,
    UniformGrid,
)

from mpiparticles._types import Array
from mpiparticles.decomposition import Decomposition
from mpiparticles.delta_f import CosineProfile, loading_log_f
from mpiparticles.sampling import quiet_start


def invert_profile(
    unit: np.ndarray,
    perturbations: Sequence[DensityPerturbation],
    tolerance: float = 1e-13,
    max_iterations: int = 100,
) -> np.ndarray:
    """Map uniform points of ``[0, 1)`` onto a cosine-perturbed profile.

    Solves ``F(s) = u`` for the monotonically increasing cumulative profile
    ``F(s) = s + sum a / (2 pi m) (sin(2 pi m s + phi) - sin(phi))`` of the
    density ``1 + sum a cos(2 pi m s + phi)`` (positive while ``sum |a| < 1``).
    Uniform (or quiet) points give points of exactly that density. A bracketed
    Newton iteration falls back to bisection, so it also converges near the
    ``sum |a| = 1`` limit where the derivative is small.

    Parameters
    ----------
    unit : numpy.ndarray
        Points in ``[0, 1)``, uniform or a low-discrepancy set.
    perturbations : sequence of DensityPerturbation
        The perturbations of one axis; their ``axis`` is not read.
    tolerance : float, optional
        The largest residual ``|F(s) - u|`` at which the iteration stops.
    max_iterations : int, optional
        The most bracketed Newton steps.

    Returns
    -------
    numpy.ndarray
        The mapped points, of the shape of ``unit``; ``unit`` itself without
        perturbations.
    """
    if not perturbations:
        return unit
    values = np.asarray(unit, dtype=float)
    shape = values.shape
    target = values.ravel()
    low = np.zeros_like(target)
    high = np.ones_like(target)
    s = np.clip(target.copy(), 0.0, 1.0)
    for _ in range(max_iterations):
        residual = s - target
        slope = np.ones_like(s)
        for p in perturbations:
            k = p.wavenumber_factor
            residual += p.amplitude / k * (np.sin(k * s + p.phase) - np.sin(p.phase))
            slope += p.amplitude * np.cos(k * s + p.phase)
        below = residual < 0.0
        low = np.where(below, s, low)
        high = np.where(below, high, s)
        if float(np.max(np.abs(residual), initial=0.0)) <= tolerance:
            break
        newton = s - residual / slope
        outside = (newton <= low) | (newton >= high) | ~np.isfinite(newton)
        s = np.where(outside, 0.5 * (low + high), newton)
    return s.reshape(shape)


def invert_linear_profile(
    unit: np.ndarray, points: np.ndarray, density: np.ndarray
) -> np.ndarray:
    """Map uniform points of ``[0, 1]`` onto a density that is linear between table points.

    The cumulative density is a parabola in every interval, inverted in closed form.
    Interpolating it linearly instead makes the density constant in each interval, a
    staircase that shows where the table is coarser than the grid.

    Parameters
    ----------
    unit : numpy.ndarray
        Points in ``[0, 1]``: uniform, stratified or a low-discrepancy set.
    points : numpy.ndarray
        The increasing positions of the table, at least two.
    density : numpy.ndarray
        The density at ``points``, in any unit; not negative, and not zero everywhere.

    Returns
    -------
    numpy.ndarray
        The positions, of the shape of ``unit``.
    """
    unit = np.asarray(unit, dtype=float)
    x = np.asarray(points, dtype=float)
    n = np.asarray(density, dtype=float)
    if x.ndim != 1 or x.size < 2 or n.shape != x.shape:
        raise ValueError(
            "points and density are two rows of the same length, at least 2; got "
            f"the shapes {x.shape} and {n.shape}"
        )
    width = np.diff(x)
    if not (np.all(np.isfinite(x)) and np.all(width > 0.0)):
        raise ValueError("points must be finite and increase")
    if not (np.all(np.isfinite(n)) and np.all(n >= 0.0) and np.any(n > 0.0)):
        raise ValueError(
            "density must be finite and not negative, with a positive value"
        )
    if unit.size and not (np.min(unit) >= 0.0 and np.max(unit) <= 1.0):
        raise ValueError("unit must lie in [0, 1]")
    n = n / np.max(n)
    cumulative = np.concatenate(([0.0], np.cumsum(0.5 * (n[1:] + n[:-1]) * width)))
    target = unit * cumulative[-1]
    # the interval of every point, never an empty one: from the left up to the last with
    # markers, where the upper end of the table lies
    filled = np.flatnonzero(np.diff(cumulative) > 0.0)
    cell = filled[
        np.clip(
            np.searchsorted(cumulative[filled], target, side="right") - 1,
            0,
            filled.size - 1,
        )
    ]
    start, end = n[cell], n[cell + 1]
    # start s + (end - start) s^2 / 2 = area, for the fraction s of the interval; this form
    # of the root has no cancellation, also for equal ends
    area = np.maximum((target - cumulative[cell]) / width[cell], 0.0)
    root = np.sqrt(np.maximum(start**2 + 2.0 * (end - start) * area, 0.0))
    below = start + root
    s = np.divide(2.0 * area, below, out=np.zeros_like(area), where=below > 0.0)
    return x[cell] + np.minimum(s, 1.0) * width[cell]


@dataclass(frozen=True)
class MarkerLoad:
    """Markers sampled for a species, in the component-major layout of a store.

    Attributes
    ----------
    positions : array, shape (ndim, n)
        Positions in the loading box [m].
    velocities : array, shape (nvel, n)
        Velocities [m/s]: drift plus the thermal spread, of the temperature at the position.
    weights : array, shape (n,)
        Physical particles per marker (uniform for a species).
    ids : array, shape (n,)
        The marker index in the whole configured load; stable when the load is split
        over ranks.
    log_f : array, shape (n,), or None
        ``ln f`` of the loaded distribution at each marker, when asked for: the value the
        delta-f weights need (`mpiparticles.delta_f`).
    """

    positions: Array
    velocities: Array
    weights: Array
    ids: Array
    log_f: Array | None = None


def _generator(rng: Any, *, shared: bool) -> np.random.Generator:
    """Return the generator for the draws; a decomposed load needs one shared stream."""
    if rng is None:
        return RandomParams().rng(0)
    if isinstance(rng, RandomParams):
        if shared and rng.seed is None:
            raise ValueError(
                "a load split over ranks needs a seeded RandomParams (seed is None)"
            )
        return rng.rng(0)
    if isinstance(rng, bool):
        raise TypeError(f"rng is a RandomParams, a seed or a Generator, got {rng!r}")
    if isinstance(rng, (int, np.integer)):
        return RandomParams(seed=int(rng)).rng(0)
    if hasattr(rng, "random") and hasattr(rng, "standard_normal"):
        return rng
    raise TypeError(f"rng is a RandomParams, a seed or a Generator, got {rng!r}")


def _box_volume(lower: Sequence[float], upper: Sequence[float]) -> float:
    return math.prod(hi - lo for lo, hi in zip(lower, upper, strict=True))


def sample_species(
    species: Species,
    domain: Domain,
    *,
    count: int | None = None,
    nvel: int = 3,
    region: LoadingRegion | None = None,
    rng: RandomParams | int | np.random.Generator | None = None,
    decomposition: Decomposition | None = None,
    share: tuple[int, int] | None = None,
    periodic: Sequence[bool] | None = None,
    log_f: bool = False,
) -> MarkerLoad:
    """Sample the markers of ``species`` at the start of a run.

    Parameters
    ----------
    species : plasma_params.Species
        The species: its ``loading`` (`InitialLoading`, default an unperturbed uniform
        isotropic Maxwellian), ``temperature``, ``mass``, ``number_density``, ``weight``
        and ``particles_per_cell``.
    domain : plasma_params.Domain
        The box; ``region`` is checked against it and fills it if no bounds are given.
    count : int, optional
        The number of markers of the whole load (on every rank together when
        ``decomposition`` or ``share`` is given). Default: from ``number_density``,
        ``weight`` and the region volume; with ``particles_per_cell`` and a
        `UniformGrid` also give ``periodic`` (the grid's `FieldBCs.periodic_axes`)
        or give ``count``.
    nvel : int, optional
        Velocity components (1 to 3).
    region : LoadingRegion, optional
        Where the markers are placed (default: the whole domain).
    rng : RandomParams, int, numpy.random.Generator or None, optional
        The random stream; a `RandomParams` gives reproducible markers from its seed, an
        int a seeded stream, a generator is used as it is, and None is ``RandomParams()``
        (seed 42). A load split over ranks draws from one shared stream: pass the same
        seeded `RandomParams` (or seed) on every rank.
    decomposition : Decomposition, optional
        A spatial decomposition: every rank builds the whole ``count`` load and keeps the
        markers its region owns; the global markers are the same on any rank count.
    share : tuple of int, optional
        ``(rank, size)`` to split the whole load by count: this rank keeps
        ``rank::size`` of its markers.
    periodic : sequence of bool, optional
        The periodic axes of a `UniformGrid` when the count is derived from
        ``particles_per_cell`` (``n`` cells on a periodic axis, ``n - 1`` bounded).
    log_f : bool, optional
        Also return ``ln f`` of the loaded distribution at each marker
        (`mpiparticles.delta_f.loading_log_f`), with the mean density of the load.

    Returns
    -------
    MarkerLoad
        This rank's positions, velocities, weights and global ids.
    """
    if nvel not in (1, 2, 3) or isinstance(nvel, bool) or int(nvel) != nvel:
        raise ValueError(f"nvel is 1, 2 or 3, got {nvel!r}")
    nvel = int(nvel)
    if decomposition is not None and share is not None:
        raise ValueError("give a decomposition or a share, not both")
    if not isinstance(domain, Domain):
        raise TypeError(f"domain is a plasma_params.Domain, got {domain!r}")
    if domain.coordinates != "cartesian":
        raise NotImplementedError(
            f"sampling in {domain.coordinates} coordinates is not available yet"
        )
    if region is None:
        region = LoadingRegion()
    if not isinstance(region, LoadingRegion):
        raise TypeError(f"region is a LoadingRegion, got {region!r}")
    domain.check_region(region)
    ndim = domain.ndim
    lower, upper = region.bounds(ndim, domain.lower_bound, domain.upper_bound)
    lower_array = np.asarray(lower, dtype=float)
    upper_array = np.asarray(upper, dtype=float)
    length = upper_array - lower_array
    volume = _box_volume(lower, upper)
    if volume <= 0.0:
        raise ValueError("the loading region has zero volume")
    if count is None:
        if species.weight is not None and species.number_density > 0.0:
            count = round(species.number_density * volume / species.weight)
        elif species.particles_per_cell is not None and isinstance(domain, UniformGrid):
            if periodic is None:
                raise ValueError(
                    f"species {species.name!r}: give count (or the periodic flags of the "
                    "UniformGrid to derive it from particles_per_cell)"
                )
            cells = math.prod(domain.num_cells(periodic))
            count = round(
                species.particles_per_cell
                * cells
                * volume
                / _box_volume(domain.lower_bound, domain.upper_bound)
            )
        else:
            raise ValueError(
                f"species {species.name!r}: give count, or a weight with number_density, "
                "or particles_per_cell with a UniformGrid"
            )
    if isinstance(count, bool) or int(count) != count:
        raise ValueError(f"count is a whole number, got {count!r}")
    count = int(count)
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    loading = species.loading if species.loading is not None else InitialLoading()
    loading.check(species.name, ndim, nvel)
    shared = decomposition is not None or share is not None
    if share is not None:
        rank, size = share
        if size < 1 or not 0 <= rank < size:
            raise ValueError(
                f"share must be (rank, size) with 0 <= rank < size, got {share}"
            )
    generator = _generator(rng, shared=shared)
    if count == 0:
        return MarkerLoad(
            np.zeros((ndim, 0), dtype=float),
            np.zeros((nvel, 0), dtype=float),
            np.zeros(0, dtype=float),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=float) if log_f else None,
        )
    if loading.quiet:
        positions, normals = quiet_start(
            count, lower, upper, nvel, loading.velocity_bases
        )
    else:
        positions = (
            lower_array[:, None] + generator.random((ndim, count)) * length[:, None]
        )
        normals = generator.standard_normal((nvel, count))
    for axis in range(ndim):
        along = [p for p in loading.perturbations if p.axis == axis]
        if not along:
            continue
        if length[axis] <= 0.0:
            raise ValueError(
                f"a density perturbation along axis {axis} needs a non-zero length"
            )
        unit = (positions[axis] - lower_array[axis]) / length[axis]
        positions[axis] = lower_array[axis] + invert_profile(unit, along) * length[axis]
    if loading.jitter:
        positions += (
            loading.jitter
            * length[:, None]
            * generator.standard_normal(positions.shape)
        )
        nonzero = length > 0.0
        positions[nonzero] = lower_array[nonzero, None] + np.mod(
            positions[nonzero] - lower_array[nonzero, None], length[nonzero, None]
        )
    ids = np.arange(count, dtype=np.int64)
    if decomposition is not None:
        owned = np.asarray(decomposition.owned_mask(positions), dtype=bool)
        positions = positions[:, owned]
        normals = normals[:, owned]
        ids = ids[owned]
    elif share is not None:
        rank, size = share
        positions = positions[:, rank::size]
        normals = normals[:, rank::size]
        ids = ids[rank::size]
    drift = np.asarray(loading.drift_of(nvel), dtype=float)
    thermal = np.asarray(species.thermal_speeds(nvel), dtype=float)
    if getattr(loading, "temperature_perturbations", ()):
        # the temperature where the marker is now, after the profile and the jitter
        _, heat = CosineProfile.of_loading(loading, lower, upper).factors(positions)
        normals = normals * np.sqrt(heat)
    velocities = drift[:, None] + thermal[:, None] * normals
    if species.weight is not None:
        weight = float(species.weight)
    elif species.number_density > 0.0:
        weight = species.number_density * volume / count
    else:
        raise ValueError(
            f"species {species.name!r}: needs a weight or number_density > 0"
        )
    weights = np.full(positions.shape[1], weight, dtype=float)
    values = None
    if log_f:
        values = loading_log_f(
            loading,
            positions,
            velocities,
            lower,
            upper,
            density=weight * count / volume,
            thermal_speeds=species.thermal_speeds(nvel),
        )
    return MarkerLoad(positions, velocities, weights, ids, values)


__all__ = [
    "MarkerLoad",
    "invert_linear_profile",
    "invert_profile",
    "sample_species",
]
