"""Sampling the markers of a species at the start of a run.

`sample_species` draws positions in a `LoadingRegion` with the density perturbation of
`InitialLoading`, velocities from its drift, per-component temperatures, temperature profile and
quiet start, and
the uniform marker weight derived from the species' weight or number density. It works per
rank: with a `Decomposition` every rank builds the whole configured load from one shared
stream and keeps the markers of its region, so the seed gives the same global markers on one
rank and on several; with ``share=(rank, size)`` the load is split by count.

The same sampling as a single function is in `invert_profile` (the inverse of the cumulative
density on one axis) and the `quiet_start` of `mpiparticles.sampling`. `invert_linear_profile`
does it for a density given as a table, linear between its points.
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
    unit: np.ndarray, points: np.ndarray, values: np.ndarray
) -> np.ndarray:
    """Map uniform points of ``[0, 1]`` onto a density that is linear between the points of a table.

    The cumulative density is quadratic between two points and inverted exactly.
    ``np.interp`` on its values at the points alone gives a constant density between
    two of them, a staircase on a coarse table.

    Parameters
    ----------
    unit : numpy.ndarray
        Points in ``[0, 1]``, uniform or a low-discrepancy set.
    points : numpy.ndarray, shape (n,)
        The increasing positions of the table, at least two.
    values : numpy.ndarray, shape (n,)
        The density at ``points``, not negative, in any unit: only its shape matters. The
        number of markers follows from its integral, ``np.trapezoid(values, points)``.

    Returns
    -------
    numpy.ndarray
        The positions, of the shape of ``unit``, all within the table. None lies inside an
        interval whose density is zero at both ends.

    Raises
    ------
    ValueError
        If the table or ``unit`` is not as described, or the density is zero everywhere
        and ``unit`` is not empty.

    Examples
    --------
    A density that rises from zero has a quarter of its markers in the first half:

    >>> invert_linear_profile(np.array([0.0, 0.25, 1.0]), [0.0, 2.0], [0.0, 1.0])
    array([0., 1., 2.])
    """
    x = np.asarray(points, dtype=float)
    density = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.shape != density.shape or x.size < 2:
        raise ValueError("the profile needs matching 1-D points and values (>= 2)")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(density))):
        raise ValueError("the points and values of the profile must be finite")
    if np.any(np.diff(x) <= 0.0) or np.any(density < 0.0):
        raise ValueError("the points must increase and the values be >= 0")
    u = np.asarray(unit, dtype=float)
    if not np.all((u >= 0.0) & (u <= 1.0)):
        raise ValueError("unit must lie in [0, 1]")
    if u.size == 0:
        return np.zeros(u.shape)
    peak = float(density.max())
    if peak == 0.0:
        raise ValueError("the profile is zero everywhere")
    density = density / peak
    width = np.diff(x)
    area = 0.5 * (density[1:] + density[:-1]) * width
    # only the intervals that hold markers: round-off cannot put one into another
    held = np.flatnonzero(area > 0.0)
    cumulative = np.concatenate(([0.0], np.cumsum(area[held])))
    target = u * cumulative[-1]
    index = np.searchsorted(cumulative[1:-1], target, side="right")
    interval = held[index]
    left, right = density[interval], density[interval + 1]
    # the share of the interval's markers below, then the root of the quadratic in the
    # form without a difference of nearly equal numbers
    share = np.clip((target - cumulative[index]) / area[interval], 0.0, 1.0)
    root = np.sqrt((1.0 - share) * left**2 + share * right**2)
    below = left + root
    fraction = np.divide(
        share * (left + right), below, out=np.zeros_like(share), where=below > 0.0
    )
    return np.clip(
        x[interval] + fraction * width[interval], x[interval], x[interval + 1]
    )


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
    radial_axis: int | None = None,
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
        Where the markers are placed (default: the ``region`` of the species' loading, or
        else the whole domain). An error if the loading has one too.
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
    radial_axis : int, optional
        The axis that is the radius, for a domain with cylindrical coordinates; the other
        axis, if any, is the length. The markers are rings: they all have the same weight,
        their number goes with the volume of the full turn, and their density in space is
        that of the loading. A density perturbation along the radius is refused.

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
    if domain.coordinates == "cartesian" and radial_axis is not None:
        raise ValueError("a domain with cartesian coordinates has no radial_axis")
    domain_volume = domain.volume(radial_axis=radial_axis)  # checks the radial axis
    loading = species.loading if species.loading is not None else InitialLoading()
    if region is None:
        region = loading.region or LoadingRegion()
    elif not isinstance(region, LoadingRegion):
        raise TypeError(f"region is a LoadingRegion, got {region!r}")
    elif loading.region is not None:
        raise ValueError(
            f"species {species.name!r}: its loading has a region; give no other one"
        )
    domain.check_region(region)
    ndim = domain.ndim
    lower, upper = region.bounds(ndim, domain.lower_bound, domain.upper_bound)
    lower_array = np.asarray(lower, dtype=float)
    upper_array = np.asarray(upper, dtype=float)
    # the box the points are drawn in: of r^2 instead of r, in which rings are uniform
    drawn_lower, drawn_upper = lower_array.copy(), upper_array.copy()
    turn = 1.0
    if radial_axis is not None:
        drawn_lower[radial_axis] **= 2
        drawn_upper[radial_axis] **= 2
        turn = math.pi
    length = drawn_upper - drawn_lower
    volume = turn * _box_volume(drawn_lower, drawn_upper)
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
            count = round(species.particles_per_cell * cells * volume / domain_volume)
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
    loading.check(species.name, ndim, nvel)
    if any(p.axis == radial_axis for p in loading.perturbations):
        raise NotImplementedError(
            f"species {species.name!r}: a density perturbation along the radius is not "
            "available"
        )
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
            count, drawn_lower, drawn_upper, nvel, loading.velocity_bases
        )
    else:
        positions = (
            drawn_lower[:, None] + generator.random((ndim, count)) * length[:, None]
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
        positions[nonzero] = drawn_lower[nonzero, None] + np.mod(
            positions[nonzero] - drawn_lower[nonzero, None], length[nonzero, None]
        )
    if radial_axis is not None:
        positions[radial_axis] = np.sqrt(positions[radial_axis])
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


__all__ = ["MarkerLoad", "invert_linear_profile", "invert_profile", "sample_species"]
