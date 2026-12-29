"""Sampling the markers of a species: moments, perturbations, regions and ranks."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from plasma_params import (
    DensityPerturbation,
    Domain,
    InitialLoading,
    LoadingRegion,
    RandomParams,
    Species,
    UniformGrid,
)

from mpiparticles import MarkerLoad, sample_species
from mpiparticles.loading import invert_linear_profile, invert_profile
from mpiparticles.sampling import quiet_start
from mpiparticles.tests._mpiexec import MISSING, mpiexec
from mpiparticles.tests.conftest import FakeComm


def _species(**kwargs) -> Species:
    params = {
        "particle": "e-",
        "number_density": "1e16 m^-3",
        "temperature": "2 eV",
    }
    params.update(kwargs)
    return Species(**params)


BOX = Domain(ndim=2, lower_bound=[0.0, 0.0], upper_bound=[2.0, 1.0])


def test_invert_profile_is_the_inverse_of_the_cumulative_profile():
    perturbations = (
        DensityPerturbation(0.3, mode=1, phase=0.4),
        DensityPerturbation(0.2, mode=3),
    )
    s = np.linspace(0.0, 1.0, 101)[:-1]
    cumulative = s.copy()
    for p in perturbations:
        k = p.wavenumber_factor
        cumulative += p.amplitude / k * (np.sin(k * s + p.phase) - np.sin(p.phase))
    assert np.allclose(invert_profile(cumulative, perturbations), s, atol=1e-12)
    assert np.array_equal(invert_profile(s, ()), s)


def test_invert_linear_profile_is_the_inverse_of_the_cumulative_table():
    """Rising, falling, flat, empty and one-sided intervals of unequal width."""
    x = np.array([-1.0, -0.5, 0.0, 0.2, 1.0, 1.5, 2.0, 4.0, 5.0])
    n = np.array([0.0, 0.0, 3.0, 1.0, 1.0, 0.0, 0.0, 2.0, 0.0]) * 1e16
    share = np.linspace(0.0, 1.0, 1001)
    s = invert_linear_profile(share, x, n)
    assert np.all(np.diff(s) > 0.0)
    assert s[0] == -0.5 and s[-1] == pytest.approx(5.0, abs=1e-7)
    # no marker where the density is zero
    assert not np.any((s > 1.5 + 1e-7) & (s < 2.0))
    # the integral of the linear interpolant up to s, from its own quadrature: the trapezoid
    # is exact with the table points among the nodes
    nodes = np.union1d(x, s)
    values = np.interp(nodes, x, n)
    steps = 0.5 * (values[1:] + values[:-1]) * np.diff(nodes)
    cumulative = np.concatenate(([0.0], np.cumsum(steps)))
    found = np.interp(s, nodes, cumulative / cumulative[-1])
    assert np.allclose(found, share, rtol=0.0, atol=1e-13)


def test_invert_linear_profile_fills_the_slabs_within_an_interval():
    """Not the staircase of a linearly interpolated cumulative density."""
    x, n = np.array([0.0, 1.0, 2.0]), np.array([1.0, 7.0, 2.0])
    count = 200_000
    s = invert_linear_profile(np.random.default_rng(1).random(count), x, n)
    edges = np.linspace(0.0, 2.0, 9)
    found = np.histogram(s, edges)[0]
    centres = 0.5 * (edges[1:] + edges[:-1])
    share = np.interp(centres, x, n) * 0.25 / 8.5
    assert np.all(np.abs(found - count * share) < 4.0 * np.sqrt(count * share))


def test_invert_linear_profile_keeps_the_shape_and_takes_no_points():
    x, n = np.array([2.0, 3.0]), np.array([1.0, 1.0])
    assert np.allclose(invert_linear_profile(np.full((2, 3), 0.25), x, n), 2.25)
    assert invert_linear_profile(np.empty(0), x, n).size == 0


@pytest.mark.parametrize(
    ("unit", "points", "density", "message"),
    [
        (0.5, [0.0], [1.0], "same length"),
        (0.5, [0.0, 1.0], [1.0, 1.0, 1.0], "same length"),
        (0.5, [0.0, 0.0], [1.0, 1.0], "increase"),
        (0.5, [0.0, np.nan], [1.0, 1.0], "increase"),
        (0.5, [0.0, 1.0], [1.0, -1.0], "not negative"),
        (0.5, [0.0, 1.0], [0.0, 0.0], "positive value"),
        (1.5, [0.0, 1.0], [1.0, 1.0], "unit"),
        (np.nan, [0.0, 1.0], [1.0, 1.0], "unit"),
    ],
)
def test_invert_linear_profile_refuses_a_table_without_an_inverse(
    unit, points, density, message
):
    with pytest.raises(ValueError, match=message):
        invert_linear_profile(np.asarray(unit), np.asarray(points), np.asarray(density))


def test_quiet_start_alone_gives_the_positions_of_quiet_start():
    loading = InitialLoading(quiet=True, velocity_bases=(5, 7))
    species = _species(weight=1.0, loading=loading)
    domain = Domain(ndim=2, lower_bound=[0.0, 0.0], upper_bound=[1.0, 2.0])
    load = sample_species(species, domain, count=1000, nvel=2, rng=RandomParams(seed=0))
    expected_x, expected_v = quiet_start(1000, (0.0, 0.0), (1.0, 2.0), 2, (5, 7))
    assert np.array_equal(load.positions, expected_x)
    assert np.array_equal(
        load.velocities, expected_v * np.asarray(species.thermal_speeds(2))[:, None]
    )
    assert np.array_equal(load.ids, np.arange(1000))


def test_one_hundred_thousand_markers_have_the_density_drift_and_temperature():
    drift = (1.0e6, -2.0e5, 0.0)
    temperatures = ("1 eV", "4 eV", "2 eV")
    species = _species(loading=InitialLoading(drift=drift, temperatures=temperatures))
    load = sample_species(
        species,
        BOX,
        count=100_000,
        nvel=3,
        rng=RandomParams(seed=3),
    )
    assert isinstance(load, MarkerLoad)
    assert load.positions.shape == (2, 100_000)
    assert load.velocities.shape == (3, 100_000)
    assert load.weights.shape == load.ids.shape == (100_000,)
    # positions fill the box and the uniform weight is the physical density times its volume
    assert np.all(load.positions >= np.array([[0.0], [0.0]]))
    assert np.all(load.positions < np.array([[2.0], [1.0]]))
    weight = species.number_density * 2.0 / 100_000
    np.testing.assert_allclose(load.weights, weight)
    count = load.positions.shape[1]
    # the density in the box (mean position and a coarse histogram)
    for axis, (mean, length) in enumerate(zip((1.0, 0.5), (2.0, 1.0), strict=True)):
        assert abs(load.positions[axis].mean() - mean) < 4.0 * length / np.sqrt(
            12.0 * count
        )
    hist, _ = np.histogramdd(load.positions.T, bins=(4, 2), range=((0, 2), (0, 1)))
    np.testing.assert_allclose(hist, count / 8.0, atol=4.0 * np.sqrt(count / 8.0))
    # each velocity component has its drift and thermal speed
    for component, (u, t_ev) in enumerate(zip(drift, (1.0, 4.0, 2.0), strict=True)):
        thermal = float(np.sqrt(t_ev * 1.602176634e-19 / species.mass))
        mean = load.velocities[component].mean()
        assert abs(mean - u) < 3.0 * thermal / np.sqrt(count)
        spread = load.velocities[component].std()
        assert abs(spread - thermal) < 3.0 * thermal / np.sqrt(2.0 * count)


@pytest.mark.parametrize("quiet", [True, False])
def test_a_perturbation_gives_its_density_mode(quiet: bool):
    amplitude, mode = 0.05, 2
    species = _species(
        loading=InitialLoading(
            quiet=quiet,
            perturbations=(DensityPerturbation(amplitude, mode=mode),),
        )
    )
    load = sample_species(species, BOX, count=100_000, nvel=3, rng=RandomParams(seed=1))
    # the box length along x is 2 m
    k = 2.0 * np.pi * mode / 2.0
    measured = 2.0 * np.mean(np.cos(k * load.positions[0]))
    if quiet:
        assert measured == pytest.approx(amplitude, rel=0.02)
    else:
        assert abs(measured - amplitude) < 3.0 * np.sqrt(2.0 / 100_000)


def test_the_loading_region_sets_the_box_and_the_weight():
    region = LoadingRegion(["0.5 m", "0.25 m"], ["1.5 m", "0.75 m"])
    species = _species()
    load = sample_species(species, BOX, count=4000, region=region, rng=2)
    assert load.positions.shape == (2, 4000)
    lower = np.array([[0.5], [0.25]])
    upper = np.array([[1.5], [0.75]])
    assert np.all(load.positions >= lower) and np.all(load.positions < upper)
    np.testing.assert_allclose(load.weights, species.number_density * 0.5 / 4000)


def test_an_explicit_weight_is_kept_and_can_set_the_count():
    species = _species(weight=1.0e14)
    load = sample_species(species, BOX, rng=3)
    # count = number_density * volume / weight = 1e16 * 2 / 1e14 = 200
    assert load.positions.shape == (2, 200)
    np.testing.assert_allclose(load.weights, 1.0e14)
    # with a given count the explicit weight is still used
    limited = sample_species(species, BOX, count=10, rng=3)
    np.testing.assert_allclose(limited.weights, 1.0e14)


def test_a_uniform_grid_and_particles_per_cell_set_the_count():
    grid = UniformGrid(
        ndim=2, lower_bound=[0.0, 0.0], upper_bound=[2.0, 1.0], num_gridpoints=[5, 3]
    )
    species = _species(particles_per_cell=10)
    load = sample_species(species, grid, rng=4, periodic=(False, False))
    # (5 - 1) * (3 - 1) = 8 cells, 10 markers each
    assert load.positions.shape == (2, 80)
    np.testing.assert_allclose(load.weights, species.number_density * 2.0 / 80)
    # a periodic axis has n cells; without the flags the count is not guessed
    periodic = UniformGrid(
        ndim=2, lower_bound=[0.0, 0.0], upper_bound=[2.0, 1.0], num_gridpoints=[5, 3]
    )
    periodic_load = sample_species(species, periodic, rng=4, periodic=(True, False))
    assert periodic_load.positions.shape == (2, 100)  # 5 * (3 - 1) = 10 cells
    np.testing.assert_allclose(
        periodic_load.weights, species.number_density * 2.0 / 100
    )
    with pytest.raises(ValueError, match="give count"):
        sample_species(species, grid, rng=4)


def test_the_same_seed_gives_the_same_markers():
    species = _species(
        loading=InitialLoading(
            quiet=False,
            drift=["1 km/s"],
            perturbations=[DensityPerturbation(0.1, mode=1)],
            jitter=0.01,
        )
    )
    first = sample_species(species, BOX, count=100, rng=RandomParams(seed=7))
    again = sample_species(species, BOX, count=100, rng=RandomParams(seed=7))
    other = sample_species(species, BOX, count=100, rng=RandomParams(seed=8))
    for name in ("positions", "velocities", "weights", "ids"):
        assert np.array_equal(getattr(first, name), getattr(again, name))
    assert not np.array_equal(first.positions, other.positions)
    seeded = sample_species(species, BOX, count=100, rng=7)
    assert np.array_equal(first.positions, seeded.positions)


def test_sharing_by_count_keeps_the_global_markers():
    species = _species(loading=InitialLoading(quiet=True, jitter=0.0))
    whole = sample_species(species, BOX, count=10, rng=1)
    parts = [
        sample_species(species, BOX, count=10, rng=1, share=(rank, 3))
        for rank in range(3)
    ]
    assert [part.ids.size for part in parts] == [4, 3, 3]
    ids = np.concatenate([part.ids for part in parts])
    assert np.unique(ids).size == 10
    order = np.argsort(ids)
    positions = np.concatenate([part.positions for part in parts], axis=1)[:, order]
    velocities = np.concatenate([part.velocities for part in parts], axis=1)[:, order]
    assert np.array_equal(positions, whole.positions)
    assert np.array_equal(velocities, whole.velocities)
    with pytest.raises(ValueError, match="0 <= rank < size"):
        sample_species(species, BOX, count=10, share=(3, 3))


def test_a_spatial_decomposition_keeps_the_same_global_markers():
    from mpiparticles import BoxDecomposition

    species = _species(
        loading=InitialLoading(
            drift=["1 km/s"],
            perturbations=[DensityPerturbation(0.1, mode=2, axis=0)],
            quiet=False,
            jitter=0.01,
        )
    )
    whole = sample_species(species, BOX, count=1000, rng=RandomParams(seed=11))
    parts = []
    for rank in range(4):
        deco = BoxDecomposition(
            FakeComm(rank, 4), BOX.lower_bound, BOX.upper_bound, [2, 2]
        )
        parts.append(
            sample_species(
                species,
                BOX,
                count=1000,
                rng=RandomParams(seed=11),
                decomposition=deco,
            )
        )
    ids = np.concatenate([part.ids for part in parts])
    assert np.unique(ids).size == 1000
    order = np.argsort(ids)
    positions = np.concatenate([part.positions for part in parts], axis=1)[:, order]
    velocities = np.concatenate([part.velocities for part in parts], axis=1)[:, order]
    weights = np.concatenate([part.weights for part in parts])[order]
    assert np.array_equal(positions, whole.positions)
    assert np.array_equal(velocities, whole.velocities)
    assert np.array_equal(weights, whole.weights)
    # every part only holds its own region
    for rank, part in enumerate(parts):
        deco = BoxDecomposition(
            FakeComm(rank, 4), BOX.lower_bound, BOX.upper_bound, [2, 2]
        )
        assert np.all(np.asarray(deco.owned_mask(part.positions), dtype=bool))


def test_edges_of_the_sampler():
    species = _species()
    empty = sample_species(species, BOX, count=0, rng=1)
    assert empty.positions.shape == (2, 0)
    assert empty.velocities.shape == (3, 0)
    assert empty.weights.shape == empty.ids.shape == (0,)
    with pytest.raises(ValueError, match="whole number"):
        sample_species(species, BOX, count=2.5, rng=1)
    with pytest.raises(ValueError, match=">= 0"):
        sample_species(species, BOX, count=-1, rng=1)
    with pytest.raises(ValueError, match="give count"):
        sample_species(Species("e-"), BOX, rng=1)
    with pytest.raises(ValueError, match="seeded RandomParams"):
        from mpiparticles import BoxDecomposition

        deco = BoxDecomposition(
            FakeComm(0, 1), BOX.lower_bound, BOX.upper_bound, [1, 1]
        )
        sample_species(
            species, BOX, count=10, rng=RandomParams(seed=None), decomposition=deco
        )
    with pytest.raises(NotImplementedError, match="cylindrical"):
        sample_species(
            species,
            Domain(ndim=2, upper_bound=1.0, coordinates="cylindrical"),
            count=10,
        )
    line = Domain(ndim=1, lower_bound=0.0, upper_bound=1.0)
    point = LoadingRegion(lower_bound=0.0, upper_bound=0.0)
    with pytest.raises(ValueError, match="zero volume"):
        sample_species(
            _species(
                loading=InitialLoading(perturbations=[DensityPerturbation(0.1, mode=1)])
            ),
            line,
            count=10,
            region=point,
        )
    with pytest.raises(TypeError, match="rng"):
        sample_species(species, BOX, count=10, rng="seed")


JOB = Path(__file__).with_name("_mpi_loading_job.py")


def _run_job(ranks: int) -> str:
    command = mpiexec(ranks)
    env = os.environ.copy()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    env["PYTHONPATH"] = os.pathsep.join(
        filter(
            None,
            [str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH")],
        )
    )
    command += [sys.executable, str(JOB)]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=180, env=env
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return next(line for line in result.stdout.splitlines() if line.startswith("CHECK"))


@pytest.mark.skipif(
    MISSING,
    reason="needs mpiexec and mpi4py",
)
def test_the_same_seed_gives_the_same_markers_on_one_and_four_ranks():
    one = _run_job(1)
    four = _run_job(4)
    assert one.split()[1:3] == ["1000", "1000"]
    assert four.split()[1:3] == ["1000", "1000"]
    assert one == four


@pytest.mark.parametrize("amplitude", [0.9, 0.99])
def test_a_strong_perturbation_stays_inside_the_region(amplitude: float):
    species = _species(
        loading=InitialLoading(
            perturbations=(DensityPerturbation(amplitude, mode=1, phase=0.7),)
        )
    )
    load = sample_species(species, BOX, count=500, nvel=3, rng=RandomParams(seed=2))
    assert np.all(load.positions >= np.array([[0.0], [0.0]]))
    assert np.all(load.positions < np.array([[2.0], [1.0]]))
    # the quiet version is exact even at the edge of the accepted range
    quiet = _species(
        loading=InitialLoading(
            quiet=True,
            perturbations=(DensityPerturbation(amplitude, mode=1, phase=0.7),),
        )
    )
    load = sample_species(quiet, BOX, count=500, nvel=3, rng=RandomParams(seed=2))
    assert np.all(load.positions >= np.array([[0.0], [0.0]]))
    assert np.all(load.positions < np.array([[2.0], [1.0]]))
