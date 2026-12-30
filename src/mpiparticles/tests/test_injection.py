"""Tests for the timestep sources of `mpiparticles.injection`."""

from __future__ import annotations

import copy
import os
import subprocess
import sys

import cunumpy as xp
import numpy as np
import pytest
from mpiarray.boundingbox import BoundingBox
from scipy import constants
from simgeometry.objects.aperture2d import Aperture2D
from simgeometry.objects.circle import Circle
from simgeometry.objects.polygon import Polygon
from simgeometry.objects.polyline import Polyline
from simgeometry.objects.rectangle import Rectangle
from simgeometry.objects.sphere import Sphere
from simgeometry.operations import Section, TransformedShape

from mpiparticles import ParticleStore
from mpiparticles.injection import (
    ChargeBalanceSource,
    DirectedSource,
    MarkerSpecies,
    PlanarFluxInjector1D,
    PlanarFluxInjector2D,
    PlanarFluxInjector3D,
    ProfiledVolumeSource,
    ReemissionSource,
    SurfaceConversionSource,
    SurfaceSource,
    UniformVolumeSource,
    cosine_profile,
    emitted_charge,
    object_surface_segments,
    object_surface_triangles,
    planar_flux_injector,
)
from mpiparticles.sampling import ImportanceSampling, PositionBias
from mpiparticles.tests.test_device_exchange import has_gpu

ELECTRON_MASS = constants.m_e
PROTON_MASS = constants.m_p


def _host(array) -> np.ndarray:
    return np.asarray(xp.to_numpy(array) if xp.is_gpu(array) else array)


class Species:
    """A store with its species, as a code keeps them."""

    def __init__(
        self,
        ndim: int,
        nvel: int,
        weight: float = 1.0,
        temperature_ev: float = 1.0,
        mass: float = ELECTRON_MASS,
        charge: float = -constants.e,
    ) -> None:
        self.info = MarkerSpecies(
            charge=charge,
            mass=mass,
            weight=weight,
            thermal_velocity=float(np.sqrt(constants.e * temperature_ev / mass)),
            ndim=ndim,
            nvel=nvel,
        )
        self.store = ParticleStore(ndim=ndim, nvel=nvel)

    def inject(self, source, dt: float) -> int:
        return source.inject(self.store, dt, self.info)

    @property
    def v_th(self) -> float:
        return self.info.thermal_velocity

    @property
    def positions(self) -> np.ndarray:
        return _host(self.store.positions[:, : self.store.length])

    @property
    def velocities(self) -> np.ndarray:
        return _host(self.store.velocities[:, : self.store.length])

    @property
    def weights(self) -> np.ndarray:
        return _host(self.store.weights[: self.store.length])


def test_marker_species_validates_and_converts_temperatures() -> None:
    species = MarkerSpecies(charge=1.0, mass=2.0, weight=1.0, thermal_velocity=3.0)
    assert species.thermal_velocity_at(None) == 3.0
    assert species.thermal_velocity_at(2.0) == pytest.approx(np.sqrt(constants.e))
    for bad in ({"weight": 0.0}, {"mass": 0.0}, {"thermal_velocity": -1.0}):
        with pytest.raises(ValueError):
            MarkerSpecies(**{"charge": 1.0, "mass": 1.0, "weight": 1.0, **bad})


def test_inject_checks_the_store_components() -> None:
    species = Species(ndim=1, nvel=1)
    source = PlanarFluxInjector1D(position=0.0, current_density=1.0)
    with pytest.raises(ValueError, match="components"):
        source.inject(ParticleStore(ndim=1, nvel=3), 1.0, species.info)


# Planar flux


def test_planar_flux_1d_tracks_the_current_density() -> None:
    species = Species(ndim=1, nvel=1, weight=1.0e3)
    current_density = 2.0
    source = PlanarFluxInjector1D(position=0.25, current_density=current_density, rng=1)
    dt = 1.0e-15
    created = sum(species.inject(source, dt) for _ in range(500))
    expected = current_density * dt * 500 / constants.e / 1.0e3
    assert abs(created - expected) <= 1.0 + 1e-9
    np.testing.assert_allclose(species.positions, 0.25)
    # balanced pairs: as many go left as right
    assert abs(np.sum(np.sign(species.velocities[0]))) <= 1
    assert source.position == 0.25 and source.direction is None
    assert source.current_density == current_density and source.sampling is None
    assert source.bounding_box.lower_bound == (0.25,)


def test_planar_flux_1d_in_a_fixed_direction_has_the_flux_speeds() -> None:
    species = Species(ndim=1, nvel=3, weight=1.0)
    source = PlanarFluxInjector1D(
        position=0.0,
        current_density=1.0e5 * constants.e,
        rng=2,
        direction=-1.0,
    )
    assert species.inject(source, 1.0) == 100_000
    v = species.velocities
    assert np.all(v[0] < 0.0)
    np.testing.assert_array_equal(v[1:], 0.0)  # padded components
    assert np.mean(-v[0]) == pytest.approx(species.v_th * np.sqrt(np.pi / 2), rel=0.01)


def test_planar_flux_1d_checks() -> None:
    with pytest.raises(ValueError):
        PlanarFluxInjector1D(position=0.0, current_density=-1.0)
    with pytest.raises(ValueError):
        PlanarFluxInjector1D(position=0.0, current_density=1.0, direction=0.0)
    source = PlanarFluxInjector1D(position=0.0, current_density=1.0)
    for args in ((1.0, 1.0, -1.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0)):
        with pytest.raises(ValueError):
            source.markers_per_step(*args)
    with pytest.raises(ValueError, match="1-D"):
        source.emit(1.0, Species(ndim=2, nvel=2).info)


def test_planar_flux_thermalized_velocities_are_balanced_left_right() -> None:
    source = PlanarFluxInjector1D(position=0.0, current_density=1.0, rng=3)
    first = _host(source.sample_thermalized_velocities(3, 1.0))
    second = _host(source.sample_thermalized_velocities(3, 1.0))
    signs = np.sign(np.concatenate([first[0], second[0]]))
    assert signs.tolist() == [1, -1, 1, -1, 1, -1]
    assert source.sample_thermalized_velocities(0, 1.0).shape == (1, 0)
    with pytest.raises(ValueError):
        source.sample_thermalized_velocities(-1, 1.0)
    with pytest.raises(ValueError):
        source.sample_thermalized_velocities(1, -1.0)
    directed = PlanarFluxInjector1D(position=0.0, current_density=1.0, direction=1.0)
    assert np.all(_host(directed.sample_thermalized_velocities(10, 1.0)) > 0.0)


def test_planar_flux_1d_with_sampling_preserves_the_current() -> None:
    species = Species(ndim=1, nvel=1)
    source = PlanarFluxInjector1D(
        position=0.0,
        current_density=1.0e5 * constants.e,
        direction=1.0,
        rng=7,
        sampling=ImportanceSampling(temperature_ratio=4.0),
    )
    assert species.inject(source, 1.0) == 100_000
    v, w = species.velocities[0], species.weights
    assert np.all(v > 0.0)
    assert np.sum(w) == pytest.approx(1.0e5, rel=0.02)
    assert np.sum(w * v) / np.sum(w) == pytest.approx(
        species.v_th * np.sqrt(np.pi / 2.0), rel=0.02
    )
    # the hotter sampling puts many more markers above 3 v_th
    assert np.mean(v > 3.0 * species.v_th) > 5 * np.exp(-4.5)


def test_planar_flux_2d_emits_on_the_line() -> None:
    species = Species(ndim=2, nvel=3, weight=1.0)
    source = PlanarFluxInjector2D(
        x_source=0.1,
        y_lo=0.2,
        y_hi=0.7,
        current_density=2.0e5 * constants.e,
        inject_direction=None,
        rng=4,
    )
    assert species.inject(source, 1.0) in (99_999, 100_000)
    x, y = species.positions
    np.testing.assert_allclose(x, 0.1)
    assert y.min() >= 0.2 and y.max() <= 0.7
    v = species.velocities
    assert abs(np.sum(np.sign(v[0]))) <= 1
    assert np.std(v[1]) == pytest.approx(species.v_th, rel=0.02)
    np.testing.assert_array_equal(v[2], 0.0)
    assert source.position == 0.1 and source.direction is None
    assert source.current_density == pytest.approx(2.0e5 * constants.e)
    assert source.sampling is None and source.bounding_box.ndim == 2
    assert species.inject(source, 0.0) == 0


def test_planar_flux_2d_cold_and_cylindrical() -> None:
    cold = PlanarFluxInjector2D(0.0, 0.0, 1.0, constants.e * 1.0e3, transverse="cold")
    _, velocities = cold.emit(1.0, Species(ndim=2, nvel=2).info)[:2]
    np.testing.assert_array_equal(_host(velocities[1]), 0.0)
    assert _host(cold.sample_thermalized_velocities(4, 1.0)).shape == (2, 4)
    ring = PlanarFluxInjector2D(
        0.0, 0.0, 1.0, constants.e * 1.0e4, rng=5, rethermalize=True
    )
    ring.cylindrical = True
    assert ring.rethermalizes
    species = Species(ndim=2, nvel=3)
    created = species.inject(ring, 1.0)
    assert created == int(np.floor(np.pi * 1.0e4))
    # rings weighted by r: a uniform current density over the disc
    assert np.sum(species.weights) == pytest.approx(created, rel=0.02)
    assert np.std(species.velocities[2]) == pytest.approx(species.v_th, rel=0.05)
    assert _host(ring.sample_thermalized_velocities(4, 1.0)).shape == (3, 4)
    ring.flux_fraction = 0.5
    sampled = PlanarFluxInjector2D(
        0.0, 0.0, 1.0, constants.e * 1.0e4, sampling=ImportanceSampling()
    )
    sampled.cylindrical = True
    with pytest.raises(NotImplementedError):
        sampled.emit(1.0, species.info)


def test_planar_flux_2d_checks() -> None:
    for args, kwargs in (
        ((0.0, 0.0, 1.0, -1.0), {}),
        ((0.0, 1.0, 0.0, 1.0), {}),
        ((0.0, 0.0, 1.0, 1.0, 0.0), {}),
        ((0.0, 0.0, 1.0, 1.0), {"transverse": "warm"}),
    ):
        with pytest.raises(ValueError):
            PlanarFluxInjector2D(*args, **kwargs)
    source = PlanarFluxInjector2D(0.0, 0.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="2-D"):
        source.emit(1.0, Species(ndim=1, nvel=1).info)
    for args in ((-1, 1.0), (1, -1.0)):
        with pytest.raises(ValueError):
            source.sample_thermalized_velocities(*args)


@pytest.mark.parametrize("transverse", ["thermal", "cold"])
def test_planar_flux_2d_with_sampling_biases_y(transverse: str) -> None:
    species = Species(ndim=2, nvel=2)
    bias = PositionBias(points=[0.0, 1.0], values=[0.1, 1.0], axis=1)
    source = PlanarFluxInjector2D(
        x_source=0.0,
        y_lo=0.0,
        y_hi=1.0,
        current_density=1.0e5 * constants.e,
        rng=11,
        transverse=transverse,
        sampling=ImportanceSampling(temperature_ratio=2.0, position_bias=bias),
    )
    assert species.inject(source, 1.0) == 100_000
    positions, velocities, w = species.positions, species.velocities, species.weights
    np.testing.assert_allclose(positions[0], 0.0)
    assert np.sum(w) == pytest.approx(1.0e5, rel=0.03)
    if transverse == "thermal":
        assert np.sum(w * velocities[1] ** 2) / np.sum(w) == pytest.approx(
            species.v_th**2, rel=0.04
        )
    upper, lower = positions[1] > 0.9, positions[1] < 0.1
    assert np.count_nonzero(upper) > 4 * np.count_nonzero(lower)
    # weighted, both ends carry the same flux
    assert np.sum(w[upper]) == pytest.approx(np.sum(w[lower]), rel=0.15)


def test_planar_flux_injector_on_a_box() -> None:
    one = planar_flux_injector(BoundingBox(lower_bound=(0.5,), upper_bound=(1.0,)), 1.0)
    assert isinstance(one, PlanarFluxInjector1D) and one.position == 0.5
    two = planar_flux_injector(
        BoundingBox(lower_bound=(0.5, 0.0), upper_bound=(1.0, 2.0)), 1.0
    )
    assert isinstance(two, PlanarFluxInjector2D)
    assert two.bounding_box.upper_bound == (0.5, 2.0)
    three = planar_flux_injector(
        BoundingBox(lower_bound=(0.5, 0.0, 1.0), upper_bound=(1.0, 2.0, 3.0)), 1.0
    )
    assert isinstance(three, PlanarFluxInjector3D)
    assert three.bounding_box.upper_bound == (0.5, 2.0, 3.0)
    assert three.area == pytest.approx(4.0)
    with pytest.raises(NotImplementedError):
        planar_flux_injector(
            BoundingBox(lower_bound=(0.0,) * 3, upper_bound=(1.0,) * 3),
            1.0,
            sampling=ImportanceSampling(),
        )


@pytest.mark.parametrize("shape", ["rectangle", "ellipse"])
def test_planar_flux_3d_emits_the_current_over_the_patch(shape: str) -> None:
    species = Species(ndim=3, nvel=3, weight=1.0)
    source = PlanarFluxInjector3D(
        0.1, 0.0, 2.0, -1.0, 1.0, 1.0e5 * constants.e, rng=3, shape=shape
    )
    area = 4.0 if shape == "rectangle" else np.pi
    assert source.area == pytest.approx(area) and source.shape == shape
    created = species.inject(source, 1.0)
    assert created == int(np.floor(1.0e5 * area))
    x, y, z = species.positions
    np.testing.assert_allclose(x, 0.1)
    if shape == "rectangle":
        assert y.min() >= 0.0 and y.max() <= 2.0 and z.min() >= -1.0 and z.max() <= 1.0
    else:
        radius = np.hypot(y - 1.0, z)
        assert radius.max() <= 1.0
        # uniform over the disc: half the markers within 1/sqrt(2)
        assert np.mean(radius < np.sqrt(0.5)) == pytest.approx(0.5, abs=0.01)
    v = species.velocities
    assert np.all(v[0] > 0.0)
    assert np.mean(v[0]) == pytest.approx(species.v_th * np.sqrt(np.pi / 2.0), rel=0.02)
    for component in (v[1], v[2]):
        assert np.std(component) == pytest.approx(species.v_th, rel=0.02)
    assert source.position == 0.1 and source.direction == 1.0
    assert source.sampling is None and source.bounding_box.ndim == 3
    assert source.current_density == pytest.approx(1.0e5 * constants.e)


def test_planar_flux_3d_cold_balanced_and_rethermalized() -> None:
    source = PlanarFluxInjector3D(
        0.0,
        0.0,
        1.0,
        0.0,
        1.0,
        1.0e4 * constants.e,
        None,
        rng=2,
        transverse="cold",
        rethermalize=True,
    )
    assert source.rethermalizes and source.direction is None
    _, velocities, _ = source.emit(1.0, Species(ndim=3, nvel=3).info)
    v = _host(velocities)
    np.testing.assert_array_equal(v[1:], 0.0)
    assert abs(np.sum(np.sign(v[0]))) <= 1
    resampled = _host(source.sample_thermalized_velocities(5, 1.0))
    assert resampled.shape == (3, 5)
    source.flux_fraction = 0.5
    assert source.markers_per_step(constants.e, 1.0, 1.0) == 5_000
    assert source.markers_per_step(constants.e, 1.0, 0.0) == 0


@pytest.mark.parametrize("transverse", ["thermal", "cold"])
@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_planar_flux_3d_from_a_plane_normal_to_any_axis(
    axis: str, transverse: str
) -> None:
    species = Species(ndim=3, nvel=3, weight=1.0)
    source = PlanarFluxInjector3D(
        0.1,
        1.0,
        2.0,
        -3.0,
        -1.0,
        2.0e4 * constants.e,
        -1.0,
        rng=5,
        transverse=transverse,
        axis=axis,
    )
    assert source.axis == axis and source.position == 0.1
    assert source.area == pytest.approx(2.0)
    assert species.inject(source, 1.0) == 40_000
    normal = "xyz".index(axis)
    first, second = (normal + 1) % 3, (normal + 2) % 3
    x, v = species.positions, species.velocities
    np.testing.assert_array_equal(x[normal], 0.1)
    for component, low, high in ((first, 1.0, 2.0), (second, -3.0, -1.0)):
        assert low <= x[component].min() < low + 0.01
        assert high - 0.01 < x[component].max() <= high
        assert source.bounding_box.lower_bound[component] == low
        assert source.bounding_box.upper_bound[component] == high
        spread = species.v_th if transverse == "thermal" else 0.0
        assert np.std(v[component]) == pytest.approx(spread, rel=0.02)
    assert np.all(v[normal] < 0.0)
    assert np.mean(v[normal]) == pytest.approx(
        -species.v_th * np.sqrt(np.pi / 2.0), rel=0.02
    )


def test_planar_flux_3d_checks() -> None:
    for args, kwargs in (
        ((0.0, 0.0, 1.0, 0.0, 1.0, -1.0), {}),
        ((0.0, 1.0, 0.0, 0.0, 1.0, 1.0), {}),
        ((0.0, 0.0, 1.0, 1.0, 1.0, 1.0), {}),
        ((0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0), {}),
        ((0.0, 0.0, 1.0, 0.0, 1.0, 1.0), {"shape": "disc"}),
        ((0.0, 0.0, 1.0, 0.0, 1.0, 1.0), {"transverse": "warm"}),
        ((0.0, 0.0, 1.0, 0.0, 1.0, 1.0), {"axis": "r"}),
        ((0.0, 0.0, 1.0, 0.0, 1.0, 1.0), {"axis": "y", "rethermalize": True}),
    ):
        with pytest.raises(ValueError):
            PlanarFluxInjector3D(*args, **kwargs)
    source = PlanarFluxInjector3D(0.0, 0.0, 1.0, 0.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="3-D"):
        source.emit(1.0, Species(ndim=2, nvel=3).info)
    for args in ((-1, 1.0), (1, -1.0)):
        with pytest.raises(ValueError):
            source.sample_thermalized_velocities(*args)
    source = PlanarFluxInjector3D(0.0, 0.0, 1.0, 0.0, 1.0, 1.0, axis="z")
    with pytest.raises(ValueError, match="normal to x"):
        source.sample_thermalized_velocities(1, 1.0)


# Volume sources


def test_volume_rate_is_exact_on_average_and_markers_lie_in_the_box() -> None:
    species = Species(ndim=2, nvel=2, weight=1.0e6, mass=PROTON_MASS)
    box = BoundingBox(lower_bound=(0.1, 0.2), upper_bound=(0.4, 0.9))
    rate = 3.7e15
    source = UniformVolumeSource(bounding_box=box, rate=rate, rng=1)
    dt = 1.0e-10
    created = sum(species.inject(source, dt) for _ in range(500))
    assert abs(created - rate * dt * 500 / 1.0e6) <= 1.0 + 1e-9
    positions = species.positions
    assert positions.shape[1] == created
    assert np.all((positions[0] >= 0.1) & (positions[0] <= 0.4))
    assert np.all((positions[1] >= 0.2) & (positions[1] <= 0.9))
    assert source.bounding_box is box and source.sampling is None


def test_disc_volume_source_fills_the_inscribed_disc_uniformly() -> None:
    species = Species(ndim=2, nvel=2, weight=1.0)
    box = BoundingBox(lower_bound=(-0.5, 1.0), upper_bound=(0.5, 2.0))
    source = UniformVolumeSource(bounding_box=box, rate=4.0e4, rng=5, shape="disc")
    species.inject(source, 1.0)
    x, y = species.positions[0], species.positions[1] - 1.5
    radius = np.hypot(x, y)
    assert source.shape == "disc" and radius.max() <= 0.5
    # uniform in area: half of the markers inside r = 0.5 / sqrt(2); centred on the box
    assert abs(np.mean(radius < 0.5 / np.sqrt(2.0)) - 0.5) < 0.01
    assert abs(x.mean()) < 0.01 and abs(y.mean()) < 0.01


def test_disc_volume_source_needs_a_square_2d_box() -> None:
    for box in (
        BoundingBox(lower_bound=(0.0, 0.0), upper_bound=(1.0, 2.0)),
        BoundingBox(lower_bound=(0.0,), upper_bound=(1.0,)),
    ):
        with pytest.raises(ValueError, match="square 2-D"):
            UniformVolumeSource(bounding_box=box, rate=1.0, shape="disc")
    square = BoundingBox(lower_bound=(0.0, 0.0), upper_bound=(1.0, 1.0))
    with pytest.raises(ValueError, match="shape must be"):
        UniformVolumeSource(bounding_box=square, rate=1.0, shape="star")


def test_volume_velocities_are_maxwellian_and_the_rate_can_change() -> None:
    species = Species(ndim=2, nvel=2)
    box = BoundingBox(lower_bound=(0.0, 0.0), upper_bound=(1.0, 1.0))
    source = UniformVolumeSource(bounding_box=box, rate=2.0e5, rng=3)
    species.inject(source, 1.0)
    velocities = species.velocities
    assert velocities.shape == (2, 200_000)
    np.testing.assert_allclose(velocities.std(axis=1), species.v_th, rtol=0.02)
    source.rate = 10.0
    assert source.rate == 10.0
    with pytest.raises(ValueError):
        source.rate = float("nan")
    source.flux_fraction = 0.5
    assert source.flux_fraction == 0.5
    assert species.inject(source, 1.0) == 5
    with pytest.raises(ValueError):
        source.flux_fraction = 0.0
    with pytest.raises(ValueError):
        UniformVolumeSource(bounding_box=box, rate=-1.0)
    with pytest.raises(ValueError, match="box is 2-D"):
        source.emit(1.0, Species(ndim=1, nvel=1).info)


def test_volume_fractional_markers_carry_over() -> None:
    species = Species(ndim=2, nvel=2)
    box = BoundingBox(lower_bound=(0.0, 0.0), upper_bound=(1.0, 1.0))
    source = UniformVolumeSource(bounding_box=box, rate=0.3)
    counts = [species.inject(source, 1.0) for _ in range(10)]
    assert sum(counts) in (2, 3)
    assert max(counts) == 1


def test_cylindrical_volume_rings_are_weighted_by_radius() -> None:
    species = Species(ndim=2, nvel=3)
    box = BoundingBox(lower_bound=(0.0, 0.0), upper_bound=(1.0, 1.0))
    source = UniformVolumeSource(bounding_box=box, rate=1.0e5, rng=2)
    source.cylindrical = True
    species.inject(source, 1.0)
    np.testing.assert_allclose(species.weights, 2.0 * species.positions[1])
    sampled = UniformVolumeSource(box, rate=10.0, sampling=ImportanceSampling())
    sampled.cylindrical = True
    with pytest.raises(NotImplementedError):
        sampled.emit(1.0, species.info)


def _emit_rings(source, num: int = 200_000) -> tuple[np.ndarray, np.ndarray]:
    """Return the radii and weights of one step of ``source`` in (x, r)."""
    species = Species(ndim=2, nvel=3)
    source.cylindrical = True
    assert species.inject(source, 1.0) == num
    return species.positions[1], species.weights


def _assert_total_is_the_rate(r: np.ndarray, weights: np.ndarray) -> None:
    """The total equals the rate (one particle per marker) within 4 standard errors."""
    error = np.std(r) / np.mean(r) / np.sqrt(r.size)
    assert abs(np.sum(weights) / r.size - 1.0) < 4.0 * error


@pytest.mark.parametrize("axis", [1, -1])
@pytest.mark.parametrize(
    ("lower", "points", "values"),
    [
        (0.0, [0.0, 1.0], [1.0, 0.0]),
        (0.0, [0.0, 1.0], [0.0, 1.0]),
        (0.0, [0.0, 0.5], [1.0, 1.0]),
        (0.0, [0.0, 1.0], [1.0, 1.0]),
        (0.5, [0.5, 1.0], [1.0, 0.0]),
        (0.5, [0.0, 2.0], [2.0, 0.0]),
    ],
    ids=["falling", "rising", "half", "flat", "annulus", "wider-than-the-box"],
)
def test_a_radial_profile_keeps_the_rate_and_the_shape(
    axis, lower, points, values
) -> None:
    box = BoundingBox(lower_bound=(0.0, lower), upper_bound=(1.0, 1.0))
    source = ProfiledVolumeSource(box, 2.0e5, points, values, axis=axis, rng=3)
    r, weights = _emit_rings(source)
    _assert_total_is_the_rate(r, weights)
    # the rate per volume follows the profile: its integral over r dr in each bin
    edges = np.linspace(lower, 1.0, 11)
    fine = np.linspace(lower, 1.0, 10_001)
    density = np.interp(fine, points, values, right=0.0) * fine
    cells = 0.5 * (density[1:] + density[:-1]) * np.diff(fine)
    expected = np.histogram(0.5 * (fine[1:] + fine[:-1]), edges, weights=cells)[0]
    created = np.histogram(r, edges, weights=weights)[0]
    np.testing.assert_allclose(
        created / np.sum(created), expected / np.sum(expected), atol=0.004
    )


def test_a_peak_between_two_nodes_of_the_table_is_kept() -> None:
    # the nodes of the uniform table are at 1.2207e-3 and 1.4648e-3
    box = BoundingBox(lower_bound=(0.0, 0.0), upper_bound=(1.0, 1.0))
    points, values = [0.0, 1.3e-3, 1.35e-3, 1.4e-3, 1.0], [0.0, 0.0, 1.0, 0.0, 0.0]
    source = ProfiledVolumeSource(box, 2.0e5, points, values, axis=1, rng=3)
    r, weights = _emit_rings(source)
    assert r.min() >= 1.3e-3 and r.max() <= 1.4e-3
    _assert_total_is_the_rate(r, weights)


def test_the_mean_radius_is_that_of_the_table() -> None:
    # the ramp fills one interval of the table, which is drawn uniformly: the mean is
    # 5e-5, not the 3.3e-5 of the exact ramp
    box = BoundingBox(lower_bound=(0.0, 0.0), upper_bound=(1.0, 1.0))
    points, values = [0.0, 1.0e-4, 1.0], [1.0, 0.0, 0.0]
    source = ProfiledVolumeSource(box, 2.0e5, points, values, axis=1, rng=3)
    r, weights = _emit_rings(source)
    assert np.mean(r) == pytest.approx(5.0e-5, rel=0.01)
    _assert_total_is_the_rate(r, weights)


def _cosine_source(**kwargs) -> ProfiledVolumeSource:
    box = BoundingBox(lower_bound=(0.2, 0.0), upper_bound=(0.6, 1.0))
    points, values = cosine_profile(0.2, 0.6)
    return ProfiledVolumeSource(
        box, rate=kwargs.pop("rate", 4.0e5), points=points, values=values, **kwargs
    )


GPU_DRAWS = """
import cunumpy as xp
import numpy as np
from mpiarray.boundingbox import BoundingBox

from mpiparticles.injection import ProfiledVolumeSource

xp.set_backend("cupy")
box = BoundingBox(lower_bound=(0.2, -1.0, 3.0), upper_bound=(0.6, 1.0, 4.0))
for axis, points, values in (
    (0, [0.2, 0.4, 0.6], [0.0, 1.0, 0.0]),
    (2, [3.2, 3.4, 3.5, 3.7, 3.8, 4.0], [1.0, 1.0, 0.0, 0.0, 2.0, 0.0]),  # with a gap
):
    source, same = (
        ProfiledVolumeSource(box, 1.0, points, values, axis=axis, rng=7) for _ in "ab"
    )
    num = 5000
    draws = xp.to_numpy(same._position_rng.random(size=(3, num)))
    drawn = source._draw_positions(num)
    assert xp.is_gpu(drawn) and drawn.shape == (3, num)
    lower = np.array(box.lower_bound)[:, None]
    expected = lower + (np.array(box.upper_bound)[:, None] - lower) * draws
    expected[axis] = np.interp(
        draws[axis], xp.to_numpy(source._table_cdf), xp.to_numpy(source._table_x)
    )
    np.testing.assert_allclose(xp.to_numpy(drawn), expected, rtol=1e-14, atol=1e-14)
    assert source._draw_positions(1).shape == (3, 1)
print("DRAWS_OK")
"""


def test_the_positions_drawn_on_a_gpu_are_those_of_the_array_operations() -> None:
    if not has_gpu():
        pytest.skip("needs CuPy and a GPU")
    env = {k: v for k, v in os.environ.items() if k != "CUNUMPY_FAKE_CUPY"}
    result = subprocess.run(
        [sys.executable, "-c", GPU_DRAWS],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert "DRAWS_OK" in result.stdout


def test_a_profile_along_x_weights_the_rings_by_radius() -> None:
    source = _cosine_source(rng=1, rate=2.0e5)
    r, weights = _emit_rings(source)
    np.testing.assert_allclose(weights, 2.0 * r)


def test_a_disc_in_the_meridional_plane_keeps_the_rate() -> None:
    box = BoundingBox(lower_bound=(0.0, 0.5), upper_bound=(1.0, 1.5))
    r, weights = _emit_rings(UniformVolumeSource(box, 2.0e5, rng=4, shape="disc"))
    np.testing.assert_allclose(weights, r)
    _assert_total_is_the_rate(r, weights)


def test_radial_profiles_pair_and_refuse_importance_sampling() -> None:
    box = BoundingBox(lower_bound=(0.0, 0.0), upper_bound=(1.0, 1.0))
    profile = {"points": [0.0, 1.0], "values": [1.0, 0.0], "axis": 1}
    made = [
        _emit_rings(
            ProfiledVolumeSource(box, 1000.0, rng=seed, pair_rng=9, **profile), 1000
        )
        for seed in (1, 2)
    ]
    assert np.array_equal(made[0], made[1])
    sampled = ProfiledVolumeSource(box, 10.0, sampling=ImportanceSampling(), **profile)
    sampled.cylindrical = True
    with pytest.raises(NotImplementedError):
        sampled.emit(1.0, Species(ndim=2, nvel=3).info)


@pytest.mark.parametrize(
    ("lower", "upper"), [(-1.0, 0.5), (-0.01, 0.01), (-0.02, 0.02), (-1.5, 1.5)]
)
def test_a_radial_profile_around_the_axis_keeps_unit_weights(lower, upper) -> None:
    # as for a uniform source: there is no mean radius to weight by; the mean of a
    # symmetric profile is zero only to round-off
    box = BoundingBox(lower_bound=(0.0, lower), upper_bound=(1.0, upper))
    points, values = cosine_profile(lower, upper)
    source = ProfiledVolumeSource(box, 100.0, points, values, axis=1)
    assert np.array_equal(_emit_rings(source, 100)[1], np.ones(100))


def test_volume_source_with_sampling_preserves_the_rate() -> None:
    species = Species(ndim=2, nvel=2)
    box = BoundingBox(lower_bound=(0.0, 0.0), upper_bound=(1.0, 1.0))
    bias = PositionBias(points=[0.0, 1.0], values=[1.0, 0.25], axis=1)
    sampling = ImportanceSampling(temperature_ratio=2.0, position_bias=bias)
    source = UniformVolumeSource(bounding_box=box, rate=1.0e5, rng=3, sampling=sampling)
    assert source.sampling is sampling
    assert species.inject(source, 1.0) == 100_000
    positions, w = species.positions, species.weights
    assert np.sum(w) == pytest.approx(1.0e5, rel=0.02)
    assert np.count_nonzero(positions[1] < 0.1) > 2 * np.count_nonzero(
        positions[1] > 0.9
    )


def test_profiled_markers_follow_the_cosine_and_the_rate_is_the_total() -> None:
    species = Species(ndim=2, nvel=3, temperature_ev=10.0)
    assert species.inject(_cosine_source(rng=1), 1.0) == 400_000
    x, y = species.positions
    assert x.min() >= 0.2 and x.max() <= 0.6
    # on s in [-pi/2, pi/2] with density cos(s): <s^2> = pi^2/4 - 2
    s = (x - 0.4) / 0.4 * np.pi
    assert np.mean(s**2) == pytest.approx(np.pi**2 / 4 - 2.0, rel=0.01)
    assert np.mean(y) == pytest.approx(0.5, abs=0.005)


def test_sources_with_alike_pair_generators_create_pairs_at_the_same_positions() -> (
    None
):
    electrons = Species(ndim=2, nvel=3, temperature_ev=10.0)
    ions = Species(ndim=2, nvel=3, temperature_ev=10.0, mass=131.0 * PROTON_MASS)
    for species, seed in ((electrons, 1), (ions, 2)):
        species.inject(_cosine_source(rng=seed, pair_rng=9, rate=1000.0), 1.0)
    assert np.array_equal(electrons.positions, ions.positions)
    assert np.std(electrons.velocities) / np.std(ions.velocities) == pytest.approx(
        np.sqrt(131.0 * PROTON_MASS / ELECTRON_MASS), rel=0.15
    )


@pytest.mark.parametrize("shape", ["box", "disc"])
def test_uniform_sources_pair_too(shape) -> None:
    box = BoundingBox(lower_bound=(0.0, 0.0), upper_bound=(1.0, 1.0))
    made = []
    for seed in (1, 2):
        species = Species(ndim=2, nvel=3, temperature_ev=10.0)
        source = UniformVolumeSource(box, 1000.0, rng=seed, pair_rng=9, shape=shape)
        for _ in range(2):
            species.inject(source, 1.0)
        made.append(species)
    assert np.array_equal(made[0].positions, made[1].positions)
    assert not np.array_equal(made[0].velocities, made[1].velocities)


@pytest.mark.parametrize("profiled", [False, True])
@pytest.mark.parametrize(
    "sampling", [None, ImportanceSampling(temperature_ratio=2.0)], ids=["plain", "is"]
)
def test_a_volume_source_has_a_temperature_of_its_own(profiled, sampling) -> None:
    species = Species(ndim=2, nvel=3, temperature_ev=10.0)
    if profiled:
        source = _cosine_source(rng=1, sampling=sampling, temperature_ev=2.5)
    else:
        box = BoundingBox(lower_bound=(0.0, 0.0), upper_bound=(1.0, 1.0))
        source = UniformVolumeSource(
            box, 4.0e5, rng=1, sampling=sampling, temperature_ev=2.5
        )
    _, velocities, weights = source.emit(1.0, species.info)
    variance = np.sum(weights * velocities**2, axis=1) / np.sum(weights)
    np.testing.assert_allclose(variance, 2.5 * constants.e / ELECTRON_MASS, rtol=0.02)


def test_a_volume_source_is_cold_at_zero_and_refuses_no_temperature() -> None:
    box = BoundingBox(lower_bound=(0.0, 0.0), upper_bound=(1.0, 1.0))
    species = Species(ndim=2, nvel=3, temperature_ev=10.0)
    source = UniformVolumeSource(box, 100.0, rng=1, temperature_ev=0.0)
    _, velocities, _ = source.emit(1.0, species.info)
    assert velocities.shape == (3, 100) and not np.any(velocities)
    for temperature in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="temperature_ev must be finite"):
            UniformVolumeSource(box, 1.0, temperature_ev=temperature)


@pytest.mark.parametrize(
    ("points", "values"),
    [
        ([0.0, 1.0], [1.0, -1.0]),
        ([1.0, 0.0], [1.0, 1.0]),
        ([0.0, 1.0], [0.0, 0.0]),
        ([0.0], [1.0]),
        ([0.0, 1.0], [1.0, np.nan]),
        ([0.0, np.inf], [1.0, 1.0]),
        ([0.0, 1.0], [1.0, np.inf]),
    ],
)
def test_invalid_profiles_are_rejected(points, values) -> None:
    box = BoundingBox(lower_bound=(0.0, 0.0), upper_bound=(1.0, 1.0))
    with pytest.raises(ValueError):
        ProfiledVolumeSource(box, 1.0, points=points, values=values)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("points", [[0.0, 0.2], [0.0, 0.5], [1.0, 2.0], [2.0, 3.0]])
def test_a_profile_outside_the_box_is_rejected(axis, points) -> None:
    box = BoundingBox(lower_bound=(0.5, 0.5), upper_bound=(1.0, 1.0))
    with pytest.raises(ValueError, match="no weight inside the box"):
        ProfiledVolumeSource(box, 1.0, points, [1.0, 1.0], axis=axis)


# Wall-driven sources


def test_the_emission_plane_carries_away_the_absorbed_charge() -> None:
    electrons = Species(ndim=2, nvel=3, weight=10.0)
    absorbed = {"q": 0.0}
    source = ChargeBalanceSource(
        position=0.8,
        y_range=(0.0, 1.0),
        absorbed_charge=lambda: absorbed["q"],
        temperature_ev=10.0,
        rng=3,
    )
    charge = electrons.info.charge
    assert electrons.inject(source, 1e-9) == 0
    absorbed["q"] = 1000 * charge
    assert electrons.inject(source, 1e-9) == 100
    assert source.emitted_weight == pytest.approx(1000.0)
    assert electrons.inject(source, 1e-9) == 0
    # net positive charge at the anode: the deficit is made up before the next emission
    absorbed["q"] = 500 * charge
    assert electrons.inject(source, 1e-9) == 0
    absorbed["q"] = 1500 * charge
    assert electrons.inject(source, 1e-9) == 50
    assert np.all(electrons.positions[0] == 0.8) and source.position == 0.8


def test_charge_balance_emits_a_full_maxwellian_at_its_temperature() -> None:
    electrons = Species(ndim=2, nvel=3)
    source = ChargeBalanceSource(
        0.5, (0.0, 1.0), lambda: 100_000 * electrons.info.charge, temperature_ev=25.0
    )
    electrons.inject(source, 1e-9)
    v = electrons.velocities
    expected = np.sqrt(25.0 * constants.e / ELECTRON_MASS)
    assert v.shape == (3, 100_000)
    assert np.std(v[0]) == pytest.approx(expected, rel=0.02)
    assert abs(np.mean(v[0])) < 0.02 * expected
    with pytest.raises(ValueError):
        ChargeBalanceSource(0.5, (1.0, 0.0), lambda: 0.0)
    with pytest.raises(ValueError):
        source.emit(1.0, Species(ndim=1, nvel=1).info)


def test_reemission_net_current_alone_emits_at_the_set_rate() -> None:
    electrons = Species(ndim=1, nvel=3, weight=1.0e6)
    source = ReemissionSource(position=1e-6, net_current_density=0.03, rng=1)
    assert source.position == 1e-6 and source.net_current_density == 0.03
    emitted = sum(electrons.inject(source, 1.0e-9) for _ in range(1000))
    assert emitted == pytest.approx(0.03 / constants.e * 1.0e-6 / 1.0e6, abs=1)
    assert source.emitted_weight == pytest.approx(emitted * 1.0e6)


def test_reemission_net_current_in_2d_is_per_unit_depth() -> None:
    # 0.03 A/m^2 over a line of 4 cm: 0.03 * 0.04 A per metre of depth
    electrons = Species(ndim=2, nvel=3, weight=1.0e5)
    source = ReemissionSource(
        position=1e-6, net_current_density=0.03, y_range=(0.01, 0.05), rng=1
    )
    emitted = sum(electrons.inject(source, 1.0e-9) for _ in range(1000))
    assert emitted == pytest.approx(0.03 * 0.04 / constants.e * 1.0e-6 / 1.0e5, abs=1)
    # the absorbed particles are added to it unchanged
    both = ReemissionSource(
        position=1e-6,
        absorbed_weight=lambda: 5.0e7,
        net_current_density=0.03,
        y_range=(0.01, 0.05),
        rng=1,
    )
    other = Species(ndim=2, nvel=3, weight=1.0e5)
    assert other.inject(both, 1.0e-6) == pytest.approx(emitted + 500, abs=1)


def test_every_absorbed_particle_is_emitted_again() -> None:
    electrons = Species(ndim=1, nvel=3, weight=10.0)
    absorbed = {"w": 0.0}
    source = ReemissionSource(position=0.0, absorbed_weight=lambda: absorbed["w"])
    assert electrons.inject(source, 1e-9) == 0
    absorbed["w"] = 1000.0
    assert electrons.inject(source, 1e-9) == 100
    absorbed["w"] = 1500.0
    assert electrons.inject(source, 1e-9) == 50


def test_reemission_velocities_are_a_flux_pointing_away_from_the_wall() -> None:
    electrons = Species(ndim=1, nvel=3)
    source = ReemissionSource(
        position=0.0,
        absorbed_weight=lambda: 200_000.0,
        direction=1.0,
        temperature_ev=4.0,
        rng=3,
    )
    electrons.inject(source, 1e-9)
    v = electrons.velocities
    v_th = np.sqrt(4.0 * constants.e / ELECTRON_MASS)
    assert np.all(v[0] > 0.0)
    assert np.mean(v[0]) == pytest.approx(v_th * np.sqrt(np.pi / 2.0), rel=0.01)
    assert np.std(v[1]) == pytest.approx(v_th, rel=0.01)
    backwards = ReemissionSource(0.9, absorbed_weight=lambda: 100.0, direction=-1.0)
    other = Species(ndim=2, nvel=3)
    with pytest.raises(ValueError, match="y_range"):
        other.inject(backwards, 1e-9)
    line = ReemissionSource(
        0.2, absorbed_weight=lambda: 500.0, direction=-1.0, y_range=(0.25, 0.75)
    )
    assert other.inject(line, 1e-9) == 500
    x, y = other.positions
    assert np.all(x == 0.2) and y.min() >= 0.25 and y.max() <= 0.75
    assert np.all(other.velocities[0] < 0.0)


def test_reemission_checks() -> None:
    for kwargs in (
        {"net_current_density": -1.0},
        {"direction": 0.0},
        {"y_range": (1.0, 0.0)},
        {"z_range": (1.0, 1.0)},
    ):
        with pytest.raises(ValueError):
            ReemissionSource(position=0.0, **kwargs)
    box = Species(ndim=3, nvel=3).info
    with pytest.raises(ValueError, match="3-D ReemissionSource needs a y_range"):
        ReemissionSource(position=0.0, z_range=(0.0, 1.0)).emit(1.0, box)
    with pytest.raises(ValueError, match="3-D ReemissionSource needs a z_range"):
        ReemissionSource(position=0.0, y_range=(0.0, 1.0)).emit(1.0, box)


def test_reemission_from_a_plane_in_3d() -> None:
    # 0.03 A/m^2 over 4 cm x 2 cm, and what the wall absorbed: physical particles
    electrons = Species(ndim=3, nvel=3, weight=1000.0, temperature_ev=1.0)
    y_range, z_range = (0.01, 0.05), (-0.01, 0.01)
    net = 0.03 * 0.04 * 0.02 / constants.e * 1.0e-6
    source = ReemissionSource(
        position=2e-6,
        absorbed_weight=lambda: 5.0e5,
        net_current_density=0.03,
        temperature_ev=4.0,
        y_range=y_range,
        z_range=z_range,
        rng=1,
    )
    emitted = sum(electrons.inject(source, 1.0e-9) for _ in range(1000))
    assert emitted == pytest.approx((net + 5.0e5) / 1000.0, abs=1)
    assert source.emitted_weight == pytest.approx(emitted * 1000.0)
    x, *plane = electrons.positions
    assert np.all(x == 2e-6)
    for values, (low, high) in zip(plane, (y_range, z_range), strict=True):
        assert values.min() >= low and values.max() <= high
        # uniform: the mean and the variance to four standard errors
        unit = (values - low) / (high - low)
        assert abs(unit.mean() - 0.5) < 4.0 / np.sqrt(12.0 * emitted)
        assert abs(unit.var() - 1.0 / 12.0) < 4.0 / np.sqrt(180.0 * emitted)
    assert abs(np.corrcoef(*plane)[0, 1]) < 4.0 / np.sqrt(emitted)
    v = electrons.velocities
    v_th = np.sqrt(4.0 * constants.e / ELECTRON_MASS)
    assert np.all(v[0] > 0.0)
    assert np.mean(v[0]) == pytest.approx(v_th * np.sqrt(np.pi / 2.0), rel=0.02)
    assert np.std(v[1]) == pytest.approx(v_th, rel=0.02)
    assert np.std(v[2]) == pytest.approx(v_th, rel=0.02)


# Surfaces


PLATE = Polygon(vertices=[(0.4, 0.2), (0.6, 0.2), (0.6, 0.8), (0.4, 0.8)])
DOMAIN = ((0.0, 0.0), (0.03, 0.012))


def _plasma_grid() -> Aperture2D:
    return Aperture2D(
        axis=0,
        position=0.006,
        vertices=((0.008, 0.006), (0.008, 0.002), (0.011, 0.002), (0.011, 0.006)),
    )


def test_segments_have_outward_normals_for_either_orientation() -> None:
    for vertices in (
        [(0, 0), (1, 0), (1, 1), (0, 1)],
        [(0, 0), (0, 1), (1, 1), (1, 0)],
    ):
        segments = object_surface_segments(Polygon(vertices=vertices))
        assert len(segments) == 4
        for start, end, normal in segments:
            assert np.dot(normal, 0.5 * (start + end) - 0.5) > 0.0
    circle = object_surface_segments(Circle(midpoint=(0.0, 0.0), radius=1.0))
    assert len(circle) == 64
    with pytest.raises(TypeError):
        object_surface_segments(object())


def _ring():
    return Circle((0.0, 0.0), 1.0) - Circle((0.0, 0.0), 0.4)


def _plate(*cut):
    """Return a square of side 2 without the rectangle ``cut`` (midpoint, sides)."""
    return Rectangle((0.0, 0.0), (2.0, 2.0)) - Rectangle(*cut)


def _section(shape):
    return Section(shape, z=0.0)


def _sphere(radius: float, **options):
    return Sphere((0.0, 0.0, 0.0), radius, **options)


def _mirrored(shape):
    return TransformedShape(shape, np.diag([-1.0, 1.0]), np.array([3.0, 0.0]))


def _assert_normals_leave(shape, step: float) -> None:
    """Assert that every normal of ``shape`` points from the solid to the outside."""
    starts, ends, normals = map(
        np.array, zip(*object_surface_segments(shape), strict=True)
    )
    middle = 0.5 * (starts + ends)
    assert np.all(shape.contains_points((middle - step * normals).T))
    assert not np.any(shape.contains_points((middle + step * normals).T))


def test_the_wall_of_a_hole_emits_into_the_hole() -> None:
    pytest.importorskip("shapely")
    ring = _ring()
    starts, ends, normals = map(
        np.array, zip(*object_surface_segments(ring), strict=True)
    )
    middle = 0.5 * (starts + ends)
    radius = np.hypot(*middle.T)
    outwards = np.sum(normals * middle, axis=1) / radius
    inner = radius < 0.7
    assert inner.any() and not inner.all()
    np.testing.assert_allclose(outwards, np.where(inner, -1.0, 1.0), rtol=0, atol=1e-9)

    source = SurfaceSource(ring, 1.0, rng=1, offset=1e-4)
    positions, velocities = source.sample(20_000, 1.0)
    assert not np.any(ring.contains_points(positions))
    radius = np.hypot(*positions)
    # as many from the wall of the hole as its share of the perimeter
    share = 0.4 / 1.4
    error = np.sqrt(share * (1.0 - share) / radius.size)
    assert abs(np.mean(radius < 0.7) - share) < 4.0 * error
    # they fly away from the wall
    radial = np.sum(positions * velocities, axis=0) / radius
    assert np.mean(radial[radius < 0.7]) < 0.0 < np.mean(radial[radius > 0.7])


def test_products_leave_the_wall_of_a_hole_into_the_hole() -> None:
    pytest.importorskip("shapely")
    source = SurfaceConversionSource(_ring(), "ions", 1.0, offset=1e-2, rng=1)
    source.add_impacts(np.array([[0.41], [0.0]]), np.array([200.0]))
    species = Species(ndim=2, nvel=3)
    assert species.inject(source, 1.0) == 200
    np.testing.assert_allclose(species.positions[0], 0.39, atol=1e-4)
    assert np.all(species.velocities[0] < 0.0)


@pytest.mark.parametrize(
    ("shape", "loops"),
    [
        (lambda: _plate((0.0, 0.0), (1.0, 1.0)), 2),
        (lambda: _plate((1.0, 0.0), (1.0, 0.5)), 1),
        (lambda: _plate((0.0, 0.0), (0.5, 3.0)), 2),
        (lambda: _mirrored(_plate((0.2, 0.1), (1.0, 1.0))), 2),
    ],
    ids=["square hole", "notch", "two pieces", "mirrored hole"],
)
def test_the_normals_of_a_cut_plate_leave_the_solid(shape, loops: int) -> None:
    pytest.importorskip("shapely")
    plate = shape()
    assert len(plate.outlines()) == loops
    _assert_normals_leave(plate, step=1e-6)


@pytest.mark.parametrize(
    ("shape", "loops"),
    [
        (lambda: _section(_sphere(1.0) - _sphere(0.4)), 2),
        (lambda: _section(_sphere(1.0, inverted=True)), 1),
        (lambda: _section(_sphere(1.0, inverted=True) | _sphere(0.4)), 2),
        (lambda: _section(_sphere(1.0) & _sphere(0.4, inverted=True)), 2),
        (lambda: _mirrored(_section(_sphere(1.0, inverted=True) | _sphere(0.4))), 2),
        (lambda: _mirrored(Circle((0.0, 0.0), 1.0, inverted=True)), 1),
    ],
    ids=["shell", "outside", "complement", "bounded", "mirrored", "circle"],
)
def test_the_normals_of_a_section_leave_the_solid(shape, loops: int) -> None:
    section = shape()
    assert len(section.outlines()) == loops
    _assert_normals_leave(section, step=1e-3)


def test_an_inverted_shell_has_the_opposite_normals() -> None:
    shell = _section(_sphere(1.0) - _sphere(0.4))
    complement = _section(_sphere(1.0, inverted=True) | _sphere(0.4))
    for shape, sign in ((shell, 1.0), (complement, -1.0)):
        starts, ends, normals = map(
            np.array, zip(*object_surface_segments(shape), strict=True)
        )
        middle = 0.5 * (starts + ends)
        radius = np.hypot(*middle.T)
        outwards = np.sum(normals * middle, axis=1) / radius
        assert np.all(sign * outwards[radius > 0.7] > 0.9)
        assert np.all(sign * outwards[radius < 0.7] < -0.9)


@pytest.mark.parametrize("step", [1, -1], ids=["forwards", "backwards"])
def test_an_open_curve_has_the_normals_of_its_closed_polygon(step: int) -> None:
    curve = Polyline([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)][::step])
    for start, end, normal in object_surface_segments(curve):
        assert np.dot(normal, 0.5 * (start + end) - [2 / 3, 1 / 3]) > 0.0


def test_aperture_surface_excludes_domain_boundary_edges() -> None:
    everything = SurfaceSource(_plasma_grid(), current_density=1.0)
    source = SurfaceSource(_plasma_grid(), current_density=1.0, domain_bounds=DOMAIN)
    assert everything.segments[0].shape[0] == 8
    assert source.segments[0].shape[0] == 6
    assert source.total_length == pytest.approx(everything.total_length - 0.006)


def test_select_keeps_only_the_channel_walls() -> None:
    source = SurfaceSource(
        _plasma_grid(),
        current_density=1.0,
        select=lambda midpoint, normal: (
            abs(normal[1]) > 0.5 and 0.008 < midpoint[0] < 0.011
        ),
        domain_bounds=DOMAIN,
    )
    assert source.total_length == pytest.approx(0.006)
    positions, velocities = source.sample(400, thermal_velocity=1.0e4)
    assert np.all(np.abs(positions[1] - 0.006) < 0.002 + 1e-5)
    # emitted towards the channel axis, away from the wall
    assert np.all(np.sign(0.006 - positions[1]) == np.sign(velocities[1]))


def test_surface_emission_rate_and_markers_lie_just_outside() -> None:
    species = Species(ndim=2, nvel=2, weight=1.0e3)
    source = SurfaceSource(PLATE, current_density=2.0, rng=5, offset=1e-4)
    assert source.particle_rate(constants.e) == pytest.approx(2.0 * 1.6 / constants.e)
    assert source.current_density == 2.0 and source.sampling is None
    dt = 1.0e-13
    created = sum(species.inject(source, dt) for _ in range(50))
    assert (
        abs(created - source.particle_rate(constants.e) * dt * 50 / 1.0e3) <= 1.0 + 1e-9
    )
    positions, velocities = species.positions, species.velocities
    assert not any(PLATE.contains(tuple(p)) for p in positions.T)
    vertical = (positions[0] < 0.4) | (positions[0] > 0.6)
    assert np.all(
        np.sign(velocities[0, vertical]) == np.sign(positions[0, vertical] - 0.5)
    )
    assert np.all(
        np.sign(velocities[1, ~vertical]) == np.sign(positions[1, ~vertical] - 0.5)
    )


# a cylinder of radius R and length L, and a cone of the same size, drawn mirrored
R, L = 0.5, 2.0
CYLINDER = [(0.0, -R), (L, -R), (L, R), (0.0, R)]
CYLINDER_AREA = 2 * np.pi * R * L + 2 * np.pi * R**2


def _surface_source(kind: str, **options) -> tuple[SurfaceSource, float]:
    """A source on a plate, a cylinder of revolution or a sphere, and its extent."""
    if kind == "plane":
        return SurfaceSource(PLATE, **options), 1.6
    if kind == "revolution":
        source = SurfaceSource(Polygon(vertices=CYLINDER), **options)
        source.cylindrical = True
        return source, CYLINDER_AREA
    from simgeometry.objects.sphere import Sphere

    source = SurfaceSource(Sphere(midpoint=(0.0, 0.0, 0.0), radius=0.5), **options)
    return source, source.total_area


@pytest.mark.parametrize("kind", ["plane", "revolution", "sphere"])
@pytest.mark.parametrize("number", [1, -1, 2, -3])
def test_a_surface_emits_the_current_for_every_charge(kind: str, number: int) -> None:
    source, extent = _surface_source(kind, current_density=2.0, rng=1)
    ndim = 3 if kind == "sphere" else 2
    charge = number * constants.e
    species = Species(ndim=ndim, nvel=3, weight=1.0e3, charge=charge)
    # tens to hundreds of markers per step, never a whole number
    dt, steps = 1.0e-14, 40
    assert source.particle_rate(charge) * dt / 1.0e3 % 1.0 > 1e-3
    for _ in range(steps):
        species.inject(source, dt)
    emitted = abs(charge) * np.sum(species.weights)
    assert abs(emitted - 2.0 * extent * dt * steps) <= abs(charge) * 1.0e3 * (1 + 1e-9)


def test_a_surface_emits_a_neutral_species_per_elementary_charge() -> None:
    created = {}
    for charge in (0.0, -0.0, constants.e, -constants.e):
        source = SurfaceSource(PLATE, current_density=2.0, rng=5)
        species = Species(ndim=2, nvel=2, weight=1.0e3, charge=charge)
        created[str(charge)] = sum(species.inject(source, 1.0e-13) for _ in range(9))
    counts = set(created.values())
    assert len(counts) == 1 and counts.pop() == int(1.8e-12 * 1.6 / constants.e / 1e3)


@pytest.mark.parametrize(
    "charge", [constants.e, -2.0 * constants.e, 0.0, float("nan"), float("inf")]
)
def test_a_conversion_source_does_not_read_the_charge(charge: float) -> None:
    source = SurfaceConversionSource(PLATE, "ions", 0.5, rng=1)
    assert source.particle_rate(charge) == 0.0
    source.add_impacts(np.array([[0.3], [0.0]]), np.array([20.0]))
    assert Species(ndim=2, nvel=2, charge=charge).inject(source, 1.0) == 10


def test_a_surface_carries_the_fraction_on_between_species_of_other_charge() -> None:
    source = SurfaceSource(PLATE, current_density=1.0, rng=5)
    dt = 0.5 / source.particle_rate(constants.e)
    # half a marker of charge e, a quarter of 2e, a sixth of -3e
    created = [
        Species(ndim=2, nvel=2, charge=number * constants.e).inject(source, dt)
        for number in (1, 2, 1, -3, 1, 2)
    ]
    assert created == [0, 0, 1, 0, 0, 1]


def test_a_rank_emits_its_share_of_the_surface_current() -> None:
    charge = 2.0 * constants.e
    source = SurfaceSource(PLATE, current_density=2.0, rng=5)
    source.flux_fraction = 0.25
    species = Species(ndim=2, nvel=2, charge=charge)
    dt = 1.0e-16
    created = sum(species.inject(source, dt) for _ in range(9))
    assert created == int(0.25 * 2.0 * 1.6 * 9 * dt / charge)
    # the rate is that of all ranks together
    assert source.particle_rate(charge) == pytest.approx(3.2 / charge)


@pytest.mark.parametrize("charge", [0.0, constants.e, -2.0 * constants.e])
def test_a_surface_without_a_current_emits_nothing(charge: float) -> None:
    source = SurfaceSource(PLATE, current_density=0.0)
    assert source.particle_rate(charge) == 0.0
    assert Species(ndim=2, nvel=2, charge=charge).inject(source, 1.0) == 0


@pytest.mark.parametrize("charge", [float("nan"), float("inf"), -float("inf")])
def test_a_surface_refuses_a_charge_that_is_not_finite(charge: float) -> None:
    source = SurfaceSource(PLATE, current_density=1.0)
    species = Species(ndim=2, nvel=2, charge=charge)
    for emit in (
        lambda: emitted_charge(charge),
        lambda: source.particle_rate(charge),
        lambda: species.inject(source, 1.0e-19),
    ):
        with pytest.raises(ValueError, match="charge of a species must be finite"):
            emit()


def test_surface_emission_temperature_overrides_the_species_temperature() -> None:
    species = Species(ndim=2, nvel=2, mass=PROTON_MASS)
    source = SurfaceSource(
        PLATE, current_density=constants.e * 1.0e5 / 1.6, temperature_ev=4.0, rng=2
    )
    species.inject(source, 1.0)
    v_th = np.sqrt(constants.e * 4.0 / PROTON_MASS)
    vertical = (species.positions[0] < 0.4) | (species.positions[0] > 0.6)
    assert np.std(species.velocities[1, vertical]) == pytest.approx(v_th, rel=0.05)


def test_surface_checks() -> None:
    with pytest.raises(ValueError, match="No emitting"):
        SurfaceSource(PLATE, current_density=1.0, select=lambda m, n: False)
    with pytest.raises(ValueError):
        SurfaceSource(PLATE, current_density=-1.0)
    with pytest.raises(ValueError):
        SurfaceSource(PLATE, current_density=1.0, offset=-1.0)
    source = SurfaceSource(PLATE, current_density=1.0)
    with pytest.raises(ValueError, match="cylindrical"):
        _ = source.total_area
    with pytest.raises(ValueError, match="2-D"):
        source.emit(1.0, Species(ndim=1, nvel=1).info)


def test_cylindrical_surface_emits_rings_with_an_azimuthal_velocity() -> None:
    disc = Polygon(vertices=[(0.0, 0.1), (0.1, 0.1), (0.1, 0.3), (0.0, 0.3)])
    source = SurfaceSource(disc, current_density=constants.e * 1.0e4, rng=4)
    source.cylindrical = True
    assert source.cylindrical
    # the swept areas: two annuli and two cylinders
    area = 2 * np.pi * (0.3**2 - 0.1**2) + 2 * np.pi * 0.1 * (0.1 + 0.3)
    assert source.total_area == pytest.approx(area)
    species = Species(ndim=2, nvel=3, mass=PROTON_MASS)
    created = species.inject(source, 1.0)
    assert created == int(np.floor(area * 1.0e4))
    assert np.std(species.velocities[2]) == pytest.approx(species.v_th, rel=0.1)
    source.cylindrical = False
    assert source.total_length == pytest.approx(0.6)
    sampled = SurfaceSource(disc, current_density=1.0, sampling=ImportanceSampling())
    sampled.cylindrical = True
    with pytest.raises(NotImplementedError):
        sampled.sample_weighted(4, 1.0)


CONE = [(0.0, -R), (L, 0.0), (0.0, R)]
CONE_AREA = np.pi * R * np.hypot(R, L) + np.pi * R**2


def _revolved(vertices, **options) -> SurfaceSource:
    source = SurfaceSource(Polygon(vertices=vertices), 1.0, **options)
    source.cylindrical = True
    return source


@pytest.mark.parametrize("step", [1, -1], ids=["forwards", "backwards"])
@pytest.mark.parametrize(
    ("mirrored", "half", "area", "ends"),
    [
        (CYLINDER, [(0, 0), (L, 0), (L, R), (0, R)], CYLINDER_AREA, 2),
        (CONE, [(0, 0), (L, 0), (0, R)], CONE_AREA, 1),
    ],
    ids=["cylinder", "cone"],
)
def test_the_ends_of_a_mirrored_polygon_emit(mirrored, half, area, ends, step) -> None:
    source = _revolved(mirrored[::step], offset=0.0, rng=3)
    assert source.total_area == pytest.approx(area, rel=1e-12)
    assert source.particle_rate(constants.e) == pytest.approx(
        area / constants.e, rel=1e-12
    )
    assert _revolved(half[::step]).total_area == pytest.approx(area, rel=1e-12)
    num = 40_000
    (x, r), velocities = source.sample(num, 1.0)
    assert np.all((r >= 0.0) & (r <= R))
    # the side of the cone reaches x = 0 in one point only
    on_end = (x == 0.0) | ((x == L) & (ends == 2))
    share = ends * np.pi * R**2 / area
    assert abs(on_end.mean() - share) < 4.0 * np.sqrt(share * (1.0 - share) / num)
    # uniform over the disc: r^2 is uniform between 0 and R^2
    r2 = r[on_end] ** 2
    error = R**2 / np.sqrt(12.0 * r2.size)
    assert abs(r2.mean() - 0.5 * R**2) < 4.0 * error
    assert np.all(velocities[0, x == 0.0] < 0.0)


def test_cylindrical_can_be_turned_off_again() -> None:
    source = SurfaceSource(Polygon(vertices=CYLINDER), 1.0, offset=0.0, rng=1)
    length = source.total_length
    source.cylindrical = True
    assert source.total_length == length == pytest.approx(2 * L + 4 * R)
    # the segments stay whole
    starts, ends, _ = source.segments
    assert np.hypot(*(ends - starts).T).sum() == pytest.approx(length)
    source.cylindrical = False
    assert source.particle_rate(constants.e) == pytest.approx(length / constants.e)
    (_, y), _ = source.sample(4000, 1.0)
    assert abs((y < 0.0).mean() - 0.5) < 4.0 * 0.5 / np.sqrt(4000)


def test_an_edge_is_cut_where_it_crosses_the_axis() -> None:
    # the end x = 0 from r = -R/2 to R, and the lower side from (0, -R/2) to (L, 0)
    source = _revolved([(0.0, -R / 2), (L, 0.0), (L, R), (0.0, R)], offset=0.0, rng=2)
    assert source.total_area == pytest.approx(CYLINDER_AREA, rel=1e-12)


@pytest.mark.parametrize("step", [1, -1], ids=["upwards", "downwards"])
def test_a_slanted_edge_is_cut_at_the_axis(step: int) -> None:
    # the edge from (0, -R/2) to (0.3, R) crosses the axis at x = 0.1
    triangle = Polygon(vertices=[(0.0, -R / 2), (0.3, R), (0.0, R)][::step])
    options = {"select": lambda m, n: n[0] > 0.0, "offset": 0.0, "rng": 2}
    source = SurfaceSource(triangle, 1.0, **options)
    source.cylindrical = True
    assert source.total_area == pytest.approx(np.pi * R * np.hypot(0.2, R), rel=1e-12)
    (x, r), _ = source.sample(4000, 1.0)
    np.testing.assert_allclose(x, 0.1 + 0.2 * r / R, atol=1e-14)
    assert r.min() < 0.05 * R and r.max() > 0.95 * R
    # the nearest point of the whole edge would be below the axis
    products = SurfaceConversionSource(triangle, "ions", 1.0, **options)
    products.cylindrical = True
    points, _ = products.nearest_surface(np.array([[0.0], [0.0]]))
    np.testing.assert_allclose(points, [[0.1, 0.0]], atol=1e-15)


def test_an_inverted_mirrored_polygon_emits_inwards() -> None:
    hollow = Polygon(vertices=CYLINDER, inverted=True)
    source = SurfaceSource(hollow, 1.0, offset=0.0, rng=2)
    source.cylindrical = True
    assert source.total_area == pytest.approx(CYLINDER_AREA, rel=1e-12)
    (x, _), velocities = source.sample(4000, 1.0)
    assert np.all(velocities[0, x == 0.0] > 0.0)


@pytest.mark.parametrize("top", [0.0, 1e-17, -1e-17, -0.1])
def test_a_surface_without_a_part_above_the_axis_is_refused(top: float) -> None:
    below = Polygon(vertices=[(0.0, -R), (L, -R), (L, top), (0.0, top)])
    source = SurfaceSource(below, 1.0, rng=1)
    rate = source.particle_rate(constants.e)
    with pytest.raises(ValueError, match="above the axis"):
        source.cylindrical = True
    # as it was before
    assert not source.cylindrical and source.particle_rate(constants.e) == rate
    expected, _ = SurfaceSource(below, 1.0, rng=1).sample(100, 1.0)
    np.testing.assert_array_equal(source.sample(100, 1.0)[0], expected)


@pytest.mark.parametrize("tilt", [0.0, 1e-16, 1e-14, 1e-10])
def test_a_nearly_flat_edge_emits_evenly_along_itself(tilt: float) -> None:
    source = _revolved(
        [(0.0, 0.0), (L, 0.0), (L, R + tilt), (0.0, R)],
        select=lambda m, n: n[1] > 0.5,
        offset=0.0,
        rng=5,
    )
    (x, _), _ = source.sample(20_000, 1.0)
    assert x.min() >= 0.0 and x.max() <= L
    assert abs(x.mean() - L / 2) < 4.0 * L / np.sqrt(12.0 * x.size)
    # not a few steps, which a quotient of two rounded differences would give
    assert np.unique(x).size > 0.99 * x.size


def test_an_edge_at_a_radius_of_round_off_is_on_the_axis() -> None:
    # the only edge selected gives no radius to compare with, but it has a length
    below = Polygon(vertices=[(0.0, -R), (L, -R), (L, 1e-17), (0.0, 1e-17)])
    source = SurfaceSource(below, 1.0, select=lambda m, n: n[1] > 0.5)
    with pytest.raises(ValueError, match="above the axis"):
        source.cylindrical = True


def test_a_marker_can_start_on_the_axis() -> None:
    class Zeros:
        random = staticmethod(np.zeros)

    source = _revolved([(L, 0.0), (L, R), (0.0, R), (0.0, 0.0)], offset=0.0)
    source._rng = Zeros()
    np.testing.assert_array_equal(source._draw_points(2)[:2], [[L, L], [0.0, 0.0]])


@pytest.mark.parametrize("conversion", [False, True])
def test_a_marker_put_across_the_axis_is_reflected(conversion: bool) -> None:
    # the wall of a thin hole faces the axis; `offset` is larger than its radius, so
    # the marker lands in the hole on the other side
    tube = Polygon(vertices=[(0.0, 0.01), (L, 0.01), (L, R), (0.0, R)])
    options = {"select": lambda m, n: n[1] < -0.5, "offset": 0.015, "rng": 1}
    species = Species(ndim=2, nvel=3)
    if conversion:
        source = SurfaceConversionSource(tube, "ions", 1.0, **options)
        source.cylindrical = True
        source.add_impacts(np.array([[1.0], [0.011]]), np.array([500.0]))
    else:
        source = SurfaceSource(
            tube, 500.5 * constants.e / (0.02 * np.pi * L), **options
        )
        source.cylindrical = True
    assert species.inject(source, 1.0) == 500
    np.testing.assert_allclose(species.positions[1], 0.005)
    # past the axis they fly outwards
    assert np.all(species.velocities[1] > 0.0)


def test_products_leave_the_end_of_a_mirrored_polygon() -> None:
    source = SurfaceConversionSource(
        Polygon(vertices=CYLINDER), "ions", 1.0, offset=0.0, rng=1
    )
    source.cylindrical = True
    # just inside the end x = L, near the axis and farther out
    impacts = np.array([[L - 1e-3, L - 1e-3], [1e-5, 0.3]])
    points, segment = source.nearest_surface(impacts)
    np.testing.assert_allclose(points, [[L, 1e-5], [L, 0.3]], atol=1e-15)
    np.testing.assert_allclose(source.segments[2][segment], [[1.0, 0.0]] * 2)
    source.add_impacts(impacts, np.array([100.0, 100.0]))
    species = Species(ndim=2, nvel=3)
    assert species.inject(source, 1.0) == 200
    assert np.all(species.velocities[0] > 0.0)
    assert source.emitted_per_segment.shape == (4,)
    assert source.emitted_per_segment[segment[0]] == 200.0


def test_no_product_leaves_from_the_axis_or_below_it() -> None:
    drawn_from_axis = [(0.0, 0.0), (L, 0.0), (L, R), (0.0, R)]
    # the lower side is nearer to the axis than the upper one
    lopsided = [(0.0, -0.1), (L, -0.1), (L, R), (0.0, R)]
    for vertices in (drawn_from_axis, lopsided):
        source = SurfaceConversionSource(Polygon(vertices=vertices), "ions", 1.0)
        source.cylindrical = True
        points, segment = source.nearest_surface(np.array([[1.0], [0.01]]))
        assert points[0, 1] == pytest.approx(R)
        np.testing.assert_allclose(source.segments[2][segment[0]], [0.0, 1.0])


def test_an_emitter_tip_emits_from_its_apex_cap_above_the_axis() -> None:
    from simgeometry import EmitterTip2D

    tip = EmitterTip2D(
        axis=0, position=0.0, base=0.0, apex=150e-6, apex_radius=15e-6, half_angle=20.0
    )
    # the outline's segments, curves as polylines, normals out of the tip
    segments = object_surface_segments(tip)
    apex = max(segments, key=lambda seg: seg[0][0] + seg[1][0])
    assert apex[2][0] > 0.99
    cap = np.cos(np.radians(20.0))
    source = SurfaceSource(
        tip, current_density=1.0, select=lambda m, n: n[0] > cap, offset=0.0, rng=2
    )
    source.cylindrical = True
    # the outline is mirrored below the axis: only the upper half sweeps the cap,
    # the area of revolution of the profile where its normal is within 20 deg
    (loop,) = tip.outlines(max_spacing=1e-8)
    a, b = loop, np.roll(loop, -1, axis=1)
    edge = b - a
    length = np.hypot(*edge)
    on_cap = (edge[1] / length > cap) & (a[1] >= 0.0) & (b[1] >= 0.0)
    area = float(np.sum(np.pi * (a[1] + b[1]) * length * on_cap))
    # up to the ring of the chord the cut passes through
    assert source.total_area == pytest.approx(area, rel=0.05)
    # flatter than the sphere of the apex radius: a larger cap than 2 pi R^2 (1 - cos)
    assert area > 2.0 * np.pi * (15e-6) ** 2 * (1.0 - cap)
    points = source._draw_points(2000)
    assert np.all(points[1] >= 0.0)
    assert np.all(points[0] > 148e-6)


def test_a_sphere_emits_from_its_whole_surface_in_3d() -> None:
    from simgeometry.objects.sphere import Sphere

    centre = np.array([1.0, 2.0, 3.0])
    sphere = Sphere(midpoint=tuple(centre), radius=0.5)
    triangles, normals = object_surface_triangles(sphere)
    outward = np.sum(normals * (triangles.mean(axis=1) - centre), axis=1)
    assert np.all(outward > 0.0)
    source = SurfaceSource(sphere, current_density=2.0, offset=0.01, rng=4)
    assert source.total_area == pytest.approx(4.0 * np.pi * 0.25, rel=0.01)
    assert source.particle_rate(constants.e) == pytest.approx(
        2.0 * source.total_area / constants.e
    )
    assert source.triangles[0].shape[1:] == (3, 3)
    species = Species(ndim=3, nvel=3)
    assert (
        species.inject(source, 20_000.5 / source.particle_rate(constants.e)) == 20_000
    )
    positions, velocities = species.positions, species.velocities
    radial = positions - centre[:, None]
    distance = np.linalg.norm(radial, axis=0)
    np.testing.assert_allclose(distance, 0.51, rtol=2e-3)
    # uniform over the surface: no octant favoured
    assert np.mean(radial[2] > 0.0) == pytest.approx(0.5, abs=0.02)
    unit = radial / distance
    normal = np.sum(velocities * unit, axis=0)
    # along the normals of the facets, which are a little off the radius
    assert np.mean(normal > 0.0) > 0.999
    # flux-weighted normal speeds, Maxwellian tangential ones
    assert np.mean(normal) == pytest.approx(np.sqrt(np.pi / 2) * species.v_th, rel=0.03)
    tangential = velocities - normal * unit
    assert np.mean(np.sum(tangential**2, axis=0)) == pytest.approx(
        2.0 * species.v_th**2, rel=0.03
    )


def test_the_apex_cap_of_a_3d_emitter_tip() -> None:
    from simgeometry import EmitterTip, EmitterTip2D

    cap = np.cos(np.radians(20.0))
    tip = EmitterTip((0.0, 0.0, 0.0), (150e-6, 0.0, 0.0), 15e-6, 20.0)
    domain = ((0.0, -100e-6, -100e-6), (300e-6, 100e-6, 100e-6))
    source = SurfaceSource(
        tip,
        current_density=1.0,
        select=lambda m, n: n[0] > cap,
        domain_bounds=domain,
        offset=0.0,
        rng=1,
    )
    # the area of revolution of the profile where its normal is within 20 deg
    profile = EmitterTip2D(
        axis=0, position=0.0, base=0.0, apex=150e-6, apex_radius=15e-6, half_angle=20.0
    )
    (loop,) = profile.outlines(max_spacing=1e-8)
    a, b = loop, np.roll(loop, -1, axis=1)
    length = np.hypot(*(b - a))
    on_cap = ((b - a)[1] / length > cap) & (a[1] >= 0.0) & (b[1] >= 0.0)
    area = float(np.sum(np.pi * (a[1] + b[1]) * length * on_cap))
    # the cap is meshed again on its own: resolved to a percent
    assert source.total_area == pytest.approx(area, rel=0.01)
    points = source._draw_points(2000)
    assert points.shape == (4, 2000)
    assert np.all(points[0] > 148e-6)
    # around the axis
    assert np.mean(points[1]) == pytest.approx(0.0, abs=0.5e-6)
    assert np.mean(points[2]) == pytest.approx(0.0, abs=0.5e-6)
    # the whole tip within the domain: its base on the domain's face does not emit
    whole = SurfaceSource(tip, current_density=1.0, domain_bounds=domain)
    assert np.all(whole.triangles[0][:, :, 0].max(axis=1) > 1e-9)


def test_the_checks_of_a_3d_surface_source() -> None:
    from simgeometry.objects.sphere import Sphere

    sphere = Sphere(midpoint=(0.0, 0.0, 0.0), radius=1.0)
    source = SurfaceSource(sphere, current_density=1.0)
    with pytest.raises(ValueError, match="3-D species"):
        source.emit(1.0, Species(ndim=2, nvel=3).info)
    with pytest.raises(ValueError, match="revolution"):
        source.cylindrical = True
    source.cylindrical = False
    assert not source.cylindrical
    with pytest.raises(ValueError, match="triangles"):
        _ = source.segments
    with pytest.raises(ValueError, match="2-D surface source"):
        _ = source.total_length
    with pytest.raises(ValueError, match="segments, not triangles"):
        _ = SurfaceSource(PLATE, current_density=1.0).triangles
    with pytest.raises(ValueError, match="No emitting surface triangles"):
        SurfaceSource(sphere, current_density=1.0, select=lambda m, n: False)
    with pytest.raises(ValueError, match="finite box"):
        object_surface_triangles(sphere, bounds=((5.0, 5.0, 5.0), (6.0, 6.0, 6.0)))
    with pytest.raises(NotImplementedError, match="3-D"):
        SurfaceSource(
            sphere, current_density=1.0, sampling=ImportanceSampling()
        ).sample_weighted(4, 1.0)
    with pytest.raises(ValueError, match="2-D object"):
        SurfaceConversionSource(sphere, "ions", 1.0)


def test_surface_source_with_sampling_preserves_the_emission() -> None:
    species = Species(ndim=2, nvel=2)
    bias = PositionBias(points=[0.2, 0.8], values=[0.2, 1.0], axis=1)
    source = SurfaceSource(
        PLATE,
        current_density=1.0,
        rng=5,
        sampling=ImportanceSampling(temperature_ratio=3.0, position_bias=bias),
    )
    assert species.inject(source, 2.0e4 / source.particle_rate(constants.e)) == 20_000
    w, positions = species.weights, species.positions
    assert np.sum(w) == pytest.approx(2.0e4, rel=0.03)
    assert np.count_nonzero(positions[1] > 0.7) > 2 * np.count_nonzero(
        positions[1] < 0.3
    )
    plain = SurfaceSource(PLATE, current_density=1.0, sampling=ImportanceSampling())
    _, _, factors = plain.sample_weighted(10, 1.0)
    np.testing.assert_allclose(factors, 1.0)


def test_products_leave_the_nearest_face_along_its_normal() -> None:
    source = SurfaceConversionSource(
        _plasma_grid(), "ions", 0.5, domain_bounds=DOMAIN, offset=0.0, rng=1
    )
    assert [source.particle_rate(q) for q in (constants.e, 0.0)] == [0.0, 0.0]
    assert not source.shares_flux
    rng = np.random.default_rng(0)
    n = 4000
    impacts = np.vstack([np.full(n, 0.0081), rng.uniform(0.0002, 0.0018, n)])
    source.add_impacts(impacts, np.full(n, 2.0))
    source.add_impacts(np.zeros((2, 0)), np.zeros(0))
    species = Species(ndim=2, nvel=3, mass=PROTON_MASS)
    assert species.inject(source, 1e-10) == 4000
    assert source.absorbed == pytest.approx(8000.0)
    assert source.emitted == pytest.approx(4000.0)
    positions, velocities = species.positions, species.velocities
    np.testing.assert_allclose(positions[0], 0.008)
    assert np.all(velocities[0] < 0.0)
    v_th = species.v_th
    assert np.mean(-velocities[0]) == pytest.approx(np.sqrt(np.pi / 2) * v_th, rel=0.05)
    assert np.std(velocities[2]) == pytest.approx(v_th, rel=0.05)
    assert np.sum(source.emitted_per_segment) == pytest.approx(4000.0)
    assert species.inject(source, 1e-10) == 0  # nothing new hit


def test_fractional_products_carry_over_between_steps() -> None:
    source = SurfaceConversionSource(
        _plasma_grid(), "ions", 0.1, domain_bounds=DOMAIN, rng=2
    )
    species = Species(ndim=2, nvel=2)
    total = 0
    for _ in range(25):
        source.add_impacts(np.array([[0.0081], [0.001]]), np.array([1.0]))
        total += species.inject(source, 1e-10)
    assert total == 2
    with pytest.raises(ValueError):
        SurfaceConversionSource(_plasma_grid(), "ions", -1.0)
    with pytest.raises(ValueError, match="2-D"):
        source.emit(1.0, Species(ndim=1, nvel=1).info)


def test_the_nearest_point_is_on_a_selected_face() -> None:
    channel = SurfaceConversionSource(
        _plasma_grid(),
        "ions",
        1.0,
        domain_bounds=DOMAIN,
        select=lambda midpoint, normal: abs(normal[0]) < 0.5,
    )
    points, _ = channel.nearest_surface(np.array([[0.0081, 0.0105], [0.0035, 0.0039]]))
    np.testing.assert_allclose(points[:, 1], 0.004)
    np.testing.assert_allclose(points[:, 0], [0.0081, 0.0105])


# Directed source


MASS = 132.905 * constants.atomic_mass
T_EV = 0.05
AXIS = np.array([0.0, -1.0, 1.0]) / np.sqrt(2.0)


def _directed(**options) -> DirectedSource:
    return DirectedSource(
        (0.1, 0.2, 0.3), AXIS, rate=1.0e15, temperature_ev=T_EV, **options
    )


@pytest.mark.parametrize("exponent", [0.0, 2.0, 5.0])
def test_cos_theta_follows_the_cosine_power(exponent: float) -> None:
    n = 200_000
    positions, velocities = _directed(exponent=exponent, rng=1).sample(n, MASS)
    positions, velocities = _host(positions), _host(velocities)
    np.testing.assert_allclose(positions, np.repeat([[0.1], [0.2], [0.3]], n, axis=1))
    mu = AXIS @ velocities / np.linalg.norm(velocities, axis=0)
    assert mu.min() >= 0.0
    counts, edges = np.histogram(mu, bins=20, range=(0, 1))
    expected = n * (edges[1:] ** (exponent + 1) - edges[:-1] ** (exponent + 1))
    keep = expected > 50
    chi2 = np.sum((counts - expected)[keep] ** 2 / expected[keep])
    assert chi2 / keep.sum() < 2.0


def test_directed_speeds_are_those_of_an_effusion_flux() -> None:
    v_th = np.sqrt(constants.e * T_EV / MASS)
    speeds = _directed(rng=2).speeds(400_000, MASS)
    assert speeds.mean() == pytest.approx(1.5 * np.sqrt(np.pi / 2) * v_th, rel=3e-3)
    assert np.mean(speeds**2) == pytest.approx(4 * v_th**2, rel=5e-3)


def test_intensity_is_normalised_and_the_table_reproduces_the_power() -> None:
    theta = np.linspace(0, np.pi / 2, 91)
    fine = np.linspace(0, np.pi / 2, 20001)
    for source in (
        _directed(exponent=2.0),
        _directed(angular_table=(theta, np.cos(theta) ** 2)),
    ):
        integrand = source.intensity(np.cos(fine)) * 2 * np.pi * np.sin(fine)
        total = np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(fine))
        assert total == pytest.approx(1.0, rel=1e-4)
    table = _directed(angular_table=(theta, np.cos(theta) ** 2), rng=3)
    power = _directed(exponent=2.0)
    mu = np.linspace(0.05, 1.0, 20)
    np.testing.assert_allclose(
        table.intensity(mu), power.intensity(mu), rtol=2e-3, atol=1e-4
    )
    _, velocities = table.sample(100_000, MASS)
    velocities = _host(velocities)
    cosine = AXIS @ velocities / np.linalg.norm(velocities, axis=0)
    assert cosine.mean() == pytest.approx(3.0 / 4.0, abs=0.003)
    assert power.intensity(np.array([-0.5]))[0] == 0.0


def test_a_disc_spreads_the_positions_uniformly() -> None:
    radius = 0.01
    positions, _ = _directed(radius=radius, rng=4).sample(100_000, MASS)
    offset = _host(positions) - np.array([[0.1], [0.2], [0.3]])
    np.testing.assert_allclose(AXIS @ offset, 0.0, atol=1e-15)
    r = np.linalg.norm(offset, axis=0)
    assert r.max() <= radius
    assert np.mean(r**2) == pytest.approx(radius**2 / 2, rel=0.01)


def test_directed_emit_carries_the_remainder() -> None:
    species = Species(ndim=3, nvel=3, weight=1.0e9, mass=MASS)
    source = _directed(rng=5)
    assert source.centre == (0.1, 0.2, 0.3)
    np.testing.assert_allclose(source.axis, AXIS)
    assert source.temperature_ev == T_EV and source.rate == 1.0e15
    assert source.marker_weight(10) == 1.0e14
    source.flux_fraction = 0.5
    emitted = sum(species.inject(source, 1.0e-7) for _ in range(30))
    # 0.5 * 1e15 /s * 3e-6 s / 1e9 = 1.5 markers
    assert emitted == 1
    with pytest.raises(ValueError, match="3D"):
        source.emit(1.0, Species(ndim=2, nvel=3).info)


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        (((0, 0, 0), (0, 0, 0)), {}),
        (((0, 0, 0), (0, 0, 1)), {"rate": -1.0}),
        (((0, 0, 0), (0, 0, 1)), {"exponent": -1.0}),
        (((0, 0, 0), (0, 0, 1)), {"temperature_ev": 0.0}),
        (((0, 0, 0), (0, 0, 1)), {"radius": -1.0}),
        (((0, 0), (0, 0, 1)), {}),
        (((0, 0, 0), (0, 0, np.inf)), {}),
        (((0, 0, 0), (0, 0, 1)), {"angular_table": ([0.0, 2.0], [1.0, 1.0])}),
        (((0, 0, 0), (0, 0, 1)), {"angular_table": ([0.0], [1.0])}),
        (((0, 0, 0), (0, 0, 1)), {"angular_table": ([0.0, 1.0], [0.0, 0.0])}),
    ],
)
def test_directed_constructor_checks(args, kwargs) -> None:
    options = {"rate": 1.0, "temperature_ev": 1.0, **kwargs}
    with pytest.raises(ValueError):
        DirectedSource(*args, **options)


def _sources() -> dict:
    """One source of every class, by name: a function of its seed."""
    box = BoundingBox([0.0, 0.0], [1.0, 2.0])
    x = np.linspace(0.0, 1.0, 5)
    bias = PositionBias(points=[0.2, 0.8], values=[0.2, 1.0], axis=1)
    sampling = ImportanceSampling(position_bias=bias)
    absorbed = {"weight": 40.5}
    surface = {"obj": _plasma_grid(), "domain_bounds": DOMAIN, "offset": 0.0}

    def converting(seed):
        source = SurfaceConversionSource(
            surface["obj"], "ions", 0.5, domain_bounds=DOMAIN, offset=0.0, rng=seed
        )
        source.add_impacts(np.array([[0.0081] * 5, [0.001] * 5]), np.full(5, 2.3))
        return source

    current = 3.3 * constants.e
    return {
        "flux 1d": (1, lambda s: PlanarFluxInjector1D(0.0, current, rng=s)),
        "flux 2d": (
            2,
            lambda s: PlanarFluxInjector2D(0.0, 0.0, 1.0, current, rng=s),
        ),
        "flux 2d, sampled": (
            2,
            lambda s: PlanarFluxInjector2D(
                0.0, 0.0, 1.0, current, sampling=sampling, rng=s
            ),
        ),
        "flux 3d": (
            3,
            lambda s: PlanarFluxInjector3D(0.0, 0.0, 1.0, 0.0, 1.0, current, rng=s),
        ),
        "volume": (2, lambda s: UniformVolumeSource(box, 3.3, rng=s)),
        "volume, paired": (
            2,
            lambda s: UniformVolumeSource(box, 3.3, rng=s, pair_rng=s + 1),
        ),
        "volume, sampled": (
            2,
            lambda s: UniformVolumeSource(box, 3.3, sampling=sampling, rng=s),
        ),
        "profiled": (
            2,
            lambda s: ProfiledVolumeSource(box, 3.3, x, 1.0 + x, rng=s, pair_rng=s + 1),
        ),
        "charge balance": (
            2,
            lambda s: ChargeBalanceSource(
                0.5, (0.0, 1.0), lambda: -absorbed["weight"] * constants.e, rng=s
            ),
        ),
        "reemission": (
            2,
            lambda s: ReemissionSource(
                0.5, lambda: absorbed["weight"], current, y_range=(0.0, 1.0), rng=s
            ),
        ),
        "surface": (
            2,
            lambda s: SurfaceSource(
                current_density=4000.0 * constants.e, rng=s, **surface
            ),
        ),
        "conversion": (2, converting),
        "directed": (
            3,
            lambda s: DirectedSource(
                (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), rate=3.3, temperature_ev=1.0, rng=s
            ),
        ),
    }


def _values(value):
    """The numbers of an attribute, to compare (None for another object)."""
    if isinstance(value, (list, tuple)):
        return [_values(entry) for entry in value]
    if hasattr(value, "dtype"):
        return _host(value).tolist()
    return value if isinstance(value, (int, float, str)) else None


@pytest.mark.parametrize("name", list(_sources()))
def test_a_source_goes_on_from_its_state(name) -> None:
    """A new source with the state emits what the first one would have emitted."""
    ndim, build = _sources()[name]
    species = MarkerSpecies(
        charge=-constants.e,
        mass=ELECTRON_MASS,
        weight=1.0,
        thermal_velocity=1.0e5,
        ndim=ndim,
        nvel=3,
    )
    source = build(4)
    before = {k: _values(v) for k, v in vars(source).items()}
    emitted = sum(source.emit(1.0, species)[2].size for _ in range(3))
    assert emitted > 0
    generators = [vars(source)[k] for k in vars(source) if k.endswith("_rng")]
    assert {id(g) for g in generators} == {id(g) for g in source.generators}
    # whatever emitting changed is in the state or a generator
    for key, value in before.items():
        if key in source.state() or key.endswith("_rng"):
            continue
        assert value == _values(vars(source)[key]), f"{key} is not in the state"
    state = source.state()
    other = build(9)
    other.set_state(state)
    for mine, theirs in zip(
        other.generators, copy.deepcopy(source.generators), strict=True
    ):
        mine.bit_generator.state = theirs.bit_generator.state
    for _ in range(3):
        for a, b in zip(
            source.emit(1.0, species), other.emit(1.0, species), strict=True
        ):
            assert np.array_equal(_host(a), _host(b))
    states = [{k: _values(v) for k, v in s.state().items()} for s in (source, other)]
    assert states[0] == states[1]


def test_a_state_of_another_source_is_refused() -> None:
    box = BoundingBox([0.0], [1.0])
    volume = UniformVolumeSource(box, 1.0, rng=1)
    with pytest.raises(ValueError, match="does not fit a UniformVolumeSource"):
        volume.set_state(PlanarFluxInjector1D(0.0, 1.0, rng=1).state())
