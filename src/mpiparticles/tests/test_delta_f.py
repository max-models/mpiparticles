"""The control-variate weights and the logarithm of the loaded distribution."""

import os
import textwrap
from dataclasses import replace
from types import SimpleNamespace

import cunumpy as xp
import numpy as np
import pytest
from cunumpy.kernel_testing import (
    emulation_compiler,
    fake_cupy_session,
    run_in_fake_cupy_subprocess,
)
from plasma_params import (
    DensityPerturbation,
    Domain,
    InitialLoading,
    RandomParams,
    Species,
    TemperaturePerturbation,
)

from mpiparticles import (
    CosineProfile,
    ImportanceSampling,
    ParticleStore,
    delta_weights,
    loading_log_f,
    maxwellian_log_f,
    sample_species,
)
from mpiparticles.delta_f import DELTA_WEIGHTS_PROFILE
from mpiparticles.kernels.delta_weights.delta_weights_numpy import (
    delta_weights as numpy_kernel,
)
from mpiparticles.kernels.delta_weights_profile.delta_weights_profile_numpy import (
    delta_weights_profile as numpy_profile_kernel,
)

DENSITY = 1.0e14
LENGTH = 0.02
COUNT = 2**15


@pytest.fixture(autouse=True)
def emulated_kernels():
    """Emulate the CUDA kernels when the suite runs on the fake CuPy."""
    if os.environ.get("CUNUMPY_FAKE_CUPY") != "1":
        yield
        return
    if emulation_compiler() is None:
        pytest.skip("no C++ compiler to emulate the CUDA kernels")
    with fake_cupy_session():
        yield


def host(array):
    return np.asarray(xp.to_numpy(array))


def species(quiet=True, perturbations=(), jitter=0.0, drift=(1e5,), **kwargs):
    return Species(
        "e-",
        number_density=DENSITY,
        temperature="1 eV",
        loading=InitialLoading(
            quiet=quiet, perturbations=perturbations, jitter=jitter, drift=drift
        ),
        **kwargs,
    )


def load(electrons, nvel=1, count=COUNT, seed=1):
    return sample_species(
        electrons,
        Domain(ndim=1, upper_bound=[LENGTH]),
        count=count,
        nvel=nvel,
        rng=RandomParams(seed=seed),
        log_f=True,
    )


def background(electrons, nvel=1, density=1.0, temperature=1.0):
    """The Maxwellian of the species' loading, with factors on density and temperature."""
    return {
        "density": density * electrons.number_density,
        "drift": electrons.loading.drift_of(nvel),
        "thermal_speeds": [
            v * temperature**0.5 for v in electrons.thermal_speeds(nvel)
        ],
    }


def weights_of(markers, f0, dtype=np.float64):
    arrays = (markers.weights, markers.velocities, markers.log_f)
    return host(
        delta_weights(*(xp.asarray(np.asarray(a, dtype=dtype)) for a in arrays), **f0)
    )


@pytest.mark.parametrize("nvel", [1, 3])
@pytest.mark.parametrize("quiet", [True, False])
def test_a_load_equal_to_the_background_has_no_delta_f(nvel, quiet):
    electrons = species(quiet=quiet)
    markers = load(electrons, nvel)
    dw = weights_of(markers, background(electrons, nvel))
    assert np.abs(dw / markers.weights).max() < 1e-13


def test_maxwellian_log_f_is_the_logarithm_of_the_density_in_phase_space():
    speeds, drift = (1.5, 0.5), (0.3, -0.2)
    axes = [
        np.linspace(u - 8 * s, u + 8 * s, 161)
        for u, s in zip(drift, speeds, strict=True)
    ]
    grid = np.stack([a.ravel() for a in np.meshgrid(*axes, indexing="ij")])
    f = np.exp(host(maxwellian_log_f(xp.asarray(grid), 3.0, drift, speeds)))
    cell = np.prod([a[1] - a[0] for a in axes])
    np.testing.assert_allclose(f.sum() * cell, 3.0, rtol=1e-10)
    np.testing.assert_allclose((f * grid).sum(axis=1) * cell / 3.0, drift, rtol=1e-10)
    spread = (f * (grid - np.array(drift)[:, None]) ** 2).sum(axis=1) * cell / 3.0
    np.testing.assert_allclose(spread, np.square(speeds), rtol=1e-10)


def test_the_delta_f_weights_carry_the_perturbation_and_scale_with_it():
    k = 2 * np.pi / LENGTH
    scatter = {}
    for amplitude in (1e-3, 1e-2):
        electrons = species(perturbations=(DensityPerturbation(amplitude),))
        markers = load(electrons, nvel=3)
        dw = weights_of(markers, background(electrons, 3))
        mode = np.sum(dw * np.cos(k * markers.positions[0]))
        expected = 0.5 * amplitude * markers.weights.sum()
        np.testing.assert_allclose(mode, expected, rtol=0.01)
        scatter[amplitude] = dw.std() / markers.weights[0]
        np.testing.assert_allclose(scatter[amplitude], amplitude / 2**0.5, rtol=0.02)


def test_the_estimate_is_unbiased_for_another_background():
    electrons = species(quiet=False)
    f0 = background(electrons, density=1.1, temperature=1.1)
    markers = load(electrons, seed=5)
    dw = weights_of(markers, f0)
    # N - N0 = -0.1 N
    error = dw.std() * COUNT**0.5
    assert abs(dw.sum() + 0.1 * markers.weights.sum()) < 4 * error
    assert error < 0.01 * markers.weights.sum()


def test_importance_sampled_markers_take_f_and_not_the_sampling_density():
    # drawn at four times the temperature: the weights are f / s, log_f is that of f
    velocities, factors = ImportanceSampling(temperature_ratio=4.0).sample_maxwellian(
        np.random.default_rng(2), 20_000, 1, 1.0
    )
    f = {"density": 1.0, "drift": (0.0,), "thermal_speeds": (1.0,)}
    velocities, factors = xp.asarray(velocities), xp.asarray(factors)
    log_f = maxwellian_log_f(velocities, **f)
    dw = host(delta_weights(factors, velocities, log_f, **f))
    assert np.abs(dw).max() < 1e-13 * float(factors.max())
    denser = {**f, "density": 1.25}
    dw = host(delta_weights(factors, velocities, log_f, **denser))
    np.testing.assert_allclose(dw, -0.25 * host(factors), rtol=1e-12)


def test_jitter_smooths_the_profile_that_log_f_takes():
    # the density of jittered markers, binned, against exp(ln f) of the profile
    amplitude, jitter = 0.5, 0.1
    electrons = species(
        quiet=False, perturbations=(DensityPerturbation(amplitude),), jitter=jitter
    )
    markers = load(electrons, count=2**18)
    dw = weights_of(markers, background(electrons))
    k = 2 * np.pi / LENGTH
    cosine = np.cos(k * markers.positions[0])
    total = markers.weights.sum()
    # the amplitude in the markers and the one in ln f are the same smoothed one
    smoothed = amplitude * np.exp(-0.5 * (2 * np.pi * jitter) ** 2)
    np.testing.assert_allclose(
        2 * np.sum(markers.weights * cosine) / total, smoothed, atol=0.01
    )
    np.testing.assert_allclose(2 * np.sum(dw * cosine) / total, smoothed, atol=0.01)
    assert abs(dw.sum()) < 4 * dw.std() * dw.size**0.5


def test_log_f_takes_several_perturbations_and_axes():
    loading = InitialLoading(
        perturbations=(
            DensityPerturbation(0.2, mode=1),
            DensityPerturbation(0.1, mode=3, phase=0.4),
            DensityPerturbation(0.3, mode=2, axis=1),
        )
    )
    x = np.random.default_rng(0).random((2, 50)) * [[2.0], [3.0]] + 1.0
    v = np.zeros((2, 50))
    got = loading_log_f(
        loading, xp.asarray(x), xp.asarray(v), (1.0, 1.0), (3.0, 4.0), 5.0, (1.0, 1.0)
    )
    phase = np.pi * (x[0] - 1.0)
    along_x = 1 + 0.2 * np.cos(phase) + 0.1 * np.cos(3 * phase + 0.4)
    along_y = 1 + 0.3 * np.cos(4 * np.pi * (x[1] - 1.0) / 3.0)
    np.testing.assert_allclose(
        np.exp(host(got)), 5.0 * along_x * along_y / (2 * np.pi), rtol=1e-12
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_the_host_kernel_agrees_with_the_numpy_version(dtype):
    rng = np.random.default_rng(4)
    count = 1001
    args = [rng.uniform(0.5, 2.0, count), rng.normal(size=(3, count))]
    args.append(rng.normal(-3.0, 1.0, count))
    args = [a.astype(dtype) for a in args]
    drift, speeds = (0.1, 0.2, -0.3), (1.0, 1.2, 0.9)
    got = host(delta_weights(*(xp.asarray(a) for a in args), 2.0, drift, speeds))
    expected = np.empty(count, dtype)
    peak = np.log(2.0) - np.log(np.prod(speeds)) - 1.5 * np.log(2 * np.pi)
    numpy_kernel(*args, np.array(drift), 1 / np.array(speeds), peak, expected)
    assert got.dtype == dtype
    # in these tails |dw| reaches many times w: relative to the larger of the two
    scale = np.maximum(np.abs(expected), args[0])
    tolerance = 1e-14 if dtype == np.float64 else 2e-7
    assert np.max(np.abs(got - expected) / scale) < tolerance


@pytest.mark.parametrize("nvel", [1, 3])
def test_the_host_kernel_agrees_with_the_numpy_version_on_a_load(nvel):
    electrons = species(perturbations=(DensityPerturbation(0.1),))
    markers = load(electrons, nvel)
    f0 = background(electrons, nvel)
    expected = np.empty(COUNT)
    speeds = np.array(f0["thermal_speeds"])
    peak = np.log(f0["density"]) - np.sum(np.log(speeds))
    peak -= 0.5 * nvel * np.log(2 * np.pi)
    arrays = (markers.weights, markers.velocities, markers.log_f)
    numpy_kernel(*arrays, np.array(f0["drift"]), 1 / speeds, peak, expected)
    difference = np.abs(weights_of(markers, f0) - expected) / markers.weights
    assert difference.max() < 1e-14


def test_float32_keeps_a_small_perturbation_and_the_far_tail():
    electrons = species(perturbations=(DensityPerturbation(1e-3),))
    markers = load(electrons, nvel=3)
    f0 = background(electrons, 3)
    exact = weights_of(markers, f0)
    single = weights_of(markers, f0, np.float32)
    # the documented round-off of dw / w
    assert np.abs((single - exact) / markers.weights).max() < 1e-5
    # f0 itself underflows in float32 at 15 thermal speeds, its logarithm does not
    tail = np.array([[15.0]], dtype=np.float32)
    f = {"density": 1.0, "drift": (0.0,), "thermal_speeds": (1.0,)}
    log_f = host(maxwellian_log_f(xp.asarray(tail), **f)) + np.log(2.0)
    dw = delta_weights(
        xp.ones(1, dtype=np.float32),
        xp.asarray(tail),
        xp.asarray(log_f.astype(np.float32)),
        **f,
    )
    np.testing.assert_allclose(host(dw), 0.5, rtol=1e-4)


def test_a_marker_without_weight_gets_none_whatever_its_log_f():
    dw = delta_weights(
        xp.asarray([0.0, 0.0, 1.0]),
        xp.zeros((1, 3)),
        xp.asarray([-1e4, np.nan, 0.0]),
        1.0,
        (0.0,),
        (1.0,),
    )
    assert host(dw)[:2].tolist() == [0.0, 0.0]
    np.testing.assert_allclose(host(dw)[2], 1.0 - 1.0 / np.sqrt(2 * np.pi))


def test_out_and_the_strided_columns_of_a_store():
    electrons = species(perturbations=(DensityPerturbation(0.1),))
    markers = load(electrons, nvel=3, count=100)
    store = ParticleStore(1, 3, capacity=300, extra=("log_f",))
    store.add(
        *(
            xp.asarray(a)
            for a in (markers.positions, markers.velocities, markers.weights)
        ),
        extra={"log_f": xp.asarray(markers.log_f)},
    )
    n = store.length
    out = xp.empty(n)
    result = delta_weights(
        store.weights[:n],
        store.velocities[:, :n],
        store.extra("log_f")[:n],
        **background(electrons, 3),
        out=out,
    )
    assert result is out
    np.testing.assert_array_equal(
        host(out), weights_of(markers, background(electrons, 3))
    )
    # the full weights stay
    np.testing.assert_array_equal(host(store.active_weights()), markers.weights)


def test_empty_loads_and_stores():
    markers = load(species(), count=0)
    assert markers.log_f.shape == (0,)
    assert weights_of(markers, background(species())).shape == (0,)


def test_a_load_split_over_ranks_has_the_same_log_f():
    electrons = species(perturbations=(DensityPerturbation(0.1),))
    whole = load(electrons, count=101)
    for rank in range(3):
        part = sample_species(
            electrons,
            Domain(ndim=1, upper_bound=[LENGTH]),
            count=101,
            nvel=1,
            rng=RandomParams(seed=1),
            share=(rank, 3),
            log_f=True,
        )
        np.testing.assert_array_equal(part.log_f, whole.log_f[rank::3])


def test_log_f_is_only_there_when_asked_for():
    markers = sample_species(
        species(), Domain(ndim=1, upper_bound=[LENGTH]), count=10, nvel=1
    )
    assert markers.log_f is None


def test_bad_backgrounds_are_refused():
    v = xp.zeros((2, 3))
    good = {"density": 1.0, "drift": (0.0, 0.0), "thermal_speeds": (1.0, 1.0)}
    for change, message in (
        ({"density": 0.0}, "density"),
        ({"density": float("nan")}, "density"),
        ({"thermal_speeds": (1.0, 0.0)}, "thermal_speeds must be > 0"),
        ({"thermal_speeds": (1.0,)}, "thermal_speeds needs one value"),
        ({"drift": (0.0,)}, "drift needs one value"),
        ({"drift": (0.0, float("inf"))}, "drift must be finite"),
    ):
        with pytest.raises(ValueError, match=message):
            maxwellian_log_f(v, **{**good, **change})
    with pytest.raises(ValueError, match="velocities must be"):
        maxwellian_log_f(xp.zeros(3), **good)


def test_arrays_that_do_not_fit_are_refused():
    w, v, f = xp.ones(3), xp.zeros((1, 3)), xp.zeros(3)
    f0 = {"density": 1.0, "drift": (0.0,), "thermal_speeds": (1.0,)}
    with pytest.raises(ValueError, match="needs weights"):
        delta_weights(w, v, xp.zeros(2), **f0)
    with pytest.raises(ValueError, match="one floating point dtype"):
        delta_weights(w, v, f.astype(np.float32), **f0)
    with pytest.raises(ValueError, match="out must be"):
        delta_weights(w, v, f, **f0, out=xp.zeros(4))


def test_a_loading_that_is_no_maxwellian_is_refused():
    # a stand-in: plasma-params 0.2.0 has the Maxwellian only
    loading = SimpleNamespace(distribution=SimpleNamespace(kind="kappa"))
    with pytest.raises(NotImplementedError, match="kappa"):
        loading_log_f(
            loading, xp.zeros((1, 2)), xp.zeros((1, 2)), (0.0,), (1.0,), 1.0, (1.0,)
        )


@pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")
def test_the_weights_on_the_device_are_those_of_the_host():
    # the store's column, ln f of the load and the kernel, all on CuPy arrays
    code = textwrap.dedent(
        """
        import numpy as np
        from cunumpy.kernel_testing import fake_cupy_session

        import cupy  # the fake CuPy, installed by importing cunumpy
        from plasma_params import DensityPerturbation, InitialLoading

        from mpiparticles import ParticleStore, delta_weights, loading_log_f

        rng = np.random.default_rng(3)
        n = 60
        x, v, w = rng.random((1, n)), rng.normal(size=(2, n)), rng.uniform(1, 2, n)
        loading = InitialLoading(perturbations=(DensityPerturbation(0.3),), jitter=0.02)
        box = ((0.0,), (1.0,), 2.0, (1.0, 1.0))
        f0 = dict(density=2.0, drift=(0.0, 0.1), thermal_speeds=(1.0, 0.9))
        host = delta_weights(w, v, loading_log_f(loading, x, v, *box), **f0)
        with fake_cupy_session():
            gpu = [cupy.array(a) for a in (x, v, w)]
            log_f = loading_log_f(loading, gpu[0], gpu[1], *box)
            assert isinstance(log_f, cupy.ndarray)
            store = ParticleStore(1, 2, extra=("log_f",))
            store.add(*gpu, extra={"log_f": log_f})
            store.sort_by_key(cupy.array(np.arange(n)[::-1].copy()))
            dw = delta_weights(
                store.weights[:n], store.velocities[:, :n], store.extra("log_f")[:n], **f0
            )
            assert isinstance(dw, cupy.ndarray)
            np.testing.assert_allclose(cupy.asnumpy(dw)[::-1], host, rtol=0, atol=1e-13)
        """
    )
    run_in_fake_cupy_subprocess(code, timeout=600)


# --- a background with profiles of the density and the temperature ---------------------------

BOX = Domain(ndim=2, lower_bound=[0.01, -0.02], upper_bound=[0.03, 0.01])
PROFILES = InitialLoading(
    drift=(1e5, 0.0, -2e5),
    temperatures=("1 eV", "2 eV", "0.5 eV"),
    quiet=True,
    perturbations=(
        DensityPerturbation(0.3),
        DensityPerturbation(-0.2, mode=2, phase=0.4),
        DensityPerturbation(0.5, axis=1),
    ),
    temperature_perturbations=(
        TemperaturePerturbation(0.7, phase=0.3),
        TemperaturePerturbation(0.1, mode=3),
        TemperaturePerturbation(-0.4, mode=2, axis=1),
    ),
)


def profiled(loading=PROFILES, count=COUNT, domain=BOX, nvel=3, seed=1):
    """The markers of a load with profiles, its background and their profile."""
    electrons = Species(
        "e-", number_density=DENSITY, temperature="1 eV", loading=loading
    )
    markers = sample_species(
        electrons, domain, count=count, nvel=nvel, rng=RandomParams(seed), log_f=True
    )
    box = (domain.lower_bound, domain.upper_bound)
    f0 = background(electrons, nvel)
    return markers, f0, CosineProfile.of_loading(loading, *box)


def profile_weights(markers, f0, profile, positions=None, dtype=np.float64):
    positions = markers.positions if positions is None else positions
    arrays = (markers.weights, markers.velocities, markers.log_f, positions)
    w, v, log_f, x = (xp.asarray(np.asarray(a, dtype=dtype)) for a in arrays)
    return host(delta_weights(w, v, log_f, **f0, positions=x, profile=profile))


def reference_factors(x):
    """The profiles of `PROFILES` written out, at positions ``(2, n)``."""
    u, v = 2 * np.pi * (x[0] - 0.01) / 0.02, 2 * np.pi * (x[1] + 0.02) / 0.03
    density = 1 + 0.3 * np.cos(u) - 0.2 * np.cos(2 * u + 0.4)
    density *= 1 + 0.5 * np.cos(v)
    temperature = 1 + 0.7 * np.cos(u + 0.3) + 0.1 * np.cos(3 * u)
    return density, temperature * (1 - 0.4 * np.cos(2 * v))


@pytest.mark.parametrize("quiet", [True, False])
@pytest.mark.parametrize("jitter", [0.0, 0.02])
def test_a_load_equal_to_the_profiled_background_has_no_delta_f(quiet, jitter):
    loading = replace(PROFILES, quiet=quiet, jitter=jitter)
    markers, f0, profile = profiled(loading)
    dw = profile_weights(markers, f0, profile)
    assert np.abs(dw / markers.weights).max() < 1e-12
    # the profile matters: the homogeneous background is another one
    assert np.abs(weights_of(markers, f0) / markers.weights).max() > 0.5


def test_log_f_of_profiles_is_the_formula():
    rng = np.random.default_rng(6)
    # also outside the box, where the cosines go on
    x = rng.uniform(-1, 2, (2, 200)) * [[0.02], [0.03]] + [[0.01], [-0.02]]
    speeds, drift = np.array([2.0, 1.0, 0.5]), np.array(PROFILES.drift)
    v = rng.normal(size=(3, 200)) * speeds[:, None] + drift[:, None]
    box = (BOX.lower_bound, BOX.upper_bound)
    got = loading_log_f(PROFILES, xp.asarray(x), xp.asarray(v), *box, 3.0, speeds)
    density, temperature = reference_factors(x)
    f = 3.0 * density
    for i in range(3):
        variance = temperature * speeds[i] ** 2
        f *= np.exp(-((v[i] - drift[i]) ** 2) / (2 * variance))
        f /= np.sqrt(2 * np.pi * variance)
    np.testing.assert_allclose(host(got), np.log(f), rtol=0, atol=1e-11)


def test_the_markers_have_the_temperature_of_their_position():
    # unequal temperatures per component, in bins along x and along y
    loading = replace(PROFILES, perturbations=(), quiet=False, jitter=0.05)
    markers, f0, _ = profiled(loading, count=2**18)
    normalized = markers.velocities - np.array(f0["drift"])[:, None]
    normalized /= np.array(f0["thermal_speeds"])[:, None]
    _, temperature = reference_factors(markers.positions)
    for axis, (lo, hi) in enumerate(((0.01, 0.03), (-0.02, 0.01))):
        bins = np.floor(8 * (markers.positions[axis] - lo) / (hi - lo)).astype(int)
        number = np.bincount(bins, minlength=8)
        expected = np.bincount(bins, temperature, minlength=8) / number
        for component in range(3):
            measured = np.bincount(bins, normalized[component] ** 2, 8) / number
            np.testing.assert_allclose(measured, expected, rtol=0.05)


def test_shifted_markers_carry_the_difference_of_the_profiles():
    # markers moved along x carry f(x - s): dw per bin is the integral of f - f0
    shift, nbins, seeds = 0.004, 10, 8
    lo, length = 0.01, 0.02
    sums = np.zeros((seeds, nbins))
    # f0 stays below twice the temperature of the markers that come to a place: hotter than
    # that, the variance of f0/f is infinite
    gentle = (TemperaturePerturbation(0.25), TemperaturePerturbation(-0.4, axis=1))
    loading = replace(PROFILES, quiet=False, temperature_perturbations=gentle)
    for seed in range(seeds):
        markers, f0, profile = profiled(loading, seed=seed)
        x = markers.positions.copy()
        x[0] = lo + np.mod(x[0] + shift - lo, length)
        dw = profile_weights(markers, f0, profile, x)
        bins = np.floor(nbins * (x[0] - lo) / length).astype(int)
        sums[seed] = np.bincount(bins, dw, nbins) / markers.weights.sum()
    fine = lo + (np.arange(1000) + 0.5) * length / 1000

    def along_x(x):
        u = 2 * np.pi * (x - lo) / length
        return 1 + 0.3 * np.cos(u) - 0.2 * np.cos(2 * u + 0.4)

    expected = (along_x(fine - shift) - along_x(fine)).reshape(nbins, -1).mean(
        1
    ) / nbins
    error = sums.std(axis=0, ddof=1) / seeds**0.5
    assert np.all(np.abs(sums.mean(axis=0) - expected) < 5 * error)
    assert np.abs(expected).max() > 20 * error.max()


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_the_profiled_host_kernel_agrees_with_the_numpy_version(dtype):
    """The compiled kernel itself: a call falls back to NumPy without a word."""
    markers, f0, profile = profiled(count=1001)
    x = markers.positions + 0.013  # some of them outside the box
    speeds = np.array(f0["thermal_speeds"])
    peak = np.log(f0["density"]) - np.sum(np.log(speeds)) - 1.5 * np.log(2 * np.pi)
    arrays = (markers.weights, x, markers.velocities, markers.log_f)
    arrays = [np.asarray(a, dtype=dtype) for a in arrays]
    expected = np.empty(1001, dtype)
    numpy_profile_kernel(
        *arrays, np.array(f0["drift"]), 1 / speeds, peak, *profile.tables(), expected
    )
    got = np.empty(1001, dtype)
    DELTA_WEIGHTS_PROFILE.host_kernel.kernel.get("pyccel")(
        *arrays, np.array(f0["drift"]), 1 / speeds, peak, *profile.tables(), got
    )
    scale = np.maximum(np.abs(expected), arrays[0])
    tolerance = 1e-12 if dtype == np.float64 else 1e-6
    called = profile_weights(markers, f0, profile, x, dtype)
    assert called.dtype == dtype
    for values in (got, called):
        assert np.max(np.abs(values - expected) / scale) < tolerance
    assert np.abs(got / markers.weights).max() > 0.5


def test_an_empty_profile_is_the_homogeneous_background():
    markers, f0, _ = profiled(count=500)
    empty = CosineProfile(BOX.lower_bound, BOX.upper_bound)
    np.testing.assert_allclose(
        profile_weights(markers, f0, empty), weights_of(markers, f0), rtol=1e-12
    )


def test_float32_markers_with_a_profile():
    markers, f0, profile = profiled()
    single = profile_weights(markers, f0, profile, dtype=np.float32)
    # the documented round-off of dw / w
    assert np.abs(single / markers.weights).max() < 1e-5


def test_dead_and_missing_markers_with_a_profile():
    markers, f0, profile = profiled(count=20)
    weights = markers.weights.copy()
    weights[::3] = 0.0
    dead = replace(markers, weights=weights, log_f=np.where(weights == 0, np.nan, 0.0))
    dw = profile_weights(dead, f0, profile)
    assert np.all(dw[::3] == 0.0) and np.all(np.isfinite(dw)) and np.any(dw != 0.0)
    none, f0, profile = profiled(count=0)
    assert none.log_f.shape == (0,)
    assert profile_weights(none, f0, profile).shape == (0,)


def test_bad_profiles_are_refused():
    box = ((0.0, 0.0), (1.0, 2.0))
    half = TemperaturePerturbation(0.5)
    with pytest.raises(ValueError, match="temperature cosines along axis 0 add up"):
        CosineProfile(*box, temperature=(half, half))
    with pytest.raises(ValueError, match="density cosines along axis 1 add up"):
        CosineProfile(*box, density=(DensityPerturbation(0.6, axis=1),) * 2)
    with pytest.raises(ValueError, match="along axis 2, the box has 2"):
        CosineProfile(*box, temperature=(TemperaturePerturbation(0.1, axis=2),))
    with pytest.raises(ValueError, match="needs a non-zero length"):
        CosineProfile((0.0,), (0.0,), temperature=(half,))
    with pytest.raises(ValueError, match="as many values"):
        CosineProfile((0.0,), (1.0, 1.0))
    # on two axes the factors multiply: both may be large
    CosineProfile(*box, temperature=(half, TemperaturePerturbation(0.9, axis=1)))


def test_a_profile_needs_the_positions_of_the_markers():
    profile = CosineProfile((0.0,), (1.0,), temperature=(TemperaturePerturbation(0.5),))
    w, v, f = xp.ones(3), xp.zeros((1, 3)), xp.zeros(3)
    f0 = {"density": 1.0, "drift": (0.0,), "thermal_speeds": (1.0,)}
    for positions, message in (
        (None, "needs the positions"),
        (xp.zeros((1, 2)), "needs the positions of the 3 markers"),
        (xp.zeros((1, 3), dtype=np.float32), "in float64"),
        (xp.zeros((2, 3)), "box has 1 axes"),
        (xp.zeros(3), "box has 1 axes"),
    ):
        with pytest.raises(ValueError, match=message):
            delta_weights(w, v, f, **f0, positions=positions, profile=profile)
    with pytest.raises(ValueError, match="needs the positions"):
        maxwellian_log_f(v, **f0, profile=profile)
    with pytest.raises(ValueError, match="needs the positions"):
        maxwellian_log_f(v, **f0, positions=xp.zeros((1, 2)), profile=profile)


@pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")
def test_the_profiled_weights_on_the_device_are_those_of_the_host():
    code = textwrap.dedent(
        """
        import numpy as np
        from cunumpy.kernel_testing import fake_cupy_session

        import cupy  # the fake CuPy, installed by importing cunumpy
        from plasma_params import (
            DensityPerturbation, InitialLoading, TemperaturePerturbation
        )

        from mpiparticles import CosineProfile, delta_weights, loading_log_f

        rng = np.random.default_rng(3)
        n = 60
        x, v, w = rng.random((2, n)), rng.normal(size=(2, n)), rng.uniform(1, 2, n)
        loading = InitialLoading(
            perturbations=(DensityPerturbation(0.3), DensityPerturbation(0.2, axis=1)),
            temperature_perturbations=(TemperaturePerturbation(0.6, mode=2),),
        )
        box = ((0.0, 0.0), (1.0, 1.0))
        f0 = dict(density=2.0, drift=(0.0, 0.1), thermal_speeds=(1.0, 0.9))
        moved = x + 0.1
        profile = CosineProfile.of_loading(loading, *box)
        log_f = loading_log_f(loading, x, v, *box, 2.0, (1.0, 0.9))
        host = delta_weights(w, v, log_f, **f0, positions=moved, profile=profile)
        assert np.abs(host).max() > 0.1
        with fake_cupy_session():
            gpu = [cupy.array(a) for a in (x, v, w, moved)]
            log_f = loading_log_f(loading, gpu[0], gpu[1], *box, 2.0, (1.0, 0.9))
            assert isinstance(log_f, cupy.ndarray)
            dw = delta_weights(
                gpu[2], gpu[1], log_f, **f0, positions=gpu[3], profile=profile
            )
            assert isinstance(dw, cupy.ndarray)
            np.testing.assert_allclose(cupy.asnumpy(dw), host, rtol=0, atol=1e-12)
        """
    )
    run_in_fake_cupy_subprocess(code, timeout=600)
