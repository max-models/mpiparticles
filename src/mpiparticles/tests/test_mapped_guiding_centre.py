"""Guiding centres with B*_par in the logical coordinates of a map: kernels and orbits.

The orbits are in a circular tokamak field given by its flux ``psi = k r^2 / 2`` and
``F = R B_phi``, so that ``B = curl(psi / R e_phi) + F / R e_phi`` is exactly free of
divergence and the canonical toroidal momentum ``q psi + m v_par F / B`` is a constant of the
equations.
"""

import textwrap

import numpy as np
import pytest
from cunumpy.kernel_testing import (
    emulate_cuda_kernel,
    emulation_compiler,
    run_in_fake_cupy_subprocess,
)

import mpiparticles as mp
from mpiparticles.guiding_centre import MIN_PARALLEL_FIELD
from mpiparticles.kernels.catalog import KERNELS

N = 129
KERNEL = KERNELS["gc_mapped_rates"]
EMULATOR = pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")

# --- the kernel in every backend --------------------------------------------- #


def _case(ndim, dtype=np.float64, seed=0):
    rng = np.random.default_rng(seed)
    e, g, c = (rng.normal(size=(3, N)) for _ in range(3))
    b = rng.normal(size=(3, N))
    b *= rng.uniform(1.0, 2.0, N) / np.linalg.norm(b, axis=0)
    arrays = [e, b, g, 0.2 * c, rng.normal(size=(ndim, 3, N))]
    arrays += [rng.normal(size=N), rng.uniform(0.0, 1.0, N)]
    outputs = [np.empty((ndim, N)), np.empty(N), np.empty(N)]
    arrays, outputs = ([a.astype(dtype) for a in part] for part in (arrays, outputs))
    return [*arrays, -1.3, 0.7], outputs


def _by_hand(e, b, g, c, inverse, v_par, mu, charge, mass):
    """The equations as printed, in double, with NumPy's cross product."""
    e, b, g, c, inverse = (np.asarray(a, dtype=float) for a in (e, b, g, c, inverse))
    v_par, mu = v_par.astype(float), mu.astype(float)
    size = np.linalg.norm(b, axis=0)
    unit = b / size
    star = b + mass * v_par / charge * c
    parallel = np.sum(unit * star, axis=0)
    velocity = (
        v_par * star
        + np.cross(e, unit, axis=0)
        + mu / charge * np.cross(unit, g, axis=0)
    ) / parallel
    accel = -np.sum(star * (mu * g - charge * e), axis=0) / (mass * parallel)
    return np.einsum("ijn,jn->in", inverse, velocity), accel, parallel / size


@pytest.mark.parametrize("dtype, tol", [(np.float64, 1e-12), (np.float32, 3e-5)])
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("implementation", ["numpy", "cpp", "cuda"])
def test_every_version_has_the_printed_equations(implementation, ndim, dtype, tol):
    args, outputs = _case(ndim, dtype)
    if implementation == "cuda":
        if emulation_compiler() is None:
            pytest.skip("no C++ compiler")
        instance = KERNEL.cuda_kernel.kernel_for(*args, *outputs)
        assert ("float" if dtype == np.float32 else "double") in instance.expression
        emulate_cuda_kernel(instance, *args, *outputs, n_threads=N)
    else:
        host = KERNEL.host_kernel.kernel
        if not host.available(implementation):
            pytest.skip(
                f"no {implementation} version: {host.errors.get(implementation)}"
            )
        host.get(implementation)(*args, *outputs)
    for got, expected in zip(outputs, _by_hand(*args), strict=True):
        assert got.dtype == dtype
        # the rates are divided by the ratio, which is not small in this case
        scale = np.abs(expected).max()
        np.testing.assert_allclose(got / scale, expected / scale, rtol=0, atol=tol)


@EMULATOR
def test_the_host_runs_the_cpp_version():
    assert KERNEL.host_kernel.kernel.selected() == "cpp"


# --- a circular tokamak ------------------------------------------------------ #

R0, B0, SAFETY = 3.0, 1.0, 1.4
K, F = B0 / SAFETY, B0 * R0
MINOR = 1.0


def _tokamak(points, e_radial=0.0):
    """The fields at ``(r, theta, phi)`` in the local frame ``(R, phi, Z)``, any dtype."""
    r, theta = np.asarray(points[0], dtype=float), np.asarray(points[1], dtype=float)
    cosine, sine = np.cos(theta), np.sin(theta)
    x, z = r * cosine, r * sine
    big_r, zero = R0 + x, np.zeros_like(r)
    size = np.sqrt(K**2 * r**2 + F**2)  # R |B|
    b = np.stack([-K * z, np.full_like(r, F), K * x]) / big_r
    grad = np.stack(
        [K**2 * x / (size * big_r) - size / big_r**2, zero, K**2 * z / (size * big_r)]
    )
    curl = np.stack(
        [
            F * K**2 * z / size**3,
            -2.0 * K / size + K**3 * r**2 / size**3,
            -F * K**2 * x / size**3 + F / (size * big_r),
        ]
    )
    e = e_radial * r * np.stack([cosine, zero, sine])  # of the potential -E r^2 / 2
    inverse = np.array(
        [
            [cosine, zero, sine],
            [-sine / r, zero, cosine / r],
            [zero, 1.0 / big_r, zero],
        ]
    )
    return e, b, grad, curl, inverse


def _markers(speed, pitch, r=0.5, theta=0.0):
    """Markers at ``(r, theta)`` with ``v_par / v = pitch``."""
    pitch = np.atleast_1d(np.asarray(pitch, dtype=float))
    x = np.tile([[r], [theta], [0.0]], pitch.size)
    b = _tokamak(x)[1]
    unit = b / np.linalg.norm(b, axis=0)
    across = np.cross(unit, [[0.0], [0.0], [1.0]], axis=0)
    across /= np.linalg.norm(across, axis=0)
    return x, speed * (pitch * unit + np.sqrt(1.0 - pitch**2) * across)


def _constants(x, v, e_radial=0.0):
    """The energy and the canonical toroidal momentum, ``q = m = 1``."""
    b = _tokamak(x)[1]
    size = np.linalg.norm(b, axis=0)
    v_par = np.sum(v * b, axis=0) / size
    r = np.asarray(x[0], dtype=float)
    energy = 0.5 * np.sum(np.asarray(v, float) ** 2, axis=0) - 0.5 * e_radial * r**2
    return energy, 0.5 * K * r**2 + v_par * F / size


def _bounce_time(speed, r=0.5):
    """The bounce time of a deeply trapped marker."""
    return 2.0 * np.pi * SAFETY * R0 / (speed * np.sqrt(0.5 * r / R0))


SPEED = 0.01  # a Larmor radius of 0.01 minor radii
PITCH = [0.2, 0.45, 0.9, -0.9]  # trapped, trapped, passing both ways


def _errors(steps, bounces=100, pitch=PITCH, iterations=1):
    """The errors of energy and momentum after each step, relative to ``m v^2/2``, ``m v R0``."""
    x, v = _markers(SPEED, pitch)
    start = _constants(x, v)
    dt = _bounce_time(SPEED) / steps
    errors = np.empty((bounces * steps, 2, len(pitch)))
    turned = np.zeros(len(pitch), dtype=int)
    before = np.sign(pitch)
    for i in range(errors.shape[0]):
        mp.mapped_guiding_centre_step(x, v, _tokamak, dt, 1.0, 1.0, iterations)
        now = _constants(x, v)
        errors[i, 0] = now[0] / start[0] - 1.0
        errors[i, 1] = (now[1] - start[1]) / (SPEED * R0)
        sign = np.sign(np.sum(v * _tokamak(x)[1], axis=0))
        turned += sign != before
        before = sign
    # two turning points per bounce of a trapped marker, none of a passing one
    trapped = np.abs(pitch) < 0.5
    assert np.all(turned[trapped] > 1.2 * bounces) and np.all(turned[~trapped] == 0)
    return np.abs(errors)


def _ends(errors):
    """The largest errors in the first and in the last tenth of the run."""
    tenth = errors.shape[0] // 10
    return errors[:tenth].max(axis=0), errors[-tenth:].max(axis=0)


def test_energy_and_toroidal_momentum_stay_bounded_and_fall_with_the_step():
    """100 bounces, or 310 transits of the passing markers, at two steps."""
    coarse, fine = _errors(50), _errors(100)
    for errors in (coarse, fine):
        first, last = _ends(errors)
        assert np.all(last[0] < 1.02 * first[0])  # the energy of every orbit
        assert np.all(last[1, :2] < 1.02 * first[1, :2])  # the momentum of the trapped
    assert fine[:, 0].max() < 0.007 and fine[:, 1].max() < 0.011
    order = np.log2(coarse.max(axis=0) / fine.max(axis=0))
    np.testing.assert_allclose(order[0], 1.0, atol=0.1)
    np.testing.assert_allclose(order[1, :2], 1.0, atol=0.1)
    # the momentum of the passing ones drifts with dt^3, on top of the first order
    assert np.all(order[1, 2:] > 2.0)


def test_a_second_iteration_stops_the_drift_of_the_momentum():
    passing = PITCH[2:]
    once, twice = (_errors(50, 100, passing, n)[:, 1] for n in (1, 2))
    (first, last), (_, drifted) = _ends(twice), _ends(once)
    assert np.all(last < 1.3 * first)
    assert np.all(drifted > 2.5 * last)  # 2.9 and 4.1


def test_a_radial_electric_field_keeps_the_constants():
    """The potential is part of the energy; first order in the step."""
    e_radial, speed = 2e-5, SPEED
    worst = []
    for steps in (100, 200):
        x, v = _markers(speed, PITCH)
        start = _constants(x, v, e_radial)
        errors = []
        for _ in range(3 * steps):
            mp.mapped_guiding_centre_step(
                x,
                v,
                lambda points: _tokamak(points, e_radial),
                _bounce_time(speed) / steps,
                1.0,
                1.0,
            )
            now = _constants(x, v, e_radial)
            errors.append(np.abs(now[0] - start[0]) / (0.5 * speed**2))
        worst.append(np.max(errors))
    assert worst[1] < 0.01
    assert worst[0] / worst[1] == pytest.approx(2.0, rel=0.1)


def test_the_banana_width_is_that_of_a_thin_orbit():
    """``2 m v_par R B_phi / (q B psi')`` between the two crossings of the outer midplane."""
    speed, pitch = 1e-3, 0.3  # a Larmor radius of 1e-3 minor radii
    x, v = _markers(speed, pitch)
    b = np.linalg.norm(_tokamak(x)[1])
    expected = 2.0 * speed * pitch * F / (b * K * x[0, 0])
    dt = _bounce_time(speed) / 200
    before, crossings = x.copy(), []
    for _ in range(400):
        mp.mapped_guiding_centre_step(x, v, _tokamak, dt, 1.0, 1.0)
        if before[1, 0] * x[1, 0] < 0.0:
            part = before[1, 0] / (before[1, 0] - x[1, 0])
            crossings.append(before[0, 0] + part * (x[0, 0] - before[0, 0]))
        before = x.copy()
    assert len(crossings) >= 2
    assert crossings[0] - 0.5 == pytest.approx(expected, rel=0.05)
    assert crossings[1] == pytest.approx(0.5, abs=0.05 * expected)


def test_the_frame_and_the_label_do_not_matter():
    """Cartesian components, and ``r = 2 s^2`` as the label: the same guiding centres."""

    def cartesian(points):
        s, theta, phi = points
        *vectors, inverse = _tokamak(np.stack([2.0 * s**2, theta, phi]))
        cosine, sine, zero, one = np.cos(phi), np.sin(phi), 0 * phi, 1 + 0 * phi
        # the rows are e_R, e_phi, e_Z; right-handed with phi from x to y and (R, phi, Z)
        turn = np.array(
            [[cosine, sine, zero], [-sine, cosine, zero], [zero, zero, one]]
        )
        inverse = np.einsum("ijn,jkn->ikn", inverse, turn)
        inverse[0] /= 4.0 * s
        return *(np.einsum("jkn,jn->kn", turn, u) for u in vectors), inverse

    def distance(steps):
        x, v = _markers(SPEED, PITCH)
        x2, v2 = np.stack([np.sqrt(0.5 * x[0]), x[1], x[2]]), v.copy()  # phi = 0
        for _ in range(steps):
            dt = _bounce_time(SPEED) / steps
            mp.mapped_guiding_centre_step(x, v, _tokamak, dt, 1.0, 1.0)
            mp.mapped_guiding_centre_step(x2, v2, cartesian, dt, 1.0, 1.0)
        np.testing.assert_allclose(
            np.linalg.norm(v, axis=0), np.linalg.norm(v2, axis=0), rtol=1e-4
        )
        return np.abs(2.0 * x2[0] ** 2 - x[0]).max()

    # only the midpoint rule sees the label: a second-order difference
    coarse, fine = distance(50), distance(100)
    assert fine < 1e-4
    assert coarse / fine > 3.5


def test_the_seam_of_an_angle_is_not_seen():
    """A marker beyond the period moves as the one a period before it."""
    x, v = _markers(SPEED, PITCH, theta=2.0 * np.pi - 1e-3)
    x[2] = 2.0 * np.pi - 1e-3
    x2, v2 = x.copy(), v.copy()
    x2[1:] -= 2.0 * np.pi
    crossed = np.zeros((2, len(PITCH)), dtype=bool)
    for _ in range(20):
        mp.mapped_guiding_centre_step(
            x, v, _tokamak, _bounce_time(SPEED) / 100, 1.0, 1.0
        )
        mp.mapped_guiding_centre_step(
            x2, v2, _tokamak, _bounce_time(SPEED) / 100, 1.0, 1.0
        )
        crossed |= x[1:] > 2.0 * np.pi
    assert crossed[
        :, :3
    ].all()  # both seams, the marker with v_par < 0 goes the other way
    x[1:] -= 2.0 * np.pi
    np.testing.assert_allclose(x, x2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(v, v2, rtol=0, atol=1e-13)


def test_a_uniform_field_gives_the_step_without_the_map():
    rng = np.random.default_rng(1)
    e, b = np.array([0.3, -0.2, 0.5]), np.array([0.4, 1.0, -0.7])

    def plain(points):
        n = points.shape[1]
        zero = np.zeros((3, n))
        return np.tile(e[:, None], n), np.tile(b[:, None], n), zero, zero

    for ndim in (1, 2, 3):

        def mapped(points, ndim=ndim):
            inverse = np.zeros((ndim, 3, points.shape[1]))
            inverse[range(ndim), range(ndim)] = 1.0
            return *plain(points), inverse

        x, v = rng.normal(size=(ndim, 50)), rng.normal(size=(3, 50))
        x2, v2 = x.copy(), v.copy()
        for _ in range(10):
            mp.guiding_centre_step(x, v, plain, 0.1, -1.0, 2.0)
            mp.mapped_guiding_centre_step(x2, v2, mapped, 0.1, -1.0, 2.0)
        np.testing.assert_allclose(x2, x, rtol=0, atol=1e-13)
        np.testing.assert_allclose(v2, v, rtol=0, atol=1e-13)


def test_no_gyration_and_no_parallel_velocity_are_finite():
    x, v = _markers(SPEED, [1.0, 0.0])
    b = _tokamak(x)[1]
    v[:, 0] = SPEED * b[:, 0] / np.linalg.norm(b[:, 0])  # mu = 0
    v[:, 1] -= np.sum(v[:, 1] * b[:, 1]) / np.sum(b[:, 1] ** 2) * b[:, 1]
    x = np.concatenate([x, x[:, :1]], axis=1)
    v = np.concatenate([v, np.zeros((3, 1))], axis=1)  # at rest
    start = x.copy()
    for _ in range(50):
        mp.mapped_guiding_centre_step(
            x, v, _tokamak, _bounce_time(SPEED) / 100, 1.0, 1.0
        )
    assert np.isfinite(x).all() and np.isfinite(v).all()
    assert np.all(np.any(x[:, :2] != start[:, :2], axis=0))
    np.testing.assert_allclose(x[:, 2], start[:, 2], rtol=0, atol=1e-15)
    np.testing.assert_allclose(np.linalg.norm(v[:, 0]), SPEED, rtol=1e-3)


def test_a_parallel_field_near_zero_is_refused_and_moves_nothing():
    x, v = _markers(SPEED, [0.5, -0.5, 0.5])
    b, curl = _tokamak(x)[1], _tokamak(x)[3]
    size = np.linalg.norm(b[:, 0])
    along = np.sum(b[:, 0] * curl[:, 0]) / size  # b . curl b
    # B*_par = B + v_par b . curl b = 0.05 B for the second marker
    v[:, 1] = -0.95 * size / along * b[:, 1] / size
    before = x.copy(), v.copy()
    with pytest.raises(
        ValueError, match=r"below 0.1 B for 1 of 3 markers \(marker 1: 0.05"
    ):
        mp.mapped_guiding_centre_step(x, v, _tokamak, 1e-6, 1.0, 1.0)
    np.testing.assert_array_equal(x, before[0])
    np.testing.assert_array_equal(v, before[1])

    def vanishing(points):  # NaN rates: refused too
        *fields, inverse = _tokamak(points)
        fields[1] = 0.0 * fields[1]
        return *fields, inverse

    with (
        np.errstate(all="ignore"),
        pytest.raises(ValueError, match="for 3 of 3 markers"),
    ):
        mp.mapped_guiding_centre_step(x, v, vanishing, 1e-6, 1.0, 1.0)
    assert MIN_PARALLEL_FIELD == 0.1


def test_a_bad_field_at_the_midpoint_moves_nothing():
    x, v = _markers(SPEED, PITCH)
    before = x.copy(), v.copy()
    calls = []

    def bad_midpoint(points):
        *fields, inverse = _tokamak(points)
        calls.append(1)
        if len(calls) == 2:
            fields[3] = -1e3 * fields[1] / SPEED
        return *fields, inverse

    with pytest.raises(ValueError, match="no marker was moved"):
        mp.mapped_guiding_centre_step(x, v, bad_midpoint, 1.0, 1.0, 1.0)
    np.testing.assert_array_equal(x, before[0])
    np.testing.assert_array_equal(v, before[1])


def test_float32_markers_stay_float32_with_a_bounded_energy_error():
    """Round-off adds less than 1e-5 of the energy in ten bounces."""
    x, v = _markers(SPEED, PITCH)
    x32, v32 = x.astype(np.float32), v.astype(np.float32)
    dt = _bounce_time(SPEED) / 100
    start = _constants(x, v)[0]
    gap = []
    for _ in range(1000):
        mp.mapped_guiding_centre_step(x, v, _tokamak, dt, 1.0, 1.0)
        mp.mapped_guiding_centre_step(x32, v32, _tokamak, dt, 1.0, 1.0)
        # their phases part slowly, so compare the error, not the orbits
        gap.append(
            [np.abs(_constants(*s)[0] / start - 1.0) for s in ((x, v), (x32, v32))]
        )
    assert x32.dtype == v32.dtype == np.float32
    double, single = np.max(gap, axis=0)
    assert np.all(np.abs(single - double) < 1e-5)


def test_the_store_moves_only_its_alive_markers():
    x, v = _markers(SPEED, PITCH)
    store = mp.ParticleStore(ndim=3, nvel=3)
    store.add(x, v)
    store.alive[1] = False
    mp.mapped_guiding_centre_push(store, _tokamak, 1.0, 1.0, 1.0)
    moved, turned = x.copy(), v.copy()
    mp.mapped_guiding_centre_step(moved, turned, _tokamak, 1.0, 1.0, 1.0)
    moved[:, 1], turned[:, 1] = x[:, 1], v[:, 1]
    np.testing.assert_array_equal(store.positions[:, :4], moved)
    np.testing.assert_array_equal(store.velocities[:, :4], turned)


def test_what_is_refused_and_what_returns_at_once():
    x, v = _markers(SPEED, PITCH)
    with pytest.raises(ValueError, match="three velocity components"):
        mp.mapped_guiding_centre_step(x, v[:2], _tokamak, 1.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="three velocity components"):
        mp.mapped_guiding_centre_push(
            mp.ParticleStore(ndim=1, nvel=1), _tokamak, 1.0, 1.0, 1.0
        )
    with pytest.raises(ValueError, match="needs an iteration, got 0"):
        mp.mapped_guiding_centre_step(x, v, _tokamak, 1.0, 1.0, 1.0, iterations=0)
    with pytest.raises(ValueError, match="inverse Jacobian of shapes"):
        mp.mapped_guiding_centre_step(x[:2], v, _tokamak, 1.0, 1.0, 1.0)

    def never(points):
        raise AssertionError("no markers, no fields")

    mp.mapped_guiding_centre_step(x[:, :0], v[:, :0], never, 1.0, 1.0, 1.0)
    store = mp.ParticleStore(ndim=3, nvel=3)
    mp.mapped_guiding_centre_push(store, never, 1.0, 1.0, 1.0)
    store.add(x, v)
    store.alive[:] = False
    mp.mapped_guiding_centre_push(store, never, 1.0, 1.0, 1.0)


@EMULATOR
def test_the_step_runs_on_cupy_arrays():
    code = textwrap.dedent(
        """
        import cunumpy as xp
        import numpy as np
        from cunumpy.kernel_testing import fake_cupy_session

        import cupy  # the fake CuPy, installed by importing cunumpy
        from mpiparticles import mapped_guiding_centre_step

        def fields(module):
            def at(points):
                n = points.shape[1]
                b = module.zeros((3, n)); b[2] = 1.0 + 0.1 * points[0]
                e = module.zeros((3, n)); e[0] = 0.3
                g = module.zeros((3, n)); g[0] = 0.1
                c = module.zeros((3, n)); c[1] = 0.05; c[2] = 0.02
                inverse = module.zeros((2, 3, n))
                inverse[0, 0] = 2.0; inverse[1, 1] = 0.5; inverse[1, 2] = 0.1
                return e, b, g, c, inverse
            return at

        rng = np.random.default_rng(3)
        x0, v0 = rng.normal(size=(2, 30)), rng.normal(size=(3, 30))
        x, v = x0.copy(), v0.copy()
        mapped_guiding_centre_step(x, v, fields(np), 0.1, -1.0, 2.0)
        with fake_cupy_session():
            xc, vc = cupy.array(x0, copy=True), cupy.array(v0, copy=True)
            with xp.profiling.count_transfers() as transfers:
                mapped_guiding_centre_step(xc, vc, fields(cupy), 0.1, -1.0, 2.0)
            assert isinstance(xc, cupy.ndarray)
            # the host only waits for the two checks of B*_par
            assert transfers.count("sync") == len(transfers.events) == 2, transfers.report()
            np.testing.assert_allclose(cupy.asnumpy(xc), x, rtol=0, atol=1e-13)
            np.testing.assert_allclose(cupy.asnumpy(vc), v, rtol=0, atol=1e-13)
        """
    )
    run_in_fake_cupy_subprocess(code, timeout=600)
