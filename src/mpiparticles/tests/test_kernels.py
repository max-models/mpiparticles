"""The kernels' CUDA and Metal versions against the CPU.

The CUDA versions run on the CPU through cunumpy's emulator (skipped without a C++
compiler), and :func:`boris_velocity` and :func:`boris_push` run end to end on CuPy
arrays in a child process on cunumpy's fake CuPy. The Metal versions run on the GPU of an
Apple-silicon Mac (skipped without MLX and a Metal GPU); it computes in float32, so they
agree to about 1e-5 of the largest value.
"""

import textwrap

import numpy as np
import pytest
from cunumpy.kernel_testing import (
    emulate_cuda_kernel,
    emulation_compiler,
    run_in_fake_cupy_subprocess,
)
from cunumpy.kernels import metal_available

from mpiparticles.kernels.catalog import (
    KERNEL_NAMES,
    KERNELS,
    METAL_KERNEL_NAMES,
    metal_kernel,
)

N = 257
EMULATOR = pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")
METAL = pytest.mark.skipif(
    not metal_available(), reason="MLX with a Metal GPU is not available"
)


def _fields(rng, n=N):
    """Velocities, E and B at the markers, ``(3, n)`` each, in units where q/m dt ~ 1."""
    return rng.normal(size=(3, n)), rng.normal(size=(3, n)), rng.normal(size=(3, n))


def _velocity_case(rng):
    v, e, b = _fields(rng)
    return [v, e, b, rng.normal(size=N), rng.uniform(0.05, 0.5, N)]


def _push_case(rng, ndim):
    v, e, b = _fields(rng)
    return [rng.uniform(-1, 1, (ndim, N)) + 1000.0, v, e, b, -1.7, 0.3]


def _instance(name, args):
    """The CUDA kernel's instance for the dtypes of ``args`` (the kernels are templates)."""
    return KERNELS[name].cuda_kernel.kernel_for(*args)


def _copies(args):
    return [a.copy() if isinstance(a, np.ndarray) else a for a in args]


def test_the_catalog_has_every_kernel():
    assert set(KERNELS) == set(KERNEL_NAMES)
    assert set(KERNEL_NAMES) - set(METAL_KERNEL_NAMES) == {
        "delta_weights",
        "delta_weights_profile",
    }
    with pytest.raises(KeyError, match="no Metal version"):
        metal_kernel("push_nothing")


@pytest.mark.skipif(metal_available(), reason="a Metal GPU is available")
def test_metal_kernels_need_a_metal_gpu():
    with pytest.raises(RuntimeError, match="MLX and a Metal GPU"):
        metal_kernel("boris_velocity")


@EMULATOR
def test_the_cuda_velocity_kernel_agrees():
    args = _velocity_case(np.random.default_rng(0))
    expected = _copies(args)
    KERNELS["boris_velocity"].host_kernel.kernel.python(*expected)
    result = _copies(args)
    emulate_cuda_kernel(_instance("boris_velocity", result), *result, n_threads=N)
    np.testing.assert_allclose(result[0], expected[0], rtol=1e-13, atol=1e-13)


@EMULATOR
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_cuda_push_kernel_agrees(ndim):
    args = _push_case(np.random.default_rng(ndim), ndim)
    expected = _copies(args)
    KERNELS["push_boris"].host_kernel.kernel.python(*expected)
    result = _copies(args)
    emulate_cuda_kernel(_instance("push_boris", result), *result, n_threads=N)
    for i in (0, 1):
        np.testing.assert_allclose(result[i], expected[i], rtol=1e-13, atol=1e-13)


@EMULATOR
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_the_cuda_delta_weights_kernel_agrees(dtype):
    rng = np.random.default_rng(8)
    weights = rng.uniform(0.5, 2.0, N)
    weights[::7] = 0.0
    arrays = [weights, rng.normal(size=(2, N)), rng.normal(-3.0, 1.0, N)]
    background = [np.array([0.3, 0.0]), np.array([1.1, 0.8]), -2.0]
    args = [a.astype(dtype) for a in arrays] + background + [np.zeros(N, dtype)]
    expected = _copies(args)
    KERNELS["delta_weights"].host_kernel.kernel.python(*expected)
    result = _copies(args)
    emulate_cuda_kernel(_instance("delta_weights", result), *result, n_threads=N)
    assert np.all(result[-1][::7] == 0.0) and np.any(result[-1] != 0.0)
    np.testing.assert_allclose(result[-1], expected[-1], rtol=10 * np.finfo(dtype).eps)


@EMULATOR
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_the_cuda_delta_weights_profile_kernel_agrees(dtype):
    rng = np.random.default_rng(9)
    weights = rng.uniform(0.5, 2.0, N)
    weights[::7] = 0.0
    arrays = [weights, rng.uniform(-1, 2, (2, N)), rng.normal(size=(3, N))]
    arrays.append(rng.normal(-3.0, 1.0, N))
    background = [np.array([0.3, 0.0, 0.1]), np.array([1.1, 0.8, 1.0]), -2.0]
    # two cosines of the density along x, one along y, and two of the temperature
    cosines = np.array(
        [[0.2, 6.0, 0.1], [0.3, 3.0, 0.0], [0.5, 2.0, 1.0], [0.4, 3.0, 0.2]]
        + [[-0.3, 9.0, 0.0]]
    )
    layout = np.array([[0, 0, 0], [0, 0, 1], [1, 0, 1], [0, 1, 0], [0, 1, 1]])
    args = [a.astype(dtype) for a in arrays] + background
    args += [cosines, layout.astype(np.int64), np.zeros(N, dtype)]
    expected = _copies(args)
    KERNELS["delta_weights_profile"].host_kernel.kernel.python(*expected)
    result = _copies(args)
    kernel = _instance("delta_weights_profile", result)
    emulate_cuda_kernel(kernel, *result, n_threads=N)
    assert np.all(result[-1][::7] == 0.0) and np.any(result[-1] != 0.0)
    np.testing.assert_allclose(result[-1], expected[-1], rtol=50 * np.finfo(dtype).eps)


@EMULATOR
def test_the_push_runs_on_cupy_arrays():
    # the public functions on CuPy arrays: scalar and per-marker steps, (3,) fields and
    # transposed columns, all launched as CUDA kernels on the fake CuPy
    code = textwrap.dedent(
        """
        import numpy as np
        from cunumpy.kernel_testing import fake_cupy_session

        import cupy  # the fake CuPy, installed by importing cunumpy
        from mpiparticles import ParticleStore, boris_push, boris_velocity
        from mpiparticles.kernels.boris_velocity.boris_velocity_numpy import (
            boris_velocity as reference,
        )

        rng = np.random.default_rng(3)
        n = 40
        v0, e, b = (rng.normal(size=(3, n)) for _ in range(3))
        qm, dt = rng.normal(size=n), rng.uniform(0.05, 0.5, n)
        with fake_cupy_session():
            expected = v0.copy()
            reference(expected, e, b, qm, dt)
            v = cupy.array(v0, copy=True)
            boris_velocity(v, cupy.array(e), cupy.array(b), cupy.array(dt), cupy.array(qm))
            assert isinstance(v, cupy.ndarray)
            np.testing.assert_allclose(cupy.asnumpy(v), expected, rtol=0, atol=1e-13)

            expected = v0.copy()
            reference(expected, np.tile([[0.0], [0.0], [1.0]], n), b, np.full(n, 2.0),
                      np.full(n, 0.1))
            v = cupy.array(v0, copy=True)
            boris_velocity(v, [0.0, 0.0, 1.0], cupy.array(b), 0.1, 2.0)
            np.testing.assert_allclose(cupy.asnumpy(v), expected, rtol=0, atol=1e-13)

            for step, ratio in ((0.1, 2.0), (cupy.array(dt), cupy.array(qm))):
                store = ParticleStore(ndim=2, nvel=3)
                x0 = rng.normal(size=(2, n))
                store.add(cupy.array(x0, copy=True), cupy.array(v0, copy=True))
                boris_push(store, cupy.array(e), cupy.array(b), step, ratio)
                velocity = v0.copy()
                h = np.broadcast_to(cupy.asnumpy(cupy.asarray(step)), (n,)).copy()
                r = np.broadcast_to(cupy.asnumpy(cupy.asarray(ratio)), (n,)).copy()
                reference(velocity, e, b, r, h)
                got_x = cupy.asnumpy(store.positions[:, :n])
                got_v = cupy.asnumpy(store.velocities[:, :n])
                np.testing.assert_allclose(got_v, velocity, rtol=0, atol=1e-13)
                np.testing.assert_allclose(got_x, x0 + h * velocity[:2], rtol=0,
                                           atol=1e-13)
        """
    )
    run_in_fake_cupy_subprocess(code, timeout=600)


def _close(gpu, cpu, tol=3e-5):
    scale = max(float(np.abs(cpu).max()), 1e-30)
    np.testing.assert_allclose(gpu / scale, cpu / scale, rtol=0.0, atol=tol)


@METAL
def test_the_metal_velocity_kernel_agrees():
    args = _velocity_case(np.random.default_rng(4))
    expected, result = _copies(args), _copies(args)
    KERNELS["boris_velocity"](*expected)
    metal_kernel("boris_velocity")(*result)
    _close(result[0], expected[0])


@METAL
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_metal_push_kernel_agrees_and_keeps_float64_positions(ndim):
    args = _push_case(np.random.default_rng(5 + ndim), ndim)
    expected, result = _copies(args), _copies(args)
    KERNELS["push_boris"](*expected)
    metal_kernel("push_boris")(*result)
    _close(result[1], expected[1])
    # the displacement is float32, the positions (near 1000) stay float64
    np.testing.assert_allclose(result[0], expected[0], rtol=0.0, atol=1e-5)


def test_the_pyccel_boris_update_is_the_numpy_one():
    # the inlined helper of the Pyccel kernels (run in Python) against boris_update
    from mpiparticles.kernels.boris import boris_update as numpy_update
    from mpiparticles.kernels.boris_pyccel import boris_update

    rng = np.random.default_rng(6)
    v, kick, t = rng.normal(size=(3, 3, 40))
    expected = numpy_update(v, kick, t)
    got = np.array([boris_update(*v[:, k], *kick[:, k], *t[:, k]) for k in range(40)]).T
    np.testing.assert_allclose(got, expected, rtol=1e-14, atol=1e-14)


def _pyccel_boris(v, kick, t):
    """The Pyccel block ``boris_update``, the source of truth, run in Python per marker."""
    from mpiparticles.kernels.boris_pyccel import boris_update

    columns = [boris_update(*v[:, i], *kick[:, i], *t[:, i]) for i in range(v.shape[1])]
    return np.array(columns, dtype=v.dtype).T


@EMULATOR
def test_boris_cuh_is_the_pyccel_block():
    # the hand-written CUDA version computes what the Pyccel block computes
    import cunumpy as xp

    source = """
#include "cunumpy/array_view.cuh"
#include "mpiparticles/kernels/boris.cuh"
extern "C" __global__ void run(Array2D<double> v, Array2D<double> k, Array2D<double> t,
                               Array2D<double> out) {
    const long long i = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (i >= v.shape[1]) return;
    double a = v(0, i), b = v(1, i), c = v(2, i);
    mpiparticles_boris(a, b, c, k(0, i), k(1, i), k(2, i), t(0, i), t(1, i), t(2, i));
    out(0, i) = a;
    out(1, i) = b;
    out(2, i) = c;
}"""
    rng = np.random.default_rng(8)
    v, k, t = (rng.normal(size=(3, N)) for _ in range(3))
    roots = [str(p) for p in xp.kernels.source_roots("mpiparticles", "cunumpy")]
    out = np.zeros((3, N))
    emulate_cuda_kernel(
        xp.kernels.CudaKernel(source, "run", include_dirs=roots),
        v,
        k,
        t,
        out,
        n_threads=N,
    )
    np.testing.assert_allclose(out, _pyccel_boris(v, k, t), rtol=1e-14, atol=1e-14)


def test_the_numpy_boris_update_is_the_pyccel_block():
    from mpiparticles.kernels.boris import boris_update

    rng = np.random.default_rng(9)
    v, k, t = (rng.normal(size=(3, N)) for _ in range(3))
    np.testing.assert_allclose(
        boris_update(v, k, t), _pyccel_boris(v, k, t), rtol=1e-14, atol=1e-14
    )


@METAL
def test_the_metal_boris_header_is_the_pyccel_block():
    import cunumpy as xp

    from mpiparticles.kernels.boris import BORIS_METAL_HEADER

    source = """
    uint i = thread_position_in_grid.x;
    uint n = v_shape[1];
    if (i >= n) return;
    float3 r = mpiparticles_boris(float3(v[i], v[n + i], v[2 * n + i]),
                                  float3(k[i], k[n + i], k[2 * n + i]),
                                  float3(t[i], t[n + i], t[2 * n + i]));
    out[i] = r.x;
    out[n + i] = r.y;
    out[2 * n + i] = r.z;
"""
    kernel = xp.kernels.MetalKernel(
        source, ["v", "k", "t"], ["out"], name="boris_header", header=BORIS_METAL_HEADER
    )
    rng = np.random.default_rng(10)
    v, k, t = (rng.normal(size=(3, N)).astype(np.float32) for _ in range(3))
    out = np.zeros((3, N), np.float32)
    kernel(v, k, t, out=(out,), n_threads=N)
    _close(out, _pyccel_boris(v.astype(float), k.astype(float), t.astype(float)))


# The relativistic Boris kernels and blocks, in units where c ~ |u| so that gamma matters.
C = 1.3


def _relativistic_velocity_case(rng):
    return _velocity_case(rng) + [C]


def _relativistic_push_case(rng, ndim):
    return _push_case(rng, ndim) + [C]


@EMULATOR
def test_the_cuda_relativistic_velocity_kernel_agrees():
    args = _relativistic_velocity_case(np.random.default_rng(11))
    expected = _copies(args)
    KERNELS["relativistic_boris_velocity"].host_kernel.kernel.python(*expected)
    result = _copies(args)
    emulate_cuda_kernel(
        _instance("relativistic_boris_velocity", result), *result, n_threads=N
    )
    np.testing.assert_allclose(result[0], expected[0], rtol=1e-13, atol=1e-13)


@EMULATOR
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_cuda_relativistic_push_kernel_agrees(ndim):
    args = _relativistic_push_case(np.random.default_rng(12 + ndim), ndim)
    expected = _copies(args)
    KERNELS["push_relativistic_boris"].host_kernel.kernel.python(*expected)
    result = _copies(args)
    emulate_cuda_kernel(
        _instance("push_relativistic_boris", result), *result, n_threads=N
    )
    for i in (0, 1):
        np.testing.assert_allclose(result[i], expected[i], rtol=1e-13, atol=1e-13)


@EMULATOR
def test_the_relativistic_push_runs_on_cupy_arrays():
    code = textwrap.dedent(
        """
        import numpy as np
        from cunumpy.kernel_testing import fake_cupy_session

        import cupy  # the fake CuPy, installed by importing cunumpy
        from mpiparticles import ParticleStore, boris_push, boris_velocity
        from mpiparticles.kernels.relativistic_boris_velocity.relativistic_boris_velocity_numpy import (
            relativistic_boris_velocity as reference,
        )

        rng = np.random.default_rng(13)
        n, c = 40, 1.3
        u0, e, b = (rng.normal(size=(3, n)) for _ in range(3))
        qm, dt = rng.normal(size=n), rng.uniform(0.05, 0.5, n)
        with fake_cupy_session():
            expected = u0.copy()
            reference(expected, e, b, qm, dt, c)
            u = cupy.array(u0, copy=True)
            boris_velocity(u, cupy.array(e), cupy.array(b), cupy.array(dt), cupy.array(qm),
                           relativistic=True, speed_of_light=c)
            assert isinstance(u, cupy.ndarray)
            np.testing.assert_allclose(cupy.asnumpy(u), expected, rtol=0, atol=1e-13)

            for step, ratio in ((0.1, 2.0), (cupy.array(dt), cupy.array(qm))):
                store = ParticleStore(ndim=2, nvel=3)
                x0 = rng.normal(size=(2, n))
                store.add(cupy.array(x0, copy=True), cupy.array(u0, copy=True))
                boris_push(store, cupy.array(e), cupy.array(b), step, ratio,
                           relativistic=True, speed_of_light=c)
                velocity = u0.copy()
                h = np.broadcast_to(cupy.asnumpy(cupy.asarray(step)), (n,)).copy()
                r = np.broadcast_to(cupy.asnumpy(cupy.asarray(ratio)), (n,)).copy()
                reference(velocity, e, b, r, h, c)
                gamma = np.sqrt(1 + np.sum(velocity**2, axis=0) / c**2)
                moved = x0 + h / gamma * velocity[:2]
                got_x = cupy.asnumpy(store.positions[:, :n])
                got_u = cupy.asnumpy(store.velocities[:, :n])
                np.testing.assert_allclose(got_u, velocity, rtol=0, atol=1e-13)
                np.testing.assert_allclose(got_x, moved, rtol=0, atol=1e-13)
        """
    )
    run_in_fake_cupy_subprocess(code, timeout=600)


@METAL
def test_the_metal_relativistic_velocity_kernel_agrees():
    args = _relativistic_velocity_case(np.random.default_rng(14))
    expected, result = _copies(args), _copies(args)
    KERNELS["relativistic_boris_velocity"](*expected)
    metal_kernel("relativistic_boris_velocity")(*result)
    _close(result[0], expected[0])


@METAL
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_metal_relativistic_push_kernel_agrees(ndim):
    args = _relativistic_push_case(np.random.default_rng(15 + ndim), ndim)
    expected, result = _copies(args), _copies(args)
    KERNELS["push_relativistic_boris"](*expected)
    metal_kernel("push_relativistic_boris")(*result)
    _close(result[1], expected[1])
    np.testing.assert_allclose(result[0], expected[0], rtol=0.0, atol=1e-5)


def _pyccel_relativistic_boris(u, kick, b, inv_c2):
    """The Pyccel block ``relativistic_boris_update``, run in Python per marker."""
    from mpiparticles.kernels.boris_pyccel import relativistic_boris_update

    columns = [
        relativistic_boris_update(*u[:, i], *kick[:, i], *b[:, i], inv_c2)
        for i in range(u.shape[1])
    ]
    return np.array(columns, dtype=u.dtype).T


def test_the_numpy_relativistic_blocks_are_the_pyccel_blocks():
    from mpiparticles.kernels.boris import lorentz_factor, relativistic_boris_update
    from mpiparticles.kernels.boris_pyccel import lorentz_factor as pyccel_gamma

    rng = np.random.default_rng(16)
    u, k, b = (rng.normal(size=(3, N)) for _ in range(3))
    inv_c2 = 1 / C**2
    np.testing.assert_allclose(
        relativistic_boris_update(u, k, b, inv_c2),
        _pyccel_relativistic_boris(u, k, b, inv_c2),
        rtol=1e-14,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        lorentz_factor(u, inv_c2),
        [pyccel_gamma(*u[:, i], inv_c2) for i in range(N)],
        rtol=1e-15,
    )


@EMULATOR
def test_the_relativistic_cuda_block_is_the_pyccel_block():
    import cunumpy as xp

    source = """
#include "cunumpy/array_view.cuh"
#include "mpiparticles/kernels/boris.cuh"
extern "C" __global__ void run(Array2D<double> u, Array2D<double> k, Array2D<double> b,
                               double inv_c2, Array2D<double> out) {
    const long long i = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (i >= u.shape[1]) return;
    double x = u(0, i), y = u(1, i), z = u(2, i);
    mpiparticles_relativistic_boris(x, y, z, k(0, i), k(1, i), k(2, i), b(0, i), b(1, i),
                                    b(2, i), inv_c2);
    out(0, i) = x;
    out(1, i) = y;
    out(2, i) = z;
}"""
    rng = np.random.default_rng(17)
    u, k, b = (rng.normal(size=(3, N)) for _ in range(3))
    roots = [str(p) for p in xp.kernels.source_roots("mpiparticles", "cunumpy")]
    out = np.zeros((3, N))
    emulate_cuda_kernel(
        xp.kernels.CudaKernel(source, "run", include_dirs=roots),
        u,
        k,
        b,
        1 / C**2,
        out,
        n_threads=N,
    )
    np.testing.assert_allclose(
        out, _pyccel_relativistic_boris(u, k, b, 1 / C**2), rtol=1e-14, atol=1e-14
    )


@METAL
def test_the_metal_relativistic_header_is_the_pyccel_block():
    import cunumpy as xp

    from mpiparticles.kernels.boris import RELATIVISTIC_BORIS_METAL_HEADER

    source = """
    uint i = thread_position_in_grid.x;
    uint n = u_shape[1];
    if (i >= n) return;
    float3 r = mpiparticles_relativistic_boris(float3(u[i], u[n + i], u[2 * n + i]),
                                               float3(k[i], k[n + i], k[2 * n + i]),
                                               float3(b[i], b[n + i], b[2 * n + i]),
                                               inv_c2[0]);
    out[i] = r.x;
    out[n + i] = r.y;
    out[2 * n + i] = r.z;
"""
    kernel = xp.kernels.MetalKernel(
        source,
        ["u", "k", "b", "inv_c2"],
        ["out"],
        name="relativistic_boris_header",
        header=RELATIVISTIC_BORIS_METAL_HEADER,
    )
    rng = np.random.default_rng(18)
    u, k, b = (rng.normal(size=(3, N)).astype(np.float32) for _ in range(3))
    inv_c2 = np.array([1 / C**2], np.float32)
    out = np.zeros((3, N), np.float32)
    kernel(u, k, b, inv_c2, out=(out,), n_threads=N)
    _close(
        out,
        _pyccel_relativistic_boris(
            u.astype(float), k.astype(float), b.astype(float), float(inv_c2[0])
        ),
    )


@EMULATOR
def test_the_relativity_helpers_keep_the_array_kind():
    # with the CuPy backend a NumPy array stays a NumPy array (codes that trace on the host),
    # and a CuPy array stays on the device
    code = textwrap.dedent(
        """
        import numpy as np
        from cunumpy.kernel_testing import fake_cupy_session

        import cupy  # the fake CuPy, installed by importing cunumpy
        from mpiparticles import (
            coordinate_velocity, kinetic_energy, lorentz_factor, proper_velocity,
        )

        v = np.array([[0.6, 0.0], [0.0, 0.8], [0.0, 0.0]])
        with fake_cupy_session():
            for values, kind in ((v, np.ndarray), (cupy.array(v), cupy.ndarray)):
                u = proper_velocity(values, 1.0)
                for result in (
                    u, coordinate_velocity(u, 1.0), lorentz_factor(u, 1.0),
                    kinetic_energy(u, 2.0, 1.0),
                ):
                    assert type(result) is kind, (type(result), kind)
            np.testing.assert_allclose(lorentz_factor(proper_velocity(v, 1.0), 1.0),
                                       [1.25, 5 / 3])
        """
    )
    run_in_fake_cupy_subprocess(code, timeout=600)


@pytest.mark.parametrize("implementation", ["pyccel", "numpy"])
@pytest.mark.parametrize(
    ("dtype", "bits"), [(np.float64, np.int64), (np.float32, np.int32)]
)
def test_gather_row_reorders_a_row_in_place(implementation: str, dtype, bits) -> None:
    from mpiparticles.kernels.gather_row import kernel

    host = kernel.host_kernel.kernel
    if not host.available(implementation):
        pytest.skip(f"no {implementation} version: {host.errors.get(implementation)}")
    rng = np.random.default_rng(3)
    values = rng.random(50_000).astype(dtype)
    order = rng.permutation(60_000)[:40_000]
    order = order[order < 50_000].astype(np.int64)
    row = values.copy()
    scratch = np.empty(len(order) + 5, dtype=bits)
    host.get(implementation)(row.view(bits), order, scratch)
    np.testing.assert_array_equal(row[: len(order)], values[order])
    np.testing.assert_array_equal(row[len(order) :], values[len(order) :])


@pytest.mark.parametrize("implementation", ["pyccel", "numpy"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_zero_dead_zeroes_only_the_dead_weights(implementation: str, dtype) -> None:
    from mpiparticles.kernels.zero_dead import kernel

    host = kernel.host_kernel.kernel
    if not host.available(implementation):
        pytest.skip(f"no {implementation} version: {host.errors.get(implementation)}")
    rng = np.random.default_rng(4)
    weights = (0.5 + rng.random(30_001)).astype(dtype)
    alive = rng.random(30_001) > 0.1
    expected = np.where(alive, weights, 0.0).astype(dtype)
    # a slice of a longer row, as a window of the store hands it
    storage = np.full(30_011, 7.0, dtype=dtype)
    storage[3:30_004] = weights
    view = storage[3:30_004]
    host.get(implementation)(view, alive)
    np.testing.assert_array_equal(view, expected)
    assert (storage[:3] == 7.0).all() and (storage[30_004:] == 7.0).all()


@pytest.mark.parametrize("implementation", ["pyccel", "numpy"])
@pytest.mark.parametrize(
    ("count", "chunks"), [(1, 4), (7, 64), (100_003, 64), (5_000, 1)]
)
def test_killed_rows_are_the_sorted_alive_to_dead_rows(
    implementation: str, count: int, chunks: int
) -> None:
    from mpiparticles.kernels.killed_rows import kernel

    host = kernel.host_kernel.kernel
    if not host.available(implementation):
        pytest.skip(f"no {implementation} version: {host.errors.get(implementation)}")
    rng = np.random.default_rng(5)
    before = rng.random(count) > 0.2
    # a marker dead before stays dead; a few of the live ones die
    after = before & (rng.random(count) > 0.01)
    expected = np.flatnonzero(before & ~after)
    rows = np.full(count + 1, -7, dtype=np.int64)
    starts = np.zeros(chunks + 1, dtype=np.int64)
    host.get(implementation)(before, after, starts, rows)
    np.testing.assert_array_equal(rows[: starts[-1]], expected)
    assert (rows[starts[-1] :] == -7).all()


# float32 markers: every Boris kernel takes float32 arrays (one compiled version each, and
# a float CUDA instance with no double arithmetic) and agrees with float64 to float32 rounding
_BORIS_CASES = {
    "boris_velocity": lambda rng: _velocity_case(rng),
    "relativistic_boris_velocity": lambda rng: _velocity_case(rng) + [3.0],
    "push_boris": lambda rng: _push_case(rng, 3),
    "push_relativistic_boris": lambda rng: _push_case(rng, 3) + [3.0],
}


def _as_float32(args):
    return [
        a.astype(np.float32) if isinstance(a, np.ndarray) else a for a in _copies(args)
    ]


def _assert_float32_close(got, expected):
    for g, e in zip(got, expected, strict=True):
        if isinstance(e, np.ndarray):
            assert g.dtype == np.float32
            np.testing.assert_allclose(g, e, rtol=2e-5, atol=2e-5 * np.abs(e).max())


@pytest.mark.parametrize("name", sorted(_BORIS_CASES))
@pytest.mark.parametrize("implementation", ["pyccel", "numpy"])
def test_the_host_boris_kernels_take_float32(name, implementation):
    host = KERNELS[name].host_kernel.kernel
    if not host.available(implementation):
        pytest.skip(f"no {implementation} version: {host.errors.get(implementation)}")
    args = _BORIS_CASES[name](np.random.default_rng(11))
    expected = _copies(args)
    host.get(implementation)(*expected)
    single = _as_float32(args)
    host.get(implementation)(*single)
    _assert_float32_close(single, expected)


@EMULATOR
@pytest.mark.parametrize("name", sorted(_BORIS_CASES))
def test_the_cuda_boris_kernels_have_a_float32_instance(name):
    args = _BORIS_CASES[name](np.random.default_rng(12))
    expected = _copies(args)
    KERNELS[name].host_kernel.kernel.python(*expected)
    single = _as_float32(args)
    emulate_cuda_kernel(_instance(name, single), *single, n_threads=N)
    _assert_float32_close(single, expected)


@EMULATOR
def test_the_float_boris_block_is_the_double_one_rounded():
    # boris.cuh's float overloads: the same arithmetic as the double ones, in float
    import cunumpy as xp

    source = """
#include "cunumpy/array_view.cuh"
#include "mpiparticles/kernels/boris.cuh"
extern "C" __global__ void run(Array2D<float> v, Array2D<float> k, Array2D<float> t,
                               Array2D<float> out, Array2D<float> relativistic) {
    const long long i = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (i >= v.shape[1]) return;
    float a = v(0, i), b = v(1, i), c = v(2, i);
    mpiparticles_boris(a, b, c, k(0, i), k(1, i), k(2, i), t(0, i), t(1, i), t(2, i));
    out(0, i) = a;
    out(1, i) = b;
    out(2, i) = c;
    a = v(0, i), b = v(1, i), c = v(2, i);
    mpiparticles_relativistic_boris(a, b, c, k(0, i), k(1, i), k(2, i), t(0, i), t(1, i),
                                    t(2, i), 0.25f);
    relativistic(0, i) = a;
    relativistic(1, i) = b;
    relativistic(2, i) = c;
}"""
    rng = np.random.default_rng(13)
    v, k, t = (rng.normal(size=(3, N)).astype(np.float32) for _ in range(3))
    roots = [str(p) for p in xp.kernels.source_roots("mpiparticles", "cunumpy")]
    out = np.zeros((3, N), dtype=np.float32)
    relativistic = np.zeros((3, N), dtype=np.float32)
    emulate_cuda_kernel(
        xp.kernels.CudaKernel(source, "run", include_dirs=roots),
        v,
        k,
        t,
        out,
        relativistic,
        n_threads=N,
    )
    wide = [a.astype(np.float64) for a in (v, k, t)]
    np.testing.assert_allclose(out, _pyccel_boris(*wide), rtol=1e-5, atol=1e-5)
    from mpiparticles.kernels.boris import relativistic_boris_update

    expected = relativistic_boris_update(*wide, 0.25)
    np.testing.assert_allclose(relativistic, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("implementation", ["cpp", "pyccel", "numpy"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("columns", ["all", "sentinels"])
def test_sort_rows_permutes_all_columns_in_place(implementation, dtype, columns):
    from mpiparticles.kernels.sort_rows import kernel

    host = kernel.host_kernel.kernel
    if not host.available(implementation):
        pytest.skip(f"no {implementation} version: {host.errors.get(implementation)}")
    rng = np.random.default_rng(7)
    end, capacity, ndim, nvel, nextra = 37, 50, 2, 3, 2
    positions = rng.random((ndim, capacity)).astype(dtype)
    velocities = rng.random((nvel, capacity)).astype(dtype)
    weights = rng.random(capacity).astype(dtype)
    order = rng.permutation(end).astype(np.int64)
    if columns == "all":
        ids = np.arange(capacity, dtype=np.int64) + 1_000
        extra = rng.random((nextra, capacity)).astype(dtype)
    else:
        ids = np.array([9], dtype=np.int64)
        extra = np.full((1, 1), 3.0, dtype=dtype)
    before = (
        positions.copy(),
        velocities.copy(),
        weights.copy(),
        ids.copy(),
        extra.copy(),
        order.copy(),
    )
    host.get(implementation)(positions, velocities, weights, ids, extra, order)
    assert np.array_equal(order, before[5])
    np.testing.assert_array_equal(positions[:, :end], before[0][:, order])
    np.testing.assert_array_equal(positions[:, end:], before[0][:, end:])
    np.testing.assert_array_equal(velocities[:, :end], before[1][:, order])
    np.testing.assert_array_equal(velocities[:, end:], before[1][:, end:])
    np.testing.assert_array_equal(weights[:end], before[2][order])
    np.testing.assert_array_equal(weights[end:], before[2][end:])
    if columns == "all":
        np.testing.assert_array_equal(ids[:end], before[3][order])
        np.testing.assert_array_equal(ids[end:], before[3][end:])
        np.testing.assert_array_equal(extra[:, :end], before[4][:, order])
        np.testing.assert_array_equal(extra[:, end:], before[4][:, end:])
    else:
        np.testing.assert_array_equal(ids, before[3])
        np.testing.assert_array_equal(extra, before[4])


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_sort_rows_openmp_threads_agree(dtype, tmp_path):
    import os
    import subprocess
    import sys

    from mpiparticles.kernels.sort_rows import kernel

    if not kernel.host_kernel.kernel.available("cpp"):
        pytest.skip("no C++ version")
    script = tmp_path / "rows.py"
    script.write_text(
        "import sys\n"
        "import numpy as np\n"
        "from mpiparticles.kernels.sort_rows import kernel\n"
        "rng = np.random.default_rng(8)\n"
        "end, capacity = 8000, 10000\n"
        "positions = rng.random((2, capacity)).astype(float)\n"
        "velocities = rng.random((3, capacity)).astype(float)\n"
        "weights = rng.random(capacity)\n"
        "ids = np.arange(capacity, dtype=np.int64) + 10\n"
        "extra = rng.random((2, capacity))\n"
        "order = rng.permutation(end).astype(np.int64)\n"
        f"positions = positions.astype(np.{np.dtype(dtype).name})\n"
        f"velocities = velocities.astype(np.{np.dtype(dtype).name})\n"
        f"weights = weights.astype(np.{np.dtype(dtype).name})\n"
        f"extra = extra.astype(np.{np.dtype(dtype).name})\n"
        "kernel.host_kernel.kernel.get('cpp')(\n"
        "    positions, velocities, weights, ids, extra, order\n"
        ")\n"
        "np.savez(sys.argv[1], positions=positions, velocities=velocities,\n"
        "         weights=weights, ids=ids, extra=extra, order=order)\n"
    )
    outputs = []
    for threads in (1, 2, 4):
        target = tmp_path / f"rows{threads}.npz"
        env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
        subprocess.run([sys.executable, str(script), str(target)], check=True, env=env)
        with np.load(target) as saved:
            outputs.append({name: saved[name] for name in saved.files})
    for other in outputs[1:]:
        for name in outputs[0]:
            assert np.array_equal(other[name], outputs[0][name]), name


@pytest.mark.parametrize("implementation", ["cpp", "pyccel", "numpy"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("columns", ["all", "sentinels"])
def test_compact_rows_keeps_alive_order(implementation, dtype, columns):
    from mpiparticles.kernels.compact_rows import kernel

    host = kernel.host_kernel.kernel
    if not host.available(implementation):
        pytest.skip(f"no {implementation} version: {host.errors.get(implementation)}")
    rng = np.random.default_rng(11)
    capacity, start, stop = 80, 5, 60
    positions = rng.random((2, capacity)).astype(dtype)
    velocities = rng.random((3, capacity)).astype(dtype)
    weights = rng.random(capacity).astype(dtype)
    alive = rng.random(capacity) > 0.25
    if columns == "all":
        ids = np.arange(capacity, dtype=np.int64) * 3 + 7
        extra = rng.random((2, capacity)).astype(dtype)
    else:
        ids = np.array([9], dtype=np.int64)
        extra = np.full((1, 1), 2.0, dtype=dtype)
    expected = int(alive[start:stop].sum())
    before = (
        positions.copy(),
        velocities.copy(),
        weights.copy(),
        ids.copy(),
        extra.copy(),
    )
    out = np.full(1, -1, dtype=np.int64)
    host.get(implementation)(
        positions, velocities, weights, ids, extra, alive, start, stop, out
    )
    assert int(out[0]) == expected
    keep = np.flatnonzero(alive[start:stop]) + start
    np.testing.assert_array_equal(
        positions[:, start : start + expected], before[0][:, keep]
    )
    np.testing.assert_array_equal(
        velocities[:, start : start + expected], before[1][:, keep]
    )
    np.testing.assert_array_equal(weights[start : start + expected], before[2][keep])
    if columns == "all":
        np.testing.assert_array_equal(ids[start : start + expected], before[3][keep])
        np.testing.assert_array_equal(
            extra[:, start : start + expected], before[4][:, keep]
        )
    else:
        np.testing.assert_array_equal(ids, before[3])
        np.testing.assert_array_equal(extra, before[4])
    np.testing.assert_array_equal(positions[:, :start], before[0][:, :start])
    np.testing.assert_array_equal(weights[:start], before[2][:start])


def test_compact_rows_uses_the_compiled_cpp_version():
    from cunumpy.kernel_testing import emulation_compiler

    from mpiparticles.kernels.compact_rows import kernel

    if emulation_compiler() is None:
        pytest.skip("no C++ compiler")
    assert kernel.host_kernel.kernel.selected() == "cpp"
