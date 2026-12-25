"""Migration on the device (cunumpy's fake CuPy, or a GPU) under two MPI ranks."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from mpiparticles.tests._mpiexec import MISSING, mpiexec

JOB = Path(__file__).with_name("_device_mpi_job.py")
SRC = str(Path(__file__).resolve().parents[2])

pytestmark = pytest.mark.skipif(
    MISSING,
    reason="needs mpiexec and mpi4py",
)


def run(ndim: int, *, gpu: bool = False):
    """The job on fake CuPy, or on the GPU with host-staged MPI buffers."""
    command = mpiexec(2)
    command += [sys.executable, "-X", "faulthandler", str(JOB), str(ndim)]
    command += ["--staged"] if gpu else []
    path = os.pathsep.join(filter(None, [SRC, os.environ.get("PYTHONPATH")]))
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("OMPI_", "PMI_", "PMIX_"))
    }
    env.update(CUNUMPY_BACKEND="cupy", OMP_NUM_THREADS="1")
    env.pop("CUNUMPY_FAKE_CUPY", None)
    if not gpu:
        env["CUNUMPY_FAKE_CUPY"] = "1"
    env["PYTHONPATH"] = path
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    return subprocess.run(
        command, capture_output=True, text=True, timeout=300, check=False, env=env
    )


@pytest.mark.parametrize("ndim", [2, 3])
def test_markers_cross_faces_and_corners_on_the_device(ndim: int) -> None:
    result = run(ndim)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"DEVICE_EXCHANGE_OK ndim={ndim}" in result.stdout


def has_gpu() -> bool:
    """Whether a real CuPy sees a GPU, asked in a process without the fake."""
    env = {k: v for k, v in os.environ.items() if k != "CUNUMPY_FAKE_CUPY"}
    code = "import cupy, sys; sys.exit(cupy.cuda.runtime.getDeviceCount() < 1)"
    probe = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, check=False, env=env
    )
    return probe.returncode == 0


@pytest.mark.parametrize("ndim", [2, 3])
def test_markers_cross_between_ranks_on_a_gpu(ndim: int) -> None:
    if not has_gpu():
        pytest.skip("needs CuPy and a GPU")
    result = run(ndim, gpu=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"DEVICE_EXCHANGE_OK ndim={ndim}" in result.stdout


def test_placement_stays_on_the_device() -> None:
    from cunumpy.kernel_testing import run_in_fake_cupy_subprocess

    code = """
from cunumpy.kernel_testing import fake_cupy_session
with fake_cupy_session():
    import cunumpy as xp
    import cupy as cp
    import numpy as np
    from mpiparticles import IdAllocator, ParticleStore
    from mpiparticles.exchange import _flagged, _place_arrivals

    store = ParticleStore(2, 2, id_allocator=IdAllocator(0, 1))
    values = np.arange(6, dtype=float)
    store.add(cp.asarray(values[None].repeat(2, 0)), cp.asarray(values[None].repeat(2, 0)),
              cp.asarray(values + 1.0))
    dead = np.zeros(6, dtype=bool)
    dead[1] = True
    store.deactivate(cp.asarray(dead))
    mask = cp.asarray(np.array([True, True, True, False, True, False]))
    leaving = _flagged(store, mask)
    assert xp.is_gpu(leaving) and cp.asnumpy(leaving).tolist() == [0, 2, 4]
    rows = cp.asarray(np.array([[100.0, 200.0, 1.0, 2.0, 10.0], [101.0, 201.0, 3.0, 4.0, 11.0],
                                [102.0, 202.0, 5.0, 6.0, 12.0]]))
    ids = cp.asarray(np.array([900, 902, 904], dtype=np.int64))
    with xp.profiling.count_transfers() as transfers:
        _place_arrivals(store, leaving, rows, ids)
    assert transfers.to_host == 0 and transfers.to_device == 0, transfers.report()
    assert transfers.syncs <= 1, transfers.report()
    # rows 0, 2 and 4 took the arrivals; the dead row 1 and the others stayed
    assert cp.asnumpy(store.ids[:6]).tolist() == [900, 1, 902, 3, 904, 5]
    assert cp.asnumpy(store.alive[:6]).tolist() == [True, False, True, True, True, True]
    assert cp.asnumpy(store.positions[0, :6]).tolist() == [100.0, 1.0, 101.0, 3.0, 102.0, 5.0]
    # more arrivals than leavers: fill row 3 and append one row
    one = cp.asarray(np.array([3], dtype=np.int64))
    extra_rows = cp.asarray(np.array([[103.0, 203.0, 7.0, 8.0, 13.0],
                                      [104.0, 204.0, 9.0, 10.0, 14.0]]))
    extra_ids = cp.asarray(np.array([906, 908], dtype=np.int64))
    with xp.profiling.count_transfers() as transfers:
        _place_arrivals(store, one, extra_rows, extra_ids)
    assert transfers.to_host == 0 and transfers.to_device == 0, transfers.report()
    assert transfers.syncs <= 1, transfers.report()
    assert store.length == 7
    assert cp.asnumpy(store.ids[:7]).tolist() == [900, 1, 902, 906, 904, 5, 908]
    # leaver rows left without an arrival are marked dead
    with xp.profiling.count_transfers() as transfers:
        _place_arrivals(store, cp.asarray(np.array([5], dtype=np.int64)),
                        extra_rows[:0], extra_ids[:0])
    assert transfers.to_host == 0 and transfers.to_device == 0, transfers.report()
    assert transfers.syncs <= 1, transfers.report()
    assert cp.asnumpy(store.alive[:7]).tolist() == [True, False, True, True, True, False, True]
"""
    run_in_fake_cupy_subprocess(code, timeout=600)
