"""Run the MPI job under ``mpiexec -n 2``, ``-n 3`` and ``-n 4`` (skipped without MPI)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from mpiparticles.tests._mpiexec import MISSING, mpiexec

JOB = Path(__file__).with_name("_mpi_job.py")
SRC = str(Path(__file__).resolve().parents[2])  # the package, also when not installed

pytestmark = pytest.mark.skipif(
    MISSING,
    reason="needs mpiexec and mpi4py",
)


def run(size, *args):
    command = mpiexec(size)
    command += [sys.executable, str(JOB), *args]
    path = os.pathsep.join(filter(None, [SRC, os.environ.get("PYTHONPATH")]))
    environment = {**os.environ, "PYTHONPATH": path}
    return subprocess.run(
        command, capture_output=True, text=True, timeout=180, env=environment
    )


@pytest.mark.parametrize("size", [2, 3, 4])
@pytest.mark.parametrize("args", [(), ("big",)], ids=["ids", "ids-above-2**53"])
def test_migration_job(size, args):
    result = run(size, *args)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"OK size={size}" in result.stdout


@pytest.mark.parametrize("size", [2, 3, 4])
def test_stores_without_ids_migrate_like_those_with_them(size):
    result = run(size, "without-ids")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"OK size={size} without-ids" in result.stdout


@pytest.mark.parametrize("size", [2, 4])
def test_extra_columns_follow_their_markers(size):
    result = run(size, "extra")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"OK size={size} extra" in result.stdout


@pytest.mark.parametrize("size", [2, 3, 4])
def test_sort_job_keeps_columns_aligned(size):
    result = run(size, "sort")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"OK size={size} sort" in result.stdout


@pytest.mark.parametrize("size", [2, 3, 4])
def test_only_leavers_travel_in_the_exchange(size):
    result = run(size, "traffic")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"OK size={size} traffic" in result.stdout


@pytest.mark.parametrize("size", [2, 3, 4])
def test_more_ranks_than_markers_and_empty_stores(size):
    result = run(size, "few")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"OK size={size} few" in result.stdout


@pytest.mark.parametrize("size", [2, 3, 4])
def test_3d_markers_cross_faces_and_corners(size):
    result = run(size, "three-d")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"OK size={size} three-d" in result.stdout


@pytest.mark.parametrize("size", [2, 3, 4])
def test_bad_dtype_job(size):
    result = run(size, "bad-dtype")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"OK size={size}" in result.stdout
