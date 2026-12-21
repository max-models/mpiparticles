"""The ``mpiexec`` command of the tests that launch MPI jobs."""

import importlib.util
import shutil
import subprocess

MPIEXEC = shutil.which("mpiexec") or shutil.which("mpirun")
MISSING = MPIEXEC is None or importlib.util.find_spec("mpi4py") is None


def mpiexec(ranks: int) -> list[str]:
    """``mpiexec -n ranks``, with more ranks than cores allowed.

    Open MPI needs a flag for that, which the launchers of MPICH and Intel MPI (Hydra)
    refuse. Open MPI's own version text differs between packages, so Hydra is asked for.
    """
    assert MPIEXEC is not None
    result = subprocess.run([MPIEXEC, "--version"], capture_output=True, text=True)
    version = result.stdout + result.stderr
    hydra = "HYDRA" in version or "Intel" in version
    return [MPIEXEC, "-n", str(ranks), *([] if hydra else ["--oversubscribe"])]
