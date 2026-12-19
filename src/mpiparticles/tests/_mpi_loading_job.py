"""MPI job of ``test_loading.py``: sample with a spatial decomposition and print a checksum.

Run under ``mpiexec -n 1`` or ``mpiexec -n 4``; rank 0 gathers the markers of every rank,
sorts them by their global ids and prints ``CHECK <count> <unique ids> <sha256>``.
"""

from __future__ import annotations

import hashlib

import numpy as np
from mpi4py import MPI
from plasma_params import (
    DensityPerturbation,
    Domain,
    InitialLoading,
    RandomParams,
    Species,
)

from mpiparticles import BoxDecomposition, sample_species


def main() -> None:
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    proc_sizes = {1: (1, 1), 4: (2, 2)}[size]
    box = Domain(ndim=2, lower_bound=[0.0, 0.0], upper_bound=[2.0, 1.0])
    species = Species(
        "e-",
        number_density="1e16 m^-3",
        temperature="2 eV",
        loading=InitialLoading(
            drift=["1e6 m/s", "0"],
            temperatures=["1 eV", "2 eV", "3 eV"],
            quiet=True,
            perturbations=[DensityPerturbation(0.05, mode=2, axis=0)],
            jitter=0.01,
        ),
    )
    deco = BoxDecomposition(comm, box.lower_bound, box.upper_bound, proc_sizes)
    load = sample_species(
        species,
        box,
        count=1000,
        nvel=3,
        rng=RandomParams(seed=7),
        decomposition=deco,
    )
    gathered = comm.gather(
        (load.positions, load.velocities, load.weights, load.ids), root=0
    )
    if rank == 0:
        positions = np.concatenate([part[0] for part in gathered], axis=1)
        velocities = np.concatenate([part[1] for part in gathered], axis=1)
        weights = np.concatenate([part[2] for part in gathered])
        ids = np.concatenate([part[3] for part in gathered])
        order = np.argsort(ids)
        digest = hashlib.sha256()
        for array in (
            positions[:, order],
            velocities[:, order],
            weights[order],
            ids[order],
        ):
            digest.update(np.ascontiguousarray(array).tobytes())
        print(f"CHECK {ids.size} {np.unique(ids).size} {digest.hexdigest()}")


if __name__ == "__main__":
    main()
