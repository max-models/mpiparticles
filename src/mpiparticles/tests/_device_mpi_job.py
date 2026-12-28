"""Two-rank migration job on cunumpy's fake CuPy.

With ``--staged`` the MPI buffers are staged through the host, as with an MPI
that is not CUDA-aware, and the transfer checks are left out: that is how the job
runs on a real GPU.

Markers cross the split face, the periodic faces and the corners; some die
before the migration and are flagged as leavers anyway. The leaver-flag path and
the fallback owner test must move the same markers by id, and packing and
placing must stay on the device (only the per-rank counts reach the host).
One of the two stores sorts with a second set of its arrays, the other in place.
Prints ``DEVICE_EXCHANGE_OK`` on rank 0.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cunumpy as xp
import cupy as cp
import numpy as np
from maybempi import MPI

from mpiparticles import (
    BoxDecomposition,
    IdAllocator,
    ParticleStore,
    migrate,
    migrate_all,
)

COMM = MPI.COMM_WORLD
RANK, SIZE = COMM.Get_rank(), COMM.Get_size()
STAGED = "--staged" in sys.argv
xp.mpi.set_mpi_cuda_aware(not STAGED)


def check_transfers(transfers, label: str) -> None:
    if STAGED:  # staging copies the marker data to the host by design
        return
    large = [
        e
        for e in transfers.events
        if e.kind in ("to_host", "to_device") and (e.nbytes or 0) > 8 * SIZE
    ]
    assert not large, f"{label}: transfers of marker data: {large}"
    assert transfers.to_device == 0, f"{label}: {transfers.report()}"
    assert transfers.to_host >= 1, f"{label}: no counts went to the host"


def make_store(
    ndim: int, nvel: int, positions: np.ndarray, seed: int, start_id=0, **options
):
    rng = np.random.default_rng(seed)
    count = positions.shape[1]
    store = ParticleStore(
        ndim,
        nvel,
        capacity=8,
        id_allocator=IdAllocator(RANK, SIZE, next_id=start_id + RANK),
        **options,
    )
    store.add(
        cp.asarray(positions),
        cp.asarray(rng.normal(size=(nvel, count))),
        cp.asarray(rng.uniform(1.0, 2.0, count)),
    )
    return store


def gather(store: ParticleStore) -> np.ndarray:
    """Alive markers of all ranks by id: (id, positions, velocities, weights)."""
    end = store.length
    alive = cp.asnumpy(store.alive[:end])
    rows = np.vstack(
        [
            cp.asnumpy(store.ids[:end])[None, alive],
            cp.asnumpy(store.positions[:, :end])[:, alive],
            cp.asnumpy(store.velocities[:, :end])[:, alive],
            cp.asnumpy(store.weights[:end])[None, alive],
        ]
    ).T
    rows = np.vstack(COMM.allgather(rows))
    return rows[np.argsort(rows[:, 0])]


def check_owned(store: ParticleStore, deco: BoxDecomposition) -> None:
    end = store.length
    alive = store.alive[:end]
    assert not bool(cp.any(alive & ~deco.owned_mask(store.positions[:, :end])))
    assert not bool(cp.any(alive & (deco.owners(store.positions[:, :end]) != RANK)))


def main() -> None:
    ndim = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    proc_sizes = [SIZE, *([1] * (ndim - 1))]
    periodic = (True,) * ndim
    deco = BoxDecomposition(
        COMM, [0.0] * ndim, [1.0] * ndim, proc_sizes, periodic=periodic
    )
    rng = np.random.default_rng(31 + RANK)
    n = 500
    positions = rng.uniform(0.0, 1.0, (ndim, n))
    # markers across the periodic faces, the split face and their corners; some
    # left the whole domain by more than one period
    near = np.stack(
        np.meshgrid(
            *([np.array([-1.25, -0.05, 0.0, 0.5, 1.0, 1.05, 1.25])] * ndim),
            indexing="ij",
        ),
        axis=0,
    ).reshape(ndim, -1)
    positions[:, : near.shape[1]] = near + rng.uniform(-0.02, 0.02, near.shape)
    step = rng.uniform(-0.4, 0.4, (ndim, n))
    moved = positions + step
    moved[:, : near.shape[1]] = near

    flagged = make_store(ndim, 3, positions, seed=7, double_buffer=True)
    fallback = make_store(ndim, 3, positions, seed=7)
    for store in (flagged, fallback):
        store.positions[:, :n] = cp.asarray(moved)
        dead = np.zeros(n, dtype=bool)
        dead[-5:] = True
        store.deactivate(cp.asarray(dead))

    mask = ~deco.owned_mask(flagged.positions[:, :n])
    mask[-5:] = True  # dead markers flagged as leavers must never be sent
    expected_sent = int(np.count_nonzero(cp.asnumpy(flagged.alive[:n] & mask)))
    with xp.profiling.count_transfers() as transfers:
        sent, received = migrate(flagged, deco, leavers=mask)
    check_transfers(transfers, f"flagged-{ndim}d")
    assert sent == expected_sent, (sent, expected_sent)
    with xp.profiling.count_transfers() as transfers:
        sent2, received2 = migrate(fallback, deco)
    check_transfers(transfers, f"owner-test-{ndim}d")
    assert (sent, received) == (sent2, received2)
    assert xp.is_gpu(flagged.positions)
    check_owned(flagged, deco)
    check_owned(fallback, deco)
    rows = gather(flagged)
    assert rows.shape[0] > 0 and np.array_equal(rows, gather(fallback)), (
        ndim,
        rows[:3],
    )

    # sort, move and migrate again, twice: markers arrive in either set of the arrays
    for _ in range(2):
        for store in (flagged, fallback):
            before, capacity = store.positions, store.capacity
            x = store.positions[0, : store.length]
            store.sort_by_key(cp.floor(8.0 * x).astype(cp.int64))
            # a sort that shrinks the storage rebinds it in either store
            rebound = store.double_buffer or store.capacity < capacity
            assert (store.positions is not before) == rebound
            x = store.positions[:, : store.length]
            x += 0.3 * cp.cos(7.0 * x)
            migrate(store, deco)
            check_owned(store, deco)
        again = gather(flagged)
        assert again.shape == rows.shape and np.array_equal(again, gather(fallback))

    # several species in the one exchange of the stage, with different nvel
    first = make_store(ndim, ndim + 1, positions[:ndim, :100], seed=11, start_id=100000)
    second = make_store(ndim, ndim, positions[:ndim, :60], seed=13, start_id=200000)
    moved_a = positions[:ndim, :100] + rng.uniform(-0.4, 0.4, (ndim, 100))
    moved_b = positions[:ndim, :60] + rng.uniform(-0.4, 0.4, (ndim, 60))
    first.positions[:, :100] = cp.asarray(moved_a)
    second.positions[:, :60] = cp.asarray(moved_b)
    masks = [
        ~deco.owned_mask(first.positions[:, :100]),
        ~deco.owned_mask(second.positions[:, :60]),
    ]
    masks[0][0] = True  # dead markers flagged True are still not sent
    dead = np.zeros(100, dtype=bool)
    dead[0] = True
    first.deactivate(cp.asarray(dead))
    expected_first = int(np.count_nonzero(cp.asnumpy(first.alive[:100] & masks[0])))
    import mpiarray

    original = mpiarray.migrate
    calls = []

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    mpiarray.migrate = counting
    try:
        with xp.profiling.count_transfers() as transfers:
            counts = migrate_all([first, second], deco, leavers=masks)
    finally:
        mpiarray.migrate = original
    check_transfers(transfers, f"multi-{ndim}d")
    assert len(calls) == 1, len(calls)
    assert counts[0][0] == expected_first
    check_owned(first, deco)
    check_owned(second, deco)

    if RANK == 0:
        print(f"DEVICE_EXCHANGE_OK ndim={ndim}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:  # else the other rank waits for this one
        traceback.print_exc()
        sys.stderr.flush()
        COMM.Abort(1)
