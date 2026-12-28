"""The MPI job of ``test_mpi.py``: run with ``mpiexec -n N python _mpi_job.py [big]``.

Every rank checks its part and the job aborts on any failure.
"""

from __future__ import annotations

import os
import sys
import traceback

import cunumpy as xp
import mpiarray
import numpy as np
from mpi4py import MPI

import mpiparticles
from mpiparticles import (
    BoxDecomposition,
    IdAllocator,
    ParticleStore,
    filled_bins,
    gather_columns,
    global_count,
    migrate,
    phase_space_density,
    velocity_moments,
)

COMM = MPI.COMM_WORLD
RANK, SIZE = COMM.Get_rank(), COMM.Get_size()
PROC_SIZES = {2: (2, 1), 3: (3, 1), 4: (2, 2)}[SIZE]
NMARKERS = 200


def host(array):
    return np.asarray(xp.to_numpy(array))


def weight_of(ids):
    return (ids % 9973).astype(float) * 0.5 + 1.0


def velocity_of(ids):
    base = (ids % 9973).astype(float)
    return np.stack([base, -base, base * 0.25])


def make_store(deco, big: bool):
    first = ((2**60 // SIZE) * SIZE + RANK) if big else RANK
    store = ParticleStore(
        2, 3, capacity=8, id_allocator=IdAllocator(RANK, SIZE, next_id=first)
    )
    if RANK == SIZE - 1:
        return store  # one rank starts without markers
    rng = np.random.default_rng(RANK)
    low, high = deco.bounds()
    own = rng.uniform(low, high, size=(NMARKERS - 50, 2)).T
    anywhere = rng.uniform(0.0, 1.0, size=(50, 2)).T
    positions = np.concatenate([own, anywhere], axis=1)
    ids = store.add(xp.asarray(positions), xp.zeros((3, NMARKERS)))
    store.velocities[:, :NMARKERS] = xp.asarray(velocity_of(host(ids)))
    store.weights[:NMARKERS] = xp.asarray(weight_of(host(ids)))
    return store


def assert_positions(store, expected_positions):
    """Check that this rank's alive positions still follow their ids."""
    mine = host(store.active_ids())
    positions = host(store.active_positions())
    assert positions.shape == (store.ndim, mine.size)
    for k, marker in enumerate(mine):
        assert np.array_equal(positions[:, k], expected_positions[int(marker)]), marker


def check_state(store, deco, expected_ids, expected_positions=None):
    """Conservation, ownership, unique ids, and data that follows the ids."""
    assert global_count(store, COMM) == len(expected_ids)
    alive = store.alive[: store.length]
    positions = store.positions[:, : store.length]
    assert bool(xp.all(~alive | deco.owned_mask(positions)))
    assert bool(xp.all(~alive | (deco.owners(positions) == RANK)))
    ids = gather_columns(store.active_ids(), COMM, root=None)
    assert ids.dtype == np.int64
    assert len(np.unique(ids)) == len(ids), "ids are not unique"
    assert set(ids.tolist()) == expected_ids, "ids were lost or invented"
    mine = host(store.active_ids())
    assert np.array_equal(host(store.active_weights()), weight_of(mine))
    assert np.array_equal(host(store.active_velocities()), velocity_of(mine))
    if expected_positions is not None:
        assert_positions(store, expected_positions)


def positions_by_id(store):
    """All alive markers' positions on every rank, keyed by id."""
    ids = gather_columns(store.active_ids(), COMM, root=None)
    positions = gather_columns(store.active_positions(), COMM, root=None)
    return {int(marker): positions[:, k].copy() for k, marker in enumerate(ids)}


def bad_dtype_job() -> None:
    """Unsupported marker dtypes raise before the exchange, not only on one rank."""
    deco = BoxDecomposition(COMM, [0.0, 0.0], [1.0, 1.0], PROC_SIZES)
    for dtype in (np.float16, np.int64, np.complex64):
        store = ParticleStore(2, 3, dtype=dtype)
        for single in (True, False):
            try:
                if single:
                    migrate(store, deco)
                else:
                    mpiparticles.migrate_all([store], deco)
            except ValueError as error:
                assert "float32 or float64" in str(error), error
            else:
                raise AssertionError(f"migrate accepted {dtype}")
    if RANK == 0:
        print(f"OK size={SIZE} bad-dtype")


def without_ids_job() -> None:
    """Stores without ids migrate like those with them, in rows without the id columns."""
    deco = BoxDecomposition(COMM, [0.0, 0.0], [1.0, 1.0], PROC_SIZES, periodic=True)
    widths = []
    original = mpiarray.migrate

    def recording(destinations, rows, **kwargs):
        widths.append(rows.shape)
        return original(destinations, rows, **kwargs)

    def pair(nvel, dtype, seed):
        """The same markers in a store with ids and in one without."""
        stores = [
            ParticleStore(
                2,
                nvel,
                dtype=dtype,
                id_allocator=IdAllocator(RANK, SIZE),
                track_ids=tracked,
            )
            for tracked in (True, False)
        ]
        rng = np.random.default_rng(seed + RANK)
        # the last rank starts with nothing
        count = 0 if RANK == SIZE - 1 else 200
        positions = rng.uniform(0.0, 1.0, (2, count))
        velocities = rng.normal(size=(nvel, count))
        weights = rng.random(count)
        for store in stores:
            store.add(*(xp.asarray(a) for a in (positions, velocities, weights)))
        return stores

    def assert_same_markers(with_ids, without):
        assert without.length == with_ids.length
        for name in ("positions", "velocities", "weights", "alive"):
            columns = [
                host(getattr(s, name)[..., : s.length]) for s in (with_ids, without)
            ]
            assert np.array_equal(*columns), name

    mpiarray.migrate = recording
    try:
        for dtype, id_columns in ((np.float64, 1), (np.float32, 2)):
            with_ids, without = pair(3, dtype, seed=400)
            total = global_count(with_ids, COMM)
            for step in range(5):
                rng = np.random.default_rng(10 * step + RANK)
                move = xp.asarray(rng.uniform(-0.3, 0.3, (2, with_ids.length)))
                for store in (with_ids, without):
                    store.positions[:, : store.length] += move.astype(dtype)
                widths.clear()
                assert migrate(with_ids, deco) == migrate(without, deco)
                (sent, wide), (also_sent, narrow) = widths
                assert (sent, wide - id_columns) == (also_sent, narrow)
                assert narrow == 2 + 3 + 1
                assert_same_markers(with_ids, without)
                assert global_count(without, COMM) == total
            # ids turned on in the middle of a run: unique over the ranks
            without.track_ids()
            ids = gather_columns(without.active_ids(), COMM, root=None)
            assert np.unique(ids).size == ids.size == total

        # one exchange for a store with ids and one without: only the first gets them
        tracked, _ = pair(3, np.float64, seed=500)
        reference, untracked = pair(2, np.float64, seed=600)
        expected = set(gather_columns(tracked.active_ids(), COMM, root=None).tolist())
        mpiparticles.migrate_all([tracked, untracked], deco)
        migrate(reference, deco)
        ids = gather_columns(tracked.active_ids(), COMM, root=None)
        assert set(ids.tolist()) == expected and ids.size == len(expected)
        assert_same_markers(reference, untracked)
        assert not untracked.tracks_ids
    finally:
        mpiarray.migrate = original
    if RANK == 0:
        print(f"OK size={SIZE} without-ids")


def extra_columns_job() -> None:
    """Every extra value stays with its marker, in one store and in an exchange of two."""
    deco = BoxDecomposition(COMM, [0.0, 0.0], [1.0, 1.0], PROC_SIZES, periodic=True)
    widths = []
    original = mpiarray.migrate

    def recording(destinations, rows, **kwargs):
        widths.append(rows.shape[1])
        return original(destinations, rows, **kwargs)

    def make(nvel, names, dtype, tracked=True):
        store = ParticleStore(
            2,
            nvel,
            dtype=dtype,
            id_allocator=IdAllocator(RANK, SIZE),
            track_ids=tracked,
            extra=names,
        )
        # the last rank starts with nothing; the weight says which marker it is
        count = 0 if RANK == SIZE - 1 else 150
        rng = np.random.default_rng(700 + RANK)
        label = 1.0 + RANK + SIZE * np.arange(count, dtype=float)
        store.add(
            xp.asarray(rng.uniform(0.0, 1.0, (2, count))),
            xp.zeros((nvel, count)),
            xp.asarray(label),
            extra={name: xp.asarray(-label * (k + 2)) for k, name in enumerate(names)},
        )
        return store

    def check(store, total):
        labels = host(store.active_weights())
        for k, name in enumerate(store.extra_names):
            assert np.array_equal(host(store.active_extra(name)), -labels * (k + 2))
        if store.tracks_ids:
            # the ids travel behind the extra columns and their padding
            assert np.array_equal(host(store.active_ids()), labels - 1)
        everywhere = gather_columns(store.active_weights(), COMM, root=None)
        assert np.unique(everywhere).size == everywhere.size == total

    mpiarray.migrate = recording
    try:
        for dtype, id_columns in ((np.float64, 1), (np.float32, 2)):
            for tracked in (True, False):
                one = make(3, ("a", "b"), dtype, tracked)
                two = make(2, ("c",), dtype, tracked)
                none = make(3, (), dtype, tracked)
                total = 150 * (SIZE - 1)
                moved = 0
                for step in range(10):
                    rng = np.random.default_rng(10 * step + RANK)
                    for store in (one, two, none):
                        shift = rng.uniform(-0.3, 0.3, (2, store.length))
                        store.positions[:, : store.length] += xp.asarray(
                            shift.astype(dtype)
                        )
                    widths.clear()
                    if step % 2:
                        moved += migrate(one, deco)[0]
                        migrate(two, deco)
                        migrate(none, deco)
                        ids = id_columns if tracked else 0
                        assert widths == [6 + 2 + ids, 5 + 1 + ids, 6 + ids], widths
                    else:
                        mpiparticles.migrate_all([one, two, none], deco)
                    if step == 5:
                        one.compact()
                    for store in (one, two, none):
                        check(store, total)
                assert COMM.allreduce(moved) > 0
    finally:
        mpiarray.migrate = original
    if RANK == 0:
        print(f"OK size={SIZE} extra")


def sort_job() -> None:
    """Each rank sorts its own store by keys, keeping ids, columns and extras aligned."""
    rng = np.random.default_rng(50 + RANK)
    count = 300
    store = ParticleStore(
        2,
        3,
        capacity=320,
        id_allocator=IdAllocator(RANK, SIZE),
        extra=("a", "b"),
    )
    ids = store.add(
        xp.asarray(rng.random((2, count))),
        xp.asarray(rng.normal(size=(3, count))),
        weights=xp.asarray(rng.random(count)),
        extra={
            "a": xp.asarray(rng.normal(size=count)),
            "b": xp.asarray(rng.normal(size=count)),
        },
    )
    ids_before = host(ids).copy()
    for round_number in range(2):
        if round_number:
            dead = rng.random(store.length) < 0.2
            store.deactivate(xp.asarray(dead))
        alive = host(store.alive[: store.length]).copy()
        keys = rng.integers(0, 7, store.length)
        expected = np.flatnonzero(alive)[np.argsort(keys[alive], kind="stable")]
        expected_ids = ids_before[expected]
        expected_pos = host(store.positions)[:, expected]
        expected_vel = host(store.velocities)[:, expected]
        expected_w = host(store.weights)[expected]
        expected_a = host(store.extra("a"))[expected]
        expected_b = host(store.extra("b"))[expected]
        if round_number:
            starts = store.sort_by_key(xp.asarray(keys), num_keys=7)
            assert host(starts).tolist() == [
                0,
                *np.cumsum(np.bincount(keys[alive], minlength=7)).tolist(),
            ]
        else:
            assert store.sort_by_key(xp.asarray(keys)) is None
        n = expected.size
        assert store.length == n and store.num_alive == n
        assert np.array_equal(host(store.ids[:n]), expected_ids)
        assert np.array_equal(host(store.positions[:, :n]), expected_pos)
        assert np.array_equal(host(store.velocities[:, :n]), expected_vel)
        assert np.array_equal(host(store.weights[:n]), expected_w)
        assert np.array_equal(host(store.extra("a")[:n]), expected_a)
        assert np.array_equal(host(store.extra("b")[:n]), expected_b)
        assert len(np.unique(expected_ids)) == n
        ids_before = host(store.ids[:n]).copy()
    if RANK == 0:
        print(f"OK size={SIZE} sort")


class RecordingComm:
    """Wrap a communicator and record collectives and their element counts."""

    _OTHER = {
        "Allgather",
        "allgather",
        "Allgatherv",
        "allgatherv",
        "Allreduce",
        "allreduce",
        "Bcast",
        "bcast",
        "Gather",
        "gather",
        "Gatherv",
        "gatherv",
        "Scatter",
        "scatter",
        "Reduce",
        "reduce",
        "Barrier",
        "barrier",
        "Alltoallw",
        "alltoallw",
    }

    def __init__(self, comm):
        self._comm = comm
        self.calls = []

    def Get_size(self):
        return self._comm.Get_size()

    def Get_rank(self):
        return self._comm.Get_rank()

    def Alltoall(self, send, recv, *args, **kwargs):
        counts = np.asarray(send)
        self.calls.append(("Alltoall", int(counts.size), int(counts.sum())))
        return self._comm.Alltoall(send, recv, *args, **kwargs)

    def Alltoallv(self, send, recv, *args, **kwargs):
        spec = send[1] if isinstance(send, (list, tuple)) and len(send) > 1 else None
        counts = spec[0] if spec is not None else []
        self.calls.append(("Alltoallv", sum(int(c) for c in counts), len(counts)))
        return self._comm.Alltoallv(send, recv, *args, **kwargs)

    def __getattr__(self, name):
        attr = getattr(self._comm, name)
        if name in self._OTHER:

            def record(*args, **kwargs):
                self.calls.append((name, None, None))
                return attr(*args, **kwargs)

            return record
        return attr


class _NoNeighbours:
    """A decomposition adapter without ``neighbours`` (the all-rank exchange path)."""

    def __init__(self, deco):
        self._deco = deco
        self.comm = deco.comm
        self.rank = deco.rank
        self.size = deco.size

    def owners(self, positions):
        return self._deco.owners(positions)

    def owned_mask(self, positions):
        return self._deco.owned_mask(positions)

    def bounds(self, rank=None):
        return self._deco.bounds(rank)


def traffic_job() -> None:
    """Only the leavers cross the exchange: no dense collective or message."""
    import mpiparticles.exchange as exchange

    comm = RecordingComm(COMM)
    deco = _NoNeighbours(
        BoxDecomposition(comm, [0.0] * 2, [1.0] * 2, PROC_SIZES, periodic=True)
    )
    rng = np.random.default_rng(90 + RANK)
    low, high = deco.bounds()
    count = 500
    positions = np.empty((2, count))
    positions[:, : count - 5] = rng.uniform(
        np.asarray(low)[:, None], np.asarray(high)[:, None], (2, count - 5)
    )
    other = (RANK + 1) % SIZE
    nlow, nhigh = deco.bounds(other)
    positions[:, count - 5 :] = rng.uniform(
        np.asarray(nlow)[:, None], np.asarray(nhigh)[:, None], (2, 5)
    )
    store = ParticleStore(2, 2, capacity=count, id_allocator=IdAllocator(RANK, SIZE))
    store.add(xp.asarray(positions), xp.zeros((2, count)), weights=0.5)
    records = []
    original = exchange.mpa.migrate

    def recording(*args, **kwargs):
        destinations, *arrays = args
        records.append((int(destinations.shape[0]), [tuple(a.shape) for a in arrays]))
        return original(*args, **kwargs)

    exchange.mpa.migrate = recording
    try:
        sent, received = migrate(store, deco)
    finally:
        exchange.mpa.migrate = original
    assert len(records) == 1
    rows, shapes = records[0]
    assert rows == sent and rows <= 5, (rows, sent)
    assert shapes == [(rows, 2 + 2 + 1 + 1)], shapes
    # the actual MPI collectives: one count vector and one leaver-row Alltoallv
    names = [call[0] for call in comm.calls]
    assert names == ["Alltoall", "Alltoallv"], comm.calls
    _, count_slots, sent_total_counts = comm.calls[0]
    assert count_slots == SIZE and sent_total_counts == 5, comm.calls[0]
    _, sent_elements, peer_slots = comm.calls[1]
    width = 2 + 2 + 1 + 1
    assert sent_elements == rows * width and rows <= 5, comm.calls[1]
    assert peer_slots == SIZE, comm.calls[1]
    total_sent = COMM.allreduce(sent)
    assert total_sent > 0 and total_sent <= 5 * SIZE
    assert global_count(store, COMM) == count * SIZE
    if RANK == 0:
        print(
            f"OK size={SIZE} traffic rows={rows} elements={sent_elements} "
            f"counts={sent_total_counts}"
        )


def few_job() -> None:
    """More ranks than markers, and a rank with no markers at all."""
    deco = BoxDecomposition(COMM, [0.0, 0.0], [1.0, 1.0], PROC_SIZES, periodic=True)
    one = ParticleStore(2, 2, capacity=4, id_allocator=IdAllocator(RANK, SIZE))
    if RANK == 0:
        one.add(
            xp.asarray([[0.99], [0.01]]),
            xp.asarray([[2.0], [-1.0]]),
            xp.asarray([3.5]),
        )
    empty = ParticleStore(2, 2, id_allocator=IdAllocator(RANK, SIZE, next_id=RANK))
    assert migrate(empty, deco) == (0, 0)
    sent, received = migrate(one, deco)
    assert COMM.allreduce(sent) == COMM.allreduce(received) == 1
    ids = gather_columns(one.active_ids(), COMM, root=None)
    assert ids.tolist() == [0]
    if RANK == 0:
        print(f"OK size={SIZE} few")


def three_d_job() -> None:
    """3D markers cross periodic faces and corners with their columns and ids."""
    deco = BoxDecomposition(
        COMM, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], PROC_SIZES + (1,), periodic=True
    )
    rng = np.random.default_rng(900 + RANK)
    store = ParticleStore(
        3,
        3,
        capacity=8,
        id_allocator=IdAllocator(RANK, SIZE),
        extra=("a", "b"),
    )
    count = 0 if RANK == SIZE - 1 else 80
    positions = rng.uniform(0.0, 1.0, (3, count))
    if count:
        positions[0, :10] = [
            0.0,
            1.0,
            -1e-9,
            1.0 + 1e-9,
            0.5,
            0.5,
            0.999999,
            1e-9,
            1.5,
            -0.5,
        ]
        positions[1, :10] = [0.0, 1.0, 0.5, 0.5, 0.0, 1.0, 0.5, 0.5, 0.5, 0.5]
        positions[2, :10] = [0.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.0, 1.0, 0.5, 0.5]
    ids = store.add(
        xp.asarray(positions),
        xp.asarray(rng.normal(size=(3, count))),
        weights=xp.ones(count),
        extra={"a": xp.zeros(count), "b": xp.zeros(count)},
    )
    if count:
        # ids were allocated by add: refresh the per-id columns from them
        mine_ids = host(ids)
        store.velocities[:, :count] = xp.asarray(velocity_of(mine_ids))
        store.weights[:count] = xp.asarray(weight_of(mine_ids))
        store.extra("a")[:count] = xp.asarray(-weight_of(mine_ids))
        store.extra("b")[:count] = xp.asarray(2 * weight_of(mine_ids))
    expected = set(gather_columns(store.active_ids(), COMM, root=None).tolist())
    positions_before = positions_by_id(store)
    sent, received = migrate(store, deco)
    assert COMM.allreduce(sent) == COMM.allreduce(received)
    assert COMM.allreduce(sent) > 0
    ids_after = gather_columns(store.active_ids(), COMM, root=None)
    assert ids_after.size == len(expected) and set(ids_after.tolist()) == expected
    assert_positions(store, positions_before)
    alive = store.alive[: store.length]
    assert bool(xp.all(~alive | deco.owned_mask(store.positions[:, : store.length])))
    mine = host(store.active_ids())
    assert np.unique(mine).size == mine.size
    assert np.array_equal(host(store.active_weights()), weight_of(mine))
    assert np.array_equal(host(store.active_velocities()), velocity_of(mine))
    assert np.array_equal(host(store.active_extra("a")), -weight_of(mine))
    assert np.array_equal(host(store.active_extra("b")), 2 * weight_of(mine))
    if RANK == 0:
        print(f"OK size={SIZE} three-d")


def main() -> None:
    if os.environ.get("CUNUMPY_FAKE_CUPY") == "1":
        xp.mpi.set_mpi_cuda_aware(True)  # its device arrays are host memory
    if "traffic" in sys.argv[1:]:
        traffic_job()
        return
    if "few" in sys.argv[1:]:
        few_job()
        return
    if "three-d" in sys.argv[1:]:
        three_d_job()
        return
    if "sort" in sys.argv[1:]:
        sort_job()
        return
    if "extra" in sys.argv[1:]:
        extra_columns_job()
        return
    if "bad-dtype" in sys.argv[1:]:
        bad_dtype_job()
        return
    if "without-ids" in sys.argv[1:]:
        without_ids_job()
        return
    big = "big" in sys.argv[1:]
    deco = BoxDecomposition(COMM, [0.0, 0.0], [1.0, 1.0], PROC_SIZES)
    assert isinstance(deco, mpiparticles.Decomposition)
    store = make_store(deco, big)
    ids_before = set(gather_columns(store.active_ids(), COMM, root=None).tolist())
    assert len(ids_before) == (SIZE - 1) * NMARKERS
    if big:
        assert min(ids_before) > 2**53

    # record what goes through the exchange
    traffic = []
    original = mpiarray.migrate

    def recording(destinations, *arrays, **kwargs):
        traffic.append(
            (
                len(destinations),
                [(a.shape, a.dtype) for a in arrays],
                host(destinations),
            )
        )
        return original(destinations, *arrays, **kwargs)

    mpiarray.migrate = recording
    try:
        expected_leavers = int(
            xp.count_nonzero(
                store.alive[: store.length]
                & (deco.owners(store.positions[:, : store.length]) != RANK)
            )
        )
        length_before = store.length
        positions_before = positions_by_id(store)
        sent, received = migrate(store, deco)
    finally:
        mpiarray.migrate = original

    # only the leavers were sent, in one float matrix whose last column holds the id bits
    assert sent == expected_leavers, (sent, expected_leavers)
    assert len(traffic) == 1
    rows, arrays, destinations = traffic[0]
    assert rows == sent
    assert sent < length_before or length_before == 0
    assert len(arrays) == 1
    assert arrays[0][0] == (sent, 2 + 3 + 1 + 1) and arrays[0][1] == np.float64
    assert len(destinations) == sent and destinations.max(initial=0) < SIZE
    total_sent = COMM.allreduce(sent)
    assert total_sent == COMM.allreduce(received) and total_sent > 0
    # arrivals take the leavers' rows: only the extra arrivals grow the store
    assert store.length == length_before + max(0, received - sent)
    assert store.num_alive == length_before - sent + received
    check_state(store, deco, ids_before, expected_positions=positions_before)

    # everything is home now: a second migration sends nothing but still runs
    assert migrate(store, deco) == (0, 0)

    # a leaver mask from the push: same markers, and a dead marker flagged
    # True is never sent
    flagged = make_store(deco, big=False)
    flagged_ids = set(gather_columns(flagged.active_ids(), COMM, root=None).tolist())
    flagged.add(xp.zeros((2, 1)), xp.zeros((3, 1)))
    rng = np.random.default_rng(90 + RANK)
    count = flagged.length
    dead = np.zeros(count, dtype=bool)
    dead[-1] = True
    flagged.deactivate(xp.asarray(dead))
    flagged.positions[:, :count] += xp.asarray(rng.uniform(-0.4, 0.4, size=(2, count)))
    mask = ~deco.owned_mask(flagged.positions[:, :count])
    mask[-1] = True
    expected_flagged = int(xp.count_nonzero(flagged.alive[:count] & mask))
    flagged_positions = positions_by_id(flagged)
    sent, received = migrate(flagged, deco, leavers=xp.asarray(mask))
    assert sent == expected_flagged
    check_state(flagged, deco, flagged_ids, expected_positions=flagged_positions)
    total_flagged = COMM.allreduce(sent)
    assert total_flagged == COMM.allreduce(received) and total_flagged > 0

    # the leavers as rows: the same markers move; no rows for a rank whose markers rest
    moved = flagged.length
    if RANK % 2:
        flagged.positions[:, :moved] = xp.asarray(
            rng.uniform(0.0, 1.0, size=(2, moved))
        )
        rows = xp.nonzero(~deco.owned_mask(flagged.positions[:, :moved]))[0]
    else:
        rows = xp.zeros(0, dtype=xp.int64)
    expected_sent = int(xp.count_nonzero(flagged.alive[rows]))
    flagged_positions = positions_by_id(flagged)
    sent, received = migrate(flagged, deco, leavers=rows)
    assert sent == expected_sent
    check_state(flagged, deco, flagged_ids, expected_positions=flagged_positions)

    # float32 markers: the id bits take two float32 columns and stay exact
    first = (2**60 // SIZE) * SIZE + RANK
    narrow = ParticleStore(
        2,
        3,
        capacity=8,
        dtype=np.float32,
        id_allocator=IdAllocator(RANK, SIZE, next_id=first),
    )
    rng = np.random.default_rng(300 + RANK)
    low, high = deco.bounds()
    own = rng.uniform(low, high, size=(40, 2)).T
    anywhere = rng.uniform(0.0, 1.0, size=(2, 10))
    narrow_ids = narrow.add(
        xp.asarray(np.concatenate([own, anywhere], axis=1).astype(np.float32)),
        xp.zeros((3, 50), dtype=np.float32),
    )
    narrow.weights[:50] = xp.asarray(weight_of(host(narrow_ids)).astype(np.float32))
    narrow_expected = set(gather_columns(narrow.active_ids(), COMM, root=None).tolist())
    sent, received = migrate(narrow, deco)
    assert COMM.allreduce(sent) == COMM.allreduce(received) and COMM.allreduce(sent) > 0
    assert global_count(narrow, COMM) == len(narrow_expected)
    assert (
        set(gather_columns(narrow.active_ids(), COMM, root=None).tolist())
        == narrow_expected
    )
    narrow_alive = narrow.alive[: narrow.length]
    assert bool(
        xp.all(~narrow_alive | deco.owned_mask(narrow.positions[:, : narrow.length]))
    )
    assert np.array_equal(
        host(narrow.active_weights()),
        weight_of(host(narrow.active_ids())).astype(np.float32),
    )

    # push markers around a periodic box for a while and migrate each step
    deco = BoxDecomposition(COMM, [0.0, 0.0], [1.0, 1.0], PROC_SIZES, periodic=True)
    rng = np.random.default_rng(100 + RANK)
    for _ in range(15):
        count = store.length
        step = rng.uniform(-0.3, 0.3, size=(2, count))
        store.positions[:, :count] += xp.asarray(step)
        positions_before = positions_by_id(store)
        migrate(store, deco)
        store.compact_if_needed()
        check_state(store, deco, ids_before, expected_positions=positions_before)
    store.compact()
    check_state(store, deco, ids_before)

    # several stores in one exchange, also with different velocity counts
    original = mpiarray.migrate
    calls = []

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    other = ParticleStore(2, 2, id_allocator=IdAllocator(RANK, SIZE, next_id=RANK))
    rng = np.random.default_rng(200 + RANK)
    added = other.add(
        xp.asarray(rng.uniform(0.0, 1.0, size=(2, 120))), xp.zeros((2, 120))
    )
    other.velocities[:, :120] = xp.asarray(velocity_of(host(added))[:2])
    other.weights[:120] = xp.asarray(weight_of(host(added)))
    other_ids = set(gather_columns(other.active_ids(), COMM, root=None).tolist())
    mpiarray.migrate = counting
    try:
        for _ in range(5):
            for moved in (store, other):
                count = moved.length
                step = rng.uniform(-0.3, 0.3, size=(2, count))
                moved.positions[:, :count] += xp.asarray(step)
            counts = mpiparticles.migrate_all([store, other], deco)
            assert len(counts) == 2
            check_state(store, deco, ids_before)
            assert global_count(other, COMM) == len(other_ids)
            alive = other.alive[: other.length]
            assert bool(
                xp.all(~alive | deco.owned_mask(other.positions[:, : other.length]))
            )
            mine = host(other.active_ids())
            assert (
                set(gather_columns(other.active_ids(), COMM, root=None).tolist())
                == other_ids
            )
            assert np.array_equal(
                host(other.active_velocities()), velocity_of(mine)[:2]
            )
            assert np.array_equal(host(other.active_weights()), weight_of(mine))
    finally:
        mpiarray.migrate = original
    assert len(calls) == 5, "one exchange per migration of both stores"
    assert COMM.allreduce(sum(s for s, _ in counts)) == COMM.allreduce(
        sum(r for _, r in counts)
    )

    # a wrong-length leaver mask on one rank raises on every rank, not only there
    try:
        if RANK == 0:
            migrate(store, deco, leavers=xp.zeros(store.length + 1, dtype=bool))
        else:
            migrate(store, deco)
    except ValueError:
        pass
    else:
        raise AssertionError("a wrong-size leaver mask was accepted")

    # a wrong-dtype leaver mask on one rank raises on every rank
    try:
        if RANK == 0:
            migrate(store, deco, leavers=xp.ones(store.length, dtype=np.int64))
        else:
            migrate(store, deco)
    except ValueError:
        pass
    else:
        raise AssertionError("a wrong-dtype leaver mask was accepted")

    # a wrong number of leaver masks for migrate_all on one rank raises everywhere
    dummy = ParticleStore(2, 2, id_allocator=IdAllocator(RANK, SIZE, next_id=RANK))
    try:
        if RANK == 0:
            mpiparticles.migrate_all([store, dummy], deco, leavers=[None])
        else:
            mpiparticles.migrate_all([store, dummy], deco)
    except ValueError:
        pass
    else:
        raise AssertionError("a wrong count of leaver masks was accepted")

    # markers every rank loaded alike: each keeps its share
    shared = ParticleStore(2, 3, id_allocator=IdAllocator(RANK, SIZE))
    points = np.random.default_rng(7).uniform(0.0, 1.0, size=(2, 500))
    shared.add(xp.asarray(points), xp.zeros((3, 500)))
    mpiparticles.keep_owned(shared, deco)
    assert global_count(shared, COMM) == 500

    # moments and phase-space densities: every rank gets the sums over all markers
    weights_all = gather_columns(shared.active_weights(), COMM, root=None)
    positions_all = gather_columns(shared.active_positions(), COMM, root=None)
    rng = np.random.default_rng(RANK)
    shared.set_active_velocities(xp.asarray(rng.normal(size=(3, shared.num_alive))))
    sums = velocity_moments(
        shared.active_velocities(), shared.active_weights(), 3, COMM
    )
    velocities = gather_columns(shared.active_velocities(), COMM, root=None)
    expected = velocity_moments(velocities, weights_all, 3)
    np.testing.assert_allclose(sums, expected, rtol=1e-12, atol=1e-12)
    axes = {"x": (0.0, 1.0, 4), "vy": (-2.0, 2.0, 6)}
    density = phase_space_density(
        shared.active_positions(),
        shared.active_velocities(),
        shared.active_weights(),
        axes,
        COMM,
    )
    np.testing.assert_allclose(
        density,
        phase_space_density(positions_all, velocities, weights_all, axes),
        rtol=1e-12,
    )
    axes = {"x": (0.0, 1.0, 20), "vx": (-2.0, 2.0, 30), "vy": (-2.0, 2.0, 30)}
    filled = filled_bins(
        shared.active_positions(),
        shared.active_velocities(),
        shared.active_weights(),
        axes,
        COMM,
    )
    expected = filled_bins(positions_all, velocities, weights_all, axes)
    np.testing.assert_array_equal(filled[0], expected[0])
    np.testing.assert_allclose(filled[1], expected[1], rtol=1e-12)

    # the regions inside a migration, with the tag on
    import scope_profiler as sp

    sp.reset()
    sp.setup(output=None, enable_tags=["mpiparticles"])
    store.positions[:, : store.length] = xp.asarray(
        np.random.default_rng(RANK).uniform(0.0, 1.0, size=(2, store.length))
    )
    migrate(store, deco)
    results = sp.finalize(verbose=False, return_results=True)
    sp.reset()
    # the results are gathered on rank 0
    names = set(results.region_names) if RANK == 0 else None
    assert (
        RANK != 0
        or {
            "mpiparticles.migrate",
            "mpiparticles.migrate.leavers",
            "mpiparticles.migrate.exchange",
            "mpiparticles.migrate.place",
        }
        <= names
    ), names

    if RANK == 0:
        print(f"OK size={SIZE} big={big} sent={total_sent}")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        COMM.Abort(1)
