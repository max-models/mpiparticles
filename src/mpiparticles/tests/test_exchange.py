"""Where the arrivals of a migration go: the rows of the leavers, then the end."""

from types import SimpleNamespace

import cunumpy as xp
import numpy as np
import pytest

from mpiparticles import (
    BoxDecomposition,
    IdAllocator,
    ParticleStore,
    migrate,
    migrate_all,
)
from mpiparticles.exchange import (
    _flagged,
    _ids_from_rows,
    _pack_into,
    _place_arrivals,
    _true_rows,
    _unpack,
)


def host(array):
    return np.asarray(xp.to_numpy(array))


def make_store(count=6):
    """A 1D1V store whose marker ``i`` has position ``i``, velocity ``10 i`` and weight ``i + 1``."""
    store = ParticleStore(1, 1, id_allocator=IdAllocator(0, 2))
    values = np.arange(count, dtype=float)
    store.add(
        xp.asarray(values[None]), xp.asarray(10 * values[None]), xp.asarray(values + 1)
    )
    return store


def arrivals(count, first_id=1001):
    """``count`` received rows ``(position, velocity, weight)`` and their ids."""
    values = 100.0 + np.arange(count)
    rows = np.stack([values, 10 * values, values + 1], axis=1)
    return xp.asarray(rows), xp.asarray(first_id + 2 * np.arange(count, dtype=np.int64))


def place(store, leaving, count):
    rows, ids = arrivals(count)
    _place_arrivals(store, xp.asarray(np.asarray(leaving, dtype=np.int64)), rows, ids)
    return host(ids)


def row_ids(store):
    return host(store.ids[: store.length])


def row_alive(store):
    return host(store.alive[: store.length])


def test_arrivals_take_the_rows_of_the_leavers():
    store = make_store()
    ids_before = row_ids(store)
    new = place(store, [1, 4], 2)
    assert store.length == 6
    assert row_alive(store).all()
    assert row_ids(store)[1] == new[0] and row_ids(store)[4] == new[1]
    assert host(store.positions[0, :6])[[1, 4]].tolist() == [100.0, 101.0]
    assert host(store.velocities[0, :6])[[1, 4]].tolist() == [1000.0, 1010.0]
    assert host(store.weights[:6])[[1, 4]].tolist() == [101.0, 102.0]
    stayed = [0, 2, 3, 5]
    assert (row_ids(store)[stayed] == ids_before[stayed]).all()


def test_rows_of_markers_that_stayed_are_unchanged():
    store = make_store()
    before = [
        host(a).copy() for a in (store.positions, store.velocities, store.weights)
    ]
    place(store, [2], 3)
    stayed = [0, 1, 3, 4, 5]
    after = [host(a) for a in (store.positions, store.velocities, store.weights)]
    for old, new in zip(before, after, strict=True):
        assert np.array_equal(old[..., stayed], new[..., stayed])


def test_leaver_rows_without_arrival_stay_dead():
    store = make_store()
    new = place(store, [1, 3, 4], 1)
    assert store.length == 6
    assert row_ids(store)[1] == new[0] and row_alive(store)[1]
    assert row_alive(store).tolist() == [True, True, True, False, False, True]
    assert store.num_alive == 4


def test_extra_arrivals_are_appended():
    store = make_store()
    new = place(store, [2], 3)
    assert store.length == 8
    assert row_alive(store).all()
    assert row_ids(store)[2] == new[0]
    assert row_ids(store)[6:].tolist() == new[1:].tolist()
    assert host(store.positions[0, 6:8]).tolist() == [101.0, 102.0]
    assert host(store.weights[6:8]).tolist() == [102.0, 103.0]


def test_only_leavers():
    store = make_store()
    place(store, [0, 5], 0)
    assert store.length == 6
    assert row_alive(store).tolist() == [False, True, True, True, True, False]


def test_only_arrivals():
    store = make_store(0)
    new = place(store, [], 2)
    assert store.length == 2 and row_ids(store).tolist() == new.tolist()


def test_dead_rows_are_not_filled():
    store = make_store()
    mask = np.zeros(6, dtype=bool)
    mask[2] = True  # absorbed at a wall before the migration
    store.deactivate(xp.asarray(mask))
    place(store, [4], 2)
    assert not row_alive(store)[2]
    assert row_alive(store)[4]
    assert store.length == 7


def test_ids_stay_unique_after_new_markers():
    store = make_store()
    place(store, [1], 3)  # arrival ids up to 1005
    added = host(store.add(xp.zeros((1, 4)), xp.zeros((1, 4))))
    ids = row_ids(store)
    assert len(np.unique(ids)) == len(ids)
    assert added.min() > 1005


@pytest.mark.parametrize(
    "rows, count",
    [([6], 1), ([-1], 1), ([0, 1], 1)],
    ids=["past-length", "negative", "rows-and-data-differ"],
)
def test_replace_rows_refuses_bad_rows(rows, count):
    store = make_store()
    data, ids = arrivals(count)
    columns = data.T
    with pytest.raises(ValueError):
        store.replace_rows(
            xp.asarray(np.asarray(rows, dtype=np.int64)),
            columns[:1],
            columns[1:2],
            columns[2],
            ids,
        )


def test_replace_rows_with_nothing_changes_nothing():
    store = make_store()
    before = row_ids(store).copy()
    store.replace_rows(
        xp.zeros(0, dtype=np.int64),
        xp.zeros((1, 0)),
        xp.zeros((1, 0)),
        xp.zeros(0),
        xp.zeros(0, dtype=np.int64),
    )
    assert store.length == 6 and (row_ids(store) == before).all()


def test_rows_of_stores_with_fewer_velocities_are_padded_and_tagged():
    store = make_store(4)
    leaving = xp.asarray(np.array([1, 3], dtype=np.int64))
    columns = xp.empty((6, 2), dtype=store.dtype)
    _pack_into(columns, 0, store, leaving, 3, 2.0)
    rows = host(columns.T)
    # (x, vx, 0, 0, weight, tag)
    np.testing.assert_array_equal(
        rows, [[1.0, 10.0, 0.0, 0.0, 2.0, 2.0], [3.0, 30.0, 0.0, 0.0, 4.0, 2.0]]
    )
    np.testing.assert_array_equal(
        host(_unpack(store, xp.asarray(rows), 3)), [[1.0, 10.0, 2.0], [3.0, 30.0, 4.0]]
    )


def test_untagged_rows_of_full_width_are_unpacked_as_they_are():
    store = make_store(3)
    rows = xp.asarray(np.array([[0.0, 0.0, 1.0], [2.0, 20.0, 3.0]]))
    assert _unpack(store, rows, 1) is rows


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_ids_ride_in_the_float_rows_as_exact_bits(dtype):
    ids = np.array([0, 1, 2**53 + 1, 2**60 + 7, 2**63 - 1], dtype=np.int64)
    store = ParticleStore(1, 1, dtype=dtype)
    store.add(xp.zeros((1, 5)), xp.zeros((1, 5)), ids=xp.asarray(ids))
    leaving = xp.asarray(np.arange(5, dtype=np.int64))
    width = 1 + 1 + 1 + (1 if dtype is np.float64 else 2)
    columns = xp.empty((width, 5), dtype=dtype)
    _pack_into(columns, 0, store, leaving, 1, None, store.ids)
    rows = columns.T
    assert rows.shape == (5, width) and rows.dtype == np.dtype(dtype)
    assert host(_ids_from_rows(rows, dtype)).tolist() == ids.tolist()
    assert _unpack(store, rows, 1).shape == (5, 3)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("width", [5, 6])
def test_unpacked_ids_are_aligned(dtype, count, width):
    """A single row is contiguous: its float32 id may start between two int64 addresses."""
    ids = _ids_from_rows(xp.zeros((count, width), dtype=dtype), dtype)
    data = getattr(ids.data, "ptr", None)
    assert (ids.ctypes.data if data is None else data) % 8 == 0


@pytest.mark.parametrize("dtype", [np.float16, np.int32, np.int64, np.complex64])
def test_migration_refuses_dtypes_that_cannot_carry_an_int64_id(dtype):
    store = ParticleStore(1, 1, dtype=dtype)
    decomposition = BoxDecomposition(None, [0.0], [1.0], [1])
    with pytest.raises(ValueError, match="float32 or float64"):
        migrate(store, decomposition)
    with pytest.raises(ValueError, match="float32 or float64"):
        migrate_all([store], decomposition)


def test_a_leaver_mask_flags_only_alive_rows():
    store = make_store(5)
    mask = xp.asarray(np.array([True, True, True, False, True]))
    assert host(_flagged(store, mask)).tolist() == [0, 1, 2, 4]
    dead = np.zeros(5, dtype=bool)
    dead[1] = True
    store.deactivate(xp.asarray(dead))
    assert host(_flagged(store, mask)).tolist() == [0, 2, 4]
    with pytest.raises(ValueError, match="leaver mask"):
        _flagged(store, xp.asarray(np.ones(4, dtype=bool)))
    with pytest.raises(ValueError, match="leaver rows"):
        _flagged(store, xp.asarray(np.ones(5, dtype=np.int64)))


@pytest.mark.parametrize("n", [0, 5, 8, 4099])
@pytest.mark.parametrize("fraction", [0.0, 0.004, 0.3, 1.0])
def test_the_true_rows_are_those_of_nonzero(n, fraction):
    rng = np.random.default_rng(n)
    mask = np.r_[False, rng.random(n) < fraction]
    for view in (mask[1:], mask[::2]):  # an unaligned and a strided view
        np.testing.assert_array_equal(_true_rows(view), np.nonzero(view)[0])


def test_leaver_masks_are_checked_against_the_stores():
    stores = [make_store(3), make_store(2)]
    deco = BoxDecomposition(None, [0.0], [10.0], [1])
    with pytest.raises(ValueError, match="leavers"):
        migrate_all(stores, deco, leavers=[None])
    with pytest.raises(ValueError, match="leaver mask"):
        migrate_all(stores, deco, leavers=[xp.zeros(4, dtype=bool), None])
    for rows in ([1, 1, 1], [0, 3], [-1, 0], [2, 0]):
        with pytest.raises(ValueError, match="leaver rows"):
            migrate_all(stores, deco, leavers=[xp.asarray(rows, dtype=xp.int64), None])
    with pytest.raises(ValueError, match="leaver mask"):
        migrate_all(stores, deco, leavers=[xp.ones(3), None])
    assert migrate_all(stores, deco, leavers=[xp.zeros(3, dtype=bool), None]) == [
        (0, 0),
        (0, 0),
    ]


def test_migrate_all_on_one_rank_moves_nothing():
    stores = [make_store(3), make_store(2)]
    deco = BoxDecomposition(None, [0.0], [10.0], [1])
    assert migrate_all(stores, deco) == [(0, 0), (0, 0)]
    assert migrate_all([], deco) == []


def test_migrate_all_refuses_stores_of_different_dimensions():
    deco = SimpleNamespace(size=2)
    with pytest.raises(ValueError, match="same ndim"):
        migrate_all([make_store(2), ParticleStore(2, 2)], deco)


def test_migrate_on_one_rank_keeps_every_marker_and_its_columns():
    store = make_store(4)
    values = [
        host(a)[..., :4].copy()
        for a in (store.positions, store.velocities, store.weights, store.ids)
    ]
    deco = BoxDecomposition(None, [0.0], [10.0], [1])
    assert migrate(store, deco) == (0, 0)
    assert (store.length, store.num_alive) == (4, 4)
    for old, new in zip(
        values,
        (store.positions, store.velocities, store.weights, store.ids),
        strict=True,
    ):
        assert np.array_equal(host(new)[..., :4], old)
    empty = ParticleStore(1, 1, id_allocator=IdAllocator(0, 1))
    assert migrate(empty, deco) == (0, 0)
    assert empty.length == 0


def test_a_stale_leaver_mask_is_trusted_and_keeps_the_markers():
    store = make_store(4)
    before = host(store.positions[:, :4]).copy()
    ids = row_ids(store).copy()
    deco = BoxDecomposition(None, [0.0], [10.0], [1])
    # a valid mask on one rank is accepted, sends nothing and leaves every row alone
    mask = xp.asarray(np.array([True, True, False, True]))
    assert migrate(store, deco, leavers=mask) == (0, 0)
    assert np.array_equal(row_ids(store), ids)
    assert np.array_equal(host(store.positions[:, :4]), before)


def test_a_strided_leaver_mask_is_read_without_copying():
    store = make_store(4)
    base = np.zeros(8, dtype=bool)
    base[2::4] = True
    mask = base[::2]  # non-contiguous view, length 4, [False, True, False, True]
    assert not mask.flags.c_contiguous
    assert host(_flagged(store, xp.asarray(mask))).tolist() == [1, 3]


def test_leavers_given_as_rows_are_the_alive_ones():
    store = make_store(4)
    dead = np.array([False, True, False, False])
    store.deactivate(xp.asarray(dead))
    rows = xp.asarray([1, 3], dtype=xp.int64)
    assert host(_flagged(store, rows)).tolist() == [3]
    assert _flagged(store, xp.zeros(0, dtype=xp.int64)).shape == (0,)


def test_migration_reads_non_contiguous_store_slices():
    store = ParticleStore(2, 2, capacity=16, id_allocator=IdAllocator(0, 2))
    positions = np.array([[0.0, 1.0, 2.0, 3.0], [0.5, 1.5, 2.5, 3.5]])
    store.add(xp.asarray(positions), xp.zeros((2, 4)), xp.ones(4))
    assert not store.positions[:, :4].flags.c_contiguous
    before = host(store.positions[:, :4]).copy()
    ids = row_ids(store).copy()
    deco = BoxDecomposition(None, [0.0, 0.0], [10.0, 10.0], [1, 1])
    assert migrate(store, deco) == (0, 0)
    assert np.array_equal(host(store.positions[:, :4]), before)
    assert np.array_equal(row_ids(store), ids)
