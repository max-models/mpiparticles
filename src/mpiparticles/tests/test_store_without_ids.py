"""A store that keeps no ids: the same markers as one with them, and ids turned on later."""

import cunumpy as xp
import numpy as np
import pytest

from mpiparticles import IdAllocator, ParticleStore

FIELDS = ("positions", "velocities", "weights", "alive")


def host(array):
    return np.asarray(xp.to_numpy(array))


def make_store(count=8, *, track_ids, dtype=np.float64, capacity=4):
    """A 2D3V store of ``count`` markers with distinct values in every field."""
    store = ParticleStore(2, 3, capacity=capacity, dtype=dtype, track_ids=track_ids)
    values = np.arange(count, dtype=float)
    store.add(
        xp.asarray(np.stack([values, values + 0.5])),
        xp.asarray(np.stack([values, -values, 2 * values])),
        xp.asarray(values + 1),
    )
    return store


def some_markers(count, first=100.0):
    values = first + np.arange(count)
    return (
        xp.asarray(np.stack([values, values])),
        xp.asarray(np.stack([values, values, values])),
        xp.asarray(values),
    )


def kill(store, *rows):
    mask = np.zeros(store.length, dtype=bool)
    mask[list(rows)] = True
    store.deactivate(xp.asarray(mask))


def _replace(store):
    ids = xp.asarray([50, 51]) if store.tracks_ids else None
    store.replace_rows(xp.asarray([1, 6]), *some_markers(2), ids)


OPERATIONS = {
    "add": lambda store: store.add(*some_markers(5)),
    "reserve": lambda store: store.reserve(100),
    "sort": lambda store: store.sort_by_key(xp.asarray([3, 1, 0, 3, 0, 2, 9, 1])),
    "counting sort": lambda store: store.sort_by_key(
        xp.asarray([3, 1, 0, 3, 0, 2, 5, 1]), num_keys=6
    ),
    "sort that shrinks": lambda store: (
        store.reserve(200),
        store.sort_by_key(xp.asarray([3, 1, 0, 3, 0, 2, 5, 1]), num_keys=6),
    ),
    "compact": lambda store: store.compact(),
    "compact a part": lambda store: store.compact(4),
    "remove": lambda store: store.remove(3),
    "replace rows": _replace,
    "clear": lambda store: store.clear(),
    "restore": lambda store: store.restore(store.snapshot()),
}


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("operation", list(OPERATIONS))
def test_every_operation_leaves_the_markers_of_a_store_with_ids(operation, dtype):
    stores = [make_store(track_ids=tracked, dtype=dtype) for tracked in (True, False)]
    for store in stores:
        kill(store, 2, 5)
        OPERATIONS[operation](store)
        store.add(*some_markers(3, first=200.0))
    with_ids, without = stores
    assert (without.length, without.capacity) == (with_ids.length, with_ids.capacity)
    for name in FIELDS:  # the whole storage, free columns included
        assert np.array_equal(
            host(getattr(without, name)), host(getattr(with_ids, name))
        ), name
    assert not without.tracks_ids and with_ids.tracks_ids
    # what the store hands out is not used up by markers without ids
    assert without.id_allocator.next_id == 0


def test_a_sort_without_ids_passes_the_sentinels_to_one_kernel(monkeypatch):
    if xp.get_backend() != "numpy":
        pytest.skip("the kernel reorders host storage only")
    import mpiparticles.store as store_module

    original, calls = store_module.SORT_ROWS, []

    def recording(positions, velocities, weights, ids, extra, order):
        calls.append((positions.dtype, ids.shape, extra.shape))
        original(positions, velocities, weights, ids, extra, order)

    monkeypatch.setattr(store_module, "SORT_ROWS", recording)
    store = make_store(8, track_ids=False, dtype=np.float32)
    store.sort_by_key(xp.asarray(np.arange(8)[::-1].copy()), num_keys=8)
    assert calls == [(np.dtype(np.float32), (1,), (1, 1))]


def test_there_are_no_ids_to_read_or_to_give():
    store = make_store(track_ids=False)
    assert store.add(*some_markers(2)) is None
    for read in (lambda: store.ids, store.active_ids):
        with pytest.raises(RuntimeError, match="track_ids"):
            read()
    with pytest.raises(ValueError, match="keeps none"):
        store.add(*some_markers(2), ids=xp.asarray([4, 5]))
    with pytest.raises(ValueError, match="keeps none"):
        store.replace_rows(xp.asarray([0, 1]), *some_markers(2), xp.asarray([4, 5]))
    assert store.length == 10  # nothing was added by the refused calls
    with pytest.raises(ValueError, match="needs the ids"):
        make_store(track_ids=True).replace_rows(xp.asarray([0, 1]), *some_markers(2))


@pytest.mark.parametrize("count", [0, 8])
def test_ids_turned_on_later_are_new_and_stay(count):
    store = make_store(count, track_ids=False)
    store.id_allocator = IdAllocator(1, 3, next_id=7)
    if count:
        kill(store, *range(count))  # dead rows count too: they are still stored
    store.track_ids()
    ids = host(store.ids[: store.length]).tolist()
    assert ids == [7 + 3 * i for i in range(count)]
    assert not host(store.ids[store.length :]).any()
    store.track_ids()
    assert host(store.ids[: store.length]).tolist() == ids
    added = host(store.add(*some_markers(2))).tolist()
    assert added == [7 + 3 * (count + i) for i in range(2)]
    # dropped and turned on again: none is given twice
    store.track_ids(False)
    assert not store.tracks_ids
    store.track_ids()
    assert min(host(store.ids[: store.length]).tolist()) > max(added)


def test_a_snapshot_crosses_between_stores_with_and_without_ids():
    with_ids, without = make_store(track_ids=True), make_store(track_ids=False)
    assert without.snapshot().ids is None

    without.restore(with_ids.snapshot())
    assert not without.tracks_ids and without.length == 8
    without.track_ids()  # above the ids of the snapshot
    assert host(without.ids[:8]).tolist() == list(range(8, 16))

    with_ids.restore(make_store(5, track_ids=False).snapshot())
    assert with_ids.tracks_ids and with_ids.length == 5
    assert host(with_ids.ids[:5]).tolist() == list(range(8, 13))
    assert not host(with_ids.ids[5:]).any()


def test_an_empty_store_without_ids_sorts_and_compacts():
    store = make_store(0, track_ids=False)
    store.sort_by_key(xp.zeros(0, dtype=xp.int64), num_keys=4)
    store.compact()
    assert store.length == 0
