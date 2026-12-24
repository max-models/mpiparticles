"""The extra per-marker columns of a store: each value stays with its marker."""

import cunumpy as xp
import numpy as np
import pytest

from mpiparticles import BoxDecomposition, ParticleStore, migrate


def host(array):
    return np.asarray(xp.to_numpy(array))


def values(count, first):
    label = xp.asarray(first + np.arange(count, dtype=float))
    return xp.zeros((1, count)), xp.zeros((2, count)), label


def add(store, count, first):
    positions, velocities, label = values(count, first)
    store.add(
        positions, velocities, label, extra={"other": 10 * label, "log_f": -label}
    )


def labelled(count, first=1.0, dtype=np.float64, track_ids=True):
    """A store whose marker of weight ``w`` has the extra values ``-w`` and ``10 w``."""
    store = ParticleStore(
        1, 2, dtype=dtype, track_ids=track_ids, extra=("log_f", "other")
    )
    add(store, count, first)
    return store


def check(store, expected=None):
    labels = host(store.active_weights())
    assert np.array_equal(host(store.active_extra("log_f")), -labels)
    assert np.array_equal(host(store.active_extra("other")), 10 * labels)
    if expected is not None:
        assert sorted(labels.tolist()) == sorted(expected)


@pytest.mark.parametrize("track_ids", [True, False])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_values_follow_their_markers_through_mixed_operations(dtype, track_ids):
    rng = np.random.default_rng(3)
    store = labelled(40, dtype=dtype, track_ids=track_ids)
    expected = set(range(1, 41))
    snapshot, saved = store.snapshot(), set(expected)
    first = 1000.0
    deco = BoxDecomposition(None, [0.0], [10.0], [1])
    for step in range(35):
        kind = step % 7
        length = store.length
        if kind == 0:
            add(store, 9, first)
            expected |= {first + k for k in range(9)}
            first += 9
        elif kind == 1:
            dead = rng.random(length) < 0.2
            alive = host(store.alive[:length])
            expected -= set(host(store.weights[:length])[dead & alive].tolist())
            store.deactivate(xp.asarray(dead))
        elif kind == 2:
            store.sort_by_key(xp.asarray(rng.integers(0, 7, length)), num_keys=7)
        elif kind == 3:
            rows = rng.choice(length, 4, replace=False)
            alive = host(store.alive[:length])[rows]
            expected -= set(host(store.weights[:length])[rows][alive].tolist())
            positions, velocities, label = values(4, first)
            ids = xp.asarray(10**6 + 4 * step + np.arange(4)) if track_ids else None
            store.replace_rows(
                xp.asarray(rows),
                positions,
                velocities,
                label,
                ids=ids,
                extra={"log_f": -label, "other": 10 * label},
            )
            expected |= {first + k for k in range(4)}
            first += 4
        elif kind == 4:
            store.sort_by_key(xp.asarray(rng.random(length)))
        elif kind == 5:
            store.deactivate(xp.asarray(np.arange(length) == 2))
            expected.discard(float(host(store.weights)[2]))
            store.compact()
        else:
            # a stale mask in a one-rank exchange packs, sends and places every column
            mask = np.zeros(length, dtype=bool)
            mask[::3] = True
            migrate(store, deco, leavers=xp.asarray(mask))
        check(store, expected)
    store.restore(snapshot)
    check(store, saved)
    store.remove(0)
    check(store)
    store.clear()
    assert not host(store.extra("log_f")).any()


def test_a_store_without_extra_columns_holds_nothing_more():
    store = ParticleStore(1, 2)
    assert store.extra_names == () and store.snapshot().extra == {}
    assert len(store._fields()) == 5
    with pytest.raises(KeyError, match="ParticleStore\\(extra="):
        store.extra("log_f")


def test_every_column_needs_its_values():
    store = labelled(3)
    positions, velocities, label = values(2, 50.0)
    with pytest.raises(ValueError, match="log_f.*other"):
        store.add(positions, velocities, label)
    with pytest.raises(ValueError, match="other"):
        store.add(positions, velocities, label, extra={"log_f": label})
    with pytest.raises(ValueError, match="no extra column.*wrong"):
        store.add(
            positions, velocities, label, extra={"log_f": 0, "other": 0, "wrong": 0}
        )
    with pytest.raises(ValueError, match="'other' must have shape"):
        store.add(positions, velocities, label, extra={"log_f": 0, "other": xp.ones(3)})
    with pytest.raises(ValueError, match="log_f"):
        store.replace_rows(
            xp.asarray([0, 1]), positions, velocities, label, ids=xp.asarray([7, 8])
        )
    # a refused call leaves the store as it was
    assert store.length == 3 and int(store.id_allocator.next_id) == 3
    check(store, {1.0, 2.0, 3.0})
    store.add(positions, velocities, label, extra={"log_f": -1.5, "other": 2})
    assert host(store.active_extra("log_f"))[-2:].tolist() == [-1.5, -1.5]


@pytest.mark.parametrize("names", [("a", "a"), ("",), ("weights",), ("ids",), (3,)])
def test_bad_names_are_refused(names):
    with pytest.raises(ValueError, match="extra column"):
        ParticleStore(1, 1, extra=names)


def test_a_single_string_is_refused():
    with pytest.raises(TypeError, match="sequence of names"):
        ParticleStore(1, 1, extra="log_f")


def test_a_snapshot_with_other_columns_is_refused():
    store = labelled(3)
    plain = ParticleStore(1, 2)
    plain.add(xp.zeros((1, 2)), xp.zeros((2, 2)))
    with pytest.raises(ValueError, match="log_f"):
        store.restore(plain.snapshot())
    with pytest.raises(ValueError, match="no extra column"):
        plain.restore(store.snapshot())
    check(store, {1.0, 2.0, 3.0})


def test_a_store_of_one_column_compacts():
    store = ParticleStore(1, 1, capacity=1)
    store.add(xp.zeros((1, 1)), xp.zeros((1, 1)))
    store.deactivate(xp.asarray([True]))
    store.compact()
    assert store.length == 0
