"""The remembered number of alive markers agrees with the flags after every call."""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest

from mpiparticles import (
    BoxDecomposition,
    IdAllocator,
    ParticleStore,
    keep_owned,
    migrate,
)
from mpiparticles.exchange import _place_arrivals

N = 12


def host(array):
    return np.asarray(xp.to_numpy(array))


def filled(dead=(), n: int = N, known: bool = True) -> ParticleStore:
    """A store of ``n`` markers with the rows ``dead`` marked dead, its count known or not."""
    store = ParticleStore(1, 1, capacity=n)
    x = xp.arange(n, dtype=float)
    store.add(x[None], -x[None], weights=x + 1.0)
    if len(dead):
        store.deactivate(xp.asarray(np.isin(np.arange(n), dead)))
    if known:
        assert store.num_alive == n - len(dead)
    return store


def check(store: ParticleStore) -> None:
    """Hold the count and what depends on it against the flags themselves."""
    # not through `store.alive`, which would turn the remembering off
    flags = host(store._alive)
    alive = np.flatnonzero(flags[: store.length])
    assert not flags[store.length :].any()
    assert store._known_alive in (None, alive.size)
    for _ in range(2):  # counted, then remembered
        assert host(store.active_weights()).tolist() == (
            host(store.weights)[alive].tolist()
        )
        assert host(store.active_positions()).tolist() == (
            host(store.positions)[:, alive].tolist()
        )
        assert store.num_alive == alive.size


def keys(store: ParticleStore):
    return xp.asarray(np.arange(store.length)[::-1] % 5)


def one_rank() -> BoxDecomposition:
    return BoxDecomposition(None, [0.0], [6.0], [1])


class LowerPart(BoxDecomposition):
    """One rank that owns only the positions below 6."""

    def owned_mask(self, positions):
        return positions[0] < 6.0


def lower_part() -> LowerPart:
    return LowerPart(None, [0.0], [6.0], [1])


def arrive(store: ParticleStore, leaving: list[int], count: int) -> None:
    rows = xp.asarray(np.arange(3.0 * count).reshape(count, 3) + 50.0)
    ids = xp.asarray(np.arange(count, dtype=np.int64) + 500)
    _place_arrivals(store, xp.asarray(np.array(leaving, dtype=np.int64)), rows, ids)


def replace(store: ParticleStore, rows: list[int]) -> None:
    values = xp.ones((1, len(rows)))
    ids = xp.asarray(np.arange(len(rows)) + 700)
    store.replace_rows(xp.asarray(np.array(rows)), values, values, values[0], ids)


#: Each call, and whether the count is still known after it from a store without dead
#: markers and from one with (rows 1 and 4), None where the call finds it out itself.
CALLS = {
    "add": (lambda s: s.add(xp.ones((1, 3)), xp.ones((1, 3))), True, True),
    "add none": (lambda s: s.add(xp.ones((1, 0)), xp.ones((1, 0))), True, True),
    "reserve": (lambda s: s.reserve(100), True, True),
    "deactivate": (lambda s: s.deactivate(xp.arange(s.length) < 5), False, False),
    "remove a dead or alive": (lambda s: s.remove(1), True, False),
    "remove the last": (lambda s: s.remove(s.length - 1), True, False),
    "replace_rows": (lambda s: replace(s, [1, 2]), True, False),
    "compact": (lambda s: s.compact(), True, True),
    "compact from 2": (lambda s: s.compact(2), True, True),
    "compact_if_needed": (lambda s: s.compact_if_needed(0.0), True, True),
    "clear": (lambda s: s.clear(), True, True),
    "sort": (lambda s: s.sort_by_key(keys(s)), True, True),
    "sort by a float": (lambda s: s.sort_by_key(keys(s) * 1.0), True, True),
    "counting sort": (lambda s: s.sort_by_key(keys(s), num_keys=5), True, True),
    "restore": (lambda s: s.restore(filled([0, 3, 7], 9).snapshot()), False, False),
    "track_ids": (lambda s: s.track_ids(False), True, True),
    "keep_owned": (lambda s: keep_owned(s, lower_part()), True, True),
    "keep_owned from 3": (lambda s: keep_owned(s, lower_part(), 3), False, False),
    "as many arrive": (lambda s: arrive(s, [0, 5], 2), True, True),
    "fewer arrive": (lambda s: arrive(s, [0, 5, 7], 1), True, True),
    "more arrive": (lambda s: arrive(s, [0], 3), True, True),
    "all leave": (
        lambda s: arrive(s, np.flatnonzero(host(s._alive[: s.length])).tolist(), 0),
        True,
        True,
    ),
    "set_active_weights": (
        lambda s: s.set_active_weights(xp.arange(s.num_alive) + 9.0),
        True,
        True,
    ),
    "marker view": (lambda s: s.as_marker_set().positions, True, True),
}


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("dead", [(), (1, 4)])
@pytest.mark.parametrize("name", CALLS)
def test_the_count_follows_every_call(name, dead, known) -> None:
    call, from_full, from_dead = CALLS[name]
    store = filled(dead, known=known)
    call(store)
    if known:
        assert (store._known_alive is not None) == (from_dead if dead else from_full)
    check(store)


@pytest.mark.parametrize("dead", [(), (1, 4)])
@pytest.mark.parametrize("name", CALLS)
def test_a_write_through_an_old_reference_is_counted(name, dead) -> None:
    """Flags read before a call and written after it: seen, or on old storage and harmless."""
    call = CALLS[name][0]
    store = filled(dead)
    flags = store.alive
    call(store)
    before = store.num_alive
    row = 2
    was_alive = store.length > row and bool(host(store._alive)[row])
    flags[row] = False
    held = store._alive is flags
    assert held == (name not in ("reserve", "add", "more arrive"))
    assert store.num_alive == before - int(held and was_alive)
    assert store.active_weights().shape == (store.num_alive,)
    store.compact()
    assert store.length == before - int(held and was_alive)


def test_random_calls_keep_the_count() -> None:
    rng = np.random.default_rng(3)
    names = [n for n in CALLS if n not in ("track_ids", "clear")]
    for _ in range(40):
        store = filled(n=30)
        done = []
        for name in rng.choice(names, 12):
            if store.length < 8 or not host(store._alive[:8]).all():
                store.compact()
                store.add(xp.ones((1, 9)), xp.ones((1, 9)))
            CALLS[name][0](store)
            done.append(str(name))
            flags = host(store._alive[: store.length])
            assert store._known_alive in (None, flags.sum()), done
            assert store.num_alive == flags.sum(), done
            assert store.active_ids().shape == (flags.sum(),), done


@pytest.mark.parametrize("name", ["sort", "counting sort", "compact"])
def test_one_look_at_the_flags_is_enough(name) -> None:
    """A sort and a compaction leave a known count, and then no mask is needed."""
    for dead in ((), (1, 4)):
        store = filled(dead)
        store.deactivate(xp.zeros(N, dtype=bool))
        assert store._known_alive is None
        CALLS[name][0](store)
        assert store._known_alive == N - len(dead) == store.length
        assert store._dead_mask() is None
    store.deactivate(xp.arange(store.length) == 1)
    assert store._dead_mask() is not None


def test_the_flags_are_shared_until_the_storage_is_replaced() -> None:
    store = filled()
    assert store._known_alive == N
    flags = store.alive
    flags[3] = False
    assert store.num_alive == N - 1 and store._known_alive is None
    store.sort_by_key(keys(store))  # the same storage: `flags` still writes to it
    assert store._known_alive is None
    flags[0] = False
    assert store.num_alive == N - 2
    store.reserve(4 * N)
    flags[:] = False  # the old storage
    assert store.num_alive == N - 2 == store._known_alive


def test_setters_write_the_alive_rows_only() -> None:
    for dead in ((), (1, 4)):
        store = filled(dead)
        alive = np.setdiff1d(np.arange(N), dead)
        new = xp.asarray(np.arange(alive.size) + 0.5)
        store.set_active_positions(new[None])
        store.set_active_velocities(2 * new[None])
        store.set_active_weights(3 * new)
        assert host(store.positions)[0, alive].tolist() == host(new).tolist()
        assert host(store.velocities)[0, alive].tolist() == host(2 * new).tolist()
        assert host(store.weights)[alive].tolist() == host(3 * new).tolist()
        for row in dead:
            assert host(store.positions)[0, row] == row
            assert host(store.weights)[row] == row + 1.0
        with pytest.raises(ValueError):
            store.set_active_weights(xp.ones(alive.size + 1))


def test_migrate_on_one_rank_skips_the_exchange(monkeypatch) -> None:
    import mpiparticles.exchange as exchange

    def refuse(*args, **kwargs):
        raise AssertionError("one rank without leavers has nothing to exchange")

    monkeypatch.setattr(exchange.mpa, "migrate", refuse)
    store = ParticleStore(1, 1, id_allocator=IdAllocator())
    assert migrate(store, one_rank()) == (0, 0)
    store.add(xp.asarray([[1.0, 2.0]]), xp.zeros((1, 2)))
    assert migrate(store, one_rank()) == (0, 0)
    assert exchange.migrate_all((store, filled(n=3)), one_rank()) == [(0, 0)] * 2


FAKE = """
from cunumpy.kernel_testing import fake_cupy_session
with fake_cupy_session():
    import cunumpy as xp
    import numpy as np
    from mpiparticles.tests import test_alive_count as t
    for name in t.CALLS:
        for dead in ((), (1, 4)):
            for known in (True, False):
                t.test_the_count_follows_every_call(name, dead, known)
            t.test_a_write_through_an_old_reference_is_counted(name, dead)
    t.test_random_calls_keep_the_count()
    for name in ("sort", "counting sort", "compact"):
        t.test_one_look_at_the_flags_is_enough(name)
    t.test_the_flags_are_shared_until_the_storage_is_replaced()
    t.test_setters_write_the_alive_rows_only()
    store = t.filled()
    assert xp.is_gpu(store._alive)
    with xp.profiling.count_transfers() as transfers:
        x = store.active_positions()
        store.set_active_positions(x)
        store.compact()
        store.active_weights()
        assert store.num_alive == t.N
    assert transfers.to_host == 0 and transfers.syncs == 0, transfers.report()
    print("ALIVE_COUNT_OK")
"""


def test_the_count_on_cupy_arrays() -> None:
    from cunumpy.kernel_testing import run_in_fake_cupy_subprocess

    result = run_in_fake_cupy_subprocess(FAKE)
    assert "ALIVE_COUNT_OK" in (getattr(result, "stdout", result) or "")
