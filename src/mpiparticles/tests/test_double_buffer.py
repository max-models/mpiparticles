"""The sort that swaps two sets of the marker arrays, against the one in place."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import cunumpy as xp
import numpy as np
import pytest

from mpiparticles import ParticleStore
from mpiparticles.tests.test_device_exchange import has_gpu

#: What the stores of the random sequences look like.
KINDS = {
    "float64": {},
    "float32": {"dtype": np.float32},
    "extra columns": {"extra": ("a", "b")},
    "float32, no ids, extra": {
        "dtype": np.float32,
        "track_ids": False,
        "extra": ("a",),
    },
    "no ids": {"track_ids": False},
}


def host(array) -> np.ndarray:
    return np.asarray(xp.to_numpy(array))


def append(store: ParticleStore, count: int, first: int = 1) -> None:
    index = np.arange(first, first + count, dtype=float)
    store.add(
        xp.asarray(np.stack([index, index + 0.5])),
        xp.asarray(np.stack([-index, -index - 0.25, -index - 0.5])),
        xp.asarray(index + 2.0),
        extra={
            name: xp.asarray(index * (k + 3))
            for k, name in enumerate(store.extra_names)
        },
    )


def make(count: int, *, double_buffer: bool, capacity: int = 16, **kind):
    """A store of ``count`` markers with values that name their marker."""
    store = ParticleStore(2, 3, capacity=capacity, double_buffer=double_buffer, **kind)
    append(store, count)
    return store


def assert_same_storage(one: ParticleStore, two: ParticleStore) -> None:
    """The same markers, and the same unused columns behind them."""
    assert (one.length, one.capacity) == (two.length, two.capacity)
    assert one.num_alive == two.num_alive
    for a, b in zip(one._fields(), two._fields(), strict=True):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(host(a), host(b))


def random_call(rng: np.random.Generator, length: int, snapshot):
    """A call that changes a store, to be made on both, and its name."""
    name = str(
        rng.choice(
            ["sort", "sort", "sort", "counting sort", "float sort", "add", "deactivate"]
            + ["compact", "remove", "reserve", "track_ids", "restore", "clear"]
        )
    )
    keys = rng.integers(-3, 9, length)
    dead = rng.random(length) < rng.choice([0.05, 0.4, 0.8])
    count, row = int(rng.integers(1, 30)), int(rng.integers(0, max(length, 1)))
    calls = {
        "sort": lambda s: s.sort_by_key(xp.asarray(keys)),
        "counting sort": lambda s: s.sort_by_key(xp.asarray(keys + 3), num_keys=12),
        "float sort": lambda s: s.sort_by_key(xp.asarray(keys * 0.5)),
        "add": lambda s: append(s, count, 1000 + row),
        "deactivate": lambda s: s.deactivate(xp.asarray(dead)),
        "compact": lambda s: s.compact(),
        "remove": lambda s: s.remove(row) if length else None,
        "reserve": lambda s: s.reserve(length + 3 * count),
        "track_ids": lambda s: s.track_ids(not s.tracks_ids),
        "restore": lambda s: s.restore(snapshot),
        "clear": lambda s: s.clear() if row % 3 == 0 else None,
    }
    return name, calls[name]


@pytest.mark.parametrize("kind", KINDS)
def test_any_sequence_of_calls_gives_the_same_storage(kind) -> None:
    rng = np.random.default_rng(7)
    swaps = 0
    for _ in range(12):
        count = int(rng.integers(1, 60))
        stores = [
            make(count, double_buffer=double, **KINDS[kind]) for double in (False, True)
        ]
        snapshot = stores[0].snapshot()
        for _ in range(25):
            name, call = random_call(rng, stores[0].length, snapshot)
            before = stores[1]._positions
            results = [call(store) for store in stores]
            swaps += name.endswith("sort") and stores[1]._positions is not before
            if results[0] is not None:
                np.testing.assert_array_equal(host(results[0]), host(results[1]))
            assert_same_storage(*stores)
    # on a device about 100 of the 300 calls swap; a shrinking sort on the host rebinds too
    assert swaps > 50 or xp.get_backend() == "numpy"


def test_rows_of_a_longer_state_do_not_come_back() -> None:
    """The second set still holds 40 markers when a sort of 25 swaps it in."""
    stores = [make(40, double_buffer=double) for double in (False, True)]
    for store in stores:
        keys = np.arange(40)[::-1].copy()
        store.sort_by_key(xp.asarray(keys))
        store.deactivate(xp.asarray(keys < 15))
        store.compact()
        store.sort_by_key(xp.asarray(keys[:25]))
        assert store.length == 25 and store.capacity == 40
        assert not host(store.positions[:, 25:]).any()
        assert (host(store.weights[25:]) == 1.0).all()
    assert_same_storage(*stores)


@pytest.mark.parametrize("double_buffer", [False, True])
def test_which_views_a_sort_makes_stale(double_buffer) -> None:
    device = xp.get_backend() != "numpy"
    store = make(20, double_buffer=double_buffer, capacity=20)
    view, alive = store.positions[:, :20], store.alive
    old = host(view).copy()
    store.sort_by_key(xp.asarray(np.arange(20)[::-1].copy()))
    if device and double_buffer:
        np.testing.assert_array_equal(host(view), old)
        view[0, 0] = -99.0  # lost
        assert host(store.positions)[0, 0] == old[0, -1]
    else:
        np.testing.assert_array_equal(host(view), old[:, ::-1])
        view[0, 0] = -99.0
        assert host(store.positions)[0, 0] == -99.0
    alive[3] = False  # the flags are not swapped
    assert store.num_alive == 19


def test_the_second_set_exists_only_where_it_is_used() -> None:
    device = xp.get_backend() != "numpy"
    assert not ParticleStore(1, 1).double_buffer
    plain, double = (make(30, double_buffer=double) for double in (False, True))
    assert double.double_buffer
    keys = xp.asarray(np.arange(30))
    assert double._spare is None  # made by the first sort
    for store in (plain, double):
        store.sort_by_key(keys)
    assert plain._spare is None
    assert (double._spare is not None) == device
    double.track_ids(False)
    assert double._spare is None
    double.sort_by_key(keys)
    double.reserve(100)
    assert double._spare is None
    double.deactivate(keys > 20)
    double.sort_by_key(keys)  # 21 markers in 100 columns: shrinks
    assert double.capacity == 27 and double._spare is None
    double.deactivate(keys[:21] >= 0)
    double.sort_by_key(keys[:21])
    double.sort_by_key(keys[:0])
    assert double.length == 0 and double._spare is None


def test_a_growing_store_never_holds_three_sets(monkeypatch) -> None:
    store = make(30, double_buffer=True)
    store.sort_by_key(xp.asarray(np.arange(30)))
    new, seen = store._new_marker_fields, []

    def recording(capacity):
        seen.append(store._spare)
        return new(capacity)

    monkeypatch.setattr(store, "_new_marker_fields", recording)
    store.reserve(100)
    assert seen == [None]


@pytest.mark.parametrize("gpu", [False, True], ids=["fake CuPy", "GPU"])
def test_on_a_device(gpu) -> None:
    """This file again, with the stores on the (emulated) GPU."""
    if xp.get_backend() != "numpy":
        pytest.skip("already on a device")
    if gpu and not has_gpu():
        pytest.skip("needs CuPy and a GPU")
    source = Path(__file__).resolve().parents[2]
    path = os.pathsep.join(
        filter(None, [str(source), os.environ.get("PYTHONPATH", "")])
    )
    env = {**os.environ, "CUNUMPY_BACKEND": "cupy", "PYTHONPATH": path}
    env.pop("CUNUMPY_FAKE_CUPY", None)
    if not gpu:
        env["CUNUMPY_FAKE_CUPY"] = "1"
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    result = subprocess.run(
        [*command, __file__, "-k", "not on_a_device"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # 5 kinds, 1 tail, 2 views, 2 on the second set
    assert "10 passed" in result.stdout, result.stdout
