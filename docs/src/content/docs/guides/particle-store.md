---
title: Particle store
description: Component-major marker storage with growth, compaction, sorting, checkpoints, a marker-major view and GPU arrays.
sidebar:
  order: 1
---

`ParticleStore(ndim, nvel, *, capacity=16, dtype=float64, track_ids=True, extra=())` holds the markers of one rank. All
arrays are made through `cunumpy`, so they are NumPy arrays on the CPU and CuPy arrays on a GPU.

| Accessor     | Shape                 | Content                                   |
| ------------ | --------------------- | ----------------------------------------- |
| `positions`  | `(ndim, capacity)`    | component-major positions                 |
| `velocities` | `(nvel, capacity)`    | component-major velocities (`nvel >= ndim`) |
| `weights`    | `(capacity,)`         | weights, 1 for unused columns             |
| `alive`      | `(capacity,)` bool    | whether a column holds a live marker      |
| `ids`        | `(capacity,)` int64   | stable marker ids (not with `track_ids=False`, see [Ids](/mpiparticles/guides/ids/)) |
| `extra(name)` | `(capacity,)`        | an extra column named at the start, 0 for unused columns |

The accessors return the full-capacity arrays; the first `length` columns (the high-water mark)
are in use, `num_alive` of them alive. Kernels take strided in-place views of
`positions[:, :length]` and friends.

## Growth

`add` appends alive markers (positions `(ndim, n)`, velocities `(nvel, n)`, optional weights
and ids) and returns their ids (`None` in a store without ids). When the capacity is exceeded the storage grows by a quarter,
which allocates new arrays: **views taken earlier go stale**. Call `reserve(n)` once before
taking views for a push, and take the views again after any `add`, `reserve`, `restore` or `migrate`.
Storage never reallocates during a push.

## Extra columns

A store can carry more values per marker, in its dtype and on its device: name them when making it,
and give a value for each of them with every `add` and `replace_rows` (an array or one number).

```python
store = ParticleStore(ndim=1, nvel=3, extra=("log_f",))
store.add(positions, velocities, weights, extra={"log_f": log_f})
store.extra("log_f")[: store.length]  # a view of the stored rows
store.active_extra("log_f")  # a copy for the alive markers
```

The values follow their marker through sorting, compaction, snapshots and migration. A missing or
unknown name raises `ValueError`: no marker gets a value nobody chose. So the marker sources and
`MarkerView.add`, which give none, do not work with such a store. `restore` takes only a snapshot
with the same columns. A store without extra columns stores and sends nothing more. The
[delta-f weights](/mpiparticles/tutorials/delta-f-markers/) use such a column.

## Dead markers and compaction

`deactivate(mask)` marks columns dead (`mask` covers `[:length]`); they keep their data and stay
in storage, so loops over `[:length]` keep working. `compact()` moves the alive markers to the front
in their original order in one compiled C++ `compact_rows` call (and returns at once when none is
dead). `compact_if_needed(max_dead_fraction=0.25)` compacts once the dead fraction
exceeds the limit and returns whether it did. The store never compacts by itself, so the caller
decides when views may move. `remove(index)` removes one column and `clear()` empties the store.

## Sorting

`sort_by_key(keys)` takes one integer key per stored column (for example the cell index), reorders
all fields by it with a stable sort and drops the dead markers. Ids move as int64 and are never
viewed as floats.

When the keys are cell indices, pass their number: `starts = store.sort_by_key(keys, num_keys=...)`
sorts with a counting sort, O(markers + keys), and returns where each key starts (the markers
with key `k` are the columns `starts[k]:starts[k + 1]`). An alive key outside
`0 .. num_keys - 1` raises `ValueError`; the keys of dead markers are ignored. Without
`num_keys`, a dense non-negative host key range picks the counting sort automatically;
otherwise the general stable radix argsort runs (cunumpy's compiled host kernel on NumPy,
or the GPU radix sort on CuPy).

On the host, one compiled `sort_rows` call reorders every field in place: positions,
velocities, weights, ids and all extra rows, on the OpenMP threads. A sort that leaves the
capacity above twice the length gives storage back. Take the views again after a sort.

On a GPU the fields are reordered in place too, one row at a time through a scratch row of at most
8 bytes per marker. `ParticleStore(..., double_buffer=True)` writes them into a second set of the
arrays instead and swaps the two:

```python
store = ParticleStore(ndim=2, nvel=3, double_buffer=True)
```

- **It is faster for many markers.** On an RTX PRO 4000 laptop GPU a sort by cell of 4 million
  markers in 2D took 2.70 instead of 3.16 ms, one of 1 million 0.50 instead of 0.52 ms in 2D and
  0.61 ms either way in 3D.
- **It takes twice the marker memory** from the first sort on (the flags `alive` are not doubled).
- **Every sort makes earlier views stale**, not only one that shrinks the storage: a view of
  `positions`, `velocities`, `weights`, `ids` or an extra column then shows the old order, what is
  written into it is lost, and the next sort overwrites it. Views of `alive` stay valid.

It is off by default and has no effect on NumPy storage.

## Alive markers

`active_positions()`, `active_velocities()`, `active_weights()` and `active_ids()` return copies of
the alive markers (a direct contiguous copy when all markers are alive, a boolean-mask copy when
some are dead). Large host copies reuse a 1 MiB-rounded buffer once every view of an earlier copy
is gone (at most four kept), so repeated calls avoid fresh page faults while each returned array
stays independent; `set_active_positions`, `set_active_velocities` and `set_active_weights` write
them back.

`num_alive` is remembered between the calls that change it. The flags of `store.alive` may be written
directly, which the store cannot see: once `store.alive` was read, the store counts the flags wherever
it needs their number, until its storage is replaced (`reserve`, a sort that shrinks it). On a GPU
every count waits for the device, so a loop that stays there uses `num_alive`, `deactivate` and the
`active_*` methods and leaves `store.alive` alone.

```python
store.deactivate(lost)  # the store knows that the number changes
flags = store.alive  # from here on it counts
```

## Checkpoints

`snapshot()` returns a `StoreSnapshot`: a copy of every column in use, alive or dead, and the id
counter. `restore(snapshot)` puts it back, growing the storage if needed. Whether ids are kept is the
store's own setting: a store without ids ignores those of the snapshot, and one with ids gives new
ones to the markers of a snapshot that has none.

```python
snapshot = store.snapshot()
# ... a trial step that may be rejected ...
store.restore(snapshot)
```

## Marker-major view

`store.as_marker_set()` returns a `MarkerView`: the same storage with one row per marker. It satisfies
[plasmacoll](https://github.com/max-models/plasmacoll)'s `MarkerSet` protocol, so a collision operator can work
on a store (mpiparticles does not import plasmacoll).

| Member                                | Shape or arguments                  | Effect                                    |
| ------------------------------------- | ----------------------------------- | ----------------------------------------- |
| `positions`                           | `(N, ndim)`                         | transposed view of the storage            |
| `velocities`                          | `(N, nvel)`                         | transposed view of the storage            |
| `weights`                             | `(N,)`                              | view of the storage                       |
| `remove(mask)`                        | bool mask `(N,)`                    | removes the flagged markers and compacts  |
| `add(positions, velocities, weights)` | `(n, ndim)`, `(n, nvel)`, `(n,)`    | appends markers, copied into the storage  |

The arrays are not copies: what is written into them lands in the store.

```python
import cunumpy as xp
from mpiparticles import ParticleStore

store = ParticleStore(ndim=1, nvel=3)
store.add(xp.asarray([[0.1, 0.5, 0.9]]), xp.zeros((3, 3)))

markers = store.as_marker_set()
velocities = markers.velocities  # (3, 3)
velocities[:, 0] += 2.0  # store.velocities[0, :3] is now 2

markers.remove(xp.asarray([False, True, False]))
markers.add(xp.asarray([[0.7]]), xp.zeros((1, 3)), xp.ones(1))
velocities = markers.velocities  # read it again: the markers have moved
```

- **Read the properties again after `add` or `remove`.** Both can move markers or allocate new storage,
  and an array taken before then shows other markers or none of the store's.
- **The view has no dead markers.** When some were deactivated, the next access to the view compacts the
  store. The columns move then, also for views of `store.positions` taken earlier.

## GPU arrays

Select the backend of `cunumpy` before making the store; the calls stay the same:

```python
import cunumpy as xp

xp.set_backend("cupy", strict=True)  # or CUNUMPY_BACKEND=cupy in the environment
```

A store allocates its arrays on the backend selected at that moment. Keep that backend selected while
the store is used, because its methods make their temporary arrays there too.

| Operation                       | NumPy                          | CuPy                                        |
| ------------------------------- | ------------------------------ | ------------------------------------------- |
| `compact`                       | compiled kernel, in place      | boolean selection on the GPU                |
| `sort_by_key(keys)`             | compiled radix argsort + one `sort_rows` pass (dense key range: counting sort) | radix sort on the GPU |
| `sort_by_key(keys, num_keys=n)` | compiled counting sort + `sort_rows` | radix sort with the narrowest key type      |
| a sort with `double_buffer=True` | as without it                 | swaps two sets of the arrays, twice the memory |
| `starts` of the sort            | NumPy array                    | NumPy array, copied from the GPU            |
| `num_alive`                     | remembered, or counts `alive`  | the same; a count waits for the GPU         |

:::note[How far this is tested]
The CI has no GPU: it runs the sorts on a stand-in for CuPy that computes on the CPU. On one NVIDIA GPU
(RTX PRO 4000 laptop, CuPy 14.3, one rank) the sorts, `compact`, `snapshot`, `restore` and the
marker-major view gave the same arrays as on NumPy, in float64 and float32, for 400,000 markers.
:::
