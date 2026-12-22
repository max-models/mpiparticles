---
title: Ids
description: Globally unique int64 marker ids with a rank stride, independent of the decomposition.
sidebar:
  order: 2
---

Every marker has an int64 id that never changes, also when the marker migrates. `IdAllocator(rank,
size)` gives rank `r` of `n` the ids `r, r + n, r + 2n, ...`, so ids are unique across ranks without
communication.

```python
from mpiparticles import IdAllocator, ParticleStore

store = ParticleStore(2, 3, id_allocator=IdAllocator(rank=1, size=4))
```

The rank and size are arguments, not read from the decomposition. When every rank holds its own copy
of the grid (a decomposition on `COMM_SELF`, each rank then loads its own share of the markers), the
decomposition has one rank per process, but the ids must still differ from rank to rank: pass the rank
and size of the world communicator, or use `IdAllocator.from_comm(world)`. The default allocator is the
serial one (rank 0 of 1), which is only right on a single rank.

- `allocate(count)` returns `count` new ids as an int64 array.
- `advance_past(ids)` moves the counter above given ids. `ParticleStore.add(..., ids=...)` calls it,
  so arriving markers cannot collide with new ones.
- `next_id` is the next id to hand out; it is saved by `ParticleStore.snapshot()` and restored by `restore()`.

## Stores without ids

Most runs never read an id, and the id is 8 bytes per marker that every sort, compaction and
migration carries along. `ParticleStore(..., track_ids=False)` keeps none:

```python
store = ParticleStore(2, 3, track_ids=False)
store.add([[0.1, 0.2], [0.3, 0.4]], [[0.0, 0.0]] * 3)  # returns None: no ids
store.tracks_ids  # False
store.track_ids()  # from here on: the stored markers get new ids
store.ids[: store.length]  # array([0, 1])
```

- Reading `ids` or `active_ids()` of such a store raises `RuntimeError`, and `add(..., ids=...)`
  raises `ValueError`.
- `track_ids()` gives every stored marker the next id of the allocator and does nothing when the
  store has ids already, so whatever reads ids calls it once, when it is set up. The ids start
  there: a marker that was removed earlier never had one.
- Call it on every rank of a decomposition alike: the migration rows then have their id columns
  on every rank. `track_ids(False)` drops the ids again.

## Exact ids

Ids travel in the float migration rows as their raw int64 bits and are sorted as int64, so they
are exact above 2^53. `clear()` empties a store without resetting the counter: ids are never reused.
