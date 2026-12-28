---
title: Decomposition and migration
description: The Decomposition protocol, the BoxDecomposition reference, and what migrate sends between ranks.
sidebar:
  order: 3
---

## The Decomposition protocol

`migrate` needs to know which rank owns a position. Anything with these members will do:

| Member                 | Meaning                                                          |
| ---------------------- | ---------------------------------------------------------------- |
| `comm`, `rank`, `size` | the communicator whose ranks own the subdomains                  |
| `owners(positions)`    | owning rank of every column of an `(ndim, n)` array, an int array |
| `owned_mask(positions)`| bool array: which columns this rank owns                         |
| `neighbours` (optional)| the ranks whose subdomains touch this one, a tuple of ints       |

Both lookups take backend arrays (NumPy or CuPy) and must follow the same rule:
`owned_mask(x)[i]` is true exactly when `owners(x)[i] == rank`. Every position, also one outside the
domain, needs an owner. `owned_mask` is the cheap test run on every marker; `owners` is only evaluated
for the markers that failed it.

## BoxDecomposition

`BoxDecomposition(comm, lower, upper, proc_sizes, periodic=False)` splits a box into equal blocks,
one per rank, with ranks in row-major order (`numpy.unravel_index(rank, proc_sizes)`, the last axis
fastest). The lookup is vectorised (`searchsorted`). It is a reference implementation for tests and
examples; a code with its own decomposition writes a small adapter.

Out-of-range rule:

- A non-periodic axis clips: a position below `lower` belongs to the first block, and a position at or
  above `upper` to the last block (so `value == upper` is in the last block).
- A periodic axis first wraps the position into `[lower, upper)`; `upper` itself wraps to `lower`.
- A block edge belongs to the block above it.

## migrate

```python
sent, received = migrate(store, decomposition)
```

`migrate` is collective: every rank of `decomposition.comm` calls it, also a rank with nothing to
send. It

1. selects the leavers (alive markers not owned by this rank) with `owned_mask`;
2. looks up `owners` for the leavers only;
3. sends only the leavers with `mpiarray.migrate`: one float matrix with a
   `(position, velocity, weight)` row per marker, the ids in its last column (two columns for
   float32) as their raw int64 bits, so one `Alltoallv` carries markers and ids and the ids
   stay exact above `2**53`. Stores without ids (`track_ids=False`) send no id column.
   The [extra columns](/mpiparticles/guides/particle-store/#extra-columns) of the store go along; they must be
   the same on every rank. When the decomposition has `neighbours` (`BoxDecomposition` has),
   a rank exchanges with those ranks only, so the cost does not grow with the number of
   ranks; in a step where a marker goes farther than a neighbour on any rank, every rank takes
   the all-rank path for that step;
4. marks the leavers dead locally (the next `compact` drops them) and appends the arrivals,
   keeping their ids.

It returns the number of markers sent and received by this rank. With one rank it validates the
stores and any leaver mask, sends nothing and returns `(0, 0)` without an MPI call (a supplied
mask returns at once; without one the ownership check still runs). Because new markers are
appended, the storage may grow; take views again afterwards. `compact()` moves only the rows after
dead ones and returns at once when every row is alive.

With `leavers=mask` (a bool array over the stored rows, as the push kernels write), the migration
takes the rows to send from the mask instead of testing every marker with `owned_mask`; dead
markers are never sent, whatever the mask says. On CuPy arrays the leaver indices, the packed rows,
the destination permutation and the placing of the arrivals stay on the device; only the per-rank
counts and the scalar id counter update reach the host (see `mpiarray.migrate` for the MPI buffer
handling). A mask of the wrong shape or dtype, or a wrong number of masks in `migrate_all`, raises
`ValueError` on every rank, including on a single rank.

`leavers` can also be the rows themselves, integers in increasing order. An empty array says that no
marker left, for a species that did not move: the migration then does not read its markers at all,
and the rank still takes part in the exchange.

### Several stores in one exchange

```python
counts = migrate_all([electrons, ions], decomposition)  # [(sent, received), ...]
```

A model with several species migrates them all in one collective: the ranks wait for the
slowest one once per step instead of once per species. The stores need the same `ndim` and dtype;
their velocity counts and extra columns may differ (the rows are padded to the largest), and a tag column (before
the id columns) says which store a row belongs to. The id columns are there when at least one of the
stores keeps ids. Every rank passes its stores in the same order.

`keep_owned(store, decomposition)` is not collective: it drops the markers this rank does not own,
for markers that every rank loaded from the same global description.

## Global helpers

- `global_count(store, comm)` is the number of alive markers over all ranks (collective).
- `gather_columns(array, comm, root=0)` concatenates the `(ncomp, n)` or `(n,)` arrays of all ranks along
  the marker axis into a host NumPy array on `root` (`root=None` gives it to every rank), for checks
  and output.

Both do nothing but local work when `comm` is `None` or has one rank.
