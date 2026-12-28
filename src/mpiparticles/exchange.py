"""Moving markers to the rank that owns them."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cunumpy as xp
import mpiarray as mpa
import numpy as np
import scope_profiler as sp

from mpiparticles._profiling import PROFILE_TAGS
from mpiparticles._types import Array
from mpiparticles.decomposition import Decomposition
from mpiparticles.store import ParticleStore


@sp.profile("mpiparticles.migrate.leavers", tags=PROFILE_TAGS)
def _leavers(
    store: ParticleStore, decomposition: Decomposition, start: int = 0
) -> Array:
    """Return the indices of the alive markers from row ``start`` on this rank does not own."""
    end = store.length
    if end <= start:
        return xp.zeros(0, dtype=xp.int64)
    owned = decomposition.owned_mask(store.positions[:, start:end])
    alive = store._alive[start:end]
    if type(store._positions) is np.ndarray and bool(alive.all()):
        leaving = xp.nonzero(~owned)[0]
    else:
        leaving = xp.nonzero(alive & ~owned)[0]
    return leaving + start if start else leaving


def _checked_mask(store: ParticleStore, mask: Array) -> Array:
    """Return ``mask``, a bool per stored row or the rows themselves, on the backend, or raise."""
    end = store.length
    mask = xp.asarray(mask)
    if mask.dtype.kind == "i" and mask.ndim == 1:
        if mask.shape[0] and not (
            0 <= int(mask[0])
            and int(mask[-1]) < end
            and bool((mask[1:] > mask[:-1]).all())
        ):
            raise ValueError(
                f"leaver rows must be increasing rows of the store, from 0 to {end - 1}"
            )
        return mask
    if mask.shape != (end,) or mask.dtype.kind != "b":
        raise ValueError(
            f"a leaver mask must be {end} bools (the store's length), got "
            f"{mask.shape}, {mask.dtype}"
        )
    return mask


def _true_rows(mask: np.ndarray) -> np.ndarray:
    """Return the indices of the True entries of a host mask that is nearly all False.

    Eight entries are tested at a time as one integer. For the leavers of a push, in
    a run on 8 ranks, that takes less than half the time of ``np.nonzero(alive & mask)``.
    """
    end = mask.shape[0] // 8 * 8
    if not mask.flags.c_contiguous:
        return np.nonzero(mask)[0]
    words = np.nonzero(mask[:end].view(np.uint64) != 0)[0]
    if words.size > end // 32:  # not sparse: the plain scan is as fast
        return np.nonzero(mask)[0]
    word, entry = np.nonzero(mask[:end].reshape(-1, 8)[words])
    rest = np.nonzero(mask[end:])[0] + end
    return np.concatenate((words[word] * 8 + entry, rest))


@sp.profile("mpiparticles.migrate.flagged", tags=PROFILE_TAGS)
def _flagged(store: ParticleStore, mask: Array) -> Array:
    """Return the indices of the alive markers a push flagged as leaving this rank."""
    mask = _checked_mask(store, mask)
    if mask.dtype.kind == "i":
        return mask[store._alive[mask]] if mask.shape[0] else mask
    if type(mask) is not np.ndarray:
        return xp.nonzero(store._alive[: store.length] & mask)[0]
    rows = _true_rows(mask)
    return rows[store._alive[rows]]


@sp.profile("mpiparticles.migrate.place", tags=PROFILE_TAGS)
def _place_arrivals(
    store: ParticleStore,
    leaving: Array,
    arrived: Array,
    arrived_ids: Array | None,
    arrived_extra: Array | None = None,
) -> None:
    """Put the arrivals into the leavers' rows; append the rest, kill the rows left over.

    ``leaving`` are the rows that were sent away, ``arrived`` the received
    ``(position, velocity, weight)`` rows and ``arrived_ids`` their ids (None for a
    store that keeps none) and ``arrived_extra`` the ``(num_extra, n)`` values of the
    store's extra columns (None for a store without). The first arrivals take the leavers' rows, so a steady exchange adds no dead
    rows and the markers that stayed keep their rows; the leaver rows without
    an arrival die (the next compaction drops them), the arrivals without a
    leaver row are appended.
    """
    ndim, nvel = store.ndim, store.nvel
    count = int(leaving.shape[0])
    received = int(arrived.shape[0])
    columns = arrived.T
    filled = min(count, received)
    if arrived_ids is not None and received:
        # the arrivals were validated when they were sent: write them without
        # checking the rows on the host, and advance the id counter once
        store.id_allocator.advance_past(arrived_ids)
    if filled:
        rows = leaving[:filled]
        store._write_rows(
            rows,
            columns[:ndim, :filled],
            columns[ndim : ndim + nvel, :filled],
            columns[ndim + nvel, :filled],
            None if arrived_ids is None else arrived_ids[:filled],
            None if arrived_extra is None else arrived_extra[:, :filled],
        )
    if count > filled:
        store._kill_rows(leaving[filled:])
    if received > filled:
        extra = columns[:, filled:]
        store._append_rows(
            extra[:ndim],
            extra[ndim : ndim + nvel],
            extra[ndim + nvel],
            None if arrived_ids is None else arrived_ids[filled:],
            None if arrived_extra is None else arrived_extra[:, filled:],
        )


def _id_width(dtype: Any) -> int:
    """Return how many float columns carry an int64 id (1 for float64, 2 for float32)."""
    resolved = np.dtype(dtype)
    if resolved.kind == "f" and resolved.itemsize == 8:
        return 1
    if resolved.kind == "f" and resolved.itemsize == 4:
        return 2
    raise ValueError(f"migrate needs float32 or float64 markers, got {resolved}")


def _ids_from_rows(rows: Array, dtype: Any) -> Array:
    """Return the int64 ids from the last column (or two for float32) of ``rows``."""
    if _id_width(dtype) == 1:
        return rows[:, -1].copy().view(xp.int64)
    # A copy even of a contiguous slice (one row): the ids must start at an int64 address.
    return rows[:, -2:].copy(order="C").view(xp.int64).reshape(-1)


def _pack_into(
    columns: Array,
    start: int,
    store: ParticleStore,
    leaving: Array,
    nvel: int,
    tag: float | None,
    ids: Array | None = None,
    num_extra: int = 0,
) -> None:
    """Write ``store``'s leavers into ``columns`` (``(width, total)``) from ``start``.

    ``ids`` is the store's id array (not gathered) or ``None`` when it keeps
    none; with it the rows end in the raw id bits, so one float matrix carries markers and ids.
    ``num_extra`` rows between the tag and the ids hold the extra columns, zero where
    this store has fewer. Each field is gathered directly from its component row into the output:
    one copy instead of fancy-index, concatenate and transpose copies.
    """
    end = start + int(leaving.size)
    row = 0
    for dim in range(store.ndim):
        xp.take(store.positions[dim], leaving, out=columns[row, start:end])
        row += 1
    for dim in range(store.nvel):
        xp.take(store.velocities[dim], leaving, out=columns[row, start:end])
        row += 1
    pad = nvel - store.nvel
    if pad:
        columns[row : row + pad, start:end] = 0.0
        row += pad
    xp.take(store.weights, leaving, out=columns[row, start:end])
    row += 1
    if tag is not None:
        columns[row, start:end] = tag
        row += 1
    for name in store.extra_names:
        xp.take(store.extra(name), leaving, out=columns[row, start:end])
        row += 1
    padding = num_extra - len(store.extra_names)
    if padding > 0:
        columns[row : row + padding, start:end] = 0.0
        row += padding
    if ids is not None:
        if _id_width(store.dtype) == 1:
            xp.take(ids, leaving, out=columns[row].view(xp.int64)[start:end])
        else:
            words = ids.view(xp.int32)
            index = leaving * 2
            xp.take(words, index, out=columns[row].view(xp.int32)[start:end])
            xp.take(words, index + 1, out=columns[row + 1].view(xp.int32)[start:end])
    else:  # the id columns of another store in the same exchange, if any
        columns[row:, start:end] = 0.0


def _unpack(store: ParticleStore, rows: Array, nvel: int) -> Array:
    """Return the columns ``(position, velocity, weight)`` of ``store`` from padded rows."""
    ndim = store.ndim
    if store.nvel == nvel:
        return rows if rows.shape[1] == ndim + nvel + 1 else rows[:, : ndim + nvel + 1]
    return xp.concatenate(
        [rows[:, : ndim + store.nvel], rows[:, ndim + nvel : ndim + nvel + 1]], axis=1
    )


def _checked_leavers(
    stores: tuple[ParticleStore, ...],
    leavers: Sequence[Array | None] | None,
) -> tuple[list[Array | None] | None, str | None]:
    """Return the backend masks of ``leavers`` and what is wrong with them, if anything."""
    masks: list[Array | None] | None = None
    problem: str | None = None
    if leavers is not None:
        masks = [None] * len(stores)
        if len(leavers) != len(stores):
            problem = f"leavers has {len(leavers)} entries for {len(stores)} stores"
        else:
            for index, (store, mask) in enumerate(zip(stores, leavers, strict=True)):
                if mask is None:
                    continue
                try:
                    masks[index] = _checked_mask(store, mask)
                except ValueError as error:
                    if problem is None:
                        problem = str(error)
    return masks, problem


def _raise_mask_problem(
    decomposition: Decomposition, width: int, dtype: Any, problem: str
) -> None:
    """Raise ``problem`` on every rank through the exchange's error reduction.

    An out-of-range destination trips `mpiarray.migrate`'s own input check, which
    is shared across the ranks (the flag with neighbours, a negative count on the
    all-rank path), so the ranks without the bad mask raise instead of waiting.
    """
    try:
        mpa.migrate(
            xp.full(1, decomposition.size, dtype=xp.int64),
            xp.zeros((1, width), dtype=dtype),
            xp.zeros(1, dtype=xp.int64),
            comm=decomposition.comm,
            neighbours=getattr(decomposition, "neighbours", None),
        )
    except ValueError:
        raise ValueError(problem) from None
    raise RuntimeError("migrate accepted the invalid-mask sentinel")


def _migrate(
    stores: tuple[ParticleStore, ...],
    decomposition: Decomposition,
    leavers: Sequence[Array | None] | None = None,
) -> list[tuple[int, int]]:
    """Migrate ``stores`` in one exchange; per store (sent, received)."""
    masks, mask_problem = _checked_leavers(stores, leavers)
    if not stores:
        if mask_problem is not None:
            raise ValueError(mask_problem)
        return []
    ndim, dtype = stores[0].ndim, stores[0].dtype
    if any(s.ndim != ndim or s.dtype != dtype for s in stores):
        raise ValueError("the stores of one migration need the same ndim and dtype")
    # the dtype is checked with or without ids
    id_width = _id_width(dtype)
    with_ids = any(s.tracks_ids for s in stores)
    if decomposition.size == 1 and leavers is not None:
        if mask_problem is not None:
            raise ValueError(mask_problem)
        return [(0, 0)] * len(stores)
    nvel = max(s.nvel for s in stores)
    tagged = len(stores) > 1
    num_extra = max(len(s.extra_names) for s in stores)
    first_extra = ndim + nvel + 1 + int(tagged)
    width = first_extra + num_extra + (id_width if with_ids else 0)
    owner_column = ndim + nvel + 1
    if mask_problem is not None:
        _raise_mask_problem(decomposition, width, dtype, mask_problem)
    leavings = [
        _flagged(store, masks[index])
        if masks is not None and masks[index] is not None
        else _leavers(store, decomposition)
        for index, store in enumerate(stores)
    ]
    total_markers = sum(int(leaving.size) for leaving in leavings)
    if decomposition.size == 1 and total_markers == 0:
        return [(0, 0)] * len(stores)  # nothing leaves, so nothing arrives
    destinations = xp.empty(total_markers, dtype=xp.int64)
    columns = xp.empty((width, total_markers), dtype=dtype)
    start = 0
    for index, (store, leaving) in enumerate(zip(stores, leavings, strict=True)):
        if not leaving.size:
            continue
        end = start + int(leaving.size)
        _pack_into(
            columns,
            start,
            store,
            leaving,
            nvel,
            float(index) if tagged else None,
            store.ids if store.tracks_ids else None,
            num_extra,
        )
        # the leavers' packed positions seed the owner lookup, without a second gather
        destinations[start:end] = xp.asarray(
            decomposition.owners(columns[:ndim, start:end]), dtype=xp.int64
        )
        start = end
    packed = columns.T if total_markers else xp.zeros((0, width), dtype=dtype)
    # the collective: its time includes the wait for the slowest rank
    with sp.region("mpiparticles.migrate.exchange", tags=PROFILE_TAGS):
        (arrived,) = mpa.migrate(
            destinations,
            packed,
            comm=decomposition.comm,
            neighbours=getattr(decomposition, "neighbours", None),
        )
    arrived_ids = _ids_from_rows(arrived, dtype) if with_ids else None
    counts = []
    owner = xp.rint(arrived[:, owner_column]).astype(xp.int64) if tagged else None
    for index, (store, leaving) in enumerate(zip(stores, leavings, strict=True)):
        rows, row_ids = arrived, arrived_ids if store.tracks_ids else None
        if tagged:
            mine = xp.nonzero(owner == index)[0]
            rows = arrived[mine]
            row_ids = None if row_ids is None else row_ids[mine]
        stop = first_extra + len(store.extra_names)
        extra = rows[:, first_extra:stop].T if store.extra_names else None
        _place_arrivals(store, leaving, _unpack(store, rows, nvel), row_ids, extra)
        counts.append((int(leaving.size), int(rows.shape[0])))
    return counts


@sp.profile("mpiparticles.migrate", tags=PROFILE_TAGS)
def migrate(
    store: ParticleStore,
    decomposition: Decomposition,
    *,
    leavers: Array | None = None,
) -> tuple[int, int]:
    """Send the markers that left this rank's subdomain to their owners.

    Collective: every rank of ``decomposition.comm`` must call it, also a rank
    with nothing to send (it still takes part in the exchange). Only the leavers
    travel: the cheap ``owned_mask`` test finds them, ``owners`` is evaluated
    for them alone, and they are sent with :func:`mpiarray.migrate` (to the
    decomposition's ``neighbours`` only, when it has them) as one float matrix
    with a row ``(position, velocity, weight)`` per marker and the ids in its
    last column (two columns for float32 markers) as their raw int64 bits, so
    ids are never cast to float values and stay exact above ``2**53``. A store
    that keeps no ids (:meth:`~ParticleStore.track_ids`, the same on every rank)
    sends none. The store's extra columns, if any, travel in columns of their own. The markers must be float32 or float64; another dtype raises :class:`ValueError`
    naming it before the exchange. The arrivals, with their ids kept, take the
    rows of the leavers; arrivals beyond that are appended, and leaver rows
    left without an arrival are marked dead (the next
    :meth:`~ParticleStore.compact` drops them). So a steady exchange adds no
    dead rows, the markers that stayed keep their rows, and the cost goes with
    the number of markers that move, not with the store; a row number taken
    before the call may hold another marker after it.

    With one rank (a serial run) nothing is exchanged and no MPI call is made,
    but the stores are still checked. Several stores (the species of a model)
    go in one exchange with :func:`migrate_all`.

    Parameters
    ----------
    store : ParticleStore
        This rank's markers.
    decomposition : Decomposition
        Which rank owns which position.
    leavers : array of bool or int, optional
        The alive markers the last push left outside this rank's block (the leaver flag
        of a push kernel): a mask over the stored rows, or those rows in increasing order
        (none for markers that did not move, which then cost nothing). The migration
        takes the leavers from it instead of testing every marker against the
        decomposition. Dead markers are never sent, whatever it says. A wrong shape,
        dtype or row (or a wrong number of entries in :func:`migrate_all`) raises on every rank of a
        multi-rank decomposition. Default: test with ``decomposition.owned_mask``.

    Returns
    -------
    tuple of int
        The number of markers sent away and received by this rank.
    """
    masks = None if leavers is None else (leavers,)
    return _migrate((store,), decomposition, leavers=masks)[0]


@sp.profile("mpiparticles.migrate", tags=PROFILE_TAGS)
def migrate_all(
    stores: Sequence[ParticleStore],
    decomposition: Decomposition,
    *,
    leavers: Sequence[Array | None] | None = None,
) -> list[tuple[int, int]]:
    """Migrate the markers of several stores in one exchange (see :func:`migrate`).

    For the species of a model: one collective for all of them instead of one
    per store, so the ranks wait for the slowest one once. The stores need the
    same ``ndim`` and dtype; their ``nvel`` and their extra columns may differ (the rows
    are padded to the largest, and a column says which store a row belongs to). Every rank
    passes its stores in the same order.

    Parameters
    ----------
    stores : sequence of ParticleStore
        This rank's stores, the same number and order on every rank.
    decomposition : Decomposition
        Which rank owns which position, the same for every store.
    leavers : sequence of arrays of bool or int, optional
        Per store, the leavers of its last push as in :func:`migrate` (``None`` for a store
        without one, which is tested with ``owned_mask`` as in :func:`migrate`).

    Returns
    -------
    list of tuple of int
        Per store, the number of markers sent away and received by this rank.
    """
    return _migrate(
        tuple(stores),
        decomposition,
        leavers=None if leavers is None else tuple(leavers),
    )


@sp.profile("mpiparticles.keep_owned", tags=PROFILE_TAGS)
def keep_owned(
    store: ParticleStore, decomposition: Decomposition, start: int = 0
) -> int:
    """Drop the markers from row ``start`` on that this rank does not own (not collective).

    For markers every rank loaded or injected from the same global description:
    each rank keeps its share. ``start`` is the first row of those markers (the
    length before they were appended), so the markers stored before are not
    tested again. Removes the foreign markers and, when there were any, the dead
    rows from ``start`` on too (a compaction of those rows). Returns the number
    dropped.
    """
    leaving = _leavers(store, decomposition, start)
    count = int(leaving.size)
    if count:
        mask = xp.zeros(store.length, dtype=bool)
        mask[leaving] = True
        store.deactivate(mask)
        store.compact(start)
    return count
