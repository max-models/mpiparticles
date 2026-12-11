"""Moving markers to the rank that owns them."""

from __future__ import annotations

import cunumpy as xp
import mpiarray as mpa
import scope_profiler as sp

from mpiparticles._profiling import PROFILE_TAGS
from mpiparticles._types import Array
from mpiparticles.decomposition import Decomposition
from mpiparticles.store import ParticleStore


@sp.profile("mpiparticles.migrate.leavers", tags=PROFILE_TAGS)
def _leavers(store: ParticleStore, decomposition: Decomposition) -> Array:
    """Return the indices of the alive markers this rank does not own."""
    end = store.length
    if end == 0:
        return xp.zeros(0, dtype=xp.int64)
    owned = decomposition.owned_mask(store.positions[:, :end])
    return xp.nonzero(store.alive[:end] & ~owned)[0]


@sp.profile("mpiparticles.migrate.place", tags=PROFILE_TAGS)
def _place_arrivals(
    store: ParticleStore, leaving: Array, arrived: Array, arrived_ids: Array
) -> None:
    """Put the arrivals into the leavers' rows; append the rest, kill the rows left over.

    ``leaving`` are the rows that were sent away, ``arrived`` the received
    ``(position, velocity, weight)`` rows and ``arrived_ids`` their ids. The
    first arrivals take the leavers' rows, so a steady exchange adds no dead
    rows and the markers that stayed keep their rows; the leaver rows without
    an arrival die (the next compaction drops them), the arrivals without a
    leaver row are appended.
    """
    ndim, nvel = store.ndim, store.nvel
    count = int(leaving.shape[0])
    received = int(arrived_ids.shape[0])
    columns = arrived.T
    filled = min(count, received)
    if filled:
        rows = leaving[:filled]
        store.replace_rows(
            rows,
            columns[:ndim, :filled],
            columns[ndim : ndim + nvel, :filled],
            columns[ndim + nvel, :filled],
            arrived_ids[:filled],
        )
    if count > filled:
        mask = xp.zeros(store.length, dtype=bool)
        mask[leaving[filled:]] = True
        store.deactivate(mask)
    if received > filled:
        extra = columns[:, filled:]
        store.add(
            extra[:ndim],
            extra[ndim : ndim + nvel],
            extra[ndim + nvel],
            ids=arrived_ids[filled:],
        )


@sp.profile("mpiparticles.migrate", tags=PROFILE_TAGS)
def migrate(store: ParticleStore, decomposition: Decomposition) -> tuple[int, int]:
    """Send the markers that left this rank's subdomain to their owners.

    Collective: every rank of ``decomposition.comm`` must call it, also a rank
    with nothing to send (it still takes part in the exchange). Only the leavers
    travel: the cheap ``owned_mask`` test finds them, ``owners`` is evaluated
    for them alone, and they are sent with :func:`mpiarray.migrate` as two
    arrays, one float matrix with a row ``(position, velocity, weight)`` per
    marker and the ids as a separate int64 array, so ids are never cast to float
    and stay exact above ``2**53``. The arrivals, with their ids kept, take the
    rows of the leavers; arrivals beyond that are appended, and leaver rows
    left without an arrival are marked dead (the next
    :meth:`~ParticleStore.compact` drops them). So a steady exchange adds no
    dead rows, the markers that stayed keep their rows, and the cost goes with
    the number of markers that move, not with the store; a row number taken
    before the call may hold another marker after it.

    With one rank (a serial run) nothing is exchanged and no MPI call is made.

    Parameters
    ----------
    store : ParticleStore
        This rank's markers.
    decomposition : Decomposition
        Which rank owns which position.

    Returns
    -------
    tuple of int
        The number of markers sent away and received by this rank.
    """
    if decomposition.size == 1:
        return 0, 0
    leaving = _leavers(store, decomposition)
    count = int(leaving.size)
    ndim, nvel = store.ndim, store.nvel
    if count:
        destinations = xp.asarray(
            decomposition.owners(store.positions[:, leaving]), dtype=xp.int64
        )
        packed = xp.ascontiguousarray(
            xp.concatenate(
                [
                    store.positions[:, leaving],
                    store.velocities[:, leaving],
                    store.weights[leaving][None, :],
                ],
                axis=0,
            ).T
        )
        leaving_ids = store.ids[leaving]
    else:
        destinations = xp.zeros(0, dtype=xp.int64)
        packed = xp.zeros((0, ndim + nvel + 1), dtype=store.dtype)
        leaving_ids = xp.zeros(0, dtype=xp.int64)
    # the collective: its time includes the wait for the slowest rank
    with sp.region("mpiparticles.migrate.exchange", tags=PROFILE_TAGS):
        arrived, arrived_ids = mpa.migrate(
            destinations, packed, leaving_ids, comm=decomposition.comm
        )
    _place_arrivals(store, leaving, arrived, arrived_ids)
    return count, int(arrived_ids.shape[0])


@sp.profile("mpiparticles.keep_owned", tags=PROFILE_TAGS)
def keep_owned(store: ParticleStore, decomposition: Decomposition) -> int:
    """Drop the markers this rank does not own (not collective).

    For markers every rank loaded from the same global description: each rank
    keeps its share. Removes the foreign markers and, when there were any, the
    dead rows too (a compaction). Returns the number dropped.
    """
    leaving = _leavers(store, decomposition)
    count = int(leaving.size)
    if count:
        mask = xp.zeros(store.length, dtype=bool)
        mask[leaving] = True
        store.deactivate(mask)
        store.compact()
    return count
