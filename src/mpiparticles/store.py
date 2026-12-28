"""The per-rank container of markers (particles)."""

from __future__ import annotations

import math
import weakref
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

import cunumpy as xp
import numpy as np
import scope_profiler as sp

from mpiparticles._profiling import PROFILE_TAGS
from mpiparticles._types import Array
from mpiparticles.ids import IdAllocator
from mpiparticles.kernels.compact_rows import kernel as COMPACT_ROWS
from mpiparticles.kernels.counting_sort import kernel as COUNTING_SORT
from mpiparticles.kernels.gather_row import kernel as GATHER_ROW
from mpiparticles.kernels.sort_rows import kernel as SORT_ROWS

#: The factor by which :meth:`ParticleStore.reserve` grows the storage. A quarter
#: rather than doubling: a store holds at most a quarter more columns than it
#: needed, at the price of more frequent (and rarely repeated) reallocations.
GROWTH = 1.25
#: :meth:`ParticleStore.sort_by_key` gives storage back when the capacity exceeds
#: this many times the length, down to ``GROWTH`` times the length.
SHRINK_ABOVE = 2.0
#: The smallest capacity a sort shrinks to.
MIN_CAPACITY = 16
#: From this many markers on, a sort on the GPU first puts integer keys in the narrowest
#: type that holds them. Finding their range costs about 0.06 ms, more than it saves below.
NARROW_KEYS_FROM = 1 << 19

#: What the compaction kernel takes for the ids of a store that keeps none: a compiled
#: kernel refuses an empty array.
_NO_IDS = np.zeros(1, dtype=np.int64)


def _no_extra(dtype: Any) -> np.ndarray:
    """Return what the compaction kernel takes for a store without extra columns.

    Another width than the storage's says "none"; a storage of one column has this width
    too, and then nothing moves.
    """
    return np.zeros((1, 1), dtype=dtype)


#: The fields every store has: not names of an extra column.
_BUILT_IN = ("positions", "velocities", "weights", "alive", "ids")

#: The integer view a row of each item size is gathered as (the bits, not the values).
_GATHER_BITS = {8: np.int64, 4: np.int32}


#: Host copies at or above this size reuse a buffer that a collected copy returned.
_COPY_POOL_MIN_BYTES = 1 << 16
#: Buffers are rounded up to this many bytes, so a marker count that shifts by a few
#: markers between migrations still uses the same buffer.
_COPY_POOL_ALIGN = 1 << 20
#: Most host copy buffers kept for reuse (at most two of each size).
_COPY_POOL_MAX = 4


class _HostCopies:
    """Reusable host buffers for large active-column copies.

    A returned array owns its buffer until the array (and every view of it) is
    collected; the buffer then returns here, so repeated calls do not map and
    fault fresh memory. At most two buffers of each of four rounded-up sizes are
    kept. Every returned array stays independent of the store and of every other
    array still in use.
    """

    def __init__(self) -> None:
        """Keep no buffers yet."""
        self._free: dict[int, list[bytearray]] = {}

    def _release(self, size: int, buffer: bytearray) -> None:
        """Take a buffer back after every view of the array holding it is gone."""
        buffers = self._free.setdefault(size, [])
        if len(buffers) < 2 and sum(map(len, self._free.values())) < _COPY_POOL_MAX:
            buffers.append(buffer)

    def copy(self, array: np.ndarray) -> np.ndarray:
        """Return a C-contiguous copy of a host ``array``."""
        nbytes = int(array.nbytes)
        if nbytes < _COPY_POOL_MIN_BYTES:
            return np.array(array, copy=True, order="C")
        size = -(-nbytes // _COPY_POOL_ALIGN) * _COPY_POOL_ALIGN
        buffers = self._free.get(size)
        if buffers:
            buffer = buffers.pop()
            if not buffers:
                del self._free[size]
        else:
            buffer = bytearray(size)
        view = memoryview(buffer)
        count = int(array.size)
        result = np.frombuffer(view, dtype=array.dtype, count=count).reshape(
            array.shape
        )
        np.copyto(result, array)
        holder: Any = result
        while getattr(holder, "base", None) is not None:
            holder = holder.base
        while True:
            try:
                weakref.finalize(holder, self._release, size, buffer)
                break
            except TypeError:
                holder = getattr(holder, "base", None)
                if holder is None:
                    raise
        return result


def _whole_copy(array: Array, copies: _HostCopies) -> Array:
    """Return a C-contiguous copy of ``array``, on the host in a reused buffer."""
    if type(array) is np.ndarray:
        return copies.copy(array)
    return array.copy(order="C")


def _columns(array: Array, mask: Array | None, copies: _HostCopies) -> Array:
    """Return the marker columns where ``mask`` is True of a ``(ncomp, N)`` array.

    ``array[:, mask]`` comes back Fortran-ordered, which compiled kernels refuse;
    ``compress`` gives a C-contiguous copy. When every marker is alive (``mask`` is None)
    a C-contiguous copy is cheaper than the mask pass and gives the same result.
    """
    if mask is None:
        return _whole_copy(array, copies)
    return xp.get_array_module(array).compress(mask, array, axis=1)


def _alive(values: Array, mask: Array | None, copies: _HostCopies) -> Array:
    """Return the alive entries of a 1-D column, all of them when ``mask`` is None."""
    return _whole_copy(values, copies) if mask is None else values[mask]


@dataclass(frozen=True)
class StoreSnapshot:
    """A copy of everything a :class:`ParticleStore` holds, from ``snapshot()``.

    The arrays hold the first ``length`` rows (alive and dead), component-major
    like the store's own.
    """

    ndim: int
    nvel: int
    positions: Array
    velocities: Array
    weights: Array
    alive: Array
    #: The marker ids, or None from a store that keeps none.
    ids: Array | None
    #: The id allocator's next id, so ids stay unique after a restore.
    next_id: int
    #: The store's extra columns by name, ``(length,)`` each.
    extra: dict[str, Array] = field(default_factory=dict)

    @property
    def length(self) -> int:
        """Return the number of stored rows (alive and dead)."""
        return int(self.alive.shape[0])


def _narrowest_key_dtype(num_keys: int) -> np.dtype:
    """Return the narrowest unsigned integer type that holds ``0 .. num_keys``."""
    for dtype in (np.uint8, np.uint16, np.uint32):
        if num_keys <= np.iinfo(dtype).max:
            return np.dtype(dtype)
    return np.dtype(np.int64)


def _narrow_keys(keys: Array, alive: Array | None) -> Array | None:
    """Return integer ``keys`` in a narrower type with the same order, or None.

    The radix sort of a GPU takes one pass per byte of the type, whatever the values are.
    The keys are shifted by the smallest one where only that makes them fit. With
    ``alive`` (None: all are) the dead markers get one key behind the others.
    """
    limits = np.iinfo(keys.dtype)
    ends = (
        (keys, keys)
        if alive is None
        else (xp.where(alive, keys, limits.max), xp.where(alive, keys, limits.min))
    )
    # one copy to the host; Python integers, as high - low may not fit in the type
    low, high = xp.to_numpy(xp.stack([ends[0].min(), ends[1].max()])).tolist()
    shift = 0
    narrow = _narrowest_key_dtype(high + 1)
    if low < 0 or _narrowest_key_dtype(high - low + 1).itemsize < narrow.itemsize:
        shift = low
        narrow = _narrowest_key_dtype(high - low + 1)
    if narrow.itemsize >= keys.dtype.itemsize:
        return None
    if shift:
        keys = keys - keys.dtype.type(shift)
    keys = keys.astype(narrow, copy=False)
    if alive is None:
        return keys
    return xp.where(alive, keys, narrow.type(high - shift + 1))


def _extra_names(names: Iterable[str]) -> tuple[str, ...]:
    """Return the names of the extra columns as a tuple, or raise."""
    if isinstance(names, str):
        raise TypeError(f"extra is a sequence of names, got the string {names!r}")
    checked = tuple(names)
    for name in checked:
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"an extra column's name is a non-empty string, got {name!r}"
            )
        if name in _BUILT_IN:
            raise ValueError(
                f"extra column {name!r}: the store has a field of that name"
            )
    if len(set(checked)) != len(checked):
        raise ValueError(f"extra column names must be unique, got {checked}")
    return checked


class ParticleStore:
    """Markers of one rank in component-major arrays of equal length.

    Storage is ``positions (ndim, capacity)``, ``velocities (nvel, capacity)``,
    ``weights (capacity,)``, ``alive (capacity,)`` (bool) and, with ``track_ids``,
    ``ids (capacity,)`` (int64), plus the ``extra`` columns, allocated through ``cunumpy`` (NumPy or CuPy). The first ``length``
    columns are in use (the high-water mark, alive and dead markers); the rest
    is spare capacity. A dead marker (``alive`` False) stays in storage until
    :meth:`compact` removes it, so kernels that walk ``[:, :length]`` keep
    working on strided in-place views and nothing reallocates during a push.
    Compaction is the caller's decision, see :meth:`compact_if_needed`.

    Parameters
    ----------
    ndim : int
        Number of position components.
    nvel : int
        Number of velocity components, at least ``ndim`` (``nvel > ndim`` gives
        e.g. a 1D3V phase space).
    capacity : int, optional
        Initial number of columns; grows by a quarter (:meth:`reserve`) and
        shrinks after a sort that left it more than half empty
        (:meth:`sort_by_key`).
    dtype : dtype, optional
        Floating point type of positions, velocities and weights.
    id_allocator : IdAllocator, optional
        Source of marker ids. The default is the serial allocator (rank 0 of
        1); under MPI pass ``IdAllocator(rank, size)`` so that ids are unique
        across ranks.
    track_ids : bool, optional
        Whether every marker keeps an id (default True), eight bytes per marker
        that every sort and migration carries. A run that never asks which
        marker is which can do without; :meth:`track_ids` changes it later. The
        same on every rank.
    extra : sequence of str, optional
        Names of extra scalar columns, one value of ``dtype`` per marker (see
        :meth:`extra`), which follow their marker through every sort, compaction,
        snapshot and migration. The same names in the same order on every rank.
    double_buffer : bool, optional
        Whether a sort on the GPU writes into a second set of the marker arrays and swaps
        the two (default False). It is faster for several million markers, but they take
        twice the memory from the first sort on, and every sort makes the views taken before it stale (see
        :meth:`sort_by_key`). Without effect on NumPy storage.

    Examples
    --------
    >>> store = ParticleStore(ndim=1, nvel=3)
    >>> ids = store.add(xp.asarray([[0.1, 0.5]]), xp.zeros((3, 2)))
    >>> store.length, store.num_alive
    (2, 2)
    """

    def _new_marker_fields(self, capacity: int) -> tuple[Array, ...]:
        """Return unused storage of ``capacity`` columns, in `_marker_fields`'s order."""
        fields: tuple[Array, ...] = (
            xp.zeros((self._ndim, capacity), dtype=self._dtype),
            xp.zeros((self._nvel, capacity), dtype=self._dtype),
            xp.ones(capacity, dtype=self._dtype),
        )
        if self._tracks_ids:
            fields = (*fields, xp.zeros(capacity, dtype=xp.int64))
        if self._extra_names:
            shape = (len(self._extra_names), capacity)
            fields = (*fields, xp.zeros(shape, dtype=self._dtype))
        return fields

    def _set_marker_fields(self, fields: tuple[Array, ...]) -> None:
        """Make ``fields``, in `_marker_fields`'s order, the storage."""
        self._positions, self._velocities, self._weights, *rest = fields
        self._ids = rest.pop(0) if self._tracks_ids else None
        self._extra = rest.pop(0) if self._extra_names else None

    def _drop_spare(self) -> None:
        """Forget the second set of the marker arrays; the next sort makes a new one."""
        self._spare: tuple[Array, ...] | None = None
        #: The columns of the second set that may hold old markers.
        self._spare_used = 0

    def _allocate(self, capacity: int) -> None:
        self._set_marker_fields(self._new_marker_fields(capacity))
        self._alive = xp.zeros(capacity, dtype=bool)
        # new flags, which nobody outside the store holds yet
        self._alive_shared = False

    def __init__(
        self,
        ndim: int,
        nvel: int,
        *,
        capacity: int = 16,
        dtype: Any = xp.float64,
        id_allocator: IdAllocator | None = None,
        track_ids: bool = True,
        extra: Iterable[str] = (),
        double_buffer: bool = False,
    ) -> None:
        """Create an empty store."""
        if ndim < 1:
            raise ValueError("ndim must be >= 1")
        if nvel < ndim:
            raise ValueError(f"nvel ({nvel}) must be >= ndim ({ndim})")
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._ndim = int(ndim)
        self._nvel = int(nvel)
        self._dtype = dtype
        self._length = 0
        self._allocator = IdAllocator() if id_allocator is None else id_allocator
        self._tracks_ids = bool(track_ids)
        self._extra_names = _extra_names(extra)
        self._host_copies = _HostCopies()
        #: The number of alive markers, or None when it has to be counted.
        self._known_alive: int | None = 0
        self._double_buffer = bool(double_buffer)
        self._drop_spare()
        self._allocate(int(capacity))

    # -- sizes and storage --------------------------------------------------

    @property
    def ndim(self) -> int:
        """Return the number of position components."""
        return self._ndim

    @property
    def nvel(self) -> int:
        """Return the number of velocity components."""
        return self._nvel

    @property
    def dtype(self) -> Any:
        """Return the floating point type of positions, velocities and weights."""
        return self._dtype

    @property
    def length(self) -> int:
        """Return the high-water mark: columns in use, alive and dead."""
        return self._length

    @property
    def capacity(self) -> int:
        """Return the number of columns of the storage arrays."""
        return int(self._alive.shape[0])

    def _remember_alive(self, count: int | None) -> None:
        """Remember the number of alive markers, unless others can write the flags."""
        self._known_alive = None if self._alive_shared else count

    @property
    def num_alive(self) -> int:
        """Return the number of alive markers.

        Remembered until a call changes the flags, as counting them on a GPU waits for
        it. Once :attr:`alive` was read the flags are counted every time (see there).
        """
        if self._known_alive is None:
            count = int(xp.count_nonzero(self._alive[: self._length]))
            self._remember_alive(count)
            return count
        return self._known_alive

    def _dead_mask(self) -> Array | None:
        """Return the ``alive`` flags of the rows in use, or None when none is dead.

        On the host the flags are looked at when the count is not known. On a device that
        would wait for it, so there the flags are returned: a mask pass is cheaper.
        """
        alive = self._alive[: self._length]
        if self._known_alive is None and type(alive) is np.ndarray:
            return None if bool(alive.all()) else alive
        return None if self._known_alive == self._length else alive

    @property
    def id_allocator(self) -> IdAllocator:
        """Return the source of new marker ids."""
        return self._allocator

    @id_allocator.setter
    def id_allocator(self, allocator: IdAllocator) -> None:
        """Replace the source of new ids, for example once the rank count is known.

        The stored ids stay as they are, and the new allocator is advanced past them so that it
        never hands one out again.
        """
        if self._ids is not None:
            allocator.advance_past(self._ids[: self._length])
        self._allocator = allocator

    @property
    def tracks_ids(self) -> bool:
        """Return whether the markers have ids (see :meth:`track_ids`)."""
        return self._tracks_ids

    @property
    def double_buffer(self) -> bool:
        """Return whether a sort on the GPU swaps two sets of the marker arrays."""
        return self._double_buffer

    def track_ids(self, enabled: bool = True) -> None:
        """Keep an id for every marker from now on, or (``enabled`` False) drop them.

        The markers stored so far get new ids from the allocator, in the order of
        their rows; ids that are there already stay. Nothing is communicated: the
        allocators' strides keep the ids of different ranks apart. Call it on every
        rank, since a migration sends the ids of all stores or of none.
        """
        if bool(enabled) == self._tracks_ids:
            return
        self._drop_spare()  # it has the other fields
        self._tracks_ids = bool(enabled)
        if not enabled:
            self._ids = None
            return
        self._ids = xp.zeros(self.capacity, dtype=xp.int64)
        self._ids[: self._length] = self._allocator.allocate(self._length)

    @property
    def positions(self) -> Array:
        """Return the whole position storage, ``(ndim, capacity)``, not sliced.

        Slice ``[:, :length]`` for the markers in use. The array is replaced when
        storage grows, so views taken from it go stale (see :meth:`reserve`).
        """
        return self._positions

    @property
    def velocities(self) -> Array:
        """Return the whole velocity storage, ``(nvel, capacity)``, not sliced."""
        return self._velocities

    @property
    def weights(self) -> Array:
        """Return the whole weight storage, ``(capacity,)``, not sliced."""
        return self._weights

    @property
    def alive(self) -> Array:
        """Return the whole ``alive`` flags, ``(capacity,)`` bool, not sliced.

        They may be written. The store cannot see such a write, so after the first read
        of this property it counts the flags wherever it needs their number, until the
        storage is replaced (:meth:`reserve`, a sort that shrinks it). On a GPU each count
        waits for the device: a loop that needs only the number takes ``num_alive``.
        """
        self._alive_shared = True
        self._known_alive = None
        return self._alive

    @property
    def ids(self) -> Array:
        """Return the whole id storage, ``(capacity,)`` int64, not sliced.

        Raises
        ------
        RuntimeError
            If the store keeps no ids (see :meth:`track_ids`).
        """
        if self._ids is None:
            raise RuntimeError(
                "this store keeps no marker ids: call track_ids() on every rank "
                "before they are needed, or create it with track_ids=True"
            )
        return self._ids

    @property
    def extra_names(self) -> tuple[str, ...]:
        """Return the names of the extra columns, in the order of their storage."""
        return self._extra_names

    def extra(self, name: str) -> Array:
        """Return the whole storage of the extra column ``name``, ``(capacity,)``, not sliced.

        A view, stale after :meth:`reserve` as the other fields; 0 in unused columns.

        Parameters
        ----------
        name : str
            One of ``extra_names``.

        Returns
        -------
        array, shape (capacity,)
            The values, in the store's dtype and on its device.

        Raises
        ------
        KeyError
            If the store has no such column.
        """
        if self._extra is None or name not in self._extra_names:
            raise KeyError(
                f"this store has no extra column {name!r} (it has "
                f"{list(self._extra_names)}): name it in ParticleStore(extra=...)"
            )
        return self._extra[self._extra_names.index(name)]

    def _checked_extra(
        self, extra: Mapping[str, Array | float] | None, count: int
    ) -> Array | None:
        """Return the ``(num_extra, count)`` values of ``extra``, or raise.

        Every column of the store needs its values: a marker without one would
        silently carry a wrong one.
        """
        given = {} if extra is None else dict(extra)
        unknown = sorted(set(given) - set(self._extra_names))
        if unknown:
            raise ValueError(
                f"no extra column {unknown}; the store has {list(self._extra_names)}"
            )
        missing = [name for name in self._extra_names if name not in given]
        if missing:
            raise ValueError(f"the markers need values of the extra columns {missing}")
        if self._extra is None:
            return None
        values = xp.empty((len(self._extra_names), count), dtype=self._dtype)
        for row, name in enumerate(self._extra_names):
            column = xp.asarray(given[name], dtype=self._dtype)
            if column.ndim != 0 and column.shape != (count,):
                raise ValueError(
                    f"extra column {name!r} must have shape ({count},), got {column.shape}"
                )
            values[row] = column
        return values

    def _marker_fields(self) -> tuple[Array, ...]:
        """Return the storage of what a marker carries: the fields without ``alive``."""
        fields: tuple[Array, ...] = (self._positions, self._velocities, self._weights)
        if self._ids is not None:
            fields = (*fields, self._ids)
        return fields if self._extra is None else (*fields, self._extra)

    def _fields(self) -> tuple[Array, ...]:
        """Return all storage arrays the store holds."""
        return (*self._marker_fields(), self._alive)

    def _resize(self, capacity: int) -> None:
        """Move the first ``length`` columns into new storage of ``capacity`` columns."""
        self._drop_spare()  # first: never three sets at a time
        old = self._fields()
        self._allocate(capacity)
        end = self._length
        for target, source in zip(self._fields(), old, strict=True):
            target[..., :end] = source[..., :end]

    def reserve(self, n: int) -> None:
        """Make room for at least ``n`` columns, growing by a quarter (``GROWTH``).

        Growth allocates new arrays and copies the first ``length`` columns, so
        ``positions``, ``velocities``, ``weights``, ``alive`` and ``ids`` are
        rebound: any view or reference taken earlier (a kernel argument, a
        ``MarkerSet`` slice) keeps pointing at the old storage and is stale. Call
        ``reserve`` before taking views, or take them again afterwards. Nothing
        happens when the capacity already suffices.
        """
        capacity = self.capacity
        if n <= capacity:
            return
        with sp.region("mpiparticles.reserve", tags=PROFILE_TAGS):
            self._resize(max(int(n), math.ceil(GROWTH * capacity)))

    def _write_rows(
        self,
        rows: Any,
        positions: Array,
        velocities: Array,
        weights: Array,
        ids: Array | None,
        extra: Array | None = None,
    ) -> None:
        """Write already-validated alive marker data into existing ``rows``.

        The remembered number of alive markers stays: the caller changes it when a row
        was dead or new.
        """
        self._positions[:, rows] = positions
        self._velocities[:, rows] = velocities
        self._weights[rows] = weights
        self._alive[rows] = True
        if self._ids is not None:
            self._ids[rows] = ids
        if self._extra is not None:
            self._extra[:, rows] = extra

    def _append_rows(
        self,
        positions: Array,
        velocities: Array,
        weights: Array,
        ids: Array | None,
        extra: Array | None = None,
    ) -> None:
        """Append already-validated rows without touching the id allocator."""
        count = int(positions.shape[1])
        self.reserve(self._length + count)
        rows = slice(self._length, self._length + count)
        self._write_rows(rows, positions, velocities, weights, ids, extra)
        self._length += count
        if self._known_alive is not None:
            self._known_alive += count

    def _kill_rows(self, rows: Array) -> None:
        """Mark the distinct ``rows``, all of them alive, as dead."""
        self._alive[rows] = False
        if self._known_alive is not None:
            self._known_alive -= int(rows.shape[0])

    # -- adding and removing --------------------------------------------------

    def _checked_ids(self, ids: Array, count: int) -> Array:
        """Return given ``ids`` as int64, or raise if they do not fit or are not kept."""
        if not self._tracks_ids:
            raise ValueError("ids given to a store that keeps none (see track_ids)")
        ids = xp.asarray(ids)
        if ids.shape != (count,) or ids.dtype.kind not in "iu":
            raise ValueError(f"ids must be {count} integers, got {ids.shape}")
        return ids.astype(xp.int64)

    def add(
        self,
        positions: Array,
        velocities: Array,
        weights: Array | float | None = None,
        ids: Array | None = None,
        extra: Mapping[str, Array | float] | None = None,
    ) -> Array | None:
        """Append alive markers; returns their ids.

        Parameters
        ----------
        positions : array, shape (ndim, n)
            Component-major positions.
        velocities : array, shape (nvel, n)
            Component-major velocities.
        weights : array, shape (n,) or float, optional
            Weights; default 1.
        ids : array of int, shape (n,), optional
            Ids to keep (arriving markers, a restored set). Default: new ids
            from the allocator. The allocator moves past given ids.
        extra : mapping of str to array of shape (n,) or float, optional
            The values of the store's extra columns, needed for every one of them.

        Returns
        -------
        array of int64, shape (n,), or None
            The ids of the new markers; None from a store that keeps no ids.

        Raises
        ------
        ValueError
            If a shape does not match, ``ids`` are given to a store that keeps
            none, or ``extra`` does not name exactly the store's extra columns.
        """
        positions = xp.asarray(positions, dtype=self._dtype)
        velocities = xp.asarray(velocities, dtype=self._dtype)
        if positions.ndim != 2 or positions.shape[0] != self._ndim:
            raise ValueError(
                f"positions must have shape ({self._ndim}, n), got {positions.shape}"
            )
        count = int(positions.shape[1])
        if velocities.shape != (self._nvel, count):
            raise ValueError(
                f"velocities must have shape ({self._nvel}, {count}), "
                f"got {velocities.shape}"
            )
        if weights is None:
            weights = xp.ones(count, dtype=self._dtype)
        else:
            weights = xp.asarray(weights, dtype=self._dtype)
            if weights.ndim == 0:
                weights = xp.full(count, float(weights), dtype=self._dtype)
            if weights.shape != (count,):
                raise ValueError(
                    f"weights must have shape ({count},), got {weights.shape}"
                )
        extra_rows = self._checked_extra(extra, count)
        new_ids = None
        if ids is not None:
            new_ids = self._checked_ids(ids, count)
            self._allocator.advance_past(new_ids)
        elif self._tracks_ids:
            new_ids = self._allocator.allocate(count)
        self._append_rows(positions, velocities, weights, new_ids, extra_rows)
        return new_ids

    def replace_rows(
        self,
        rows: Array,
        positions: Array,
        velocities: Array,
        weights: Array,
        ids: Array | None = None,
        extra: Mapping[str, Array | float] | None = None,
    ) -> None:
        """Put other alive markers into the existing ``rows``, keeping their ``ids``.

        For markers that arrive where others left (:func:`~mpiparticles.migrate`):
        the arrivals take the leavers' rows, so the store gains no dead rows and
        the other rows do not move. ``length`` stays the same.

        Parameters
        ----------
        rows : array of int, shape (n,)
            Distinct rows below ``length``.
        positions : array, shape (ndim, n)
            Component-major positions.
        velocities : array, shape (nvel, n)
            Component-major velocities.
        weights : array, shape (n,)
            Weights.
        ids : array of int, shape (n,), optional
            The markers' ids, kept; the allocator moves past them. Needed by a store
            that keeps ids, and refused by one that keeps none.
        extra : mapping of str to array of shape (n,) or float, optional
            The values of the store's extra columns, needed for every one of them.

        Raises
        ------
        ValueError
            If a shape does not match or a row is outside ``[0, length)``.
        """
        rows = xp.asarray(rows, dtype=xp.int64)
        count = int(rows.shape[0])
        positions = xp.asarray(positions, dtype=self._dtype)
        velocities = xp.asarray(velocities, dtype=self._dtype)
        weights = xp.asarray(weights, dtype=self._dtype)
        if ids is not None:
            ids = self._checked_ids(ids, count)
        elif self._tracks_ids:
            raise ValueError(f"replace_rows needs the ids of the {count} markers")
        if (
            rows.ndim != 1
            or positions.shape != (self._ndim, count)
            or velocities.shape != (self._nvel, count)
            or weights.shape != (count,)
        ):
            raise ValueError(
                f"replace_rows needs {count} rows with positions ({self._ndim}, n), "
                f"velocities ({self._nvel}, n) and weights (n,)"
            )
        extra_rows = self._checked_extra(extra, count)
        if count == 0:
            return
        if bool(xp.any((rows < 0) | (rows >= self._length))):
            raise ValueError(f"rows must be below length {self._length}")
        if ids is not None:
            self._allocator.advance_past(ids)
        if self._known_alive != self._length:  # some of the rows may be dead
            self._known_alive = None
        self._write_rows(rows, positions, velocities, weights, ids, extra_rows)

    def deactivate(self, mask: Array) -> None:
        """Mark markers as dead; ``mask`` is a bool array over ``[:length]``.

        The rows stay in storage (with their data) until :meth:`compact`.
        """
        mask = xp.asarray(mask, dtype=bool)
        if mask.shape != (self._length,):
            raise ValueError(
                f"mask must have shape ({self._length},), got {mask.shape}"
            )
        self._known_alive = None
        self._alive[: self._length] &= ~mask

    def _clear_marker_rows(self, start: int, stop: int) -> None:
        """Reset columns ``start:stop`` of all fields but the flags to the empty state."""
        self._positions[:, start:stop] = 0.0
        self._velocities[:, start:stop] = 0.0
        self._weights[start:stop] = 1.0
        if self._ids is not None:
            self._ids[start:stop] = 0
        if self._extra is not None:
            self._extra[:, start:stop] = 0.0

    def _clear_rows(self, start: int, stop: int) -> None:
        """Reset columns ``start:stop`` to the empty state."""
        self._clear_marker_rows(start, stop)
        self._alive[start:stop] = False

    def remove(self, index: int) -> None:
        """Remove the marker at ``index`` (alive or dead), shifting the rest down."""
        if not 0 <= index < self._length:
            raise IndexError("marker index out of range")
        stop = self._length
        # the row removed is alive for certain only when no row is dead
        known = stop - 1 if self._known_alive == stop else None
        for array in self._fields():
            array[..., index : stop - 1] = array[..., index + 1 : stop].copy()
        self._clear_rows(stop - 1, stop)
        self._length -= 1
        self._remember_alive(known)

    def clear(self) -> None:
        """Remove all markers; the id counter keeps running (ids are never reused)."""
        self._clear_rows(0, self._length)
        self._length = 0
        self._remember_alive(0)

    def _keep_first(self, count: int, start: int = 0) -> None:
        """Keep the first ``count`` columns, those from ``start`` on alive, and clear the rest."""
        self._alive[start:count] = True
        self._clear_rows(count, self._length)
        self._length = count
        if start == 0:  # else as many are alive as before: only dead rows went
            self._remember_alive(count)

    def _none_dead(self, start: int = 0) -> bool:
        """Return whether every row from ``start`` on is alive."""
        if self._known_alive == self._length:
            return True
        if start == 0:
            return self.num_alive == self._length
        return bool(self._alive[start : self._length].all())

    @sp.profile("mpiparticles.compact", tags=PROFILE_TAGS)
    def compact(self, start: int = 0) -> None:
        """Move the alive markers to the front, in order, and drop the dead ones.

        With ``start``, only the rows from ``start`` on: their alive markers move
        to ``start``, and the rows before it stay as they are (dead ones included).
        On the host the fields are compacted in place, one row at a time
        (`compact_rows`); on a device the arrays are compacted by
        `cunumpy.algorithms.compact_by_mask`.
        """
        end = self._length
        if end <= start:
            return
        if type(self._positions) is np.ndarray:
            # Load the kernel even when there is nothing to move, so a later first
            # compaction does not pay for its load.
            cast(Any, COMPACT_ROWS.host_kernel.kernel).selected()
            if self._none_dead(start):
                return
            out = np.empty(1, dtype=np.int64)
            COMPACT_ROWS(
                self._positions,
                self._velocities,
                self._weights,
                _NO_IDS if self._ids is None else self._ids,
                _no_extra(self._dtype) if self._extra is None else self._extra,
                self._alive,
                int(start),
                int(end),
                out,
            )
            count = int(out[0])
        else:
            if self._none_dead(start):
                return
            count = xp.algorithms.compact_by_mask(
                self._alive[start:end],
                *(row[..., start:end] for row in self._marker_fields()),
                axis=-1,
            )
        self._keep_first(start + count, start)

    def compact_if_needed(self, max_dead_fraction: float = 0.25) -> bool:
        """Compact once the dead markers exceed a fraction of ``length``.

        Returns whether it compacted. Compacting on a fraction keeps the cost of
        walking dead rows amortized.
        """
        if self._length == 0:
            return False
        dead = self._length - self.num_alive
        if dead <= max_dead_fraction * self._length:
            return False
        self.compact()
        return True

    def _argsort_alive(self, keys: Array) -> tuple[int, Array | None]:
        """Return the number of alive markers and their stable order by ``keys``."""
        end = self._length
        alive = self._alive[:end]
        count = self.num_alive
        if count == 0:
            return 0, None
        device = type(self._positions) is not np.ndarray
        if device and keys.dtype.kind in "iu" and end >= NARROW_KEYS_FROM:
            narrow = _narrow_keys(keys, None if count == end else alive)
            if narrow is not None:
                return count, xp.argsort(narrow, kind="stable")
        if count < end:
            top = keys[alive].max()
            if keys.dtype.kind in "iu" and top < xp.iinfo(keys.dtype).max:
                # the dead sort last, behind a key above every alive one
                keys = xp.where(alive, keys, top + 1)
            else:
                keys = keys[alive]
                self.compact()
        if device:  # the order alone: `xp.algorithms.sort_by_key` gathers the keys too
            return count, xp.argsort(keys, kind="stable")
        return count, xp.algorithms.sort_by_key(keys)[1]

    def _dense_key_count(self, keys: Array) -> int | None:
        """Return a compact key range for a host integer sort, or None for the radix sort."""
        if type(self._positions) is not np.ndarray or keys.dtype.kind not in "iu":
            return None
        alive = self._alive[: self._length]
        active = keys if self._none_dead() else keys[alive]
        if active.size == 0:
            return 0
        low = int(active.min())
        if low < 0:
            return None
        high = int(active.max())
        if high >= max(2 * self._length, 1 << 20):
            return None
        return high + 1

    def _counting_sort(self, keys: Array, num_keys: int) -> tuple[Array, Array]:
        """Return the start of each key and the stable order, dead markers last."""
        end = self._length
        alive = self._alive[:end]
        if keys.dtype.kind not in "iu":
            raise ValueError(f"keys must be integers with num_keys, got {keys.dtype}")
        if end == 0:  # a compiled kernel refuses empty arrays
            return np.zeros(num_keys + 1, dtype=np.int64), xp.empty(0, dtype=xp.int64)
        if xp.get_array_backend(keys) == "numpy":
            starts = xp.empty(num_keys + 2, dtype=xp.int64)
            order = xp.empty(end, dtype=xp.int64)
            COUNTING_SORT(keys.astype(xp.int64, copy=False), alive, starts, order)
            if starts[0] < 0:
                raise ValueError(f"an alive key is outside 0 .. {num_keys - 1}")
            return starts[: num_keys + 1], order
        # CuPy: a radix sort of the keys, the dead in an extra key behind the others
        if bool((alive & ((keys < 0) | (keys >= num_keys))).any()):
            raise ValueError(f"an alive key is outside 0 .. {num_keys - 1}")
        # the radix sort takes one pass per byte of the key: the narrowest type that
        # holds 0 .. num_keys sorts several times faster than int64 (same order)
        narrow = _narrowest_key_dtype(num_keys)
        behind = np.dtype(narrow).type(num_keys)
        binned = xp.where(alive, keys.astype(narrow, copy=False), behind)
        sorted_keys, order = xp.algorithms.sort_by_key(binned)
        starts = xp.searchsorted(
            sorted_keys, xp.arange(num_keys + 1, dtype=narrow), side="left"
        )
        return xp.to_numpy(starts).astype(xp.int64), order

    def _sort_rows(self, order: Array) -> None:
        """Apply the full permutation ``order`` to all host storage columns in place.

        One compiled ``sort_rows`` call carries every marker field: positions,
        velocities, weights, ids and every extra row. ``order`` has one entry per
        stored column (dead ones included) and maps new column ``i`` to old
        column ``order[i]``; columns at or after ``len(order)`` stay empty.
        """
        SORT_ROWS(
            self._positions,
            self._velocities,
            self._weights,
            _NO_IDS if self._ids is None else self._ids,
            _no_extra(self._dtype) if self._extra is None else self._extra,
            order,
        )

    def _gather(self, order: Array) -> None:
        """Make the columns ``order`` the first ``len(order)`` columns of the storage.

        In place, one row at a time through one scratch row: the sort needs that row
        on top of the storage, not a second set of it. Used on the device (and for
        prefix orders that are not a full permutation); a host full permutation goes
        through `_sort_rows` in one compiled call instead.
        """
        count = int(order.shape[0])
        fields = self._marker_fields()
        # the scratch row is as wide as the widest field: a view of it serves the others
        widest = max(
            (field.dtype for field in fields), key=lambda dtype: dtype.itemsize
        )
        scratch = xp.empty(count, dtype=_GATHER_BITS.get(widest.itemsize, widest))
        host = xp.get_array_backend(order) == "numpy"
        if host:
            order = np.ascontiguousarray(order, dtype=np.int64)
        rows = [
            row for field in fields for row in (field if field.ndim == 2 else (field,))
        ]
        for row in rows:
            bits = _GATHER_BITS.get(row.dtype.itemsize) if host else None
            if bits is not None:
                # the bits of a float64, int64 or float32 row, on all threads
                GATHER_ROW(row.view(bits), order, scratch.view(bits))
                continue
            out = scratch.view(row.dtype)[:count]
            if host:
                # mode="clip" skips the bounds check and buffered copy of "raise"
                np.take(row, order, out=out, mode="clip")
            else:
                xp.take(row, order, out=out)
            row[:count] = out

    def _gather_and_swap(self, order: Array) -> None:
        """Write the columns ``order`` into the second set of the arrays and swap the two.

        The flags ``alive`` stay where they are. Columns that an earlier, longer state left
        in the second set are cleared, so that unused columns look as in place.
        """
        count = int(order.shape[0])
        if self._spare is None:
            self._spare = self._new_marker_fields(self.capacity)
        fields, spare = self._marker_fields(), self._spare
        for source, target in zip(fields, spare, strict=True):
            xp.take(source, order, axis=-1, out=target[..., :count])
        used = self._spare_used
        self._set_marker_fields(spare)
        self._spare, self._spare_used = fields, self._length
        if used > count:
            self._clear_marker_rows(count, used)

    def sort_by_key(self, keys: Array, num_keys: int | None = None) -> Array | None:
        """Reorder all fields by ``keys`` (stable) and drop the dead markers.

        The fields are reordered in place, one row at a time through a scratch
        row (at most eight bytes per column, freed after the sort). A sort that leaves the
        capacity above ``SHRINK_ABOVE`` times the length gives the rest back
        (down to ``GROWTH`` times the length): the storage is then rebound, and
        views of ``positions`` and the other fields taken before the sort are
        stale, as after :meth:`reserve`.

        With ``double_buffer`` a sort on the GPU writes the fields into a second set of
        arrays and swaps the two: faster for many markers, for twice the memory. Then every sort makes such
        views stale: they show the old order, what is written into them is lost, and the
        next sort overwrites them. The flags ``alive`` are not swapped.

        Parameters
        ----------
        keys : array of int, shape (length,)
            One key per stored column, for example the cell index. Keys of dead
            markers are ignored. Ids move as int64, never as floats.
        num_keys : int, optional
            The number of keys, when every alive key is an integer in
            ``0 .. num_keys - 1`` (a cell index). On the host this sorts with a
            counting sort, O(length + num_keys) and several times faster than the
            radix argsort used otherwise, and returns where each key starts.

        Returns
        -------
        array of int64, shape (num_keys + 1,), or None
            With ``num_keys``: the markers with key ``k`` are the columns
            ``starts[k]:starts[k + 1]``, and ``starts[num_keys]`` is the new
            ``length``. None without ``num_keys``.

        Raises
        ------
        ValueError
            If ``keys`` does not have one entry per column, or an alive key is
            outside ``0 .. num_keys - 1``.
        """
        end = self._length
        keys = xp.asarray(keys)
        if keys.shape != (end,):
            raise ValueError(f"keys must have shape ({end},), got {keys.shape}")
        with sp.region("mpiparticles.sort_by_key", tags=PROFILE_TAGS):
            if num_keys is None:
                starts = None
                dense = self._dense_key_count(keys) if end else None
                if dense is not None:
                    _, order = self._counting_sort(keys, dense)
                    count = self.num_alive
                else:
                    count, order = self._argsort_alive(keys)
            else:
                starts, order = self._counting_sort(keys, int(num_keys))
                count = int(starts[-1])
            if order is not None and count:
                if type(self._positions) is np.ndarray:
                    self._sort_rows(order)
                elif self._double_buffer:
                    self._gather_and_swap(order[:count])
                else:
                    self._gather(order[:count])
            self._keep_first(count)
            if self.capacity > SHRINK_ABOVE * max(count, 1) and (
                self.capacity > MIN_CAPACITY
            ):
                self._resize(max(MIN_CAPACITY, math.ceil(GROWTH * count)))
        return starts

    # -- alive markers --------------------------------------------------------

    def active_positions(self) -> Array:
        """Return a copy of the positions of the alive markers, ``(ndim, n)``."""
        return _columns(
            self._positions[:, : self._length], self._dead_mask(), self._host_copies
        )

    def active_velocities(self) -> Array:
        """Return a copy of the velocities of the alive markers, ``(nvel, n)``."""
        return _columns(
            self._velocities[:, : self._length], self._dead_mask(), self._host_copies
        )

    def active_weights(self) -> Array:
        """Return a copy of the weights of the alive markers, ``(n,)``."""
        return _alive(
            self._weights[: self._length], self._dead_mask(), self._host_copies
        )

    def active_ids(self) -> Array:
        """Return a copy of the ids of the alive markers, ``(n,)`` (see :attr:`ids`)."""
        return _alive(self.ids[: self._length], self._dead_mask(), self._host_copies)

    def active_extra(self, name: str) -> Array:
        """Return a copy of the extra column ``name`` of the alive markers.

        Parameters
        ----------
        name : str
            One of ``extra_names``.

        Returns
        -------
        array, shape (num_alive,)
            The values, in storage order.
        """
        return _alive(
            self.extra(name)[: self._length], self._dead_mask(), self._host_copies
        )

    def set_active_positions(self, positions: Array) -> None:
        """Set the positions of the alive markers from ``(ndim, num_alive)``."""
        mask = self._dead_mask()
        rows = slice(None) if mask is None else mask
        self._positions[:, : self._length][:, rows] = positions

    def set_active_velocities(self, velocities: Array) -> None:
        """Set the velocities of the alive markers from ``(nvel, num_alive)``."""
        mask = self._dead_mask()
        rows = slice(None) if mask is None else mask
        self._velocities[:, : self._length][:, rows] = velocities

    def set_active_weights(self, weights: Array) -> None:
        """Set the weights of the alive markers from ``(num_alive,)``."""
        mask = self._dead_mask()
        rows = slice(None) if mask is None else mask
        self._weights[: self._length][rows] = weights

    # -- checkpointing --------------------------------------------------------

    @sp.profile("mpiparticles.snapshot", tags=PROFILE_TAGS)
    def snapshot(self) -> StoreSnapshot:
        """Return a copy of all markers (alive and dead) and the id counter."""
        end = self._length
        return StoreSnapshot(
            ndim=self._ndim,
            nvel=self._nvel,
            positions=self._positions[:, :end].copy(),
            velocities=self._velocities[:, :end].copy(),
            weights=self._weights[:end].copy(),
            alive=self._alive[:end].copy(),
            ids=None if self._ids is None else self._ids[:end].copy(),
            next_id=self._allocator.next_id,
            extra={name: self.extra(name)[:end].copy() for name in self._extra_names},
        )

    def restore(self, snapshot: StoreSnapshot) -> None:
        """Replace the contents by a snapshot, including the counter of its ids.

        Storage grows if needed (see :meth:`reserve`) and is never shrunk. Whether
        the store keeps ids stays as it is: ids of the snapshot it does not keep are
        left out, and markers without ids get new ones where it keeps them. The extra
        columns must be the same: a snapshot with others raises :class:`ValueError`.
        """
        if (snapshot.ndim, snapshot.nvel) != (self._ndim, self._nvel):
            raise ValueError(
                f"snapshot is for ndim={snapshot.ndim}, nvel={snapshot.nvel}, "
                f"this store has ndim={self._ndim}, nvel={self._nvel}"
            )
        extra = self._checked_extra(snapshot.extra, snapshot.length)
        with sp.region("mpiparticles.restore", tags=PROFILE_TAGS):
            end = snapshot.length
            self.reserve(end)
            self._known_alive = None
            self._clear_rows(0, self._length)
            self._positions[:, :end] = snapshot.positions
            self._velocities[:, :end] = snapshot.velocities
            self._weights[:end] = snapshot.weights
            self._alive[:end] = snapshot.alive
            if self._extra is not None:
                self._extra[:, :end] = extra
            self._length = end
            if snapshot.ids is not None:
                self._allocator.next_id = snapshot.next_id
            if self._ids is not None:
                self._ids[:end] = (
                    self._allocator.allocate(end)
                    if snapshot.ids is None
                    else snapshot.ids
                )

    # -- plasmacoll's MarkerSet -----------------------------------------------

    def as_marker_set(self) -> MarkerView:
        """Return a ``plasmacoll.markers.MarkerSet`` view of this store.

        The view is marker-major, ``positions (N, ndim)``, ``velocities (N,
        nvel)``, ``weights (N,)``: transposed views of the storage, not copies,
        so in-place updates (collisions change ``velocities``) land in the
        store. It needs a store without dead rows, so this call compacts the
        store first, and the view compacts again when markers were deactivated
        since. ``remove(mask)`` and ``add(...)`` work on the store.
        """
        view = MarkerView(self)
        view._ready()  # compact now
        return view


class MarkerView:
    """Marker-major, non-copy view of a :class:`ParticleStore`.

    Implements plasmacoll's ``MarkerSet`` protocol (``positions``,
    ``velocities``, ``weights``, ``remove``, ``add``) without importing
    plasmacoll. Make it with :meth:`ParticleStore.as_marker_set`. The arrays
    are views of the store's current storage; after ``add`` or ``remove`` (which
    may reallocate or reorder) read the properties again.
    """

    def __init__(self, store: ParticleStore) -> None:
        """Wrap ``store``."""
        self._store = store

    def _ready(self) -> ParticleStore:
        store = self._store
        if store.num_alive != store.length:
            store.compact()
        return store

    @property
    def positions(self) -> Array:
        """Return the positions, shape ``(N, ndim)``, a view."""
        store = self._ready()
        return store.positions[:, : store.length].T

    @property
    def velocities(self) -> Array:
        """Return the velocities, shape ``(N, nvel)``, a view updated in place."""
        store = self._ready()
        return store.velocities[:, : store.length].T

    @property
    def weights(self) -> Array:
        """Return the weights, shape ``(N,)``, a view."""
        store = self._ready()
        return store.weights[: store.length]

    def remove(self, mask: Array) -> None:
        """Remove the markers flagged in the bool ``mask`` of length ``N``."""
        store = self._ready()
        store.deactivate(mask)
        store.compact()

    def add(self, positions: Array, velocities: Array, weights: Array) -> None:
        """Append markers given marker-major: ``(n, ndim)``, ``(n, nvel)``, ``(n,)``."""
        positions = xp.asarray(positions)
        velocities = xp.asarray(velocities)
        self._ready().add(positions.T, velocities.T, weights)
