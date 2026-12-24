"""The Pyccel version (CPU) of the ``compact_rows`` kernel: remove the dead markers in place.

`ParticleStore.compact` walks the component-major fields row by row and moves the alive
markers to the front of ``start:stop`` in storage order; a row is one contiguous array,
so the copy stays sequential. ``compact_rows_numpy.py`` is the NumPy version with the same
arguments.
"""

from typing import TypeVar

S = TypeVar("S", "float32", "float64")  # noqa: F821 -- Pyccel types


def compact_rows(
    positions: "S[:,:]",
    velocities: "S[:,:]",
    weights: "S[:]",
    ids: "int64[:]",
    extra: "S[:,:]",
    alive: "bool[:]",
    start: int,
    stop: int,
    out: "int64[:]",
) -> None:
    """Keep the alive columns of ``start:stop`` from ``start`` on, in order.

    ``positions`` ``(ndim, capacity)``, ``velocities`` ``(nvel, capacity)``,
    ``weights`` and ``ids`` ``(capacity,)`` and ``alive`` ``(capacity,)`` are compacted
    in place (``ids`` of another length: markers without them, left alone), and so are the rows of
    ``extra`` ``(num_extra, capacity)`` (of another width: none). ``out[0]`` is the number of
    columns kept (the first one is ``start``).
    Columns before ``start`` and from ``start + out[0]`` on are not cleared here (the
    caller clears them).
    """
    ndim = positions.shape[0]
    nvel = velocities.shape[0]
    for dim in range(ndim):
        write = start
        for marker in range(start, stop):
            if alive[marker]:
                if write != marker:
                    positions[dim, write] = positions[dim, marker]
                write += 1
    for dim in range(nvel):
        write = start
        for marker in range(start, stop):
            if alive[marker]:
                if write != marker:
                    velocities[dim, write] = velocities[dim, marker]
                write += 1
    write = start
    for marker in range(start, stop):
        if alive[marker]:
            if write != marker:
                weights[write] = weights[marker]
            write += 1
    if ids.shape[0] == alive.shape[0]:
        write = start
        for marker in range(start, stop):
            if alive[marker]:
                if write != marker:
                    ids[write] = ids[marker]
                write += 1
    if extra.shape[1] == alive.shape[0]:
        for row in range(extra.shape[0]):
            write = start
            for marker in range(start, stop):
                if alive[marker]:
                    if write != marker:
                        extra[row, write] = extra[row, marker]
                    write += 1
    out[0] = write - start
