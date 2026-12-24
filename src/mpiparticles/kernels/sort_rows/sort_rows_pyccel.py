"""Reorder the marker storage in place by one permutation, on the OpenMP threads.

The Pyccel version (CPU) of the ``sort_rows`` kernel; ``sort_rows_cpp.cpp`` is the
same kernel without the cycle detection and ``sort_rows_numpy.py`` the NumPy
fallback. The first ``len(order)`` columns of positions ``(ndim, capacity)``,
velocities ``(nvel, capacity)``, weights ``(capacity,)``, ids ``(capacity,)`` and
every row of extra ``(nextra, capacity)`` are permuted together: column ``i``
becomes column ``order[i]``. ``order`` is a permutation of ``0 .. len(order) - 1``
and is restored before returning. A field with a sentinel shape (``ids`` of
another length, ``extra`` of another width) is left alone.
"""

from typing import TypeVar

S = TypeVar("S", "float32", "float64")  # noqa: F821 -- Pyccel types


def sort_rows(
    positions: "S[:,:]",
    velocities: "S[:,:]",
    weights: "S[:]",
    ids: "int64[:]",
    extra: "S[:,:]",
    order: "int64[:]",
) -> None:
    """Reorder the first ``len(order)`` columns of every field by ``order``."""
    end = order.shape[0]
    capacity = positions.shape[1]
    # positions
    for dim in range(positions.shape[0]):
        for start in range(end):
            if order[start] >= 0:
                temp = positions[dim, start]
                cur = start
                for _ in range(end):
                    nxt = order[cur]
                    if nxt == start:
                        positions[dim, cur] = temp
                        order[cur] = -nxt - 1
                        break
                    positions[dim, cur] = positions[dim, nxt]
                    order[cur] = -nxt - 1
                    cur = nxt
        for column in range(end):
            order[column] = -order[column] - 1
    # velocities
    for dim in range(velocities.shape[0]):
        for start in range(end):
            if order[start] >= 0:
                temp = velocities[dim, start]
                cur = start
                for _ in range(end):
                    nxt = order[cur]
                    if nxt == start:
                        velocities[dim, cur] = temp
                        order[cur] = -nxt - 1
                        break
                    velocities[dim, cur] = velocities[dim, nxt]
                    order[cur] = -nxt - 1
                    cur = nxt
        for column in range(end):
            order[column] = -order[column] - 1
    # weights
    for start in range(end):
        if order[start] >= 0:
            temp = weights[start]
            cur = start
            for _ in range(end):
                nxt = order[cur]
                if nxt == start:
                    weights[cur] = temp
                    order[cur] = -nxt - 1
                    break
                weights[cur] = weights[nxt]
                order[cur] = -nxt - 1
                cur = nxt
    for column in range(end):
        order[column] = -order[column] - 1
    # ids
    if ids.shape[0] == capacity:
        for start in range(end):
            if order[start] >= 0:
                temp_i = ids[start]
                cur = start
                for _ in range(end):
                    nxt = order[cur]
                    if nxt == start:
                        ids[cur] = temp_i
                        order[cur] = -nxt - 1
                        break
                    ids[cur] = ids[nxt]
                    order[cur] = -nxt - 1
                    cur = nxt
        for column in range(end):
            order[column] = -order[column] - 1
    # extra
    if extra.shape[1] == capacity:
        for row in range(extra.shape[0]):
            for start in range(end):
                if order[start] >= 0:
                    temp = extra[row, start]
                    cur = start
                    for _ in range(end):
                        nxt = order[cur]
                        if nxt == start:
                            extra[row, cur] = temp
                            order[cur] = -nxt - 1
                            break
                        extra[row, cur] = extra[row, nxt]
                        order[cur] = -nxt - 1
                        cur = nxt
            for column in range(end):
                order[column] = -order[column] - 1
