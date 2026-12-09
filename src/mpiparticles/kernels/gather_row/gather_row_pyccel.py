"""Reorder one row of the marker storage in place, on the OpenMP threads.

The Pyccel version (CPU) of the ``gather_row`` kernel; ``gather_row_numpy.py`` is the
NumPy version with the same arguments. The sort of `ParticleStore` gathers every row of
the storage through one scratch row; on one thread this is NumPy's ``take`` with
``mode="clip"``, here it runs on all threads. A row of 8-byte values of any kind (float64,
int64) is gathered as int64, a row of 4-byte values (float32) as int32: the bits are
copied, not converted.
"""

from typing import TypeVar

R = TypeVar("R", "int32[:]", "int64[:]")


def gather_row(row: "R", order: "int[:]", scratch: "R") -> None:
    """Set ``row[i] = row[order[i]]`` for ``i < len(order)``, through ``scratch``.

    ``order`` holds valid column indices of ``row`` (unchecked) and ``scratch``, of the
    element type of ``row``, has at least ``len(order)`` entries.
    """
    count = order.shape[0]
    # fmt: off
    #$ omp parallel for schedule(static)
    # fmt: on
    for column in range(count):
        scratch[column] = row[order[column]]
    # fmt: off
    #$ omp parallel for schedule(static)
    # fmt: on
    for column in range(count):
        row[column] = scratch[column]
