"""Reorder one row of the marker storage in place, on the OpenMP threads.

The Pyccel version (CPU) of the ``gather_row`` kernel; ``gather_row_numpy.py`` is the
NumPy version with the same arguments. The sort of `ParticleStore` gathers every row of
the storage through one scratch row; on one thread this is NumPy's ``take`` with
``mode="clip"``, here it runs on all threads. A row of 8-byte values of any kind (float64,
int64) is gathered as int64: the bits are copied, not converted.
"""


def gather_row(row: "int[:]", order: "int[:]", scratch: "int[:]") -> None:
    """Set ``row[i] = row[order[i]]`` for ``i < len(order)``, through ``scratch``.

    ``order`` holds valid column indices of ``row`` (unchecked) and ``scratch`` has at
    least ``len(order)`` entries.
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
