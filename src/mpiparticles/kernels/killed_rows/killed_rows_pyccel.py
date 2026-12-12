"""The rows of the markers a step killed, found on the OpenMP threads.

The Pyccel version (CPU) of the ``killed_rows`` kernel; ``killed_rows_numpy.py`` is the
NumPy version with the same arguments. A push that only kills markers tells which ones by
its flags before and after; on one thread this is NumPy's ``where(before & ~after)``.
Here the markers are cut into as many chunks as ``starts`` has, less one: the threads
count the killed markers of each chunk, a prefix sum gives each chunk its first slot, and
the threads write the rows. The rows come out sorted, the same for any number of threads.
"""


def killed_rows(
    before: "bool[:]",
    after: "bool[:]",
    starts: "int[:]",
    rows: "int[:]",
) -> None:
    """Write the rows with ``before`` true and ``after`` false to ``rows``, sorted.

    ``before`` and ``after`` have the same length ``N >= 1`` (Pyccel takes no empty
    array); ``rows`` has at least ``N`` entries and ``starts`` ``chunks + 1``
    (``chunks >= 1``). On return the rows are ``rows[:starts[chunks]]``.
    """
    count = before.shape[0]
    chunks = starts.shape[0] - 1
    size = (count + chunks - 1) // chunks
    starts[0] = 0
    # fmt: off
    #$ omp parallel for schedule(static) private(first, last, found, marker)
    # fmt: on
    for chunk in range(chunks):
        first = chunk * size
        last = first + size
        if last > count:
            last = count
        found = 0
        for marker in range(first, last):
            if before[marker] and not after[marker]:
                found += 1
        starts[chunk + 1] = found
    for chunk in range(chunks):
        starts[chunk + 1] += starts[chunk]
    # fmt: off
    #$ omp parallel for schedule(static) private(first, last, slot, marker)
    # fmt: on
    for chunk in range(chunks):
        first = chunk * size
        last = first + size
        if last > count:
            last = count
        slot = starts[chunk]
        for marker in range(first, last):
            if before[marker] and not after[marker]:
                rows[slot] = marker
                slot += 1
