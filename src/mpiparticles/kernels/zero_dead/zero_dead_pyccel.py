"""Zero the weights of the dead markers, on the OpenMP threads.

The Pyccel version (CPU) of the ``zero_dead`` kernel; ``zero_dead_numpy.py`` is the NumPy
version with the same arguments. A dead marker stays in storage until the next compaction;
with its weight zero, a deposit that skips zero weights leaves it out. On one thread this
is NumPy's ``weights[~alive] = 0``, a pass over the flags and one over the weights; here it
is one pass on all threads.
"""

from typing import TypeVar

S = TypeVar("S", "float32", "float64")  # noqa: F821 -- Pyccel types


def zero_dead(weights: "S[:]", alive: "bool[:]") -> None:
    """Set ``weights[i] = 0`` wherever ``alive[i]`` is false (same lengths, unchecked)."""
    # fmt: off
    #$ omp parallel for schedule(static)
    # fmt: on
    for marker in range(weights.shape[0]):
        if not alive[marker]:
            weights[marker] = 0.0
