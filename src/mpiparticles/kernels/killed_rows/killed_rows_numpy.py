"""The NumPy version of the ``killed_rows`` kernel (see the Pyccel version)."""

import numpy as np


def killed_rows(
    before: np.ndarray, after: np.ndarray, starts: np.ndarray, rows: np.ndarray
) -> None:
    """Write the rows with ``before`` true and ``after`` false to ``rows``, sorted."""
    found = np.flatnonzero(before & ~after)
    rows[: found.shape[0]] = found
    starts[-1] = found.shape[0]
