"""The NumPy version of the ``gather_row`` kernel, run when Pyccel is unavailable.

Same arguments and result as ``gather_row_pyccel.py``.
"""

from __future__ import annotations

import numpy as np


def gather_row(row: np.ndarray, order: np.ndarray, scratch: np.ndarray) -> None:
    """Set ``row[i] = row[order[i]]`` for ``i < len(order)`` (see the Pyccel version)."""
    count = order.shape[0]
    out = scratch[:count]
    # mode="clip" skips the bounds check and buffered copy of "raise"
    np.take(row, order, out=out, mode="clip")
    row[:count] = out
