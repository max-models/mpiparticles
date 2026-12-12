"""The NumPy version of the ``zero_dead`` kernel (see the Pyccel version)."""

import numpy as np


def zero_dead(weights: np.ndarray, alive: np.ndarray) -> None:
    """Set ``weights[i] = 0`` wherever ``alive[i]`` is false."""
    np.copyto(weights, 0, where=~alive)
