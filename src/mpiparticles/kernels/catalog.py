"""mpiparticles' kernels by name.

``KERNELS[name]`` is the kernel of ``mpiparticles/kernels/<name>/``: CUDA for CuPy
arrays, Pyccel or C++ (or NumPy) on the host.

Marker arrays are component-major: positions ``(ndim, N)``, velocities and fields at
the markers ``(3, N)``.
"""

from __future__ import annotations

import importlib

import cunumpy as xp

__all__ = ["KERNELS", "KERNEL_NAMES"]

#: The kernels, by name.
KERNEL_NAMES = (
    "boris_velocity",
    "push_boris",
    "relativistic_boris_velocity",
    "push_relativistic_boris",
    "guiding_centre_rates",
    "guiding_centre_velocity",
    "gc_mapped_rates",
    "delta_weights",
    "delta_weights_profile",
)

_PACKAGE = __name__.rpartition(".")[0]

#: Every kernel of mpiparticles, by name.
KERNELS = xp.kernels.KernelCatalog(
    {
        name: importlib.import_module(f"{_PACKAGE}.{name}").kernel
        for name in KERNEL_NAMES
    }
)
