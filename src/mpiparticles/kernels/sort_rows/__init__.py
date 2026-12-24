"""The sort_rows kernel: Pyccel, C++ and NumPy versions with the same arguments.

A host-only kernel (no CUDA or Metal version): on CuPy arrays the store gathers
with ``xp.take``. ``kernel(...)`` runs the C++ version when a C++ compiler is
available, else the Pyccel version, or the NumPy version if neither is available.
"""

from mpiparticles.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
