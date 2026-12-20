"""The compact_rows kernel: Pyccel and NumPy versions with the same arguments.

A host-only kernel (no CUDA or Metal version): on CuPy arrays `ParticleStore.compact`
keeps `cunumpy.algorithms.compact_by_mask`. ``kernel(...)`` runs the Pyccel version, or
the NumPy version if Pyccel is unavailable.
"""

from mpiparticles.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
