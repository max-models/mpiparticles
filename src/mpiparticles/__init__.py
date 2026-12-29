"""Distributed marker (particle) container for MPI codes.

A :class:`ParticleStore` holds the markers of one rank in component-major
arrays (CPU or GPU through ``cunumpy``) with stable int64 ids; a
:class:`Decomposition` says which rank owns which position; :func:`migrate`
moves the markers that left a rank's subdomain to their owners; :func:`boris_push`
advances them through given electric and magnetic fields (1D3V, 2D3V and 3D3V), and
:func:`guiding_centre_push` moves them as guiding centres
(:func:`mapped_guiding_centre_push` in the coordinates of a map, for a tokamak); with ``relativistic=True`` the
Boris push advances proper velocities (`mpiparticles.relativity`). `mpiparticles.sampling`
draws markers (Maxwellian and flux speeds, quiet starts, :class:`ImportanceSampling`) and
`mpiparticles.injection` has the timestep sources that emit them each step. Without an MPI
launcher everything runs serially, with no MPI calls.

The expensive operations are scope-profiler regions named ``mpiparticles.<operation>``,
tagged ``"mpiparticles"`` and off by default; enable them with
``scope_profiler.setup(enable_tags=["mpiparticles"])``.

Example
-------
>>> import cunumpy as xp
>>> from mpiparticles import BoxDecomposition, ParticleStore, migrate
>>> store = ParticleStore(ndim=1, nvel=3)
>>> _ = store.add(xp.asarray([[0.25, 0.75]]), xp.zeros((3, 2)))
>>> deco = BoxDecomposition(None, [0.0], [1.0], [1])
>>> migrate(store, deco)
(0, 0)
"""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

import scope_profiler as sp

from mpiparticles._profiling import PROFILE_TAGS

if TYPE_CHECKING:
    from mpiparticles.collective import gather_columns, global_count
    from mpiparticles.decomposition import BoxDecomposition, Decomposition
    from mpiparticles.delta_f import (
        CosineProfile,
        delta_weights,
        loading_log_f,
        maxwellian_log_f,
    )
    from mpiparticles.exchange import keep_owned, migrate, migrate_all
    from mpiparticles.guiding_centre import (
        guiding_centre_push,
        guiding_centre_step,
        magnetic_moment,
        mapped_guiding_centre_push,
        mapped_guiding_centre_step,
    )
    from mpiparticles.ids import IdAllocator
    from mpiparticles.injection import MarkerSpecies
    from mpiparticles.loading import (
        MarkerLoad,
        invert_linear_profile,
        invert_profile,
        sample_species,
    )
    from mpiparticles.moments import (
        BinAxis,
        bin_axes,
        filled_bins,
        merge_filled_bins,
        moment_indices,
        moment_name,
        moment_values,
        phase_space_density,
        velocity_moments,
    )
    from mpiparticles.push import boris_push, boris_velocity
    from mpiparticles.relativity import (
        SPEED_OF_LIGHT,
        coordinate_velocity,
        kinetic_energy,
        lorentz_factor,
        proper_velocity,
    )
    from mpiparticles.sampling import ImportanceSampling, PositionBias, quiet_start
    from mpiparticles.store import MarkerView, ParticleStore, StoreSnapshot

#: The module of each public name, imported when the name is first read.
_MODULES = {
    "BinAxis": "mpiparticles.moments",
    "BoxDecomposition": "mpiparticles.decomposition",
    "CosineProfile": "mpiparticles.delta_f",
    "Decomposition": "mpiparticles.decomposition",
    "IdAllocator": "mpiparticles.ids",
    "ImportanceSampling": "mpiparticles.sampling",
    "MarkerLoad": "mpiparticles.loading",
    "MarkerSpecies": "mpiparticles.injection",
    "MarkerView": "mpiparticles.store",
    "ParticleStore": "mpiparticles.store",
    "PositionBias": "mpiparticles.sampling",
    "SPEED_OF_LIGHT": "mpiparticles.relativity",
    "StoreSnapshot": "mpiparticles.store",
    "bin_axes": "mpiparticles.moments",
    "boris_push": "mpiparticles.push",
    "boris_velocity": "mpiparticles.push",
    "coordinate_velocity": "mpiparticles.relativity",
    "delta_weights": "mpiparticles.delta_f",
    "filled_bins": "mpiparticles.moments",
    "gather_columns": "mpiparticles.collective",
    "global_count": "mpiparticles.collective",
    "guiding_centre_push": "mpiparticles.guiding_centre",
    "guiding_centre_step": "mpiparticles.guiding_centre",
    "invert_linear_profile": "mpiparticles.loading",
    "invert_profile": "mpiparticles.loading",
    "keep_owned": "mpiparticles.exchange",
    "kinetic_energy": "mpiparticles.relativity",
    "loading_log_f": "mpiparticles.delta_f",
    "lorentz_factor": "mpiparticles.relativity",
    "magnetic_moment": "mpiparticles.guiding_centre",
    "mapped_guiding_centre_push": "mpiparticles.guiding_centre",
    "mapped_guiding_centre_step": "mpiparticles.guiding_centre",
    "maxwellian_log_f": "mpiparticles.delta_f",
    "merge_filled_bins": "mpiparticles.moments",
    "migrate": "mpiparticles.exchange",
    "migrate_all": "mpiparticles.exchange",
    "moment_indices": "mpiparticles.moments",
    "moment_name": "mpiparticles.moments",
    "moment_values": "mpiparticles.moments",
    "phase_space_density": "mpiparticles.moments",
    "proper_velocity": "mpiparticles.relativity",
    "quiet_start": "mpiparticles.sampling",
    "sample_species": "mpiparticles.loading",
    "velocity_moments": "mpiparticles.moments",
}

# The profiling regions are off unless the application enables the tag.
sp.register_opt_in_tag(*PROFILE_TAGS)

try:
    __version__ = version("mpiparticles")
except PackageNotFoundError:  # not installed, e.g. run from a source tree
    __version__ = "0.0.0+unknown"

__all__ = [
    "BinAxis",
    "BoxDecomposition",
    "CosineProfile",
    "Decomposition",
    "IdAllocator",
    "ImportanceSampling",
    "MarkerLoad",
    "MarkerSpecies",
    "MarkerView",
    "ParticleStore",
    "PositionBias",
    "SPEED_OF_LIGHT",
    "StoreSnapshot",
    "bin_axes",
    "filled_bins",
    "merge_filled_bins",
    "boris_push",
    "boris_velocity",
    "coordinate_velocity",
    "delta_weights",
    "gather_columns",
    "global_count",
    "guiding_centre_push",
    "guiding_centre_step",
    "keep_owned",
    "kinetic_energy",
    "loading_log_f",
    "lorentz_factor",
    "magnetic_moment",
    "mapped_guiding_centre_push",
    "mapped_guiding_centre_step",
    "maxwellian_log_f",
    "migrate",
    "migrate_all",
    "invert_linear_profile",
    "invert_profile",
    "moment_indices",
    "moment_name",
    "moment_values",
    "phase_space_density",
    "proper_velocity",
    "sample_species",
    "quiet_start",
    "velocity_moments",
]


def __getattr__(name: str) -> Any:
    """Import a public name on first use, so that importing the package stays fast."""
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_MODULES[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_MODULES})
