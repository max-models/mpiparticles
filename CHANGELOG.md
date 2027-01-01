# Changelog

All notable changes to this project are documented in this file and maintained manually. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `sample_species` places the markers in the `region` of the species' `InitialLoading`, such as a layer.
- `sample_species(..., radial_axis=0)`: markers of a domain with cylindrical coordinates. They are rings of equal weight,
  uniform in `r^2`, also with a quiet start.
- `kernels/boris.hpp`: the classical and the relativistic Boris step of `boris.cuh` for the C++ kernels of other packages.
- `mapped_guiding_centre_push` and `mapped_guiding_centre_step`: guiding centres in the logical
  coordinates of a map, with `B* = B + (m v_par / q) curl b` in the equations. The caller gives E, B,
  grad B, curl b and the inverse Jacobian at the markers. In a circular tokamak the energy of trapped
  and passing orbits stays bounded over 100 bounces and its error falls with the step; in a uniform
  field the step equals `guiding_centre_step`. The kernel `gc_mapped_rates` has C++, CUDA and NumPy
  versions, the first two from one header, `guiding_centre_star.cuh`. New tutorial "Orbits in a tokamak".
- `loading.invert_linear_profile`: positions of a density given as a table, linear between its
  points (`np.interp` on the cumulative density at the points gives a staircase).
- `migrate(..., leavers=rows)` and `migrate_all`: the leavers can be given as rows in increasing order
  instead of a mask over all markers. A species that did not move passes no rows, and its markers are
  not looked at.
- `ParticleStore(double_buffer=True)`: a sort on the GPU writes the markers into a second set of
  the arrays and swaps the two, for twice the marker memory: 13 to 16 % less time for 4 million
  markers, about the same for 1 million. Every sort then makes the views taken before it stale.
  Off by default, without effect on NumPy.

### Changed
- On the GPU `ProfiledVolumeSource` draws its positions in one kernel instead of a chain of array
  operations: 0.066 to 0.017 ms for 300 markers. The random numbers and the positions are the same.
- `import mpiparticles` loads its modules and SciPy on first use.
- `guiding_centre_step` and `mapped_guiding_centre_step` no longer wait for the GPU to check the
  memory layout of their arrays: 10 waits fewer per evaluation of the fields and the state.
- `ParticleStore` remembers the number of its alive markers until a call changes it, so on a GPU
  `num_alive`, `compact`, `sort_by_key`, the `active_*` methods and their setters no longer wait
  for the device to count the flags. Reading the public `alive` turns this off until the storage
  is replaced, as its flags may be written. `migrate` on one rank without leavers returns before
  the exchange.
- On the GPU `ParticleStore.compact` returns at once when no marker is dead (it gathered every
  row), and `sort_by_key` puts integer keys in the narrowest type that holds their range from
  500,000 markers on, so the radix sort takes fewer passes; the order is the same.
- `SurfaceSource` divides its current density by the charge of the emitted species, as the plane
  sources do, instead of by e: a species of charge 2e emitted twice the current asked for. A
  neutral species still leaves at `J / e` particles (`emitted_charge`). `particle_rate(charge)`
  replaces the property `rate`, and `markers_per_step(charge, weight, dt)` takes the charge.
- `phase_space_density` takes up to six axes and is 5 to 10 times faster (`bincount` on equal
  bins instead of `histogramdd`).
- `active_positions()`, `active_velocities()`, `active_weights()`, `active_ids()` and
  `active_extra()` make one direct C-contiguous copy when every marker is alive instead of
  calling `compress` with a boolean mask; with dead markers the mask path is unchanged and
  every accessor still returns an independent copy. Large host copies (at least 64 KiB)
  round their buffer up to 1 MiB and keep at most four collected buffers (two per size) for
  reuse, so repeated accessor calls avoid mapping and faulting fresh pages; a buffer is only
  reused once every array and base view of it has been collected.

### Removed

- The Metal kernels: the `<name>_metal.py` versions, `catalog.metal_kernel`,
  `METAL_KERNEL_NAMES`, `BORIS_METAL_HEADER`, `RELATIVISTIC_BORIS_METAL_HEADER`,
  `GUIDING_CENTRE_METAL_HEADER` and the `metal` extra. picnic imported some of them: update
  it first.

### Added
- `filled_bins`: the phase-space bins that hold markers and the weight in each, summed over
  the ranks, for binnings whose full array would be nearly empty; `merge_filled_bins` adds
  several.
- `PlanarFluxInjector3D(axis=...)`: the emitting plane may be normal to y or z too, as for the
  side walls of a plasma source.
- `sort_rows` host kernel (C++, Pyccel and NumPy fallback): one call reorders every marker
  column (`positions`, `velocities`, `weights`, `ids` and all `extra` rows) in place by a
  permutation; `ParticleStore.sort_by_key` uses it on NumPy storage, and a dense non-negative
  integer key range now picks the compiled counting sort automatically when `num_keys` is
  not given. The general radix argsort comes from cunumpy's compiled host kernel.
- `ParticleStore(extra=("name", ...))`: extra scalar columns per marker, which follow it through
  sorting, compaction, snapshots and migration (`extra(name)`, `active_extra(name)`,
  `add(..., extra={...})`).
- Delta-f (control-variate) weights for a Maxwellian background: `delta_weights` (a compiled
  kernel), `loading_log_f` and `maxwellian_log_f`, and `sample_species(..., log_f=True)`.
- `CosineProfile`: cosine profiles of the density and the temperature of the delta-f background
  (`delta_weights` and `maxwellian_log_f` with `positions=` and `profile=`, the kernel
  `delta_weights_profile`). `sample_species` and `loading_log_f` take the
  `temperature_perturbations` of an `InitialLoading`.
- `UniformVolumeSource` takes `pair_rng`, as `ProfiledVolumeSource` does: electron and ion sources with
  position generators seeded alike create their markers at the same points.
- The sources have `state()`, `set_state(state)` and `generators`: the counters and remainders
  emitting changes, and the random generators a source draws from, so that a saved run goes on
  with the same markers.
- `UniformVolumeSource` and `ProfiledVolumeSource` take `temperature_ev`, the temperature of the
  created particles; without it they have the species' own, as before.
- `ReemissionSource` emits from a plane in 3-D (`y_range` and `z_range`).
- `ParticleStore(track_ids=False)` keeps no marker ids: 8 bytes per marker less to store, sort,
  compact and send. `track_ids()` turns them on later (the stored markers get new ids),
  `tracks_ids` tells whether they are kept; reading `ids` without them is a `RuntimeError`.
- The guiding-centre kernels (`guiding_centre_rates`, `guiding_centre_velocity`) take
  float32 markers: Pyccel `TypeVar` versions, CUDA templates with float overloads in
  `guiding_centre.cuh` (no double arithmetic in the float instances). `guiding_centre_step`
  and `guiding_centre_push` keep float32 positions and velocities in place, converting only
  the fields at the markers to the markers' dtype; picnic's `GuidingCentrePush` keeps
  float32 stores without a float64 copy.
- `compact_rows` host kernel (C++, Pyccel, NumPy fallback): `ParticleStore.compact` moves the
  alive columns of each field in place, one row at a time, instead of `compact_by_mask`'s
  temporary arrays; it returns at once when every row is alive (the C++ kernel loads once),
  and only the runs of dead rows are moved; 14.6 against 49.5 ms for 1.8M markers on one core.
- `migrate` packs the leavers' positions first and looks their owners up from those packed
  rows; on one rank it runs the decomposition's `owned_mask` check too (keeping the single-rank
  cost comparable) and makes no MPI call. A host `compact` skips the kernel when no row is dead.
- `migrate(..., leavers=...)` and `migrate_all(..., leavers=...)`: a leaver mask from the push
  kernels takes the rows to send directly (`mpiparticles.migrate.flagged`), without testing
  every marker with `owned_mask`; dead markers are never sent, whatever the mask says.
- `migrate` and `migrate_all` exchange with the neighbour ranks only when the decomposition
  has `neighbours` (`BoxDecomposition.neighbours`: the blocks that touch this one, also at an
  edge or a corner), through `mpiarray.migrate(..., neighbours=...)`; a step where a marker
  goes farther takes the all-rank path on every rank.
- `sample_species(species, domain, ...)`: the initial markers of a `plasma_params.Species` in a `LoadingRegion`, with its density perturbations, drift, per-component temperatures, quiet start and jitter, a uniform weight, and a spatial decomposition or count share that gives the same global markers on one rank and on several (`MarkerLoad`, `mpiparticles.loading`; `plasma-params` is a dependency).
- The Boris kernels (`boris_velocity`, `relativistic_boris_velocity`, `push_boris`,
  `push_relativistic_boris`) take float32 markers: Pyccel `TypeVar` versions, and CUDA
  templates whose float instance has no double arithmetic (float overloads of the device
  functions in `boris.cuh`). `boris_velocity` and `boris_push` push a float32 array or store
  in place, without a float64 copy.
- `migrate_all(stores, decomposition)`: the markers of several stores (the species of a model)
  in one exchange, so the ranks wait for the slowest one once per step instead of once per
  store. Stores with fewer velocity components are padded; `migrate` is `migrate_all` of one
  store.
- `keep_owned(store, decomposition, start)` and `ParticleStore.compact(start)`: only the rows
  from `start` on, for the markers an injection appended (every rank alike).
- The sort of a float32 `ParticleStore` gathers its float32 rows with the threaded
  `gather_row` kernel too (as int32 bits), instead of NumPy's single-threaded `take`;
  `gather_row` is generic over int32 and int64 rows (a Pyccel `TypeVar`).
- `SurfaceSource` and `object_surface_segments` take any shape with simgeometry's
  `outlines()`, such as an emitter tip (`EmitterTip2D`): its loops as polylines of chords at
  most a thousandth of its size. A cylindrical surface source emits nothing from the segments
  below the axis, the mirror half of such an outline.
- `SurfaceSource` emits from 3-D shapes too: `object_surface_triangles` gives the triangles
  of the shape's marching-cubes surface (simgeometry's `to_mesh`, which needs
  `simgeometry[mesh]`) with outward normals, cut to the domain, and the markers leave with
  two tangential Maxwellian components; `triangles` and `total_area` give the selected
  surface.
- Marker loading and injection, moved here from picnic. `mpiparticles.sampling`: Maxwellian
  velocities (`maxwellian_velocities`), the flux-weighted speeds of a plane source
  (`flux_speeds`), `quiet_start` (a Hammersley set) and `radical_inverse`, and importance
  sampling (`ImportanceSampling`, `PositionBias`): markers drawn from a sampling distribution
  with weight factors `f / s`. Every draw takes a NumPy or CuPy generator (`as_generator`). `mpiparticles.injection`: the timestep sources `PlanarFluxInjector1D` and
  `PlanarFluxInjector2D` (with `planar_flux_injector`), `UniformVolumeSource` and
  `ProfiledVolumeSource` (`cosine_profile`), `ChargeBalanceSource`, `ReemissionSource`,
  `SurfaceSource` and `SurfaceConversionSource` (`object_surface_segments`) and
  `DirectedSource` (`orthonormal_frame`). A source's `emit(dt, species)` returns one step's
  positions, velocities and weights for a `MarkerSpecies`, and `inject(store, dt, species)`
  adds them to a `ParticleStore`. New dependencies: scipy, simgeometry and methodcard (the
  method cards of the sources). Tutorial "Loading markers".

### Changed
- `migrate` and `migrate_all` send one float matrix per exchange: the markers' ids ride in its
  last column (two for float32 markers) as their raw int64 bits, so one `Alltoallv` (or
  `Neighbor_alltoallv`) carries floats and ids instead of two, and ids stay exact above
  `2**53`. Packing fills one output matrix directly (`xp.take` per field and store) instead of
  fancy-index, concatenate and transpose copies; on the laptop's 8 ranks of `vp1d_strong`
  `mpiparticles.migrate`'s own time fell from 2.1 to 1.7 ms per step.
- `migrate` and `migrate_all` pack and place markers on the device when the
  stores are CuPy arrays: the leaver mask becomes device indices (stream
  compaction), the rows are gathered on the device, the destinations stay
  there for `mpiarray.migrate`, and arrivals are written into the leavers' rows
  or appended on the device without host validation of every row. Only the
  per-rank counts and the scalar id maximum cross to the host. Leaver masks are
  validated before the exchange, and a wrong shape, dtype or number of masks
  raises on every rank (also on one rank, instead of being ignored).
- `as_generator(None)` returns the shared process generator of cunumpy's
  `random_streams` instead of a fresh generator seeded by the operating system, so that
  `random_streams.seed(seed, rank)` reproduces the draws of sources created without a seed.
  `make_generator`, `normal` and `uniform` are gone from `mpiparticles.sampling`: use
  `as_generator` and `random_streams.normal` and `random_streams.uniform` (with `rng=`).
- The GPU counting sort (`ParticleStore.sort_by_key` with `num_keys`) sorts the keys in the
  narrowest unsigned type that holds `0 .. num_keys` (uint16 for a few thousand cells)
  instead of int64: CuPy's radix sort makes one pass per key byte, so the argsort of
  22.5M keys takes 2.4 ms instead of 13 ms, with the same stable order.
- `ParticleStore.sort_by_key` gathers the 8-byte rows (float64 positions, velocities and
  weights, the int64 ids) with a compiled kernel, `gather_row`, on all OpenMP threads,
  instead of NumPy's single-threaded `take` (the rows of other sizes, and CuPy arrays, as
  before).
- `ParticleStore` holds about half the memory: `sort_by_key` reorders the fields in place
  through one scratch row (8 bytes per column, freed after the sort) instead of keeping a
  second full set of storage; `reserve` grows by a quarter (`GROWTH`) instead of doubling; a
  sort that leaves the capacity above twice the length gives the rest back (`SHRINK_ABOVE`).
  A sort rebinds the storage arrays only when it shrinks them.
- `ParticleStore.sort_by_key(keys, num_keys=...)`: with the number of keys (cell indices), a
  counting sort (the new host kernel `counting_sort`, Pyccel and NumPy), O(markers + keys), that
  returns where each key starts. The sort gathers into a second set of storage arrays, kept
  between sorts, and swaps it in, instead of allocating new arrays and copying them back.
  A sort of 0.4M markers by 32^3 cells: 11.7 to 8.2 ms on one core, the counting sort itself
  2 ms against 4.4 ms for the radix argsort.

### Fixed
- `ProfiledVolumeSource` in cylindrical `(x, r)` coordinates with a profile along r creates its
  `rate`. The rings were weighted by the mean radius of a uniform draw, so a profile `1 - r` on
  `[0, 1]` created 2/3 of the rate and a profile `r` 4/3 of it; the shape was right.
- `ProfiledVolumeSource` keeps a peak of its profile that is narrower than its table: the points of
  the profile are nodes of the table.
- `ProfiledVolumeSource` refuses a profile with a NaN or an infinite entry (`ValueError`).
- `SurfaceSource` and `SurfaceConversionSource` emit out of the wall of a hole (a plate minus a disc), and
  `object_surface_segments` gives its normals into the hole. They pointed into the solid, so the markers
  started there and flew into it. The same holds for the plane section of a shape with inverted operands.
- `SurfaceSource` in cylindrical `(x, r)` coordinates emits from the part above the axis of a segment that
  crosses `r = 0`, such as the ends of a cylinder drawn as a mirrored polygon. They emitted nothing and were
  missing from `total_area` and `rate`. `SurfaceConversionSource` leaves out the outline on and below the
  axis, and a marker that `offset` puts across the axis is reflected there. An outline with nothing above
  the axis is a `ValueError`.
- The guiding-centre CUDA kernels compile on a GPU: `guiding_centre.cuh` included `math.h`, which
  NVRTC does not have.
- Migrating a single float32 marker between ranks on a GPU no longer fails with
  `cudaErrorMisalignedAddress`: the received ids are copied to an int64 address.
- `ReemissionSource` in 2-D emits its net current per unit depth: `net_current_density /
  |q|` times the length of `y_range`. It left the length out, so a 4 cm line emitted 25
  times the set current density (0.75 instead of 0.03 A/m²).
- The `mpiparticles.relativity` helpers return arrays of the kind they are given: a NumPy
  array stays a NumPy array with the CuPy backend (they used `xp.asarray`, which moved it to
  the device), so host codes such as beamtracer can use them under CuPy.

### Added
- Relativistic Boris push: `boris_push(..., relativistic=True, speed_of_light=...)` and the same
  option of `boris_velocity` push the proper velocity `u = γv` (stored in `store.velocities`)
  with the relativistic Boris scheme: the electric half kicks change `u`, the rotation is by
  `q/m B dt / γ` with `γ` after the first half kick, and the positions move with `u / γ`. It
  keeps `|u|` exactly in a magnetic field, gyrates at `ω_c / γ`, keeps every marker slower than
  light and is the Boris step for `|u| ≪ c`. `mpiparticles.relativity` has `SPEED_OF_LIGHT`,
  `lorentz_factor`, `proper_velocity`, `coordinate_velocity` and `kinetic_energy`. The blocks,
  for fused pushes of other codes too: `mpiparticles_relativistic_boris` and
  `mpiparticles_lorentz_factor` in `boris.cuh`, `relativistic_boris_update` and
  `lorentz_factor` in `mpiparticles.kernels.boris` (NumPy/CuPy, and
  `RELATIVISTIC_BORIS_METAL_HEADER`) and in `boris_pyccel.py` (`@inline`, no locals); the
  kernels `push_relativistic_boris` and `relativistic_boris_velocity` (Pyccel, NumPy, CUDA,
  Metal). Tests of every backend against the Pyccel blocks, gyration, hyperbolic motion
  (second order), the relativistic E×B drift and the non-relativistic limit; a tutorial,
  "Relativistic markers".
- Guiding centres (drift-kinetic markers): `guiding_centre_push` (a `ParticleStore`) and
  `guiding_centre_step` (plain arrays) move the guiding centre and the parallel velocity by a
  kick and a drift (E×B, grad-B and curvature drifts, parallel electric and mirror forces, the
  magnetic moment kept): the kick of `v_par` at the start, then the midpoint rule for the
  drift. Along the field this is the symplectic kick-drift of a particle push (bounded energy,
  no spurious damping when coupled to a field solve) and store the velocity rebuilt in the new field, the gyrophase carried
  along; the fields come as a function of the positions (E, B, grad |B|, curvature).
  `magnetic_moment` gives `mu`. The per-marker arithmetic is two blocks in every backend, for
  fused pushes of other codes too: `mpiparticles/kernels/guiding_centre.cuh` (CUDA),
  `mpiparticles.kernels.guiding_centre` (NumPy/CuPy, and `GUIDING_CENTRE_METAL_HEADER`) and
  `guiding_centre_pyccel.py` (`@inline` `gc_rates`, `gc_velocity`, written by
  `_generate_guiding_centre_pyccel.py`), with the kernels `guiding_centre_rates` and
  `guiding_centre_velocity`. Tests of every backend against the Pyccel blocks, the drifts
  against their formulas, a mirror bounce with bounded energy, the invariant of the kick-drift
  map; a tutorial section.
- Tests that the hand-written CUDA (`boris.cuh`, on cunumpy's emulator), NumPy and Metal Boris
  updates compute what the Pyccel block `boris_pyccel.boris_update` computes, run in Python:
  the Pyccel block is the source of truth of the four versions.
- `mpiparticles/kernels/boris_pyccel.py`: the Boris update for Pyccel kernels, `@inline`
  `boris_update(vx, vy, vz, kx, ky, kz, tx, ty, tz)`, with the arithmetic of `boris.cuh`. A
  Pyccel kernel of any package imports it and cunumpy's kernel cache builds it with the kernel
  (needs cunumpy with dependency builds); Pyccel inlines it. It has no local variables, so it is
  safe inside `#$ omp parallel for` loops. `push_boris` and `boris_velocity` use it.

- The Boris velocity update as shared building blocks for fused pushes:
  `mpiparticles/kernels/boris.cuh` (the CUDA device function `mpiparticles_boris`, for
  `#include` with `include_dirs=xp.kernels.source_roots("mpiparticles")`), and in
  `mpiparticles.kernels.boris` the NumPy/CuPy version `boris_update(velocities, kick, t)` and
  the Metal one, `BORIS_METAL_HEADER`. mpiparticles' own CUDA, NumPy and Metal kernels use
  them; the Pyccel kernels keep the arithmetic inline.
- Metal versions (Apple-silicon GPU, float32) of the `push_boris` and `boris_velocity`
  kernels, and `mpiparticles.kernels.catalog` (`KERNELS`, `metal_kernel(name)`) as in the other
  packages; the `metal` extra installs MLX. Tests of the CUDA versions on cunumpy's emulator,
  and of `boris_push` and `boris_velocity` on CuPy arrays (cunumpy's fake CuPy).
- A live demo in the docs ("Live demo" under Getting started): two species drifting in
  crossed electric and magnetic fields, pushed with `boris_push` in the reader's browser
  (Pyodide, on the NumPy kernels), and a Pyodide workflow that imports the package and runs the
  demo there. `pyccel` is no longer a dependency in the browser (`sys_platform != "emscripten"`),
  where it cannot be installed; the kernels run their NumPy versions there.
- `boris_push` takes `dt` and `charge_over_mass` as one number or one value per stored marker
  (several species in one store, a charge state per marker, a step per marker), and
  `boris_velocity(velocities, e_field, b_field, dt, charge_over_mass)` is its velocity update
  alone on a plain `(3, N)` array, for codes that move the positions themselves (a new kernel,
  `mpiparticles.kernels.boris_velocity`). The tutorial "Pushing markers" shows both.
- `boris_push(store, e_field, b_field, dt, charge_over_mass)`: one Boris step of the stored
  markers in electric and magnetic fields given at them, in 1D3V, 2D3V and 3D3V. A compiled
  kernel, `mpiparticles.kernels.push_boris` (Pyccel on the CPU, with NumPy and CUDA versions),
  the first of mpiparticles' kernels; `pyccel` is a dependency now. A tutorial, "Pushing markers".
- `velocity_moments(velocities, weights, max_order=2, comm=None)`: the sums
  `sum w v_i v_j ...` of every order up to `max_order` over the markers of all ranks;
  `moment_indices` gives their order (each symmetric moment once), `moment_name` their letters
  and `moment_values` the per-marker products, which a deposit turns into moments on a grid.
- `phase_space_density(positions, velocities, weights, axes, comm=None)` and `BinAxis`: the
  weights binned on one to three phase-space axes over the bin volume, summed over the ranks
  (moved from picnic's `PhaseSpaceBinning`). A tutorial, "Moments and binning".
- `ParticleStore`: per-rank marker storage in component-major arrays (positions, velocities,
  weights, alive, int64 ids) on NumPy or CuPy, with `reserve`, `add`, `deactivate`, `remove`,
  `clear`, `compact`, `compact_if_needed`, `sort_by_key`, `snapshot`/`restore` and a plasmacoll
  `MarkerSet` view (`as_marker_set`).
- `IdAllocator`: globally unique int64 ids with a rank stride, independent of the decomposition.
- `Decomposition` protocol and the reference `BoxDecomposition`.
- `migrate` (collective, sends only the leavers, ids as int64), `keep_owned`, `global_count` and
  `gather_columns`.
- Tests that launch `mpiexec -n 2` and `-n 4` jobs, a tutorial ("Moving markers between ranks"),
  guides and an example.
- Opt-in scope-profiler regions (`mpiparticles.migrate`, `mpiparticles.compact`, ...) tagged
  `"mpiparticles"`: off unless the application enables the tag, for example with
  `scope_profiler.setup(enable_tags=["mpiparticles"])`. scope-profiler (>= 0.7.5) is a new
  dependency.

### Changed

- `__version__` is read from the installed package metadata, not hardcoded.
- Docstrings follow the NumPy convention.
- `ParticleStore.sort_by_key` sorts and gathers with `xp.algorithms.sort_by_key(..., axis=-1)`
  (cunumpy >= 0.7.1 gathers component-major arrays row by row) instead of its own row loop; the
  dead markers sort last behind a key above every alive one.

### Removed

- The template's console entry point, example tutorial, example script and `setup_project.sh`.

## [0.1.0] - 2026-10-05

### Added

- Package layout with a console entry point and pytest tests.
- Astro + Starlight documentation site with executed tutorials and a generated API reference.
- GitHub Actions for tests, ruff, pyright, tutorials, documentation and PyPI publishing.
