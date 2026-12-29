# CODEMAP: mpiparticles

mpiparticles is the marker (particle) layer of the max-models PIC codes. It keeps one rank's
markers in component-major arrays on NumPy or CuPy, gives them int64 ids that are unique
across ranks, and sends the markers that leave a rank's subdomain to the rank that owns them.
On top of that it has the marker physics that does not need a grid: the Boris push
(non-relativistic and relativistic), a guiding-centre push, marker loading (Maxwellians,
quiet starts, importance sampling) and the timestep sources that emit markers. It builds on
cunumpy (arrays and compiled kernels), mpiarray (the all-to-all exchange in `migrate`),
maybempi (a serial stand-in for mpi4py), simgeometry (boxes and shapes for the sources),
methodcard (method cards on the sampling and source functions) and scope-profiler. picnic
is the main user: its `particles/markers.py`, pushers and injectors build on it. patchwork
uses it only in a benchmark (`benchmarks/amrex/bench_particles.py`), and plasmacoll's
`MarkerSet` protocol is served by a view of the store.

## Layout

```
src/mpiparticles/
  __init__.py          public API (re-exports); registers the opt-in profiling tag
  store.py             ParticleStore, StoreSnapshot, MarkerView (the per-rank container)
  ids.py               IdAllocator: unique int64 ids by rank stride
  decomposition.py     Decomposition protocol, BoxDecomposition (reference)
  exchange.py          migrate, migrate_all (collective), keep_owned
  collective.py        global_count, gather_columns
  moments.py           velocity moments, moment_values for deposits, phase_space_density
  push.py              boris_push (on a store), boris_velocity (on plain arrays)
  relativity.py        proper/coordinate velocity, Lorentz factor, kinetic energy
  guiding_centre.py    guiding_centre_step / guiding_centre_push, magnetic_moment
  delta_f.py           maxwellian_log_f, loading_log_f, delta_weights, CosineProfile: the
                       control variate
  sampling.py          generators, Maxwellian and flux speeds, ImportanceSampling,
                       PositionBias, quiet_start (Hammersley)
  injection.py         MarkerSpecies and the timestep sources (plane, volume, surface, ...)
  _profiling.py        PROFILE_TAGS = ("mpiparticles",)
  _types.py            Array alias (NumPy or CuPy)
  kernels/
    __init__.py        KERNEL_PACKAGE = cunumpy KernelPackage("mpiparticles")
    catalog.py         KERNELS by name
    boris.py           NumPy/CuPy Boris blocks
    boris_pyccel.py    Pyccel @inline Boris blocks (imported by other packages' kernels)
    boris.cuh          CUDA device functions for the Boris blocks
    boris.hpp          the same functions for C++ kernels (includes boris.cuh)
    guiding_centre.py, guiding_centre_pyccel.py, guiding_centre.cuh
                       the same three for the guiding-centre blocks
    guiding_centre_star.cuh   the block with B*_par, one source for CUDA and C++
                       (its NumPy version is in guiding_centre.py)
    _generate_guiding_centre_pyccel.py   writes guiding_centre_pyccel.py
    <name>/            one folder per kernel: __init__.py, <name>_pyccel.py,
                       <name>_numpy.py, <name>_cuda.cu
                       (boris_velocity, push_boris, relativistic_boris_velocity,
                        push_relativistic_boris, guiding_centre_rates,
                        guiding_centre_velocity, delta_weights and delta_weights_profile;
                        gc_mapped_rates (C++, CUDA, NumPy);
                        counting_sort, compact_rows, gather_row and sort_rows
                        (C++, Pyccel, NumPy) are host kernels)
  tests/               pytest suite, plus _mpi_job.py run under mpiexec
tutorials/             Jupyter notebooks, converted into the docs
examples/owner_map.py  full example (BoxDecomposition owners), rendered into the docs
docs/                  Astro/Starlight site: guides (md), hero.py, live demo, tools/examples.py
```

## Main objects

| Object | File | What it does | Key members |
|---|---|---|---|
| `ParticleStore` | `store.py` | Markers of one rank: `positions (ndim, cap)`, `velocities (nvel, cap)`, `weights`, `alive`, `ids` (int64; none with `track_ids=False`, until `track_ids()`), named `extra` columns. The first `length` columns are in use (alive and dead). | `add`, `deactivate`, `remove`, `clear`, `compact`, `compact_if_needed`, `reserve`, `sort_by_key`, `active_*`/`set_active_*`, `snapshot`/`restore`, `track_ids`, `as_marker_set` |
| `StoreSnapshot` | `store.py` | Frozen copy of the first `length` columns and the id counter. | `length` |
| `MarkerView` | `store.py` | Marker-major `(N, ndim)` transposed view of a compacted store; plasmacoll's `MarkerSet` protocol without importing plasmacoll. | `positions`, `velocities`, `weights`, `remove(mask)`, `add(...)` |
| `IdAllocator` | `ids.py` | Rank `r` of `size` hands out `r, r+size, ...`; no communication. | `allocate`, `advance_past`, `next_id` (settable), `from_comm` |
| `Decomposition` | `decomposition.py` | Protocol: `comm`, `rank`, `size`, `owners(x)`, `owned_mask(x)`. | (protocol) |
| `BoxDecomposition` | `decomposition.py` | Box split into equal blocks, ranks row-major; periodic axes wrap; out-of-range positions go to the edge block. | `owners`, `owned_mask`, `bounds(rank)` |
| `migrate` | `exchange.py` | Collective: sends the leavers with `mpiarray.migrate`, marks them dead, appends arrivals with their ids. | returns `(sent, received)` |
| `migrate_all` | `exchange.py` | Collective: `migrate` of several stores in one exchange; a tag column says which store a row belongs to. | returns `[(sent, received), ...]` |
| `keep_owned` | `exchange.py` | Not collective: drop markers this rank does not own (after a global load). | |
| `global_count`, `gather_columns` | `collective.py` | Alive count over ranks; concatenate `(ncomp, n)` columns on the host. | |
| `velocity_moments`, `moment_indices`, `moment_name`, `moment_values` | `moments.py` | Weighted moments `sum w v_i v_j ...` of every order up to `max_order`, each symmetric one once; `moment_values` gives the per-marker products for a grid deposit. | |
| `phase_space_density`, `BinAxis`, `bin_axes` | `moments.py` | Weight per bin over the bin volume on 1-6 axes (`x`..`z`, `vx`..`vz`), summed over ranks. | |
| `filled_bins`, `merge_filled_bins` | `moments.py` | Only the bins that hold markers and their weight, for many axes; the sum of several. | |
| `boris_push`, `boris_velocity` | `push.py` | One Boris step of a store / of a plain `(3, N)` velocity array; scalar or per-marker `dt` and `q/m`; `relativistic=True` pushes proper velocities. | |
| `lorentz_factor`, `proper_velocity`, `coordinate_velocity`, `kinetic_energy`, `SPEED_OF_LIGHT` | `relativity.py` | Conversions for the relativistic push. | |
| `guiding_centre_step`, `guiding_centre_push`, `magnetic_moment` | `guiding_centre.py` | Drift-kinetic kick-drift step; fields given as a callable `fields(points) -> (E, B, grad_B, kappa)`. | |
| `mapped_guiding_centre_step`, `mapped_guiding_centre_push` | `guiding_centre.py` | The same step in the logical coordinates of a map, with `B*_par`; `fields(points) -> (E, B, grad_B, curl_b, inverse_jacobian)`. Raises where `B*_par < MIN_PARALLEL_FIELD * B`. | `iterations` |
| `delta_weights`, `loading_log_f`, `maxwellian_log_f`, `CosineProfile` | `delta_f.py` | Weights of `f - f0` for a Maxwellian `f0`: `w (1 - f0(x, v)/f_p)`, with `ln f_p` from the load in the store's extra column `log_f`; `f0` is homogeneous or has the cosine profiles of density and temperature of a `CosineProfile`. | `CosineProfile.of_loading`, `factors` |
| `ImportanceSampling`, `PositionBias` | `sampling.py` | Draw from a sampling distribution `s` and weight by `f / s` (temperature ratio, drift, position bias). | `sample_maxwellian`, `sample_flux_speeds`, `sample_transverse`, `sample_positions`, `mean_bias` |
| `maxwellian_velocities`, `flux_speeds`, `quiet_start`, `radical_inverse`, `as_generator` | `sampling.py` | Basic draws on a NumPy or CuPy generator; `as_generator` gives cunumpy's `random_streams` generators. | |
| `MarkerSpecies` | `injection.py` | Charge, mass, marker weight, thermal speed, `ndim`, `nvel` of an emitted species. | `thermal_velocity_at`, `emitted_charge` |
| Sources | `injection.py` | `PlanarFluxInjector1D/2D` (+ `planar_flux_injector`), `UniformVolumeSource`, `ProfiledVolumeSource` (+ `cosine_profile`), `ChargeBalanceSource`, `ReemissionSource`, `SurfaceSource`, `SurfaceConversionSource`, `DirectedSource` (+ `orthonormal_frame`). | `emit(dt, species)`, `inject(store, dt, species)`, `flux_fraction`, `markers_per_step` |
| `KERNELS` | `kernels/catalog.py` | The compiled kernels by name. | |

Not everything is re-exported from `mpiparticles`: the sources, most of `sampling` and the
kernel blocks are imported from their modules (`mpiparticles.injection`, ...).

## How it fits together

A typical PIC step on one rank (as picnic does it):

1. **Set up.** `BoxDecomposition(comm, lower, upper, proc_sizes)` (or the caller's own
   `Decomposition`), and `ParticleStore(ndim, nvel, id_allocator=IdAllocator.from_comm(comm))`.
   For grids copied on every rank the decomposition may use `COMM_SELF`, but the allocator
   should still use the world rank and size (`ids.py` docstring).
2. **Load.** Draw positions and velocities with `sampling.py` (`maxwellian_velocities`,
   `quiet_start`, `ImportanceSampling.sample_maxwellian` which returns weight factors), then
   `store.add(positions, velocities, weights)`. If every rank loaded the same global set,
   `keep_owned(store, deco)` keeps each rank's share.
3. **Inject.** Each step a source's `inject(store, dt, species)` calls its `emit`
   (positions, velocities, weights of this step) and `store.add`. Sources carry the
   fractional marker to the next step (`_CountedSource._count`) and emit only
   `flux_fraction` of their rate when several ranks share them.
4. **Push.** The caller gathers E and B at the markers (mpifield or prescribed) as `(3,
   length)` or `(3,)` and calls `boris_push(store, E, B, dt, q_over_m)`. With scalar `dt`
   and `q/m` it runs the fused kernel `push_boris` (or `push_relativistic_boris`); with
   per-marker arrays it runs `boris_velocity` and does the drift in array code.
   `guiding_centre_push` instead calls `fields` three times per step (start, midpoint, end)
   and runs `guiding_centre_rates` and `guiding_centre_velocity`.
5. **Boundaries.** The caller decides which markers are lost and calls
   `store.deactivate(mask)`; dead columns stay until `compact`.
6. **Migrate.** `migrate(store, deco)` (collective): `_leavers` tests every column with
   `owned_mask` (`PatchOwners` uses patchwork's compiled `owner_mask`), `owners` is
   evaluated only for the leavers from their packed positions, positions/velocities/weights
   and extra columns are packed into one float matrix and ids ride in its last column(s)
   through `mpiarray.migrate`; leavers are marked dead, arrivals placed into those rows or
   appended with `add(..., ids=...)`, which moves the allocator past them.
7. **Tidy and sort.** `compact_if_needed()` (default: more than 25% dead), or
   `sort_by_key(cell_index, num_keys)` before a deposit: counting sort (Pyccel kernel
   `counting_sort`) for a dense key range or a given `num_keys` on the host, cunumpy's
   compiled radix `sort_by_key` otherwise and on CuPy; returns where each key's markers
   start. On the host one `sort_rows` call reorders every field in place on the OpenMP
   threads; on CuPy `_gather` takes one row at a time through a scratch row, or, with
   `double_buffer=True`, `_gather_and_swap` writes a second set of the arrays.
8. **Diagnostics.** `velocity_moments`, `phase_space_density`, `global_count`,
   `gather_columns` (all collective, no MPI call when serial). `moment_values` feeds a grid
   deposit (mpifield's `Field.deposit_density`).
9. **Checkpoint.** `snapshot()` / `restore()` (includes the id counter).

**Compiled kernels.** Each kernel lives in `kernels/<name>/`, and its `__init__.py` is
`kernel = KERNEL_PACKAGE.from_folder(__name__)` (cunumpy's `KernelPackage`). Calling
`kernel(...)` dispatches on the arrays: CuPy arrays run `<name>_cuda.cu` (NVRTC), host
arrays run `<name>_pyccel.py` compiled with Pyccel on first use (OpenMP loops), or
`<name>_numpy.py` when Pyccel is missing (Pyodide in the browser). The per-marker arithmetic exists as shared blocks in
three flavours with the same arithmetic: `kernels/boris.py` and `kernels/guiding_centre.py`
(NumPy/CuPy), `boris_pyccel.py` and `guiding_centre_pyccel.py`
(Pyccel `@inline`), and `boris.cuh` / `guiding_centre.cuh` (CUDA). picnic's own fused
kernels import these blocks (`from mpiparticles.kernels.boris_pyccel import boris_update`).

**MPI.** Only `migrate`, `global_count`, `gather_columns`, `velocity_moments` and
`phase_space_density` communicate. All of them skip MPI when `comm` is `None` or has one
rank. `BoxDecomposition(None, ...)` uses `maybempi.get_mpi().COMM_WORLD`, a serial stand-in
when mpi4py or a launcher is absent.

**GPU.** All storage is allocated through `cunumpy` (`xp`), so the backend decides NumPy or
CuPy. Moments, densities and `gather_columns` return NumPy arrays on the host.

## Where to look for ...

- Change the storage layout, growth or compaction → `store.py`: `ParticleStore._allocate`,
  `reserve`, `compact`, `_keep_first`.
- Sorting markers by cell → `store.py`: `sort_by_key`, `_counting_sort`, `_sort_rows`,
  `_gather`, `_gather_and_swap`; `kernels/counting_sort/`, `kernels/sort_rows/`.
- Checkpoint format → `store.py`: `StoreSnapshot`, `snapshot`, `restore`.
- The plasmacoll collision interface → `store.py`: `as_marker_set`, `MarkerView`.
- How ids are made unique / restored → `ids.py`: `IdAllocator.allocate`, `advance_past`,
  `next_id` setter.
- A new domain decomposition → implement the `Decomposition` protocol in
  `decomposition.py`; `BoxDecomposition` is the template.
- What `migrate` sends and how → `exchange.py`: `migrate`, `_migrate`, `_leavers`,
  `_pack_into`, `_place_arrivals`; compaction -> `store.py`: `compact`,
  `kernels/compact_rows/`.
- A new velocity moment or binning → `moments.py`: `moment_indices`, `moment_values`,
  `BinAxis`, `phase_space_density`, `filled_bins`.
- Change the Boris scheme → the three block files `kernels/boris.py`,
  `kernels/boris_pyccel.py`, `kernels/boris.cuh`, then the kernels in
  `kernels/push_boris/`, `kernels/boris_velocity/` (and the relativistic folders);
  the Python wrapper is `push.py`.
- Change the guiding-centre equations → `kernels/guiding_centre.py`,
  `kernels/guiding_centre.cuh`, and regenerate `kernels/guiding_centre_pyccel.py` with
  `kernels/_generate_guiding_centre_pyccel.py`; the scheme is `guiding_centre.py`. Those with
  `B*_par` → `guiding_centre_star_rates` in `kernels/guiding_centre.py` and
  `kernels/guiding_centre_star.cuh`.
- Add a kernel → a new `kernels/<name>/` folder with the same files, and its name in
  `KERNEL_NAMES` in `kernels/catalog.py`; tests in `tests/test_kernels.py`.
- Relativistic conversions → `relativity.py`.
- Velocity or position sampling, importance weights → `sampling.py`: `ImportanceSampling`,
  `PositionBias`, `maxwellian_velocities`, `flux_speeds`, `quiet_start`.
- A new marker source → `injection.py`: subclass `_CountedSource` (fixed rate) or
  `_Source`, implement `emit`; add a `@method` card like the others.
- Emission from 2D/3D object surfaces → `injection.py`: `SurfaceSource`,
  `object_surface_segments`, `object_surface_triangles`, `SurfaceConversionSource`.
- Profiling regions → `_profiling.py`, and the `sp.profile`/`sp.region` calls named
  `mpiparticles.<operation>` in each module.
- Public API list → `__init__.py` (`__all__`).

## Tests, examples and docs

- Tests are in `src/mpiparticles/tests/`, one module per source module: `test_store.py`,
  `test_ids.py`, `test_decomposition.py`, `test_moments.py`, `test_push.py`,
  `test_relativistic.py`, `test_guiding_centre.py`, `test_mapped_guiding_centre.py`, `test_sampling.py`,
  `test_quiet_start.py`, `test_injection.py`, `test_kernels.py`, `test_profiling.py`,
  `test_serial.py` (no MPI call on one rank). `conftest.py` has `FakeComm` and
  `filled_store`.
- `test_mpi.py` runs `tests/_mpi_job.py` under `mpiexec -n 2` and `-n 4` (also with ids
  above `2**53`); it is skipped without `mpiexec` and mpi4py.
- `test_kernels.py` compares the CUDA versions (run on the CPU through cunumpy's CUDA
  emulator) against the CPU ones.
- Coverage omits the Pyccel kernel files and the tests (`pyproject.toml`).
- Tutorials (`tutorials/*.ipynb`): `moving_markers`, `delta_f_markers`, `moments_and_binning`,
  `pushing_markers` (Boris and guiding centre), `tokamak_orbits`, `relativistic_markers`, `loading_markers`;
  `index.ipynb` lists them. `make docs-notebooks` executes and converts them.
- `examples/owner_map.py` is rendered by `docs/tools/examples.py` into "Full examples".
- `docs/src/content/docs/guides/` has the hand-written guides (store, ids, migration,
  profiling); `docs/src/components/mpiparticles_demo.py` is the in-browser live demo
  (Pyodide, NumPy kernels); `docs/hero.py` draws the home-page figure under `mpiexec -n 4`.
- `README.md` is rendered from `README.qmd` (`make readme`).

## Conventions and gotchas

- Arrays are component-major everywhere: positions `(ndim, N)`, velocities `(nvel, N)`,
  fields at markers `(3, N)`. `MarkerView` is the only marker-major interface.
- `nvel >= ndim`; the push and guiding-centre step need `nvel == 3`. In 1D/2D the first
  `ndim` velocity components move the positions.
- SI units in the push docstrings (V/m, T, s, C/kg); `speed_of_light=1.0` for normalised
  units. With `relativistic=True` the store holds proper velocities `u = gamma v`.
- `store.length` counts dead columns too. `boris_push` pushes all `length` columns,
  dead ones included; `guiding_centre_push` moves only the alive ones.
- `reserve`, `sort_by_key` and `restore` can rebind the storage arrays: views taken before
  are stale. With `double_buffer=True` every sort on a GPU does (`alive` excepted).
- A store with `track_ids=False` has no id row: `add` returns None, `ids` raises, and the
  kernels get a one-entry placeholder. Turn ids on (`track_ids()`) on every rank alike.
- `add` without `ids` allocates new ids; with `ids` it keeps them and advances the
  allocator. Ids travel as int64 in `migrate`, never cast to float.
- Every position must have an owner (`Decomposition` contract); `BoxDecomposition` puts
  out-of-range and NaN positions in an edge block.
- Pyccel kernels need C-contiguous arrays with row-major strides; `push.py` (`_row_major`,
  `_at_markers`) and `guiding_centre.py` (`_contiguous`, `_c_order`) copy where needed.
- The Pyccel blocks have no local variables (they are inlined into OpenMP loops), which is
  why `guiding_centre_pyccel.py` is generated; edit the generator, not the output.
- Kernel builds are cached under `MPIPARTICLES_KERNEL_CACHE` (default
  `~/.cache/mpiparticles/kernels`); `MPIPARTICLES_OPENMP=0` builds serial (cunumpy's
  `PyccelCache` derives the names from the package).
- Profiling regions are opt-in: enable with
  `scope_profiler.setup(enable_tags=["mpiparticles"])`; the tag is also registered as a
  `scope_profiler.opt_in_tags` entry point in `pyproject.toml`.
- Sources draw from their own generator (`rng`: NumPy or CuPy generator, or a seed).
- `pyproject.toml` `[tool.uv.sources]` takes max-models dependencies from their `devel`
  branches; `main` and releases use PyPI only (CI checks the wheel has no direct references).
