# Scans and parallelism

Most neoclassical work is many independent solves: a range of $E_r$, a set of
flux surfaces, a collisionality sweep, a resolution ladder. DKX runs on one
node (a multicore CPU or the node's GPUs) and gets its throughput from
running those independent solves together, not from splitting one linear
system across machines. There are three levels:

| level | tool | parallelism |
|---|---|---|
| declarative scan of a case | `[scan]` + `dkx scan` | one derived case after another, resumable |
| batched solves in Python | `batched_er_scan`, `batched_surface_scan`, `batched_solve` | `jax.vmap` in memory-bounded chunks, optionally across devices, optionally differentiable |
| inside one solve | CPU threads (`--cores`), subsystem batching | XLA thread pool; independent Legendre chains |

## Declarative scans

A `[scan]` table turns one case into many ({doc}`inputs`):

```toml
[scan]
combine = "cartesian"     # every combination; "zipped" walks the axes together
resume = true
output = "outputs/er_scan.nc"
max_cases = 10000

[[scan.axis]]
path = "electric_field.value_kV_m"
values = [-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0]

[[scan.axis]]
path = "species[deuterium].temperature_scale"
values = [0.8, 1.0, 1.2]
```

```console
dkx validate case.toml       # prints the expanded case count and the limit
dkx scan case.toml           # runs 21 derived cases, writes one result
dkx plot outputs/er_scan.nc  # observables against the scan axis
```

Axis paths are limited to `electric_field.value_kV_m`, the four
`resolution` sizes, `solver.relative_tolerance`, `solver.memory_fraction`,
and `species[NAME].density_scale` / `temperature_scale`, which multiply that
species' whole profile. The count is checked against `max_cases` before
anything runs.

Each derived case is an ordinary case with its own `case_id`. The scan solves
them in sequence and writes one result with a `case` dimension holding each
case's ID, status and axis values, and the largest absolute particle flux,
heat flux and parallel current over its surfaces and species ({doc}`outputs`).

- **Failures do not discard work.** A point that raises is recorded as
  `failed: <reason>`, the scan continues, the file is written, and `dkx scan`
  exits 1.
- **Resume is keyed by content.** With `resume = true`, a point whose
  `case_id` is already in the output file is not solved again. Editing the case
  changes the IDs of the affected points, so they rerun instead of reusing
  rows computed for different physics. `--no-resume` reruns everything.

The scan output path is used as given (relative to the working directory),
unlike `[output].file`, which is resolved beside the case file.

## Batched solves

`dkx.batch` wraps `jax.vmap` over solves that share one discretization and
differ only in a few physics leaves:

```python
import dkx, jax.numpy as jnp

case = dkx.Case.from_file("examples/tutorials/08_ambipolar_er.toml")
problem = dkx.prepare_er_scan(case, surface_index=1)     # geometry, grids, collisions once

scan = dkx.batched_er_scan(problem, jnp.linspace(-5.0, 5.0, 21), devices="auto")
jr = scan.radial_current            # J_r = sum_s Z_s Gamma_s per E_r (normalized)
ok = scan.algebraic_converged       # one boolean per E_r
```

`prepare_er_scan` builds everything that does not depend on $E_r$ from a native
case without solving; the prepared problem takes $E_r$ in kV/m. It supports the
native domain (DKES trajectories, no $\Phi_1$) and holds geometry, profiles and
collision coefficients fixed: prepare again after changing the case.
`batched_surface_scan(operators)` solves a set of surfaces, and
`batched_solve(op, batch_leaves)` batches arbitrary operator leaves.

The returned `BatchedSolveResult` carries `states`, `moments` (SFINCS
normalization), `radial_current`, the requested `method` and the
`executed_method` per element, the chunking actually used (`chunk_size`,
`n_chunks`), and the admission evidence:

| field | meaning |
|---|---|
| `residual_norms` | $\lVert Ax-b\rVert$ recomputed from the original operator and the returned state |
| `relative_residual_norms` | the same divided by $\lVert b\rVert$ (0 for a zero drive with zero residual, otherwise infinite) |
| `algebraic_converged` | finite state, drive and residual, and relative residual within the tolerance; independent of the solver's own success flag |

`algebraic_converged` is algebraic admission only; it does not certify grid
resolution or physics. By default the memory-bounded structured route returns
only the low-order Legendre blocks with a zero tail. Its moments can be
accurate while that state fails the full equation, so pass
`retain_full_state=True` whenever the states themselves are used or the full
residual matters; chunk sizing then includes the larger working set.

`differentiable=True` keeps the batch inside `jax.grad` and `jax.jit`
({doc}`../numerics/differentiation`).

### Memory budget

The batch runs in
`jax.lax.map` chunks sized from the per-solve footprint of the route that
`auto` will take and the available device (or host) memory. A solve that routes
to the memory-bounded structured kernel is charged its truncated working set,
not a full-band factorization it never allocates. `memory_budget_gb` overrides
the budget for both the chunk planner and each element's route choice, so a
tight budget cannot size a small chunk and then let an element pick a route
that does not fit; `max_batch` caps the chunk size. On a CPU, a ten-field scan
with `max_batch=1` needed about a third of the memory of one full batch on the
two grids measured (0.94 against 2.85 GiB, 1.19 against 3.81 GiB). The run time
can go either way, so measure it on your grid. The budget is an estimate,
not an allocation limit, and reverse-mode differentiation can keep residuals
across chunks: measure a gradient's peak memory separately.

### Devices

`devices="auto"` uses every local device of the selected backend; a sequence
selects distinct devices. On a shared machine, `DKX_DEVICES=N` (or
`dkx --devices N`) limits `"auto"` to the first `N` local devices, and `1`
keeps every batch on one; `CUDA_VISIBLE_DEVICES` chooses which cards JAX sees
at all. `solvax.chunk_map(mesh=)` runs the memory-budgeted map on each
device's share of the batch, including inside `jax.jit` and `jax.grad`. With
fewer than two devices, or fewer cases than devices, the single-device path
runs. The batch is padded by repeating its last case to equal shares and
trimmed back in order, and padding never reaches objectives or gradients.
`tests/test_batch.py` checks the shard placement, agreement with one device,
uneven batches, JIT and gradients on two forced CPU devices; forced CPU devices
share one thread pool and demonstrate correctness, not speedup. A single solve
always runs whole on one device.

### Using a cluster node, and several nodes

A DKX solve runs whole in one process, so the unit of parallel work is the
solve. Within a node, one process uses its cores through XLA's thread pool,
a batched scan spreads its solves over the node's GPUs, and `--jobs` runs the
points of a file-based $E_r$ scan in threads. Across nodes, launch one `dkx`
process per node, each on its own deck or share of the scan (a Slurm job
array, or one `srun -N 1 -n 1` per deck inside an allocation). Launching one
deck as a step of several tasks runs that many copies of the same solve.

```python
# one node, four GPUs: a quarter of the points on each
scan = dkx.batched_er_scan(problem, er_values, devices="auto")
```

```bash
# two nodes, two decks, one process each
srun -N 1 -n 1 --gpus=4 dkx run a.toml --out a.nc &
srun -N 1 -n 1 --gpus=4 dkx run b.toml --out b.nc &
wait
```

| Setting | Default | Use |
| --- | --- | --- |
| `devices="auto"` (in `batched_er_scan`, `batched_surface_scan`, `batched_solve`) | `None` (single device) | Splits batched scans across all visible GPUs/devices through `solvax.chunk_map(mesh=)`, a one-axis device mesh in which each device maps its own part in chunks (pass a device sequence to restrict) |
| `memory_budget_gb=`, `max_batch=` | auto from device memory | Bounds per-chunk working set and caps chunk size in batched scans |
| `DKX_CORES` / `--cores` | XLA `min(8, cores)`, BLAS `min(4, cores)` | Pins XLA threads (`NPROC`) and sets single-thread BLAS to avoid oversubscription; `0` lets XLA size the pool |
| `DKX_CPU_DEVICES` | unset | Exposes logical host CPU devices before JAX import (for sharding tests; use `DKX_CORES` for CPU speed) |
| `jobs=` in `run_er_scan`, `dkx scan --jobs N` | `1` | $E_r$ points solved in N threads of one process; results keep the order of the values. The memory guard admits each solve by itself, so keep N times one solve within the node's memory |
| `DKX_DISTRIBUTED=1` with `DKX_COORDINATOR_ADDRESS`, `DKX_COORDINATOR_PORT`, `DKX_PROCESS_ID`, `DKX_PROCESS_COUNT` | off | Starts `jax.distributed` for user code that builds its own multi-process mesh; no DKX solve needs it |

### Measured gain

Because `vmap` amortizes per-solve dispatch, batching beats a Python loop even
on a CPU: about 9.5× for an $E_r$ scan and 6.4× for a surface scan
(`python tools/benchmarks/batched_scan.py` reproduces both). The larger gain is
on a GPU, where one solve runs at about CPU speed and a batch fills the device;
iterative and small single solves are slower on a GPU than on a CPU because
they are dominated by serial, dispatch-bound iterations
({doc}`../benchmarks/performance`).

Across the GPUs of one node (Perlmutter GPU node, 4× A100-SXM4-80GB, a 334,566-unknown deck, compiled
scans): 64 points take 13.1 s on one GPU, 8.0 s on two and 4.0 s on four, with peak
memory per GPU falling from 1.9 to 1.1 GiB; 16 points per GPU take 4.0 s on one to four.
`tools/benchmarks/batched_scaling.py` records these numbers (`MODE = "measure"`, with
`DEVICE_COUNTS` and `POINTS_PER_DEVICE` set at the top) and draws the README figure
from them (`MODE = "plot"`).

### Radial ambipolar profiles

`dkx.representative.radial_profiles` runs one batched $E_r$ scan per surface
and refines the selected root. Its defaults:

- Only fields with `algebraic_converged` are bracketed. A failed solve can
  manufacture a sign change, so uncertified fields are listed in
  `uncertified_er` and never interpolated.
- Each surface also samples the neighbouring surface's root (`er_seed`). The
  root moves continuously with radius, so the seed narrows the bracket that
  root refinement starts from, and a root found past the negative edge is
  sampled directly on the next surface instead of probed for again.
- Extension probes past the negative edge merge into the scan instead of
  triggering a second full scan.
- A surface that fails is recorded with `evaluation_status = "solve_failure"`
  and its exception; the remaining surfaces still run.

Each record carries the `resolution` it was solved at. That is not a
convergence certificate: check $E_r$ with `dkx converge`.

## Inside one solve

### CPU threads

XLA sizes its host thread pool once, when the CPU backend starts, so thread
control must be set before JAX is imported. The CLI does it:

```console
dkx --cores 4 run case.toml        # or: export DKX_CORES=4 before starting Python
```

`DKX_CORES=N` pins the pool to N threads (applied as `NPROC`, which XLA reads,
together with the OpenMP/OpenBLAS pools, which then get one thread); `0` lets
XLA size it. With neither `DKX_CORES` nor `NPROC` set, DKX gives XLA
`min(8, cores)` threads and the host BLAS (`OMP_NUM_THREADS`,
`OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`) `min(4, cores)`, counting the cores
`taskset` allows: the measured XLA optimum is 4–8 threads, a full-width pool on
a many-core host is slower, and a single BLAS thread would leave the
sequential LAPACK calls of the structured elimination on one core
({doc}`../numerics/compilation_and_parallelism`). Explicit BLAS variables
always win. `DKX_CPU_DEVICES` forces several host devices for
multi-device tests; it shares the same pool and does not speed anything up.

### When to change the defaults

Defaults: one solve on one device, the first of JAX's default backend; a batch spreads over every local device; the threads are as above. Float64 is enabled at import. The `dkx` command sets on-demand GPU memory capped at 90% of the card; the Python API leaves JAX's preallocation (75%) unless you set it.

| Setting | Default | Change it when |
| --- | --- | --- |
| `DKX_CORES` / `--cores` | XLA `min(8, cores)`, BLAS `min(4, cores)` | Several processes share a node: give each its share |
| `devices=`, `DKX_DEVICES` / `--devices` | `"auto"`: every local device | Other people use the machine's GPUs: `DKX_DEVICES=1` keeps a batch on one; `devices=None` or a sequence in Python |
| `CUDA_VISIBLE_DEVICES` | every card | Choose which GPUs this process sees at all (one task per GPU under Slurm) |
| `memory_budget_gb=`, `max_batch=` | a fraction of the device memory, or of the RAM | A batch should leave room for something else, or a chunk should stay small |
| `DKX_TIER1_MEMORY_BUDGET_GB`, `DKX_KRYLOV_MEMORY_BUDGET_GB` | 8 GB for the direct route; a quarter of the free memory for the Krylov basis | A single solve should take a different route or restart length |
| `XLA_PYTHON_CLIENT_PREALLOCATE` | `false` for the CLI, JAX default in Python | Python processes share a GPU: set `false` |
| `XLA_PYTHON_CLIENT_MEM_FRACTION` | `0.9` for the CLI, JAX's `0.75` in Python | A large deck in Python: set `0.9` (W7-X drifts, 1.52M unknowns, 40 GB A100: out of memory at 0.75) |
| `DKX_COMPILATION_CACHE_DIR`, `DKX_DISABLE_COMPILATION_CACHE` | cache on | The home filesystem is slow or small, or a cluster needs a shared path |
| `DKX_CPU_DEVICES` | not set | Only for multi-device tests; it is not faster |

### Subsystem batching

The memory-bounded structured direct kernel eliminates
$B = n_\text{species}\times n_x$ independent (species, speed) chains.
`dkx.solve.solve(subsystem_batch=...)` sets how many are eliminated at once;
every width computes identical per-chain arithmetic, trading memory for
concurrency. The default `"auto"` uses width 1 on CPU, where XLA runs the batch
axis of LAPACK calls serially, and the widest width that fits the memory budget
on accelerators ({doc}`../numerics/compilation_and_parallelism`).

## Ambipolar root search

`dkx.find_ambipolar_er` runs the Brent search of SFINCS `ambipolarSolver.F90`
one kinetic solve at a time. Its defaults, and why:

- Each field is solved once and seeds the next solve from the nearest solved
  field. The selected root is not solved again: every accepted state already
  passes the original-equation check.
- The preconditioner is rebuilt at every field. Brent's first two fields are
  the bracket ends, and a preconditioner reused across them stalled a W7-X
  solve for over 2,400 s; {doc}`../numerics/factor_reuse` has the
  measurements. `precond_window` opts into bounded reuse.
- `current_tol = 1e-6` is relative to the largest $|J_r|$ seen while
  bracketing, so it means the same thing in any normalization.
- A field that no solve can certify ends the search with
  `status = "solve_failure"` and the attempts in `failures`, so a loop over
  surfaces keeps going. `wall_time_s` and `n_solves` give the cost.

## Radius and $E_r$ scans of a SFINCS deck

A deck that needs the full trajectories (`includeXDotTerm`,
`includeElectricFieldTermInXiDot`) has no native `[scan]` equivalent: the native
route runs DKES trajectories only. `dkx scan input.namelist` covers it and picks the
scan from the deck's `!ss scanType` (1: convergence, 2: $E_r$, 3: generic variable,
4: radius, 5: radius × $E_r$; Python: `dkx.scan`; the key names are in
{doc}`sfincs_workflow`).

An $E_r$ scan solves one deck at several $E_r$ values and writes
`Er<value>/sfincsOutput.h5` per point. A point that fails is reported and the
scan continues: the failures go to `scan_failures.json` beside the points, and
the command exits 1. A rerun with `--skip-existing` solves only the missing
points. Scans whose shared batch would be a traced GMRES (full Fokker–Planck
with the $E_r$ terms) are solved point by point, so each point gets the
preconditioner escalation of the single solve.

`scanType = 4` (one solve per radius at the deck's own $E_r$) and `scanType = 5` replace upstream `sfincsScan` with the same setting. It reads the
deck's `!ss` lines and a profile file, and runs the $E_r$ scan at every radius:

```console
dkx scan input.namelist --profiles profile_HH --out-dir scan
```

- Radii: `!ss Nradius`, `!ss rN_min`, `!ss rN_max`, or `--radii 0.1 0.3 0.5`.
- Profile file: first data line is the radial coordinate (`3` rN, `1` psiN),
  then one row per radius, `rN nErs Ermin Ermax n_i T_i n_e T_e`, with $n$ in
  $10^{20}\,\mathrm{m^{-3}}$ and $T$ in keV. `nHats`, `THats` and the gradients
  are interpolated and differenced from it at each radius; $E_r$ values come
  from `nErs`, `Ermin`, `Ermax` there, or from `--er MIN MAX N`.
- The deck must use `inputRadialCoordinate = 3`, one ion and one electron
  species, and species gradients given as `dNHatdrHats`, `dTHatdrHats` with
  `Er`. Those keys, `rN_wish`, `nHats` and `THats` are overwritten per radius.
- Output: `scan/rN_<radius>/Er<value>/sfincsOutput.h5` (`scan/rN_<radius>/sfincsOutput.h5` for type 4) and, if any point failed,
  `scan/scan_failures.json` (`rN`, `Er`, `reason`).
- A malformed `!ss` line stops the run before any solve and names the line, for
  example `input.namelist:11: cannot read a number from '!ss ErMax = 20:.0d+0'`.

## Namelist-route parallelism

| control | effect |
|---|---|
| `dkx scan --jobs N` | parallel threads over $E_r$ points (`!ss` scanType 1 and 3 decks run their points one after another) |
| `--distributed` with `--process-id`, `--process-count`, `--coordinator-address`, `--coordinator-port` | JAX multi-host initialization |

## Relation to SFINCS

SFINCS v3 scales one solve across many nodes with MPI domain decomposition.
DKX targets one node and recovers scan throughput differently: batched `vmap`
over independent solves, subspace recycling across neighbouring points
({doc}`../numerics/factor_reuse`), and exact gradients in place of
finite-difference scans. Parallel paths call the same operators as the serial
path, so results agree up to floating-point reduction order and a parallel run
is an independent check of a serial one.
