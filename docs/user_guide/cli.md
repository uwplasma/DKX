# Command line

The `dkx` command has eleven user commands. `run` and `scan` also take a SFINCS
`input.namelist`; the commands that only read or write SFINCS files are accepted
by name but kept out of `dkx --help`, which stays short.

```text
dkx doctor              check that this install can run
dkx template              print the case template or JSON Schema
dkx validate CASE       validate a case and print its ID
dkx run [CASE|DECK]     solve one case, or a SFINCS deck (default ./input.namelist)
dkx scan [CASE|DECK]    solve every point of a [scan], or of a deck's !ss scan
dkx converge CASE       refine each phase-space axis and report convergence
dkx roots RESULT        print the ambipolar root table
dkx inspect RESULT      print what a result contains
dkx plot RESULT         write a figure
dkx compare A B         compare two results
dkx convert DECK CASE   turn a SFINCS namelist into a case file
```

Two shortcuts need no command name: `dkx input.namelist [options]` runs
`dkx write-output --input input.namelist [options]`, `dkx run` with no argument in a
folder holding `input.namelist` writes `sfincsOutput.h5` as the SFINCS executable does, and
`dkx --plot FILE` (or `dkx FILE.h5`, `dkx FILE.nc`) plots a SFINCS output file,
or, when the file is a VMEC equilibrium, runs a representative survey
([below](#from-an-equilibrium)).

## Options every command accepts

| option | effect |
|---|---|
| `-v`, `--verbose` | more output (repeatable); at `-v` the CLI prints the parallel runtime it applied |
| `-q`, `--quiet` | minimal output; progress is suppressed |
| `--cores N` | CPU threads for the solver, applied before JAX initializes; `0` lets XLA choose; when omitted the thread pool is clamped to `min(8, cpu_count)` |
| `--fortran-stdout` / `--no-fortran-stdout` | mirror or silence the SFINCS v3 progress lines |
| `--distributed`, `--process-id`, `--process-count`, `--coordinator-address`, `--coordinator-port` | JAX multi-host initialization |

`--cores` exists because XLA sizes its host thread pool once, when the CPU
backend starts; the CLI sets it and restarts itself if JAX was already
imported. The clamp to 8 reflects a measured optimum of 4–8 threads, with a
full-width pool on a many-core host slower than 8 threads
({doc}`scans_and_parallelism`).

## Exit status

| code | meaning |
|---|---|
| `0` | success |
| `1` | the command ran and the answer is "no": a scan point failed, `converge` found the case unresolved or a residual unaccepted, `doctor` found a blocking problem |
| `2` | the command could not run: a missing file, an invalid case, an unsupported model; `compare` also returns `2` when the results differ |

## Starting out

### `dkx doctor`

```console
dkx doctor [DECK] [--format text|json] [--show-host]
```

Reports the install, the machine (cores, memory, devices), the NVIDIA driver
and JAX CUDA plugin versions (`unknown` or `not installed` when nothing answers),
the GPU autotune level set in `XLA_FLAGS` and any repeatability flag (fresh
autotuned compiles can differ at the solve tolerance),
the environment in two groups (the variables you set, and the ones DKX and JAX
set at startup, such as `NPROC`, `_DKX_NPROC_DEFAULTED` and
`XLA_PYTHON_CLIENT_PREALLOCATE`), what `auto` chooses here, and runs a
solve-plus-gradient self-test on each device
({doc}`../getting_started/installation`). The batched-scan line names
`DKX_DEVICES`, which limits the devices `auto` takes. Given a deck, it reports
the route and peak memory estimate, and warns when the estimate exceeds the
free memory where the deck would run (available host RAM on the CPU, the
device's limit minus its use on a GPU). It also warns about a CPU-only jaxlib
on a machine with an NVIDIA driver, and about GPU preallocation, under which a
second process on the same GPU runs out of memory. `--format table` is the
same as `text`. Exits 1 on a blocking failure.

An HSX Fokker-Planck solve with the coupled preconditioner can fail during
XLA autotune profiling on an NVIDIA A100. If you see that profiling failure,
set `--xla_gpu_autotune_level=0` in `XLA_FLAGS` for that retry and keep your other
flags. Include the JAX, jaxlib and CUDA plugin versions and the profiling error
when reporting the failure.

### `dkx template`

```console
dkx template [--format toml|json]
```

`toml` (default) prints a commented case using every field; `json` prints the
JSON Schema (draft 2020-12) for editors and validators. The old name
`dkx schema` still works as a hidden alias for one release.

### `dkx validate`

```console
dkx validate CASE
```

Parses a `.toml` or `.json` case, runs the executor's preflight (the options
the native route refuses; see {doc}`inputs`), and prints the name, the
`case_id`, the workflow and the counts. For a `[scan]` case it prints the
expanded case count; for an ambipolar case, the bound on retained evaluations
and bytes. It solves nothing and does not open the geometry file. Exits 2 with
the field path, value, expected form and correction on failure.

## Running

### `dkx run`

```console
dkx run CASE [--out RESULT.nc]
```

Solves one case and prints the workflow, convergence flag, true residual,
solver route, wall time and output path, then the result summary. It writes the
NetCDF result to `--out`, or to `[output].file` resolved beside the case file,
plus a `.png` summary beside it when `[output].plots = true`.
Progress goes to stderr. A case with `[scan]` is refused; use `dkx scan`.

### `dkx scan`

```console
dkx scan CASE [--out SCAN.nc] [--no-resume]
```

Expands `[scan]` into derived cases, solves each, and writes one result with a
leading `case` dimension ({doc}`outputs`). A failing point is recorded as
`failed: ...` and the scan continues; the file is still written and the command
exits 1. Resumption skips points whose `case_id` is already in the output, so a
scan resumed after the case was edited reruns the changed points instead of
mixing physics. `--no-resume` reruns everything. `--out` overrides
`scan.output`.

### `dkx converge`

```console
dkx converge CASE [--axes theta zeta pitch speed] [--factor 1.5]
                  [--tolerance 0.02] [--no-joint] [--format table|json]
```

Refines each named phase-space axis by `--factor` (at least one grid point),
then all of them together, and reports the worst relative change of the
observables. `CASE` is a native case or a linear `.namelist` deck. Exits 0 only
when every change is below `--tolerance` **and** every solve's original
residual was accepted. `--no-joint` skips the joint run, which is faster and
cannot detect coupling between axes. {doc}`convergence` explains the report.

## Reading results

| command | options | does |
|---|---|---|
| `dkx inspect RESULT` | | prints workflow, schema, convergence and every array's shape and dtype, without recomputing |
| `dkx plot RESULT` | `--out PATH`, `--kind auto\|summary\|search\|scan` | writes a PNG (default beside the input) |
| `dkx roots RESULT` | `--format table\|json` | prints ambipolar roots with classification, bracket width and branch, and flags surfaces with nonsmooth branch events |
| `dkx compare A B` | `--rtol 1e-9`, `--atol 0`, `--verbose-keys`, `--format table\|json` | compares every array; exits 2 on any difference |

`dkx plot --kind auto` picks a radial-profile panel for a profile or ambipolar
result and an observables-against-axis panel for a scan. `--kind search` draws
the radial current against $E_r$ with every evaluation, bracket, root type and
the selected branch; it is the panel to look at before trusting a root. A
failed evaluation is marked on the axis rather than drawn at $J_r = 0$. For a
SFINCS output file only the summary panel exists.

`dkx roots` reports why a surface without roots is not proof that none exist:
sign sampling cannot see a tangential root or an even number of crossings
between two samples. A nonsmooth branch event means the profile is not
differentiable there, even though `jax.grad` returns a number.

`dkx compare` treats a pair of `.h5` files as SFINCS output (with the upstream
per-dataset tolerances) and anything else as DKX results, and refuses a mixed
pair. Wall time and iteration counts are shown but never decide the verdict.

## Coming from SFINCS

### `dkx convert`

```console
dkx convert DECK DESTINATION [--name NAME] [--force]
```

Writes the native case a SFINCS deck describes; the destination extension
(`.toml` or `.json`) picks the format, and `--force` overwrites. The deck's
single surface becomes three surfaces with a profile linear in $\hat r$. A deck
using a model the native route does not implement is refused at convert time,
naming the key ({doc}`sfincs_namelist`).

### SFINCS file commands

These read and write SFINCS files directly, without conversion. They are
spelled `dkx <command>`; the old `dkx sfincs <command>` still works for one
release and prints a deprecation note.

| command | purpose | main options |
|---|---|---|
| `write-output` | solve a deck and write `sfincsOutput` | `--input`, `--out` (`.h5`, `.nc`, `.npz`), `--solve-method`, `--geometry-only`, `--compute-transport-matrix`, `--compute-solution`, `--solver-trace JSON`, `--no-fortran-layout`, `--no-overwrite`, `--equilibrium-file`/`--wout-path` |
| `solve-v3` | solve a deck and write the state vector | `--input`, `--out-state`, `--tol`, `--atol`, `--maxiter`, `--which-rhs`, `--solve-method` |
| `transport-matrix-v3` | `RHSMode = 2/3` transport matrix | `--input`, `--out-matrix` (`.npy`), `--out`, `--out-state-prefix`, `--tol`, `--solve-method` |
| `monoenergetic-database` | $D^*_{ij}(\nu', E^*)$ database | `--input`, `--nu-prime ...`, `--e-star ...`, `--out` (`.npz`), `--tol` |
| `ambipolar` | in-process Brent ambipolar $E_r$ solve | `--input`, `--out-dir`, `--er-min`, `--er-max`, `--er-initial`, `--max-evaluations`, `--current-tolerance` |
| `scan-er` | write one `sfincsOutput.h5` per $E_r$ value; failed points go to `scan_failures.json`, exit 1 | `--input`, `--out-dir`, `--min`/`--max`/`--n` or `--values`, `--jobs`, `--index`/`--stride`, `--compute-transport-matrix` |
| `scan-profile` | radius × $E_r$ scan from a profile file (`sfincsScan` `scanType = 5`) | `--input`, `--out-dir`, `--profiles`, `--radii`, `--er-min`/`--er-max`/`--n-er`, `--skip-existing` |
| `ambipolar-solve` | find roots in a `scan-er` directory | `--scan-dir`, `--n-fine` |
| `run-fortran` | run a compiled SFINCS v3 executable | `--input`, `--exe`, `--workdir` |
| `compare-h5` | compare two SFINCS HDF5 files | `--a`, `--b`, `--rtol`, `--atol`, `--tolerances-json`, `--show-all` |
| `dump-h5` | dump an HDF5 file to JSON | `--sfincs-output`, `--out-json`, `--keys-only` |
| `plot-output` | diagnostics panel from an output file | `--input-h5`, `--out` |
| `postprocess-upstream` | run an upstream `utils/` script | `--case-dir`, `--util`, `--utils-dir` |

`--solve-method` defaults to `auto`, which is the recommended setting
({doc}`../numerics/solver_routes`). `--equilibrium-file` (and its alias
`--wout-path`) replaces the deck's `equilibriumFile` without editing the deck.

`dkx scan input.namelist` replaces `scan-er` and `scan-profile`; see
{doc}`sfincs_workflow`.

## From an equilibrium

```console
dkx wout_XXX.nc                        # density scaled from p(0)
dkx wout_XXX.nc --density-m3 2.38e20   # pin the on-axis density; T(0) follows
dkx wout_XXX.nc --quick                # smoke test of the installation
```

Given a VMEC `wout` file, `dkx` runs a representative ambipolar survey and
writes a panel. A VMEC equilibrium fixes only the pressure, so the survey has
to assume a plasma: it scales the on-axis density from the pressure against
the reactor profiles of Landreman, Buller and Drevlak (arXiv:2205.02914),
takes the temperature from $p = 2nT$, and prints the pair it used. The
bootstrap current depends strongly on that choice, because collisionality
goes like $n/T^2$ at fixed pressure; pin `--density-m3` to the design point
before comparing with an optimizer. The survey is a first look, not a study:
for results, write a case with the real profiles, then `dkx validate` and
`dkx converge` it.

Each surface of the radial scan is solved with that surface's own $n$, $T$
and gradients. The evaluated field is the most negative *stable* root of
$J_r(E_r)$, or the most negative root if none is stable; stability comes from
the outward-current slope, as in `dkx.er`. The ambipolarity panel labels every
root ion, unstable, electron or marginal. A root is marginal when $J_r$ is zero
at a sampled field without a sign change around it.
A root between two samples is refined by Brent's method (at most four more
solves per surface). A sampled field where $J_r$ is exactly zero is used as it
is. The moments are read at the root, not interpolated across the bracket.

An axisymmetric field has no root to search: with full trajectories and the
Fokker-Planck operator $J_r = 0$ at every $E_r$. Each surface is then evaluated at
$E_r = 0$, with `evaluation_status = "axisymmetric_reference"`, and the run prints
the remaining $J_r$ divided by the particle flux of species 1. An `er` or `er_values`
given from Python is used as it is. The run also names $|B|$ harmonics above
$10^{-4} B_{00}$ that the angle grid of the preset cannot hold.

An axisymmetric field uses 25 poloidal points and one toroidal plane in every preset.

When the radial current is small around the root, or in the whole scan if there is no
root, the run adds a line such as "|J_r| below 5% of the larger species particle flux at
6 consecutive samples from -8 to 1 kV/m; check on a finer grid". The root is then poorly
determined, which is common close to quasisymmetry: treat $E_r$ as unknown, compare the
root with a `--full` run, or take fluxes at a field you prescribe (`er` from Python).
The HDF5 file has the same information in `profiles/small_current_status` (`found`,
`none`, `no_search` or `solve_failure`), `small_current_er_min`, `small_current_er_max`
and `small_current_samples`.

The root is refined with at most four more solves. If they end before $J_r$ is small enough, the line says
`root NOT converged` with the width in kV/m of the interval in which $J_r$ changes sign, and DKX warns. The
field reported is the end of that interval with the smaller $|J_r|$. The width is in
`profiles/er_root_uncertainty_kv_m`, 0 for a converged root. It holds for the grid used and does not contain the
grid error.

The default grid is $13 \times 19$ angles, 32 pitch modes and 5 speed points. The radial
scan of the nfp = 2 test equilibrium peaks at 4.3 GiB with it, and one surface of
`--full` at 8 GiB on a 16 GB machine. The number of fields
solved together is limited to 80% of the installed memory; memory already in use by
other programs is not subtracted. The grid was checked at 1 keV and $10^{20}$ m$^{-3}$.
A lower collisionality can need more pitch modes: write a case file for the equilibrium
and run `dkx converge CASE` on it. `--quick` is a smoke test of the installation, not a
source of numbers.

From Python, `dkx.representative.run_representative` takes the plasma
directly instead of assuming one. This is how VMEX's `vmex --neoclassical`
calls it:

```python
from dkx.representative import run_representative

run_representative(
    "wout_XXX.nc",
    surfaces=(0.25, 0.5, 0.75),          # r/a of the radial scan
    er=None,                             # None: ambipolar root (axisymmetric + "fp": 0); float: kV/m
    collision_operator="fp",             # "fp" | "pas" | "pas+momentum_correction"
    profiles=kinetic_profiles,           # ne_coeffs [m^-3], Te_coeffs/Ti_coeffs [eV]
    redl_jdotb=(s, jdotb_redl),          # optional external Redl <j.B> [A T/m^2]
)
```

`profiles` is any object or mapping with `ne_coeffs`, `Te_coeffs` and
`Ti_coeffs`, polynomials in $s$ with the lowest order first (VMEX's
`KineticProfiles`). It replaces the pressure split, so the kinetic and
equilibrium currents then describe the same plasma, and $T_i \ne T_e$ is
allowed. DKX has no Redl implementation of its own. `redl_jdotb` draws a
caller's Redl curve on the bootstrap panel. With
`"pas+momentum_correction"`, the $E_r$ scan uses pitch-angle scattering, and
the bootstrap current at the evaluated field is corrected by the
Sugama–Nishimura moment method. The defaults reproduce `dkx wout_XXX.nc`.
