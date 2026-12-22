# Installation

DKX is a Python package built on JAX. It needs Python 3.10 or later.

```console
pip install dkx
```

The install pulls in everything a run needs: `jax>=0.6.2` (not 0.10.* or 0.11.0), `numpy>=2.1`, `scipy`,
`h5py`, `netCDF4`, `matplotlib`, `rich` and `solvax>=0.40.0`
(`pyproject.toml`). No optional extra is required to solve a case, write a
NetCDF or HDF5 file, or plot one.

## Check the install

```console
dkx doctor
```

`dkx doctor` prints the report to paste into a support request: DKX and how it
is installed, Python, the CPU (physical, logical and granted cores, cgroup
quota), RAM, package versions, each JAX device with its memory limit and use,
the compilation cache, the relevant environment variables (`DKX_*`, `XLA_*`,
`JAX_*`, `CUDA_VISIBLE_DEVICES`, thread counts, a Slurm summary), what `auto`
chooses on this machine (devices for batched scans, threads, memory budgets),
a two-point `E_r` scan with its gradient on the CPU and on each GPU, and
warnings for known traps (a GPU with a CPU-only jaxlib, per-task GPU binding,
oversubscribed threads, jax versions with known defects, GPU preallocation, an
unwritable cache). `dkx doctor input.namelist` adds the deck's size, route and
peak-memory estimate. The home directory prints as `~`, the user and host
names as `<user>` and `<host>` (`--show-host` keeps the host). It exits
non-zero only on a blocking problem:

| check | fails when |
|---|---|
| `python` | the interpreter version is below 3.10 |
| `dkx` | warns (does not fail) when running from a source checkout rather than an installed distribution |
| `solvax` | missing, or below the required version in `pyproject.toml` |
| `jax`, `jaxlib`, `numpy`, `scipy`, `equinox`, `rich` | missing |
| `h5py`, `netCDF4`, `matplotlib`, `booz_xform_jax` | missing (warning only) |
| `float64` | a JAX array requested as `float64` materializes as another dtype |
| `devices` | JAX enumerates no devices |
| `self-test <device>` | the solve raises, or its gradient differs from a central difference by more than 1e-5 |

`dkx doctor --format json` prints the same report as JSON.

## The solver library

The structured linear-algebra routes (block-tridiagonal Legendre elimination,
recycled Krylov, implicit differentiation, sparse assembly by compression) live
in the external [solvax](https://pypi.org/project/solvax/) package. It is a
core dependency and installs with DKX. SOLVAX 0.24 added operator equilibration
before factorization. SOLVAX 0.28 added the single-basis GCROT window (`fixed_precond=True`) that lets the recycled
Krylov restart grow to 1,000 vectors at half the memory
({doc}`../numerics/krylov_and_preconditioners`). The sparse direct route can use MUMPS instead of SuperLU
only with SOLVAX 0.25.0 or later and PyMUMPS installed; see
{doc}`python_api <../user_guide/python_api>`.

## GPU

Install the CUDA build of JAX that matches the driver, and exclude the releases
that DKX does not accept, for example

```console
pip install -U dkx "jax[cuda12]!=0.10.*,!=0.11.0.*"
```

No DKX change is needed; the same solves run on the accelerator. A single
solve gains little on a GPU; batched independent solves are where it helps
({doc}`../user_guide/scans_and_parallelism`).

## Floating-point precision

DKX requires JAX in float64. Importing `dkx` enables it once for the process.
A program that shares the interpreter with a library tuned for float32 can
decline that global change:

```console
DKX_NO_X64_SETUP=1 python my_script.py
```

Declining the setting does not remove the requirement: `dkx.require_float64()`
runs on the solve path and raises, naming the ways to fix it, so a process with
float64 off cannot silently return single-precision answers. Setting
`JAX_ENABLE_X64=1` explicitly works and takes precedence over the opt-out.

## Equilibrium data

Multi-megabyte public VMEC and Boozer files are not stored in the repository or
the wheel. Examples and tests that need the W7-X, HSX or QI equilibria
resolve them by basename and fetch the `dkx-data-v1` GitHub release asset into
a user cache on first use. The default cache root is `~/.cache/dkx/data`.

```console
python -m dkx.validation.data_fetch     # prefetch every release file
```

| variable | effect |
|---|---|
| `DKX_DATA_DIR` | cache root for release-hosted equilibrium files |
| `DKX_OFFLINE=1` | an uncached file raises instead of downloading (CI, cluster jobs) |
| `DKX_EQUILIBRIA_DIRS` | extra directories searched for equilibrium files named by a SFINCS deck |

## Development and documentation installs

```console
git clone https://github.com/uwplasma/DKX
cd DKX
pip install -e ".[dev]"      # pytest, pytest-xdist, pytest-split, pypdf
pip install -e ".[docs]"     # sphinx, myst-parser, furo
```

Some optimization examples use `optax`; install it separately when running
them.

## SFINCS Fortran reference build (optional)

Parity tooling can compare DKX against a local SFINCS Fortran v3 executable.
DKX itself never needs it: frozen reference outputs ship with the test
fixtures. A reproducible build on macOS or Linux uses a conda environment that
provides PETSc and MUMPS together with upstream's `makefiles/makefile.conda`
in `fortran/version3` of the SFINCS repository. `dkx run-fortran`
launches such an executable on a namelist ({doc}`../user_guide/cli`).
