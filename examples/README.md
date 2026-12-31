# Examples

Every example is a flat script: imports, input parameters as plain variables
with a one-line comment each, the run, then plots, saved results and a printed
summary. There is no `main()`, no command-line parsing and no environment
switch; to change a run, edit a variable. The docstring says what the script
shows and roughly how long it takes. Outputs go to `examples/output/<script>/`
(gitignored).

```console
python examples/tutorials/01_first_run.py
```

## Command line and Python

A case is either a deck read by the command line or a flat script that sets its
parameters at the top and calls the Python API. Both give the same output:

```console
dkx run examples/tutorials/02_cli_case.toml --out result.nc
dkx run examples/tutorials/03_sfincs_namelist.namelist
python examples/tutorials/01_first_run.py
```

Tutorials 02 and 03 start from a deck (`.toml`, `.namelist`) and run it through
the command line; the other tutorials set the same inputs as variables in Python.
Every script prints its progress as it runs.

## Tutorials

Fast: each runs in seconds to a minute on a CPU with default solver settings.
The grids are sized for teaching, not for publication; tutorial 13 shows how to
check convergence before quoting a number.

| Topic | Script | What it shows | Time |
| --- | --- | --- | --- |
| first run | [01_first_run.py](tutorials/01_first_run.py) | `dkx.Case` + `dkx.run`: tokamak, one ion, pitch-angle scattering | 33 s |
| CLI and TOML | [02_cli_case.py](tutorials/02_cli_case.py) | the same through `dkx validate / run / inspect` (`02_cli_case.toml`) | 19 s |
| SFINCS namelist | [03_sfincs_namelist.py](tutorials/03_sfincs_namelist.py) | an unchanged SFINCS deck, `sfincsOutput.h5` | 19 s |
| VMEC geometry | [04_vmec_geometry.py](tutorials/04_vmec_geometry.py) | stellarator geometry from a VMEC `wout` | 5 s (M3 Max) |
| Boozer geometry | [05_boozer_geometry.py](tutorials/05_boozer_geometry.py) | Boozer `.bc` geometry; how the solver route is chosen | 141 s |
| collision operators | [06_collision_operators.py](tutorials/06_collision_operators.py) | pitch-angle scattering, Fokker-Planck, Sugama | 102 s |
| species, impurity | [07_species_and_impurity.py](tutorials/07_species_and_impurity.py) | ions, electrons, a carbon impurity; radial current | 46 s |
| E_r scan, ambipolar roots | [08_ambipolar_er.py](tutorials/08_ambipolar_er.py) | `J_r(E_r)` scan and the ambipolar roots (`08_ambipolar_er.toml`) | 24 s (M3 Max) |
| monoenergetic (DKES-like) | [09_monoenergetic.py](tutorials/09_monoenergetic.py) | `D11*`, `D31*`, `D33*` vs collisionality | 7 s (M3 Max) |
| transport matrix | [10_transport_matrix.py](tutorials/10_transport_matrix.py) | RHSMode 2 and 3 matrices, Onsager symmetry | 71 s |
| Phi1 | [11_phi1.py](tutorials/11_phi1.py) | in-surface potential with an impurity | 21 s (M3 Max) |
| bootstrap current | [12_bootstrap_vs_redl.py](tutorials/12_bootstrap_vs_redl.py) | kinetic bootstrap current vs the Redl fit | 156 s |
| convergence | [13_convergence.py](tutorials/13_convergence.py) | why a small residual is not a converged answer | 328 s |
| gradients | [14_gradients.py](tutorials/14_gradients.py) | `jax.grad` through the solve vs finite differences | 9 s (M3 Max) |
| optimization | [15_optimization.py](tutorials/15_optimization.py) | gradient descent on a `\|B\|` harmonic | 15 s (M3 Max) |
| full trajectories | [16_full_trajectories.py](tutorials/16_full_trajectories.py) | full vs DKES trajectories at finite `E_r` | 152 s |
| VMEX geometry | [17_vmex_geometry.py](tutorials/17_vmex_geometry.py) | solve a VMEX equilibrium, then its transport (needs `vmex`) | 68 s |
| GPU | [18_gpu.py](tutorials/18_gpu.py) | device placement, CPU vs GPU timing | 29 s |
| plotting | [19_plotting.py](tutorials/19_plotting.py) | `dkx.plot` panels and your own figure | 29 s |
| cross-code conversion | [20_cross_code_conversion.py](tutorials/20_cross_code_conversion.py) | YANCC, SFINCS and MONKES coefficients in DKX's `D*` convention, against a 2% gate | 5 s |
| booz_xform_jax geometry | [21_booz_xform_jax_geometry.py](tutorials/21_booz_xform_jax_geometry.py) | a Boozer spectrum made in memory, `jax.grad` with respect to `B_mn` (needs `booz_xform_jax`) | 16 s (M3 Max) |
| MONKES, live | [22_monkes_comparison.py](tutorials/22_monkes_comparison.py) | W7-X EIM from a DKES input: `D11*`, `D31*`, `D33*` against MONKES, `jax.grad` of `D11*` | 27 s CPU (M4) |
| SFINCS, live | [23_sfincs_comparison.py](tutorials/23_sfincs_comparison.py) | a VMEC `wout` deck and a Boozer `.bc` deck against the Fortran SFINCS v3 output | 16 s CPU (M4) |
| field derivatives | [24_geometry_sensitivity.py](tutorials/24_geometry_sensitivity.py) | SFINCS RHSMode 4 and 5: derivatives with respect to `B_mn`, `I`, `G`, `iota` against central differences and SFINCS | a few minutes |

Unless the row names another machine, times are wall clock on the shared 36-core Linux office node with a load
average of 90 to 150 from other jobs, compilation included, so they are upper
bounds; a quiet machine is several times faster.

## Inputs from other codes and comparisons with other codes

| Source | How DKX reads it | Script |
| --- | --- | --- |
| VMEC `wout` (NetCDF or LIBSTELL text) | `[geometry] format = "vmec"`, or `geometryScheme = 5` | `tutorials/04_vmec_geometry.py`, `tutorials/23_sfincs_comparison.py` |
| VMEX | the `wout` it writes, as above | `tutorials/17_vmex_geometry.py` |
| Boozer `.bc` file | `[geometry] format = "boozer"`, or `geometryScheme = 11` / `12` | `tutorials/05_boozer_geometry.py`, `tutorials/23_sfincs_comparison.py` |
| `booz_xform_jax` output | `kinetic_operator_on_boozer_surface` (traceable in `B_mn`) | `tutorials/21_booz_xform_jax_geometry.py` |
| any Boozer `\|B\|` spectrum (a DKES input, for example) | `geometryScheme = 13` with `boozer_bmnc(m,n)` in the deck | `tutorials/22_monkes_comparison.py` |
| SFINCS deck | read unchanged | `tutorials/03_sfincs_namelist.py`, `tutorials/23_sfincs_comparison.py` |

| Code | Reference in the repository | Script |
| --- | --- | --- |
| MONKES | W7-X EIM database rows of commit add6c3f, live | `tutorials/22_monkes_comparison.py` |
| MONKES, YANCC | sealed values of `validation/independent_cross_code_v1.json` | `tutorials/20_cross_code_conversion.py` |
| SFINCS v3 | Fortran `sfincsOutput.h5` of the same deck in `tests/ref`, live | `tutorials/23_sfincs_comparison.py`, `tutorials/20_cross_code_conversion.py` |

Not covered by a script: DESC has no reader in DKX (a DESC equilibrium can reach
DKX only as a VMEC `wout` or a Boozer spectrum written by DESC, which no test
covers), and no DKES output that can be redistributed is in the repository (the
hydra_Np04 record stores agreement statistics only; the W7-X ICNTS points in
`validation/beidler2011_w7x_monoenergetic.csv` need the release-hosted W7-X
equilibrium).

## Advanced

[`advanced/`](advanced) holds the research-scale scripts: shape optimization for
impurity screening (needs only DKX, a few minutes), the VMEX QA bootstrap-current
optimization with a kinetic row, and the same row at the ambipolar `E_r` (tens of
minutes, need `vmex` and `booz_xform_jax`). See [`advanced/README.md`](advanced/README.md).

## Other folders

| Folder | What's inside |
| --- | --- |
| [`data/`](data) | small shared input decks |
| [`sfincs_examples/`](sfincs_examples) | vendored upstream SFINCS v3 decks, kept for parity and benchmark audits |

`08_ambipolar_er_w7x.toml` is a production-scale case to `dkx validate`; it
needs the release-hosted W7-X equilibrium to run.
