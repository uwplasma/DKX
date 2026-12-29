# 3. Geometry and species

This page changes two tables of the case: the magnetic geometry and the
species list.

## Geometry

On each flux surface the solve needs $B(\theta,\zeta)$ and its derivatives, the
Jacobian, the rotational transform $\iota$ and the covariant components
$B_\theta$, $B_\zeta$ (in Boozer coordinates the flux functions $I$ and $G$).
Streaming uses

$$
\mathbf{b}\cdot\nabla = \frac{B^\theta\,\partial_\theta + B^\zeta\,\partial_\zeta}{B},
$$

and the radial drift that drives transport is set by how $B$ varies on the
surface: for DKES trajectories it is proportional to
$G\,\partial_\theta B - I\,\partial_\zeta B$. That is the whole difference
between a tokamak and a stellarator here ({doc}`../physics/geometry`). The
choice is one field of the case:

| `geometry.format` | `geometry.file` | Source |
| --- | --- | --- |
| `"analytic"` | `tokamak`, `lhd_standard`, `lhd_inward`, `w7x_standard` | built-in model fields |
| `"vmec"` | a VMEC `wout_*.nc` | fixed-boundary equilibrium, including `lasym` |
| `"boozer"` | a Boozer `.bc` file | the format stellarator neoclassical work circulates in |

The analytic `tokamak` is SFINCS geometry scheme 1 at its defaults without the
$l = 2$, $n = 10$ helical term: axisymmetric, so one toroidal point resolves it.

### VMEC

`examples/tutorials/04_vmec_geometry.toml` differs from page 1 in two tables:

```toml
[geometry]
format = "vmec"
file = "../../tests/ref/wout_vmex_seed_nfp2_ns13.nc"
surfaces = [0.25, 0.36, 0.49]
```

with `[resolution]` `theta` and `zeta` both above 1, since a VMEC field is
resolved on a toroidal grid. It is a two-field-period equilibrium. In Python,
`dkx.Case.from_file` loads the file and `dkx.run` runs it; from the shell:

```console
python examples/tutorials/04_vmec_geometry.py
dkx run examples/tutorials/04_vmec_geometry.toml --out vmec.nc
```

```text
  psi_N=0.25  Gamma=+7.136e+22 m^-2 s^-1  Q=+6.082e+07 W m^-2  <j.B>=+5.328e+06 A T m^-2
  psi_N=0.36  Gamma=+5.434e+22 m^-2 s^-1  Q=+3.652e+07 W m^-2  <j.B>=+4.411e+06 A T m^-2
  psi_N=0.49  Gamma=+3.655e+22 m^-2 s^-1  Q=+1.808e+07 W m^-2  <j.B>=+3.383e+06 A T m^-2
  geometry sha256: fd2d2691de90ed7d  converged: True  route: block_tridiagonal_truncated
```

```{figure} ../_static/figures/tutorials/vmec.png
:alt: Fluxes and current against normalized toroidal flux for the VMEC case.
:width: 60%

The VMEC case.
```

The fluxes are more than an order of magnitude above the tokamak because this
equilibrium has strong helical ripple. The geometry SHA-256 records which
equilibrium was used. For your own `wout`, keep the surfaces inside the plasma:
the axis is singular for radial derivatives, and the last surface has no outer
neighbour. The test equilibria are stored as `*.nc.xz`; the script decompresses
the one it needs (`xz -dk file.nc.xz` for the CLI).

### W7-X, HSX and Boozer files

The same fields serve any stellarator: `format = "vmec"` with a W7-X or HSX
`wout`, or `format = "boozer"` with a `.bc` file (`05_boozer_geometry.toml`),
whose $|B|$ spectrum is read directly. DKX detects the symmetric or asymmetric
column layout itself. `08_ambipolar_er_w7x.toml` is a production-scale W7-X
case to `dkx validate`; it needs the release-hosted equilibrium to run. The
Boozer test field is a tiny fixture and its magnitudes mean nothing, but its
route does:

```text
[dkx.solve] the structured direct solve missed the tolerance (residuals=[0.00128906]); falling back to the recycled Krylov route.
  solver route: gcrot  converged: True
```

The first attempt, the cheap direct elimination, did not meet the tolerance, so
DKX fell back to Krylov and still reports the residual of the original
equation. A fallback line like this is information, not an error (page 4).
A SFINCS deck names its geometry with `geometryScheme`; DKX reads schemes 1-5,
11, 12 and 13.

```{figure} ../_static/figures/docs/bmag_contour_w7x.png
:alt: Contour of the magnetic field strength on a W7-X flux surface in the two angles.
:width: 55%

$|B|$ on a W7-X flux surface. In a stellarator, refine `theta`, `zeta` and
`pitch` together: the toroidal points grow with the field periods and the
harmonic content of $|B|$.
```

### A VMEX equilibrium

VMEX is the JAX VMEC: it solves the fixed-boundary equilibrium from a VMEC input
deck and writes a standard `wout`, which DKX reads as in the VMEC example above.
`17_vmex_geometry.py` solves the two-field-period seed deck in
`examples/data/` with a rotating-ellipse boundary perturbation on 13 radial
surfaces (force residuals near $5\times10^{-11}$), then runs the same
deuterium case on three surfaces. It needs the optional `vmex` package. The
result is an ordinary DKX result, with the `wout` hash in its certificate.

### A Boozer spectrum from booz_xform_jax

An optimization loop passes geometry as arrays, not files.
`21_booz_xform_jax_geometry.py` transforms one surface of the shipped VMEX
`wout` with `booz_xform_jax` and builds the operator from its $B_{mn}$, $\iota$,
$G$ and $I$ with `kinetic_operator_on_boozer_surface`. The operator it starts from
must have the equilibrium's number of field periods (`helicity_n`). It prints $\langle
j\cdot B\rangle$ on this route and on the VMEC-file route, and checks
`jax.grad` of $\langle j\cdot B\rangle$ with respect to a Boozer harmonic
against a central difference. The plasma is dense and cool on purpose: at lower
collisionality the current on this surface does not settle on grids of this size.
It needs the optional `booz_xform_jax` package.
A Boozer spectrum from any other code can also be written into a SFINCS deck
as `geometryScheme = 13` (`boozer_bmnc(m,n)`); `22_monkes_comparison.py`
below does this with a DKES input.

## Species and impurities

Each `[[species]]` table is one kinetic species: charge in units of $e$, mass
in amu, density and temperature profiles. Species must be quasineutral on every
surface, $\sum_s Z_s n_s = 0$. `07_species_and_impurity.py` adds 1% fully
ionized carbon to deuterium and electrons, keeping $n_e = n_D + 6 n_C$:

```python
species = [
    {"name": "deuterium", "charge": 1, "mass_amu": 2.014,
     "density_m3": [7.52e19, 6.58e19, 5.452e19], "temperature_keV": [1.0, 0.8, 0.6]},
    {"name": "carbon", "charge": 6, "mass_amu": 12.011,
     "density_m3": [8.0e17, 7.0e17, 5.8e17], "temperature_keV": [1.0, 0.8, 0.6]},
    {"name": "electron", "charge": -1, "mass_amu": 0.000548579909,
     "density_m3": [8.0e19, 7.0e19, 5.8e19], "temperature_keV": [1.0, 0.8, 0.6]},
]
```

In TOML this is three `[[species]]` blocks with the same keys. With Fokker-Planck
collisions on the analytic tokamak (12 s):

```text
  psi_N=0.09  Gamma: deuterium=+1.402e+20  carbon=-6.001e+18  electron=+1.067e+20  |sum_s Z_s Gamma_s| / Gamma_D = 1.77e-02
  psi_N=0.16  Gamma: deuterium=+7.350e+19  carbon=-3.176e+18  electron=+5.572e+19  |sum_s Z_s Gamma_s| / Gamma_D = 1.74e-02
  psi_N=0.25  Gamma: deuterium=+3.981e+19  carbon=-1.724e+18  electron=+2.992e+19  |sum_s Z_s Gamma_s| / Gamma_D = 1.15e-02
  carbon flux is inward (accumulating) on every surface: True
```

```{figure} ../_static/figures/tutorials/species.png
:alt: Particle flux of deuterium, carbon and electrons against normalized toroidal flux.
:width: 55%

Per-species particle flux.
```

The carbon flux is **inward**: neoclassical impurity accumulation, friction
with the main ions pushing a high-$Z$ impurity up the main-ion density
gradient. In an axisymmetric field with momentum-conserving collisions the fluxes
are ambipolar at any $E_r$: $\sum_s Z_s\Gamma_s$ is 1-2% of $\Gamma_D$ at this
grid and falls with resolution. In a stellarator it is not, and page 6 finds the
$E_r$ that zeroes it. The classical impurity flux is algebraic and is
in `dkx.impurity`; with more than a trace of impurity, $\Phi_1$ matters
(page 8).

## Next

{doc}`04_collisions_solvers`: the collision operator and the solver route.
