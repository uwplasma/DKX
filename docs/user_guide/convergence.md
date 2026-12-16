# Convergence

A DKX number carries three separate kinds of error, and each is checked
separately:

| error | check | where |
|---|---|---|
| algebraic: the linear system was not solved exactly | the original residual $\lVert Ax-b\rVert/\lVert b\rVert$ against `solver.relative_tolerance` | every run; `primal_residual`, `certificate()` |
| $E_r$ search: a root was missed or poorly located | adaptive midpoint refinement of the ambipolar search | `[convergence]` in the case |
| discretization: the grid is too coarse | refine $N_\theta, N_\zeta, N_\xi, N_x$ and watch the observables | `dkx converge` |

A small residual says nothing about the grid, and a settled grid says nothing
about whether the solves on it were accepted. `dkx converge` reports both.

## Algebraic acceptance

Every native solve is accepted only if the returned state satisfies the
original, unpreconditioned equations: DKX reapplies the operator to the
complete state and requires
$\lVert Ax-b\rVert_2 \le \epsilon\,\lVert b\rVert_2$ with
$\epsilon$ = `solver.relative_tolerance`. A solve that fails raises; nothing
is returned with an unaccepted state. The residual and drive norms of each
surface are kept (`primal_residual`, `primal_rhs_norm`) with
`metadata["original_residual_evidence"]` naming the norm, the tolerance and
whether the state was complete ({doc}`outputs`).

Choose `relative_tolerance` well below the relative accuracy you need from the
observables. The default is $10^{-10}$; the examples use $10^{-8}$, except
`13_convergence.toml` at $10^{-7}$, whose refined grids reach only
$10^{-9}$–$1.3\times10^{-8}$ with each of the structured, sparse-direct and GCROT solvers ({doc}`../tutorials/05_scans_resolution`). A
tolerance below what rounding allows can admit an eager full-state direct
solve when the residual is within
$\min(32\,\epsilon_{64}(\lVert A\rVert\lVert x\rVert+\lVert b\rVert),\,10^{-6}\lVert b\rVert)$
and solving $A\,\delta x=b-Ax$ gives a relative correction at most
$\max(\mathrm{tol},32\,\epsilon_{64})$. The run reports the residual and the
relative correction for each column admitted this way. Krylov, batched
certification, partial recovery and differentiable solves use their residual
target directly. Batched certification and differentiable guards check a zero
target entrywise.

Small moments need more. For the electron flow or the bootstrap current near
$E_r = 0$ on a two-species deck, use $10^{-9}$ to $10^{-10}$ (`solverTolerance`
in a namelist, whose default is $10^{-6}$). On an NCSX hydrogen-electron deck at
$E_r = 0$, three GPU runs at $10^{-7}$ gave electron flows $3.5\times10^{-4}$ to
$1.6\times10^{-3}$ (relative) from the converged value; at $10^{-10}$ two runs
agreed to $1.5\times10^{-6}$, and CPU and GPU to about $10^{-6}$, for about 30%
more iterations.

GPU runs are bitwise repeatable only with
`XLA_FLAGS=--xla_gpu_deterministic_ops=true` or with a warm compilation cache:
each fresh compile autotunes its kernels by timing, and different kernels round
differently. CPU runs are repeatable at a fixed `DKX_CORES`. Repeatable is not
accurate: on the same deck, deterministic GPU runs at $10^{-7}$ agreed bitwise
and were still $2.4\times10^{-4}$ from the converged electron flow.

## Refining the $E_r$ search

For `workflow = "ambipolar_profile"`, the `[convergence]` table refines the
electric-field search, not the grid:

```toml
[convergence]
enabled = true
observables = ["particle_flux", "heat_flux", "electric_field"]
relative_tolerance = 0.02
max_refinements = 2
```

Each level inserts the midpoint of every sampled interval and solves there. The
hierarchy always runs to `max_refinements`, so an early stable root cannot hide
a pair of crossings a finer level would expose. `ambipolar_refinement_status`
is `resolved` only when the last two levels keep the same nonzero root count
and the roots, the requested observables and the bracket widths meet the
tolerances; `refinement_exhausted` means roots were seen but did not settle;
`no_bracket_observed` means no sign change was seen, which does not prove there
is no root. The retained-evaluation bound is computed before anything runs,
and `dkx validate` prints it.

## Refining the grid: `dkx converge`

```console
dkx converge case.toml
dkx converge case.toml --axes pitch speed --factor 1.5 --tolerance 0.01
dkx converge input.namelist --format json
```

For a case at resolution $(N_\theta, N_\zeta, N_\xi, N_x)$ the study runs:

1. the baseline;
2. one refinement per requested axis, that axis multiplied by `--factor`
   (default 1.5) and raised by at least one point;
3. unless `--no-joint`, one run with every requested axis refined together.

That is `len(axes) + 2` solves. An axisymmetric case (`zeta = 1`) skips the
`zeta` axis, because refining it would change the physics rather than the
accuracy. For a namelist deck, angular sizes are kept odd, as the SFINCS grid
builder requires.

Each refinement is compared with the baseline entrywise, on matching surfaces
and species, with signs kept: a sign reversal or a change in a small species'
flux is not hidden behind a larger one. For each observable the reported change
is

$$
\max_i \frac{|f_i^{\text{refined}} - f_i^{\text{baseline}}|}{\max(|f_i^{\text{baseline}}|,\ a/\tau)}\ ,
$$

reduced to the worst entry, where $\tau$ is the tolerance and $a$ an optional
absolute tolerance (zero by default). The default observables for a case are
`particle_flux_m2_s`, `heat_flux_W_m2` and `parallel_current_A_T_m2`; for a
deck they are `FSABFlow`, `FSABjHat`, `particleFlux_vm_psiHat` and
`heatFlux_vm_psiHat` (`RHSMode = 1`) or every transport-matrix entry
(`RHSMode = 2/3`). Missing, empty, nonfinite or reshaped arrays make the rung fail rather than
report a change.

The report has two verdicts:

| verdict | meaning |
|---|---|
| grid changes within tolerance (`converged`) | every per-axis change and the joint change are below the tolerance, and no rung failed |
| `original_equations_accepted` | the baseline and every rung carry complete, finite original-residual evidence within their tolerance |

The exit status is 0 only when both hold. With `--format json` the report also
carries every rung's resolution, per-observable changes, observables, residuals
and status.

### Why the joint run matters

Axes couple. A resolution that looks adequate in $\theta$ may only look so
because $N_\xi$ is too coarse to expose the error. On the checked-in
`examples/tutorials/02_cli_case.toml` the effect is small, because the analytic
tokamak has one poloidal harmonic: `theta` 9 → 14 moves the outputs by under
1e-8 at `pitch = 8` and by 0.4% at `pitch = 40`, while `pitch` 8 → 12 moves them
by 29% and `speed` 4 → 6 by 49%. When the joint change exceeds twice the largest
single-axis change, `dkx converge` says the per-axis rows are not a safe summary
of the case.

### Python

```python
from dkx.workflows.converge import converge_case, converge_sfincs_input

report = converge_case(
    case,
    axes=("theta", "pitch"),
    factor=1.5,
    tolerance=0.02,
    absolute_tolerances={"particle_flux_m2_s": 1e15},   # m^-2 s^-1, for a flux near zero
    richardson=True,
)
report.converged, report.original_equations_accepted, report.worst_grid_uncertainty
```

`absolute_tolerances` gives a physical error budget, in the array's units, for
an observable that is near zero; each entry must then change by less than the
larger of the relative and absolute budgets. `converge_sfincs_input` does the
same for a linear deck (`RHSMode` 1–3, `includePhi1 = .false.`,
`forceOddNthetaAndNzeta = .true.`) without converting it; every original
right-hand-side residual must pass the deck's `solverTolerance`, and no files
are written.

### A discretization error bar

A two-grid difference is a resolution check, not an error estimate.
`richardson=True` adds a third rung per axis at `factor**2` (one more solve per
axis) and reports, per observable, an observed order, an extrapolated value and
the fine-grid convergence index (GCI) of Roache and ASME V&V 20. The observed
order $p$ solves

$$
p = \frac{\left|\ln|d_{32}/d_{21}| + q(p)\right|}{\ln r_{21}},\qquad
q(p) = \ln\frac{r_{21}^{\,p} - s}{r_{32}^{\,p} - s},
$$

with $d_{21}$ the fine-minus-medium and $d_{32}$ the medium-minus-coarse
differences and the refinement ratios taken from the actual resolutions.
`tests/test_converge_workflow.py` reproduces the worked example of Celik et al.
(2008), ASME J. Fluids Eng. 130, 078001: order 1.53, extrapolated value 6.1685,
fine-grid GCI 2.2%.

The estimate is **refused** unless $R = d_{21}/d_{32}$ lies in $(0, 1)$: a
diverging ($R > 1$) or oscillating ($R < 0$) ladder has not reached the
asymptotic range, and extrapolating through it would invent accuracy. A
monotone ladder whose order exceeds `max_order` (12) is reported with the status
`monotone, faster than max_order`, no extrapolation, and a bar of
$\max(F_s, 3)\,|d_{21}|/|f_1|$; spectral directions (Legendre pitch, Fourier
angles) behave this way. `report.worst_grid_uncertainty` is infinite when any
requested estimate was refused, because an estimate that could not be made is
not a small one. The algebraic error bar is separate
({doc}`../numerics/differentiation`); neither bounds model error.

## A per-radius grid certificate

`dkx converge` costs `len(axes) + 2` solves. For a profile or an ambipolar run
the cheap question is only whether *this* result is resolved, radius by radius,
and one more solve answers it:

```console
dkx run case.toml --check-grid                 # theta, zeta, pitch and speed refined together by 1.25
dkx run case.toml --check-grid pitch           # one axis
dkx scan case.toml --check-grid                # every scan point; adds a resolution_change column
```

The refined solve is compared with the result surface by surface. A radius is
`resolved` when its particle and heat fluxes, species by species, move by less
than 2% and, for `workflow = "ambipolar_profile"`, its selected root by less
than 0.05 kV/m. The result then carries `resolution_change`,
`resolution_resolved` and (ambipolar) `resolution_root_change_kV_m` per surface,
`metadata["resolution_certificate"]`, and a warning naming every unresolved
radius. `[run] check_grid = true` in the case does the same as the bare flag. In Python: `run_case(case, check_grid=("pitch",))` or
`dkx.workflows.converge.certify_resolution(case, result)`.

On the tutorial case (`examples/tutorials/13_convergence.toml`, 2 s each):

```text
theta=9,  pitch=8,  speed=4   grid check  NOT RESOLVED (worst change 3.1% under theta, zeta, pitch, speed x1.25)
theta=21, pitch=20, speed=6   grid check  resolved (worst change 0.3% under theta, zeta, pitch, speed x1.25)
```

The certificate is a one-step proxy for the error left in the result, not a
bound. A step that lands on the same plateau certifies a grid a much finer one
would not, and a single axis cannot see coupling, so the default refines all
four. It does not replace `dkx converge` for a number you intend to quote.

## Choosing a resolution

Start from the table, then confirm with `dkx run --check-grid` or `dkx converge`.
`[resolution] auto = true` fills the sizes a case leaves out (see Automatic resolution below).
The collisionality that matters is $\lambda_{ii}/L_c$, the ion mean free path
over the connection length $R/\iota$; the rows below are labelled by density at
$T = 1$ keV for a deuterium plasma ($\nu \propto n/T^2$), for which
$\lambda_{ii}/L_c \approx 0.27$ at $10^{22}\,\mathrm{m^{-3}}$ and scales as
$T^2/n$.

### Automatic resolution

`auto = true` reads two things from the case. From the field, the Boozer spectrum of $|B|$ on each
surface: the dominant helicity $(m, n)$, the rate $w = |m\iota + nN_{fp}|$ at which a field line
crosses its wells, the effective major radius $R = |B_\zeta|/B_{00}$ and so the connection length
$L_c = R/w$, and the largest poloidal and toroidal mode numbers above $10^{-2}B_{00}$. From the plasma,
the collisionality of every species,

$$ q_a = \log_{10}\frac{Z_a^2\,(\sum_b Z_b^2 n_b)\,L_c}{T_a^2}, \qquad n \text{ in } 10^{20}\,\mathrm{m^{-3}},\ T \text{ in keV},\ L_c \text{ in m}, $$

of which the lowest over species and surfaces sets the grid (the hot electrons of an HSX-like deck, not
its ions, are the hardest species). The pitch resolution that the references ask for follows
$N_\xi \approx 86\cdot 10^{-0.45\,q}$ for a field with toroidal structure and $457\cdot 10^{-0.45\,q}$
for an axisymmetric one (the banana boundary layer); the grid is the smallest rung of the ladder
$(13,17,24,5)$, $(15,25,32,6)$, $(17,33,48,6)$, $(19,41,64,8)$, $(21,49,96,8)$ (tokamak:
$(13,1,24,5)$, $(25,1,48,6)$, $(49,1,96,8)$, $(65,1,160,12)$, $(81,1,256,14)$) with at least that many
pitch modes, with $N_\theta \ge 4 m_{max} + 7$ and $N_\zeta \ge 4 n_{max} + 9$ for a broad spectrum. If the
last rung is needed the grid is the *safe finer grid*, not a certified one, and the case warns: no
reference converged to 5% could be computed there at a reasonable cost. The warning also covers a geometry
file that cannot be read when the case is parsed.

Error of the particle flux (against $T_i$ times the ion heat flux, because it is zero by symmetry in a
quasi-symmetric field), ion and electron heat flux, and parallel current (against its largest value over the
ladder), the worst over two surfaces, $E_r = 0$, hydrogenic ions and electrons with full Fokker-Planck
collisions, against the finest grid computed for that case ("old" is the rule of 2.12.0, the ion collisionality
$c = \log_{10}(n_{20}/T_i^2)$ and nothing else). Cases marked * were not used to fit the constants.

| case | $q$ | old grid | old error | new grid | new error | reference grid |
|---|---|---|---|---|---|---|
| tokamak, $10^{20}$, 1 keV | 1.22 | 49, 1, 96, 8 | 4.5% | 65, 1, 160, 12 | 1.1% | 81, 1, 256, 14 |
| tokamak, $3\times 10^{20}$* | 1.69 | 49, 1, 96, 8 | 0.5% | 49, 1, 96, 8 | 0.5% | 81, 1, 256, 14 |
| tokamak, $10^{19}$ | 0.22 | 65, 1, 160, 12 | 15% | 81, 1, 256, 14 (flagged) | not certified | |
| HSX, $10^{21}$, 1 keV | 0.99 | 13, 17, 24, 5 | 23% | 15, 25, 32, 6 | 1.2% | 17, 33, 48, 6 |
| HSX deck, $2\times 10^{19}$, $T_i = 0.1$, $T_e = 0.4$ | 0.08 | 13, 17, 24, 5 | 30% | 21, 49, 96, 8 (flagged) | not certified | 19, 49, 64, 8 |
| W7-X, $10^{21}$ | 1.36 | 13, 17, 24, 5 | 0.5% | 13, 17, 24, 5 | 0.5% | 17, 33, 48, 6 |
| W7-X, $10^{20}$ | 0.36 | 17, 33, 48, 6 | 1.2% | 19, 41, 64, 8 | (finest run) | 19, 41, 64, 8 |
| QH reactor, $10^{20}$ | 1.10 | 17, 33, 48, 6 | 0 | 15, 25, 32, 6 | 0.2% | 17, 33, 48, 6 |
| QH reactor, $10^{21}$ | 2.10 | 13, 17, 24, 5 | 1.4% | 13, 17, 24, 5 | 1.4% | 17, 33, 48, 6 |
| QH reactor, $3\times 10^{19}$* | 0.58 | 19, 41, 64, 8 | 0 | 17, 33, 48, 6 | 0.5% | 19, 41, 64, 8 |
| QA reactor, $10^{20}$ | 1.71 | 17, 33, 48, 6 | 0 | 13, 17, 24, 5 | 1.3% | 17, 33, 48, 6 |
| QA reactor, $10^{21}$ | 2.71 | 13, 17, 24, 5 | 1.9% | 13, 17, 24, 5 | 1.9% | 17, 33, 48, 6 |
| QA reactor, $2\times 10^{19}$* | 1.01 | 19, 41, 64, 8 | 0 | 15, 25, 32, 6 | 0.5% | 19, 41, 64, 8 |

The collisional end of the 2.12.0 rule was already adequate; what it missed is the connection length (HSX's is 0.5 m,
a quasi-helical reactor's 6 m, so the same plasma is far less collisional per connection length in HSX) and the
electrons, and it chose a tokamak grid of the stellarator ladder's cost for a case that needs a larger one.
Two limits of the evidence. The reference of the W7-X $10^{20}$ case is the grid the rule chooses (the next rung,
$21\times 49\times 96\times 8$, was killed at 36 GB), so its error is known only from the step before it
of the ladder (6.1%, 1.2%, then the chosen grid). The HSX electron heat flux is not monotone in $N_\zeta$ at
fixed $N_\theta = 19$, $N_\xi = 64$, $N_x = 8$: 2842, 2987, 3402, 3001 W/m^2 for $N_\zeta$ = 25, 33, 41, 49
(the ion heat flux moves by 3%); $N_\theta$ 19 to 21 and $N_x$ 8 to 10 change it by 0.1%, $N_\xi$ 64 to 80 by 1.1%.
That deck is therefore the safe finer grid with a warning, and `--check-grid` or `dkx converge` decides it.

**Joint grid $(N_\theta, N_\zeta, N_\xi, N_x)$ with `angles = "spectral"`**: the
smallest rung of the ladder $(11,13,16,4)$, $(13,17,24,5)$, $(15,25,32,6)$,
$(17,33,48,6)$, $(19,41,64,8)$, $(21,49,96,8)$ whose next rung moves the particle
and heat fluxes by less than 2% (analytic fields, $E_r = 0$; `>` means the ladder
ran out):

| $n$ at 1 keV | regime | W7-X | LHD | tokamak ($N_\zeta = 1$) |
|---|---|---|---|---|
| $10^{22}$ | collisional | 11, 13, 16, 4 | 13, 17, 24, 5 | 13, 24, 5 |
| $10^{21}$ | plateau | 13, 17, 24, 5 | 13, 17, 24, 5 | 25, 48, 6 |
| $10^{20}$ | $1/\nu$ | 17, 33, 48, 6 | > 21, 49, 96, 8 | > 65, 160, 12 |
| $\le 10^{19}$ | deep $1/\nu$ / banana | > 21, 49, 96, 8 | > 19, 41, 64, 8 | > 65, 160, 12 |

The tokamak column lists $(N_\theta, N_\xi, N_x)$. The W7-X profile of
{doc}`../benchmarks/validation_matrix` ($n \approx 10^{19}$, $T_i \approx 1$ keV,
$T_e \approx 4.75$ keV) sits in the last row, where the converged grid is
beyond the ladder: see the measured grid below.

- **Angles: use `angles = "spectral"`.** The fourth-order finite differences
  converge algebraically; Fourier collocation converges exponentially for a
  smooth $|B|$. Error of the particle and heat flux against the 21 x 49 spectral
  value at $N_\xi = 64$, $N_x = 8$:

  | field | angles | 11x13 | 13x17 | 15x25 | 17x33 | 19x41 |
  |---|---|---|---|---|---|---|
  | W7-X, $10^{20}$ | finite difference | 3.7% | 2.1% | 1.3% | 0.8% | 0.6% |
  | | spectral | 1.0% | 0.3% | 0.05% | 0.04% | 0.02% |
  | W7-X, $10^{19}$ | finite difference | 17% | 9.4% | 4.2% | 0.3% | 0.3% |
  | | spectral | 4.2% | 1.2% | 1.8% | 0.9% | 0.3% |
  | LHD, $10^{20}$ | finite difference | 2.7% | 2.7% | 2.7% | 2.8% | 2.0% |
  | | spectral | 1.9% | 0.4% | 0.7% | 0.3% | 0.1% |

  On the tabulated LHD $1/\nu$ case the finite-difference error is still 1.5%
  at 21 x 49; the spectral error is below 1% from 13 x 17. `spectral` is the
  default since 2.12.0; a case that sets `angles = "finite_difference"` keeps
  the stencils, and a case that omitted `angles` keeps its case ID but names
  the spectral numerics.
- **Pitch is the long axis at low collisionality.** The W7-X
  profile fluxes still move by 0.7-1.1% from $N_\xi = 96$ to 128 at $N_\theta,
  N_\zeta = 15, 37$; a root of the radial current needs $N_\xi \gtrsim 160$.
- **Speed converges fast once pitch does.** $N_x = 8 \to 14$ moves the same fluxes
  by 0.1% or less, so $N_x = 6$-8 is enough in production.
- **Strong $E_r$ needs angle.** At the W7-X electron root ($E_r \approx 7$ kV/m)
  $N_\theta = 15 \to 19$ moves the electron flux by 2.3%; $N_\zeta = 37 \to 49$ by 4%.
- **Start coarse, then refine jointly.** The checked-in examples use teaching
  grids (for example `theta = 9, zeta = 1, pitch = 8, speed = 4`) that run in
  seconds and are not converged. Raise the axes until `dkx converge` passes
  both verdicts at the tolerance you intend to quote.
- **Strong $E_r$ needs speed and pitch.** The normalized field
  $E_* = \dfrac{c\,G}{\iota\,v_s B_0}\dfrac{d\Phi_0}{d\psi}$ of Landreman et
  al. (Phys. Plasmas 21, 042503, 2014) compares $E_r$ with the value at which
  the $E\times B$ precession cancels parallel streaming for thermal particles.
  Below $|E_*| \approx 1/3$ (`dkx.validity.E_STAR_TRAJECTORY_AGREEMENT`) the
  trajectory models agree closely; above it they separate, the bootstrap
  current can change sign, and the speed and pitch resolutions must grow with
  $E_r$. `dkx.validity.normalized_radial_electric_field_of` returns $E_*$ per
  species from an operator build. Cold ions against hot electrons reach this
  regime first.
- **Record the pitch allocation.** Under `pitch_speed_ramp = 1` or `2`,
  raising `pitch` changes the truncation at several speed nodes at once; the
  result records the active modes per speed node
  (`metadata["phase_space"]`), and a study should quote them.
- **Check the ambipolar search separately.** Grid convergence at one field does
  not certify root discovery; use `[convergence]` for the search and
  `dkx plot --kind search` to look at it.

{doc}`../numerics/discretization` describes the grids, and
{doc}`../benchmarks/validation_matrix` lists which configurations have been
checked against reference codes.
