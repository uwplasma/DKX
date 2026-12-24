# Differentiation

The drift-kinetic operator, its right-hand side and the moment diagnostics are
pure JAX functions. A scalar built from a solved distribution (a flux, the
bootstrap current, an ambipolar $E_r$, a transport coefficient) can be passed
to `jax.grad` and returns the derivative with respect to geometry harmonics,
profiles or collisionality. Derivatives through the linear solve come from the
implicit function theorem, not from differentiating solver iterations.

```{figure} ../_static/figures/paper/dkx_autodiff_gradient_check.png
:alt: Reverse-mode gradients of DKX observables overlaid on centered finite differences.
:width: 88%

Reverse-mode `jax.grad` derivatives of kinetic observables (points) against
centered finite differences (line). Regenerate with
`tools/publication_figures/generate_autodiff_sensitivity_validation.py`;
`examples/tutorials/14_gradients.py` runs the same kind of check on one output.
```

## Implicit differentiation through the solve

Every route solves $A(p)\,u = b(p)$, with $p$ the differentiable parameters. For
an objective $J = g(u, p)$ the tangent $du/dp$ satisfies

$$
A\,\frac{du}{dp} = \frac{\partial b}{\partial p} - \frac{\partial A}{\partial p}\,u .
$$

The reverse-mode adjoint is one transposed solve at the converged state,

$$
A^\mathsf{T}\lambda = \left(\frac{\partial g}{\partial u}\right)^{\!\mathsf{T}},
\qquad
\frac{dJ}{dp} = \frac{\partial g}{\partial p}
 + \lambda^\mathsf{T}\left(\frac{\partial b}{\partial p} - \frac{\partial A}{\partial p}\,u\right).
$$

`solve(op, rhs, differentiable=True)` wraps the structured direct and recycled
Krylov routes in `solvax.implicit.linear_solve`
(`jax.lax.custom_linear_solve`). The transposed solve reuses the forward work:
on the structured route it is the same block-Thomas factors swept with
`transpose=True`; on the Krylov route it is a transposed-preconditioner GCROT
solve built from the same coarse operator. The outer root problems, the
ambipolar $E_r$ (`dkx.er.ambipolar_er`) and the nonlinear $\Phi_1$ Newton solve
(`dkx.phi1.phi1_state`), are wrapped in `solvax.implicit.root_solve`
(`jax.lax.custom_root`), so their derivatives also follow from the implicit
function theorem.

The factorization and substitutions take a gradient-free copy of the operator;
the gradient flows through the operator's action and its transpose at the
converged state. Forward mode (`jax.jvp`, `jax.jacfwd`) works through the same
wrapper.

The sparse direct route factors on the host, so it differentiates eagerly:
`jax.grad`, `jax.jvp`, `jax.jacrev`, `jax.jacfwd` and their compositions (a
Hessian included) of a function that is not jitted. While tracing, the
operator's primal is concrete; the route assembles and factors it there, once,
and hands `jax.lax.custom_linear_solve` the pinned operator's action as the
traced matvec and two `jax.pure_callback`s that keep the factors in their
closure. The callbacks run NumPy and SciPy only: a solve, one defect correction
against the assembled matrix, and the route's tolerance test with its
rounding-floor acceptance. Forward, tangent and transposed solves of one
operator, and all its right-hand sides, share that one factorization, which
lives as long as the traced computation. A solve that misses `tol` returns
NaN; `converged` stays `True` under tracing, as on every traced route, and
`check_adjoint` does not apply.

When the operator itself is traced (under `jax.jit`, `jax.vmap`, or a loop
such as the ambipolar $E_r$ root search) its primal is not concrete, and the
route raises `NotImplementedError` naming the alternatives:
`method="block_tridiagonal"` or `"gmres"` with `differentiable=True`. A
concrete operator under `jit` with a traced right-hand side is factored while
tracing: the operator is frozen at trace time, and its factors stay with the
compiled function. The callbacks need the CPU platform: on a GPU host use
`JAX_PLATFORMS=cuda,cpu` or leave it unset; `JAX_PLATFORMS=cuda` is refused
with that message. Every call copies its operands to the host. Without
tracing, a host workflow passes the stored factors back with
`solve(..., factors=result.factors, transpose=True)`, at 0.15 of a primal
({doc}`factor_reuse`).

## What is differentiable

```{list-table}
:header-rows: 1

* - Target
  - What flows
  - Entry point
* - Geometry
  - Boozer harmonics $\hat B_{mn}$ and derived metric coefficients, from analytic schemes and JAX-native producers
  - `KineticOperator.apply`, `dkx.workflows.geometry_adapters`
* - Profiles
  - densities, temperatures, their radial gradients, `nu_n`, the $E_r$ drive
  - `KineticOperator.rhs` and the operator coefficients; `dkx.prepare_er_scan(..., differentiable_profiles=True)`
* - Ambipolar $E_r$
  - the root of $J_r(E_r) = 0$ and any function of it
  - `dkx.er.ambipolar_er`
* - $\Phi_1$ state
  - $\Phi_1(\theta,\zeta)$ from the quasineutrality Newton solve
  - `dkx.phi1.phi1_state` (requires `Nxi_for_x_option = 0`)
* - Monoenergetic transport matrix
  - RHSMode 3 coefficients and the energy-convolved thermal $L_{ij}$
  - `dkx.monoenergetic.monoenergetic_database_from_operator(..., differentiable=True)`
* - Kinetic bootstrap current in a VMEX optimization
  - $\langle \mathbf{j}\cdot\mathbf{B}\rangle$ through `vmex -> booz_xform_jax -> dkx`
  - `dkx.bootstrap.KineticBootstrapMismatch`
```

The monoenergetic database differentiates with respect to its scan inputs
$\nu'$ and $E^*$ and to $\iota$, $\hat G$, $\hat I$ passed as JAX values, and it
runs under `jax.jit` (`tests/test_monoenergetic_gradients.py`). With
`differentiable=True` the scan points are one batched solve (`dkx.batch`), so
the traced program does not grow with the number of points.

Not differentiable: the file readers (`input.namelist`, `.bc` Boozer files,
`wout_*.nc`), which are provenance and parity tools, and the host
NumPy/QUADPACK Fokker–Planck coefficient builder. Full Fokker–Planck profile
derivatives use the opt-in prepared builder
`dkx.collisions.prepare_fokker_planck_v3_profiles`, a Gauss–Legendre quadrature
(128 points per panel by default) that refreshes all four collision kernels on
device. Masses, charges, the normalization and the Coulomb logarithm stay fixed.
The differentiable $\Phi_1$ helper raises `NotImplementedError` with an active
`Nxi_for_x` ramp.

## Admission of the adjoint

A gradient is only as good as its transposed solve, and a bad adjoint is
invisible from outside: the forward solution and every field of `SolveResult`
look healthy while the vector-Jacobian product is wrong. A residual does not
tell. On the two-species Fokker–Planck deck with `constraintScheme = 1` and
finite $E_r$ (condition number $6\times10^{10}$, the near-null vector is the
ion parallel flow) an unrefined electron-flux adjoint meets `1e-10 ||g||`
with a forward error of 8e-6 and a gradient wrong by 4e-4, while a
random-cotangent adjoint that stalls at 1.5e-8 ||g||, its rounding floor, is
exact to 1e-15.

DKX therefore admits each forward and transposed solve by an estimate of its
forward error. After the solve, a defect correction $A\,\delta x = b - Ax$ is
computed with the route's own factors or preconditioner (a GCROT solve to
`1e-2` in at most 16 restart cycles on the Krylov route, a substitution on
the structured ones) and added to $x$. At least two and at most four corrections run, the later ones while a
correction is above $\tau\|x\|$ with $\tau = \max(\mathrm{tol}, 32\,\epsilon)$
times `adjoint_residual_factor`. A column is admitted if and only if

1. its last correction converged and at least halved the defect it was
   computed for,
2. $\|\delta x\| \le \tau\,\|x\|$ for that correction, and
3. $\|A\|\,\|x\| \le \|b\|/(32\,\epsilon)$, with $\|A\|$ estimated from two
   random sign probes.

Here $\epsilon$ is the float64 rounding unit: DKX solves run in float64 only
(`dkx.require_float64`), and every right-hand side is cast to it.

Otherwise the result is NaN. The loop is traced (`lax.while_loop`), so it
works under `jit` and `vmap`; a gradient costs four to eight extra solves of
the kind the route already runs. `check_adjoint=False` skips the refinement
and the check and returns the unrefined solves; `record_adjoint=True` also
records the residuals and the last relative correction in
`SolveResult.adjoint` through a host callback.

This is an estimate, not a bound. If the correction operator $M$ leaves a relative
defect $\rho$ ($\|A M r - r\| \le \rho \|r\|$) with $\rho\,\kappa(A) < 1$, the
error left after the last correction is at most
$\rho\kappa/(1-\rho\kappa)\,\|\delta x\|$. Nothing checks $\rho\kappa < 1$, and at
$\rho = 10^{-2}$ it holds only for $\kappa < 100$. Beyond that the test relies on
the error showing in the defect. Condition 3 rejects states whose
rounding in $Ax$ alone exceeds $\|b\|$: $\|A\|\|x\|/\|b\|$ is a lower bound on
$\kappa$, and beyond $1/(32\epsilon)$ float64 carries no information about
the solution. On the two numerically singular test decks at tol 1e-6, the
structured routes reject every forward and transposed solve by the
correction test (estimates 5e-5 to 9). On the Krylov route the correction
test rejects the forward solves; both adjoints have estimates near 1e-9,
inside the bound, because their arbitrary null component makes every
correction small next to $\|y\|$, and only condition 3 rejects them
($\|A\|\|y\|/\|g\|$ above $10^{24}$). The two probes give 0.10 to 0.15
of $\|A\|_2$ on the two singular decks (schemes 5 and 11) and 0.53 on scheme 12. Condition 1 on the second correction
catches a correction that cannot see a direction of the error once that
direction dominates the defect: the first correction leaves it there, and the
second cannot halve it.

What it can miss. For a non-normal operator near the cap of condition 3 an
error along a weak direction can sit below the rest of the defect, even when
GCROT solves each correction to `1e-2`: on a 6 by 6 example with
$\kappa = 3\times10^{12}$ some right-hand sides are admitted at tol 1e-10 with
an error of 0.2 %. An admitted solve at such a condition number should be
checked with `method="direct"`. A user `precond=` that is rank-deficient along a direction is
caught once the error along it shows in the defect; below that it is not (on
the condition-$6\times10^{10}$ deck, a correction blind to the smallest
singular vector admits an error of 1e-9 along it at tol 1e-10 and rejects
1e-7 and above). The bound is normwise: a component much smaller than
$\|x\|$ can keep a large relative error, and an observable that is a
cancellation, $|J||\lambda| \gg |g|$, can be wrong by more than the bound
on $\lambda$ (measured on that deck with collisions scaled by 0.01: a flow
moment off by 3e-8 at tol 1e-10). A solve whose attainable accuracy, about
$\kappa\epsilon$, is above $\tau$ returns NaN, even where the requested
derivative is structurally zero. On the scheme-12 monoenergetic test deck
($\kappa = 2.6\times10^{13}$, so $\kappa\epsilon \approx 6\times10^{-3}$) the
corrections of the flux adjoints stay between $7\times10^{-7}$ and
$2\times10^{-5}$ of $\|\lambda\|$, above $\tau$ at the default tolerance, and
their gradients are NaN. The derivatives with respect to $\hat T$, $\hat n$
and $E_r$ are exactly zero there, because those parameters do not enter that
system ($\partial b/\partial p - (\partial A/\partial p)\,u = 0$): for such a
derivative, `method="direct"` returns the zeros with its own check;
`check_adjoint=False` also returns them, but drops the check for every other
derivative of the same call. When the estimate lands within rounding of
$\tau$, a jitted and an eager evaluation of the same point can disagree on
NaN; where measured, the finite one is right.

The refined admission covers the recycled Krylov route, full-state
structured solves and generated full recovery, including its half-size
parity chains, whose traced right-hand sides and corrections take both
sectors. `batched_solve` certifies a differentiable element of the Krylov
and full-state structured routes by that admission and the
momentum-corrected PAS solve accepts what it admits; other states are held to
their residual. The sparse direct route keeps its own test: the residual
under `tol`, or the rounding floor confirmed by one correction. Its LU solve
with one refinement step is backward stable and does not stop at `tol`, so
its accuracy does not depend on `tol`: on the condition-$6\times10^{10}$ deck
its flux gradients are right to 1e-14 at tol 1e-10 and 1e-6. Partial
recovery on the truncated structured kernel (next section) has no
full-equation adjoint admission, because its zero-padded state is not a
full-equation solution; its retained rows keep the residual test.

## The truncated structured kernel

The truncated kernel ({doc}`solver_routes`) inverts a reduced,
Schur-complemented operator on the lowest `tier1_keep_lowest` Legendre blocks.
Using its zero-padded state with a full-operator $A^\mathsf{T}$ adjoint would be
inconsistent, so it stays outside the implicit wrapper and its blocks are
generated on the fly. Plain `jax.grad` tapes the generated sweeps, and the
reverse pass costs $\mathcal{O}(N_\xi m^2)$ per $(s, x)$ chain.

`solve(..., tier1_adjoint_window=w)` routes through SOLVAX's
structure-preserving custom VJP instead. The right-hand-side gradient is an
exactly generated truncated solve of the transposed operator, and coefficient
gradients are pulled back through the block assembly on the leading `keep + w`
blocks, so reverse mode costs $\mathcal{O}((K + w) m^2)$. The right-hand-side
gradient has no window error; the coefficient-gradient error decays as
$\mathcal{O}(\rho^{2w})$ for the block-dominant collisional operators this
kernel serves, and $w \ge N_\xi$ reproduces the taped gradient exactly. The
default `None` keeps the taped gradient. The option is reverse mode only: JAX
cannot push `jvp` through a `custom_vjp`.

Compiled temporary working set of `jax.grad` through the truncated solve on the
tiny scheme-1 pitch-angle-scattering fixture, window `w = 4`
(XLA `memory_analysis().temp_size_in_bytes`):

```{list-table}
:header-rows: 1

* - $N_\xi$
  - taped (MiB)
  - `tier1_adjoint_window=4` (MiB)
* - 8
  - 0.161
  - 0.068
* - 32
  - 0.528
  - 0.068
* - 128
  - 1.994
  - 0.068
* - 256
  - 3.949
  - 0.068
```

With `tier1_keep_lowest = Nxi` and `differentiable=True`, full generated
recovery uses the implicit linear solve and, when the storage estimate fits
`tier1_memory_budget_gb`, retains the generated Schur LU factors for the forward
and transposed solves.

## Measured accuracy

Each differentiable path is checked against centered finite differences:

```{list-table}
:header-rows: 1

* - Target
  - Reverse-mode route
  - `grad` against finite difference
* - Pitch-angle scattering with $E_r$, kinetic outputs
  - recycled Krylov transposed solve
  - `2.9e-6`
* - Ramped pitch-angle scattering, RHSMode 1, partial recovery
  - truncated block-Thomas, taped reverse mode
  - agree at `rtol = 1e-6`
* - Monoenergetic $L_{11}$ with respect to $\hat B_{mn}$
  - structured direct plus energy convolution
  - `5.5e-10`
* - Energy convolution to thermal $L_{ij}$
  - closed form against a full RHSMode 2 solve
  - `5.8e-14`
* - `FSABjHat` with respect to density and temperature gradient drives, four upstream decks
  - structured direct and recycled Krylov
  - `4.7e-10` to `4.8e-7`
```

Finite differences have no exact answer to converge to; the step trades
truncation against solver noise. `tools/benchmarks/ad_vs_fortran_fd.py` sweeps
the step and reports the error floor rather than one value. The four decks of
the last row are restricted to those whose reference solve is well converged in
the true residual, since a finite difference of an under-converged reference
measures its noise.

## Measured cost

### Against the primal

On an analytic `geometryScheme=1` pitch-angle-scattering deck at
`(Ntheta, Nzeta, Nxi, Nx) = (13, 13, 16, 6)`, 16,230 unknowns, objective
`FSABjHat`, parameters scaling `THat`, `nHat` and `dTHat/dpsiHat`
(`tools/benchmarks/derivative_cost.py`; Xeon W-2295 pinned to four cores, one
XLA/BLAS thread, float64, nine repeats after warm-up):

```{list-table}
:header-rows: 1

* - Arm, under `jax.jit`
  - median s
  - min s
* - primal, `differentiable=True`
  - 0.373
  - 0.304
* - `jax.grad`
  - 0.373
  - 0.338
* - `jax.value_and_grad`
  - 0.366
  - 0.316
```

A compiled gradient costs 1.00 (median) to 1.11 (minimum) of the differentiable
primal. Its components, compiled: the band assembly and factorization
(`build_tier1_solver`) take 0.31 s, about 85 % of a primal; one block-Thomas
substitution 0.030 s; an operator application, a transposed application, and
the vector-Jacobian product of $A(p)u - b(p)$ at fixed $u$ about 0.0002 s each.
A gradient adds one transposed substitution with refinement and the residual
VJP, which is the adjoint pattern's cost (Paul, Abel, Landreman & Dorland,
*J. Plasma Phys.* 2019); XLA removes the unused tangent of the factorization.

Executed operation by operation, the same gradient costs about twice its primal,
because each of its 13,698 primitives (against 5,783 for a plain primal and
8,460 for a differentiable one) is dispatched separately. The structured route
therefore compiles itself: band assembly and elimination run as one compiled
program per operator structure, and `Tier1Solver` is a pytree so a neighbouring
operator reuses the executable. On loaded hosts the eager primal and gradient
run within 1.2 to 1.4 of their compiled times, and eager and compiled gradients
agree to `4e-16`. Wrapping the objective in `jax.jit` remains the fastest form;
see {doc}`compilation_and_parallelism`.

### Against finite differences

A central-difference gradient of $k$ parameters costs $2k$ converged solves.
The implicit gradient costs one transposed solve whatever $k$ is.

```{figure} ../_static/figures/paper_benchmarks/gradient_cost_scaling.png
:alt: Gradient wall time against parameter count, and agreement across four configurations.
:width: 95%

Four upstream decks spanning one and two species, pitch-angle and
Fokker–Planck collisions, and zero and finite `Er`. The objective is
`FSABjHat`; the parameters are the per-species density and temperature
gradient drives. Regenerate with `tools/paper_benchmarks/gradient_cost_scaling.py`.
```

The finite-difference cost is measured at every $k$, not extrapolated: on the
two-species decks the four points are `2.86, 5.71, 8.56, 11.37` s, linear at
3.1 s per parameter, against a flat one-adjoint cost. At $k = 4$ the ratio is
only 1.4× to 7.1×, because eight solves are the same order as one forward plus
one adjoint. The claim is the slope: profile and geometry optimization runs at
$k$ in the tens, where the slope dominates.

## The optimization chain

Stellarator optimization with a kinetic objective closes the loop from the
plasma boundary to a neoclassical figure of merit under automatic
differentiation:

$$
\text{boundary}
\xrightarrow{\ \texttt{vmex}\ } \{\hat B_{mn}\}
\xrightarrow{\ \texttt{booz\_xform\_jax}\ } \text{Boozer geometry}
\xrightarrow{\ \texttt{dkx}\ } \langle \mathbf{j}\cdot\mathbf{B}\rangle,\ D_{ij},\ \Gamma_s .
$$

`dkx.bootstrap.KineticBootstrapMismatch` exposes the kinetic
$\langle \mathbf{j}\cdot\mathbf{B}\rangle$ as a VMEX objective term with the
interface of VMEX's Redl term, so VMEX's implicit Jacobian differentiates
through the Boozer transform and an exact structured drift-kinetic solve on
each surface. `examples/advanced/QA_optimization_bootstrap_dkx.py` runs it.
The workflow is in {doc}`../tutorials/08_phi1_bootstrap_gradients`.

On the CPU, use VMEX 0.17 or later and import `vmex.core` before the first JAX
operation. Otherwise an equilibrium solve outside `jax.jit` can hang, because it
runs JAX inside a host callback. This includes the solves of a `VmecProblem`
with a `KineticBootstrapMismatch` term, also with VMEX 0.18.2. Calling
`jax.config.update("jax_cpu_enable_async_dispatch", False)` before the first
operation has the same effect as the early import.

`examples/advanced/ambipolar_bootstrap_dkx.py` uses a demonstration grid. Its
check shows that the Jacobian matches the discrete equations, not that the
derivative is converged. At fixed surfaces it changes by +31 % ($s = 0.29$) and
+8 % ($s = 0.63$) from the grid of its test (`MPOL = 5`, `NS = 13`) to
`MPOL = 7`, `NS = 37`, and it is not converged at either.

With `ambipolar=True`, called as `term.residuals_state(state, rt)` the roots are found
inside the traced program, starting from `er_initial`. Finding them on the host first,
warm-started, and passing them in keeps the warm start: `roots = term.roots(state, rt)`, then
`term.residuals_state(state, rt, roots)` (traced `roots` argument; the derivative
through the root, $j_p - j_E J_p / J_E$, is unchanged). For a loop that owns the state,
`f = term.cached_residuals(rt)` is the same in one argument, and `jax.jvp` / `jax.jacfwd`
of `f` use the roots of the primal state. The roots are warm-started, so a repeat
call starts from the last root; on a flat $J_r(E)$ it may land on another root.

These scripts implement the full differentiable chain; running one is not by itself a
qualified optimization. A qualified result also needs the converged final equilibrium,
the original-equation residual of every kinetic solve, derivative checks against finite
differences, a finer-grid repeat of the objective and an independent reference.

## Algebraic error of a linear moment

`dkx.sensitivity.linear_observable_algebraic_error` uses the same adjoint to
estimate the algebraic error of a linear moment $c^\mathsf{T}u$: with
$r = b - Au$ and $A^\mathsf{T}\lambda = c$, the signed correction is
$\lambda^\mathsf{T} r$. An approximate adjoint leaves the remainder
$(c - A^\mathsf{T}\lambda)^\mathsf{T}(u_\mathrm{exact} - u)$, which a small
transposed residual does not bound on an ill-conditioned operator (Pierce &
Giles, *J. Comput. Phys.* **200**, 2004). The estimate is an error correction,
not an error bound; its use in convergence reports is in
{doc}`../user_guide/convergence`.

## Worked examples

- `examples/tutorials/14_gradients.py`: gradients on the operator lane.
- `examples/tutorials/15_optimization.py`: a shape derivative through
  `FluxSurfaceGeometry.from_fourier` and the kinetic solve, checked against
  central differences.
- {doc}`../tutorials/08_phi1_bootstrap_gradients`.
