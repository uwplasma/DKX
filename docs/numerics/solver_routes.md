# Solver routes

Every linear solve in DKX goes through one function, `dkx.solve.solve`, over a
`KineticOperator`. With `method="auto"` (the default) it picks the cheapest
route that can answer the operator in front of it. There are three routes. The
factorizations, the Krylov method and the implicit-differentiation wrappers
underneath them come from the SOLVAX library, a required dependency listed in
`pyproject.toml`.

```{list-table}
:header-rows: 1

* - Route
  - Case-file `[solver] method`
  - `solve(method=...)`
  - What it does
* - Structured direct
  - `structured_direct`
  - `"block_tridiagonal"`, `"block_tridiagonal_truncated"`
  - Exact block elimination along the Legendre index: one chain per (species, speed) pair, or one speed-coupled chain for Fokker–Planck and Sugama collisions
* - Recycled Krylov
  - `recycled_krylov`
  - `"iterative"` (alias `"gmres"`)
  - Matrix-free GCROT-recycled flexible GMRES, right-preconditioned by an exact solve of a simplified operator
* - Sparse direct referee
  - `sparse_direct_referee`
  - `"direct"`
  - Host factorization of the assembled, equilibrated matrix
```

Some code identifiers keep a numbering from the package's history: `tier1`
names belong to the structured direct route (`tier1_keep_lowest`,
`DKX_TIER1_MEMORY_BUDGET_GB`), `tier2` to recycled Krylov and `tier3` to sparse direct. Prose on these pages
uses the route names.

## The `auto` policy

```{list-table}
:header-rows: 1

* - Operator
  - Route taken
  - Reason
* - DKES trajectories or $E_r = 0$, pitch-angle scattering, `constraintScheme` 0 or 2, uniform `Nxi_for_x`, full-band estimate within budget
  - structured direct, full factorization
  - block tridiagonal in $L$; $(s, x)$ chains uncoupled
* - Same family, ramped `Nxi_for_x` or full-band estimate over budget, RHSMode 1, 2 or 3
  - structured direct, truncated
  - drives and output moments live on $L \le 2$
* - Full Fokker–Planck or improved Sugama collisions, DKES trajectories, no tangential drifts, no $\Phi_1$, elimination within 150 GFlop per right-hand side and within budget
  - structured direct, speed-coupled
  - block tridiagonal in $L$ with $(s, x)$-coupled blocks
* - Same, larger
  - recycled Krylov
  - dense speed and species coupling makes the blocks $N_s N_x$ times wider
* - Full-trajectory $E_r$ terms, magnetic drifts
  - recycled Krylov
  - $L \pm 2$ couplings
* - Recycled Krylov stalled after its escalation ladder, and the system is small (or MUMPS was selected with a budget)
  - sparse direct
  - last resort, printed as a one-line notice
```

The structured route is admitted by `dkx.solve.tier1_available`, which asks the
operator's own block extraction (`KineticOperator.legendre_blocks` refuses
Fokker–Planck and $L\pm2$ terms) and requires the constraint border to be
diagonal over $(s, x)$: `constraintScheme` 0 or 2, and not a speed grid with a
node at $x = 0$. The choice between full and truncated elimination is a memory
decision. The full factorization is charged 2.5 times its band storage
(`tier1_peak_memory_bytes`) and is taken when that fits
`tier1_memory_budget_gb`, default 8 GB (`DKX_TIER1_MEMORY_BUDGET_GB`); the default
matches the validated HSX head-to-head (`tools/benchmarks/tier1_hsx_head_to_head.py`).

A caller that reads only the written moments can say so with
`solve(..., outputs="moments")`. `auto` then takes the truncated elimination
also when the full bands fit, wherever it is valid and its chains are half
size (a stellarator-symmetric deck without $E_r$, on concrete inputs; see
below). On a `19 x 31` surface with $N_\xi = 48$ and five speeds that takes
about a third of the time or less and a quarter of the memory; decks well
below `13 x 21 x 48` gain no time. For $\nu_n \ge 8.5\times10^{-5}$ the moments
agree with the full-band route to $10^{-6}$ relative: $10^{-12}$ at moderate
collisionality and $7\times10^{-8}$ at the lower end, where the full bands are
the closer of the two to the sparse direct referee. With
full-size chains the truncated sweep saves memory but not time, so those
decks keep the full bands. At lower collisionality
rounding can leave the truncated solve just above `tol`; `auto` then solves
with the full bands before it tries an iterative route. The returned state is zero above the retained
blocks, so the default stays `outputs="state"`, and an explicit `method`,
stored `factors`, `keep_lowest = Nxi` or below its default, or a traced,
transposed or differentiable solve is never rerouted.
The monoenergetic database, which reads the transport matrix only, asks for
moments.

Each decision prints one line, for example
`[dkx.solve] memory-bounded structured direct route: truncated block-Thomas (keep_lowest=4); ...`,
so a log shows which route ran and why. An explicit `method` that cannot handle
the operator raises instead of falling back.

## Structured direct: block elimination along $L$

When the operator is block tridiagonal in $L$ and the $(s,x)$ axes are
uncoupled, the system splits into $N_\mathrm{species} N_x$ independent chains of
$N_\xi$ dense $m\times m$ blocks, $m = N_\theta N_\zeta$, each with a rank-one
constraint border that is absorbed exactly. For one chain with diagonal blocks
$D_k$ and couplings $L_k, U_k$,

$$
A =
\begin{bmatrix}
D_0 & U_0 \\
L_0 & D_1 & U_1 \\
& \ddots & \ddots & \ddots \\
& & L_{n-2} & D_{n-1}
\end{bmatrix},
$$

the block-Thomas recursion factors

$$
S_0 = D_0,\qquad C_0 = S_0^{-1}U_0,\qquad
S_k = D_k - L_{k-1}C_{k-1},\qquad C_k = S_k^{-1}U_k,
$$

and every later right-hand side costs one forward and one backward sweep,

$$
y_0 = S_0^{-1}b_0,\qquad y_k = S_k^{-1}\left(b_k - L_{k-1}y_{k-1}\right),\qquad
u_k = y_k - C_k u_{k+1}.
$$

The chains are eliminated with a `vmap`-ed block-Thomas kernel from
`solvax.direct`, and multiple right-hand sides share one elimination. The
tridiagonal Legendre structure and its elimination follow Escoto's thesis
(arXiv:2510.27513) and the block-tridiagonal treatment of the monoenergetic
equation by Hirshman, Shaing, van Rij, Beasley & Crume, *Phys. Fluids* **29**,
2951 (1986).

### Speed-coupled elimination for Fokker–Planck collisions

The linearized Fokker–Planck and improved Sugama operators are diagonal in $L$
and in the angles but dense in $(s, x)$. With DKES trajectories and no
tangential drifts every other term stays block tridiagonal in $L$, so
`dkx.structured_direct.build_coupled_solver` eliminates one chain whose blocks
have size $n_L = (\text{active } (s,x) \text{ pairs at } L)\,N_\theta N_\zeta$,
shrinking where the `Nxi_for_x` ramp drops speeds. Three details make it exact
and stable:

- It eliminates from $L = N_\xi - 1$ down. The $L = 0$ collision block is
  singular (density and energy), so the recursion must reach it last.
- Momentum conservation leaves the $L = 1$ block singular at every angle. The
  Schur complement from $L \ge 2$ lifts all of it but one parallel flow per
  species; a rank-$N_s$ term $g\,QQ^T$ is added there and removed again with the
  Woodbury identity.
- The constraint border of any `constraintScheme` is eliminated with
  $\tilde A = A + \gamma BC$ and a $2N_s \times 2N_s$ Schur solve.

A sweep over speed with the upper speed triangle moved to the right-hand side
would be cheaper, but it is not exact in DKX's speed basis: the strict lower
self-species triangle is 1–3% of the diagonal at $L = 0$, and the electron–ion
block's is as large as its diagonal. That is why `coarse_triangle` remains a
Krylov preconditioner rather than a solver.

The elimination costs $\sum_L (\tfrac23 n_L^3 + 2 n_L^2 n_{L+1})$ flops and
stores one LU per $L$. Three refinement sweeps against the operator take the
residual to its conditioning floor ($\mathrm{cond} \approx 10^{10}$ on two-species
decks). Measured on eight cores of the benchmark host against recycled Krylov
(warm solve; refactorization included):

```{list-table}
:header-rows: 1

* - Deck (upstream suite)
  - GFlop
  - Coupled direct
  - Recycled Krylov
* - `tokamak_1species_FPCollisions_withEr_DKESTrajectories`
  - 0.13
  - 0.07 s
  - 0.82 s (45 iterations)
* - `quick_2species_FPCollisions_noEr`
  - 0.83
  - 0.18 s
  - 0.50 s (90)
* - `transportMatrix_geometryScheme2`, 3 right-hand sides
  - 60
  - 2.8 s, 1.1 GB RSS
  - 33 s (1,181), 0.9 GB
* - `transportMatrix_geometryScheme11`, 2 right-hand sides
  - 279
  - 9.9 s, 2.5 GB
  - 48 s (372), 1.7 GB
* - `geometryScheme4_2species_noEr`
  - 560
  - 19.8 s
  - 7.1 s (26)
* - `filteredW7XNetCDF_2species_noEr`
  - 4,470
  - 116 s, 15.7 GB
  - 26 s (20), 5.7 GB
```

A stored factorization re-solves `transportMatrix_geometryScheme2` in 0.37 s and
`geometryScheme11` in 1.2 s, which is what an $E_r$ scan or an adjoint reuses.
`method="auto"` takes the route when the estimate (`coupled_peak_memory_bytes`)
fits the structured budget and the elimination is at most 150 GFlop per
right-hand side. The large Fokker–Planck decks stay on recycled Krylov: the
estimate is 81 GB and 67 TFlop for
`sfincsPaperFigure3_geometryScheme11_FPCollisions_2Species_DKESTrajectories` and
259 GB and 246 TFlop for `HSX_FPCollisions_DKESTrajectories`, and the gap deck
`(Nxi, Nx) = (120, 16)` is larger still.

`preconditioner="coupled"` uses the same elimination as a Krylov preconditioner
for those decks: the blocks $L < 2$, which carry the drives, fluxes and flows,
keep the full species-speed coupling, and the tail keeps only the
$(s, x)$-diagonal of the collision operator, so its Schur complements stay one
$(N_\theta N_\zeta)^2$ block per pair, stored in float32. $E_r$ xiDot/xDot terms
and the $L \pm 2$ half of the tangential drifts are left out of the factored
operator; the $L$-diagonal drift half is kept at $L \le 2$, as in the coarse route.
The tail is eliminated and swept by `lax.scan`, padded with identity blocks
where `Nxi_for_x` truncates; its bands are two scalars per $L$ over shared
streaming and mirror blocks. The dense $L < 2$ Schur step is formed one column
pair at a time, never as the full $W = S^{-1} L_o$. The tail factors are float32
and the dense $L < 2$ factors float64 on every backend: their condition numbers
reach 2e12 on the NCSX H + e deck at $E_r = 0$, where float32 factors took an
A100 60-64 GCROT iterations and a CPU 23 against 14, and left the electron flow
2.2e-5 off at tolerance 1e-7; in float64 both backends agree to 1e-13. The CPU
pays for it in build time on that deck (101 s to 140 s).

`method="auto"` takes `coupled` instead of `coarse` for Fokker–Planck and
Sugama decks without magnetic drifts when `coupled_precond_peak_bytes` fits `krylov_memory_budget_gb`
(or `DKX_KRYLOV_MEMORY_BUDGET_GB`), and otherwise half the physical memory,
capped by the memory available at the call: physical memory makes the choice, so
another process changes it only when the build would not fit beside it. The estimate (stored float32 factors, three float64 dense blocks, a
2.5 GB floor) is 17.0 GB against 16.6 GB measured on HSX FP and 17.4 GB against
17.0 GB on W7-X drifts. This trades memory for speed: on HSX FP, 508 s and
16.6 GB against 1,100 s and 15.0 GB for `coarse`. Warm
solves on a laptop (14 cores, shared), recycled GCROT to 1e-10:

| deck | `coarse` | `coupled` |
| --- | --- | --- |
| HSX FP DKES, $11 \times 45$ angles, $N_\xi = 80$ (396k) | 46 it, 7.6 s, 6.5 GB | 17 it, 7.6 s, 6.9 GB |
| `filteredW7XNetCDF_2species_noEr` (300k, cold) | 20 it, 17 s, 3.5 GB | 13 it, 23 s, 5.5 GB |
| reduced `HSX_FPCollisions_fullTrajectories` | 30 it | 16 it |
| reduced `filteredW7XNetCDF_2species_magneticDrifts_withEr` | 23 it | 17 it |

It cuts iterations two to three times but costs a little more memory than the
coarse bands, so it is not an `auto` choice; it pays where iterations dominate.

### Truncated storage

The drives of RHSMode 1, 2 and 3 (radial gradients on $L = 0, 2$, the inductive
field on $L = 1$) live on the lowest three Legendre modes and every transport
moment on the lowest three, except the RHSMode 1 vm momentum flux, which contracts
$L = 1$ and $L = 3$.
The truncated kernel therefore runs the forward elimination over all $N_\xi$
blocks but keeps only the lowest `tier1_keep_lowest` blocks of the solution
(default 4 for RHSMode 1 and 3 for RHSMode 2 and 3). Its peak memory is

$$
\mathcal{O}\!\left(K\,m^2\right),\qquad K = \texttt{tier1\_keep\_lowest},
$$

independent of $N_\xi$ and $N_x$. At the 744,610-unknown HSX resolution one
$2875^2$ block is about 66 MB, and the truncated route needs about 0.3 GB where a
full-band factorization of the same operator would need about 91 GB. On an RTX
A4000 a 2,525,010-unknown solve peaks at 2.21 GB of device memory where the
full-band charge is about 208 GB (`tools/benchmarks/gpu_anatomy_figure.py`; see
{doc}`compilation_and_parallelism`).

The truncated tail is zero-filled. Moments computed from it are exact, but the
state is not a solution of the full equation, so workflows that audit the
original residual request every block with `SolverOptions(keep_lowest=Nxi)` or
`retain_full_state=True` ({doc}`../user_guide/convergence`). Each $(s,x)$ chain
is eliminated with its own length `Nxi_for_x[ix]`, which is why ramped decks run
on the truncated kernel only: the full-band factorization needs uniform
`Nxi_for_x`.

### Half-size chains on stellarator-symmetric decks

Let $S$ reflect the angles and the pitch together,
$(Sf)(x,\xi,\theta,\zeta) = f(x,-\xi,-\theta,-\zeta)$, so mode $l$ picks up
$(-1)^l$ and the grid point $(\theta_j,\zeta_k)$ goes to $(-\theta_j,-\zeta_k)$.
In a stellarator-symmetric field $B$, $\hat D$, $B^\theta$, $B^\zeta$ are even
in $(\theta,\zeta)$ and $\partial_\theta B$, $\partial_\zeta B$ odd; centred and
spectral derivatives are odd. Streaming and mirror flip the angular parity and
change $l$ by one, collisions keep both, so the operator commutes with $S$. The
radial drives ($l = 0, 2$, odd in angle), the inductive drive ($l = 1$, even)
and every flux and flow moment lie in the sector $Sf = -f$; the constraint rows
and source columns ($l = 0$, even) lie in $Sf = +f$. A drive therefore needs only
the sector $-1$, which has no border and is nonsingular on an irrational
surface. Each of its chains carries odd angular functions at even $l$ and even
ones at odd $l$: pair differences, or the fixed points $(0,0)$ and pair sums,
padded with an identity row to the common size $(N_\theta N_\zeta + 1)/2$ (the
grid is odd). The truncated kernel eliminates those half-size blocks, a
quarter of the memory and an eighth of the elimination work.

The reduction is decided from the operator's own arrays: $B$, $\hat D$,
$B^\theta$, $B^\zeta$, $\partial B$, the quadrature weights and the derivative
matrices must have their parity to $10^{-12}$, there must be no ExB term with
$E_r \ne 0$, no $E_r$ xiDot/xDot, no magnetic drifts and no $\Phi_1$, and the
operator must hold values (a traced operator, for example under `jax.grad` with
respect to the physics inputs, takes the full chains). Upwind stencils
($\pm103$, $\pm104$), `lasym` or sine-mode equilibria and the analytic
`epsilon_antisymm` field fail the test and keep the full chains. A right-hand
side with sector $+1$ content above $10^{-12}$ of its norm, or a traced one,
eliminates both sectors, the $+1$ chains with the border, so the solve and its
derivative with respect to the right-hand side stay exact for any vector. The
full-band factorization and the speed-coupled Fokker–Planck elimination do not
use the reduction.

Warm truncated solves of a two-species W7-X deck ($E_r = 0$, ramped
`Nxi_for_x`, $N_x = 5$) on a shared workstation, 10 logical CPUs at width 1 and
one RTX A4000 at the auto width, full-size against half-size chains:

| angles, $N_\xi$ | unknowns | CPU time | CPU peak RSS | GPU time | GPU device peak |
| --- | ---: | --- | --- | --- | --- |
| $15\times31$, 60 | 279,010 | 3.87 s → 1.21 s | 0.77 → 0.72 GB | 1.89 s → 0.91 s | 0.14 → 0.14 GB |
| $25\times51$, 100 | 1,275,010 | 68.5 s → 13.8 s | 1.08 → 0.89 GB | 27.7 s → 5.77 s | 0.55 → 0.25 GB |
| $35\times71$, 100 | 2,485,010 | 358 s → 64 s | 2.25 → 1.38 GB | | |

At $N_\xi = 8$, $N_x = 2$ and width 1 the A4000 runs $65\times131$ angles with
full-size chains (11.5 GB) and $75\times151$ only with half-size ones (8.8 GB);
the full-size coefficient set, built once before the projection, then limits
the next size.

`subsystem_batch` sets how many of the $N_\mathrm{species} N_x$ chains are
eliminated at once. Any width gives identical per-chain arithmetic;
`"auto"` picks width 1 on CPU and the widest width that fits the memory budget
on accelerators ({doc}`compilation_and_parallelism`).

### One refinement sweep

After the substitution the route performs one defect-correction sweep against
the original operator. A small residual does not by itself bound the forward
error, which is bounded by $\kappa u$; the sweep is what keeps the forward
error near machine precision as conditioning grows. Measured on analytic
one-species decks against a reference refined with a 50-digit residual (dense
operators, conditioning raised by lowering $\nu_n$):

```{list-table}
:header-rows: 1

* - $\mathrm{cond}(A)$
  - sweeps
  - relative residual
  - forward error
* - $3.3\times10^4$
  - 0
  - 6.9e-11
  - 1.7e-11
* - $3.3\times10^4$
  - 1 (default)
  - 7.7e-13
  - 5.4e-15
* - $3.3\times10^6$
  - 0
  - 3.7e-07
  - 1.4e-07
* - $3.3\times10^6$
  - 1 (default)
  - 7.6e-11
  - 2.5e-14
* - $3.3\times10^6$
  - 3
  - 5.2e-11
  - 1.4e-15
```

On a 16,230-unknown deck each sweep costs about 15 % of the solve (0.147 s with
none, 0.170 s with one, median of five warm solves), and the residual saturates
after the first. Ordinary float64 refinement already reaches the 50-digit
reference, so an extended-precision residual has nothing to recover on these
decks. The decks reach $\kappa = 3.3\times10^6$; production pitch-angle decks
have been measured near $\kappa = 3\times10^{12}$, where no dense reference
exists, so the forward error there is not measured.

A monoenergetic solve that is not differentiated gets a second sweep when the
first one misses the target, which happens at low collisionality. The result is
kept only if the same convergence test admits it. On refusal the structured
result retains the first solution and residual. In `auto` mode the existing
fallback proceeds as before. The second sweep was needed at `nuPrime` 1e-6 on
two grids with 80 pitch modes, where 1e-7 was refused, and at 1e-5 on a larger
one with 100, which was not tested below that.

### Error bounds from the solution

For the monoenergetic transport coefficient the same discrete operator gives a
two-sided bound computed from the solution alone: the variational
entropy-production functionals of `dkx.variational` bracket $D_{11}$ from above
and below ({doc}`../benchmarks/analytic_limits`).

## Recycled Krylov

On a GPU, the dense-band and reusable coarse guards check both the build
peak and the solve peak. The latter includes the retained factors, any
additional factor copy used inside substitution loops, and the GCROT workspace
for the initial restart and recycle dimensions. Both estimates are compared
with available JAX allocator memory on the selected device.

When the operator is not block tridiagonal in $L$ (full Fokker–Planck or
improved Sugama collisions, full-trajectory $E_r$ terms, magnetic drifts,
$\Phi_1$), the route runs matrix-free GCROT-recycled flexible GMRES on
`KineticOperator.apply`, right-preconditioned by an exact structured solve of a
SFINCS-simplified coarse operator (self-species, speed-diagonal collisions, no
$L\pm2$ terms). The recycle pair $(C, U)$ is returned in the result and can be
passed to the next solve of a neighbouring operator. Restart policy,
preconditioner choices and their measured behaviour are in
{doc}`krylov_and_preconditioners`.

### Stall escalation

Under `method="auto"`, a recycled Krylov solve that misses its tolerance is not
returned as an answer. It escalates at fixed physics, starting each rung from
the best finite iterate reached so far:

1. Other preconditioners of the same simplified operator: first
   `coarse_triangle` (retains the collision operator's upper speed triangle,
   Fortran `preconditioner_x = 2`) when there is a Fokker–Planck or Sugama
   operator, then `sparse_triangle` or `sparse`. Each rung
   runs the restart policy of the first attempt (short probe cycles, then the
   wide restart); an explicit `restart` stays fixed.
2. Four times the outer-cycle budget, at the wide restart of the memory-aware
   policy.
3. The sparse direct route, if the system has at most `max_dense_size`
   unknowns (default 8,192), MUMPS was selected with a memory budget, or the
   estimated SuperLU peak fits the memory available at the call. The estimate is
   1.25 x (2.04 + 8.59 $(n/66{,}004)^{1.28}$) GB, fitted to six runs of the HSX
   QHS full Fokker–Planck deck from 19,804 to 85,804 unknowns (3.6 to 14.4 GB,
   31 s to 39 min on 4 laptop threads; 66,004 unknowns, 3,008 assembly products,
   2.2 million nonzeros: 9.9 GB in 47 minutes on a loaded 8-core host). Beyond
   85,804 unknowns the exponent is an extrapolation.

The first attempt is `coupled` for Fokker–Planck and Sugama decks when its
factorization fits, with two exceptions: when the $E_r$ terms are active and
nonzero it is `coarse_triangle` (if the dense bands fit), and a deck with
magnetic drifts keeps `coarse`, whose warm solve is faster (W7-X drifts, 1.52M
unknowns: 6.7 s against 61 s on an A100) at the price of memory and, at mid
size on a GPU, compile time (193k unknowns: CPU peak 2.4 -> 4.1 GB, A4000 cold
41.5 -> 62 s). `coupled` factors the
operator without those terms. On an HSX QHS full Fokker–Planck deck with
66,004 unknowns (two species, one 8-core pinned run per point on a shared
host), `coupled` stalled at $|E_r| = 15$ and $20$ and `coarse_triangle` did not:

| $E_r$ | `coupled` | `coarse_triangle` |
|---:|---|---|
| 0 | 23 iterations, 7 s | 29 iterations, 16 s |
| 10 | 210 iterations, 33 s | 179 iterations, 22 s |
| -10 | 200 iterations, 32 s | 182 iterations, 23 s |
| -15 | stalled at 768 iterations (141 s) | 350 iterations, 65 s |
| -20 | stalled at 1,262 iterations (258 s) | 208 iterations, 52 s (restart 1000) |

That stall came from the wide restart window, which kept no stored `Z` basis while
the float32 `coupled` apply is a fixed map only to single precision; the window
stores `Z` for `coupled`. With that, the same deck at $E_r = 15$ and $20$ on 4 laptop
threads converges in 487 and 572 iterations (19 s and 23 s, one rung), where the
stalled solve and its escalation took 60 s and 67 s. The first-attempt policy above
is unchanged: `coarse_triangle` is still chosen when its bands fit.

If every rung fails, the solve raises with the attempts, the best residual, and
the reminder that non-convergence alone does not identify under-resolution, ill
conditioning or a preconditioner defect.

## Sparse direct referee

This route factors the whole operator. It answers decks the structured route
refuses, and because it shares no algorithm with the other two routes it is the
independent cross-check on them. It runs on `method="direct"` or as the last
escalation rung.

1. **Assembly from operator products** (`dkx.assembly`). The operator's
   couplings are known: per row, the angular stencil and $|L'-L| \le 2$ at one
   $(s, x)$, and every $(s', x')$ at one angular point. Columns that share no row
   are grouped, and one application of the matrix-free operator recovers a
   whole group (`solvax.compression`). The 66,004-unknown collaborator grid
   assembles from 5,508 products and the 633,604-unknown HSX-like gap deck
   from 4,800, against one product per column when sampled. The dense
   constraint border is probed separately. The result is checked against the
   operator on random vectors to `1e-10` before it is returned.
2. **Ruiz equilibration** (`solvax.equilibration`). Rows and columns are scaled
   before factorization, so pivots are not chosen from rows mixing streaming,
   collision and constraint scales. On the collaborator grid, PARDISO without the
   scaling perturbed nine pivots and returned a relative residual of `9.4e-2`;
   with it, `1.2e-10` after refinement.
3. **Factorization and one defect correction.** SuperLU is the default. The
   solution is corrected once against the original operator, and each
   right-hand-side column is accepted against its own norm,
   `max(atol, tol * ||b_j||)`. Inside the rounding floor
   `min(32 eps (||A|| ||x_j|| + ||b_j||), 1e-6 ||b_j||)`, an additional
   substitution estimates the state error. The run accepts and reports the
   result if the relative correction is at most `max(tol, 32 eps)`.
   The first sweep of the truncated route gets a defect correction whenever
   it misses the requested residual target.

The collaborator grid solves to a relative residual of `1.3e-14` in 846 s. Cost
grows as the 2.8 power of the unknowns in time and the 1.6 power in memory, so
the route reaches a few hundred thousand unknowns on a 62 GiB host.

**MUMPS backend.** `SolverOptions(method="direct", direct_backend="mumps", memory_budget_gb=...)`
selects MUMPS. It needs SOLVAX 0.25.0 or later and PyMUMPS (or, with the
`out_of_core` option, a SOLVAX release that has it and the `python-mumps` wheels;
under NumPy 2 set `SOLVAX_MUMPS_PYTHON` to the interpreter that has them); with
SOLVAX 0.24 it raises an `ImportError` naming what is missing. The budget is checked after
assembly and before factorization against measured process memory, the
assembled storage, the right-hand-side buffers and the host's available memory,
and again before stored factors serve a wider right-hand side. The admission
reserves seven full right-hand-side buffers; it is a conservative estimate, not
a hard RSS bound. A MUMPS request the budget refuses fails loudly and never
falls back to SuperLU.

MUMPS is far cheaper than SuperLU on this matrix (HSX QHS full Fokker–Planck deck,
$E_r$ terms on, equilibrated, one process on 8 pinned cores of a shared host):

| unknowns | MUMPS in core | MUMPS out of core | SuperLU |
|---:|---|---|---|
| 33,004 | 3.7 s, 0.90 GB | 4.5 s, 0.41 GB | 111 s, 5.7 GB |
| 46,204 | 7.4 s, 1.7 GB | 11.9 s, 0.73 GB | 375 s, 7.8 GB |
| 66,004 | 59 s, 3.8 GB | 66 s, 1.45 GB | 47 min, 9.9 GB |
| 85,804 | 139 s, 6.95 GB | 132 s, 2.8 GB | 39 min, 14.4 GB |

`SolverOptions(direct_out_of_core=True)` keeps the factors on disk (MUMPS
`ICNTL(22)`), in `$MUMPS_OOC_TMPDIR` (default `/tmp`); admission then uses MUMPS's
out-of-core estimate. The analysis phase alone (3 to 50 s, under 2 GB) predicts the
in-core peak to 5%, so it is the way to size a deck before factoring it: the
633,604-unknown gap deck needs an estimated 94 GB in core (86 GB with PORD ordering)
or 13 GB of memory plus about 77 GB of disk out of core, and 1.5e14 flops, about an
hour at the 8-core rate of the 85,804-unknown run. Block low-rank compression
(`ICNTL(35)`) did not shrink the factors at 66,004 unknowns (406 million entries
against 387 million) and is not exposed.

**Differentiation.** Eager `jax.grad` and `jax.jvp` factor the operator once while
tracing and run the host solves as callbacks inside `jax.lax.custom_linear_solve`;
a traced operator (jit, vmap, a loop) is refused, and the CPU platform must stay
enabled ({doc}`differentiation`). Without tracing it has an explicit
adjoint: `solve(..., factors=..., transpose=True)` solves $A^\mathsf{T}u = b$ from
the stored factors ({doc}`factor_reuse`).

## Precision

Every route solves in float64. `dkx.runtime.configure()` enables JAX x64 before
the first array exists, and `dkx.require_float64()` refuses to solve if a caller
disabled it. Some preconditioner factors are stored in float32, which changes
iteration counts and not the converged solution:

- The coarse preconditioner keeps its eliminated rows in float32 when its float64
  bands do not fit the memory budget but float32 ones do. This fallback is
  skipped when `retain_speed_triangle` is on. With `include_phi1` the kept rows
  of the banded route and the bordered `A^-1 B` matrix are float32. The elimination itself
  runs in float64.
- These coarse float32 factors are applied in float32 on every backend. Products use
  `Precision.HIGHEST`, so Ampere-class GPUs do not round float32 operands
  to TF32.
- The tail factors of `preconditioner="coupled"` are float32 on every backend (above).

A float32 option for the dense Schur LU was measured and is not offered: it was
not faster. See {doc}`krylov_and_preconditioners` and {doc}`../design_decisions`.

## Device placement

`solve(device="cpu")` places a solve on the host CPU on an accelerator host.
The default leaves placement alone: on a 36-core workstation with an RTX A4000
the GPU won every structured direct warm solve measured down to 6.5k unknowns
and every preconditioned recycled Krylov warm solve down to 2.8k unknowns. Small $\Phi_1$ Newton
workloads are better run whole-process on CPU with `JAX_PLATFORMS=cpu`.
