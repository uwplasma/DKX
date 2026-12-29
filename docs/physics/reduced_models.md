# Reduced models

Several modules reuse the same `KineticOperator`, geometry and normalization to give
cheaper or more specialized answers than a full multi-species solve. They are
namelist/Python tools; the native case executor does not call them.

| Module | Model | Inputs |
| --- | --- | --- |
| `dkx.monoenergetic` | $(\nu', E^*)$ database of monoenergetic coefficients and energy convolution | `RHSMode = 3` namelist |
| `dkx.variational` | Upper and lower bounds on monoenergetic $D_{11}$ | solved `RHSMode = 3` state |
| `dkx.shaing_callen` | Collisionless limit of the bootstrap coefficient | $\hat B(\theta,\zeta)$ and flux functions |
| `dkx.bounce_averaged` | Differentiable $1/\nu$ effective ripple | `FluxSurfaceGeometry` |
| `dkx.momentum_correction` | Sugama-Nishimura parallel-momentum correction of monoenergetic flows | monoenergetic database, species |
| `dkx.validity` | Regime and radial-locality flags | operator, geometry |
| `dkx.bootstrap` | Kinetic bootstrap current as an objective on a VMEX equilibrium | VMEX state or `wout` |

## Monoenergetic database

At fixed speed the pitch-angle-scattering equation with DKES trajectories depends only on
the normalized collisionality $\nu'$ and field $E^*$ ({doc}`normalizations`). The
monoenergetic formulation is that of Hirshman, Shaing, van Rij, Beasley & Crume, Phys.
Fluids 29, 2951 (1986). `monoenergetic_database` scans a $(\nu', E^*)$ grid with
`RHSMode = 3` solves and stores $D^*_{11}$, $D^*_{13}$, $D^*_{31}$, $D^*_{33}$ in the ICNTS
normalization (Beidler et al., Nucl. Fusion 51, 076001, 2011): $D_{11}$ against the
equivalent-tokamak plateau value, $D_{31}$ and $D_{13}$ against the banana-regime bootstrap
value, and $D^*_{33} \to 1$ in the collisional limit. `energy_convolution` integrates the
database over a Maxwellian to give the thermal transport matrix per species.
The lookup clamps a finite $\nu'$ outside the grid to its edge without a message, and NaN gives NaN. To check your
own nodes, call `dkx.monoenergetic.warn_if_nu_prime_outside(db, nu_prime)` before the compiled part: it returns
the fraction outside the grid, including NaN, and warns above 1 %. Then extend `nu_prime_grid` for finite nodes, and repair
nodes that are not finite.
`nu_prime_outside_fraction` is the same without the warning, for use inside `jax.jit`.
Unless the deck sets `thetaDerivativeScheme`/`zetaDerivativeScheme`, the
database uses spectral (Fourier) angular derivatives, the discretization MONKES
uses; it converges like MONKES (HSX to 3% at $19\times41\times64$ instead of
$25\times51\times96$ with finite differences; {doc}`../benchmarks/performance`).
Set the schemes in the deck to pair a database with a full-kinetic solve of the
same deck. `save_database` and `load_database` use a portable `.npz` with a schema tag. The CLI
equivalent is `dkx monoenergetic-database`.

Measured checks (`tests/test_monoenergetic_database.py`, module docstring):

| Check | Measured |
| --- | --- |
| Database point vs direct `run_transport_matrix` | $\le 10^{-15}$ relative |
| $\lvert 1 - D^*_{33}\rvert$ at $\nu' = 10$ | $3.0\times10^{-4}$ |
| Onsager $\lvert D^*_{13} + D^*_{31}\rvert/\lvert D^*_{31}\rvert$ at $\nu' = 1.2\times10^{-3}$ | $7.9\times10^{-4}$ |
| Convolution vs full `RHSMode = 2` $3\times3$ solve, database at exact nodes | $5.8\times10^{-14}$ max relative (asserted $< 10^{-10}$) |
| `jax.grad` of convolved $L_{11}$ w.r.t. a Boozer amplitude vs finite differences | $5.5\times10^{-10}$ relative |

The convolution is exact only for the model in the database: pitch-angle scattering, DKES
trajectories. It omits momentum conservation (see the correction below) and energy
scattering.

## Variational bounds on $D_{11}$

With pitch-angle scattering the monoenergetic operator splits as $M = V + P$, where the
collision part $P$ is symmetric positive semidefinite and the streaming, mirror and
$E\times B$ part $V$ is antisymmetric in the entropy inner product. Two quadratic
functionals then bound $D_{11}$ from below and above for any trial function and coincide
at the exact solution (Hirshman et al. 1986; van Rij & Hirshman, Phys. Fluids B 1, 563,
1989). Evaluated on the even and odd Legendre-parity parts of the discrete solution, they
bracket the computed $D_{11}$ at zero radial electric field.

`monoenergetic_d11_bounds(op, state, ...)` returns `lower`, `d11`, `upper` and
`gap = |upper - lower| / |d11|`; `d11_bounds_supported(op)` checks the preconditions
(`RHSMode = 3`, pitch-angle scattering, monoenergetic trajectories). The gap is a discrete
entropy-structure diagnostic from one run: a gap that shrinks on a refinement ladder is
evidence of improved resolution, not an enclosure of the continuum discretization error,
which needs an observable-specific resolution study. `tests/test_variational_bounds.py`
checks that the bounds bracket $D_{11}$, that the gap shrinks with resolution, and that it
is tight at high collisionality. The strict bound holds for purely parity-flipping
trajectories ($E^* = 0$); at finite $E^*$ the gap is a consistency diagnostic only.

## Shaing-Callen collisionless limit

As $\nu' \to 0$ the monoenergetic bootstrap coefficient (`transportMatrix[1][0]` in
`RHSMode = 3`) approaches a collisionality-independent value set by the geometry alone
(Shaing & Callen, Phys. Fluids 26, 3315, 1983). `shaing_callen_d31_limit` evaluates it in
the closed form of Albert, Beidler, Kapper, Kasilov & Kernbichler (arXiv:2407.21599,
2024), solving the geodesic-curvature magnetic differential equations spectrally on a
Fourier-upsampled grid. It returns `d31` and the geometric factor `lambda_bb`.

For an axisymmetric field the factor reduces to $\lambda_{bB} = (G/\iota)\,f_t$, with
$f_t$ the trapped-particle fraction (Boozer & Gardner, Phys. Fluids B 2, 2408, 1990),
exposed as `trapped_fraction`. `tests/test_shaing_callen.py` checks that closed form and
that a $\nu'$ scan of the full monoenergetic solve approaches the limit in the
axisymmetric case (and behaves qualitatively in a helical case).

The limit is a collisionless geometric reference, not a value every finite-collisionality
scan must reach. Albert et al. show that at zero radial electric field in the $1/\nu$
regime the offset from it can oscillate rather than vanish as collisionality decreases;
convergence needs additional conditions such as significant orbit precession, for example
from a finite radial electric field. The scan in {doc}`../benchmarks/analytic_limits` uses
$E^* = 0.003$, a finite radial electric field.

## Bounce-averaged $1/\nu$ transport

`bounce_averaged_transport(geometry, ...)` evaluates the effective ripple, the geometry
factor of $1/\nu$ transport (Nemov et al., Phys. Plasmas 6, 4622, 1999; Velasco et al.,
J. Comput. Phys. 418, 109512, 2020; Nucl. Fusion 61, 116013, 2021):

$$
\epsilon_{\mathrm{eff}}^{3/2} = \frac{\pi R_0^2}{8\sqrt2\,\langle|\nabla\psi|\rangle^2}\,\Gamma_c,
\qquad
\Gamma_c = \left\langle\Bigl(\int\frac{dl}{B}\Bigr)^{-1}
  \int_{B_{\min}}^{B_{\max}} d\rho\sum_{\text{wells}}\frac{H_j^2}{I_j}\right\rangle_{\text{field lines}},
$$

with the well integrals

$$
I_j = \int_{\text{well}}\sqrt{1 - \frac{B}{B_0\rho}}\,\frac{dl}{B},
\qquad
H_j = \rho^{-3/2}\int_{\text{well}}\sqrt{1 - \frac{B}{B_0\rho}}
      \left(\frac{4B_0\rho}{B} - 1\right)|\nabla\psi|\,\kappa_G\,\frac{dl}{B},
$$

and, in Boozer coordinates,
$|\nabla\psi|\kappa_G = -(G\,\partial_\theta B - I\,\partial_\zeta B)/(G + \iota I)$,
$R_0 = |G|/B_0$, so $B_0 R_0 = |G|$. The measure $dl/B = |G + \iota I|/B^2\,d\zeta$ makes the
result independent of the toroidal-angle convention: $(G, I) \to (-G, -I)$, as stored by
many `booz_xform` files, gives the same $\Gamma_c$. NEO normalizes with $B_0 = B_{\max}$ and
$R_0 = R_{00}$ instead; since $\epsilon_{\mathrm{eff}}^{3/2} \propto (B_0R_0)^2$, its value is DKX's
times $(B_{\max}R_{00}/|G|)^2$ (1.12 at $s = 0.2$ and 1.20 at $s = 0.5$ on W7-X EIM). Bounce points are found by smooth threshold crossings and a differentiable
Newton refinement on the spectral $|B|$, and each well integral uses a sine substitution
whose Jacobian cancels the square-root singularity (following arXiv:2412.01724), so
`jax.grad` flows through the whole pipeline. `effective_ripple` returns
$\epsilon_{\mathrm{eff}}$ alone.

For analytic schemes $\langle|\nabla\psi|\rangle$ uses the large-aspect-ratio circular
model; file geometries use the metric when available.

Each well uses 40 Gauss nodes by default: merged wells spanning several periods near
$B_{\max}$ need them. On one field line of 160 periods, $\Gamma_c$ with 40 nodes is within
1.2% of 96 nodes on W7-X EIM at $s = 0.2, 0.5, 0.7$ and on the Landreman–Paul QA field at
$s = 0.25, 0.52$; with 14 nodes it was 1%, 29%, 77%, 88% and 11% high, with 32 nodes 5% low
on QA at $s = 0.25$. Beyond 40 nodes the values scatter by about 2% with the pitch grid.
Pitch nodes are evaluated 16 at a time, so memory does not grow with `n_pitch`. A well
crossing the end of the field line is dropped rather than cut there. Against NEO_JAX's field-line integrator (`run_neo`, $128\times128$, 200 pitch
classes), in NEO's normalization and with the same flux-surface average
$\langle|\nabla\psi|\rangle$, eight field lines of 160 periods give $5.642\times10^{-4}$
against $5.638\times10^{-4}$ at $s = 0.20$ and $4.422\times10^{-4}$ against $4.475\times10^{-4}$
at $s = 0.50$ (W7-X EIM).

Checks in `tests/test_bounce_averaged.py`: $\Gamma_c < 10^{-12}$ for an axisymmetric field;
$\Gamma_c < 10^{-8}$ for a single-helicity (quasisymmetric) field; gradients match finite
differences to $10^{-5}$ relative; W7-X EIM at $s = 0.5$ within 6% of NEO_JAX on one coarse
field line, for either sign of $G$. Against the full drift-kinetic solve on scheme 1, the
ratio of $D^*_{11}\nu^*$ between a doubled-ripple and a base field approaches the
surrogate's $\Gamma_c$ ratio ($3.58 \pm 0.1$) from below as $\nu'$ drops: $3.10 \pm 0.25$ at
$\nu' = 10^{-3}$, within 17 % of the limit. The surrogate is the $\nu \to 0$ asymptote,
not a finite-$\nu$ prediction, and it has no $\sqrt\nu$ or $E_r$ physics.

## Parallel-momentum correction

The correction is a fast approximation. Against full linearized Fokker–Planck on the
same grid its species flows are a few percent off, and its bootstrap current 1 to 12 %
(6 % in a tokamak, 1 to 7 % on W7-X, 9 to 12 % in a quasi-helical field; table below)
where the ion and electron currents do not cancel; where they nearly cancel, the
relative error of the current is amplified (+56 % on a W7-X deck where the current is
0.05 of the ion current). Its ion heat flux is off by more. Use the full Fokker–Planck operator
(`collisionOperator = 0`) or the improved Sugama operator (`collisionOperator = 3`)
when accuracy matters.

Pitch-angle scattering (PAS) conserves particles but not parallel momentum, so its flows
and bootstrap current are biased. `dkx.momentum_correction` keeps the cheap structured PAS
solve and restores momentum by the moment method of Sugama & Nishimura (Phys. Plasmas 9,
4637, 2002), the method Maassberg, Beidler & Turkin (Phys. Plasmas 16, 072504, 2009) apply
to stellarators. With $K_{\mathrm{PAS}}$ and $K_{\mathrm{FP}}$ the kinetic operators of one
deck under PAS and under the full linearized Fokker–Planck operator, the model equation is

$$
K_{\mathrm{PAS}}\,f = S + D\,P f, \qquad D = K_{\mathrm{PAS}} - K_{\mathrm{FP}},
$$

the full operator on the Sonine part $Pf$ of the $\ell = 1$ distribution and PAS on the
rest. $Pf = \sum_k \alpha_{ak}(\theta,\zeta)\, x L_k^{(3/2)}(x^2) e^{-x^2}$ carries the
parallel particle flow ($k = 0$), heat flow ($k = 1$) and, by default, the next Sonine
moment ($k = 2$, Maassberg's $j_x = 2$); two terms are the 13-moment approximation.
$D$ applied to a unit Sonine flow holds the Hirshman–Sigmar friction coefficients
$l^{ab}_{ij}$ and the field-particle momentum restoration, evaluated from DKX's own
Rosenbluth-potential operator (`friction_drives`; velocity space only, so it is computed
once and cached). The coefficients $\alpha$ are matched on the $\nu_D$-weighted moments
$\sum_x w\,\nu_D x^3 L_k f$, which leaves the remainder $f - Pf$ without PAS momentum: the
model conserves total parallel momentum exactly, so fluxes in a symmetric field are
intrinsically ambipolar. The local flow is a surface part $A_{ak}B/\langle B^2\rangle$ plus
a Pfirsch–Schlüter part set by the gradients alone, which the corrected state shares with
the plain PAS solution $g_0$; so

$$
f = g_0 + p + \sum_{bk} A_{bk} h_{bk}, \qquad
(I - W)A = \langle B\alpha(g_0 + p)\rangle, \quad W_{ij} = \langle B\alpha_i(h_j)\rangle,
$$

with $h_{bk}$ the PAS responses to the unit drives $D\phi_{bk}B/\langle B^2\rangle$ (their
surface flows are the energy-convolved viscosity coefficients, the monoenergetic
convolution done on DKX's speed grid) and $p$ the response to the friction of $g_0$'s
Pfirsch–Schlüter flow. $\langle j\cdot B\rangle$, the flows and the radial fluxes are then
read off $f$ with the ordinary moment table, so the fluxes carry their back-substituted
correction. Cost: one PAS solve with $1 + NS$ right-hand sides ($N$ Sonine terms, $S$
species), one more single-column solve per pass of the Pfirsch–Schlüter split (two on
the p + e test deck below at $E_r = 0$, eight at $E^* = 0.27$; a substitution where the
full-band route keeps its factors) and an $NS \times NS$ dense solve. The solves keep
only the Legendre modes $\ell \le 2$ that every drive and moment lives on; everything is
traceable and differentiable (`momentum_corrected_solve`; in a VMEX objective,
`KineticBootstrapMismatch(..., collision_model="pas+momentum_correction")`).

The traced bootstrap row (Boozer angles) and the untraced `KineticBootstrapCurrent`
(VMEC angles, `geometryScheme = 5`) discretize the same equation in different
coordinates. At coarse grids each swings by tens of percent between neighbouring
grids, so a coarse traced current is good to roughly 20%. They agree within 3% from
about $17 \times 25 \times 40$ ($N_\theta$, $N_\zeta$, $N_\xi$) up: the ratio of the two is
1.018 and 0.995 at $21 \times 31 \times 48$ for the quasi-helical reactor scale, and 1.03
and 1.00 for the quasi-axisymmetric one. The Boozer resolution is not the cause of
that spread: on these two fields 6 to 20 moves the result by 0.05% at
$21 \times 31 \times 48$. It matters for a quasi-isodynamic field, whose current is a
small remainder: on one at $15 \times 45 \times 40$, going from `mboz = nboz = 6` to
10 changed $|\langle j \cdot B \rangle|$ by 13% at $s = 0.18$ and 4% at $s = 0.78$, and
16 agrees with 10 to 0.5%. The default is 10.

A finer Boozer cutoff does not repair a coarse equilibrium. The table is for one surface, $s = 0.183$, of one
quasi-isodynamic equilibrium, $\langle j \cdot B \rangle$ in kA T/m$^2$ at the ambipolar root:

| VMEX equilibrium | `mboz = nboz = 6` | `mboz = nboz = 10` |
|---|---|---|
| `mpol = ntor = 5`, `ns = 31`, `ftol = 1e-10` | $-3.47$ | $-3.68$ |
| `mpol = ntor = 9`, `ns = 31`, `ftol = 1e-10` | not run | $+1.21$ |
| `mpol = ntor = 9`, `ns = 91`, `ftol = 1e-16` | $-10.99$ | $-12.54$ |

Increasing the Fourier and angular resolution while retaining `ns = 31` and `ftol = 1e-10` gave a sign opposite
to VMEX and the finer DKX calculation here. Refine the equilibrium including radial resolution and force
tolerance, then check the current against further equilibrium and Boozer refinement separately. The effects of
`ns` and `ftol` were not separated, and the finest equilibrium of the table is not shown to be converged.

The transform keeps $m <$ `mboz` and $|n| \le$ `nboz` ($n$ per field period), and the
angle grid then drops what it cannot hold ($m > \lfloor N_\theta / 2 \rfloor$,
$|n| > \lfloor N_\zeta / 2 \rfloor$; nothing is dropped when $N_\zeta = 1$). A harmonic
above the reach of 6 therefore enters only with $N_\theta \ge 12$ or $N_\zeta \ge 14$
(13 or 15 for odd sizes). Smaller grids keep the same harmonics, but their values can
still change, because the transform's own quadrature grows with `mboz`: on the
quasi-isodynamic field measured here $\langle j \cdot B \rangle$ agreed to six decimals
at $9 \times 9$ and $11 \times 11$, other fields can differ.

Measured against full Fokker–Planck on the same grid (`tests/test_momentum_correction.py`
and the validation in the pull request that introduced it):

| Deck | PAS / FP − 1 | corrected / FP − 1 |
| --- | --- | --- |
| p + e tokamak, test deck (3 Sonine) | +8.4 % | −5.6 % |
| H + C$^{6+}$ tokamak, test deck (1–5 Sonine) | −84 % | −2.4 to −3.1 % |
| p + e tokamak, $\epsilon_t = 0.05$, Maassberg gradients, $15\times1\times48\times10$; $\nu_n = 8.3\times10^{-5}, 10^{-4}, 10^{-3}, 10^{-2}$ (×8.33) | +55, +45, +64, +146 % | −9.1, −7.2, −5.3, +2.6 % |
| W7-X standard (geometryScheme 4), same plasma, $15\times25\times48\times8$; $\nu_n = 8.3\times10^{-5}, 10^{-4}, 10^{-3}$ (×8.33) | +9.2, +39, +264 % | −9.4, −2.7, +18 % |
| precise QA, $\beta = 2.5\,\%$ (VMEC), $21\times31\times32\times5$, $s = 0.75$ | +28 % | −7.0 % |
| circular tokamak of the Redl test, $25\times1\times64\times7$; $\nu_{e*} = 0.009$ to $0.8$ (seven densities) | +13 to +24 % | −6.0 to −6.3 % |
| W7-X standard (geometryScheme 4), $dn/dr = -0.5$, $dT/dr = -2$, $15\times25\times64\times6$; $\nu_n = 2.6\times10^{-4}, 8.3\times10^{-4}, 2.6\times10^{-3}$ | +35, +41, +68 % | −6.5, −3.9, −1.3 % |
| precise QH (Landreman & Paul 2022), $s = 0.5$, $25\times25\times48\times5$; density ×1, ×3, ×10 | +43, +42, +39 % | −12, −11, −9.0 % |
| W7-X example deck `geometryScheme4_2species_withEr_fullTrajectories` ($13\times19\times48\times5$, $\nu_n = 8.3\times10^{-3}$), $E_r = -2$ ($E^*_i = 0.041$); same deck with DKES trajectories; $E_r = 0$ | +522, +530, +314 % | +56, +58, +20 % |

The last row is the limit of the method, not a defect of one deck. There
$\langle j\cdot B\rangle$ is a near-cancellation of the ion and electron currents: 0.05 of
the ion current at $E_r = -2$ and 0.20 at $E_r = 0$. The corrected species flows are off
by the usual few percent (ions +5.6 %, electrons +2.9 % at $E_r = -2$), which the
cancellation turns into +56 %; the absolute error is 2.8 % of the ion current. It is not
the $E_r$ trajectory terms (DKES trajectories give +58 %, $E^*$ is 0.04) nor the
reference: the FP solve has a true residual of $6\times10^{-11}$, moves by 1.3 % at
$17\times25\times64\times6$, and the improved Sugama operator is within 1.7 % of it.
Compare the species currents when $\langle j\cdot B\rangle$ is small. A near
cancellation amplifies the relative error of the net current.

In the tokamak, W7-X and QH rows above the error is carried by the ion flow (corrected/FP − 1 of −7 to −8 %
in the tokamak, −5 to −10 % on W7-X, −13 to −20 % on QH); the electron flow is within 3 %
in the tokamak and on W7-X away from its sign change, and 3 to 12 % off on QH. The electrons scatter mostly off ions, a Lorentz
(pitch-angle) process, so PAS on the non-Sonine remainder is close to exact for them; the
ions scatter off ions with energy exchange that PAS drops. The same deficit shows in the
single-species tokamak transport matrix, where the ion heat conductivity is 14 % low with
2 to 4 Sonine terms (`tests/test_momentum_correction.py`). The correction is therefore a fast
approximation, 1 to 12 % from full Fokker–Planck on the bootstrap current in these rows. When
that is not accurate enough, solve with full Fokker–Planck (`collisionOperator = 0`) or with the
improved Sugama operator (`collisionOperator = 3`), which keeps the full test-particle part.

The W7-X row at $\nu_n = 8.3\times10^{-3}$ sits next to the sign change of the current, so
its relative error is of a small number. On the QA equilibrium the same grid puts full
Fokker–Planck at 0.915 of Redl at $s = 0.75$. The other two surfaces are not resolved on it
and are left out: at $s = 0.5$ Fokker–Planck is 2.1 times Redl, and at $s = 0.25$ the error of the corrected route
changes sign on the next finer grid. The high- and low-mirror W7-X
configurations of Maassberg et al. are not among DKX's decks, so their 88/104 kA and
19.5/28.4 kA totals were not reproduced. The published admission is 5 % in the banana
and plateau regimes; the tokamak and QA banana rows miss it by a few percent, so full
Fokker–Planck stays the default for bootstrap rows. Nor is the corrected route cheaper on
these grids: on four shared host cores it took 47–101 s per surface on the QA deck and
46–53 s on the W7-X deck, against 22–37 s for the Fokker–Planck Krylov solve, because
the structured elimination of $1 + NS$ columns over dense $(\theta,\zeta)$ blocks dominates.

Fluxes: on the p + e test deck $\sum_a Z_a\Gamma_a/\Gamma_i$ is 0.96 for PAS and
$1.5\times10^{-3}$ corrected, at the deck's discretization level ($3\times10^{-3}$ for FP);
the corrected ion flux is within 2.9 % of FP's. The split of the local Sonine flow into a
surface part and a Pfirsch–Schlüter part taken from $g_0$ is exact only without $E_r$
(the projection $\alpha$ is $\nu_D$-weighted, not a flow); the solve repeats the step on
the part of $\alpha$ the drive missed, one PAS solve per pass, until the model
equation holds; passes stop once the split's error falls below $10^{-6}$ of the first,
also under `jit` and `grad` (a scan that skips the solve of converged passes). Under
`vmap` the skip becomes a select, so every pass up to `iterations` is paid. With a single split the same deck at $E^* = 0.27$ gives
$\sum_a Z_a\Gamma_a/\Gamma_i = 0.59$ and an ion flux 130 % above FP; iterated (seven
more passes) it gives $-5.5\times10^{-4}$ and $-2.0$ %. Limits: the radial electric field enters
only through the PAS operator, so $E^* \ll 1$ is assumed (Maassberg et al.): the
result carries $E^*$ per species (`e_star`, the normalization of Landreman et al., Phys.
Plasmas 21, 042503, 2014) and sets `strong_field` above 1/3, or above 0.05 with a single
split (`iterations=0`), which is measurably off from $E^* \approx 0.09$; PAS on the
$\ell \ne 1$ part leaves a few-percent residual in the tokamak banana regime that more
Sonine terms do not remove; and Mollén et al. (Phys. Plasmas 22, 112508, 2015) report a
low-collisionality inter-species coefficient at $E_r = 0$ that no moment correction
reproduces. The result sets `cancelling_current` when the net current magnitude is below
one quarter of the largest species current. In that regime, small errors in individual
flows can produce a much larger relative error in the net current.

## Local validity flags

`dkx.validity.local_validity_report` turns the orderings behind a local, monoenergetic
result into pass/marginal/fail flags:

- Radial locality: $\delta_{\mathrm{FOW}} = w_b/L$ with orbit width
  $w_b = \hat\rho/(|\iota|\sqrt{\epsilon_t})$ and $L$ the shortest profile gradient
  length (Hinton & Hazeltine, Rev. Mod. Phys. 48, 239, 1976). Pass below 0.1, marginal
  below 0.3, fail above.
- Collisionality regime (Pfirsch-Schlüter, plateau, banana or $1/\nu$, $\sqrt\nu$,
  superbanana-plateau) from $\nu^*$, the ratio $k_{E\times B} = \omega_E/\nu_{\mathrm{eff}}$
  ($\sqrt\nu$ onset at 1, marginal from 0.3) and $k_{\mathrm{res}} = \omega_E/\omega_d$
  (superbanana-plateau resonance within a factor 3 of 1) (Shaing, Phys. Fluids 27, 1567,
  1984; Ho & Kulsrud, Phys. Fluids 30, 442, 1987).

Thresholds are the defaults of `RegimeThresholds`; the collisionality boundaries are the
standard orderings and the others are deliberate order-one bands.

## Kinetic bootstrap current for equilibrium optimization

`dkx.bootstrap` exposes the drift-kinetic $\langle j_\parallel B\rangle$ as an objective
term for `vmex.optimize`, the kinetic counterpart of the Redl analytic formula (Redl et al.,
Phys. Plasmas 28, 022502, 2021). `KineticBootstrapMismatch` is traced through the
equilibrium and differentiated with the VMEX implicit Jacobian;
`KineticBootstrapCurrent` evaluates a written `wout`, optionally at the ambipolar root.
The default grid of `KineticBootstrapCurrent` is $N_\theta = 21$, $N_\zeta = 31$, $N_\xi = 48$, $N_x = 5$
(`DEFAULT_RESOLUTION`) with Fourier derivatives in both angles. See {doc}`../tutorials/08_phi1_bootstrap_gradients`.

Fokker–Planck current against spectral angles on $29 \times 47 \times 64 \times 7$ at $E_r = 0$ and low
collisionality, with time and peak memory of one solve on four CPU threads:

| grid | precise QA, $s = 0.5$ | precise QA, $s = 0.75$ | precise QH, $s = 0.5$ | time | memory |
|---|---|---|---|---|---|
| default | +0.9 % | +0.1 % | +2.1 % | 39 to 44 s | 4.6 GiB |
| finite differences, $21 \times 31 \times 32 \times 5$ | +55.6 % | −2.0 % | −10.3 % | 27 to 35 s | 3.2 GiB |

At $E_r \ne 0$, the solver builds the `coarse_triangle` preconditioner instead of `coupled`, so peak memory is
higher for both grids. On the QH surface at $s = 0.5$ on four CPU threads (macOS), single prescribed fields and
an ambipolar search over seven fields plus four refinement solves give:

| case on QH, $s = 0.5$ | default ($21 \times 31 \times 48 \times 5$, spectral) | finite differences ($21 \times 31 \times 32 \times 5$) |
|---|---|---|
| $E_r = -1, -8, -60$ kV/m | 11 to 17 s, 7.6 to 8.8 GiB | 8 to 12 s, 7.1 GiB (current 11 to 13 % smaller in magnitude) |
| `ambipolar=True` (7 fields + 4 refinements) | 104 s, 9.5 GiB | 74 s, 8.7 GiB (current 12 % smaller in magnitude) |

The seven-field scan used a custom bracket (the default has eight fields). After four refinements the sign-change
intervals were 0.044 kV/m with finite differences and 0.18 kV/m with the default grid, so both ambipolar runs warned
that the root had not converged.
Allow about 10 GiB of memory for `KineticBootstrapCurrent` at $E_r \ne 0$ or with `ambipolar=True`. An 8 GB
memory cap stops or slows these solves.

QA is the $\beta = 2.5\,\%$ equilibrium with $n_0 = 2\times10^{20}\,\mathrm{m^{-3}}$ and $T_0 = 11.25$ keV, QH the
reactor-scale one with $3.5\times10^{19}\,\mathrm{m^{-3}}$ and 9.45 keV. The profiles are $n \propto 1 - s^5$ and
$T \propto 1 - s$. On the QH surface, a separate pitch check on $21 \times 31 \times \{64, 96\} \times 5$ with
spectral angles differs by 2.5 %, above a 2 % convergence target. On the QA surface at $s = 0.5$ and $N_\xi = 32$,
$N_\theta = 21$ and 29 give different ambipolar $E_r$.

For another plasma, refine one direction at a time and compare, $N_\theta$ first, then $N_\xi$. The grid of
DKX 3.1.0 is still available:

```python
from dkx.bootstrap import DEFAULT_RESOLUTION, KineticBootstrapCurrent

KineticBootstrapCurrent(profiles, spectral_angles=False, resolution={**DEFAULT_RESOLUTION, "n_xi": 32})
```

Finite differences need more poloidal points. At $s = 0.5$ on QA, going from $N_\theta = 21$ to 25 changes the
current by −39 %. The objective warns when its grid is below the one of the automatic-resolution rule
({doc}`../user_guide/convergence`), which estimates $N_\xi$ from the collisionality.

`KineticBootstrapMismatch` also uses spectral angles, on $11 \times 11 \times 48 \times 4$ (and on
$9 \times 9 \times 32 \times 7$ with `ambipolar=True`). With `spectral_angles=False` it uses finite differences on
the same grid. Pitch-angle-scattering current against spectral angles on $19 \times 19 \times 64 \times 4$ with
`mboz = nboz = 18` (`10` on the default), lowest and highest over the surfaces:

| angles | QA, $E_r = 0$ | QA, $-5$ kV/m | QH, $E_r = 0$ | QH, $-5$ kV/m |
|---|---|---|---|---|
| spectral, default | 0.0 to +0.5 % | −0.3 to +0.1 % | +6.7 to +7.4 % | +9.7 to +10.2 % |
| finite differences | −0.8 to +4.7 % | +5.8 to +18.7 % | +81 to +98 % | +66 to +67 % |

On a QI field at $E_r = 0$, the current $\langle j_\parallel B\rangle$ on the default grid is 6 and 12 % smaller
than on $19 \times 19 \times 64 \times 4$ (`mboz = nboz = 18`) at the two surfaces.

The default grid of `KineticBootstrapMismatch(ambipolar=True)`, 9 x 9 angles and $N_\xi = 32$, can give a
wrong current. `term.check_grid(state, rt)` solves on this grid and on two finer ones at the same prescribed
$E_r$, with 4 and with 8 more points in each angle and as many more `mboz` and `nboz`, and at least 64 Legendre
modes. This probes the sensitivity to the angle grid and the Boozer orders together and is no proof of
convergence: from $9 \times 9$ the finest of the three grids still drops $|n| = 9$. It warns where one of the
two steps changes the current by more than 10 %, and raises if a root or a solve failed. The table replays
stored solves from the 9 x 9 x 32 grid, pitch-angle scattering, $N_x = 6$:

| field | surfaces | more than 10 % off | warned | largest error without a warning |
|---|---|---|---|---|
| quasi-isodynamic, two choices of $E_r$ | 8 | 8 (15 % to a wrong sign) | 8 | |
| quasi-helical | 4 | 2 (12 % and 16 %) | the same 2 | 6 % |
| quasi-axisymmetric, two equilibria | 6 | 1 (14 %, from $N_\xi$) | the same 1 | 6 % |

The third grid was 17 x 17 x 64, but 17 x 21 x 64 in one quasi-isodynamic and one quasi-axisymmetric case.
One quasi-isodynamic surface was caught only by the 17 x 21 grid. The references are finer grids, 21 x 21 x 64 or better.
No warning does not mean converged: the check covers neither $N_x$ nor the ambipolar root, and all three
grids can be too coarse. Repeat it on the finer grid until the current stops changing. Where the current is
close to zero the warning can stay; compare the returned values. On a CPU the check costs about 100 times one
solve at fixed $E_r$ on the default grid, so call it once, on the final design.
