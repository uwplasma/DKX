# Validation matrix

A validation entry is one self-contained piece of evidence: a physics claim or
benchmark figure together with its literature anchor, the script that generates
it, the artifact it produces, the tests that protect it, and the criteria it
must meet. This page describes how entries are recorded and gated, and lists
every entry with its claim status.

## The machine-readable manifest

The manifest is `tools/publication_figures/validation_manifest.json`, one record
per entry. Each record carries:

| Field | Meaning |
| --- | --- |
| `id`, `kind`, `status` | identity and category of the entry |
| `literature` | the published result the entry reproduces or compares against |
| `scripts` | the commands that regenerate its artifacts |
| `artifacts` | the checked-in JSON and figures |
| `source_code` | the implementation files that define it |
| `tests` | the tests that protect it |
| `acceptance_gates` | the concrete criteria required before it can support a claim |
| `release_gate` | claim status, evidence, release decision and promotion gate |

`tests/test_validation_manifest_schema.py` enforces the schema. Every listed
source file, test, script and artifact must exist, including for deferred
entries, so that a closed entry keeps its anchors and criteria and can be
reopened. Sealed evidence under `validation/` is re-audited by the `audit_*.py`
scripts in `tools/paper_benchmarks/`; `python -m tools.release.registry` runs all
of them.

## Sealed records added with 2.12.0

| Record | What it shows | Status |
| --- | --- | --- |
| `validation/beidler2011_w7x_monoenergetic.csv` | W7-X standard configuration against digitized Beidler et al. (2011) curves | merged |
| HSX-like gap deck, `validation/hsx_gap_deck_v1.json` | 633,604 unknowns converge on the default route to a residual of 9.0e-9 in 611 iterations, 1,658 s, 26.8 GiB; the SFINCS routes fail; out of core through MUMPS it reaches 4.8e-11 in 4,774 s with 4.1 GiB resident and agrees with the Krylov solution to 7e-6 | merged |
| IPP DKES on `hydra_Np04`, `validation/dkes_hydra_np04_v1.json` | agreement statistics only; the DKES data are not redistributed | merged |
| W7-X ambipolar profile | three-rung gate passed on the checkpointed route (theta, zeta, pitch: 1.80% largest change; speed 8 to 10: 0.32%) | `release_ready` |
| HSX QHS ambipolar profile, `validation/hsx_ambipolar_rung_gate_v1.json` | one ion root per surface on five surfaces; every root and selected flux within 2% relative between $(25, 61, 160, 12)$ and $(29, 67, 192, 12)$ (largest 0.68%) | open |

## Release claim gate metadata

Every record has a `release_gate` block, checked by
`python -m tools.release.release check-gates` and
`tests/test_release_gate_metadata.py`. The only allowed `claim_status` is:

`release_ready`
: checked-in artifacts support the documented release-scope claim, and the
  listed tests are the fast check for that claim.

No record may set `blocks_current_release=true` unless the release process is
meant to stop on it. An entry that is not ready is absent: `release_ready` is the
only claim status the gate accepts, so scaffolds, run plans and proxy figures
stay out of the manifest.

## Entries

| Entry | Claim status | What it shows | Where |
| --- | --- | --- | --- |
| `sfincs2014_fig1_lhd_collisionality` | `release_ready` | LHD transport matrix against collisionality, FP and PAS | {doc}`analytic_limits` |
| `sfincs2014_fig2_w7x_collisionality` | `release_ready` | W7-X transport matrix against collisionality, FP and PAS | {doc}`analytic_limits` |
| `sfincs2014_fig3_high_collisionality_limit` | `release_ready` | Simakov–Helander high-collisionality limit, LHD and W7-X to $\nu' = 100$ | {doc}`analytic_limits` |
| `sfincs2014_er_sweep_tokamak_reference` | `release_ready` | DKES, partial and full trajectory models against $E_r$, tokamak | {doc}`cross_code` |
| `sfincs2014_er_sweep_stellarator_reference` | `release_ready` | the same sweep on a stellarator, full input resolution | {doc}`cross_code` |
| `publication_validation_dashboard` | `release_ready` | dashboard of the collisionality scans and trajectory sweeps | {doc}`cross_code` |
| `fortran_v3_cpu_gpu_suite_benchmark_summary` | `release_ready` | 39-case CPU/GPU parity audit and runtime/memory benchmark | {doc}`sfincs`, {doc}`performance` |
| `sfincs_full_kinetic_tokamak_profile` | `release_ready` | full-FP tokamak profile, DKX against SFINCS, 2.69e-10 | {doc}`sfincs` |
| `sfincs_full_kinetic_finite_er_tokamak` | `release_ready` | the same at normalized $E_r = -30$, 1.88e-9 | {doc}`sfincs` |
| `sfincs_full_kinetic_stellarator_profile` | `release_ready` | full-FP W7-X surface, 1.37e-8 | {doc}`sfincs` |
| `monkes_monoenergetic_overlap` | `release_ready` | DSHAPE, NCSX, W7-X EIM against YANCC and MONKES, within 6%; W7-X EIM against MONKES within 1e-4 | {doc}`cross_code` |
| `native_w7x_physical_flux_sfincs` | `release_ready` | native-path W7-X fluxes in physical units against SFINCS | {doc}`cross_code` |
| `w7x_fixed_field_resolution_referee` | `release_ready` | fixed-field W7-X resolution referee | this page |
| `w7x_ambipolar_profile_rung_gate` | `release_ready` | five-surface W7-X ambipolar profile, two-rung gate | this page |
| `adjoint_sensitivity_gradient_checks` | `release_ready` | autodiff and implicit gradients against central differences | {doc}`../numerics/differentiation` |

The counts per status are printed by `python -m tools.release.release check-gates`.

## Production-resolution SFINCS gap cells

`validation/cross_code_gaps_v1.json` (registry `cross_code_gaps`, audit
`tools/paper_benchmarks/audit_cross_code_gaps.py`). Two species, full linearized
FP, 15x45x80x6, pinned SFINCS v3 on 1 rank with MUMPS. Largest DKX/SFINCS
difference, scaled by the largest component:

| Cell | Fluxes | Flows | Gate |
| --- | --- | --- | --- |
| W7-X ambipolar $E_r$, rN 0.3/0.5/0.7 | root shift 1.1e-4 / 2.4e-7 / 1.0e-6 | n/a | 2e-4 |
| Precise QA / QH (Landreman–Paul 2022) | 2.6e-4 / 5.6e-5 | 1.8e-3 / 1.6e-3 | 5e-4 / 2.5e-3 |
| W7-X Boozer `.bc` (geometryScheme 11) | 2.2e-7 | 1.4e-3 | 5e-4 / 2.5e-3 |
| $E_r$ sweep DKES/partial/full, $E_r$ = −5, 0, +5 | ≤ 1.3e-6 | ≤ 1.6e-3 | 5e-4 / 2.5e-3 |
| RHSMode 2 / RHSMode 3 transport matrix | 8.0e-10 / 2.3e-10 | n/a | 1e-9 |
| W7-X `.bc` $\Phi_1$ in the kinetic equation, $E_r = -2$, H, e, C$^{6+}$, four grids up to 9x35x32x4 | ≤ 1.2e-7 | ≤ 1.8e-5 | 5e-4 / 2.5e-3 |
| Improved Sugama vs SFINCS FP (diagnostic) | 4.4e-3 | 3.5e-2 | none |

SFINCS has no Sugama operator, so that row compares models, not codes. The external
reference for the model is the Spitzer–Harm conductivity (`tests/test_physics_limits.py`):
the improved Sugama operator with its $L=1$ heat-flow correction (Sugama et al. 2019, Eqs. 40-43; five Laguerre flow
moments) gives $\gamma_E$ 0.5819, 0.6858, 0.7853, 0.9234 against the tabulated 0.5816, 0.6833, 0.7849, 0.9225 for
$Z$ = 1, 2, 4, 16 (within 0.4% at eight speed nodes), as the full FP operator does. Without that correction the model was 11.1% to 3.1% low
(0.517, 0.617, 0.724, 0.894). What remains of the flow gap to Fokker-Planck on W7-X is the missing $L \ge 2$ field-particle
response, which the published operator does not have ({doc}`../physics/collisions`). Before the momentum-restoring
shape was built per species pair, electron-ion Lorentz scattering entered the
electron-electron response and the deficit was 22.6% to 5.4%. The $\Phi_1$ cells
peak at 5 to 11 GB in DKX against about 1 GB in SFINCS (recorded with the earlier
preconditioner), and 13x45x48x5 exceeded 14 GB in DKX (SFINCS: 5.9 GB), so
the $\Phi_1$ ladder stops at 9x35x32x4; the $\Phi_1$ rms moves 4% across it.
SFINCS RHSMode 3 on W7-X returns NaN at 11x21x30 and flips the sign of $L_{12}$
at Nzeta 85 with KSP converged; DKX moves by 2e-3 across the same grids. The
W7-X EIM ladders ($s$ = 0.2, $\nu/v$ = 0.016 m$^{-1}$, same $|B|$ to 1e-15) first read
$D_{11}^*$ = 0.2656, 0.2947 and 0.3024 for DKX, YANCC and MONKES. That was a radial
normalization: the deck's `psiAHat` was $B_0 a^2/2$ (0.3195) where the equilibrium's
toroidal flux is 0.3032, so DKX divided by $d\psi/dr$ = 0.557 T m while MONKES (0.522) and
YANCC (0.529) use their own. $D_{11}$ scales as $1/(d\psi/dr)^2$, which is the whole gap
(0.878 and 0.975). With the flux corrected and the codes mapped to one convention they give
0.27985, 0.27965 and 0.27983 (spread 7e-4), and $D_{31}^*$ agrees to 5e-4. NTX on the same
surface matches DKX's $D_{11}$ per unit $\psi^2$ to 4e-4 (`tests/test_physics_limits.py`).
On an axisymmetric DSHAPE wout DKX and YANCC agree to 0.09%. The W7-X sealed case in
`independent_cross_code` compares against MONKES `add6c3f` at the same $27 \times 55 \times 140$
grid and agrees to 8.7e-5 under a 0.1% gate; MONKES before `a430aec` read $\iota$, $B_\theta$
and $B_\zeta$ off the wrong radial grid of the Boozer file and sits 1.8% low in $D_{11}^*$. `RHSMode = 4/5` runs in SFINCS, but its
adjoint output differs from its own finite-difference check by 0.05% to 66% on W7-X at
9x25x24x4, so there is no Fortran oracle; DKX has no `RHSMode` 4/5 solver.

## Figures of the scaffold, proxy and deferred entries

These artifacts are what the non-release-ready entries point at. They are kept so
the release gate can check that each recorded artifact exists; none of them is a
release claim.

```{figure} ../_static/figures/paper/dkx_autodiff_sensitivity_map.png
:alt: Sensitivity map of transport outputs to input parameters from implicit differentiation.
:width: 80%

`adjoint_sensitivity_gradient_checks` (`release_ready`): implicit-differentiation
sensitivities through a pinned full-system solve, which agree with centered
finite differences below the recorded `1e-4` relative-error gate
(`tools/publication_figures/generate_autodiff_sensitivity_validation.py`).
```

```{figure} ../_static/figures/paper/dkx_fig1_lhd_collisionality_reaudit_fast.png
:alt: LHD transport matrix against collisionality on the fast grid, Fokker-Planck and pitch-angle scattering.
:width: 80%

LHD normalized transport matrix $L_{ij}$ against $\nu'$ on the fast four-point
grid, Fokker–Planck and pitch-angle scattering, for branch-level regression
checks. The full scan in {doc}`analytic_limits` is the release claim
(`tools/publication_figures/generate_sfincs_paper_figs.py --case lhd --fast`).
```

```{figure} ../_static/figures/paper/dkx_fig2_w7x_collisionality_reaudit_fast.png
:alt: W7-X transport matrix against collisionality on the fast grid, Fokker-Planck and pitch-angle scattering.
:width: 80%

The same fast scan on W7-X
(`tools/publication_figures/generate_sfincs_paper_figs.py --case w7x --fast`).
```

```{figure} ../_static/figures/paper/dkx_er_trajectory_sweep_stellarator_fast_reference.png
:alt: Stellarator E_r sweep across DKES, partial and full trajectory models on the fast grid.
:width: 80%

Stellarator fluxes, flow and bootstrap current for the three trajectory models
on the fast grid at $E_r = -8.59, 0, 8.59$ kV/m. On this grid the three models
nearly coincide. The full-resolution sweep in {doc}`cross_code` is the
release claim (`tools/publication_figures/generate_er_trajectory_sweep.py --fast`).
```

## The suite benchmark entry

```{figure} ../_static/figures/paper/dkx_fortran_suite_benchmark_summary.png
:alt: Runtime and active-memory bars for SFINCS Fortran v3 and DKX CPU and GPU across the example suite.
:width: 92%

The `fortran_v3_cpu_gpu_suite_benchmark_summary` entry: runtime and active
memory for SFINCS v3 and DKX CPU and GPU, cold and warm, over the rows inside
the reference-runtime-window (Fortran runtime at least 10 s).
```

Its acceptance tests require all 39 audited cases to stay `parity_ok` on both
backends, with zero strict mismatches and no `jax_error` or `max_attempts`
failures. The summary JSON recomputes runtime, memory, ratios, top offenders and
the excluded short-reference rows from the checked-in reports; excluded rows
remain parity checks until they are rerun at a production-comparison
resolution. Numbers are on {doc}`sfincs` and {doc}`performance`.

## The ambipolar profile entries

A five-surface W7-X standard-configuration profile (hydrogen and electrons,
PAS collisions, DKES drifts, all-root search, radial branch continuation) is
driven from a checked TOML case and sealed in
`validation/native_ambipolar_profile_v1.json`
(`python tools/paper_benchmarks/audit_native_ambipolar_profile.py`). It keeps
root counts `[1, 1, 3, 1, 1]`, seven branch events and all 222 solver
attempts; every final bracket is 0.0048828125 kV/m wide.

The companion resolution ladder
([archived measurements](https://github.com/uwplasma/DKX/blob/a651015a9379cd1d82a1b38f4b947e1d0bf24191/validation/ambipolar_phase_space_ladder_v1.json)) refines
$(N_\theta, N_\zeta, N_\xi, N_x)$ through $(13, 31, 32, 5)$, $(15, 37, 36, 6)$
and $(17, 37, 40, 6)$. Root counts and classifications stay the same, but the
reference-to-fine movement fails its criteria:

| Quantity | Movement | Threshold | Result |
| --- | ---: | ---: | --- |
| ambipolar root | 1.6259765625 kV/m | 0.005 kV/m | fail |
| selected particle flux | 4.08% | 2% | fail |
| selected heat flux | 7.81% | 2% | fail |
| maximum accepted true residual | 3.92e-13 | 1e-12 | pass |

The recorded outcome is `refinement_exhausted`. The follow-on entries separate
the axes and find pitch-angle resolution to be the dominant unconverged
direction. This negative result is the reason every example and tutorial asks for a convergence check before a
number is quoted ({doc}`../user_guide/convergence`).

### Full-Fokker-Planck ambipolar root against SFINCS

`validation/w7x_fp_ambipolar_sfincs_v1.json`
(`python tools/paper_benchmarks/audit_w7x_fp_ambipolar_sfincs.py`) seals one
W7-X standard-configuration surface ($\psi_N = 0.36$) with hydrogen and
electrons, the full linearized Fokker-Planck operator and full trajectories. DKX
and SFINCS v3 read the same deck on the same $(13, 31, 24, 6)$ grid and each
runs its own Brent search in $[-6, 0]$ kV/m. The roots are $-3.314019$ and
$-3.314021$ kV/m (5.2e-7 relative), and the particle and heat fluxes of both
species at the root agree to 1.0e-6, inside the 2% and 1% gates. DKX took 394 s
and 6.5 GiB for the six-solve search on 8 cores of a shared host; SFINCS took
83 s and 0.8 GiB on 4 cores. The grid is not converged: the SFINCS root moves by
1.7% to $(15, 37, 32, 7)$ and by a further 5.8% and 9.0% with $N_\xi = 48$ and
$N_x = 9$, and the DKX solve at the refined grid was not completed. The entry
is a same-discretization agreement on one surface, not a converged prediction.

### Re-measurement with spectral angles (not promoted)

With `angles = "spectral"` the same profile gives, at $(N_\theta, N_\zeta, N_\xi, N_x) = (19, 49, 160, 8)$,
root counts $[1, 1, 3, 1, 1]$ and roots 11.26, 12.83, $-0.26$, 0.38, 10.73, $-3.51$, $-7.46$ kV/m
(8,120 s on 8 pinned cores of the shared 36-core host, 71 solves, true residual below 6e-12).
The finite-difference scaffold roots were off by up to 3.3 kV/m (the surface-3 electron root, 7.42 against 10.73).
A fine rung $(21, 55, 192, 8)$ moves the roots by 0.0525, 0.0525, 0.015 and 0.045 kV/m and the
fluxes by at most 1.5%, but its electron root on surface 3 left the 0.12 kV/m bracket (shift above 0.17 kV/m).
At fixed $E_r$ on that root, $N_\zeta = 55 \to 67$ at $N_\xi = 192$ moves the electron flux by 2.7%
(0.05% at $N_\xi = 64$): the angular resolution needed grows with $N_\xi$, so a one-step comparison of
two under-resolved rungs understates the error. A converged grid
needs $N_\zeta \gtrsim 70$ at $N_\xi \gtrsim 192$, which was not run to completion.

An attempt at that rung, $(21, 71, 192, 8)$ with spectral angles on the shared 62 GiB office host (DKX main
c7df47ba, JAX 0.12.0.1, SOLVAX 0.34.0), shows why. A single fixed-field solve is refused by the structured
direct route: the coarse dense-band estimate is 152.6 GiB at float64 (21 x 71 angular grid, two species, eight speeds)
and the Schur LU estimate 32.5 GiB, against a 22.5 GiB admission budget. The solve then takes the Krylov route with
the checkpointed block elimination, which repeats the elimination at every application; it had not finished a solve
after 24 minutes at 5 GB resident and was stopped (convergence is not guaranteed on that route). The float32 factor
option estimates 20.3 GiB but is not a qualified precision change. A seeded profile at that rung needs an estimated 35
solves, and the $1.25\times$ refinement the certificate asks for needs a larger band again. So the promotion gate
(roots within 0.05 kV/m and fluxes within 2% between two rungs at $N_\zeta \ge 70$, $N_\xi \ge 192$) cannot be run
on this host; it needs a machine with a few hundred GiB, or a route that does not hold the band (accepting backward-stable
direct solves, the follow-up named in PR 379).

Re-measured on main at 44dac4a8 (DKX 2.13.0, JAX 0.12.0.1, SOLVAX 0.35.1), the same rung no longer takes the
Krylov fallback: at `memory_fraction = 0.75` one fixed-field solve (E_r = 8.55 kV/m, surfaces 0.16 and 0.25) is
admitted by the memory-bounded structured direct route, truncated block-Thomas with all 192 Legendre blocks kept
(subsystem batch width 1 of 16, working-set estimate 27.0 GB at float64). The 152.6 GiB band estimate above applies
to the Krylov preconditioner, not to this route. The first surface was at 11.1 GB resident after four minutes on 8
pinned cores when the shared host ran out of available memory (other jobs held 40 GiB or more); two attempts were
stopped at 3 GiB available, and no solve of this rung finished. The gate therefore remains unrun. Float32 is not
available inside the truncated kernel (`block_thomas_truncated_fn` has no factor-precision argument); float32 factors
were only ever tried in the Krylov preconditioner, and float32 factors with
float64 refinement were measured not to win ([archived measurements, sections 16.7 and 16.8](https://github.com/uwplasma/DKX/blob/a651015a9379cd1d82a1b38f4b947e1d0bf24191/plan.md)). The next attempt needs a host with
about 35 GiB free for several hours, not a precision change.

The out-of-core MUMPS route that solved the HSX gap deck does not close this gap. Its matrix is assembled from
operator products, one per group of columns that share no row; with spectral angles every $(\theta, \zeta)$ point is its own
group, so the rung needs 119,280 products on 4,580,368 unknowns and about 535 nonzeros per row (at most 2.45e9, 27 GiB as
CSR) before any factor is written. A fixed-field attempt at $(21, 71, 192, 8)$ reached 44 GiB resident within six
minutes, still in the assembly, with the 24 GiB budget unenforced at that stage (it bounds the factor workspace only), and
was stopped when the host's available memory fell to 1 GiB. The route itself is exact: at $(9, 21, 24, 4)$ the six
$E_r$ points of one surface agree with the in-core solves to 2.4e-11 in fluxes. Its cost on smaller rungs of the same
profile (one solve, 8 pinned cores, shared host):

| unknowns | products | nonzeros | time |
| --- | --- | --- | --- |
| 59,144 | 9,256 | 3.0e6 | 67 s |
| 267,852 | 27,924 | 2.1e7 | 647 s |
| 535,308 | 41,844 | 5.5e7 | 1,176 s |

An earlier in-core Krylov attempt reached 26 GiB resident after 33 minutes without finishing a solve. The route that
fits is the checkpointed elimination described next; the two-rung gate runs on it.

With full-state solves checkpointed (Schur factors kept every $\approx\sqrt{N_\xi}$ Legendre rows and the segments recomputed
during back-substitution, SOLVAX `block_thomas_checkpointed_fn`), one fixed-field solve at $(21, 71, 192, 8)$ fits: 1,697 s on
8 pinned cores of the loaded shared host, 2.7 GiB peak resident, original relative residual 3.2e-14. The route is selected
when the stored-factor working set exceeds the tier-1 memory budget (`DKX_TIER1_MEMORY_BUDGET_GB`, default 8). At
$(21, 51, 128, 4)$ the peak falls from 3.9 to 1.2 GiB and the fluxes agree to 1e-13; the recomputation costs between 1.4 and 2
times the stored-factor time on a loaded host. Peak memory is a few blocks of $m^2 = (21 \times 71)^2$ doubles per
subsystem, independent of $N_\xi$ and of the number of speeds.

The two-rung gate runs on that route (`validation/w7x_ambipolar_rung_gate_v1.json`). Rung A is
$(21, 71, 192, 8)$ (4,580,368 unknowns) and rung B $(25, 81, 224, 8)$ (7,257,616 unknowns); both find the same seven
roots on the five surfaces, by secant iteration from the seeded roots. The gate is relative: every root and every selected
particle and heat flux must move by at most 2% between rungs (an absolute 0.05 kV/m bound is too tight for the
roots near 11-13 kV/m and too loose for those near zero). The largest change is 1.80% (electron heat flux on surface 1);
the roots move by 0.05% to 1.78%, the largest on the two roots of surface 2 nearest zero ($-0.27$ and $0.40$ kV/m).
Peak resident memory is 2.8 GiB at rung A and 4.2 GiB at rung B; one solve takes 440 to 2,300 s on 8 pinned cores
of the loaded shared host. Rung C refines speed from 8 to 10 at rung B's angles and pitch: the same seven roots, and the largest change from rung B is 0.32% (surface 0), at 4.7 GiB peak.

The HSX QHS ambipolar profile has its own two-rung gate (`validation/hsx_ambipolar_rung_gate_v1.json`). The case is
`validation/inputs/hsx_qhs_native_ambipolar_profile.toml`: PAS/DKES collisions, five surfaces at $s = 0.09$ to $0.49$,
and a representative profile that is linear in $s$ ($n = 8\times10^{18}(1-0.6s)$ m$^{-3}$, $T_e = 0.5(1-s)$ keV,
$T_i = 0.1(1-0.6s)$ keV), not fitted to a discharge. A 21-point scan of the radial current over $|E_r| \le 20$ kV/m at
$(17, 41, 96, 8)$ changes sign once on each surface, so each surface has one ion root, between $-0.45$ and $-0.60$ kV/m, and no electron root.
Rung A is $(25, 61, 160, 12)$ (5.9 million unknowns) and rung B $(29, 67, 192, 12)$ (9.0 million); both are solved by the
checkpointed truncated block-Thomas route, with the roots found by secant iteration. Every root and every selected particle and heat flux
moves by at most 2% between the rungs; the largest change is 0.68% (ion particle flux on surface 0) and the roots move by at most 0.31%. Peak
resident memory is 3.5 GiB at rung A and 4.8 GiB at rung B, and one solve takes 4 to 20 minutes on an Apple M3 Max.
A coarser rung, $(17, 41, 96, 8)$, differs from rung A by up to 3.1%, so the gate starts at rung A. The roots lie within 0.7 kV/m of zero, so the gate says nothing
about fluxes at large $|E_r|$.

## Open and deferred work

These are not release blockers, and none is claimed:

- W7-X ambipolar $E_r$ against a reconstructed discharge: no discharge with a
  pinned equilibrium and redistributable profiles is available, so none is claimed
  (the W7-X benchmark against hand-digitized published XICS $E_r$ is qualitative);
- KNOSOS overlap;
- production-resolution QI ladders and a true device-resident QI route;
- single-case multi-device strong scaling;
- full VMEC-boundary-to-kinetic-transport gradients ({doc}`../tutorials/08_phi1_bootstrap_gradients`).

A new entry is added to both this page and the manifest in the same change,
with its `release_gate` block.
