# Cross-code agreement

SFINCS parity ({doc}`sfincs`) tests whether DKX reproduces one discretization of
the drift-kinetic equation. Independent codes with independent discretizations
test something else: whether both are converging to the same continuum answer.
The overlap between codes is narrower than any one code's feature set, so each
comparison on this page states the equations it covers.

```{figure} ../_static/figures/readme/cross_code_validation.webp
:alt: Left, DKX against SFINCS v3 scaled error by case. Right, DKX against MONKES and YANCC relative difference by device and coefficient, with the 6 percent gate.
:width: 92%

Left: DKX against SFINCS v3 on matched decks, scaled error 1e-10 to 1e-8; the
W7-X row converts to physical flux units through the native path and agrees to
0.3%. Right: DKX against MONKES and YANCC on the monoenergetic coefficients,
with the 6% release gate. Every number is read from the sealed artifacts under
`validation/` by `python tools/benchmarks/cross_code_readme_figure.py`.
```

## MONKES and YANCC

The comparison artifact is `validation/independent_cross_code_v1.json`. It
covers the equation every participating code shares: zero-field monoenergetic
drift kinetics with Lorentz pitch-angle scattering and DKES trajectories. Three
devices span the geometry range:

| Device | Reference code | Maximum relative difference |
| --- | --- | --- |
| DSHAPE (axisymmetric tokamak surface) | YANCC | 0.10% |
| NCSX | YANCC | 1.66% |
| W7-X EIM | MONKES `add6c3f`, at the same $27 \times 55 \times 140$ resolution | 0.0087% (gate 0.1%) |

All four coefficients pass the 6% acceptance criterion, and $D_{33}^*$ differs
by at most 0.036%. On W7-X, where MONKES reads the same Boozer file and keeps the
same 78 modes, the two codes agree to 8.7e-5 at $\nu/v = 0.016$ m$^{-1}$, so that
row carries its own 0.1% gate. MONKES before `a430aec` interpolated $\iota$,
$B_\theta$ and $B_\zeta$ on the full radial grid of the Boozer file instead of the
half grid ($\iota = -0.86166$ against $-0.86205$); that version gives a $D_{11}^*$
1.8% below DKX on the same input. Use MONKES `a430aec` or later for this comparison. The threshold covers the measured cross-discretization
spread, is fixed by the accepted artifact, and cannot be relaxed to admit a
later regression.

The comparison does not equate similarly named inputs. The audit maps physical
$\nu/v$ through DKX's applied `nuDHat(x0)` factor, converts the dimensional DKES
coefficients to the Beidler $D^*$ convention with the local surface radius and each
code's own $d\psi/dr$ (the deck's `psiAHat` must be the equilibrium's toroidal flux),
corrects the reference-field convention, and applies the handedness map to
$D_{31}^*$ and $D_{13}^*$. It recomputes all of this from raw coefficients:

```console
python tools/paper_benchmarks/audit_independent_cross_code_validation.py --yancc-root ../YANCC
```

The artifact pins external commits, input and output checksums, reference
residuals, resolution, hardware, wall time and peak RSS. It is not a
full Fokker–Planck, finite-$E_r$, ambipolar-profile, experimental, or
performance comparison. KNOSOS overlap is recorded as an open entry in the
{doc}`validation_matrix`.

At low collisionality the same W7-X surface at $\nu/v = 10^{-5}$ m$^{-1}$
($\nu^* = 6.7\times10^{-5}$) needs far more Legendre modes. At $N_\xi = 140$ the two
codes differ by 3.7%, 3.5% and 1.3% in $D_{11}^*$, $D_{31}^*$ and $D_{33}^*$ because
both are under-resolved in pitch angle, with errors of opposite sign:

| $N_\theta \times N_\zeta \times N_\xi$ | $D_{11}^*$ MONKES | $D_{11}^*$ DKX | $D_{31}^*$ MONKES | $D_{31}^*$ DKX | $D_{33}^*$ MONKES | $D_{33}^*$ DKX |
| --- | --- | --- | --- | --- | --- | --- |
| $27 \times 55 \times 100$ | 5.9277 | 5.4222 | 0.14042 | 0.16003 | 0.56175 | 0.58293 |
| $27 \times 55 \times 140$ | 5.7636 | 5.5529 | 0.14458 | 0.14970 | 0.56813 | 0.57530 |
| $27 \times 55 \times 200$ | 5.6757 | 5.6398 | 0.14670 | 0.14734 | 0.57085 | 0.57200 |
| $27 \times 55 \times 280$ | 5.6586 | 5.6584 | 0.14699 | 0.14694 | 0.57144 | 0.57144 |
| $27 \times 55 \times 400$ | 5.6583 | 5.6586 | 0.14697 | 0.14698 | 0.57144 | 0.57144 |
| $21 \times 45 \times 280$ | 5.6611 | 5.6613 | 0.14975 | 0.14975 | 0.57062 | 0.57061 |
| $33 \times 67 \times 280$ | 5.6538 | 5.6518 | 0.14869 | 0.14871 | 0.57203 | 0.57212 |

From $N_\xi = 280$ both codes are converged in pitch and agree to 5e-5 in
$D_{11}^*$; the convergence is faster than algebraic, so the converged value
($D_{11}^* = 5.6585$, $D_{31}^* = 0.1470$, $D_{33}^* = 0.5714$ at $27 \times 55$) is read
off the plateau, not Richardson-extrapolated. The angular grid then moves
$D_{11}^*$ by 0.1% and $D_{31}^*$ by up to 2%, identically in both codes. The modes
needed grow like $1/\sqrt{\nu^*}$: 1% in $D_{11}^*$ takes about 80 at
$\nu^* = 6.7\times10^{-4}$ and about 170 at $6.7\times10^{-5}$, and a monoenergetic
solve warns below $N_\xi = \max(80, 2/\sqrt{|\nu^*|})$. The ladder is stored with the
W7-X case of `validation/independent_cross_code_v1.json`.

### The MONKES example database

MONKES ships a W7-X EIM database (`examples/W7X-EIM/dkes_input`) computed from a
DKES `ddkes2` input at $31 \times 61 \times 160$. The same input written as a
`geometryScheme = 13` deck (`validation/inputs/w7x_eim_dkes_mdke.input.namelist`:
`boozer_bmnc(m, n) = borbi(n, m)`, $\iota$ = `chip/psip`, `GHat = -bzeta`, the mirror
image $(\iota, n) \to (-\iota, -n)$ of the Boozer-file deck) reproduces every row at the
same grid:

| $\nu/v$ [m$^{-1}$] | $0.3$ to $3\times10^{-4}$ (7 rows) | $10^{-4}$ | $3\times10^{-5}$ | $10^{-5}$ |
| --- | --- | --- | --- | --- |
| largest relative difference in $D_{11}^*, D_{31}^*, D_{13}^*, D_{33}^*$ | $5\times10^{-11}$ | $1.0\times10^{-5}$ | $3.3\times10^{-3}$ | $2.4\times10^{-2}$ |

Down to $\nu/v = 3\times10^{-4}$ the two codes give the same answer to the same discrete
system. Below that the system is ill-conditioned, and their answers separate. Which of the
two departs from the exact discrete solution at $31 \times 61 \times 160$ is not
established. At $15 \times 31 \times 60$ and $\nu/v = 10^{-5}$, SciPy's SuperLU on DKX's
assembled matrix reproduces DKX's $D^*$ to $10^{-13}$, while MONKES differs there by 24% in
$D_{11}^*$. The separation does not matter physically: these rows are under-resolved in
pitch, and the ladder above shows both codes reaching the same value from $N_\xi = 280$.
At $15 \times 31 \times 40$ DKX is within $2\times10^{-5}$ of the database for
$\nu/v \ge 3\times10^{-3}$ at $E_r = 0$ and of the $E_r/v = 3\times10^{-4}$ rows at
$\nu/v = 0.1, 0.01$, which a test anchors. MONKES takes $E_r$ per the input's
$\psi' = d\psi/dr$ (`psip` = 0.5237), so $|E^*| = |E_r/v|\,|G|/(|B_0||\iota||\psi'|)$ ($G$ and $B_0$ in SI: $\hat G\bar R$ and $\hat B_0$ with $\bar B = 1$ T)
(`tools.release.artifacts.e_star_for_er_over_v`). DKX's $\psi' = B_0\hat r = 0.5430$ in its place
multiplies $E^*$ by 0.964, a field 3.6% weak. Only the magnitude is mapped: every coefficient here is
even in $E_r$ (stellarator symmetry), so these comparisons do not fix the sign convention. At $\nu/v = 10^{-3}$ and $3\times10^{-4}$ the change of $D_{11}^*$ caused by
$E_r/v = 3\times10^{-4}$ then matches the database within 0.12% and 1.6% at $15 \times 31 \times 40$
(6.0% and 7.1% too small with $B_0\hat r$).
The rows are stored with the W7-X case of
`validation/independent_cross_code_v1.json`.

## NEO and the Redl bootstrap fit in a tokamak

The Redl formulae (Redl et al. 2021) are fits to NEO solutions of the same
first-order drift-kinetic equation with the full linearized Fokker–Planck
operator, so in a tokamak they give an indirect comparison with NEO. The paper
fits each coefficient to NEO within ±5% in the banana regime and reports the
fitted current within 5% of NEO inside $\rho_\mathrm{pol} = 0.95$ of an ASDEX
Upgrade profile and mostly within 10% in the edge. Its Fig. 4 ($Z_\mathrm{eff} = 1$)
plots NEO and the fit for $\mathcal L_{31}$, $\mathcal L_{32}$ and $\alpha$ against
collisionality, for three trapped fractions; the figure is vector data, so both
curves read out exactly.

Field and plasma as in `tests/test_bootstrap_redl_tokamak.py`: `geometryScheme = 1`,
$\iota = 0.4$, $Z_\mathrm{eff} = 1$, $T_e = T_i = 2$ keV, two species, full Fokker–Planck,
$E_r = 0$. $f_t$ is Sauter's effective trapped fraction with the flux-surface
average in Boozer angles (weight $1/B^2$), and $\nu_e^*$, $\nu_i^*$ are Sauter's
eqs. (18b, 18c) with $\ln\Lambda = 17$, the value the deck's `nu_n` encodes.
DKX gives $\mathcal L_{31}$, $\mathcal L_{32}$ and $\alpha$ by linearity, one
gradient at a time (Redl eqs. 3–5). The NEO column applies NEO's ratio to the
plotted fit ($\mathcal L_{31}$) or its difference from it ($\mathcal L_{32}$, $\alpha$),
interpolated in $\log\nu^*$ and $f_t$, to the fit at the deck's $f_t$ and
$\nu^*$, and rebuilds $\langle j_\parallel B\rangle$ with Redl eq. (2):

| $\epsilon$ | $n$ [m$^{-3}$] | $\nu_e^*$ | $f_t$ | DKX / Redl | DKX / NEO | NEO / Redl |
| --- | --- | --- | --- | --- | --- | --- |
| 0.2 | 1e19 | 0.032 | 0.613 | 1.016 | 1.038 | 0.979 |
| 0.1 | 1e19 | 0.087 | 0.449 | 0.984 | 1.006 | 0.978 |
| 0.05 | 1e19 | 0.24 | 0.323 | 0.959 | 0.984 | 0.975 |
| 0.2 | 1e20 | 0.32 | 0.613 | 0.981 | 1.002 | 0.979 |
| 0.05 | 3e19 | 0.73 | 0.323 | 0.974 | 0.976 | 0.998 |
| 0.1 | 1e20 | 0.87 | 0.449 | 0.995 | 0.984 | 1.012 |
| 0.2 | 3e20 | 0.97 | 0.613 | 1.025 | 1.001 | 1.024 |
| 0.1 | 2.3e20 | 2.0 | 0.449 | 1.066 | 1.000 | 1.066 |
| 0.05 | 1e20 | 2.4 | 0.323 | 1.072 | 0.989 | 1.084 |
| 0.2 | 1e21 | 3.2 | 0.613 | 1.128 | 1.024 | 1.101 |
| 0.05 | 2e20 | 4.9 | 0.323 | 1.156 | 1.012 | 1.143 |
| 0.1 | 5.75e20 | 5.0 | 0.449 | 1.163 | 1.013 | 1.148 |
| 0.1 | 1.15e21 | 10 | 0.449 | 1.201 | 1.020 | 1.178 |

DKX is within 4% of NEO at every point, while NEO's own departure from the fit
reaches 18% at $\nu_e^* = 10$: above $\nu_e^* \approx 1$ the fitted
$\mathcal L_{31}$ falls faster than NEO's (0.0496 against 0.0604 at $\nu_e^* = 10$,
DKX 0.0611). The 4% shortfall at $\epsilon = 0.05$, $\nu_e^* = 0.24$ is the fit too:
NEO sits 2.5% below it there. The comparison reads NEO at its plotted resolution
($N_\xi = 69$, about 1% from the next $N_\xi$ according to the paper) and
interpolates between its trapped fractions 0.24, 0.45 and 0.63, which matter most
at the $\epsilon = 0.05$ and $0.2$ rows. DKX uses $61 \times 160 \times 14$
($N_\theta \times N_\xi \times N_x$, $N_\zeta = 1$), and $41 \times 96 \times 10$ for
the rows at $n$ = 3e19, 2e20, 1e21 and 1.15e21. On the ladders at $\nu_e^* = 0.24$,
2, 5 and 10, raising $N_\theta$ to 101, $N_\xi$ to 320, $N_x$ to 18 or the
Rosenbluth-potential Legendre count `NL` from 4 to 6 moves the current from
$61 \times 160 \times 14$ by less than 0.03%, and
$41 \times 96 \times 10$ is within 0.2% of it. The test grid $25 \times 48 \times 7$
is within 0.2% at $\nu_e^* \ge 2$ and 1.7% low at $\epsilon = 0.05$,
$\nu_e^* = 0.24$, where $N_\xi = 48$ is short.

## Full drift-kinetic equation: YANCC and SFINCS

YANCC (Conlin & Landreman, arXiv:2607.20861) discretizes the same linearized
drift-kinetic equation as SFINCS with finite differences in pitch angle and
multigrid-preconditioned Krylov solves. Its repository holds the SFINCS v3 runs its
paper compares with. DKX runs those SFINCS decks unchanged, and YANCC `ed5871f`
was run with the same physics. The case is NCSX at $r_N = 0.5$, hydrogen only, full
linearized Fokker–Planck, full trajectories, $E_r = -1$ kV/m and $\ln\Lambda = 17$.
The three collisionalities below are points 0, 15 and 30 of the SFINCS scan.
Quantities are SFINCS-normalized; SFINCS ran at $25 \times 81 \times 140 \times 7$:

Relative difference from SFINCS in $\langle V_\parallel B\rangle$, particle flux and heat flux:

| $\nu^*$ | code | $N_\theta \times N_\zeta \times N_\xi \times N_x$ | flow | particle flux | heat flux | solve on one A100 [s] | GPU peak [GB] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| $5.2\times10^{-3}$ | DKX | $19 \times 41 \times 81 \times 7$ | +0.6% | +12.4% | +13.4% | 40 (with compilation) | 10.8 |
| | DKX | $25 \times 51 \times 101 \times 8$ | -13.9% | +4.7% | +6.0% | 41 (with compilation) | 20.3 |
| | YANCC | $25 \times 51 \times 101 \times 8$ | -14.6% | -0.9% | 0.0% | 90 (with compilation) | 3.3 |
| | YANCC | $43 \times 65 \times 121 \times 7$ | +2.2% | -1.5% | -1.2% | 115 (with compilation) | 6.5 |
| $0.148$ | DKX | $19 \times 41 \times 81 \times 7$ | 0.0% | +0.1% | +0.1% | 5.5 | 14.7 |
| | DKX | $25 \times 51 \times 101 \times 8$ | +0.2% | +0.2% | -0.1% | 19.4 | 20.3 |
| | YANCC | $25 \times 51 \times 101 \times 8$ | -0.6% | +0.1% | -0.3% | 3.7 | 3.6 |
| | YANCC | $43 \times 65 \times 121 \times 7$ | -0.5% | -0.2% | -0.3% | 8.2 | 6.9 |
| $4.17$ | DKX | $19 \times 41 \times 81 \times 7$ | -0.1% | +0.1% | +0.1% | 13.2 | 14.8 |
| | DKX | $25 \times 51 \times 101 \times 8$ | +0.7% | +1.1% | 0.0% | 33.9 | 20.3 |
| | YANCC | $25 \times 51 \times 101 \times 8$ | +2.3% | +0.5% | -0.4% | 4.4 | 3.6 |
| | YANCC | $43 \times 65 \times 121 \times 7$ | +3.3% | +1.0% | +0.5% | 9.1 | 6.9 |

At $\nu^* = 0.15$ and $4.2$ all three codes agree to within about 1%, except YANCC's flow at
$\nu^* = 4.2$ (2–3%). At $\nu^* = 5\times10^{-3}$ the flow is a near cancellation
($-3.5\times10^{-4}$, against $-0.32$ at $\nu^* = 0.15$). There no code is converged in it: both
ladders move by 15–30% between rungs, and DKX's particle and heat fluxes approach SFINCS
from above. At SFINCS's own grid, $25 \times 81 \times 140 \times 7$ (2.0 million unknowns),
DKX solves the $\nu^* = 5.2\times10^{-3}$ point on one 40 GB A100 with the checkpointed
block-Thomas preconditioner: 22 GCROT iterations to a residual of $7.0\times10^{-11}$, a
sampled GPU peak of 11,449 MiB and 706 s with compilation. Its flow is 1.37 ppm from SFINCS.
YANCC needs 3–7 GB
on the same problems and is 2–8× faster per solve once compiled. DKX's first solve,
which includes compilation, takes about 40 s; YANCC's takes 90–115 s. Every value, with
its job, is stored in the `yancc_full_dke` block of `validation/cross_code_gaps_v1.json`.
`tests/test_er.py` runs the $\nu^* = 0.15$ point on a coarse grid
(`validation/inputs/ncsx_full_dke_scheme13.input.namelist`) against the SFINCS values.

Two species (electrons and hydrogen, the same profiles, YANCC's second NCSX table)
at $E_r = -3, 0, 3$ kV/m: DKX at $19 \times 41 \times 61 \times 7$ reproduces the SFINCS
flows to 0.07% and YANCC at its paper grid to 0.3–1.3%.

### W7-X KJM: three ambipolar roots

YANCC's paper finds three ambipolar roots on W7-X KJM ($\rho = 0.1919$, H and
electrons, $T_i = 1150$ eV, $T_e = 2650$ eV, $n = 6\times10^{19}$ m$^{-3}$,
$\partial T/\partial\rho = -1000$ and $-4600$ eV) with a deflated Newton search. DKX
uses its SFINCS-deck route on the same `booz_xform` file (`geometryScheme = 13`,
every mode): an 11-point $E_\rho$ scan from $-1000$ to $4000$ V, then
`find_ambipolar_er` (Brent) in each sign change. Both codes use one Coulomb
logarithm of 17. With YANCC's per-pair default instead, the roots move by at most
28 V at $9 \times 25 \times 49 \times 6$.

| code | grid | ion root [V] | unstable [V] | electron root [V] | $\Gamma$ at the ion / electron root [$10^{19}$ m$^{-3}$s$^{-1}$] | one A100 | GPU peak |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DKX | $9 \times 25 \times 24 \times 6$ | $-201.0$ | $+254.9$ | $+2921.7$ | $3.61$ / $1.88$ | 117 s, 31 solves | 0.8 GB |
| DKX | $19 \times 49 \times 50 \times 6$ | $-170.5$ | $+212.2$ | $+3026.0$ | $4.24$ / $1.88$ | 580 s, 34 solves | 23.5 GB |
| YANCC | $19 \times 49 \times 91 \times 6$ | $-191.4$ | $+243.9$ | $+2985.1$ | $3.79$ / $1.85$ | 381 s | 4.2 GB |
| YANCC | $25 \times 73 \times 135 \times 6$ | $-174.0$ | $+217.9$ | $+3016.3$ | $4.16$ / $1.87$ | 788 s | 11.9 GB |
| YANCC paper | $31 \times 97 \times 181 \times 6$ | $-162.9$ | $+202.8$ | $+3027.3$ | $4.40$ / $1.88$ | 2573 s | |

The paper row is the pickle in YANCC's repository, computed with YANCC's per-pair Coulomb
logarithm. At the two finest rungs, DKX and YANCC put the roots 3.5, 5.7 and 9.7 V
apart. Their fluxes differ by 1.9% at the ion root and by 0.8% at the electron root.
DKX's next rungs ($N_\xi = 70$, $N_x = 8$, $25 \times 73 \times 80 \times 6$) run out of
memory on 40 GB, so neither code has been taken to a 1% root tolerance here. Wall
times use each code's defaults and are not tuned.

Both codes classify the roots in the same order: ion (stable), unstable, electron
(stable).

## The ICNTS monoenergetic benchmark

The International Collaboration on Neoclassical Transport in Stellarators
(Beidler et al. 2011) compares codes on $D_{11}^*$, $D_{31}^*$ and $D_{33}^*$
against collisionality at several normalized fields $E^*$.

```{figure} ../_static/figures/paper_benchmarks/monoenergetic_icnts_w7x.png
:alt: D11 and D31 against collisionality on the W7-X standard configuration at several E*, with SFINCS v3 points.
:width: 85%

Monoenergetic $D_{11}^*$ and $D_{31}^*$ on the W7-X standard configuration at
$r_N = 0.5$, for $\nu'$ from 3e-3 to 30 at $E^* = 0, 0.03, 0.1$, at
$(N_\theta, N_\zeta, N_\xi) = (29, 55, 64)$. Boxes are SFINCS v3 on matched
decks. Generated by `tools/paper_benchmarks/monoenergetic_icnts_w7x.py`; data
in `docs/_static/figures/paper_benchmarks/monoenergetic_icnts_w7x.json`.
```

The same scan on the TJ-II standard configuration at $s = 0.493$, the
strong-ripple end of the benchmark set, uses a Boozer $|B|$ spectrum through
`geometryScheme = 13` (`tools/paper_benchmarks/monoenergetic_icnts_tjii.py`,
data in `monoenergetic_icnts_tjii.json`), and an HSX record is in
`monoenergetic_icnts_hsx.json`, both beside the W7-X data.

### Digitized ICNTS curves and the sign of D31*

`validation/beidler2011_w7x_monoenergetic.csv` holds $D_{11}^*$, $D_{31}^*$ and
$D_{33}^*$ of the W7-X standard configuration at $\rho = 0.5$, digitized from
Figs. 17, 21 and 26 of Beidler et al. (2011) with the method and the errors
(3% on $D_{11}^*$, 0.003 on $D_{31}^*$, 0.002 on $D_{33}^*$) in its header.
`tests/test_beidler_w7x_reference.py` runs DKX's monoenergetic route on
`w7x_standardConfig.bc` against it. Since 2.12.0, $D_{31}^*$ and $D_{13}^*$
follow the paper's sign convention: $D_{31}^*$ is positive in the banana limit
whatever the sign of $\iota$, and $D_{13}^* = -D_{31}^*$ at $E^* = 0$. Stored
values of decks with $\iota < 0$ changed sign; $D_{11}^*$ and $D_{33}^*$ did not.

### IPP DKES on the HELIAS reactor hydra_Np04

The monoenergetic route is compared with the IPP DKES coefficients of the
HELIAS reactor `hydra_Np04_20190108` at seven radii ($\rho = 0.12$ to $0.875$).
The DKES data and the Boozer file are not redistributable, so the repository
holds only agreement statistics per radius and regime (median and maximum
relative difference); the audit recomputes them when the private data are
available. For $\nu^\prime \ge 10^{-3}$ (17 x 41 x 96) $D_{33}^*$ agrees within 0.4%,
$D_{31}^*$ within 1.3e-3, and the median $D_{11}^*$ difference is 0.1% to 6.7%
by radius and regime. Below $\nu^\prime = 3\times10^{-4}$ $D_{11}^*$ differs by
up to 60% at one radius, which a finer DKX grid does not explain. This
comparison is under review in pull request 395.

## Trajectory models and collision operators

SFINCS 2014 compared DKES, partial and full trajectory models across $E_r$.
DKX reproduces those sweeps with the same upstream switches:

```{figure} ../_static/figures/paper/dkx_er_trajectory_sweep_tokamak_reference.png
:alt: Fluxes and bootstrap current against the radial electric field in kV/m (-30, 0 and 30 kV/m) for DKES, partial and full trajectory models on a tokamak.
:width: 85%

Tokamak $E_r$ sweep across DKES, partial and full trajectory models; the models
agree exactly at zero field and separate at finite field. A `release_ready`
entry of the {doc}`validation_matrix`, as is the stellarator companion
`dkx_er_trajectory_sweep_stellarator_reference.png` at the full input resolution.
```

The dashboard below collects the LHD and W7-X collisionality scans (full
Fokker–Planck against pitch-angle scattering) and both trajectory sweeps, all
generated from checked-in JSON by
`python tools/publication_figures/generate_validation_dashboard.py`:

```{figure} ../_static/figures/paper/dkx_publication_validation_dashboard.png
:alt: Validation dashboard with LHD and W7-X collisionality scans and trajectory-model sweeps.
:width: 92%

Validation dashboard. Panels A and B show $|L_{11}|$ for Fokker–Planck and
pitch-angle scattering from $\nu' = 0.1$ to $100$. At $\nu' = 100$ the difference
between the two, relative to Fokker–Planck, is 13631 on LHD and 3376 on W7-X. Panels C and D show the
trajectory models against $E_r$. `generate_validation_dashboard.py` draws it and
writes its summary.
```

## Ambipolar field and impurities

These two figures are physics results rather than code-to-code agreement; they
are listed here because they are the benchmark cases most often compared across
neoclassical codes.

```{figure} ../_static/figures/paper_benchmarks/w7x_ambipolar_er.png
:alt: Radial current against electric field on W7-X, with every sampled evaluation and the ion, unstable and electron roots.
:width: 85%

Radial current against $E_r$ on W7-X with every sampled evaluation and the
classified ion, unstable and electron roots
(`tools/paper_benchmarks/w7x_ambipolar_er.py`). The comparison with the XICS
$E_r$ of Pablant et al. (2018), hand-digitized from the published figures, is
qualitative; no comparison with a reconstructed discharge is claimed
({doc}`validation_matrix`).
```

```{figure} ../_static/figures/paper_benchmarks/impurity_transport.png
:alt: C6+ impurity flux against collisionality on W7-X.
:width: 85%

Neoclassical and classical C6+ impurity flux on the W7-X standard
configuration (`tools/paper_benchmarks/impurity_transport.py`). The script
anchors the neoclassical flux to the Fortran v3 golden output of
`quick_2species_FPCollisions_noEr` and checks the classical flux of
`dkx.impurity` against its `classicalTransport.F90` counterpart to machine
precision.
```
