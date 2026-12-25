# 8. $\Phi_1$, the bootstrap current and gradients

Three further uses of the same solve, each briefly: the in-surface potential,
a check of the bootstrap current against the Redl formula, and derivatives for
optimization.

## The in-surface potential

The potential is not exactly a flux function. Its variation $\Phi_1(\theta,\zeta)$
is small, $e\Phi_1/T\sim\Delta$, but it adds a parallel electric field, a
tangential $E\times B$ drift and a Boltzmann factor to every density. It is
fixed by quasineutrality on the surface,

$$
\sum_s Z_s\Big[n_{s0}\,e^{-Z_s e\Phi_1/T_s} + \int d^3v\, f_{s1}\Big] = 0 ,
$$

which is nonlinear in $\Phi_1$; DKX solves the coupled system by
Newton-Krylov ({doc}`../physics/phi1_and_impurities`). It matters most for
high-$Z$ impurities. Natively it is `[physics] phi1 = "kinetic"` on a profile
case. `11_phi1.py` passes SFINCS keywords to `dkx.run` (hydrogen, 1.25% carbon,
electrons, Fokker-Planck, `includePhi1` off then on; 21 s):

```python
runs[phi1] = dkx.run(**PARAMETERS, includePhi1=phi1, includePhi1InKineticEquation=phi1)
```

```text
  Phi1 off: solver route block_tridiagonal, converged True
  Phi1 on : solver route phi1_newton_krylov, converged True
  hydrogen Z=+1   Gamma off=-9.9227e-07  on=-1.6791e-06  change=+69.2%  peak |dn/n|=2.39e-02
  carbon Z=+6     Gamma off=+1.9543e-07  on=+1.5662e-07  change=-19.9%  peak |dn/n|=6.41e-03
  electron Z=-1   Gamma off=+1.7897e-07  on=-7.4078e-07  change=-513.9%  peak |dn/n|=1.00e-03
```

```{figure} ../_static/figures/tutorials/phi1.png
:alt: Density perturbation on the flux surface for each species and the change in flux from Phi1.
:width: 70%

Density variation on the surface and the flux change.
```

The route changes from one linear solve to Newton-Krylov. On this grid
$\Phi_1$ changes the hydrogen flux by 69% and reverses the small electron flux,
while the density varies on the surface by at most 2.4%. Status: $\Phi_1$ is
`validated_limited`: one geometry, FP collisions and zero $E_r$ match SFINCS v3;
other options are refused natively and go through a namelist.

## Bootstrap current against Redl

The kinetic bootstrap current is the moment $\langle j_\parallel B\rangle$ of
page 2. Equilibrium codes often use the fitted Sauter-Redl formula instead,

$$
\langle j_\parallel B\rangle_{\mathrm{Redl}} = -I(\psi)\,p\Big[\mathcal L_{31}\frac{\partial\ln p}{\partial\psi}
+ \mathcal L_{32}\frac{\partial\ln T_e}{\partial\psi}
+ \mathcal L_{34}\,\alpha\,\frac{1-R_{pe}}{R_{pe}}\frac{\partial\ln T_i}{\partial\psi}\Big],
$$

with coefficients fitted to tokamak solutions as functions of trapped fraction,
collisionality and $Z_\mathrm{eff}$. For a quasi-symmetric stellarator it is
applied through an equivalent tokamak; for other fields it is an extrapolation.
`12_bootstrap_vs_redl.py` evaluates both on one surface of the two-field-period
VMEC seed of page 3, $T_e=T_i$ (15 s):

```text
  Redl fit               <j.B> = +1.5465e+06 A T m^-2
  DKX Fokker-Planck          <j.B> = +9.9108e+05 A T m^-2  ratio to Redl = 0.641
  DKX pitch-angle scattering <j.B> = +1.4226e+06 A T m^-2  ratio to Redl = 0.920
```

```{figure} ../_static/figures/tutorials/bootstrap.png
:alt: Bootstrap current from the Redl fit, DKX Fokker-Planck and DKX pitch-angle scattering.
:width: 50%

Kinetic against fitted current on the same plasma.
```

The seed is not quasi-symmetric, so Redl is an extrapolation and the gap is not
a DKX error. PAS sits closer to Redl only because it overestimates the current
(page 4). The 0.64 is also resolution-limited: refining the grid lowers it to
0.57 (29x29 angles, $N_\xi=48$, $N_x=6$) and 0.55-0.58 across the grids tried,
so the converged gap on this surface is about 40%, a field effect.

In a tokamak Redl is a fit to NEO, not an exact result. For a large-aspect-ratio
circular tokamak ($\epsilon=0.1$, $\iota=0.4$, $Z_\mathrm{eff}=1$, $T_e=T_i=2$
keV) DKX Fokker-Planck is 0.984 of Redl at $n=10^{19}$ and 0.995 at
$10^{20}$ m$^{-3}$, where NEO is 0.978 and 1.012 of the fit; above
$\nu_e^*\approx 2$ NEO and DKX both exceed the fit by 7-20%
({doc}`../benchmarks/cross_code`). `tests/test_bootstrap_redl_tokamak.py` pins the
ratio at 3% for $\nu_e^* < 1$. On the precise-QA
$\beta=2.5\%$ equilibrium ($s=0.5$) DKX and SFINCS agree to 5e-4 or better on
four grids, and DKX is 0.98 of Redl at $25\times37$ angles, $N_\xi=64$, $N_x=7$
(0.89 at $N_\xi=32$, $N_x=5$). Two angular grids ($19\times29$, $21\times31$)
give 0.82 and 1.32, in both codes, so the angles need checking, not only
$N_\xi$ and $N_x$.

In the precise quasi-helical field of Landreman and Paul (PRL 128, 035001;
$N_{fp}=4$, reactor scale, $Z_\mathrm{eff}=1$, $T_e=T_i=9.45\,(1-s)$ keV,
$n=3.5\times10^{19}(1-s^5)$ m$^{-3}$), with Redl's helicity $N=-4$
(`helicity_n=-1`), DKX Fokker-Planck over Redl is:

| $s$ | DKX / Redl, $31\times31$ angles, $N_\xi=64$, $N_x=6$ | DKX / SFINCS | DKX / Redl, $37\times37$ |
| --- | --- | --- | --- |
| 0.25 | 1.050 | 0.9996 | not run (memory) |
| 0.5 | 1.069 | 0.9990 | 1.037 |
| 0.75 | 1.012 | 0.9992 | 1.003 |

At $s=0.5$ the ratio falls 1.131, 1.069, 1.037 for 25, 31, 37 angles, so
the angles still move it by 3% and the converged ratio is probably near 1.0;
the 37-angle grid needs 30 GB. Quasi-helical symmetry needs more angles
than the low-$N_\xi$ ladder suggests: at $N_\xi=32$ the ratio is 0.94 and
flat from $29\times29$ angles on, but that value is under-resolved in
$N_\xi$ (SFINCS: 0.029 against 0.034 at $N_\xi\ge64$). $N_\xi=64$ against
96 and $N_x=6$ against 8 change it by 0.3% and 0.2% (SFINCS). The
cheap `tests/test_bootstrap_redl_qh.py` ($25\times25$, $N_\xi=48$, $N_x=5$)
pins DKX to SFINCS at 1% and to 1.12 of Redl.

## Gradients and optimization

The kinetic equation is linear, $K(p)f=b(p)$, so one transposed solve gives
the derivative of an output $Q$ with respect to every input:

$$
\frac{dQ}{dp} = \frac{\partial Q}{\partial p}
- \lambda^{\mathsf T}\Big(\frac{\partial K}{\partial p}f - \frac{\partial b}{\partial p}\Big),
\qquad K^{\mathsf T}\lambda = \frac{\partial Q}{\partial f}.
$$

`jax.grad` of a function calling `solve(..., differentiable=True)` returns it.
`14_gradients.py` differentiates the PAS bootstrap current with respect to the
temperature and compares to central differences (9 s):

```python
gradient = jax.grad(bootstrap_current)(1.0)   # operator built once outside JAX; see the script
```

```text
  <j.B> at THat=1.000: +3.62609597e-02
  jax.grad            d<j.B>/dTHat = +3.1784044180e-02
  central differences d<j.B>/dTHat = [0.0317840442 0.0317840442 0.0317840442]
  max relative difference          = 1.70e-09
```

```{figure} ../_static/figures/tutorials/gradients.png
:alt: Gradient from jax.grad compared with central differences over a temperature sweep.
:width: 70%

`jax.grad` against central differences.
```

`15_optimization.py` differentiates with respect to the geometry: the helical
$|B|$ harmonic $\epsilon_h$ of a three-harmonic surface enters through
`FluxSurfaceGeometry.from_fourier`, and eight gradient steps lower the particle
flux (15 s):

```text
  eps_h: 0.05000 -> 0.02876   Gamma: 1.21635e-05 -> 6.52004e-06  (46.4% lower)
  first gradient: jax.grad +3.71608027e-04  central difference +3.71608027e-04  relative difference 5.4e-11
```

```{figure} ../_static/figures/tutorials/optimization.png
:alt: Particle flux and helical harmonic along the gradient-descent steps.
:width: 70%

Gradient descent on $\epsilon_h$.
```

The result depends on the grid: the same loop on 21 x 21 x 48 with 7 speeds
ends at $\epsilon_h = 0.034$ with 33% less flux. Removing helical ripple lowers the $1/\nu$ flux, which is what quasi-symmetric
design does. The same chain runs inside a VMEX optimization through
`dkx.bootstrap.KineticBootstrapMismatch`, and `vmex --neoclassical` surveys a
finished equilibrium; the first is in `examples/advanced/` and
{doc}`../numerics/differentiation`. The host runner `dkx.run(case)` itself is
not differentiated; the derivative path is the operator-level function.

```{figure} ../_static/figures/finite_beta_vmex_sfincs_bootstrap_er.png
:alt: Ambipolar radial electric field and bootstrap current profiles for the finite-beta QA equilibrium.
:width: 70%

`tools/optimization/finite_beta_vmec_to_sfincs.py`: ambipolar $E_r$ and bootstrap
current on a finite-beta QA equilibrium.
```

## Where to go from here

- Every case field: {doc}`../user_guide/inputs`; every output: {doc}`../user_guide/outputs`.
- How the solver chooses: {doc}`../numerics/solver_routes`.
- What has been checked, and against what: {doc}`../benchmarks/index`.
