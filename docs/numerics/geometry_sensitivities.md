# Geometry sensitivities (SFINCS RHSMode 4 and 5)

`dkx.geometry_sensitivity` returns the derivatives of the fluxes and flows with
respect to the magnetic field of one Boozer surface. It covers the adjoint modes
4 and 5 of SFINCS v3 with one call.

```python
import dkx

table = dkx.geometry_sensitivity("input.namelist", [(0, 1), (1, 1)])  # modes (m, n)
table["bootstrapCurrent"]["BHat"]      # d/dB_01, d/dB_11
table["heatFlux_vm_rN"]["iota"]        # one value per species
```

| | |
| --- | --- |
| outputs | `particleFlux_vm_rN`, `heatFlux_vm_rN`, `FSABVelocityUsingFSADensityOverRootFSAB2` (per species), `radialCurrent`, `totalHeatFlux`, `bootstrapCurrent` |
| parameters | the amplitude of $\cos(m\theta - nN_p\zeta)$ in $\hat B$ for each mode, $\hat I$, $\hat G$, $\iota$ |
| `ambipolar=False` (mode 4) | the potential gradient is fixed |
| `ambipolar=True` (mode 5) | the radial current is fixed, and `dPhiHatdpsiHat` is added to the outputs. The deck's `Er` must be the ambipolar field |

A deck with `RHSMode = 4` or `5` runs unchanged with `dkx.run` or
`dkx input.namelist`. The `&adjointOptions` group selects outputs and modes, and
the derivatives are written as the SFINCS datasets `dHeatFluxdLambda`,
`dBootstrapdLambda`, `dPhidPsidLambda` and so on.

## Method

`jax.jacrev` differentiates the public solve. The implicit function theorem
({doc}`differentiation`) gives one transposed solve per output, for any number of
parameters. For mode 5 the root of $J_r(\Phi', p) = 0$ moves with the parameter
$p$, and with $\Phi' = d\hat\Phi/d\hat\psi$ the derivatives of output $Q$ are

$$
\frac{d\Phi'}{dp} = -\frac{\partial J_r/\partial p}{\partial J_r/\partial \Phi'},
\qquad
\frac{dQ}{dp} = \frac{\partial Q}{\partial p} + \frac{\partial Q}{\partial \Phi'}\,\frac{d\Phi'}{dp}.
$$

## Accuracy and cost

```{figure} ../_static/figures/tutorials/geometry_sensitivity.png
:alt: Relative differences of the derivatives, and peak memory against the number of harmonics.
:width: 100%

Bootstrap-current derivatives at the ambipolar field, 7x9x8x4 grid, two species,
full Fokker-Planck. Left: DKX against central differences of whole DKX runs and
against SFINCS v3 (corrected $\iota$ term, see below). Right: peak memory of one call.
Regenerate with `examples/tutorials/24_geometry_sensitivity.py`.
```

On this grid all outputs, for both modes and both species:

| Compared with | Largest difference |
| --- | --- |
| central differences of whole runs, root search included (bootstrap current) | 4e-8 |
| SFINCS v3, $\hat B$ harmonics, $\hat I$, $\hat G$ | 4e-6 of the largest derivative of that kind |
| SFINCS v3, $\iota$ | 3e-3 to 7e-2, and 3e-7 after a one-line correction of SFINCS |

SFINCS (commit 8df5453) divides one term of its $\iota$ derivative by
$\hat G + \iota\hat I$ instead of its square (`populatedMatrixdLambda.F90`, line
199), which matters when $\hat I$ is not zero. The stored reference uses the
corrected line. The remaining 4e-6 is in the ion parallel flow, where differences of
SFINCS forward runs reproduce the DKX derivative to 5e-8. A comparison on a
converged grid has not been made.

One call makes one kinetic solve and one transposed solve per output, plus one
for the radial current with `ambipolar=True`, for any number of harmonics. Peak
memory stays between 0.85 and 0.98 GB from 1 to 64 harmonics. Central differences
need two runs per parameter. SFINCS also makes one adjoint solve per output, and
the speed of the two codes was not compared.

## VMEC and VMEX equilibria

`geometry_sensitivity` needs Boozer angles. For a VMEC or VMEX `wout` file,
transform the surface with `booz_xform_jax` and use plain `jax.grad`. With the
spectrum `bmnc`, `xm`, `xn`, the operator `template` and `bootstrap_current` of
[tutorial 21](https://github.com/uwplasma/DKX/blob/main/examples/tutorials/21_booz_xform_jax_geometry.py):

```python
def current(p):
    return bootstrap_current(kinetic_operator_on_boozer_surface(
        template, bmnc_b=p["B"], ixm_b=xm, ixn_b=xn, nfp=nfp, iota=p["iota"], g_hat=p["G"], i_hat=p["I"]))

gradient = jax.grad(current)({"B": bmnc, "iota": iota, "G": g_hat, "I": i_hat})
```

On that tutorial's surface the $\iota$, $\hat G$ and $\hat I$ derivatives agree with
central differences to 4e-10.
`dkx.bootstrap.KineticBootstrapMismatch` continues the chain to the VMEX boundary.

## Limits

As in SFINCS: Boozer angles, no $\Phi_1$ and no tangential magnetic drifts.
Sine harmonics and profile gradients are not parameters of this function, but
`jax.grad` of `dkx.solve` covers profiles.
