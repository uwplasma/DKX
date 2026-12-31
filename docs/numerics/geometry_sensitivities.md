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

@FIG@

@NUMBERS@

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

@SNIP@
`dkx.bootstrap.KineticBootstrapMismatch` continues the chain to the VMEX boundary.

## Limits

As in SFINCS: Boozer angles, no $\Phi_1$ and no tangential magnetic drifts.
Sine harmonics and profile gradients are not parameters of this function, but
`jax.grad` of `dkx.solve` covers profiles.
