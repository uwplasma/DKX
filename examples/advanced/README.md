# Advanced examples

Research-scale scripts that build on the tutorials (`../tutorials/`). The two
VMEX scripts need the optional `vmex` and `booz_xform_jax >= 0.4` packages and
run for tens of minutes on a CPU. Like the tutorials they are flat scripts: the input
parameters are plain variables at the top, one comment each, and nothing is
read from the command line or the environment.

Their kinetic grids are coarse and show usage only. Agreement of a current between
two grids does not establish agreement of its gradient: compare the gradient itself
before an optimization relies on it. The equilibrium has to be refined too: on one
surface of one quasi-isodynamic equilibrium, at `mboz = nboz = 10`, the bootstrap
current at each calculation's own ambipolar root was +1.21 kA T/m^2 with `ns = 31`,
`ftol = 1e-10` and -12.54 with `ns = 91`, `ftol = 1e-16`, both at `mpol = ntor = 9`
([table](../../docs/physics/reduced_models.md)).

| Script | What it does | Runtime |
| --- | --- | --- |
| [`QA_optimization_bootstrap_dkx.py`](QA_optimization_bootstrap_dkx.py) | VMEX's QA bootstrap-current optimization with the Redl row replaced by the drift-kinetic one DKX computes on each trial equilibrium | 14 min, 4.5 GB, four CPU threads |
| [`impurity_screening_optimization.py`](impurity_screening_optimization.py) | shape `\|B\|` with `jax.grad` through a three-species Fokker-Planck solve to push C6+ outward; prints the temperature-screening coefficient. Needs only DKX | 258 s |
| [`ambipolar_bootstrap_dkx.py`](ambipolar_bootstrap_dkx.py) | the same traced row at the ambipolar `E_r` of a rotating-ellipse equilibrium, with its implicit Jacobian checked against central differences | tens of minutes |

## The kinetic bootstrap row

The row is traced (boundary -> VMEX -> `booz_xform_jax` -> DKX), so VMEX's
implicit Jacobian carries it. Adding it to any other `vmex` optimization
script is one import and one tuple:

```python
from dkx.bootstrap import KineticBootstrapMismatch

kinetic = KineticBootstrapMismatch(profiles, surfaces=[0.25, 0.5, 0.75])
objective_function_terms.append((kinetic, 0.0, 1.0))
```

`profiles` is the same `vmex.core.bootstrap.KineticProfiles` the Redl term
takes, so both models describe one plasma, and the residual is Redl's
normalized mismatch, so the weights compare. The default collision operator
is pitch-angle scattering, which has no momentum restoration and overestimates
`<j.B>`; `collision_operator=0` is Fokker-Planck.

At the committed parameters (three kinetic surfaces, `11 x 11 x 16 x 5`,
modes 1 then 2, ten evaluations each) one run took 14 minutes: objective
1.70 -> 0.0029, quasisymmetry 6.7e-2 -> 3.3e-3, and the DKX mismatch `f_boot`
8.2e-3 -> 8.1e-5 on the `ns = 101` re-solve. The optimized equilibrium carries
the pitch-angle-scattering current, 1.5-1.6 times Redl's at `s = 0.25-0.75`:
the operator's known excess, not a physical difference.
The re-solve refines the equilibrium only: `f_boot` is still on the coarse kinetic
grid. On three finer kinetic grids, with that equilibrium fixed, it is 4.3e-5 to
4.6e-5; each of them missed the requested tolerance on at least one surface, so this
is a diagnostic and not a converged value.

![Bootstrap current before and after](../../docs/_static/figures/readme/QA_optimization_bootstrap_dkx.png)

## Moved or removed

The finite-beta VMEC-to-kinetic-profiles driver and the proxy-objective and
promotion-audit scripts for completed `dkx scan-er` runs take command-line
arguments, so they now live in `tools/optimization/`. The `optimize_` family of
shape-optimization scripts, their shared objectives module and the QH and QI pairings were
removed. Their gradient workflow is in tutorials 14 and 15 and the impurity
script above; the differentiable ambipolar root behind the electron-root
optimization is `ambipolar_bootstrap_dkx.py` and `dkx.er`. The old scripts are
in the git history.
