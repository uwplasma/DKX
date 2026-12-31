#!/usr/bin/env python
"""Optimize a finite-beta QA boundary against a self-consistent kinetic bootstrap current.

Swaps VMEX's analytic Redl bootstrap row for DKX's traced drift-kinetic
``KineticBootstrapMismatch`` row so VMEX's implicit Jacobian differentiates
boundary -> VMEX -> booz_xform_jax -> DKX end to end.  ``BOOTSTRAP_MODEL``
selects ``"dkx"``, ``"redl"``, or ``"both"``.  The profiles follow the
Landreman-Buller-Drevlak forms ``ne = n0 (1 - s^5)`` and ``Te = Ti = T0 (1 - s)``
at ``E_r = 0``, with pitch-angle scattering by default (``COLLISION_OPERATOR = 0``
selects full Fokker-Planck) and finite-difference angle derivatives.

Needs vmex and booz_xform_jax >= 0.4.

For a CLI profile on a fixed two-period QA seed, see
``../tutorials/04_vmec_geometry.toml``. Run tutorial 04 first to unpack the
equilibrium. The boundary optimization here uses the VMEX Python API.

Run:              python examples/advanced/QA_optimization_bootstrap_dkx.py
Runtime:          about 14 minutes on four CPU threads, 4.5 GB peak.
"""

import time
from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

import vmex as vj
from vmex import optimize as opt
from vmex.core.bootstrap import KineticProfiles, RedlBootstrapMismatch, self_consistent_bootstrap

from dkx.bootstrap import (
    calibrate_lbd_equilibrium,
    edge_weighted_stability_profile,
    plot_bootstrap_optimization_summary,
)
from dkx.bootstrap import KineticBootstrapMismatch

# Seed equilibrium and target beta:
NFP = 2
INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / f"input.minimal_seed_nfp{NFP}"
SEED_MINOR_RADIUS, SEED_PERTURBATION = 0.20, 0.10
TARGET_BETA = 0.025
BETA_WEIGHT = 1.0 / TARGET_BETA**2

# Flux surfaces and bootstrap model ("dkx", "redl", or "both"):
SURFACES = np.linspace(0.1, 0.9, 8)
BOOTSTRAP_MODEL = "dkx"
KINETIC_SURFACES = [0.25, 0.5, 0.75]
KINETIC_RESOLUTION = {"Ntheta": 11, "Nzeta": 11, "Nxi": 16, "NL": 4, "Nx": 5}
COLLISION_OPERATOR = 1  # 1 pitch-angle scattering, 0 Fokker-Planck
BOOTSTRAP_WEIGHT = 1.0

# Multi-stage mode ladder and targets:
MAX_MODES, MAX_NFEV, N_CURRENT_SPLINE = [1, 2], [10, 10], [6, 6]
ASPECT_TARGET, IOTA_FLOOR = 6.0, 0.42
STABILITY_WEIGHT, EDGE_WEIGHT_FACTOR, STABILITY_MIN_S = 1.0e-6, 10.0, 0.2

# Redl Picard seed and step control:
PICARD_ITERATIONS, PICARD_TOLERANCE, REDL_N_LAMBDA = 8, 1e-3, 32
PARAMETER_STEP, CURRENT_PARAMETER_STEP, MAX_PARAMETER_CHANGE = 0.02, 0.05, 10.0
VARY_MAJOR_RADIUS, MINIMUM_MPOL = False, 5

# High-resolution verification solve and output names:
FINAL_NS, FINAL_FTOL, FINAL_NITER = 101, 1e-14, 8000
OUTPUT_NAME = "QA_bootstrap_dkx_optimized"
CURRENT_FIGURE = "QA_bootstrap_dkx_current.png"

###############################################################################
# End of input parameters.
###############################################################################

### Set up the equilibrium ####################################################

inp = vj.VmecInput.from_file(INPUT_FILE)
rbc, zbs = inp.rbc.copy(), inp.zbs.copy()
rbc[inp.ntor, 1] = zbs[inp.ntor, 1] = SEED_MINOR_RADIUS
rbc[inp.ntor + 1, 1], zbs[inp.ntor + 1, 1] = SEED_PERTURBATION, -SEED_PERTURBATION
inp, n0, T0 = calibrate_lbd_equilibrium(replace(inp, rbc=rbc, zbs=zbs), TARGET_BETA)
profiles = KineticProfiles(
    n0 * np.array([1, 0, 0, 0, 0, -1]), T0 * np.array([1, -1]), T0 * np.array([1, -1])
)
print(f"Redl seed: starting up to {PICARD_ITERATIONS} current-profile iterations")
picard = self_consistent_bootstrap(
    inp, profiles, 0, n_iter=PICARD_ITERATIONS, tol=PICARD_TOLERANCE,
    degree=N_CURRENT_SPLINE[0] - 1, s_eval=SURFACES, verbose=True,
)
inp, equilibrium = picard.input, picard.equilibrium
print("Redl seed: current-profile solve complete")
seed_equilibrium = equilibrium

### Set up the objective ######################################################

def iota_floor(eq_state, ctx):
    return jnp.maximum(IOTA_FLOOR - opt.min_abs_iota(eq_state, ctx), 0.0)


stability_weights = edge_weighted_stability_profile(
    int(inp.ns_array[-1]),
    min_s=STABILITY_MIN_S,
    weight=STABILITY_WEIGHT,
    edge_factor=EDGE_WEIGHT_FACTOR,
)
bootstrap = RedlBootstrapMismatch(profiles, helicity_n=0, surfaces=SURFACES, n_lambda=REDL_N_LAMBDA)
kinetic = KineticBootstrapMismatch(profiles, surfaces=KINETIC_SURFACES,
                                   resolution=KINETIC_RESOLUTION, spectral_angles=False,
                                   collision_operator=COLLISION_OPERATOR)
bootstrap_terms = {
    "redl": [(bootstrap, 0.0, BOOTSTRAP_WEIGHT)],
    "dkx": [(kinetic, 0.0, BOOTSTRAP_WEIGHT)],
}
bootstrap_terms["both"] = bootstrap_terms["redl"] + bootstrap_terms["dkx"]
qs = opt.QuasisymmetryRatioResidual(SURFACES, helicity_m=1, helicity_n=0)
objective_function_terms = [
    (qs, 0.0, 1.0), *bootstrap_terms[BOOTSTRAP_MODEL],
    (opt.aspect_ratio, ASPECT_TARGET, 1.0),
    (iota_floor, 0.0, 10.0),
    (opt.volume_average_beta, TARGET_BETA, BETA_WEIGHT),
    (opt.mercier_stability_residual, 0.0, stability_weights),
    (opt.glasser_stability_residual, 0.0, stability_weights),
]
report = opt.EquilibriumReporter(
    ("QS", qs.total, ".4e"), ("f_boot Redl", bootstrap.total, ".4e"),
    ("f_boot DKX", kinetic.total, ".4e"), ("beta", opt.volume_average_beta, ".3%"),
    ("aspect", opt.aspect_ratio, ".3f"), ("min |iota|", opt.min_abs_iota, ".3f"),
    ("min DMerc", lambda s, c: opt.d_merc_state(s, c)[2:-1].min(), ".2e"),
    ("max DR", lambda s, c: opt.glasser_d_r_state(s, c)[2:-1].max(), ".2e"),
)
monitor = opt.OptimizationMonitor()

### Run the optimization ######################################################

clock = time.perf_counter()
report("self-consistent seed", equilibrium)
costs = []
for max_mode, max_nfev, n_spline in zip(MAX_MODES, MAX_NFEV, N_CURRENT_SPLINE):
    print(f"\n===== QA bootstrap stage ({BOOTSTRAP_MODEL}), max_mode = {max_mode} =====")
    mpol = max(max_mode + 2, MINIMUM_MPOL)
    inp = inp.change_resolution(mpol=mpol, ntor=mpol, ntheta=2 * mpol + 6, nzeta=2 * mpol + 4)
    inp = opt.resample_current_profile(inp, n_spline)
    problem = opt.VmecProblem.from_tuples(
        inp, objective_function_terms, max_mode=max_mode, current_dofs=n_spline - 1,
        vary_major_radius=VARY_MAJOR_RADIUS, use_ess=True, restart_from=equilibrium, progress=True,
    )
    print(f"DOFs: {problem.dof_names}")
    print(f"Compiling and evaluating the {BOOTSTRAP_MODEL} objective and Jacobian")
    monitor.problem = problem
    step = PARAMETER_STEP * problem.scales
    step[-n_spline:] = CURRENT_PARAMETER_STEP
    result = least_squares(
        problem.residual, problem.x0, jac=problem.residual_jac, x_scale=step,
        bounds=(problem.x0 - MAX_PARAMETER_CHANGE * step, problem.x0 + MAX_PARAMETER_CHANGE * step),
        max_nfev=max_nfev, ftol=1e-6, xtol=1e-10, verbose=2, callback=monitor,
    )
    print(f"Mode {max_mode}: optimization stage complete")
    costs += [0.5 * float(np.sum(problem.residual(problem.x0) ** 2)), float(result.cost)]
    inp = problem.input_from_x(result.x)
    equilibrium = problem.equilibrium_from_x(result.x)
    report(f"mode {max_mode}", equilibrium)
optimize_seconds = time.perf_counter() - clock

### Check, print, plot and save ###############################################

final_input = replace(
    inp, ns_array=np.array([FINAL_NS]), ftol_array=np.array([FINAL_FTOL]),
    niter_array=np.array([FINAL_NITER]),
)
print(f"VMEX verification: compiling and solving at {FINAL_NS} radial surfaces")
final_equilibrium = opt.solve_equilibrium(
    final_input, initial_state=equilibrium.solution, verbose=True, raise_on_max_iterations=True,
)
print("VMEX verification: solve complete")
report("final", final_equilibrium)
print(
    f"objective 0.5*|r|^2 per stage (start, end): {np.round(costs, 5).tolist()}; "
    f"optimization wall time {optimize_seconds / 60:.1f} min"
)
print(f"Wrote {final_input.to_indata(f'input.{OUTPUT_NAME}')}")
print(f"Wrote {vj.write_wout(f'wout_{OUTPUT_NAME}.nc', final_equilibrium.wout)}")
print(f"Wrote {monitor.save(f'{OUTPUT_NAME}_objectives.csv')}")
plot_bootstrap_optimization_summary(
    CURRENT_FIGURE, seed_equilibrium, final_equilibrium, bootstrap, kinetic,
    monitor=monitor, initial_cost=costs[0], bootstrap_model=BOOTSTRAP_MODEL,
    collision_operator=COLLISION_OPERATOR, kinetic_surfaces=KINETIC_SURFACES,
)
