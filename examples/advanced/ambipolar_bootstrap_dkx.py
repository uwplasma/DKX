#!/usr/bin/env python
"""Bootstrap current of a VMEX equilibrium at its ambipolar E_r and its implicit derivative.

Evaluates ``KineticBootstrapMismatch(ambipolar=True)`` on a finite-beta
rotating-ellipse equilibrium, compares ``<j.B>`` at ``E_r = 0``, at the
ambipolar ion root, and against Redl's tokamak formula, checks the implicit
Jacobian against central finite differences, and writes a figure and CSV.

For the ambipolar root alone from the CLI, see ../tutorials/08_ambipolar_er.toml.
Needs vmex and booz_xform_jax >= 0.4.

Run:              python examples/advanced/ambipolar_bootstrap_dkx.py
Runtime:          about four minutes on a CPU laptop; the log prints cold and warm times.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np

import vmex as vj
from vmex import optimize as opt
from vmex.core.bootstrap import KineticProfiles, self_consistent_bootstrap

from dkx.bootstrap import (
    KineticBootstrapMismatch,
    calibrate_lbd_equilibrium,
    check_bootstrap_jacobian_fd,
    evaluate_ambipolar_bootstrap,
    plot_ambipolar_bootstrap_summary,
)

# Seed equilibrium and Landreman-Buller-Drevlak beta target:
NFP = 2
INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / f"input.minimal_seed_nfp{NFP}"
SEED_PERTURBATION = 0.12
TARGET_BETA = 0.015

# Kinetic surfaces, ambipolar Newton controls, and root-slope floor:
KINETIC_SURFACES = (0.3, 0.6)
KINETIC_RESOLUTION = None
ER_INITIAL = -2.0
ER_TOLERANCE = 0.05
MIN_ROOT_SLOPE = 1e-7

# Derivative check (central finite differences along boundary coefficients):
CHECK_DOFS = ("RBC(0,1)", "ZBS(-1,1)")
FD_STEP = 2e-5
FD_TOLERANCE = 0.05

# Equilibrium resolution and Redl Picard seed:
MPOL = 5
NS = 25
PICARD_ITERATIONS = 8
OUTPUT_NAME = "ambipolar_bootstrap_dkx"

###############################################################################
# End of input parameters.
###############################################################################

### Set up the equilibrium ####################################################

inp = vj.VmecInput.from_file(INPUT_FILE)
rbc, zbs = inp.rbc.copy(), inp.zbs.copy()
rbc[inp.ntor - 1, 1], zbs[inp.ntor - 1, 1] = -SEED_PERTURBATION, SEED_PERTURBATION
inp = replace(inp, rbc=rbc, zbs=zbs).change_resolution(
    mpol=MPOL, ntor=MPOL, ntheta=2 * MPOL + 6, nzeta=2 * MPOL + 4
)
inp = replace(inp, ns_array=np.array([NS]), ftol_array=np.array([1e-14]), niter_array=np.array([20000]))
inp, n0, T0 = calibrate_lbd_equilibrium(inp, TARGET_BETA)
profiles = KineticProfiles(
    n0 * np.array([1, 0, 0, 0, 0, -1.0]), T0 * np.array([1, -1.0]), T0 * np.array([1, -1.0])
)
print(f"Redl seed: starting up to {PICARD_ITERATIONS} current-profile iterations")
picard = self_consistent_bootstrap(
    inp, profiles, 0, n_iter=PICARD_ITERATIONS, tol=1e-3, degree=5,
    s_eval=np.linspace(0.1, 0.9, 8), verbose=True,
)
inp, equilibrium = picard.input, picard.equilibrium
minor_radius = float(equilibrium.wout.Aminor_p)
print(
    f"beta = {float(equilibrium.wout.betatotal):.3%}, a = {minor_radius:.3f} m, "
    f"n0 = {n0:.2e} m^-3, T0 = {T0:.0f} eV"
)

### Evaluate the kinetic row at E_r = 0 and at the ambipolar root #############

zero_er = KineticBootstrapMismatch(
    profiles, KINETIC_SURFACES, mismatch=False, resolution=KINETIC_RESOLUTION,
    minor_radius=minor_radius,
)
ambipolar = KineticBootstrapMismatch(
    profiles, KINETIC_SURFACES, mismatch=False, resolution=KINETIC_RESOLUTION,
    minor_radius=minor_radius, ambipolar=True, er_initial=ER_INITIAL, er_tol=ER_TOLERANCE,
)
summary = evaluate_ambipolar_bootstrap(
    equilibrium, zero_er, ambipolar, profiles, min_root_slope=MIN_ROOT_SLOPE,
)

### Check the derivative against finite differences ###########################

problem = opt.VmecProblem.from_tuples(inp, [(ambipolar, 0.0, 1.0)], max_mode=1)
check_bootstrap_jacobian_fd(problem, CHECK_DOFS, step=FD_STEP, tolerance=FD_TOLERANCE)

### Print, plot and save ######################################################

plot_ambipolar_bootstrap_summary(f"{OUTPUT_NAME}.png", f"{OUTPUT_NAME}.csv", summary)
