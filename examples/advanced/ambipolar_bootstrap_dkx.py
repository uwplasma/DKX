#!/usr/bin/env python
"""Bootstrap current of a VMEX equilibrium at its ambipolar E_r, and the derivative of that row.

``KineticBootstrapMismatch(ambipolar=True)`` is the traced DKX bootstrap row of
``QA_optimization_bootstrap_dkx.py`` with the radial electric field solved for
inside it: on every kinetic surface a damped Newton iteration, warm-started at the
previous root so it stays on the ion branch, finds the E_r where the radial
current vanishes, and <j.B> is read there.  The derivative through the root is
the implicit-function theorem, j_p - j_E J_p / J_E, from one adjoint solve per
surface, so VMEX's implicit Jacobian carries it.

This script solves a finite-beta rotating-ellipse equilibrium, finds the roots
with ``roots()`` and asserts that every surface converged with a slope dJ_r/dE_r
clear of zero (a nearly omnigenous field has none, which is why the ellipse is
strong), and prints, per kinetic surface, the ambipolar E_r and <j.B> against the E_r = 0 value and
Redl's.  It then compares the Jacobian row of the ambipolar current with
central finite differences of the same row along boundary coefficients, each
difference point a full VMEX re-solve.  Finally it writes a figure and a CSV.

The grid is for demonstration.  The check shows that the Jacobian matches the discrete
equations, not that the derivative is converged: from MPOL = 5, NS = 13 to MPOL = 7, NS = 51
it changes by about 50 %, with the two surfaces moving by up to 0.04 in s.

The Redl column is the tokamak formula with helicity 0, shown for contrast and not as a
check.  At this strongly shaped equilibrium (iota = 1.3 from the vacuum shaping, f_t 0.4-0.5)
it has the opposite sign to DKX, at E_r = 0 as well as at the ambipolar root.  That is the
formula leaving its range, not a sign error: with SEED_PERTURBATION = 0.01 (near-axisymmetric,
iota = -0.2) the same code gives DKX 0.68 / 0.84 and Redl 0.63 / 0.52 MA T/m^2 at E_r = 0,
the same sign (tests/test_examples_bootstrap_dkx.py pins this).

Needs vmex >= 0.17 and booz_xform_jax.

Run:              python examples/advanced/ambipolar_bootstrap_dkx.py
Runtime:          about four minutes on a CPU laptop; the log prints cold and warm times.
"""

import time
from dataclasses import replace
from pathlib import Path

import jax
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import vmex as vj  # noqa: E402
from vmex import optimize as opt  # noqa: E402
from vmex.core.bootstrap import (ELEMENTARY_CHARGE, KineticProfiles,  # noqa: E402
                                 j_dot_B_redl, redl_geometry_from_state, self_consistent_bootstrap)

from dkx.bootstrap import KineticBootstrapMismatch  # noqa: E402

# Number of field periods, and the seed deck the boundary is shaped from:
NFP = 2
INPUT_FILE = Path(__file__).resolve().parents[1] / "data" / f"input.minimal_seed_nfp{NFP}"

# Rotating-ellipse amplitude added to the circular seed, and the beta the
# Landreman-Buller-Drevlak profiles (ne = n0 (1 - s^5), Te = Ti = T0 (1 - s))
# are calibrated to:
SEED_PERTURBATION = 0.12
TARGET_BETA = 0.015

# Kinetic surfaces and grid (None keeps the ambipolar default), the first guess
# of the ion-root E_r [kV/m], the Newton tolerance on E_r [kV/m], and the smallest
# |dJ_r/dE_r| (slope of the radial current at the root) accepted as a real root; a
# nearly omnigenous field has J_r flat in E_r and no reliable root:
KINETIC_SURFACES = (0.3, 0.6)
KINETIC_RESOLUTION = None
ER_INITIAL = -2.0
ER_TOLERANCE = 0.05
MIN_ROOT_SLOPE = 1e-7

# Derivative check: boundary coefficients varied, central step in metres (a=0.07 m, and
# 5e-4 already leaves the linear range), and
# the relative agreement required of the implicit Jacobian:
CHECK_DOFS = ("RBC(0,1)", "ZBS(-1,1)")
FD_STEP = 2e-5
FD_TOLERANCE = 0.05

# Equilibrium resolution and radial grid, and the Redl Picard loop that gives the
# equilibrium its self-consistent bootstrap current (its rotational transform):
MPOL = 5
NS = 25
PICARD_ITERATIONS = 8

# Every output file name starts with this:
OUTPUT_NAME = "ambipolar_bootstrap_dkx"

###############################################################################
# End of input parameters.
###############################################################################

### Set up the equilibrium ####################################################

inp = vj.VmecInput.from_file(INPUT_FILE)
rbc, zbs = inp.rbc.copy(), inp.zbs.copy()
rbc[inp.ntor - 1, 1], zbs[inp.ntor - 1, 1] = -SEED_PERTURBATION, SEED_PERTURBATION
n0 = 3.0e20 * (TARGET_BETA / 0.05) ** (1 / 3)
T0 = 15.0e3 * (TARGET_BETA / 0.05) ** (2 / 3)
am = np.zeros(21)
am[[0, 1, 5, 6]] = [1.0, -1.0, -1.0, 1.0]       # (1 - s)(1 - s^5)
ac = np.zeros(21)
ac[0] = 1.0
inp = replace(inp, rbc=rbc, zbs=zbs, delt=0.5, pmass_type="power_series", am=am,
              pres_scale=2 * ELEMENTARY_CHARGE * n0 * T0, ncurr=1, pcurr_type="power_series",
              ac=ac, curtor=0.0)
inp = inp.change_resolution(mpol=MPOL, ntor=MPOL, ntheta=2 * MPOL + 6, nzeta=2 * MPOL + 4)
inp = replace(inp, ns_array=np.array([NS]), ftol_array=np.array([1e-14]),
              niter_array=np.array([20000]))
print(f"VMEX seed: compiling and solving on {jax.devices()[0]}")
equilibrium = opt.solve_equilibrium(inp)
print("VMEX seed: solve complete")
scale = TARGET_BETA / float(equilibrium.wout.betatotal)
n0, T0 = n0 * scale ** (1 / 3), T0 * scale ** (2 / 3)
inp = replace(inp, pres_scale=inp.pres_scale * scale)
profiles = KineticProfiles(n0 * np.array([1, 0, 0, 0, 0, -1.0]), T0 * np.array([1, -1.0]),
                           T0 * np.array([1, -1.0]))
print(f"Redl seed: starting up to {PICARD_ITERATIONS} current-profile iterations")
picard = self_consistent_bootstrap(inp, profiles, 0, n_iter=PICARD_ITERATIONS, tol=1e-3, degree=5,
                                   s_eval=np.linspace(0.1, 0.9, 8), verbose=True)
inp, equilibrium = picard.input, picard.equilibrium
minor_radius = float(equilibrium.wout.Aminor_p)
print(f"beta = {float(equilibrium.wout.betatotal):.3%}, a = {minor_radius:.3f} m, "
      f"n0 = {n0:.2e} m^-3, T0 = {T0:.0f} eV")

### Evaluate the kinetic row at E_r = 0 and at the ambipolar root #############

def kinetic_row(**options):
    return KineticBootstrapMismatch(
        profiles, KINETIC_SURFACES, mismatch=False, resolution=KINETIC_RESOLUTION,
        spectral_angles=True, minor_radius=minor_radius, **options)


zero_er = kinetic_row()
ambipolar = kinetic_row(ambipolar=True, er_initial=ER_INITIAL, er_tol=ER_TOLERANCE)
print(f"DKX: compiling and searching for ambipolar roots at s={KINETIC_SURFACES} with auto routing")
clock = time.perf_counter()
roots = ambipolar.roots(equilibrium.state, equilibrium.runtime)
er, root_slope = np.asarray(roots[0]), np.asarray(roots[1])
print(f"ambipolar roots: {time.perf_counter() - clock:.0f} s (compilation and execution)")
assert ambipolar.unconverged == 0, "the root search did not converge on every surface"
assert np.all(np.isfinite(er)) and np.all(np.abs(root_slope) > MIN_ROOT_SLOPE), (
    f"no reliable ambipolar root: E_r = {er} kV/m, dJ_r/dE_r = {root_slope}")
for surface, field in zip(KINETIC_SURFACES, er):
    print(f"Ambipolar search at s={surface:g}: E_r = {field:+.2f} kV/m")
print("DKX E_r = 0 row: compiling and solving")
clock = time.perf_counter()
s, _, j_zero = zero_er.current_profiles(equilibrium.state, equilibrium.runtime)
jax.block_until_ready(j_zero)
print(f"E_r = 0 row: {time.perf_counter() - clock:.0f} s (compilation and execution)")
print("DKX ambipolar row: compiling and solving")
clock = time.perf_counter()
_, _, j_amb = ambipolar.current_profiles(equilibrium.state, equilibrium.runtime, roots)
jax.block_until_ready(j_amb)
print(f"ambipolar row: {time.perf_counter() - clock:.0f} s (compilation and execution)")
print("DKX ambipolar row: starting the warm solve")
clock = time.perf_counter()
jax.block_until_ready(ambipolar.current_profiles(equilibrium.state, equilibrium.runtime, roots))
print(f"ambipolar row: {time.perf_counter() - clock:.1f} s (warm)")
geometry = redl_geometry_from_state(equilibrium.state, equilibrium.runtime, surfaces=np.asarray(s))
j_redl = j_dot_B_redl(profiles, geometry, 0)[0]
s, j_zero, j_amb, j_redl = (np.asarray(v) for v in (s, j_zero, j_amb, j_redl))
for row in zip(s, er, root_slope, j_zero / 1e6, j_amb / 1e6, j_redl / 1e6):
    print(f"s = {row[0]:.3f}: ambipolar E_r = {row[1]:+.2f} kV/m (dJ_r/dE_r = {row[2]:+.1e}); "
          f"<j.B> [MA T/m^2] E_r = 0: {row[3]:+.4f}, ambipolar: {row[4]:+.4f}, "
          f"Redl (tokamak formula, not valid at this shaping): {row[5]:+.4f}")

### Check the derivative against finite differences ###########################

problem = opt.VmecProblem.from_tuples(inp, [(ambipolar, 0.0, 1.0)], max_mode=1)
names = list(problem.dof_names)
print("DKX implicit Jacobian: compiling and evaluating")
clock = time.perf_counter()
jacobian = np.asarray(problem.residual_jac(problem.x0))
print(f"Jacobian row: {time.perf_counter() - clock:.0f} s (compilation and execution)")
for name in CHECK_DOFS:
    k = names.index(name)
    step = np.zeros_like(problem.x0)
    step[k] = FD_STEP
    print(f"{name}: starting two finite-difference solves")
    central = (problem.residual(problem.x0 + step) - problem.residual(problem.x0 - step)) / (2 * FD_STEP)
    error = np.linalg.norm(jacobian[:, k] - central) / np.linalg.norm(central)
    print(f"d<j.B>/d{name}: implicit {jacobian[:, k].tolist()}, "
          f"finite differences {central.tolist()} A T/m^2 per m, relative error {error:.1%}")
    assert error < FD_TOLERANCE, f"{name}: the implicit Jacobian disagrees with differences"

### Print, plot and save ######################################################

figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
left.plot(s, j_zero / 1e6, "o:", label=r"DKX, $E_r = 0$")
left.plot(s, j_amb / 1e6, "o-", label=r"DKX, ambipolar $E_r$")
left.plot(s, j_redl / 1e6, "k--", label="Redl (tokamak formula, not valid here)")
left.set(xlabel=r"$s$", ylabel=r"$\langle j\cdot B\rangle$ [MA T/m$^2$]", title="bootstrap current")
left.legend(frameon=False, fontsize=8)
right.plot(s, er, "o-")
right.set(xlabel=r"$s$", ylabel=r"ambipolar $E_r$ [kV/m]", title="ion root")
figure_path = f"{OUTPUT_NAME}.png"
figure.savefig(figure_path, dpi=120)
csv_path = f"{OUTPUT_NAME}.csv"
np.savetxt(csv_path, np.column_stack([s, er, j_zero, j_amb, j_redl]), delimiter=",",
           header="s,Er_kV_per_m,jB_Er0,jB_ambipolar,jB_redl", comments="")
print(f"Wrote {figure_path}\nWrote {csv_path}")
