"""Tutorial 24 -- derivatives with respect to the magnetic field (SFINCS RHSMode 4 and 5).

``dkx.geometry_sensitivity`` returns the derivatives of the particle and heat
fluxes, parallel flows, radial current and bootstrap current with respect to
the Boozer harmonics B_mn, the currents I and G, and iota.  ``jax.jacrev`` goes
through the implicit solve, so each output costs one transposed solve for any
number of harmonics.  With ``ambipolar=True`` (RHSMode 5) E_r follows the root
of the radial current when the field changes.  Without it (RHSMode 4) E_r is
fixed.  ``dkx.run`` on the deck beside this file writes the same numbers in the
SFINCS datasets (``dBootstrapdLambda``, ``dPhidPsidLambda``, ...).

The bootstrap-current derivatives are compared with central differences of
whole runs, root search included, and with stored SFINCS v3 output.  Then the
time and peak memory are measured against the number of harmonics.  The grid is
small and not converged: this checks derivatives, not physics.

Run:              python examples/tutorials/24_geometry_sensitivity.py
Runtime:          @RT@
"""

# 1. Imports
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import dkx
from dkx.inputs import parse_sfincs_input_text, sfincs_input_from_raw

# 2. Input parameters
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "examples" / "output" / Path(__file__).stem
DECK = Path(__file__).with_suffix(".namelist")
SFINCS = json.loads((ROOT / "tests" / "fixtures" / "sfincs_rhsmode45.json").read_text())["5"]
PARAMETERS = {  # name in the deck: (value in the deck, label)
    "boozer_bmnc(0,0)": (3.089, "$B_{00}$"), "boozer_bmnc(0,1)": (0.1434, "$B_{01}$"),
    "boozer_bmnc(1,0)": (-0.0675, "$B_{10}$"), "boozer_bmnc(1,1)": (-0.0599, "$B_{11}$"),
    "IHat": (-0.3, "$I$"), "GHat": (-17.885, "$G$"), "iota": (0.87, r"$\iota$"),
}  # fmt: skip
MODES = [(0, 0), (0, 1), (1, 0), (1, 1)]  # (m, n) of the four harmonics
STEP = 1e-4  # relative step of the central differences
COUNTS = [1, 4, 16, 64]  # numbers of harmonics timed
MEASURE = """
import resource, sys, time
import dkx
deck, er, count = sys.argv[1:]
case = dkx.run(deck, RHSMode=1, ambipolarSolve=False, Er=float(er)).input
for _ in range(2):  # the second call is reported: compiled code is reused
    start = time.perf_counter()
    dkx.geometry_sensitivity(case, [(m, 1) for m in range(int(count))], outputs=("bootstrapCurrent",), ambipolar=True)
    seconds = time.perf_counter() - start
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)
print(seconds, peak)
"""

# 3. Run
OUT.mkdir(parents=True, exist_ok=True)
print("ambipolar run and its derivatives (RHSMode 5)")
run = dkx.run(DECK, tol=1e-12)
table = dkx.geometry_sensitivity(run.input, MODES, outputs=("bootstrapCurrent",), ambipolar=True, tol=1e-12)
row = table["bootstrapCurrent"]
adjoint = np.array([*row["BHat"], row["IHat"], row["GHat"], row["iota"]])
order = list(zip(SFINCS["ms_sensitivity"], SFINCS["ns_sensitivity"]))
stored = np.asarray(SFINCS["dBootstrapdLambda"])[:, :, 0]
sfincs = np.array([*(stored[order.index(mode), 0] for mode in MODES), *stored[0, 1:]])

print("central differences of whole runs, root search included")
text, central = DECK.read_text().replace("RHSMode = 5", "RHSMode = 1"), []
for name, (value, _) in PARAMETERS.items():
    ends = []
    for factor in (1 + STEP, 1 - STEP):
        start = time.perf_counter()
        deck = text.replace(f"  {name} = {value}\n", f"  {name} = {value * factor!r}\n")
        ends.append(float(np.ravel(dkx.run(sfincs_input_from_raw(parse_sfincs_input_text(deck)), tol=1e-12)
                                   .moments["FSABjHatOverRootFSAB2"])[0]))
        run_seconds = time.perf_counter() - start
    central.append((ends[0] - ends[1]) / (2 * STEP * value))
central = np.array(central)

print("time and peak memory against the number of harmonics")
measured = []
for count in COUNTS:  # a new process each time, because peak memory never goes down within one
    output = subprocess.run([sys.executable, "-c", MEASURE, str(DECK), str(run.input.physics.er), str(count)],
                            capture_output=True, text=True, check=True).stdout
    measured.append([float(word) for word in output.split()[-2:]])
seconds, memory = np.transpose(measured)

# 4. Plot, save and print
np.savez(OUT / "geometry_sensitivity.npz", adjoint=adjoint, central=central, sfincs=sfincs,
         counts=COUNTS, seconds=seconds, memory_GB=memory, run_seconds=run_seconds)
labels, differences = [label for _, label in PARAMETERS.values()], np.array(COUNTS) * 2 * run_seconds
fig, (a, b, c) = plt.subplots(1, 3, figsize=(8.4, 2.5), width_ratios=(1.7, 1, 1), layout="constrained")
a.semilogy(labels, np.abs(adjoint / central - 1), "o", color="#2a78d6", label="central difference")
a.semilogy(labels, np.abs(adjoint / sfincs - 1), "s", color="#eb6834", label="SFINCS v3")
a.set(title="relative difference from DKX", ylim=(1e-10, 1e-2))
a.legend(frameon=False, ncols=2, loc="upper center")
b.loglog(COUNTS, seconds, "o-", color="#2a78d6", label="adjoint")
b.loglog(COUNTS, differences, "--", color="#52514e", label="2N runs (from one run)")
b.set(title="time [s]", xlabel="number of harmonics N")
b.legend(frameon=False)
c.semilogx(COUNTS, memory, "o-", color="#2a78d6")
c.set(title="peak memory [GB]", xlabel="number of harmonics N", ylim=(0, None))
for ax in (a, b, c):
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(OUT / "geometry_sensitivity.png", dpi=200)
print(f"\nsaved {OUT / 'geometry_sensitivity.npz'}\nsaved {OUT / 'geometry_sensitivity.png'}")
print("\n=== Summary ===")
print(f"  ambipolar Er = {run.input.physics.er:+.6f}; derivatives of FSABjHatOverRootFSAB2 along the root")
print(f"  {'parameter':<17} {'DKX':>14} {'central':>14} {'SFINCS':>14}")
for name, *values in zip(PARAMETERS, adjoint, central, sfincs):
    print(f"  {name:<17} " + " ".join(f"{value:>+14.6e}" for value in values))
for reference, values in (("central differences", central), ("SFINCS v3", sfincs)):
    worst = float(np.max(np.abs(adjoint / values - 1)))
    print(f"  largest relative difference from {reference}: {worst:.1e}; within 1e-5: {worst < 1e-5}")
for count, elapsed, peak in zip(COUNTS, seconds, memory):
    print(f"  {count:>3} harmonics: {elapsed:6.2f} s, peak memory {peak:.2f} GB")
