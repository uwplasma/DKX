"""Tutorial 22 -- DKX against MONKES on W7-X EIM, run live, with a geometry gradient.

MONKES (Escoto et al., Nucl. Fusion 64, 076030 (2024)) solves the monoenergetic
drift-kinetic equation from a DKES input file.  ``validation/inputs/
w7x_eim_dkes_mdke.input.namelist`` is the DKES input of MONKES's W7-X EIM example
(``examples/W7X-EIM/dkes_input``, commit add6c3f) written as a SFINCS
``geometryScheme = 13`` deck: ``boozer_bmnc(m, n) = borbi(n, m)``, ``iota =
chip/psip``, ``GHat = -bzeta``.  That is the route for any code that prints a
Boozer |B| spectrum and the flux functions of one surface.  A TOML case cannot
hold the spectrum inline (``dkx convert`` refuses scheme 13): write it to a
Boozer ``.bc`` file and read that as ``05_boozer_geometry.toml`` does.

DKX runs the deck at (Ntheta, Nzeta, Nxi) = (15, 31, 40) for nu/v = 0.1 and
0.01 1/m and E_r/v = 0 and 3e-4 V s/m^2, maps MONKES's raw DKES-scaled rows of
the same input (its own run at (31, 61, 160), copied from
``tests/test_monoenergetic_database.py``) to DKX's D* with ``dkes_to_beidler``,
and prints both with the relative difference.  Then ``jax.grad`` gives dD11*/dA,
where A scales every |B| harmonic except B00 (A = 1 is W7-X EIM), checked
against a central difference.

Run:              python examples/tutorials/22_monkes_comparison.py
Runtime:          about 30 s of CPU time on an Apple M4 laptop, compilation included.
"""

# 1. Imports
import re
import sys
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from dkx.drift_kinetic import kinetic_operator_from_namelist
from dkx.inputs import read_sfincs_input
from dkx.magnetic_geometry import FluxSurfaceGeometry
from dkx.monoenergetic import monoenergetic_database, monoenergetic_database_from_operator
from dkx.workflows.geometry_adapters import BOOZER_SURFACE_GEOMETRY_LEAVES

# 2. Input parameters
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "examples" / "output" / Path(__file__).stem
DECK = ROOT / "validation" / "inputs" / "w7x_eim_dkes_mdke.input.namelist"
GRID = {"Ntheta": 15, "Nzeta": 31, "Nxi": 40}  # DKX grid; the deck holds MONKES's (31, 61, 160)
NU_OVER_V = (0.1, 0.01)  # 1/m
ER_OVER_V = (0.0, 3e-4)  # V s/m^2
# DKES input values: bzeta, chip/psip, borbi(0,0), psip; nuD(x0 = 1) of DKX's monoenergetic node.
G_HAT, IOTA, B0, PSI_P, NU_D_X0 = 14.0876, 0.4512 / 0.5237, 2.4311, 0.5237, 0.8360276804879032
# MONKES add6c3f, W7-X EIM dkes_input database: (nu/v, E_r/v) -> raw D11, D31, D13, D33, D33_Spitzer.
MONKES = {
    (0.1, 0.0): (8.203825856789445e-03, -6.314388928966534e-03, 6.314388928967790e-03,
                 6.540004603642041e00, 6.628557164949894e00),
    (0.01, 0.0): (3.404582820706755e-03, -3.962755023427194e-02, 3.962755023427266e-02,
                  5.800868190595923e01, 6.628557164949895e01),
    (0.1, 3e-4): (8.183057468135210e-03, -6.314454782073748e-03, 6.314454782074902e-03,
                  6.540004638617009e00, 6.628557164949894e00),
    (0.01, 3e-4): (3.404803761412895e-03, -3.962835731974645e-02, 3.962835731974804e-02,
                   5.800881358244631e01, 6.628557164949895e01),
}
FD_STEP = 1.0e-3  # central-difference step in A
N_PERIODS = 5  # Nperiods of the deck
sys.path.insert(0, str(ROOT))  # the D* conversions below are the tested ones in tools/release
from tools.release.artifacts import dkes_to_beidler, e_star_for_er_over_v  # noqa: E402

# 3. Run
OUT.mkdir(parents=True, exist_ok=True)
deck = DECK.read_text()
for key, value in GRID.items():
    deck = re.sub(rf"(?m)^(\s*{key}\s*=).*$", rf"\g<1> {value}", deck)
deck = deck.replace("&otherNumericalParameters", "&otherNumericalParameters\n  thetaDerivativeScheme = 0\n"
                    "  zetaDerivativeScheme = 0")  # spectral angles, the monoenergetic default, made explicit
path = OUT / "w7x_eim.input.namelist"
path.write_text(deck)
nu_prime = [G_HAT / B0 / NU_D_X0 * nu for nu in NU_OVER_V]  # nuPrime = |G + iota I| / B0 (nu/v) / nuD(x0)
e_star = [e_star_for_er_over_v(er, g_hat=G_HAT, iota=IOTA, b0_over_bbar=B0, psi_p=PSI_P) for er in ER_OVER_V]
print("DKX monoenergetic scan (includes compilation)")
db = monoenergetic_database(path, nu_prime, e_star, emit=print)
rows = []  # (nu/v, E_r/v, coefficient, DKX, MONKES)
for (i, nu), (j, er) in ((a, b) for a in enumerate(NU_OVER_V) for b in enumerate(ER_OVER_V)):
    d11, d31, d13, d33, spitzer = MONKES[nu, er]
    ref = dkes_to_beidler(d11=d11, d31=d31, d13=d13, d33=d33, d33_spitzer=spitzer, nu_over_v=nu, g_hat=G_HAT,
                          iota=IOTA, b0_over_bbar=B0, r_hat=db.r_hat, raw_b0_over_bbar=B0, psi_p=PSI_P)
    rows += [(nu, er, c, float(getattr(db, c.lower().replace("*", "_star"))[i, j]), ref[c.replace("*", "_star")])
             for c in ("D11*", "D31*", "D33*")]

print("jax.grad of D11* with respect to the |B| harmonics (nu/v = 0.01, E_r = 0)")
namelist = read_sfincs_input(path)
operator = kinetic_operator_from_namelist(namelist)
spectrum = namelist.indexed["geometryparameters"]["BOOZER_BMNC"]  # {(m, n): B_mn}
m, n = (jnp.asarray([key[i] for key in spectrum]) for i in (0, 1))
amplitudes = jnp.asarray(list(spectrum.values()))
theta = jnp.linspace(0, 2 * jnp.pi, operator.n_theta, endpoint=False)
zeta = jnp.linspace(0, 2 * jnp.pi / N_PERIODS, operator.n_zeta, endpoint=False)


def d11_star(scale):
    """D11* at nu/v = 0.01, E_r = 0, with every |B| harmonic except B00 multiplied by ``scale``."""
    bmnc = jnp.where((m == 0) & (n == 0), 1.0, scale) * amplitudes
    surface = FluxSurfaceGeometry.from_fourier(theta=theta, zeta=zeta, bmnc=bmnc, m=m, n=n, n_periods=N_PERIODS,
                                               iota=db.iota, g_hat=db.g_hat, i_hat=db.i_hat)
    leaves = {name: getattr(surface, name) for name in BOOZER_SURFACE_GEOMETRY_LEAVES}
    leaves["fsab_hat2"] = surface.fsab_hat2(theta_weights=operator.theta_weights, zeta_weights=operator.zeta_weights)
    return monoenergetic_database_from_operator(
        replace(operator, **leaves), nu_prime[1:], (0.0,), g_hat=db.g_hat, i_hat=db.i_hat, iota=db.iota,
        b0_over_bbar=db.b0_over_bbar, r_hat=db.r_hat, differentiable=True).d11_star[0, 0]


value, gradient = (float(v) for v in jax.value_and_grad(d11_star)(1.0))
fd = float(d11_star(1.0 + FD_STEP) - d11_star(1.0 - FD_STEP)) / (2 * FD_STEP)

# 4. Plot, save and print
np.savez(OUT / "monkes_comparison.npz", rows=np.array([r[:2] + r[3:] for r in rows]),
         coefficients=[r[2] for r in rows], gradient=gradient, fd=fd)
print(f"\nsaved {OUT / 'monkes_comparison.npz'}")
print("\n=== Summary ===")
print("  reference: MONKES add6c3f, W7-X EIM dkes_input database, s = 0.2 (raw rows in the script)")
print(f"  {'nu/v':>6} {'E_r/v':>6} {'coef':<5} {'DKX':>13} {'MONKES':>13} {'rel. diff':>9}")
for nu, er, coef, mine, ref in rows:
    print(f"  {nu:>6g} {er:>6g} {coef:<5} {mine:>13.6e} {ref:>13.6e} {abs(mine / ref - 1):>9.1e}")
worst = max(abs(r[3] / r[4] - 1) for r in rows)
print(f"  largest relative difference {worst:.1e} (DKX at {GRID['Ntheta']}x{GRID['Nzeta']}x{GRID['Nxi']},"
      f" MONKES at 31x61x160); within 2e-4 of MONKES: {worst <= 2e-4}")
print(f"  D11* at A = 1 from the traced geometry {value:.6e} (scan value {float(db.d11_star[1, 0]):.6e})")
relative = abs(gradient - fd) / abs(fd)
print(f"  dD11*/dA: jax.grad {gradient:+.6e}  central difference {fd:+.6e}  relative difference {relative:.1e}")
print(f"  jax.grad matches the central difference to 1e-5: {relative < 1e-5}")
