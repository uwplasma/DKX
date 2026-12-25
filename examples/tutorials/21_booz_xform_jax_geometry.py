"""Tutorial 21 -- booz_xform_jax to DKX: a Boozer spectrum made in memory, then differentiated.

Tutorials 04 and 05 read geometry from files.  An optimization loop instead
transforms a VMEC/VMEX equilibrium to Boozer coordinates with ``booz_xform_jax``
and hands DKX the spectrum B_mn, iota, G and I of one surface as arrays.
``kinetic_operator_on_boozer_surface`` puts that surface into a drift-kinetic
operator; it is pure JAX in the amplitudes, so ``jax.grad`` of a transport
quantity returns its derivative with respect to every B_mn in one adjoint solve.

The equilibrium is the shipped VMEX seed wout that ``04_vmec_geometry.toml``
reads from file (here row 6 of the half mesh, s = 0.458).  The script checks the spectrum against the one recorded in
``tests/ref/boozer_route_sign_vmex_seed_nfp2.json`` (booz_xform_jax 0.4.0),
solves the same plasma on the VMEC-file route and on the Boozer route, prints
both <j.B> beside the Redl value, and compares d<j.B>/dB_mn of the largest
harmonic after B00 with a central difference.  The Boozer route needs the signed
psiAHat of ``boozer_route_psi_a_hat`` (handedness) and a template with the
equilibrium's number of field periods (``helicity_n``), which sets d/dzeta.

The plasma is dense and cool on purpose.  From 15 x 15 x 24 x 5 to 17 x 17 x 32 x 5
the VMEC-file <j.B> changes by 25 % with profile amplitudes N0 = 1e19 m^-3 and
T0 = 2 keV, and by 0.3 % with the ones used here.  For your own low-collisionality
case, refine the grid until <j.B> stops moving before you use it.

Needs the optional ``booz_xform_jax`` package (``pip install "dkx[booz]"``).

Run:              python examples/tutorials/21_booz_xform_jax_geometry.py
Runtime:          about 16 s on an Apple M3 Max with 4 threads, compilation included.
"""

# 1. Imports
import json
import lzma
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import netCDF4
import numpy as np
from booz_xform_jax import Booz_xform

import dkx
from dkx.run import profile_moments_from_operator
from dkx.solve import solve
from dkx.units import PARALLEL_CURRENT
from dkx.workflows.geometry_adapters import boozer_route_psi_a_hat, kinetic_operator_on_boozer_surface

# 2. Input parameters
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "examples" / "output" / Path(__file__).stem
WOUT = ROOT / "tests" / "ref" / "wout_vmex_seed_nfp2_ns13.nc.xz"  # shipped VMEX wout (tutorial 04)
RECORD = ROOT / "tests" / "ref" / "boozer_route_sign_vmex_seed_nfp2.json"  # recorded spectrum
ROW = 5  # 0-based half-mesh row of the wout, s = 0.458
MBOZ = NBOZ = 6  # Boozer resolution of the transform
N0, T0 = 8.0e19, 1.0e3  # profile amplitudes, m^-3 and eV: n = N0 (1 - s^5), Te = Ti = T0 (1 - s)
# Redl <j.B> in A T m^-2 from vmex.core.bootstrap.j_dot_B_redl.  A fixed number for
# exactly this ROW, N0 and T0: it does not follow if you edit them.
REDL = 4.539474e6
RESOLUTION = dict(Ntheta=15, Nzeta=15, Nxi=24, NL=4, Nx=5)
FD_STEP = 1.0e-6  # central-difference step in B_mn [T]

# 3. Run
OUT.mkdir(parents=True, exist_ok=True)
record = json.loads(RECORD.read_text())
wout = OUT / WOUT.name.removesuffix(".xz")
with lzma.open(WOUT) as src, open(wout, "wb") as dst:
    shutil.copyfileobj(src, dst)
with netCDF4.Dataset(wout) as nc:
    phi_edge, signgs = float(nc["phi"][-1]), int(nc["signgs"][()])

print("booz_xform_jax: transforming one surface")
booz = Booz_xform()
booz.read_wout(str(wout))
booz.mboz, booz.nboz, booz.compute_surfs, booz.verbose = MBOZ, NBOZ, [ROW], 0
booz.run()
s = float(np.asarray(booz.s_b)[0])
bmnc = jnp.asarray(np.asarray(booz.bmnc_b)[:, 0])
xm, xn, nfp = np.asarray(booz.xm_b), np.asarray(booz.xn_b), int(booz.nfp)
iota, g_hat, i_hat = float(np.asarray(booz.iota)[ROW]), float(booz.Boozer_G[0]), float(booz.Boozer_I[0])

n_hat, t_hat = N0 / 1e20 * (1 - s**5), T0 / 1e3 * (1 - s)
plasma = dict(  # ions and electrons, gradients in d/dpsiN
    inputRadialCoordinate=1, inputRadialCoordinateForGradients=1, psiN_wish=s,
    Zs=[1.0, -1.0], mHats=[1.0, 5.446170214e-4], nHats=[n_hat, n_hat], THats=[t_hat, t_hat],
    dNHatdpsiNs=[-5 * N0 / 1e20 * s**4] * 2, dTHatdpsiNs=[-T0 / 1e3] * 2,
    collisionOperator=1, Delta=4.5694e-3, alpha=1.0, nu_n=8.330e-3, Er=0.0, **RESOLUTION,
)


def bootstrap_current(operator):
    """<j.B> in A T m^-2 from a differentiable solve of every Legendre block."""
    solved = solve(operator, operator.rhs(), method="auto", tol=1e-10, differentiable=True,
                   tier1_keep_lowest=operator.n_xi, emit=None)
    return profile_moments_from_operator(operator, solved.x.reshape(-1))["FSABjHat"].reshape(()) * PARALLEL_CURRENT


print("DKX on the VMEC-file route (geometryScheme 5)")
vmec_route = float(bootstrap_current(dkx.run(geometryScheme=5, equilibriumFile=str(wout), VMECRadialOption=0,
                                   **plasma, emit=None).operator))
psi_a_hat = boozer_route_psi_a_hat(phi_edge, signgs, g_hat + iota * i_hat)
template = dkx.run(geometryScheme=1, helicity_n=nfp, psiAHat=psi_a_hat, aHat=0.1, **plasma, emit=None).operator
boozer_route = jax.jit(lambda amplitudes: bootstrap_current(kinetic_operator_on_boozer_surface(
    template, bmnc_b=amplitudes, ixm_b=xm, ixn_b=xn, nfp=nfp, iota=iota, g_hat=g_hat, i_hat=i_hat)))
print("DKX on the Boozer route: <j.B> and d<j.B>/dB_mn (jax.grad)")
value, gradient = jax.value_and_grad(boozer_route)(bmnc)
k = int(np.argmax(np.abs(np.where((xm == 0) & (xn == 0), 0.0, np.asarray(bmnc)))))  # largest harmonic after B00
step = jnp.zeros_like(bmnc).at[k].set(FD_STEP)
fd = float(boozer_route(bmnc + step) - boozer_route(bmnc - step)) / (2 * FD_STEP)

# 4. Plot, save and print
np.savez(OUT / "booz_xform_jax.npz", bmnc_b=np.asarray(bmnc), xm_b=xm, xn_b=xn, gradient=np.asarray(gradient))
print(f"\nsaved {OUT / 'booz_xform_jax.npz'}")
spectrum_error = float(np.max(np.abs(np.asarray(bmnc) - np.asarray(record["bmnc_b"]))))
print("\n=== Summary ===")
print(f"  surface s={s:.4f}  nfp={nfp}  iota={iota:+.6f}  G={g_hat:.6f}  I={i_hat:.1e}  modes={xm.size}")
print(f"  spectrum vs recorded booz_xform_jax 0.4.0 spectrum: max |dB_mn| = {spectrum_error:.1e} T")
print(f"  <j.B> VMEC-file route {vmec_route:+.4e}  Boozer route {float(value):+.4e} A T m^-2"
      f"  (ratio {float(value) / vmec_route:.3f})")
print(f"  <j.B> Redl formula (stored for the shipped case) {REDL:+.4e} A T m^-2")
print(f"  d<j.B>/dB_mn at (m, n) = ({xm[k]}, {xn[k]}): jax.grad {float(gradient[k]):+.6e}"
      f"  central difference {fd:+.6e}")
relative = abs(float(gradient[k]) - fd) / abs(fd)
print(f"  relative difference {relative:.1e}; jax.grad matches the central difference to 1e-5: {relative < 1e-5}")
