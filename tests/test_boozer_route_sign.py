"""The Boozer route and the VMEC-file route give one bootstrap current, with one sign.

A VMEX equilibrium reaches DKX two ways.  The VMEC-file route
(``geometryScheme = 5``) reads the wout and keeps VMEC's Jacobian, which is
negative for ``signgs = -1``.  The Boozer route, used by optimization because
it is traceable, takes a ``booz_xform_jax`` spectrum of the same surface and
builds ``D = B^2/(G + iota I)``, which is positive there.  Handedness is
converted in one place, :func:`boozer_route_psi_a_hat`; without it every flux
and ``FSABjHat`` on the Boozer route has the opposite sign.

The fixture is a VMEX solve of ``examples/data/input.minimal_seed_nfp2`` (with
the rotating-ellipse seed perturbation 0.05) at ``ns = 13`` and the
``booz_xform_jax`` spectrum of its half-mesh row 6, with the analytic Redl
``<j.B>`` for the same profiles recorded beside it, so this runs without
either optional package.  The end-to-end check, the traced row of
``KineticBootstrapMismatch`` against the file route on a fresh VMEX solve at
``E_r != 0``, needs both and is marked slow.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dkx
from dkx.solve import solve
from dkx.run import profile_moments_from_operator
from dkx.units import PARALLEL_CURRENT
from dkx.workflows.geometry_adapters import (
    boozer_route_psi_a_hat,
    kinetic_operator_on_boozer_surface,
)

REF = Path(__file__).resolve().parent / "ref"
FIXTURE = json.loads((REF / "boozer_route_sign_vmex_seed_nfp2.json").read_text())
SEED = Path(__file__).resolve().parents[1] / "examples" / "data" / "input.minimal_seed_nfp2"
S = float(FIXTURE["s"])
N0, T0 = 1.0e19, 2.0e3  # m^-3, eV: n = N0 (1 - s^5), Te = Ti = T0 (1 - s)
N_HAT, T_HAT = N0 / 1e20 * (1 - S**5), T0 / 1e3 * (1 - S)
DN_DPSIN, DT_DPSIN = -5 * N0 / 1e20 * S**4, -T0 / 1e3
PLASMA = dict(
    inputRadialCoordinate=1, inputRadialCoordinateForGradients=1, psiN_wish=S,
    Zs=[1.0, -1.0], mHats=[1.0, 5.446170214e-4], nHats=[N_HAT, N_HAT], THats=[T_HAT, T_HAT],
    dNHatdpsiNs=[DN_DPSIN, DN_DPSIN], dTHatdpsiNs=[DT_DPSIN, DT_DPSIN],
    Ntheta=11, Nzeta=11, Nxi=16, NL=4, Nx=4,
    collisionOperator=1, Delta=4.5694e-3, alpha=1.0, nu_n=8.330e-3, Er=0.0,
)  # fmt: skip


def _jdotb(operator) -> float:
    """``<j.B>`` in A T/m^2 from the exact structured solve of every Legendre block."""
    rhs = operator.rhs()
    result = solve(operator, rhs, method="auto", tol=1e-10,
                   tier1_keep_lowest=operator.n_xi, emit=None)  # fmt: skip
    x = result.x.reshape(-1)
    residual = float(np.linalg.norm(operator.apply(x) - rhs.reshape(-1)) / np.linalg.norm(rhs))
    assert residual < 1e-8, f"original-equation residual {residual:.2e}"
    moments = profile_moments_from_operator(operator, x)
    return float(np.asarray(moments["FSABjHat"]).reshape(())) * PARALLEL_CURRENT


def _boozer_route(psi_a_hat: float) -> float:
    template = dkx.run(geometryScheme=1, helicity_n=FIXTURE["nfp"], psiAHat=psi_a_hat, aHat=0.1, **PLASMA,
                       emit=None).operator  # fmt: skip
    operator = kinetic_operator_on_boozer_surface(
        template, bmnc_b=np.asarray(FIXTURE["bmnc_b"]), ixm_b=FIXTURE["ixm_b"],
        ixn_b=FIXTURE["ixn_b"], nfp=FIXTURE["nfp"], iota=FIXTURE["iota_b"],
        g_hat=FIXTURE["bvco_b"], i_hat=FIXTURE["buco_b"],
    )  # fmt: skip
    return _jdotb(operator)


@pytest.fixture(scope="module")
def vmec_route() -> float:
    wout = REF / FIXTURE["wout"]
    operator = dkx.run(geometryScheme=5, equilibriumFile=str(wout), VMECRadialOption=0,
                       **PLASMA, emit=None).operator  # fmt: skip
    return _jdotb(operator)


def test_the_convention_is_signgs_times_the_sign_of_g_plus_iota_i() -> None:
    phi_edge = FIXTURE["phi_edge"]
    assert FIXTURE["signgs"] == -1
    assert boozer_route_psi_a_hat(phi_edge, -1, 1.4) == pytest.approx(-phi_edge / (2 * np.pi))
    assert boozer_route_psi_a_hat(phi_edge, 1, 1.4) == pytest.approx(phi_edge / (2 * np.pi))
    assert boozer_route_psi_a_hat(-phi_edge, -1, -1.4) == pytest.approx(phi_edge / (2 * np.pi))


def test_boozer_route_matches_the_vmec_route_and_redl_in_sign(vmec_route: float) -> None:
    g_plus_iota_i = FIXTURE["bvco_b"] + FIXTURE["iota_b"] * FIXTURE["buco_b"]
    psi = boozer_route_psi_a_hat(FIXTURE["phi_edge"], FIXTURE["signgs"], g_plus_iota_i)
    boozer = _boozer_route(psi)
    redl = FIXTURE["redl_jdotB_A_T_per_m2"]
    assert redl > 0.0
    assert vmec_route > 0.0, "the VMEC-file route must agree with Redl in sign"
    assert boozer > 0.0, "the Boozer route must agree with the VMEC-file route in sign"
    # One surface in two coordinate systems.  Measured: Boozer/VMEC - 1 = -1.1e-3.
    # Coarser than Nx = 4, Nxi = 16 the VMEC route itself changes sign (-2.1e6 at
    # Nxi = 10, Nx = 3), so this grid is the floor.
    assert abs(boozer / vmec_route - 1.0) < 3e-3


def _template(periods: int, **more):
    return dkx.run(geometryScheme=1, helicity_n=periods, psiAHat=0.005, aHat=0.1,
                   **{**PLASMA, **more}, emit=None).operator  # fmt: skip


def _surface(template, nfp=FIXTURE["nfp"], bmnc=FIXTURE["bmnc_b"]):
    return kinetic_operator_on_boozer_surface(
        template, bmnc_b=jnp.asarray(bmnc), ixm_b=FIXTURE["ixm_b"], ixn_b=FIXTURE["ixn_b"], nfp=nfp,
        iota=FIXTURE["iota_b"], g_hat=FIXTURE["bvco_b"], i_hat=FIXTURE["buco_b"])  # fmt: skip


def test_a_template_with_other_field_periods_is_refused() -> None:
    wrong, right = _template(10), _template(FIXTURE["nfp"])
    with pytest.raises(ValueError, match="field periods"):
        _surface(wrong)
    for template in (wrong, right):  # a traced template cannot be checked, so it is refused too
        with pytest.raises(ValueError, match="close over it"):
            jax.eval_shape(_surface, template)
    for nfp in (0, -2, 2.0, True):
        with pytest.raises(ValueError, match="positive integer"):
            _surface(right, nfp=nfp)


def test_a_checked_template_serves_a_traced_spectrum_and_one_plane_fits_any_nfp() -> None:
    right = _template(FIXTURE["nfp"])
    traced = jax.jit(lambda b: _surface(right, bmnc=b).b_hat)(jnp.asarray(FIXTURE["bmnc_b"]))
    np.testing.assert_allclose(traced, _surface(right).b_hat, rtol=1e-14)
    assert _surface(_template(10, Nzeta=1, epsilon_h=0.0)).n_zeta == 1


def test_skipping_the_conversion_flips_the_current(vmec_route: float) -> None:
    naive = _boozer_route(abs(FIXTURE["phi_edge"]) / (2 * np.pi))
    assert naive < 0.0 < vmec_route


@pytest.mark.slow
def test_traced_row_matches_the_vmec_file_route_at_finite_er() -> None:
    """Both routes on one grid (9 x 9 x 16 x 4) at ``E_r = -5`` kV/m on an ``nfp = 2`` solve.

    Measured: traced / file = 0.978 (+5.40 against +5.52 MA T/m^2) at ``s = 0.458``.  A
    traced toroidal grid built for 10 field periods gives -0.89 MA T/m^2, the opposite sign.
    The grid is not converged (11 x 11 x 16 x 4 gives 8.9 against 6.5), so this checks that
    the two routes discretize one surface alike, not the converged current.
    """
    vj = pytest.importorskip("vmex")
    pytest.importorskip("booz_xform_jax.jax_api", reason="needs booz_xform_jax >= 0.4")
    from vmex import optimize as opt
    from vmex.core.bootstrap import KineticProfiles

    from dkx.bootstrap import KineticBootstrapCurrent, KineticBootstrapMismatch

    inp = vj.VmecInput.from_file(SEED)
    rbc, zbs = inp.rbc.copy(), inp.zbs.copy()
    rbc[inp.ntor - 1, 1], zbs[inp.ntor - 1, 1] = -0.12, 0.12
    inp = replace(inp, rbc=rbc, zbs=zbs, delt=0.5).change_resolution(mpol=4, ntor=4, ntheta=14, nzeta=12)
    eq = opt.solve_equilibrium(replace(inp, ns_array=np.array([13]), ftol_array=np.array([1e-14]),
                                       niter_array=np.array([20000])))  # fmt: skip
    assert int(eq.runtime.resolution.nfp) == 2
    profiles = KineticProfiles(N0 * np.array([1, 0, 0, 0, 0, -1.0]), T0 * np.array([1, -1.0]),
                               T0 * np.array([1, -1.0]))  # fmt: skip
    row = KineticBootstrapMismatch(profiles, [0.5], mismatch=False, er_kV_per_m=-5.0,
                                   minor_radius=float(eq.wout.Aminor_p),
                                   resolution=dict(Ntheta=9, Nzeta=9, Nxi=16, NL=4, Nx=4))  # fmt: skip
    s, _, traced = jax.jit(lambda st: row.current_profiles(st, eq.runtime))(eq.state)
    file_route = KineticBootstrapCurrent(profiles, surfaces=(float(s[0]),), er_kV_per_m=-5.0,
                                         collision_operator=1,
                                         resolution={"n_theta": 9, "n_zeta": 9, "n_xi": 16, "n_x": 4})
    vmec = float(file_route.current_profile(eq)[1][0])
    assert vmec > 0.0 and float(traced[0]) > 0.0, (float(traced[0]), vmec)
    assert abs(float(traced[0]) / vmec - 1.0) < 0.1
