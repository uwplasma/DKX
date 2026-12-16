"""End-to-end sensitivity of the monoenergetic coefficient to on-axis iota."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dkx.drift_kinetic import kinetic_operator_from_namelist
from dkx.monoenergetic import monoenergetic_database_from_operator
from dkx.namelist import parse_sfincs_input_text
from dkx.workflows.geometry_adapters import kinetic_operator_on_boozer_surface

TOKAMAK = """&INDATA
  NFP = 1, LASYM = F, MPOL = 4, NTOR = 0, NTHETA = 16, NZETA = 1
  NS_ARRAY = 13, NITER_ARRAY = 20000, FTOL_ARRAY = 1e-14, DELT = 0.5, NSTEP = 200
  PHIEDGE = 1.0, GAMMA = 0.0
  PMASS_TYPE = 'power_series', AM = 1.0e4, -1.0e4, PRES_SCALE = 1.0
  NCURR = 0, PIOTA_TYPE = 'power_series', AI = 0.9, -0.4
  RBC(0,0) = 3.0, ZBS(0,0) = 0.0
  RBC(0,1) = 1.0, ZBS(0,1) = 1.4
  RBC(0,2) = 0.05, ZBS(0,2) = 0.0
/
"""

PAS = """&general
  RHSMode = 3
/
&geometryParameters
  geometryScheme = 1
  epsilon_t = -0.07, epsilon_h = 0.05, iota = 0.45, GHat = 3.7, IHat = 0.0
  helicity_l = 2, helicity_n = 1, B0OverBBar = 1.0
/
&speciesParameters
/
&physicsParameters
  nuPrime = 1e-2, EStar = 0.0, collisionOperator = 1, includeXDotTerm = .false.
  includeElectricFieldTermInXiDot = .false., useDKESExBDrift = .true., includePhi1 = .false.
/
&resolutionParameters
  Ntheta = 9, Nzeta = 1, Nxi = 12, NL = 3, Nx = 1
  solverTolerance = 1d-12
/
&otherNumericalParameters
  Nxi_for_x_option = 0
/
"""


@pytest.mark.slow
def test_d11_star_from_vmex_iota(tmp_path):
    """Rebuild the equilibrium, Boozer spectrum and flux normalization at each point."""
    pytest.importorskip("vmex")
    pytest.importorskip("booz_xform_jax")
    from booz_xform_jax.jax_api import (
        BoozerConfig,
        booz_xform_jax_impl,
        prepare_booz_xform_plan,
    )
    from vmex.core import implicit
    from vmex.core.boozer_tables import boozer_input_tables
    from vmex.core.input import VmecInput

    path = tmp_path / "input.tokamak"
    path.write_text(TOKAMAK)
    inp = VmecInput.from_file(str(path))
    base = implicit.params_from_input(inp)
    template = kinetic_operator_from_namelist(parse_sfincs_input_text(PAS))

    def coefficient(delta):
        params = replace(base, ai=base.ai.at[0].add(delta))
        sol = implicit.run(inp, params, ns=13, ftol=1e-14, max_iterations=20000)
        # Half-mesh row 6 corresponds to s = 5.5/12.
        tables = boozer_input_tables(sol.state, sol.runtime, 6)
        xm, xn = np.asarray(tables["xm"]), np.asarray(tables["xn"])
        modes = {"xm": xm, "xn": xn, "xm_nyq": xm, "xn_nyq": xn}
        plan = prepare_booz_xform_plan(
            nfp=1, asym=False, **modes, config=BoozerConfig.from_env(mboz=6, nboz=0)
        )
        names = ("rmnc", "zmns", "lmns", "bmnc", "bsubumnc", "bsubvmnc", "iota")
        spectrum = booz_xform_jax_impl(
            **{key: jnp.asarray(tables[key])[None] for key in names},
            **modes,
            constants=plan.constants,
            grids=plan.grids,
            plan=plan,
        )
        m, n = np.asarray(plan.grids.xm_b), np.asarray(plan.grids.xn_b)
        b = spectrum["bmnc_b"][0]
        b00 = jnp.sum(jnp.where((m == 0) & (n == 0), b, 0.0))
        flux = {
            "iota": spectrum["iota_b"][0],
            "g_hat": spectrum["bvco_b"][0],
            "i_hat": spectrum["buco_b"][0],
        }
        op = kinetic_operator_on_boozer_surface(
            template, bmnc_b=b, ixm_b=m, ixn_b=n, nfp=1, **flux
        )
        db = monoenergetic_database_from_operator(
            op, [1e-2], (0.0,), **flux, b0_over_bbar=b00, r_hat=0.1, differentiable=True
        )
        return db.d11_star[0, 0]

    slope = jax.grad(coefficient)(0.0)
    assert jnp.isfinite(slope) and abs(slope) > 1e-3
    for h in (1e-4, 1e-5):
        fd = (coefficient(h) - coefficient(-h)) / (2 * h)
        np.testing.assert_allclose(slope, fd, rtol=1e-5)
