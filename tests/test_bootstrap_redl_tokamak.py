"""Full Fokker-Planck ``<j.B>`` against the Redl fit in a circular tokamak, over epsilon and nu_e*.

Redl et al., Phys. Plasmas 28, 022502 (2021) is a fit to NEO solutions in tokamaks, so a
large-aspect-ratio circular tokamak is the one field where it is a direct reference.  Saxena
et al. (arXiv:2507.05166) find it within 1-2% of SFINCS and XGCa at ``nu_e* = 0.92`` and
describe ``nu_e* < 1`` as the range where these fits are expected to hold; the cases here stay
below it.  Pitch-angle scattering lacks momentum restoration and overestimates the current by
about 15%, so only Fokker-Planck is a kinetic reference.

Field: ``geometryScheme = 1``, ``B = B0 (1 + eps cos(theta))`` with ``eps = 0.1, 0.2``,
``iota = 0.4``, ``G = 3.7 T m``, ``I = 0``, ``psi_a = 0.06845 T m^2`` (surface ``rN = 1``),
Zeff = 1, ``Te = Ti = 2 keV`` and ``n`` at the surface as listed, ``dn/dpsiN = -n/2`` and
``dT/dpsiN = -1 keV``.

Reference.  ``vmex.core.bootstrap.j_dot_B_redl`` (Redl eqs. 10-21), helicity 0,
``psi_edge = psi_a``, with two inputs matched to the DKX deck:

- ``f_t``, ``<1/B>`` and ``R = G <1/B>`` are flux-surface averages in Boozer angles, weight
  ``1/B^2`` (DKX's ``DHat = B^2/(G + iota I)``): ``f_t = 0.4492`` and ``0.6129``.  A uniform
  weight gives ``f_t = 0.4280`` at ``eps = 0.1`` and a reference 5% low.
- The Coulomb logarithm is 17 for both species, the value ``nu_n = 8.330e-3`` encodes
  (:mod:`dkx.units`); Redl's own ``ln Lambda`` formulas give 15.3-17.0 for the electrons and
  17.8-19.5 for the ions here and would compare two different plasmas (up to 4%).

Measured ratio DKX / Redl at the test grid (25 x 48 x 7) and at 61 x 128 x 10 (Perlmutter CPU,
JAX 0.12.1):

=====  ========  ======  ===========  ===========
eps    n [m^-3]  nu_e*   test grid    61x128x10
=====  ========  ======  ===========  ===========
0.1    1e19      0.087   0.973        0.985
0.1    1e20      0.87    0.995        0.995
0.2    1e19      0.032   1.000        1.016
0.2    1e20      0.32    0.981        0.981
0.2    3e20      0.97    1.023        1.024
=====  ========  ======  ===========  ===========

Outside this table: at ``eps = 0.05, n = 1e19`` (``nu_e* = 0.24``) DKX is 4.1% below Redl at
the fine grid, and above ``nu_e* = 2`` DKX exceeds Redl by 7-28%.
"""

import numpy as np
import pytest

import dkx
from dkx.units import PARALLEL_CURRENT

#: (epsilon, surface density in m^-3, Redl <j.B> in A T m^-2)
CASES = [
    (0.1, 1.0e19, 3.171054e5),
    (0.1, 1.0e20, 2.388637e6),
    (0.2, 1.0e19, 4.503347e5),
    (0.2, 1.0e20, 4.074179e6),
    (0.2, 3.0e20, 9.790378e6),
]


@pytest.mark.parametrize(("epsilon", "density", "redl"), CASES)
def test_full_fokker_planck_matches_redl_in_a_tokamak(epsilon: float, density: float, redl: float) -> None:
    n_hat = density / 1e20
    run = dkx.run(
        geometryScheme=1, epsilon_t=epsilon, epsilon_h=0.0, epsilon_antisymm=0.0, iota=0.4, GHat=3.7,
        IHat=0.0, B0OverBBar=1.0, psiAHat=0.06845, aHat=0.37, inputRadialCoordinate=3, rN_wish=1.0,
        inputRadialCoordinateForGradients=1, Zs=[1.0, -1.0], mHats=[1.0, 5.446170214e-4],
        nHats=[n_hat, n_hat], THats=[2.0, 2.0], dNHatdpsiNs=[-n_hat / 2] * 2, dTHatdpsiNs=[-1.0] * 2,
        Delta=4.5694e-3, alpha=1.0, nu_n=8.330e-3, Er=0.0, collisionOperator=0,
        Ntheta=25, Nzeta=1, Nx=7, Nxi=48, NL=4, emit=None,
    )  # fmt: skip
    j = float(np.asarray(run.moments["FSABjHat"]).reshape(())) * PARALLEL_CURRENT
    assert j / redl == pytest.approx(1.0, abs=0.03), f"<j.B> = {j:.4e}, Redl {redl:.4e}"


def test_the_analytic_tokamak_alias_is_axisymmetric() -> None:
    """``file = "tokamak"`` runs on one toroidal point, so its field must not depend on ``zeta``.

    With the ``l = 2, n = 10`` term of scheme 1 the ``zeta = 1`` run kept that term in ``B`` but
    not in the ``zeta`` derivatives of ``f``: ``<j.B>`` came out -2.2e5 A T m^-2 against
    +8.3e5 with ``zeta >= 9``, opposite to Redl for ``G``, ``iota``, ``psi_a > 0``.
    """
    case = {"name": "tokamak", "run": {"workflow": "profile"},
            "geometry": {"format": "analytic", "file": "tokamak", "surfaces": [0.09, 0.16, 0.25]},
            "species": [{"name": "deuterium", "charge": 1, "mass_amu": 2.014,
                         "density_m3": [8.0e19, 7.0e19, 5.8e19], "temperature_keV": [1.0, 0.8, 0.6]}],
            "physics": {"collisions": "pitch_angle_scattering"},
            "electric_field": {"mode": "prescribed", "value_kV_m": 0.0}, "solver": {"method": "auto"}}  # fmt: skip
    j = [np.asarray(dkx.run(dkx.Case.from_mapping(
        {**case, "resolution": {"theta": 13, "zeta": nz, "pitch": 16, "speed": 5}})).arrays["parallel_current_A_T_m2"])
        for nz in (1, 9)]  # fmt: skip
    assert np.all(j[0] > 0.0)
    np.testing.assert_allclose(j[0], j[1], rtol=1e-9)
