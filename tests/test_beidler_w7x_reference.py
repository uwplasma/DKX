"""DKX monoenergetic coefficients on the W7-X standard configuration against the ICNTS data.

``validation/beidler2011_w7x_monoenergetic.csv`` holds D11*, D31* and D33* of Beidler et al.,
Nucl. Fusion 51, 076001 (2011), Figs 17, 26 and 21 (rho = 0.5), digitized from the paper. The
NEO-2 circles are the reference at v_E = 0; at v_E > 0 the reference is the cluster of DKES and
Monte Carlo symbols, whose half extent is the scatter between the codes.

Tolerances: D11* 10% (3% digitization, the rest the scatter of the ICNTS codes), D31* 20%
relative (a sign error fails at every point; the digitization error, 0.003, is 22% of the smallest
|D31*| compared except at nu* = 1.09, where it exceeds |D31*| and the measured agreement is 0.6%),
D33* 2.5%. DKX is on the repository's ``w7x_standardConfig.bc`` (iota 0.8719 against 0.8700 in the
paper), so the comparison is also a check on that equilibrium. Measured deviations at the test grids
(Perlmutter CPU, JAX 0.12.1): D11* -0.4 to +3.0% (nu* 3.6e-4 to 1.1), D31* 0.6 to 12.4%,
D33* <= 1.5%; at v_E = 3e-3, nu* = 6.2e-5 and 1.8e-4: -5% and +10% of the cluster centre. At a
finer grid (29 x 65 x 128) D11* is +5.4% at nu* = 1.1e-3 and +7.7% at 3.6e-4.

Slopes. In the 1/nu regime D11* ~ nu*^-1, approached from the plateau side; the NEO-2 points give a
local exponent of -0.79 between nu* = 3.6e-4 and 1.1e-3 and -0.94 between 1.1e-4 and 3.6e-4
(DKX: -0.76 and -0.90). With E_r the low-collisionality branch becomes D11* ~ nu*^(1/2); the
cluster centres at v_E = 3e-3 give 0.45 between nu* = 6.2e-5 and 1.8e-4 (DKX 0.59 at 25 x 55 x 96,
0.54 at 29 x 65 x 128). A missing or doubled electric-field term, or a 1/nu branch at finite E_r,
moves these exponents by more than the tolerances.

DKX's D31* follows Beidler's sign convention (positive in the banana limit for either iota
orientation; this file stores iota < 0), so it is compared without any flip.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
# nu*/nuPrime and v_E/EStar of this surface (iota 0.87185, R0 = 5.788, eps_t = 0.04531); asserted below.
NU_STAR_PER_NU_PRIME = 0.9589122762072304
V_E_PER_E_STAR = 0.87185 * 0.04530634904875981
TOL = {"D11": 0.10, "D31": 0.20, "D33": 0.025}
DECK = """&general
  RHSMode = 3
/
&geometryParameters
  geometryScheme = 11
  equilibriumFile = "w7x_standardConfig.bc"
  inputRadialCoordinate = 3
  rN_wish = 0.5
/
&speciesParameters
/
&physicsParameters
  collisionOperator = 1
  includeXDotTerm = .false.
  includeElectricFieldTermInXiDot = .false.
  useDKESExBDrift = .true.
  includePhi1 = .false.
/
&resolutionParameters
  Ntheta = {nt}
  Nzeta = {nz}
  Nxi = {nxi}
  Nx = 1
  solverTolerance = 1d-8
/
"""


def _reference() -> list[dict]:
    lines = (ROOT / "validation/beidler2011_w7x_monoenergetic.csv").read_text().splitlines()
    return list(csv.DictReader(line for line in lines if not line.startswith("#")))


def _database(tmp_path: Path, grid: tuple[int, int, int], nu_star: float, v_e: float):
    from dkx.monoenergetic import monoenergetic_database

    deck = tmp_path / "input.namelist"
    deck.write_text(DECK.format(nt=grid[0], nz=grid[1], nxi=grid[2]))
    db = monoenergetic_database(
        deck, [nu_star / NU_STAR_PER_NU_PRIME], [v_e / V_E_PER_E_STAR], tol=1e-8
    )
    np.testing.assert_allclose(np.asarray(db.nu_star), [nu_star], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(db.v_e), [v_e], rtol=1e-6, atol=1e-12)
    return {
        "D11": float(np.ravel(db.d11_star)[0]),
        "D31": float(np.ravel(db.d31_star)[0]),
        "D33": float(np.ravel(db.d33_star)[0]),
    }


def _rows(v_e: float, nu_stars: list[float], coefficients=("D11", "D31", "D33")) -> dict:
    out: dict = {}
    for r in _reference():
        if float(r["v_E"]) == v_e and float(r["nu_star"]) in nu_stars and r["coef"] in coefficients:
            out[(float(r["nu_star"]), r["coef"])] = (float(r["value"]), float(r["abs_err"]))
    return out


def _check_against_neo2(got: dict, nu_star: float) -> None:
    for (_, coef), (ref, _err) in _rows(0.0, [nu_star]).items():
        assert abs(got[coef] - ref) < TOL[coef] * abs(ref), (nu_star, coef, got[coef], ref)


def _slope(nu: tuple[float, float], d11: tuple[float, float]) -> float:
    return float(np.log(d11[1] / d11[0]) / np.log(nu[1] / nu[0]))


@pytest.mark.parametrize("nu_star", [1.09e-3, 1.09e-2, 1.09e-1, 1.09])
def test_w7x_standard_matches_neo2_at_zero_electric_field(tmp_path: Path, nu_star: float) -> None:
    _check_against_neo2(_database(tmp_path, (21, 45, 64), nu_star, 0.0), nu_star)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("grid", "nu_stars", "exponent"), [((21, 45, 64), (3.64e-4, 1.09e-3), -0.79), ((25, 55, 96), (1.09e-4, 3.64e-4), -0.94)]
)
def test_w7x_standard_follows_neo2_into_the_one_over_nu_regime(
    tmp_path: Path, grid: tuple[int, int, int], nu_stars: tuple[float, float], exponent: float
) -> None:
    """D11* at the deeper NEO-2 points within 10%, and its local exponent within 0.1 of NEO-2's."""
    got = [_database(tmp_path, grid, nu, 0.0) for nu in nu_stars]
    for nu, point in zip(nu_stars, got):
        _check_against_neo2(point, nu)
    ref = [_rows(0.0, [nu], ("D11",))[(nu, "D11")][0] for nu in nu_stars]
    assert _slope(nu_stars, ref) == pytest.approx(exponent, abs=0.01)
    assert _slope(nu_stars, [g["D11"] for g in got]) == pytest.approx(exponent, abs=0.1)


@pytest.mark.slow
def test_w7x_standard_converged_d11_and_d31_match_neo2_in_the_one_over_nu_regime(tmp_path: Path) -> None:
    """D11* within 8% and D31* within 15% of NEO-2 at nu* = 1.09e-3, on a converged grid.

    Nxi = 128 is above the 80 that DKX's pitch-resolution warning asks for at this nu*. D11* / D31*
    by (Ntheta, Nzeta, Nxi): (21,45,80) 0.4445 / 0.08330, (29,65,128) 0.4477 / 0.08335, (29,65,192)
    0.4477 / 0.08335, (37,85,128) 0.4471 / 0.08337. The test grid is within 0.15% of the finest, and
    DKX sits +5.4% (D11*) and +9.1% (D31*) above the NEO-2 points 0.4246 and 0.0764. MONKES on the
    same |B| spectrum (31 x 61 x 160) gives 0.4488 for D11*, within 0.3% of DKX, so the offset most
    likely comes from the equilibrium file (iota 0.8719 against 0.8700), the normalization or the
    digitization, not from the solver. The tolerances are close to the measured deviation plus one
    sigma of the digitization error in the CSV (3% for D11*, 0.005 for D31*).
    """
    nu_star = 1.09e-3
    got = _database(tmp_path, (29, 65, 128), nu_star, 0.0)
    for coef, tol in (("D11", 0.08), ("D31", 0.15)):
        ref = _rows(0.0, [nu_star], (coef,))[(nu_star, coef)][0]
        assert abs(got[coef] / ref - 1.0) < tol, (coef, got[coef], ref)


def test_w7x_standard_is_inside_the_code_scatter_at_finite_electric_field(tmp_path: Path) -> None:
    """D11* at v_E = 3e-3 inside the DKES/MC cluster, and the sqrt(nu) exponent 1/2 within 0.15."""
    nu_stars, v_e = (6.2e-5, 1.82e-4), 3e-3
    d11 = []
    for nu_star in nu_stars:
        got = _database(tmp_path, (25, 55, 96), nu_star, v_e)["D11"]
        ref, half_extent = _rows(v_e, [nu_star], ("D11",))[(nu_star, "D11")]
        assert abs(got - ref) < half_extent, (nu_star, got, ref, half_extent)
        d11.append(got)
    assert _slope(nu_stars, d11) == pytest.approx(0.5, abs=0.15)
