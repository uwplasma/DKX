"""Physics and differentiability gates for the bounce-averaged 1/nu surrogate (anchor: Nemov et al., Phys. Plasmas 6, 4622 (1999)).

:mod:`dkx.bounce_averaged` computes the effective ripple ``epsilon_eff``
and the trapped-particle bounce integrals of the radial magnetic drift from the
``|B|`` Boozer spectrum.  These tests pin four things:

* analytic limits -- an axisymmetric tokamak and a single-helicity
  (quasisymmetric) field both have *zero* ``1/nu`` transport, and the surrogate
  reproduces ``Gamma_c = 0`` to machine precision (the finite ``1/nu`` transport
  of the reference helical deck is the symmetry-breaking beat between its
  toroidal and helical modes);
* the differentiable bounce-averaging kernel -- the second adiabatic invariant
  and the bounce-averaged radial drift match central finite differences of a
  Boozer amplitude to ``<= 1e-5`` (measured ``~1e-10``);
* jit/vmap safety and a flowing ``epsilon_eff`` gradient;
* low-collisionality cross-validation against the full drift-kinetic solve --
  the monoenergetic ``D11* nu*`` enters the ``1/nu`` regime and its
  geometry dependence converges to the surrogate's ``Gamma_c`` ratio as
  ``nu -> 0`` (numbers recorded 2026-07-13, float64, structured direct solves).

Measured full-DKE ``D11* nu*`` on the tiny helical scheme-1 deck
(``epsilon_t = -0.07053``, ``epsilon_h`` scanned, ``iota = 0.4542``):

    nuPrime   base(eps_h)      2x(eps_h)        ratio
    1e-2      3.510e-2         --               --
    3e-3      1.503e-2         3.831e-2         2.549
    1e-3      8.898e-3         2.758e-2         3.100

The surrogate ``Gamma_c`` ratio is ``3.582`` (``nu -> 0`` limit); the DKE ratio
approaches it monotonically from below (2.549 -> 3.100 -> ...).
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

# Importing the module enables float64 (required by the finite-difference gate).
from dkx.bounce_averaged import (
    BounceAveragedTransport,
    bounce_averaged_transport,
    deep_well_bounce_integrals,
    effective_ripple,
)
from dkx.magnetic_geometry import FluxSurfaceGeometry

HELICAL_DECK = Path(__file__).parent / "ref" / "monoenergetic_PAS_tiny_scheme1.input.namelist"

# Reference helical deck geometry constants.
_EPS_T = -0.07053
_EPS_H = 0.05067
_IOTA = 0.4542
_G_HAT = 3.7481
_N_PERIODS = 10
_R_EFF = 0.2645  # ~ |epsilon_t| R0, the large-aspect-ratio effective radius


def _scheme1(eps_t: float, eps_h: float, n: int = 49) -> FluxSurfaceGeometry:
    theta = jnp.linspace(0.0, 2.0 * math.pi, n, endpoint=False, dtype=jnp.float64)
    zeta = jnp.linspace(0.0, 2.0 * math.pi / _N_PERIODS, n, endpoint=False, dtype=jnp.float64)
    return FluxSurfaceGeometry.from_scheme(
        1, theta=theta, zeta=zeta, epsilon_t=eps_t, epsilon_h=eps_h, iota=_IOTA,
        g_hat=_G_HAT, i_hat=0.0, helicity_l=2, helicity_n=_N_PERIODS, b0_over_bbar=1.0,
    )  # fmt: skip


def _from_fourier(bmnc: jnp.ndarray, n: int = 49) -> FluxSurfaceGeometry:
    """Reference helical spectrum ``B = 1 + bmnc1 cos(theta) + bmnc2 cos(2 theta - 10 zeta)``."""
    theta = jnp.linspace(0.0, 2.0 * math.pi, n, endpoint=False, dtype=jnp.float64)
    zeta = jnp.linspace(0.0, 2.0 * math.pi / _N_PERIODS, n, endpoint=False, dtype=jnp.float64)
    return FluxSurfaceGeometry.from_fourier(
        theta=theta, zeta=zeta, bmnc=bmnc,
        m=jnp.array([0.0, 1.0, 2.0]), n=jnp.array([0.0, 0.0, 1.0]),
        n_periods=_N_PERIODS, iota=_IOTA, g_hat=_G_HAT, i_hat=0.0,
    )  # fmt: skip


_BMNC0 = jnp.array([1.0, _EPS_T, _EPS_H], dtype=jnp.float64)


# ---------------------------------------------------------------------------
# Analytic limits: quasisymmetry / axisymmetry => zero 1/nu transport
# ---------------------------------------------------------------------------


def test_axisymmetric_tokamak_has_no_ripple_transport() -> None:
    """An axisymmetric tokamak (``epsilon_h = 0``) has zero ``1/nu`` transport.

    The bounce-averaged radial drift of a symmetric banana orbit vanishes, so
    ``Gamma_c`` (hence ``epsilon_eff``) is zero to machine precision.
    """
    result = bounce_averaged_transport(_scheme1(_EPS_T, 0.0), r_eff=_R_EFF)
    assert float(result.gamma_c) < 1e-12
    assert float(result.epsilon_eff) < 1e-6


def test_single_helicity_field_is_quasisymmetric() -> None:
    """A single-helicity ripple (``epsilon_t = 0``) is quasisymmetric: no ``1/nu``.

    The finite transport of the reference deck therefore comes entirely from the
    symmetry-breaking beat between its toroidal and helical modes.
    """
    result = bounce_averaged_transport(_scheme1(0.0, _EPS_H), r_eff=_R_EFF)
    assert float(result.gamma_c) < 1e-8


def test_helical_deck_transport_is_finite_and_grid_independent() -> None:
    """The reference deck has finite ``Gamma_c`` and a band-limited (grid-exact) value."""
    values = [float(bounce_averaged_transport(_scheme1(_EPS_T, _EPS_H, n=g), r_eff=_R_EFF).gamma_c)
              for g in (33, 49, 65)]  # fmt: skip
    assert values[0] > 1e-5
    # spectral evaluation of a 3-mode field is exact on any resolving grid
    assert values[1] == pytest.approx(values[0], rel=1e-9)
    assert values[2] == pytest.approx(values[0], rel=1e-9)
    result = bounce_averaged_transport(_scheme1(_EPS_T, _EPS_H), r_eff=_R_EFF)
    assert isinstance(result, BounceAveragedTransport)
    # effective ripple comparable to the physical ripple amplitude
    assert 0.02 < float(result.epsilon_eff) < 0.12


# ---------------------------------------------------------------------------
# Differentiable bounce-averaging kernel (the crux): grad matches FD to 1e-5
# ---------------------------------------------------------------------------


def test_second_adiabatic_invariant_gradient_matches_finite_difference() -> None:
    """``jax.grad`` of the deepest-well second adiabatic invariant vs central FD.

    The sine-substitution bounce integral with differentiable bounce points
    (arXiv:2412.01724) is smooth: the gradient w.r.t. the helical Boozer
    amplitude matches central differences far inside the ``1e-5`` gate.
    """
    def j_inv(bmnc: jnp.ndarray) -> jnp.ndarray:
        return deep_well_bounce_integrals(_from_fourier(bmnc), 0.4)[0]

    grad = float(jax.grad(j_inv)(_BMNC0)[2])
    h = 1e-6
    fd = (float(j_inv(_BMNC0.at[2].add(h))) - float(j_inv(_BMNC0.at[2].add(-h)))) / (2.0 * h)
    assert abs(grad - fd) / abs(fd) < 1e-5


def test_bounce_averaged_radial_drift_gradient_matches_finite_difference() -> None:
    """``jax.grad`` of the bounce-averaged radial drift vs central FD (<= 1e-5)."""
    def drift(bmnc: jnp.ndarray) -> jnp.ndarray:
        return deep_well_bounce_integrals(_from_fourier(bmnc), 0.4)[1]

    grad = float(jax.grad(drift)(_BMNC0)[2])
    h = 1e-6
    fd = (float(drift(_BMNC0.at[2].add(h))) - float(drift(_BMNC0.at[2].add(-h)))) / (2.0 * h)
    assert abs(grad - fd) / abs(fd) < 1e-5


def test_effective_ripple_gradient_flows_with_correct_sign() -> None:
    """``jax.grad(epsilon_eff)`` through ``from_fourier`` is finite and physical.

    Assembling the pitch integral introduces integrable jump discontinuities at
    trapped-well bifurcations, so the assembled metric is not FD-exact (a
    documented deferral -- see the module docstring); the gradient nonetheless
    flows and is a valid descent direction (deepening the helical ripple raises
    ``epsilon_eff``).
    """
    def eps(bmnc: jnp.ndarray) -> jnp.ndarray:
        return effective_ripple(_from_fourier(bmnc), r_eff=_R_EFF)

    grad = np.asarray(jax.grad(eps)(_BMNC0))
    assert np.all(np.isfinite(grad))
    assert grad[2] > 0.0  # increasing helical ripple increases the effective ripple


# ---------------------------------------------------------------------------
# jit / vmap safety
# ---------------------------------------------------------------------------


def test_jit_and_vmap_over_geometries() -> None:
    """The surrogate is jit-compilable and vmaps over a batch of geometries."""
    from dkx.bounce_averaged import _gamma_c

    jitted = jax.jit(lambda bh: _gamma_c(bh, _G_HAT, 0.0, _IOTA, _N_PERIODS, 1.0,
                                         12, 8, 80, 48, 96, 14, 160, 1)[0])  # fmt: skip
    b_hats = jnp.stack([_scheme1(_EPS_T, e).b_hat for e in (0.04, _EPS_H, 0.06)])
    out = np.asarray(jax.vmap(jitted)(b_hats))
    assert out.shape == (3,)
    assert np.all(out > 0.0)
    # deeper ripple -> more 1/nu transport
    assert out[0] < out[1] < out[2]


# ---------------------------------------------------------------------------
# Low-collisionality cross-validation against the full drift-kinetic solve
# ---------------------------------------------------------------------------


def _d11_star_nu_star(tmp_path: Path, *, eps_h: float, nu: float, res: tuple[int, int, int]) -> float:
    from dkx.monoenergetic import monoenergetic_database

    text = HELICAL_DECK.read_text()

    def sub(key: str, value: str, source: str) -> str:
        return re.sub(rf"(?mi)^\s*{key}\s*=.*$", f"  {key} = {value}", source)

    text = sub("saveMatricesAndVectorsInBinary", ".false.", text)
    text = sub("epsilon_h", f"{eps_h:.6e}".replace("e", "d"), text)
    text = sub("Ntheta", str(res[0]), text)
    text = sub("Nzeta", str(res[1]), text)
    text = sub("Nxi", str(res[2]), text)
    case = tmp_path / f"eh{eps_h:.5f}_nu{nu:g}"
    case.mkdir()
    path = case / "input.namelist"
    path.write_text(text)
    db = monoenergetic_database(str(path), [nu], [0.0], tol=1e-11)
    return float(np.asarray(db.d11_star)[0, 0]) * float(np.asarray(db.nu_star)[0])


@pytest.mark.slow
def test_low_collisionality_converges_to_bounce_averaged_prediction(tmp_path: Path) -> None:
    """Full-DKE ``D11* nu*`` enters the ``1/nu`` regime and its geometry
    dependence converges to the surrogate ``Gamma_c`` ratio as ``nu -> 0``.

    This is the credibility gate: the surrogate is the ``nu -> 0`` asymptote of
    the full drift-kinetic radial coefficient.  A finite-``nu`` scan approaches
    the limit (it does not equal it), so an honest measured envelope is
    asserted rather than equality.
    """
    # 1/nu regime: base D11* nu* decreases and saturates (ratios rise toward 1).
    base = {
        1e-2: _d11_star_nu_star(tmp_path, eps_h=_EPS_H, nu=1e-2, res=(21, 21, 40)),
        3e-3: _d11_star_nu_star(tmp_path, eps_h=_EPS_H, nu=3e-3, res=(25, 25, 60)),
        1e-3: _d11_star_nu_star(tmp_path, eps_h=_EPS_H, nu=1e-3, res=(31, 31, 90)),
    }
    ordered = [base[1e-2], base[3e-3], base[1e-3]]
    assert ordered[0] > ordered[1] > ordered[2] > 0.0  # decreasing (1/nu channel)
    step1 = ordered[1] / ordered[0]
    step2 = ordered[2] / ordered[1]
    assert step2 > step1  # decrements shrink: approaching the 1/nu saturation

    # geometry cross-validation: the 2x-ripple / base ratio approaches the
    # surrogate Gamma_c ratio (nu -> 0 limit) monotonically from below.
    two_3e3 = _d11_star_nu_star(tmp_path, eps_h=2 * _EPS_H, nu=3e-3, res=(25, 25, 60))
    two_1e3 = _d11_star_nu_star(tmp_path, eps_h=2 * _EPS_H, nu=1e-3, res=(31, 31, 90))
    dke_ratio_3e3 = two_3e3 / base[3e-3]
    dke_ratio_1e3 = two_1e3 / base[1e-3]

    surrogate_ratio = float(
        bounce_averaged_transport(_scheme1(_EPS_T, 2 * _EPS_H), r_eff=_R_EFF).gamma_c
        / bounce_averaged_transport(_scheme1(_EPS_T, _EPS_H), r_eff=_R_EFF).gamma_c
    )
    assert surrogate_ratio == pytest.approx(3.58, abs=0.1)
    # approaching the surrogate limit from below as nu decreases
    assert dke_ratio_3e3 < dke_ratio_1e3 < surrogate_ratio
    assert dke_ratio_1e3 == pytest.approx(3.10, abs=0.25)
    # within ~15% of the surrogate limit already at nuPrime = 1e-3
    assert dke_ratio_1e3 > 0.83 * surrogate_ratio


def test_surrogate_is_much_faster_than_the_full_dke_solve(tmp_path: Path) -> None:
    """The bounce-averaged evaluation is far cheaper than one full-DKE solve."""
    geom = _scheme1(_EPS_T, _EPS_H)
    bounce_averaged_transport(geom, r_eff=_R_EFF).gamma_c.block_until_ready()  # warm compile
    times = []
    for _ in range(5):  # min of N: a loaded runner inflates single timings, never the best one
        t0 = time.perf_counter()
        bounce_averaged_transport(geom, r_eff=_R_EFF).gamma_c.block_until_ready()
        times.append(time.perf_counter() - t0)
    t_surrogate = min(times)

    t0 = time.perf_counter()
    _d11_star_nu_star(tmp_path, eps_h=_EPS_H, nu=1e-3, res=(31, 31, 90))
    t_dke = time.perf_counter() - t0

    assert t_surrogate < t_dke
    assert t_surrogate < 0.5 * t_dke  # lenient 2x bound; the measured gap is far larger


# ---------------------------------------------------------------------------
# Cross-code anchor: W7-X effective ripple against NEO_JAX
# ---------------------------------------------------------------------------

_W7X_S050 = Path(__file__).parent / "ref" / "w7x_eim_s0p50_bmnc_m12_n8.json"


def _w7x_s050(sign: float) -> FluxSurfaceGeometry:
    d = json.loads(_W7X_S050.read_text())
    return FluxSurfaceGeometry.from_fourier(
        theta=jnp.linspace(0.0, 2 * math.pi, 64, endpoint=False),
        zeta=jnp.linspace(0.0, 2 * math.pi / d["nfp"], 64, endpoint=False),
        bmnc=jnp.asarray(d["bmnc"]), m=jnp.asarray(d["m"]), n=jnp.asarray(d["n"]), n_periods=int(d["nfp"]),
        iota=d["iota"], g_hat=sign * d["G"], i_hat=sign * d["I"],
    )  # fmt: skip


def test_w7x_effective_ripple_matches_neo_for_either_sign_of_g() -> None:
    """W7-X EIM, s = 0.504 (booz_xform surface 72, |B| modes m <= 12, |n| <= 8 per period).

    Reference: NEO_JAX 269edf29 ``run_neo`` (the Fortran NEO field-line integrator of
    Nemov et al. 1999) at 128 x 128, npart 200, acc_req 1e-3: eps_eff^{3/2} = 4.4748e-4
    (ladder 4.397, 4.452, 4.469, 4.475e-4; the mode truncation moves it by 0.02%).  NEO
    normalizes with B_0 = B_max = 2.7760465 T and R_0 = R_00 = 5.5530995 m, DKX with
    B_0 R_0 = |G|; eps^{3/2} scales as (B_0 R_0)^2.  Both use the flux-surface average
    <|grad psi|> = 1.0208846 T m.  One field line of 40 periods is this coarse grid's
    -3.1% at the default 40 nodes (the 8-line, 160-period DKX value is -1.2%); 6% catches 14 Gauss nodes per well
    (+27%).  The stored file has G < 0, the other toroidal-angle convention of the same
    field: (G, I) -> (-G, -I) must leave Gamma_c unchanged.
    """
    opts = dict(n_field_periods=40, points_per_period=32, n_pitch=64, max_wells=160, m_keep=12, n_keep=8)
    plus, minus = (bounce_averaged_transport(_w7x_s050(s), grad_psi_avg=1.0208846157108502, **opts) for s in (1, -1))
    d = json.loads(_W7X_S050.read_text())
    eps32_neo = float(plus.epsilon_eff_32) * (2.7760465 * 5.5530995 / abs(d["G"])) ** 2
    np.testing.assert_allclose(eps32_neo, 4.4748e-4, rtol=0.06)
    np.testing.assert_allclose(float(minus.gamma_c), float(plus.gamma_c), rtol=1e-10)


def test_more_wells_than_max_wells_is_refused() -> None:
    """The W7-X line of 40 periods: wells beyond ``max_wells`` must not vanish from the sum over wells of Gamma_c.

    A concrete call raises; a traced one is ``nan``, derivative included. ``max_wells = n_wells`` gives the full sum.
    """
    opts = dict(n_field_periods=40, points_per_period=32, n_pitch=16, n_quad=8, grad_psi_avg=1.0208846)
    geo = _w7x_s050(1)
    full = bounce_averaged_transport(geo, max_wells=160, **opts)
    n = int(full.n_wells)
    exact = bounce_averaged_transport(geo, max_wells=n, **opts)
    np.testing.assert_allclose(float(exact.gamma_c), float(full.gamma_c), rtol=1e-12)
    with pytest.raises(ValueError, match=f"max_wells >= {n}"):
        bounce_averaged_transport(geo, max_wells=n - 1, **opts)

    def ripple(scale, max_wells):
        out = bounce_averaged_transport(replace(geo, b_hat=scale * geo.b_hat), max_wells=max_wells, **opts)
        return out.epsilon_eff_32, out.n_wells

    for max_wells, defined in ((n, True), (n - 1, False)):
        (value, n_wells), slope = jax.jit(jax.value_and_grad(partial(ripple, max_wells=max_wells), has_aux=True))(1.0)
        assert int(n_wells) == n
        assert bool(jnp.isfinite(value)) is bool(jnp.isfinite(slope)) is defined


def test_a_well_cut_by_the_field_line_ends_is_dropped() -> None:
    """Landreman–Paul QA, s = 0.25 (booz_xform surface 20, |B| modes m <= 12, |n| <= 8), one line at alpha = pi/2.

    The line is rolled to start at its global maximum, which joins its end to its start. On this line a
    trapped run crosses that joint at 80 periods; integrated to the joint it carries a drift integral
    ~60x the other wells' and made Gamma_c 39x too large. The reference is a brute-force integral of the
    same line spectrum at the same pitch nodes (connected runs of B < B_reflect on 800 points per period,
    runs touching either end discarded): 5.5068e-11. Measured 1.007x; 2% covers the quadrature.
    """
    from dkx.bounce_averaged import _gamma_c_line, _geometry_fields

    d = json.loads((Path(__file__).parent / "ref" / "qa_lp2021_s0p25_bmnc_m12_n8.json").read_text())
    geo = FluxSurfaceGeometry.from_fourier(
        theta=jnp.linspace(0.0, 2 * math.pi, 64, endpoint=False),
        zeta=jnp.linspace(0.0, 2 * math.pi / d["nfp"], 64, endpoint=False),
        bmnc=jnp.asarray(d["bmnc"]), m=jnp.asarray(d["m"]), n=jnp.asarray(d["n"]), n_periods=int(d["nfp"]),
        iota=d["iota"], g_hat=d["G"], i_hat=d["I"],
    )  # fmt: skip
    b_hat, g_hat, i_hat, iota, n_periods, b0 = _geometry_fields(geo)
    gamma_c = _gamma_c_line(b_hat, g_hat, i_hat, iota, n_periods, b0, jnp.asarray(0.5 * math.pi),
                            12, 8, 80, 48, 64, 32, 320)[0]  # fmt: skip
    np.testing.assert_allclose(float(gamma_c), 5.5068002813148004e-11, rtol=0.02)


def test_grad_psi_avg_from_metric_is_flux_surface_average():
    """Nemov (1999) eq. (29) normalises with the flux-surface average of |grad psi|."""
    geo = FluxSurfaceGeometry.from_boozer(
        Path(__file__).parent / "ref" / "nonStelSym_tiny_geometryScheme12.bc",
        theta=jnp.linspace(0.0, 2.0 * math.pi, 33, endpoint=False),
        zeta=jnp.linspace(0.0, 2.0 * math.pi / 5, 33, endpoint=False),
        r_n_wish=0.5, geometry_scheme=12, compute_gpsipsi=True,
    )  # fmt: skip
    grad_psi = np.sqrt(np.asarray(geo.gpsipsi))
    weight = 1.0 / np.asarray(geo.d_hat)
    fsa = float(np.sum(grad_psi * weight) / np.sum(weight))
    assert abs(fsa / grad_psi.mean() - 1.0) > 5e-3  # the plain grid mean differs by ~1%
    result = bounce_averaged_transport(geo, n_pitch=16)
    np.testing.assert_allclose(float(result.grad_psi_avg), fsa, rtol=1e-12)


@pytest.mark.slow
def test_full_dke_one_over_nu_vanishes_in_a_quasisymmetric_field(tmp_path: Path) -> None:
    """Full-DKE ``D11* nu*`` -> 0 as ``nu* -> 0`` in a tokamak field, but stays flat with a second harmonic.

    A single-helicity field has no ripple-trapped particles (banana regime, ``D11* ~ nu*``); adding a
    helical harmonic of comparable size gives the 1/nu regime (``D11* nu*`` flat; Nemov et al. 1999).
    """
    nus = (1e-2, 1e-3, 1e-4)
    res = {1e-2: (21, 21, 40), 1e-3: (21, 21, 90), 1e-4: (21, 21, 160)}
    qs = [_d11_star_nu_star(tmp_path, eps_h=0.0, nu=nu, res=res[nu]) for nu in nus]
    ripple = [_d11_star_nu_star(tmp_path, eps_h=2 * _EPS_H, nu=nu, res=res[nu]) for nu in nus]
    # Measured D11* nu* at nu* = 1e-2, 1e-3, 1e-4: eps_h = 0: 1.3e-2, 3.1e-4, 3.8e-6 (falls 3600x);
    # eps_h = 2 * 0.05067: 6.8e-2, 2.7e-2, 2.3e-2 (flat to 0.84 over the last decade, 0.34 over two).
    # The 1e-4 values move by <1% when the angular grid goes 21 -> 31 and Nxi doubles.
    assert qs[2] < 0.1 * qs[0] and qs[2] < 0.1 * qs[1]
    assert 1 / 1.5 < ripple[2] / ripple[1] < 1.5
