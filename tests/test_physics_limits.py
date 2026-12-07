"""Analytic limits: Spitzer-Harm conductivity and Onsager symmetry.

Spitzer-Harm conductivity
=========================

With the ions an immobile Maxwellian background of charge ``Z`` and density
``n_e / Z``, the electron response to a parallel electric field solves, in
the ``L = 1`` Legendre channel,

    (C_ee + C_ei) f_1 = x e^{-x^2}

and the current is the moment ``sum_x w_x x^3 f_1``.  Dropping the
electron-electron collisions (``C_ee``) leaves the Lorentz gas.  The ratio of
the two currents is Spitzer and Harm's ``gamma_E(Z)`` (Phys. Rev. 89, 977,
1953, Table III): 0.5816, 0.6833, 0.7849 and 0.9225 for ``Z = 1, 2, 4, 16``.

The ions are made immobile by a mass of ``1e8`` electron masses, and the
Lorentz gas by an electron density of ``1e-14`` in a second build, which
removes ``C_ee`` while keeping ``C_ei`` unchanged.

Measured (float64, ``k = 0`` speed grid): 0.58193, 0.68577, 0.78533, 0.92338
at ``Nx = 8``, unchanged to five digits at ``Nx = 12, 16, 24``.  The largest
deviation from the four-digit table is 0.36 % (``Z = 2``); the assertion is
0.5 %, which the tabulated values' own precision allows.

Onsager symmetry of the thermal transport matrix
================================================

``RHSMode = 2`` returns the 3x3 matrix ``L`` mapping the density-gradient,
temperature-gradient and inductive-field drives to the particle flux, heat
flux and parallel flow.  SFINCS normalizes it so that Onsager symmetry reads
``L_ij = L_ji`` at ``E_r = 0`` for a self-adjoint collision operator
(Landreman, Smith, Mollen & Helander, Phys. Plasmas 21, 042503, 2014;
Helander & Sigmar, *Collisional Transport in Magnetized Plasmas*, 2002).

The discretization does not preserve the continuum self-adjointness exactly,
so the symmetry is a statement about the converged answer: the asymmetry
``|L_ij - L_ji| / max(|L_ij|, |L_ji|)`` must fall under refinement.  The two
radial-flux entries ``L_12, L_21`` share the kinetic operator and a drive of
the same parity and agree to roundoff at every resolution.

Measured (float64, ``nu_n = 0.1``, ``(Ntheta, Nzeta, Nxi, Nx)``):

====================  ====================  =================  =================
case                  rungs                 ``L_13`` vs ``L_31``  ``L_23`` vs ``L_32``
====================  ====================  =================  =================
PAS tokamak           (5,1,6,4)->(9,1,12,6)   2.2e-2 -> 2.1e-3   1.4e-2 -> 1.3e-3
PAS stellarator       (5,11,6,4)->(9,15,12,6) 3.0e-2 -> 1.1e-3   1.6e-2 -> 4.3e-3
full FP tokamak       (9,1,12,6)->(13,1,20,8) 4.5e-4 -> 8.6e-5   2.7e-3 -> 6.9e-5
====================  ====================  =================  =================

``L_12 = L_21`` to <= 1.2e-13 on both PAS cases.  With full Fokker-Planck
collisions and one species in a tokamak, ``L_11``, ``L_12`` and ``L_21``
themselves vanish: like-particle collisions conserve momentum, so the radial
particle flux is intrinsically ambipolar and zero (Helander & Sigmar, ch. 8).
Measured ``|L_11| / |L_22|`` = 1.6e-8 at ``(9,1,12,6)`` and 8.4e-10 at
``(13,1,20,8)``, against 0.14 with pitch-angle scattering, which does not
conserve momentum.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dkx.collisions import make_fokker_planck_v3_operator, make_improved_sugama_v3_operator
from dkx.phase_space import make_speed_grid, speed_grid_diff_matrices

#: Spitzer & Harm (1953), Table III: gamma_E(Z).
SPITZER_HARM_GAMMA_E = {1.0: 0.5816, 2.0: 0.6833, 4.0: 0.7849, 16.0: 0.9225}

ION_MASS = 1.0e8
LORENTZ_ELECTRON_DENSITY = 1.0e-14


def _electron_l1_block(
    z_ion: float, n_electron: float, n_x: int, sugama: bool = False, flow_order: int = 5
) -> tuple[np.ndarray, ...]:
    k = 0.0
    grid = make_speed_grid(n_x=n_x, k=k)
    x = np.asarray(grid.x, dtype=np.float64)
    weights = np.asarray(grid.dx_weights(k), dtype=np.float64)
    ddx, d2dx2 = speed_grid_diff_matrices(x, k=k)
    make = make_improved_sugama_v3_operator if sugama else make_fokker_planck_v3_operator
    op = make(
        x=x,
        x_weights=weights,
        ddx=ddx,
        d2dx2=d2dx2,
        **({"flow_order": flow_order} if sugama else {"x_grid_k": k, "nl": 3}),
        z_s=np.asarray([-1.0, z_ion]),
        m_hats=np.asarray([1.0, ION_MASS]),
        n_hats=np.asarray([n_electron, 1.0 / z_ion]),
        t_hats=np.asarray([1.0, 1.0]),
        nu_n=1.0,
        krook=0.0,
        n_xi=3,
        n_xi_for_x=np.full((n_x,), 3, dtype=np.int32),
    )
    return x, weights, np.asarray(op.mat)[0, 0, 1]


def _current(z_ion: float, n_electron: float, n_x: int, sugama: bool = False, flow_order: int = 5) -> float:
    x, weights, block = _electron_l1_block(z_ion, n_electron, n_x, sugama, flow_order)
    response = np.linalg.solve(block, x * np.exp(-x * x))
    return float(np.sum(weights * x**3 * response))


@pytest.mark.parametrize("z_ion", sorted(SPITZER_HARM_GAMMA_E))
def test_full_fokker_planck_reproduces_the_spitzer_harm_conductivity(z_ion: float) -> None:
    n_x = 8
    ratio = _current(z_ion, 1.0, n_x) / _current(z_ion, LORENTZ_ELECTRON_DENSITY, n_x)
    expected = SPITZER_HARM_GAMMA_E[z_ion]
    assert abs(ratio - expected) / expected < 5e-3, (z_ion, ratio, expected)


#: The improved Sugama model against the same table. SFINCS has no Sugama operator, so
#: Spitzer-Harm is the external reference. The l = 1 correction of Sugama et al. (2019),
#: Eqs. 40-43, projects the Landau friction onto K Laguerre flow moments; Frei, Ernst &
#: Ricci (2022) find the conductivity within 1 % of Coulomb for all Z. Without it
#: (flow_order = 0) the model is 11.1, 9.8, 7.8 and 3.1 % low at Z = 1, 2, 4, 16.
@pytest.mark.parametrize(("flow_order", "tol"), [(0, 0.12), (2, 0.025), (5, 0.01)])
@pytest.mark.parametrize("z_ion", sorted(SPITZER_HARM_GAMMA_E))
def test_improved_sugama_conductivity_against_spitzer_harm(z_ion: float, flow_order: int, tol: float) -> None:
    ratio = _current(z_ion, 1.0, 8, True, flow_order) / _current(z_ion, LORENTZ_ELECTRON_DENSITY, 8, True, flow_order)
    deviation = ratio / SPITZER_HARM_GAMMA_E[z_ion] - 1.0
    assert abs(deviation) < tol, (z_ion, flow_order, deviation)
    if flow_order == 0:
        assert deviation < -0.03


# =============================================================================
# Onsager symmetry of the RHSMode = 2 thermal transport matrix
# =============================================================================

TRANSPORT_DECK = """\
&general
  RHSMode = 2
/
&geometryParameters
  geometryScheme = 1
  epsilon_t = -0.07d+0
  epsilon_h = {epsilon_h}d+0
  iota = 0.4542d+0
  GHat = {g_hat}d+0
  IHat = 0d+0
  helicity_l = 2
  helicity_n = 10
  B0OverBBar = 1d+0
/
&speciesParameters
  Zs = 1
  mHats = 1
  nHats = 1.0d+0
  THats = 1.0d+0
/
&physicsParameters
  Delta = 4.5694d-3
  alpha = 1.0d+0
  nu_n = 0.1d+0
  Er = {er}d+0
  collisionOperator = {collision_operator}
  includeXDotTerm = {full}
  includeElectricFieldTermInXiDot = {full}
  useDKESExBDrift = {dkes}
  includePhi1 = .false.
/
&resolutionParameters
  Ntheta = {n_theta}
  Nzeta = {n_zeta}
  Nxi = {n_xi}
  NL = 4
  Nx = {n_x}
  solverTolerance = 1d-12
/
&otherNumericalParameters
  Nxi_for_x_option = 0
/
&preconditionerOptions
/
&export_f
  export_full_f = .false.
  export_delta_f = .false.
/
"""

#: (label, collisionOperator, epsilon_h, coarse rung, fine rung)
ONSAGER_CASES = [
    ("pas-tokamak", 1, 0.0, (5, 1, 6, 4), (9, 1, 12, 6)),
    ("pas-stellarator", 1, 0.05, (5, 11, 6, 4), (9, 15, 12, 6)),
    ("fokker-planck-tokamak", 0, 0.0, (9, 1, 12, 6), (13, 1, 20, 8)),
]

#: SFINCS's E_r normalization: ``Er`` is ``-dPhiHat/drHat``.  ``Er = 10`` changes ``L_13`` of
#: the stellarator deck threefold, so the E_r terms are not a perturbation there.
STRONG_ER = 10.0


def _transport_matrix(
    tmp_path: Path,
    collision_operator: int,
    epsilon_h: float,
    rung: tuple[int, int, int, int],
    er: float = 0.0,
    g_hat: float = 3.7481,
    full_trajectories: bool = False,
) -> np.ndarray:
    from dkx.run import run_transport_matrix

    n_theta, n_zeta, n_xi, n_x = rung
    deck = tmp_path / f"onsager_{collision_operator}_{n_theta}_{n_zeta}_{n_xi}_{n_x}_{er}_{g_hat}_{full_trajectories}.namelist"
    deck.write_text(
        TRANSPORT_DECK.format(
            collision_operator=collision_operator,
            epsilon_h=epsilon_h,
            er=er,
            g_hat=g_hat,
            full=".true." if full_trajectories else ".false.",
            dkes=".false." if full_trajectories else ".true.",
            n_theta=n_theta,
            n_zeta=n_zeta,
            n_xi=n_xi,
            n_x=n_x,
        )
    )
    return np.asarray(run_transport_matrix(deck, emit=None).transport_matrix, dtype=float)


def test_rounding_floor_rejects_a_perturbed_pas_tokamak_state(monkeypatch) -> None:
    """The weak singular direction hides state error from the residual norm."""
    import jax
    import jax.numpy as jnp

    import dkx.solve_direct as direct
    from dkx.drift_kinetic import KineticOperator
    from dkx.namelist import parse_sfincs_input_text
    from dkx.solve import solve
    from dkx.solve_common import _backward_error_floor, _operator_norm_estimate, _pinned_matvecs

    text = TRANSPORT_DECK.format(
        collision_operator=1, epsilon_h=0.0, er=0.0, g_hat=3.7481,
        full=".false.", dkes=".true.", n_theta=5, n_zeta=1, n_xi=6, n_x=4,
    )
    op = KineticOperator.from_namelist(parse_sfincs_input_text(text))
    rhs = op.rhs(1)[:, None]
    tol = 1e-12
    stable = solve(op, rhs, method="direct", tol=tol, emit=None)
    assert stable.converged

    action = _pinned_matvecs(op)[0]
    apply = jax.vmap(action, in_axes=1, out_axes=1)
    _, _, right_vectors = np.linalg.svd(np.asarray(apply(jnp.eye(op.total_size))))
    perturbation = right_vectors[-1, :, None] * (5e-8 * np.linalg.norm(stable.x))
    refine = direct._direct_refine

    def perturb_state(operator, factors, b, **kwargs):
        state, _ = refine(operator, factors, b, **kwargs)
        state += perturbation
        return state, b - np.asarray(apply(jnp.asarray(state)))

    monkeypatch.setattr(direct, "_direct_refine", perturb_state)
    result = solve(op, rhs, method="direct", tol=tol, emit=None)
    residual = float(result.residual_norms[0])
    floor = _backward_error_floor(
        _operator_norm_estimate(action, op.total_size), np.linalg.norm(result.x), np.linalg.norm(rhs),
    )
    assert tol * np.linalg.norm(rhs) < residual < float(floor)
    assert not result.converged


def _asymmetry(matrix: np.ndarray, i: int, j: int) -> float:
    return abs(matrix[i, j] - matrix[j, i]) / max(abs(matrix[i, j]), abs(matrix[j, i]))


def _onsager_gap(matrix: np.ndarray) -> float:
    """``max |L_ij - L_ji| / sqrt(|L_ii L_jj|)``: the Cauchy-Schwarz scale, finite where an off-diagonal crosses zero."""
    return max(
        abs(matrix[i, j] - matrix[j, i]) / np.sqrt(abs(matrix[i, i] * matrix[j, j])) for i, j in ((0, 1), (0, 2), (1, 2))
    )


@pytest.mark.parametrize(
    ("label", "collision_operator", "epsilon_h", "coarse", "fine"),
    ONSAGER_CASES,
    ids=[case[0] for case in ONSAGER_CASES],
)
def test_thermal_transport_matrix_becomes_onsager_symmetric_under_refinement(
    tmp_path: Path,
    label: str,
    collision_operator: int,
    epsilon_h: float,
    coarse: tuple[int, int, int, int],
    fine: tuple[int, int, int, int],
) -> None:
    """``L_13 = L_31`` and ``L_23 = L_32`` in the limit; each gap falls >= 3x.

    Asserted: the fine-rung asymmetry is at most a third of the coarse one
    and below 5e-3 (measured 2.7x to 39x reductions, fine values 6.9e-5 to
    4.3e-3; see the module table).  On the pitch-angle-scattering cases the
    radial block is symmetric to roundoff, asserted at 1e-10.
    """
    low = _transport_matrix(tmp_path, collision_operator, epsilon_h, coarse)
    high = _transport_matrix(tmp_path, collision_operator, epsilon_h, fine)
    for i, j in ((0, 2), (1, 2)):
        before, after = _asymmetry(low, i, j), _asymmetry(high, i, j)
        assert after < before / 3.0, (label, i, j, before, after)
        assert after < 5e-3, (label, i, j, after)
    if collision_operator == 1:
        assert _asymmetry(low, 0, 1) < 1e-10, label
        assert _asymmetry(high, 0, 1) < 1e-10, label


def test_fokker_planck_stellarator_matrix_is_onsager_symmetric_at_finite_er(tmp_path: Path) -> None:
    """DKES trajectories keep ``L`` symmetric at any ``E_r`` (Landreman et al. 2014, section VI).

    Full Fokker-Planck collisions, ``epsilon_h = 0.05``, ``Er = 10``.  Because ``L_13`` changes
    sign between rungs, the gap is measured on the Cauchy-Schwarz scale ``sqrt(|L_ii L_jj|)``.
    Measured: 2.1e-2, 4.9e-3, 1.7e-3, 7.7e-4 at ``(5,11,6,4)``, ``(7,11,10,5)``, ``(9,15,12,6)``,
    ``(11,15,16,7)``.  Asserted on the last two of these rungs: a reduction of at least 3x, and
    below 2e-3.
    """
    low = _transport_matrix(tmp_path, 0, 0.05, (7, 11, 10, 5), er=STRONG_ER)
    high = _transport_matrix(tmp_path, 0, 0.05, (11, 15, 16, 7), er=STRONG_ER)
    assert _onsager_gap(high) < min(_onsager_gap(low) / 3.0, 2e-3), (_onsager_gap(low), _onsager_gap(high))


def test_er_and_field_orientation_symmetries_of_the_full_trajectory_matrix(tmp_path: Path) -> None:
    """Two exact symmetries hold for every trajectory model; Onsager symmetry does not (full trajectories).

    1. ``L(E_r) = L(-E_r)`` in a stellarator-symmetric field (Landreman et al. 2014, section VI:
       reversing theta, zeta, v_par and dPhi/dpsi maps the kinetic equation onto itself).
    2. ``L(-G) = -D L D`` with ``D = diag(1, 1, -1)``.  In Boozer form ``b.grad`` carries
       ``1/(G + iota I)`` while the radial drift and the E x B drift carry ``G/(G + iota I)``,
       so ``G -> -G`` (``I = 0``) reverses the parallel streaming and nothing else.  Conjugating
       with the pitch parity ``xi -> -xi`` undoes that: the radial drives and outputs are even
       in ``xi``, the inductive drive and the flow odd, and the normalization of row and column
       3 carries ``sign(G)``.  Read with ``psi -> -psi``, ``G -> -G`` is the field reversal
       ``B -> -B`` at fixed ``E_r`` reversed, so the Onsager-Casimir relation
       ``L_ij(E_r, B) = +-L_ji(E_r, -B)`` reduces, with 1. and 2., to the symmetry of ``L``
       itself.  Reversing ``iota`` alone is not a field reversal here: it moves the helical
       resonance and changes ``L_13`` by a factor of three.

    With the full trajectories (the E_r terms in xi-dot and x-dot) ``L`` is not symmetric at
    finite ``E_r`` (same section): the gap is 0.90 at this rung and 0.57 at ``(7,11,10,5)``,
    asserted above 0.1 so the E_r terms are seen to act.  Measured for 1. and 2.: 1e-14 and
    5e-17 relative to the diagonal scale; asserted below 1e-10.
    """
    rung, kw = (5, 11, 6, 4), {"full_trajectories": True}
    base = _transport_matrix(tmp_path, 0, 0.05, rung, er=STRONG_ER, **kw)
    scale = np.sqrt(np.abs(np.outer(np.diag(base), np.diag(base))))
    reversed_er = _transport_matrix(tmp_path, 0, 0.05, rung, er=-STRONG_ER, **kw)
    reversed_g = _transport_matrix(tmp_path, 0, 0.05, rung, er=STRONG_ER, g_hat=-3.7481, **kw)
    parity = np.diag([1.0, 1.0, -1.0])
    assert np.max(np.abs(reversed_er - base) / scale) < 1e-10
    assert np.max(np.abs(reversed_g + parity @ base @ parity) / scale) < 1e-10
    assert _onsager_gap(base) > 0.1


def test_like_particle_fokker_planck_collisions_give_no_tokamak_particle_flux(
    tmp_path: Path,
) -> None:
    """Momentum conservation makes the single-species tokamak particle flux vanish.

    With full Fokker-Planck collisions ``|L_11| / |L_22|`` is 1.6e-8 at
    ``(9,1,12,6)``; asserted below 1e-6.  Pitch-angle scattering on the same
    deck gives 0.14, asserted above 1e-2, which is what makes the first
    assertion a statement about momentum conservation and not about the deck.
    """
    rung = (9, 1, 12, 6)
    full = _transport_matrix(tmp_path, 0, 0.0, rung)
    pas = _transport_matrix(tmp_path, 1, 0.0, rung)
    assert abs(full[0, 0]) / abs(full[1, 1]) < 1e-6, full
    assert abs(pas[0, 0]) / abs(pas[1, 1]) > 1e-2, pas


# ---------------------------------------------------------------------------
# Monoenergetic D11*: the radial convention
# ---------------------------------------------------------------------------

#: W7-X EIM at s = 0.2, nu/v = 0.0160133 1/m, 11x23x48, DKES trajectories. NTX on the same
#: booz_xform surface (psi_p = 1, i.e. D11 per unit psi^2, DKES units) gives 1.09555e-3.
NTX_W7X_EIM_D11_PSI = 1.0955489e-3


def _w7x_d11_psi(tmp_path: Path, psi_a_scale: float) -> tuple[float, float]:
    import re

    from dkx.monoenergetic import monoenergetic_database

    deck = (Path(__file__).parents[1] / "validation/inputs/w7x_eim_mdke.input.namelist").read_text()
    for name, value in (("Ntheta", 11), ("Nzeta", 23), ("Nxi", 48)):
        deck = re.sub(rf"(?m)^(\s*{name}\s*=).*$", rf"\g<1> {value}", deck)
    psi_a = float(re.search(r"psiAHat\s*=\s*(\S+)", deck).group(1).replace("d", "e"))
    deck = re.sub(r"(?m)^(\s*psiAHat\s*=).*$", rf"\g<1> {psi_a * psi_a_scale!r}", deck)
    (tmp_path / "input.namelist").write_text(deck)
    db = monoenergetic_database(tmp_path / "input.namelist", [0.11098461238458954], [0.0], tol=1e-10)
    b0, r_major = float(db.b0_over_bbar), abs(float(db.g_hat)) / float(db.b0_over_bbar)
    d11_star = float(np.ravel(db.d11_star)[0])
    # D11* = D11_psi (dr/dpsi)^2 8 R0 B0^2 iota / pi with dpsi/dr = B0 r_hat
    return d11_star, d11_star * np.pi / (8 * r_major * b0**2 * abs(float(db.iota))) * (b0 * float(db.r_hat)) ** 2


def test_monoenergetic_d11_in_psi_units_matches_ntx_and_d11_star_follows_the_flux(tmp_path: Path) -> None:
    """D11* divides D11 by DKX's dpsi/dr = B0 r_hat, so it moves with the deck's psiAHat; D11 per psi^2 does not.

    A deck whose psiAHat is not the equilibrium's toroidal flux (here the W7-X EIM value 0.3032) normalizes by
    the wrong dpsi/dr and looks 10 % away from codes that use the file's flux (MONKES, YANCC).
    """
    d11_star, d11_psi = _w7x_d11_psi(tmp_path, 1.0)
    assert d11_psi == pytest.approx(NTX_W7X_EIM_D11_PSI, rel=1e-3)
    scaled_star, scaled_psi = _w7x_d11_psi(tmp_path, 1.2)
    assert scaled_psi == pytest.approx(d11_psi, rel=1e-9)
    assert scaled_star == pytest.approx(d11_star / 1.2, rel=1e-9)


# ---------------------------------------------------------------------------
# Monoenergetic D11*: the tokamak plateau
# ---------------------------------------------------------------------------

PLATEAU_DECK = """\
&general
  RHSMode = 3
/
&geometryParameters
  geometryScheme = 1
  epsilon_t = -1d-3
  epsilon_h = 0d+0
  iota = 0.4d+0
  GHat = 3.7d+0
  IHat = 0d+0
  B0OverBBar = 1d+0
  psiAHat = 6.845d-6
  aHat = 3.7d-3
  inputRadialCoordinate = 3
  rN_wish = 1.0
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
  Ntheta = 7
  Nzeta = 1
  Nxi = 80
  Nx = 1
  solverTolerance = 1d-10
/
"""


def test_tokamak_plateau_d11_is_the_resonant_particle_closed_form(tmp_path: Path) -> None:
    """``D11* = 1`` in the plateau regime of a large-aspect-ratio tokamak.

    With ``B = B0 (1 - eps cos theta)`` the radial drift is ``v_r = v_d (1 + xi^2) sin theta``,
    ``v_d = m v^2 / (2 Z e R0 B0)``.  In the plateau regime, ``eps^(3/2) << nu* << 1``, only
    particles with ``xi`` near zero respond, through the resonance ``pi delta(k v xi)`` with
    ``k = iota / R0``:

        D11 = < int dxi/2  v_r^2  pi delta(iota v xi / R0) > = (pi / 4) v_d^2 R0 / (iota v),

    independent of ``eps`` and of the collision operator.  That is the normalization ``D11^p``
    of :mod:`dkx.monoenergetic`, so the closed form is ``D11* = 1``.  The deck sets
    ``eps = 1e-3`` (``eps^(3/2) = 3.2e-5``) at ``nu* = 2.1e-3``; ``psiAHat = B0 a^2 / 2`` with
    ``a = eps R0`` keeps DKX's ``eps_t = r / R0`` equal to the field's ``eps``.

    Measured: ``D11* = 1.0024`` at ``(Ntheta, Nxi) = (7, 80)``, unchanged to 1e-6 from ``(7, 32)`` to
    ``(17, 160)``; 1.010, 1.035, 1.107 at ``nu* = 6.3e-3, 2.1e-2, 6.3e-2`` (the rise toward
    Pfirsch-Schlueter).  Asserted within 1%.
    """
    from dkx.monoenergetic import monoenergetic_database

    (tmp_path / "input.namelist").write_text(PLATEAU_DECK)
    db = monoenergetic_database(tmp_path / "input.namelist", [1e-3], [0.0], tol=1e-10)
    assert float(np.ravel(db.nu_star)[0]) == pytest.approx(2.09e-3, rel=1e-3)
    assert float(np.ravel(db.d11_star)[0]) == pytest.approx(1.0, abs=0.01)
