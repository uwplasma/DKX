"""Momentum correction of pitch-angle solves: physics anchors and AD gate.

Gates for :mod:`dkx.momentum_correction`, the moment method of H. Sugama and
S. Nishimura, Phys. Plasmas 9, 4637 (2002), as applied by H. Maassberg,
C. D. Beidler and Y. Turkin, Phys. Plasmas 16, 072504 (2009).  Every deck is a
small tokamak (geometryScheme 1) solved three ways on the same grid: plain
pitch-angle scattering (PAS), PAS with the correction, and the full linearized
Fokker-Planck operator (FP), which is the truth the correction is held to.

Measured 2026-10-04 (fluxes 2026-12-04, iterated split), float64, on the decks below:

=============================================  ======================
quantity                                       measured
=============================================  ======================
p+e tokamak ``<j.B>``: PAS / FP - 1            +0.084
p+e ``<j.B>`` corrected / FP - 1, 1..5 Sonine  +0.159 -0.113 -0.056 -0.048 -0.046
p+e ``sum_a Z_a Gamma_a / Gamma_i``            PAS 0.96, corrected 1.5e-3, FP 3.2e-3
p+e ``Gamma_i`` corrected / FP (3 Sonine)      0.971
H+C6 ``<j.B>``: PAS / FP - 1                   -0.843
H+C6 ``<j.B>`` corrected / FP - 1, 1..5 Sonine -0.027 -0.028 -0.031 -0.025 -0.024
=============================================  ======================
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

_TWO_SPECIES_DECK = """\
&general
  RHSMode = 1
  saveMatricesAndVectorsInBinary = .false.
/
&geometryParameters
  geometryScheme = 1
  inputRadialCoordinate = 3
  rN_wish = 0.3
  B0OverBBar = 1.0d+0
  GHat = 1.0d+0
  IHat = 0.0d+0
  iota = 1.31d+0
  epsilon_t = 0.1d+0
  epsilon_h = 0.0d+0
  helicity_l = 1
  helicity_n = 1
  psiAHat = 0.045d+0
  aHat = 0.1
/
&speciesParameters
  Zs = 1 6
  mHats = 1.0d+0 6.0d+0
  nHats = 0.6d+0 0.0667d+0
  THats = 0.5d+0 0.5d+0
  dNHatdrHats = -6.0d+0 -0.5d+0
  dTHatdrHats = -3.0d+0 -3.0d+0
/
&physicsParameters
  Delta = 4.5694d-3
  alpha = 1.0d+0
  nu_n = 8.4774d-3
  Er = 0.0d+0
  collisionOperator = {collop}
  includeXDotTerm = .true.
  includeElectricFieldTermInXiDot = .true.
  includePhi1 = .false.
/
&resolutionParameters
  Ntheta = 9
  Nzeta = 1
  Nxi = 12
  NL = 4
  Nx = 6
  solverTolerance = 1d-9
/
&otherNumericalParameters
  Nxi_for_x_option = 0
  xGridScheme = 5
/
&preconditionerOptions
/
"""

_P_E = {"Zs = 1 6": "Zs = 1 -1", "mHats = 1.0d+0 6.0d+0": "mHats = 1.0d+0 5.446d-4",
        "nHats = 0.6d+0 0.0667d+0": "nHats = 0.6d+0 0.6d+0",
        "dNHatdrHats = -6.0d+0 -0.5d+0": "dNHatdrHats = -6.0d+0 -6.0d+0"}  # fmt: skip


def _operators(sub=None):
    from dkx.drift_kinetic import kinetic_operator_from_namelist
    from dkx.namelist import parse_sfincs_input_text

    def build(collop):
        text = _TWO_SPECIES_DECK.format(collop=collop)
        for old, new in (sub or {}).items():
            text = text.replace(old, new)
        return kinetic_operator_from_namelist(parse_sfincs_input_text(text))

    return build(1), build(0)


def _moments(op, state):
    from dkx.run import profile_moments_from_operator

    m = profile_moments_from_operator(op, state)
    flux = np.asarray(m["particleFlux_vm_psiHat"]).ravel()
    return float(np.asarray(m["FSABjHat"]).reshape(())), flux


@pytest.fixture(scope="module")
def electron_ion():
    from dkx.momentum_correction import momentum_corrected_solve
    from dkx.solve import solve

    pas, fp = _operators(_P_E)
    return pas, fp, solve(fp, fp.rhs(), emit=None).x, momentum_corrected_solve(pas, fp)


def test_electron_ion_bootstrap_matches_fokker_planck(electron_ion) -> None:
    """Three Sonine moments: ``<j.B>`` within 6% of FP (PAS: +8.4%)."""
    pas, fp, x_fp, result = electron_ion
    j_fp, _ = _moments(fp, x_fp)
    j_pas, _ = _moments(pas, result.uncorrected_state)
    j_corr, _ = _moments(pas, result.state)
    assert j_corr == pytest.approx(float(result.fsab_j), rel=1e-12)
    assert j_pas == pytest.approx(float(result.uncorrected_fsab_j), rel=1e-12)
    assert abs(j_corr / j_fp - 1.0) < 0.065  # measured -0.0557
    assert abs(j_corr / j_fp - 1.0) < 0.75 * abs(j_pas / j_fp - 1.0)


def test_corrected_fluxes_are_intrinsically_ambipolar(electron_ion) -> None:
    """In a tokamak, momentum conservation makes ``sum_a Z_a Gamma_a`` vanish.

    PAS breaks it; the corrected model operator conserves total parallel
    momentum exactly (the projection is weighted by ``nu_D``), so the
    back-substituted fluxes are ambipolar to the deck's discretization level,
    like FP's (measured 3.2e-3 FP, 1.5e-3 corrected, 0.96 PAS).
    """
    pas, fp, x_fp, result = electron_ion
    z = np.asarray(pas.z_s)
    _, g_fp = _moments(fp, x_fp)
    _, g_pas = _moments(pas, result.uncorrected_state)
    _, g_corr = _moments(pas, result.state)
    assert abs(z @ g_fp) < 1e-2 * abs(g_fp[0])
    assert abs(z @ g_pas) > 0.5 * abs(g_pas[0])
    assert abs(z @ g_corr) < 1e-2 * abs(g_corr[0])
    assert g_corr[0] == pytest.approx(g_fp[0], rel=0.05)


def test_impurity_friction_restores_the_bootstrap_current() -> None:
    """H + C6+: PAS lets the impurity slip (``<j.B>`` 84% low); friction locks it.

    The correction is within 4% of FP from one Sonine term on, with the friction
    evaluated once and passed in, as an optimization row would cache it.
    """
    from dkx.momentum_correction import friction_drives, momentum_corrected_solve
    from dkx.solve import solve

    pas, fp = _operators()
    j_fp, _ = _moments(fp, solve(fp, fp.rhs(), emit=None).x)
    for n in (1, 3):
        result = momentum_corrected_solve(pas, friction=friction_drives(pas, fp, n), n_sonine=n)
        assert float(result.uncorrected_fsab_j) / j_fp < 0.2
        assert abs(float(result.fsab_j) / j_fp - 1.0) < 0.04  # measured -0.027, -0.031


def test_a_missed_tolerance_is_reported_not_returned() -> None:
    """The refined PAS solves are held to ``tol`` (they reach ~1e-13 here)."""
    from dkx.momentum_correction import friction_drives, momentum_corrected_solve

    pas, fp = _operators()
    friction = friction_drives(pas, fp, 1)
    with pytest.raises(RuntimeError, match="momentum-corrected PAS solve"):
        momentum_corrected_solve(pas, friction=friction, n_sonine=1, tol=1e-16, refine=0, differentiable=False)


def test_gradient_matches_finite_differences(electron_ion) -> None:
    """``d<j.B>/d(dT/dpsi)``, reverse and forward mode, through the PAS solves and the moment system."""
    import dataclasses

    import jax
    import jax.numpy as jnp

    from dkx.momentum_correction import friction_drives, momentum_corrected_solve

    pas, fp, _, _ = electron_ion
    friction = friction_drives(pas, fp)

    def current(scale):
        op = dataclasses.replace(pas, dt_hat_dpsi_hat=pas.dt_hat_dpsi_hat * scale)
        return momentum_corrected_solve(op, friction=friction).fsab_j

    one = jnp.asarray(1.0)
    eps = 1e-4
    fd = (current(one + eps) - current(one - eps)) / (2 * eps)
    np.testing.assert_allclose(float(jax.grad(current)(one)), float(fd), rtol=1e-6)
    np.testing.assert_allclose(float(jax.jvp(current, (one,), (one,))[1]), float(fd), rtol=1e-6)


def test_retired_names_explain_themselves() -> None:
    import dkx.momentum_correction as mc
    from dkx.api import momentum_corrected_bootstrap
    from dkx.monoenergetic import MonoenergeticDatabase

    with pytest.raises(AttributeError, match="momentum_corrected_solve"):
        mc.parallel_viscosity  # noqa: B018
    with pytest.raises(AttributeError):
        mc.not_a_name  # noqa: B018
    with pytest.raises(TypeError, match="no longer takes a monoenergetic database"):
        momentum_corrected_bootstrap(MonoenergeticDatabase.__new__(MonoenergeticDatabase))
    with pytest.raises(ValueError, match="n_sonine"):
        mc._laguerre(np.zeros(3), 0)


def test_bootstrap_term_collision_model_option() -> None:
    from dkx.bootstrap import KineticBootstrapMismatch

    profiles = object()
    term = KineticBootstrapMismatch(profiles, collision_model="pas+momentum_correction")
    assert term.momentum_correction and term.collision_operator == 1
    assert KineticBootstrapMismatch(profiles, collision_model="fokker_planck").collision_operator == 0
    with pytest.raises(ValueError, match="collision_model"):
        KineticBootstrapMismatch(profiles, collision_model="sugama")
    # The corrected solve runs at the fixed er_kV_per_m, so it cannot follow an ambipolar root.
    with pytest.raises(ValueError, match="ambipolar"):
        KineticBootstrapMismatch(profiles, collision_model="pas+momentum_correction", ambipolar=True)


def test_friction_first_set_up_under_a_trace_is_concrete_and_reused() -> None:
    import jax

    from dkx.bootstrap import KineticBootstrapMismatch

    profiles = SimpleNamespace(ne_coeffs=[1e19], Te_coeffs=[1e3, -500.0], Ti_coeffs=[1e3, -500.0])
    traced, eager = (
        KineticBootstrapMismatch(profiles, [0.375], collision_model="pas+momentum_correction",
                                 resolution=dict(Ntheta=5, Nzeta=5, Nxi=8, NL=4, Nx=3)) for _ in range(2)
    )  # fmt: skip
    jax.eval_shape(lambda x: (traced._setup(13, 2), x)[1], 0.0)
    held = traced._setup(13, 2)
    eager._setup(13, 2)
    assert traced._setup(13, 2) is held
    for a, b in zip(jax.tree_util.tree_leaves(traced._friction), jax.tree_util.tree_leaves(eager._friction), strict=True):
        assert not isinstance(a, jax.core.Tracer)
        np.testing.assert_array_equal(a, b)


def test_e_star_follows_landreman_and_flags_a_strong_field() -> None:
    """``E*`` read off the operator is Landreman et al.'s ``c G dPhi/dpsi/(iota v B0)``.

    Phys. Plasmas 21, 042503 (2014), :func:`dkx.validity.normalized_radial_electric_field`;
    the operator's version takes the surface average of ``1/B`` for ``1/B0``
    (here ``B0 <1/B> = 1.015``).  The correction flags fields above
    ``E_STAR_TRAJECTORY_AGREEMENT`` (1/3), or above 0.05 with a single split.
    """
    from dkx.momentum_correction import _e_star, _fsa, friction_drives, momentum_corrected_solve
    from dkx.validity import normalized_radial_electric_field

    for er, iterations in ((10.0, 0), (60.0, 1)):
        pas, fp = _operators({**_P_E, "Er = 0.0d+0": f"Er = {er}"})
        expected = normalized_radial_electric_field(
            alpha=1.0, delta=4.5694e-3, g_hat=1.0, iota=1.31, b0_over_bbar=1.0,
            dphi_hat_dpsi_hat=pas.dphi_hat_dpsi_hat_kinetic, t_hat=pas.t_hat, m_hat=pas.m_hat)  # fmt: skip
        np.testing.assert_allclose(_e_star(pas), expected * _fsa(pas, 1.0 / pas.b_hat), rtol=1e-12)
        result = momentum_corrected_solve(pas, friction=friction_drives(pas, fp, 1),
                                          n_sonine=1, iterations=iterations)
        assert bool(result.strong_field)
        np.testing.assert_allclose(result.e_star, _e_star(pas))


def test_radial_current_stays_ambipolar_with_a_radial_electric_field() -> None:
    """Axisymmetric p + e at ``E* = 0.27``: ``sum_a Z_a Gamma_a`` stays near zero.

    Intrinsic ambipolarity holds for any ``E_r`` with the full trajectories
    (Landreman et al., Phys. Plasmas 21, 042503, 2014).  A single split of the
    Pfirsch-Schlueter flow (``iterations=0``) leaves ``sum_a Z_a Gamma_a / Gamma_i``
    at 0.062 at ``E* = 0.09`` and 0.59 at 0.27, with ``Gamma_i`` +3.3% and +130%
    against FP; the iterated model equation gives 2.2e-3 and -5.5e-4, ``Gamma_i``
    -2.8% and -2.0%, ``<j.B>`` -5.5% and -5.4%.  FP: 1.6e-3 and -4.6e-3.
    """
    from dkx.momentum_correction import friction_drives, momentum_corrected_solve
    from dkx.solve import solve

    pas, fp = _operators({**_P_E, "Er = 0.0d+0": "Er = 30.0"})
    j_fp, g_fp = _moments(fp, solve(fp, fp.rhs(), emit=None).x)
    result = momentum_corrected_solve(pas, friction=friction_drives(pas, fp), differentiable=False)
    j, g = _moments(pas, result.state)
    assert result.passes == 8
    assert abs(np.asarray(pas.z_s) @ g) < 5e-3 * abs(g[0])
    assert g[0] == pytest.approx(g_fp[0], rel=0.04)
    assert j == pytest.approx(j_fp, rel=0.065)


def test_loose_eager_solve_matches_the_strict_one_with_a_radial_electric_field() -> None:
    """At ``E_r != 0`` the PAS solves are not the truncated elimination; the eager call
    stops them at 1e-3 and refines, and must land on the strict (differentiable) answer."""
    from dkx.momentum_correction import friction_drives, momentum_corrected_solve

    pas, fp = _operators({**_P_E, "Er = 0.0d+0": "Er = 10.0"})
    friction = friction_drives(pas, fp)
    eager, strict = (_moments(pas, momentum_corrected_solve(pas, friction=friction, differentiable=d,
                                                            iterations=0).state)
                     for d in (False, True))  # fmt: skip
    assert eager[0] == pytest.approx(strict[0], rel=1e-6)
    np.testing.assert_allclose(eager[1], strict[1], rtol=1e-5)


_ONE_SPECIES = {"RHSMode = 1": "RHSMode = 2", "Zs = 1 6": "Zs = 1", "mHats = 1.0d+0 6.0d+0": "mHats = 1.0d+0",
                "nHats = 0.6d+0 0.0667d+0": "nHats = 1.0d+0", "THats = 0.5d+0 0.5d+0": "THats = 1.0d+0",
                "dNHatdrHats = -6.0d+0 -0.5d+0": "dNHatdrHats = 0.0d+0",
                "dTHatdrHats = -3.0d+0 -3.0d+0": "dTHatdrHats = 0.0d+0", "Nxi = 12": "Nxi = 16"}  # fmt: skip


def test_transport_matrix_is_symmetric_and_carries_no_particle_flux() -> None:
    """One ion species, ``RHSMode = 2`` tokamak: Onsager symmetry and intrinsic ambipolarity.

    With a momentum-conserving operator an axisymmetric field carries no
    single-species particle flux (``L11 = L12 = L21 = 0``) and the matrix is
    symmetric (Onsager).  Measured on this deck (9x1x16x6):

    ====================================  ==========  ==========  =========
    quantity                              FP          corrected   PAS
    ====================================  ==========  ==========  =========
    ``|L11| / |L22|``                     3.1e-7      1.2e-4      0.26
    ``|L12| / |L22|``                     2.1e-5      9.7e-5      0.42
    ``|L13 - L31|`` / max                 6.6e-4      6.8e-4      8.1e-4
    ``|L23 - L32|`` / max                 4.5e-4      3.2e-3      8.1e-4
    ``L13``, ``L31``, ``L33`` / FP - 1    --          2e-5, -5e-6, -3.2e-3
    ``L22``, ``L23``, ``L32`` / FP - 1    --          -0.140, -0.037, -0.039
    ====================================  ==========  ==========  =========

    The correction conserves momentum exactly in velocity space; ``L11`` stays at
    the level of its Pfirsch-Schlueter split.  The ion heat conductivity ``L22``
    is 14% low with 2, 3 or 4 Sonine terms: PAS on the non-Sonine remainder lacks
    energy scattering, which the heat flux feels and the current does not.
    """
    import jax.numpy as jnp

    from dkx.moments import transport_matrix_from_state_vectors
    from dkx.momentum_correction import friction_drives, momentum_corrected_solve
    from dkx.solve import solve
    from dkx.writer import operator_containers

    pas, fp = _operators(_ONE_SPECIES)
    friction = friction_drives(pas, fp)

    def matrix(op, states):
        return np.asarray(transport_matrix_from_state_vectors(
            *operator_containers(op), jnp.stack(states), rhs_mode=2, delta=op.delta, alpha=op.alpha,
            g_hat=1.0, i_hat=0.0, iota=1.31, b0_over_bbar=1.0))  # fmt: skip

    m_fp = matrix(fp, list(solve(fp, jnp.stack([fp.rhs(w) for w in (1, 2, 3)], axis=1), emit=None).x.T))
    m = matrix(pas, [momentum_corrected_solve(pas, rhs=pas.rhs(w), friction=friction).state for w in (1, 2, 3)])
    assert max(abs(m[0, 0]), abs(m[0, 1]), abs(m[1, 0])) < 1e-3 * abs(m[1, 1])
    for i, j, tol in ((0, 2, 2e-3), (1, 2, 1e-2)):
        assert abs(m[i, j] - m[j, i]) < tol * max(abs(m[i, j]), abs(m[j, i]))
    np.testing.assert_allclose(m[[0, 2, 2], [2, 0, 2]], m_fp[[0, 2, 2], [2, 0, 2]], rtol=1e-2)


def test_tokamak_bootstrap_against_redl() -> None:
    """Circular tokamak, ``nu_e* = 0.087``: corrected ``<j.B>`` against Redl and FP.

    The field and plasma of ``test_bootstrap_redl_tokamak.py`` (``n = 1e19 m^-3``,
    Redl et al., Phys. Plasmas 28, 022502 (2021): ``3.02250e5 A T m^-2``).  On a
    ``nu_e*`` scan 0.009 to 0.8 at ``25x1x64x7`` (96 below 0.03) the corrected
    current is 0.947 to 0.981 of Redl and 6.0 to 6.3% below FP; FP is 1.010 to
    1.047 of Redl; PAS is 1.16 to 1.24 of Redl.  The 6% gap to FP is the ion flow
    (7-8% low) and does not close with more Sonine terms.  At this test's
    ``25x1x48x7``: corrected 0.959, PAS 1.160 of Redl.
    """
    from dkx.drift_kinetic import kinetic_operator_from_namelist
    from dkx.inputs import SfincsInput
    from dkx.momentum_correction import momentum_corrected_solve
    from dkx.namelist import parse_sfincs_input_text
    from dkx.units import PARALLEL_CURRENT

    params = dict(
        geometryScheme=1, epsilon_t=0.1, epsilon_h=0.0, epsilon_antisymm=0.0, iota=0.4, GHat=3.7,
        IHat=0.0, B0OverBBar=1.0, psiAHat=0.06845, aHat=0.37, inputRadialCoordinate=3, rN_wish=1.0,
        inputRadialCoordinateForGradients=1, Zs=[1.0, -1.0], mHats=[1.0, 5.446170214e-4],
        nHats=[0.1, 0.1], THats=[2.0, 2.0], dNHatdpsiNs=[-0.05] * 2, dTHatdpsiNs=[-1.0] * 2,
        Delta=4.5694e-3, alpha=1.0, nu_n=8.330e-3, Er=0.0, Ntheta=25, Nzeta=1, Nx=7, Nxi=48, NL=4,
    )  # fmt: skip
    pas, fp = (kinetic_operator_from_namelist(parse_sfincs_input_text(
        SfincsInput.from_params(**params, collisionOperator=c).to_namelist())) for c in (1, 0))  # fmt: skip
    result = momentum_corrected_solve(pas, fp)
    j = float(result.fsab_j) * PARALLEL_CURRENT
    assert j / 3.02250e5 == pytest.approx(1.0, abs=0.06)
    assert float(result.uncorrected_fsab_j) * PARALLEL_CURRENT / 3.02250e5 > 1.1


def test_a_cancelling_current_is_flagged() -> None:
    """W7-X example deck at ``E_r = 0``: ``|<j.B>|`` is 0.22 of the ion current.

    The corrected species flows are 7.7% (ions) and 4.7% (electrons) above FP and
    ``<j.B>`` 19.6% above; at ``E_r = -2`` the ratio is 0.05 and ``<j.B>`` 56% above
    (improved Sugama: 1.7%).  The solve says so.
    """
    from pathlib import Path

    from dkx.drift_kinetic import kinetic_operator_from_namelist
    from dkx.momentum_correction import friction_drives, momentum_corrected_solve
    from dkx.namelist import parse_sfincs_input_text

    deck = Path(__file__).parents[1] / "examples/sfincs_examples/geometryScheme4_2species_noEr/input.namelist"
    text = deck.read_text().split("&export_f")[0]
    pas, fp = (kinetic_operator_from_namelist(parse_sfincs_input_text(
        text.replace("collisionOperator = 0", f"collisionOperator = {c}"))) for c in (1, 0))  # fmt: skip
    result = momentum_corrected_solve(pas, friction=friction_drives(pas, fp), differentiable=False)
    assert bool(result.cancelling_current)
    assert not bool(result.strong_field)


def test_projection_reads_nu_d_without_the_radial_electric_field() -> None:
    """nu_D(x) is a collision frequency: E_r and a non-stellarator-symmetric field leave it alone."""
    from dkx.momentum_correction import _projection

    geometry = {"Nzeta = 1": "Nzeta = 7", "epsilon_h = 0.0d+0": "epsilon_h = 0.05d+0\n  epsilon_antisymm = 0.05"}
    with_er, _ = _operators({**_P_E, **geometry, "Er = 0.0d+0": "Er = 10.0"})
    no_er, _ = _operators({**_P_E, **geometry})
    test = np.asarray(_projection(with_er, 3))
    np.testing.assert_allclose(test, np.asarray(_projection(no_er, 3)), rtol=1e-13, atol=0.0)
    assert np.all(test[:, 0] > 0.0)


def test_truncated_refined_solve_raises_eager_on_nan_column(monkeypatch: pytest.MonkeyPatch) -> None:
    """An eager truncated solve with a NaN column raises; traced and AD paths propagate NaN."""
    import jax
    import jax.numpy as jnp

    import dkx.solve as solve_mod
    from dkx.momentum_correction import _refined_solve

    cols = jnp.ones((4, 2))
    kw = dict(method="auto", tol=1.0e-10, differentiable=True, emit=None)
    loss = lambda c: _refined_solve(None, c, kw, refine=0, tol=1.0e-10)[0].sum()  # noqa: E731

    def linear_fake(op, cols, **kw):
        x = cols * jnp.array([1.0, jnp.nan])
        return SimpleNamespace(
            x=x,
            factors=None,
            method="block_tridiagonal_truncated",
            residual_norms=jnp.array([1.0e-14, 1.0e-4]),
        )

    monkeypatch.setattr(solve_mod, "solve", linear_fake)
    with pytest.raises(RuntimeError, match="block_tridiagonal_truncated"):
        _refined_solve(None, cols, kw, refine=0, tol=1.0e-10)

    for grad_fn in (jax.grad(loss), jax.jit(jax.grad(loss))):
        grad = grad_fn(cols)
        np.testing.assert_allclose(np.asarray(grad[:, 0]), 1.0)
        assert bool(jnp.all(jnp.isnan(grad[:, 1])))

    def constant_fake(op, cols, **kw):
        x = jnp.ones_like(cols).at[:, 1].set(jnp.nan)
        return SimpleNamespace(
            x=x,
            factors=None,
            method="block_tridiagonal_truncated",
            residual_norms=jnp.array([1.0e-14, 1.0e-4]),
        )

    monkeypatch.setattr(solve_mod, "solve", constant_fake)
    with pytest.raises(RuntimeError, match="block_tridiagonal_truncated"):
        _refined_solve(None, cols, kw, refine=0, tol=1.0e-10)

    traced_x, _ = jax.jit(lambda c: _refined_solve(None, c, kw, refine=0, tol=1.0e-10))(cols)
    assert bool(jnp.all(jnp.isfinite(traced_x[:, 0])))
    assert bool(jnp.all(jnp.isnan(traced_x[:, 1])))

    for grad_fn in (jax.grad(loss), jax.jit(jax.grad(loss))):
        grad = grad_fn(cols)
        np.testing.assert_array_equal(np.asarray(grad), np.zeros((4, 2)))
