"""Canonical ambipolar radial-electric-field slice (:mod:`dkx.er`); root classification after Beidler et al., Nucl. Fusion 51, 076001 (2011).

Pins the ``er.py`` slice against the legacy path it replaces:

- :func:`dkx.er.radial_current` at three ``E_r`` reproduces a direct
  ``run_profile`` particle-flux computation to machine precision;
- :func:`dkx.er.find_ambipolar_er` returns the same root as the legacy
  Fortran-parity Brent solver (``problems/ambipolar.py``, captured before its
  deletion and hard-coded here);
- warm starts / GCROT recycling reduce the total Krylov iteration count on a
  Fokker-Planck (recycled Krylov) Er scan;
- ion / electron / unstable classification from the outward-current slope;
- the differentiable :func:`dkx.er.ambipolar_er` gradient matches a
  central finite difference (implicit function theorem, not FD roots).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

# The legacy Fortran-parity Brent root of the two-species PAS deck below,
# captured from problems/ambipolar.brent_ambipolar_root (deleted in this slice)
# driven by er.radial_current on the identical physics.
LEGACY_BRENT_ROOT_ER = -0.4065766608975321


def _pas_deck(er: float = 0.0, *, collision_operator: int = 1,
              n_theta: int = 7, n_zeta: int = 7, n_xi: int = 8, n_x: int = 3) -> str:
    """A tiny non-axisymmetric two-species deck with an ambipolar root.

    Helical ripple (epsilon_h) makes the field non-intrinsically-ambipolar;
    ``inputRadialCoordinate=3`` selects the Er (coordinate 4) electric-field
    knob that ``ambipolarSolver.F90`` drives.
    """
    return f"""&general
/
&geometryParameters
  geometryScheme = 1
  inputRadialCoordinate = 3
  rN_wish = 0.3
  B0OverBBar = 1.0
  GHat = 1.0
  IHat = 0.0
  iota = 1.31
  epsilon_t = 0.1
  epsilon_h = 0.05
  helicity_l = 2
  helicity_n = 5
  psiAHat = 0.045
  aHat = 0.1
/
&speciesParameters
  Zs = 1 -1
  mHats = 1.0 0.000545509
  nHats = 1.0 1.0
  THats = 1.0 1.0
  dNHatdrHats = -0.5 -0.5
  dTHatdrHats = -1.0 -1.0
/
&physicsParameters
  Delta = 4.5694d-3
  alpha = 1.0
  nu_n = 8.4774d-3
  Er = {er}
  collisionOperator = {collision_operator}
  includeXDotTerm = .false.
  includeElectricFieldTermInXiDot = .false.
  useDKESExBDrift = .true.
  includePhi1 = .false.
/
&resolutionParameters
  Ntheta = {n_theta}
  Nzeta = {n_zeta}
  Nxi = {n_xi}
  NL = 4
  Nx = {n_x}
  solverTolerance = 1d-10
/
&otherNumericalParameters
  Nxi_for_x_option = 0
/
"""


def _write(tmp_path: Path, text: str, name: str = "input.namelist") -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


# ---------------------------------------------------------------------------
# 1. radial_current == a direct run_profile particle-flux computation
# ---------------------------------------------------------------------------


def test_radial_current_matches_run_profile(tmp_path: Path) -> None:
    from dkx import er as er_mod
    from dkx.run import run_profile

    prob = er_mod.prepare(_write(tmp_path, _pas_deck()), er_bracket=(-3.0, 1.0))

    for er_val in (-2.0, -0.5, 0.7):
        run = run_profile(_write(tmp_path, _pas_deck(er_val)), method="auto", emit=None)
        gamma_rp = np.asarray(run.moments["particleFlux_vm_psiHat"], dtype=np.float64)
        z_s = np.asarray(run.operator.z_s, dtype=np.float64)
        jr_rp = float(np.dot(z_s, gamma_rp))

        j_r, gamma, state = er_mod.radial_current(prob, er_val)
        gamma = np.asarray(gamma, dtype=np.float64)

        np.testing.assert_allclose(gamma, gamma_rp, rtol=0.0, atol=1e-12)
        assert abs(float(j_r) - jr_rp) < 1e-12
        assert state.result.converged


# ---------------------------------------------------------------------------
# 2. find_ambipolar_er == legacy Fortran-parity Brent root
# ---------------------------------------------------------------------------


def test_find_ambipolar_er_matches_legacy_brent(tmp_path: Path) -> None:
    from dkx import er as er_mod

    result = er_mod.find_ambipolar_er(
        _write(tmp_path, _pas_deck()),
        er_bracket=(-3.0, 1.0),
        er_initial=0.0,
        max_iter=20,
        # The legacy root accepted |J_r| <= 1e-10 absolute: 6.4e-4 of max|J_r|.
        current_tol=6.4e-4,
        emit=None,
    )
    assert result.converged
    assert result.er is not None
    assert abs(result.er - LEGACY_BRENT_ROOT_ER) < 1e-6
    # J_r is driven to (near) zero at the reported root.
    assert abs(result.radial_current) < 1e-9
    assert result.per_species_flux is not None
    assert result.per_species_flux.shape == (2,)


def test_brent_expands_bracket_and_finds_analytic_root() -> None:
    """The Fortran option-2 zbrent (bracket expansion + NR update) on a cubic.

    ``J(Er) = (Er + 0.4)(Er^2 + 1)`` has the single real root ``Er = -0.4``.
    The initial bracket [0, 1] does not contain it, exercising the
    ``ambipolarSolver.F90`` sign-change expansion loop.
    """
    from dkx.er import _brent

    def eval_jr(er: float, _stage: str) -> float:
        return (er + 0.4) * (er * er + 1.0)

    root, converged, status, _msg, _scale = _brent(
        eval_jr, er_min=0.0, er_max=1.0, er_initial=0.5,
        max_iter=80, current_tol=1e-12, max_expansions=50, emit=None,
    )
    assert converged and status == "converged"
    assert abs(root - (-0.4)) < 1e-6


# ---------------------------------------------------------------------------
# 3. warm starts / recycling reduce total Krylov iterations (recycled Krylov FP)
# ---------------------------------------------------------------------------


def test_warm_start_reduces_solver_iterations(tmp_path: Path) -> None:
    from dkx import er as er_mod

    # Warm starts and recycling are recycled-Krylov features; this small
    # Fokker-Planck deck would take the speed-coupled direct route under auto.
    deck = _pas_deck(collision_operator=0, n_theta=5, n_zeta=5, n_xi=16, n_x=4)
    prob = er_mod.prepare(_write(tmp_path, deck), er_bracket=(-3.0, 1.0))
    er_seq = list(np.linspace(-0.6, -0.35, 5))

    def scan(warm: bool) -> int:
        total = 0
        state = None
        for er_val in er_seq:
            x0 = state.x if (warm and state is not None) else None
            recycle = state.recycle if (warm and state is not None) else None
            _j, _g, state = er_mod.radial_current(
                prob, float(er_val), x0=x0, recycle=recycle, solve_method="gmres", tol=1e-9
            )
            assert state.result.converged
            total += int(state.result.iterations or 0)
        return total

    cold = scan(warm=False)
    warm = scan(warm=True)
    assert cold > 0
    assert warm < cold


# ---------------------------------------------------------------------------
# 4. ion / electron / unstable classification
# ---------------------------------------------------------------------------


def test_root_classification_ion(tmp_path: Path) -> None:
    from dkx import er as er_mod

    result = er_mod.find_ambipolar_er(
        _write(tmp_path, _pas_deck()), er_bracket=(-3.0, 1.0), emit=None
    )
    # A single root at Er < 0 with dJr/dEr > 0 is the stable ion root.
    assert result.root_type == "ion"
    assert result.er is not None and result.er < 0.0
    assert len(result.roots) == 1
    assert result.roots[0].root_type == "ion"
    assert result.roots[0].slope > 0.0


@pytest.mark.parametrize("radial_factor", [-7., -1., 1., 7.])
def test_classify_unit_logic(radial_factor) -> None:
    from dkx.er import _classify

    assert _classify(-0.4, 1.0) == "ion"        # stable, Er < 0
    assert _classify(0.4, 1.0) == "electron"     # stable, Er > 0
    assert _classify(0.1, -1.0) == "unstable"    # dJr/dEr < 0 (middle branch)
    assert _classify(-0.1, -1.0) == "unstable"
    assert _classify(-0.1, 0.0) == "marginal"
    assert _classify(0.1, np.nan) == "unknown"
    assert _classify(np.inf, 1.0) == "unknown"
    for field, slope, label in [(-.4, 1., "ion"), (.4, 1., "electron"),
                                (.1, -1., "unstable"), (.1, 0., "marginal"),
                                (.1, np.nan, "unknown"), (np.inf, 1., "unknown")]:
        assert _classify(field, slope/radial_factor, radial_factor=radial_factor) == label


def test_brent_rejects_narrow_discontinuous_bracket():
    from dkx.er import _brent
    root, converged, status, _, _ = _brent(
        lambda e, _: -1. if e < 0.123 else 1.,
        er_min=-1., er_max=1., er_initial=0., max_iter=100,
        current_tol=1e-8, field_tol=1e-6, max_expansions=0, emit=None,
    )
    assert root is not None and not converged and status == "current_tolerance"


def test_brent_bracketing_does_not_multiply_tiny_currents():
    from dkx.er import _brent
    root, converged, status, _, _ = _brent(
        lambda e, _: 1e-200, er_min=-1., er_max=1., er_initial=0.,
        max_iter=100, current_tol=1e-250, max_expansions=2, emit=None,
    )
    assert root is None and not converged and status == "unbracketed"


@pytest.fixture
def host_current(monkeypatch):
    from dkx import er
    # The synthetic callback returns outward current: -dphi_per_er = +1.
    problem = er.ErProblem(None, -1., np.array([1.]), 0., -1., 1.)
    monkeypatch.setattr(er, "_check_host_kinetic_state", lambda *args: None)
    def install(function):
        def current(p, e, **kwargs):
            value = function(e)
            return value, np.array([value]), None
        monkeypatch.setattr(er, "radial_current", current)
        return lambda **kwargs: er.find_ambipolar_er(problem, emit=None, **kwargs)
    return install


def test_host_rejected_candidate_has_no_classified_roots(host_current):
    result = host_current(lambda e: -1. if e < .123 else 1.)(max_iter=100)
    assert not result.converged and result.status == "current_tolerance"
    assert result.roots == () and result.root_type == "unknown"
    assert abs(result.radial_current) == 1.


def test_host_solves_each_field_once(host_current):
    fields = []
    def current(e):
        fields.append(e)
        return (e + .3) * (e * e + 1.)
    result = host_current(current)(er_initial=.5)
    assert result.converged and abs(result.er + .3) < 1e-8
    assert len(fields) == len(set(fields)) == result.n_solves
    # The selected root is not re-solved.
    assert fields.count(result.er) == 1
    assert [r.er for r in result.roots] == [result.er]


def test_host_current_tolerance_is_relative_to_the_bracket():
    from dkx.er import _brent
    for scale in (1e-12, 1., 1e9):
        root, converged, _, _, seen = _brent(
            lambda e, _: scale * (e - .2), er_min=-1., er_max=1., er_initial=0.,
            max_iter=50, current_tol=1e-10, max_expansions=0, emit=None)
        assert converged and seen == 1.2 * scale and abs(root - .2) <= 1e-10


def test_host_preconditioner_reuse_stays_inside_its_window(monkeypatch):
    """The -12 -> +12 stall: Brent's first two fields are the bracket ends."""
    from types import SimpleNamespace
    from dkx import er
    monkeypatch.setattr(er, "_check_host_kinetic_state", lambda *args: None)
    built, calls = {}, []
    def current(problem, field, **kwargs):
        calls.append((field, kwargs))
        precond = kwargs["precond"] or object()
        built.setdefault(precond, field)  # keeps it alive: ids are not reused
        return field + 3., np.array([field + 3.]), SimpleNamespace(x=np.array([field]), recycle=object(),
                                                                   precond=precond)
    monkeypatch.setattr(er, "radial_current", current)
    problem = er.ErProblem(None, 1., np.array([1.]), 0., -12., 12.)
    result = er.find_ambipolar_er(problem, emit=None)
    assert result.converged and all(k["precond"] is None for _, k in calls)  # default: rebuild
    calls.clear()
    result = er.find_ambipolar_er(problem, emit=None, precond_window=3.)
    assert result.converged and abs(result.er + 3.) < 1e-9
    reused = [(f, k) for f, k in calls if k["precond"] is not None]
    assert reused and all(abs(f - built[k["precond"]]) <= 3. for f, k in reused)
    # Under auto a reused preconditioner runs bounded GMRES, about 200 iterations.
    assert all(k["solve_method"] == "gmres" and k["max_restarts"] == 7 for _, k in reused)
    assert calls[1][1]["precond"] is None and calls[1][1]["x0"] is not None


@pytest.mark.parametrize("window", [0., 3.])
def test_host_retains_one_preconditioner_across_fields(monkeypatch, window):
    """W7-X FP grew past 14 GB in 5 fields: each memoized state held its preconditioner."""
    import gc
    import weakref
    from types import SimpleNamespace
    from dkx import er
    monkeypatch.setattr(er, "_check_host_kinetic_state", lambda *args: None)
    built, live = weakref.WeakSet(), []
    class Precond: pass
    def current(problem, field, **kwargs):
        gc.collect()
        live.append(len(built))  # held by the search between fields
        precond = kwargs["precond"] or Precond()
        built.add(precond)
        return field + 3., np.array([field + 3.]), SimpleNamespace(x=np.array([field]), recycle=None,
                                                                   precond=precond)
    monkeypatch.setattr(er, "radial_current", current)
    result = er.find_ambipolar_er(er.ErProblem(None, 1., np.array([1.]), 0., -12., 12.),
                                  emit=None, precond_window=window)
    assert result.converged and result.n_solves > 4 and max(live) <= (window > 0)


def test_host_selected_classification_is_not_replaced_by_nearby_root(host_current):
    result = host_current(lambda e: (e + .001) * e * (e - .001))(
        er_bracket=(-.002, .002), er_initial=.001, slope_step=.00075, current_tol=1e-16,
    )
    assert result.converged and result.er == .001
    assert result.root_type == "electron"
    assert [r.root_type for r in result.roots] == ["electron"]


@pytest.mark.parametrize("radial_factor", [-7., -1., 1., 7.])
def test_host_root_classification_is_radial_chart_invariant(monkeypatch, radial_factor):
    from dkx import er
    problem = er.ErProblem(None, -radial_factor, np.array([1.]), .5, -.75, .75)
    monkeypatch.setattr(er, "_check_host_kinetic_state", lambda *args: None)
    def current(problem, field, **kwargs):
        raw = (field+.5)*field*(field-.5)/radial_factor
        return raw, np.array([raw]), None
    monkeypatch.setattr(er, "radial_current", current)
    roots = [er.find_ambipolar_er(problem, er_bracket=bracket, slope_step=1e-4, current_tol=1e-12,
                                  field_tol=1e-12, emit=None)
             for bracket in ((-.75, -.25), (-.25, .25), (.25, .75))]
    assert all(r.converged for r in roots)
    np.testing.assert_allclose([r.er for r in roots], [-.5, 0., .5], atol=1e-12)
    assert [r.root_type for r in roots] == ["ion", "unstable", "electron"]
    # Stored slopes retain native psiHat-current units.
    np.testing.assert_allclose([r.roots[0].slope*radial_factor for r in roots],
                               [.5+1e-8, -.25+1e-8, .5+1e-8], atol=1e-12)


@pytest.mark.parametrize("radial_factor", [-7., -1., 1., 7.])
def test_host_classification_agrees_with_polarization_dynamics(monkeypatch, radial_factor):
    """Independent two-flux oracle with positive diffusivities, not stored labels.

    Velasco et al. PPCF55,124044(2013), Eq3 gives C_pol*dEr/dt=-J_out
    at fixed profiles, C_pol>0. The manufactured diffusivities below are
    positive, with separate ion/electron thermodynamic drives. They give
    roots -1,0,1; directly perturbing the polarization equation determines
    stability without invoking dkx's classifier or its finite-difference slope.
    """
    from dkx import er
    problem = er.ErProblem(None, -radial_factor, np.array([1., -1.]), .9, -1.2, 1.2)
    monkeypatch.setattr(er, "_check_host_kinetic_state", lambda *args: None)
    def outward_fluxes(field):
        x = field + 1.
        return np.array([(x + 3.)/(1. + x*x), -x + 3.])
    def current(problem, field, **kwargs):
        flux = outward_fluxes(field)/radial_factor
        return float(flux[0] - flux[1]), flux, None
    monkeypatch.setattr(er, "radial_current", current)
    results = [er.find_ambipolar_er(problem, er_bracket=bracket, slope_step=1e-5, current_tol=1e-11,
                                    field_tol=1e-11, max_iter=80, emit=None)
               for bracket in ((-1.1, -.5), (-.5, .5), (.5, 1.1))]
    assert all(r.converged for r in results)
    roots = [r.roots[0] for r in results]
    np.testing.assert_allclose([r.er for r in roots], [-1., 0., 1.], atol=1e-9)
    for root in roots:
        field = root.er + 1e-4
        gamma = outward_fluxes(field)
        # Positive-capacity Euler step in outward physical current units.
        after = field - .01*(gamma[0] - gamma[1])
        restoring = abs(after-root.er) < abs(field-root.er)
        assert (root.root_type in {"ion", "electron"}) == restoring
        expected = ("ion" if root.er < 0 else "electron") if restoring else "unstable"
        assert root.root_type == expected


@pytest.mark.parametrize("case", ["iter", "ncsx", "qhs46", "lhd", "iter_asym", "solovev"])
def test_catalog_geometry_current_is_outward_chart_invariant(tmp_path, case):
    """Actual-field projections obey the independent psi,theta reversal map.

    These small source-hashed fixtures qualify finite-model integration, not
    converged transport: omitted Fourier norms are recorded in each fixture.
    (psi,theta)->(-psi,-theta) implies (iota,I,n,b_sin)->(-iota,-I,-n,-b_sin).
    State reflection must preserve Ax=b and outward charge-current moments.
    """
    import json
    from dkx import er
    from dkx.run import profile_moments_from_operator
    data = json.loads((Path(__file__).parent/"ref/ambipolar/geometry-projections.json").read_text())[case]
    operators = []
    for chart in (1, -1):
        deck = _pas_deck(er=.7, collision_operator=0, n_theta=7, n_zeta=13, n_xi=4, n_x=3)
        deck = deck.replace("rN_wish = 0.3", "rN_wish = 0.5")
        deck = deck.replace("geometryScheme = 1", "geometryScheme = 13")
        for key,old,value in [("GHat",1.,data["G"]), ("IHat",0.,chart*data["I"]),
                              ("iota",1.31,chart*data["iota"]), ("psiAHat",.045,chart*data["psi0"]),
                              ("aHat",.1,data["a"])]:
            deck = deck.replace(f"{key} = {old}", f"{key} = {value:.17g}")
        modes = [f"  Nperiods = {data['nfp']}"]
        for m,n,c,s in data["spectrum"]:
            modes.append(f"  boozer_bmnc({m},{chart*n}) = {c:.17g}")
            if s:
                modes.append(f"  boozer_bmns({m},{chart*n}) = {chart*s:.17g}")
        deck = deck.replace("&geometryParameters", "&geometryParameters\n"+"\n".join(modes))
        operators.append(er.prepare(_write(tmp_path, deck, f"{case}_{chart}.nml")))
    pos,neg = operators
    op = pos.operator
    indices = (-np.arange(op.n_theta)) % op.n_theta
    def reflect(vector):
        f = np.asarray(vector[:op.f_size]).reshape(op.f_shape)[:,:,:,indices,:]
        return np.r_[f.ravel(), np.asarray(vector[op.f_size:])]
    probe = np.random.default_rng(413).normal(size=op.total_size)
    np.testing.assert_allclose(neg.operator.rhs(), reflect(pos.operator.rhs()), rtol=1e-12, atol=1e-20)
    np.testing.assert_allclose(neg.operator.apply(reflect(probe)), reflect(pos.operator.apply(probe)),
                               rtol=1e-11, atol=1e-10)
    currents = []
    for problem,state in [(pos,probe), (neg,reflect(probe))]:
        gamma = profile_moments_from_operator(problem.operator, state)["particleFlux_vm_psiHat"]
        currents.append(-problem.dphi_per_er * float(problem.z_s @ gamma))
    np.testing.assert_allclose(currents[0], currents[1], rtol=1e-12, atol=1e-20)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_host_rejects_nonfinite_current(host_current, value):
    result = host_current(lambda e: value)()
    assert not result.converged and result.status == "solve_failure" and result.er is None
    assert result.failures and all("Nonfinite ambipolar" in line for line in result.failures)


@pytest.mark.parametrize("options", [
    {"current_tol": 0.}, {"current_tol": np.nan}, {"field_tol": -1.},
    {"field_tol": np.inf}, {"slope_step": 0.},
])
def test_host_tolerances_validated_before_preparation(options):
    from dkx.er import find_ambipolar_er
    with pytest.raises(ValueError, match="finite and positive"):
        find_ambipolar_er(None, **options)


# ---------------------------------------------------------------------------
# 5. differentiable ambipolar_er: jax.grad vs central finite difference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("collision,ramped", [(1, False), (0, True)])  # PAS flat, FP ramped: each axis once
def test_ambipolar_er_grad_matches_finite_difference(tmp_path: Path, collision, ramped) -> None:
    import jax

    jax.config.update("jax_enable_x64", True)

    from dkx import er as er_mod

    deck = _pas_deck(collision_operator=collision)
    if ramped:
        deck = deck.replace("Nxi_for_x_option = 0", "Nxi_for_x_option = 1")
    prob = er_mod.prepare(_write(tmp_path, deck), er_bracket=(-3.0, 1.0))

    # Seed the differentiable root near the true root (selects that branch).
    found = er_mod.find_ambipolar_er(
        _write(tmp_path, deck), er_bracket=(-3.0, 1.0), emit=None
    )
    root = float(found.er)

    base_op = prob.operator
    base_dn = base_op.dn_hat_dpsi_hat

    def er_of_theta(theta):
        # theta scales both species' density gradient (drives the flux/root).
        op_theta = replace(base_op, dn_hat_dpsi_hat=base_dn * theta)
        return er_mod.ambipolar_er(
            op_theta, er0=root, dphi_per_er=prob.dphi_per_er, z_s=prob.z_s
        )

    # The routed differentiable solve reproduces the ambipolar root (the flat J_r
    # near the root makes the exact value tolerance-sensitive, hence the loose
    # bound; the implicit-function-theorem gradient below is the real check).
    assert abs(float(er_of_theta(1.0)) - root) < 1e-3

    grad = float(jax.grad(er_of_theta)(1.0))
    h = 1e-3
    fd = (float(er_of_theta(1.0 + h)) - float(er_of_theta(1.0 - h))) / (2.0 * h)

    assert np.isfinite(grad) and abs(fd) > 1e-6
    np.testing.assert_allclose(grad, fd, rtol=1e-4)


@pytest.mark.parametrize("collision,ramped", [(1, False), (0, True)])  # PAS flat, FP ramped: each axis once
def test_routed_radial_current_gradient_matches_cold_solves(tmp_path, monkeypatch, collision, ramped):
    import jax
    import jax.numpy as jnp
    from dkx import er as er_mod

    deck = _pas_deck(collision_operator=collision, n_theta=5, n_zeta=5, n_xi=6, n_x=3)
    if ramped:
        deck = deck.replace("Nxi_for_x_option = 0", "Nxi_for_x_option = 1")
    problem = er_mod.prepare(_write(tmp_path, deck), tol=1e-11)
    if ramped:
        assert problem.operator.active_dof_mask() is not None
    eye = jnp.eye
    def no_global_identity(n, *args, **kwargs):
        assert n != problem.operator.total_size, "ambipolar AD must not assemble the global dense matrix"
        return eye(n, *args, **kwargs)
    monkeypatch.setattr(jnp, "eye", no_global_identity)

    def current(field):
        return er_mod.radial_current(problem, field, differentiable=True)[0]
    field = 0.2
    value, gradient = jax.jit(jax.value_and_grad(current))(field)
    def cold(e):
        return float(er_mod.radial_current(problem, e)[0])
    np.testing.assert_allclose(value, cold(field), rtol=1e-8, atol=1e-15)
    assert np.isfinite(gradient) and abs(gradient) > 1e-15
    differences = [(cold(field + h) - cold(field - h)) / (2 * h) for h in [1e-3, 3e-4, 1e-4]]
    np.testing.assert_allclose(differences, gradient, rtol=3e-4, atol=1e-13)


@pytest.mark.parametrize("rhs,x,accepted", [
    ([1.], [1.], True), ([1.], [1.1], False),
    ([0.], [0.], True), ([0.], [1e-20], False), ([0.], [1e-200], False),
    ([1.], [np.nan], False), ([np.inf], [1.], False),
])
def test_host_kinetic_acceptance_uses_original_equation(monkeypatch, rhs, x, accepted):
    from types import SimpleNamespace
    from dkx import er
    import jax.numpy as jnp
    op = SimpleNamespace(rhs=lambda: jnp.array(rhs), apply=lambda x: x)
    monkeypatch.setattr(er, "operator_at_er", lambda *args, **kwargs: op)
    problem = SimpleNamespace(operator=op, dphi_per_er=1.)
    # Deliberately misleading solver diagnostics must not certify the state.
    state = SimpleNamespace(x=jnp.array(x), result=SimpleNamespace(
        converged=True, residual_norms=jnp.zeros(1)))
    if accepted:
        er._check_host_kinetic_state(problem, 0., state, 1e-10)
    else:
        with pytest.raises(RuntimeError, match="Ambipolar kinetic residual failed"):
            er._check_host_kinetic_state(problem, 0., state, 1e-10)


def test_host_root_rejects_inaccurate_cancelling_fluxes(tmp_path, monkeypatch):
    from dkx import er
    import jax.numpy as jnp
    problem = er.prepare(_write(tmp_path, _pas_deck()))
    original = er.solve
    calls = []

    def corrupt(op, rhs, **kwargs):
        calls.append(kwargs)
        result = original(op, rhs, **kwargs)
        return replace(result, x=jnp.zeros_like(result.x), converged=True,
                       residual_norms=jnp.zeros_like(result.residual_norms))

    monkeypatch.setattr(er, "solve", corrupt)
    result = er.find_ambipolar_er(problem, emit=None)
    assert not result.converged and result.status == "solve_failure" and result.er is None
    # Cold, then tighter: no invalid state reaches continuation or a root.
    assert len(calls) == 2 and all("kinetic residual failed" in f for f in result.failures)


@pytest.mark.parametrize("transform", ["jit", "vmap"])
@pytest.mark.parametrize("rhs,x,accepted", [
    ([1.], [1.], True), ([1.], [1.1], False),
    ([0.], [0.], True), ([0.], [1e-20], False), ([0.], [1e-200], False),
    ([1.], [np.nan], False), ([np.inf], [1.], False),
])
def test_traced_kinetic_admission(transform, rhs, x, accepted):
    from types import SimpleNamespace
    import jax
    import jax.numpy as jnp
    from dkx import er
    op = SimpleNamespace(rhs=lambda: jnp.array(rhs), apply=lambda x: x)

    def checked(x):
        return er._check_kinetic_solution(op, 0., x, 1e-10)

    fn = checked
    argument = jnp.array(x)
    if transform == "vmap":
        fn = jax.vmap(fn)
        argument = jnp.stack([jnp.array(rhs), argument])
    compiled = jax.jit(fn)
    assert np.all(np.isfinite(compiled(argument))) == accepted


def test_differentiated_root_rejects_inaccurate_cancelling_fluxes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import jax
    import jax.numpy as jnp
    from dkx import er
    problem = er.prepare(_write(tmp_path, _pas_deck(n_theta=5, n_zeta=5)))

    def corrupt(op, rhs, **kwargs):
        assert kwargs["differentiable"] and kwargs["tier1_keep_lowest"] == op.n_xi
        return SimpleNamespace(x=jnp.zeros_like(rhs), converged=True,
                               residual_norms=jnp.zeros(1))

    monkeypatch.setattr(er, "solve", corrupt)
    # Zero distribution gives cancelling fluxes, but is not a kinetic solution.
    assert np.isnan(jax.jit(lambda: er.ambipolar_er(problem))())


@pytest.mark.parametrize("collision,ramped,tol", [
    (1, False, 1e-10), (0, True, 1e-10), (0, False, 1e-12),
])
def test_current_adjoint_matches_packed_original_equation(tmp_path, collision, ramped, tol):
    import jax
    import jax.numpy as jnp
    from dkx import er
    from dkx.run import profile_moments_from_operator
    from scipy.linalg.lapack import dgesvx

    deck = _pas_deck(collision_operator=collision, n_theta=5, n_zeta=5, n_xi=6, n_x=3)
    if ramped:
        deck = deck.replace("Nxi_for_x_option = 0", "Nxi_for_x_option = 1")
    problem = er.prepare(_write(tmp_path, deck), tol=tol)
    op = er.operator_at_er(problem.operator, .2, dphi_per_er=problem.dphi_per_er)
    rhs = op.rhs()
    def current(x):
        flux = profile_moments_from_operator(op, x)["particleFlux_vm_psiHat"]
        return jnp.dot(problem.z_s, flux)
    weight = jax.grad(current)(jnp.zeros_like(rhs))
    def state(b):
        return er.solve(op, b, differentiable=True, tol=problem.tol,
                        tier1_keep_lowest=op.n_xi, emit=None).x
    x, pullback = jax.vjp(state, rhs)
    adjoint = pullback(weight)[0]
    # Assemble solely from original operator actions, then pack physical DOFs.
    # The unmasked rectangular FP embedding has inactive columns; its raw
    # transpose is not the transpose of the physical packed equation.
    matrix = np.asarray(jax.vmap(op.apply, in_axes=1, out_axes=1)(jnp.eye(op.total_size)))
    mask = op.active_dof_mask()
    active = np.ones(op.total_size, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    packed = matrix[np.ix_(active, active)]
    g = np.asarray(weight)[active]
    lam = np.asarray(adjoint)[active]
    primal_residual = packed @ np.asarray(x)[active] - np.asarray(rhs)[active]
    assert np.linalg.norm(primal_residual) <= problem.tol * np.linalg.norm(rhs)
    assert np.linalg.norm(packed.T @ lam - g) <= problem.tol * np.linalg.norm(g)
    *_, reference, _rcond, _ferr, _berr, info = dgesvx(packed, g[:, None], fact="N", trans="T")
    assert info == 0
    reference = reference[:, 0]
    assert np.linalg.norm(packed.T @ reference - g) <= problem.tol * np.linalg.norm(g)
    if tol == 1e-12:
        assert np.linalg.norm(lam - reference) <= 1e-8 * np.linalg.norm(reference)
    # Audit the research observable as well as the equation. Tight residuals
    # alone do not bound component errors in this ill-conditioned FP system.
    def at_field(field):
        return er.operator_at_er(problem.operator, field, dphi_per_er=problem.dphi_per_er)
    _, forcing = jax.jvp(lambda field: at_field(field).rhs() - at_field(field).apply(x),
                         (jnp.array(.2),), (jnp.array(1.),))
    _, explicit = jax.jvp(
        lambda field: jnp.dot(problem.z_s, profile_moments_from_operator(
            at_field(field), x)["particleFlux_vm_psiHat"]),
        (jnp.array(.2),), (jnp.array(1.),),
    )
    reference_slope = explicit + reference @ np.asarray(forcing)[active]
    slope = jax.grad(lambda field: er.radial_current(problem, field, differentiable=True)[0])(.2)
    np.testing.assert_allclose(slope, reference_slope,
                               rtol=1e-8 if tol == 1e-12 else 1e-6, atol=0)


def test_host_root_reports_states_failing_the_original_equation(tmp_path, monkeypatch):
    from dkx import er
    import jax.numpy as jnp
    problem = er.prepare(_write(tmp_path, _pas_deck()))
    original = er.radial_current
    calls = []

    def current(*args, **kwargs):
        value, flux, state = original(*args, **kwargs)
        calls.append(kwargs)
        state = replace(state, x=jnp.zeros_like(state.x))
        return value, flux, state

    monkeypatch.setattr(er, "radial_current", current)
    result = er.find_ambipolar_er(problem, emit=None)
    # The first field fails cold, then with a tighter tolerance: a structured failure.
    assert not result.converged and result.status == "solve_failure"
    assert [c["tol"] for c in calls] == [None, 1e-12] and result.n_solves == 2
    assert all("kinetic residual failed" in line for line in result.failures)


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_host_root_preserves_solver_policy(tmp_path, monkeypatch, prepared, override):
    from dkx import er as er_mod
    deck = _write(tmp_path, _pas_deck())
    inp = er_mod.prepare(deck, solve_method="direct", tol=2e-11) if prepared else deck
    original = er_mod.solve
    calls = []

    def record(op, rhs, **kwargs):
        calls.append((kwargs["method"], kwargs["tol"]))
        return original(op, rhs, **kwargs)

    monkeypatch.setattr(er_mod, "solve", record)
    policy = dict(solve_method="block_tridiagonal", tol=3e-11) if override else {}
    result = er_mod.find_ambipolar_er(inp, emit=None, **policy)
    assert result.converged
    assert abs(result.er - LEGACY_BRENT_ROOT_ER) < 1e-3
    expected = (("block_tridiagonal", 3e-11) if override else
                ("direct", 2e-11) if prepared else ("auto", 1e-10))
    assert calls and set(calls) == {expected}


def test_ambipolar_root_preserves_prepared_solver_policy(tmp_path, monkeypatch):
    from dkx import er as er_mod
    problem = er_mod.prepare(_write(tmp_path, _pas_deck()), solve_method="direct", tol=2e-11)
    with pytest.raises(NotImplementedError, match="differentiates eagerly only"):
        er_mod.ambipolar_er(problem, er0=LEGACY_BRENT_ROOT_ER)
    original = er_mod.solve
    calls = []
    def record(op, rhs, **kwargs):
        calls.append((kwargs["method"], kwargs["tol"], kwargs["differentiable"]))
        return original(op, rhs, **kwargs)
    monkeypatch.setattr(er_mod, "solve", record)
    root = er_mod.ambipolar_er(problem, er0=LEGACY_BRENT_ROOT_ER, solve_method="auto")
    assert abs(float(root) - LEGACY_BRENT_ROOT_ER) < 1e-3
    assert calls and set(calls) == {("auto", 2e-11, True)}


@pytest.fixture
def scalar_current(monkeypatch):
    """Isolate root acceptance/IFT from kinetic discretization error."""
    from dkx import er as er_mod
    monkeypatch.setattr(er_mod, "_resolve_problem", lambda parameter, **kwargs: parameter)
    def install(function):
        monkeypatch.setattr(er_mod, "radial_current", lambda p, e, **kwargs: (function(e, p), None, None))
        return er_mod.ambipolar_er
    return install


def test_ambipolar_acceptance_under_jit_grad_and_vmap(scalar_current):
    import jax
    import jax.numpy as jnp
    root = scalar_current(lambda e, p: e - p)
    assert "callback" not in str(jax.make_jaxpr(jax.grad(root))(1.))
    values, gradients = jax.jit(jax.vmap(jax.value_and_grad(root)))(jnp.array([-2., 0., 3.]))
    np.testing.assert_allclose(values, [-2., 0., 3.], atol=1e-12)
    np.testing.assert_allclose(gradients, 1., atol=1e-12)


@pytest.mark.parametrize("case,options", [
    ("quadratic", {"er0": 1., "max_root_iter": 1}),
    ("linear", {"er0": 5., "root_tol": 1.}),
    ("constant", {}), ("flat", {}), ("nan", {}),
    ("sqrt", {}),
    ("shallow", {"min_abs_slope": 1e-10}),
    # Small current alone is insufficient to bound local field correction.
    ("shallow", {"er0": 5., "root_tol": 1.}),
])
@pytest.mark.parametrize("transform", ["eager", "jit", "grad"])
def test_ambipolar_acceptance_rejects_invalid_roots(scalar_current, case, options, transform):
    import jax
    import jax.numpy as jnp
    functions = {
        "quadratic": lambda e, p: e**2 - 2 * p,
        "linear": lambda e, p: e + p,
        "constant": lambda e, p: jnp.asarray(p),
        "flat": lambda e, p: jnp.zeros_like(e),
        "nan": lambda e, p: jnp.full_like(e, jnp.nan),
        "sqrt": lambda e, p: jnp.sqrt(e),
        "shallow": lambda e, p: 1e-14 * (e - p),
    }
    root = scalar_current(functions[case])
    def call(p):
        return root(p, **options)
    if transform == "jit":
        call = jax.jit(call)
    elif transform == "grad":
        call = lambda p, call=call: jax.value_and_grad(call)(p)[0]  # noqa: E731
    if transform == "eager":  # concrete: raised
        with pytest.raises(RuntimeError, match="Ambipolar root acceptance failed"):
            call(1.)
    else:  # traced primal: a NaN root; a concrete one still raises
        try:
            value = call(1.)
        except RuntimeError as exc:
            assert "Ambipolar root acceptance failed" in str(exc)
        else:
            assert not np.isfinite(value)


def test_ambipolar_acceptance_rejects_bad_batch_member(scalar_current):
    import jax
    import jax.numpy as jnp
    root = scalar_current(lambda e, p: p * (e - 1.))
    assert np.isnan(jax.jit(jax.vmap(root))(jnp.array([1., 0.]))[1])


@pytest.mark.parametrize("options", [
    {"root_tol": 0.}, {"root_tol": np.nan}, {"current_tol": -1.},
    {"current_tol": np.inf}, {"min_abs_slope": -1.}, {"min_abs_slope": np.nan},
    {"max_root_iter": 0}, {"max_root_iter": 1.5}, {"max_root_iter": True},
])
def test_ambipolar_acceptance_controls_checked_before_preparation(options):
    from dkx.er import ambipolar_er
    with pytest.raises(ValueError, match="must be"):
        ambipolar_er(None, **options)


@pytest.mark.parametrize("failure", ["residual", "current", "flux", "raise"])
@pytest.mark.parametrize("cold_fails", [False, True])
def test_host_bounded_reuse_rebuilds_once_before_acceptance(monkeypatch, failure, cold_fails):
    from types import SimpleNamespace
    from dkx import er
    import jax.numpy as jnp
    op = SimpleNamespace(rhs=lambda: jnp.ones(1), apply=lambda x: x)
    monkeypatch.setattr(er, "operator_at_er", lambda *args, **kwargs: op)
    good = SimpleNamespace(x=jnp.ones(1), recycle=object(), precond=object())
    bad = SimpleNamespace(x=jnp.zeros(1), recycle=object(), precond=object())
    calls = []
    def current(problem, field, **kwargs):
        calls.append(kwargs)
        fail = len(calls) == 2 or (cold_fails and len(calls) == 3)
        if fail and failure == "raise":
            raise RuntimeError("solver resource failure")
        return (np.nan if fail and failure == "current" else field,
                np.array([np.nan if fail and failure == "flux" else field]),
                bad if fail and failure == "residual" else good)
    monkeypatch.setattr(er, "radial_current", current)
    problem = er.ErProblem(op, 1., np.array([1.]), 0., -1., 1., solve_method="gmres")
    options = dict(emit=None, max_restarts=12, reuse_max_restarts=2, precond_window=10.)
    result = er.find_ambipolar_er(problem, **options)
    if cold_fails:
        # Explicit gmres: reuse, then cold, then a structured failure.
        assert not result.converged and result.status == "solve_failure" and len(calls) == 3
        assert len(result.failures) == 2 and result.n_solves == 3
    else:
        assert result.converged and result.er == 0. and len(result.failures) == 1
        # Failed factors/distribution never enter the next evaluation.
        assert all(c["x0"] is not bad.x and c["precond"] is not bad.precond for c in calls)
        assert calls[3]["precond"] is good.precond
    assert [c["max_restarts"] for c in calls[:3]] == [12, 2, 12]
    assert all(calls[2][key] is None for key in ("x0", "recycle", "precond"))


@pytest.mark.parametrize("options", [
    {"max_restarts": 0}, {"max_restarts": None}, {"max_restarts": True},
    {"reuse_max_restarts": 0}, {"reuse_max_restarts": 1.5},
    {"max_restarts": 2, "reuse_max_restarts": 3},
])
def test_host_rejects_invalid_restart_budgets(options):
    from dkx import er as er_mod
    with pytest.raises(ValueError, match="restarts"):
        er_mod.find_ambipolar_er(None, **options)


def test_bounded_full_fp_root_matches_independent_cold_solutions(tmp_path):
    from dkx import er
    problem = er.prepare(_write(tmp_path, _pas_deck(
        collision_operator=0, n_theta=5, n_zeta=5, n_xi=6, n_x=3)),
        solve_method="gmres", tol=1e-12, er_bracket=(-3., 1.))
    options = dict(emit=None, max_restarts=12)
    cold = er.find_ambipolar_er(problem, warm_start=False, **options)
    bounded = er.find_ambipolar_er(problem, reuse_max_restarts=1, precond_window=1., **options)
    assert cold.converged and bounded.converged
    np.testing.assert_allclose(bounded.er, cold.er, atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(bounded.per_species_flux, cold.per_species_flux, atol=1e-14, rtol=1e-7)
    assert bounded.root_type == cold.root_type


def test_full_fp_wide_bracket_reuses_preconditioners_only_nearby(tmp_path, monkeypatch):
    """CI-sized -12 -> +12 case: the bracket ends must not share a preconditioner."""
    from dkx import er
    problem = er.prepare(_write(tmp_path, _pas_deck(
        collision_operator=0, n_theta=5, n_zeta=5, n_xi=6, n_x=3)),
        solve_method="gmres", er_bracket=(-12., 12.))
    original, solves = er.radial_current, []
    def current(problem, field, **kwargs):
        out = original(problem, field, **kwargs)
        solves.append((field, kwargs["precond"], out[2]))
        return out
    monkeypatch.setattr(er, "radial_current", current)
    warm = er.find_ambipolar_er(problem, emit=None, precond_window=3.)
    built = {id(state.precond): field for field, precond, state in solves if precond is None}
    reused = [(field, precond, state) for field, precond, state in solves if precond is not None]
    assert warm.converged and reused and len({f for f, _, _ in solves}) == len(solves)
    assert all(abs(field - built[id(precond)]) <= 3. for field, precond, _ in reused)
    assert all(state.result.iterations <= 7 * 30 for _, _, state in reused)
    cold = er.find_ambipolar_er(problem, warm_start=False, emit=None)
    np.testing.assert_allclose(warm.er, cold.er, atol=1e-7)
    assert warm.root_type == cold.root_type == "ion"


def test_ncsx_full_fokker_planck_finite_er_matches_sfincs_and_yancc_reference() -> None:
    """NCSX, rN = 0.5, H only, full linearized Fokker-Planck, full trajectories, E_r = -1 kV/m.

    The deck is point 15 (nHat = 4.743, nu* = 0.148) of the SFINCS collisionality
    scan that YANCC's paper compares with (Conlin & Landreman, arXiv:2607.20861; the
    SFINCS v3 run at 25 x 81 x 140 x 7 and its ``sfincsOutput.h5`` are in the YANCC
    repository, ``publications/conlin2026/20251212-01-sfincs_for_yancc_benchmarks``).
    Here the field is the |B| spectrum of YANCC's ``boozmn_wout_NCSX.nc`` (50 modes
    above 1e-4 B00, ``geometryScheme = 13``) on an 11 x 21 x 31 x 5 grid: 2.7%, 3.0%
    and 1.1% from SFINCS in flow, particle and heat flux (the VMEC deck at the same
    grid is 0.5% to 1.2% away from it, and DKX at 19 x 41 x 81 x 7 is within 0.1% of
    SFINCS). YANCC ed5871f at its paper grid (43 x 65 x 121 x 7) is within 0.5%, 0.2%
    and 0.3%. The 6% tolerance covers this grid's discretization error.
    """
    from dkx.run import run_profile

    deck = Path(__file__).resolve().parents[1] / "validation/inputs/ncsx_full_dke_scheme13.input.namelist"
    run = run_profile(deck, emit=None)
    keys = ("FSABFlow", "particleFlux_vm_psiHat", "heatFlux_vm_psiHat")
    got = {k: float(np.ravel(run.moments[k])[0]) for k in keys}
    sfincs = dict(zip(keys, (-0.321426029821575, 1.7071062941960306e-06, 7.328218085305913e-06)))
    for key, value in sfincs.items():
        assert got[key] == pytest.approx(value, rel=0.06), key


# ---------------------------------------------------------------------------
# ambipolarSolve = .true. in a deck
# ---------------------------------------------------------------------------


def _ambipolar_deck() -> str:
    return _pas_deck(0.3).replace(
        "&general\n", "&general\n  ambipolarSolve = .true.\n  Er_min = -3\n  Er_max = 1\n", 1)  # fmt: skip


def test_deck_with_ambipolar_solve_is_solved_at_the_sfincs_root(tmp_path: Path) -> None:
    """Reference: SFINCS v3 (commit 8df5453) on this deck, solverTolerance 1e-12, Er_search_tolerance_f 1e-15."""
    import dkx
    from dkx.io import read_sfincs_h5

    path = _write(tmp_path, _ambipolar_deck())
    out = read_sfincs_h5(dkx.run(path, out_path=tmp_path / "out.h5").output_path)
    values = {name: np.ravel(out[name]) for name in ("Er", "FSABjHat", "particleFlux_vm_psiHat", "heatFlux_vm_psiHat")}
    np.testing.assert_allclose(values["Er"], -0.40657840211430063, rtol=1e-5)
    np.testing.assert_allclose(values["FSABjHat"], 4.132601894060561e-3, rtol=1e-5)
    np.testing.assert_allclose(values["particleFlux_vm_psiHat"], [2.347331869683466e-09, 2.3473318806044446e-09], rtol=1e-5)
    np.testing.assert_allclose(values["heatFlux_vm_psiHat"], [3.937103494021665e-08, 3.564458797499184e-09], rtol=1e-5)


def test_er_scan_of_a_deck_with_ambipolar_solve_keeps_its_fields(tmp_path: Path) -> None:
    from dkx.io import read_sfincs_h5
    from dkx.workflows.scans import run_er_scan

    scan = run_er_scan(input_namelist=_write(tmp_path, _ambipolar_deck()), out_dir=tmp_path / "scan", values=[-1.0, 0.5],
                       compute_solution=True, compute_transport_matrix=False)  # fmt: skip
    for value, out in zip(scan.values, scan.outputs, strict=True):
        assert float(np.ravel(read_sfincs_h5(out)["Er"])[0]) == value


@pytest.mark.parametrize("change", [("&general\n", "&general\n  RHSMode = 3\n"), ("includePhi1 = .false.", "includePhi1 = .true.")])
def test_ambipolar_solve_is_refused_where_sfincs_refuses_it(tmp_path: Path, change: tuple[str, str]) -> None:
    from dkx.inputs import load_sfincs_input

    with pytest.raises(ValueError, match="ambipolarSolve"):
        load_sfincs_input(_write(tmp_path, _ambipolar_deck().replace(*change, 1)))


def test_ambipolar_solve_without_a_root_raises(tmp_path: Path) -> None:
    import dkx

    deck = _ambipolar_deck().replace("&general\n", "&general\n  NEr_ambipolarSolve = 1\n", 1)
    with pytest.raises(RuntimeError, match="ambipolarSolve"):
        dkx.run(_write(tmp_path, deck))
