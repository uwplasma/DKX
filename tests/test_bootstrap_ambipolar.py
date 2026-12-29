"""The ambipolar root inside the traced bootstrap row (``KineticBootstrapMismatch(ambipolar=True)``).

The Newton iteration is checked on analytic radial-current curves through the
real ``operator_at_er`` plumbing, so it needs neither VMEX nor a drift-kinetic
solve; the row against VMEX's implicit Jacobian is in ``test_vmex_kinetic_gradient.py``.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from dkx import bootstrap
from dkx.bootstrap import KineticBootstrapMismatch, batched_with_reverse_jvp
from dkx.drift_kinetic import kinetic_operator_from_namelist
from dkx.inputs import SfincsInput
from dkx.namelist import parse_sfincs_input_text

jax.config.update("jax_enable_x64", True)


class Profiles:
    ne_coeffs, Te_coeffs, Ti_coeffs = [1e19], [1e3], [1e3]


@pytest.fixture(scope="module")
def operator():
    deck = SfincsInput.from_params(
        geometryScheme=1, psiAHat=1.0, aHat=0.3, inputRadialCoordinate=1,
        inputRadialCoordinateForGradients=4, psiN_wish=0.5, Zs=[1.0, -1.0],
        mHats=[1.0, 5.446170214e-4], nHats=[0.5, 0.5], THats=[1.0, 1.2],
        dNHatdrHats=[-0.3, -0.3], dTHatdrHats=[-1.0, -1.1], collisionOperator=1,
        Delta=4.5694e-3, alpha=1.0, nu_n=8.330e-3, Er=1.0, Ntheta=5, Nzeta=5, Nxi=6, NL=4, Nx=3,
    )  # fmt: skip
    return kinetic_operator_from_namelist(parse_sfincs_input_text(deck.to_namelist()))


def _newton(operator, curve, er0, **options):
    term = KineticBootstrapMismatch(Profiles(), ambipolar=True, **options)
    unit = operator.dphi_hat_dpsi_hat_kinetic  # dPhi/dpsi at E_r = 1 kV/m

    def evaluate(op):  # (J_r, <j.B>) as functions of E_r = dPhi/dpsi / unit
        e = op.dphi_hat_dpsi_hat_kinetic / unit
        return curve(e), 2.0 * e

    return [np.asarray(v) for v in jax.jit(lambda e0: bootstrap._newton(term._search(), evaluate, operator, e0))(er0)]


def test_newton_stays_on_the_branch_it_starts_on_and_returns_the_slopes(operator) -> None:
    """Three roots at -3, 1 and 4: the warm start picks the root, and the slopes belong to it."""
    cubic = lambda e: (e + 3.0) * (e - 1.0) * (e - 4.0) / 10.0  # noqa: E731
    for start, root in ((-2.0, -3.0), (0.5, 1.0), (3.0, 4.0)):
        e, d_r, d_b, converged = _newton(operator, cubic, np.float64(start), er_tol=1e-6)
        assert converged and abs(e - root) < 1e-6, (start, e)
        assert abs(d_r - (3 * root**2 - 4 * root - 11) / 10.0) < 1e-6 and abs(d_b - 2.0) < 1e-9


def test_newton_reports_a_missing_root_and_caps_its_step(operator) -> None:
    e, _, _, converged = _newton(operator, lambda e: 1.0 + e**2, np.float64(3.0), er_max_step=0.5)
    assert not converged and abs(e - 3.0) <= 16 * 0.5  # no root: no convergence, bounded drift
    e, *_ = _newton(operator, lambda e: e - 10.0, np.float64(0.0), er_max_step=2.0, er_tol=1e-6)
    assert abs(e - 10.0) < 1e-6  # a linear curve is solved in steps of at most 2 kV/m
    # A root 40 kV/m away is beyond the 16 x 2 kV/m reach: reported, not returned as found.
    e, _, _, converged = _newton(operator, lambda e: e - 40.0, np.float64(0.0), er_tol=1e-6)
    assert not converged and e == 32.0
    e, _, _, converged = _newton(operator, lambda e: e - 40.0, np.float64(0.0), er_tol=1e-6, er_iterations=24)
    assert converged and abs(e - 40.0) < 1e-6


def test_the_host_report_refuses_after_a_traced_search() -> None:
    term = KineticBootstrapMismatch(Profiles(), ambipolar=True)
    assert term.unconverged == 0 and np.all(term.electric_field() == term.er_initial)
    term._traced_search = True  # what a root search inside jit leaves behind
    for read in (term.electric_field, lambda: term.unconverged):
        with pytest.raises(RuntimeError, match="with_roots=True"):
            read()
    with pytest.raises(ValueError, match="ambipolar"):
        KineticBootstrapMismatch(Profiles()).current_profiles(None, None, with_roots=True)


def test_the_ambipolar_row_has_its_own_default_grid() -> None:
    """Nx = 4 is 30% off at E_r != 0 (measured on the QI seed); the default uses Nx = 7."""
    assert KineticBootstrapMismatch(Profiles(), ambipolar=True).resolution["Nx"] == 7
    assert KineticBootstrapMismatch(Profiles()).resolution["Nx"] == 4
    assert KineticBootstrapMismatch(Profiles(), ambipolar=True, resolution={"Nx": 3}).resolution == {"Nx": 3}


# <j.B> [MA T/m^2] at s = 0.183, 0.383, 0.583, 0.783 on 9 x 9 x 32, 13 x 13 x 64 and 17 x 17 x 64 (second case:
# 17 x 21 x 64), PAS, Nx = 6.  Against the finest grid of each series, rows marked 1 are off by 12 % or more,
# the others by 6 % or less.
@pytest.mark.parametrize("currents, unresolved", [
    ([[0.7074, 0.1855, -0.1142, -0.0792], [0.0116, -0.1263, -0.2001, -0.0885],
      [0.0028, -0.1049, -0.1056, -0.0598]], [1, 1, 1, 1]),  # quasi-isodynamic, one E_r
    ([[0.7067, 0.1629, -0.1500, -0.0840], [0.0061, -0.1282, -0.1817, -0.0781],
      [-0.0491, -0.0853, -0.0954, -0.0520]], [1, 1, 1, 1]),  # E_r per surface: s = 0.783 needs the third grid
    ([[14.4138, -1.5902, -6.0367, -5.8846], [14.3530, -1.5739, -6.0846, -6.1542],
      [14.3533, -1.5744, -6.0834, -6.2871]], [0, 0, 0, 0]),  # quasi-axisymmetric
    ([[-0.3459, -0.4172, -0.5131, -0.5006], [-0.3365, -0.3582, -0.4607, -0.4772],
      [-0.3376, -0.3575, -0.4557, -0.4730]], [0, 1, 1, 0]),  # quasi-helical
])  # fmt: skip
def test_the_grid_check_names_the_unresolved_surfaces_and_no_other(monkeypatch, currents, unresolved) -> None:
    term, rt, solved = _grid_check(monkeypatch, currents)
    s = term.rows(31)[1]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        np.testing.assert_allclose(term.check_grid(None, rt)[1], 1e6 * np.array(currents))
    text = "".join(str(w.message) for w in caught if "does not resolve" in str(w.message))
    assert [f"s = {x:.3f}" in text for x in s] == [bool(u) for u in unresolved], text
    sizes = [dict(Ntheta=n, Nzeta=n, Nxi=xi, mboz=m, nboz=m) for n, xi, m in ((9, 32, 10), (13, 64, 14), (17, 64, 18))]
    assert [grid for grid, _ in solved] == [dict(term.resolution, **size) for size in sizes]
    for _, er in solved:  # every grid, also this one, is solved at the roots of this grid
        np.testing.assert_allclose(er, ROOTS)


ROOTS = np.array([-9.8, -14.1, -18.0, -20.8])


def _grid_check(monkeypatch, currents, converged=(True,) * 4):
    """A row whose real host root search gets ``ROOTS`` and whose prescribed-``E_r`` solves return ``currents``."""
    solved = []

    def kinetic(term, state, rt, roots=None):
        assert not term.ambipolar and roots is None  # no root correction: a plain solve at the prescribed E_r
        s = term.rows(31)[1]
        solved.append((dict(term.resolution, mboz=term.mboz, nboz=term.nboz), [term._er_at(x) for x in s]))
        return s, 1e6 * np.array(currents[len(solved) - 1]), None

    monkeypatch.setattr(KineticBootstrapMismatch, "_kinetic", kinetic)
    term = KineticBootstrapMismatch(Profiles(), [0.2, 0.4, 0.6, 0.8], ambipolar=True)
    rt = SimpleNamespace(setup=SimpleNamespace(s_full=np.linspace(0, 1, 31)), resolution=SimpleNamespace(nfp=2))
    term._stage = lambda state, rt: (None, None, {"iota": np.ones(4)}, 1.0)
    monkeypatch.setattr(bootstrap, "_row_roots", lambda *_: (ROOTS, np.ones(4), np.ones(4), np.array(converged)))
    return term, rt, solved


def test_the_grid_check_refuses_failed_roots_failed_solves_and_bad_limits(monkeypatch) -> None:
    term, rt, solved = _grid_check(monkeypatch, [[1.0] * 4] * 3, converged=(True, False, True, True))
    with pytest.raises(RuntimeError, match=r"no converged ambipolar root at s = \[0.383\]"):
        term.check_grid(None, rt)  # the root is finite, but the search did not converge
    assert not solved
    for bad in (np.nan, np.inf):
        for k in range(3):
            currents = np.ones((3, 4))
            currents[k, 1] = bad
            term, rt, solved = _grid_check(monkeypatch, currents)
            with pytest.raises(RuntimeError, match=r"solve on the .* grid failed at s = \[0.383\]"):
                term.check_grid(None, rt)
            assert len(solved) == k + 1  # nothing is solved after a failure
    for limit in (-0.1, np.nan, np.inf):
        with pytest.raises(ValueError, match="limit"):
            term.check_grid(None, rt, limit=limit)


def test_a_failed_host_search_raises_and_keeps_the_last_converged_roots(monkeypatch) -> None:
    term, rt, _ = _grid_check(monkeypatch, [], converged=(True, False, True, True))
    with pytest.raises(RuntimeError, match=r"no converged ambipolar root at s = \[0.383\] \(Newton started at"):
        term.roots(None, rt)
    assert term.unconverged == 1
    with pytest.raises(RuntimeError, match="failed on 1 surfaces: no E_r"):
        term.electric_field()
    np.testing.assert_allclose(term._er, np.where([True, False, True, True], ROOTS, term.er_initial))
    # An optimizer may swallow what is raised: each failed search warns once, under the default filter too.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        for _ in range(2):
            with pytest.raises(RuntimeError, match="no converged ambipolar root"):
                term.roots(None, rt)
    assert [str(w.message).split("search ")[-1] for w in caught] == ["2 of this term)", "3 of this term)"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # -W error
        with pytest.raises(RuntimeError, match="no converged ambipolar root"):
            term.roots(None, rt)
    monkeypatch.setattr(bootstrap, "_row_roots", lambda *_: (ROOTS, np.ones(4), np.ones(4), np.ones(4, bool)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        term.roots(None, rt)
    assert not caught


def test_a_failed_surface_among_converged_ones_is_not_finite(monkeypatch) -> None:
    jnp = jax.numpy
    cases = [
        (jnp.zeros(3), jnp.ones(3), jnp.ones(3), jnp.array([True, False, True])),
        (jnp.zeros(3), jnp.array([1.0, jnp.inf, 1.0]), jnp.ones(3), jnp.array([True, True, True])),
        (jnp.zeros(3), jnp.ones(3), jnp.array([1.0, jnp.inf, 1.0]), jnp.array([True, True, True])),
    ]
    rt = SimpleNamespace(setup=SimpleNamespace(s_full=np.linspace(0, 1, 13)), resolution=SimpleNamespace(nfp=2))
    for roots_tuple in cases:
        term = KineticBootstrapMismatch(Profiles(), [0.25, 0.5, 0.75], mismatch=False, ambipolar=True)
        chain = batched_with_reverse_jvp(lambda k, spectrum, psi: 1e6 * (k + 1.0) * spectrum["iota"] * psi,
                                         np.arange(3.0))  # fmt: skip
        monkeypatch.setattr(bootstrap, "_row_roots", lambda *_, r=roots_tuple: r)
        monkeypatch.setattr(bootstrap, "_row_currents", lambda options, stacked, spectra, psi, c=chain: c(spectra, psi))
        term._stage = lambda state, rt: (None, None, {"iota": state * jnp.ones(3)}, 1.0)
        row = jax.jit(lambda st, t=term: t.residuals_state(st, rt))
        value, slope = jax.jvp(row, (jnp.asarray(2.0),), (jnp.asarray(1.0),))
        np.testing.assert_array_equal(value, [2.0, np.nan, 6.0])
        np.testing.assert_array_equal(slope, [1.0, np.nan, 3.0])
        assert np.isnan(jax.grad(lambda st, r=row: jnp.sum(r(st) ** 2))(jnp.asarray(2.0)))
        _, _, (_, converged) = jax.jit(lambda st, t=term: t._kinetic(st, rt))(jnp.asarray(2.0))
        np.testing.assert_array_equal(np.asarray(converged), [True, False, True])
