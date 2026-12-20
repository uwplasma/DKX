"""Derivatives of the monoenergetic D11*, D31*, D33* in their own scan inputs.

``monoenergetic_database_from_operator`` is differentiated with respect to
the collisionality ``nuPrime``, the normalized radial electric field
``EStar`` and the rotational transform ``iota`` on the tiny scheme-1 deck of
``test_monoenergetic_database.py``, and compared with central differences at
two steps a factor 10 apart.  The error of a central difference falls as the
step squared, so it must drop by about 100 between the two steps (asserted:
more than 30) and be small at the finer one; that rules out an agreement by
coincidence at one step.

Measured (2026-12-13, float64, CPU, structured direct solves):

====================================================  ======================
check                                                 finer-step rel. error
====================================================  ======================
d/d nuPrime at nuPrime = 0.2, EStar = 0               1.6e-7 (2.3e-6 D31*)
d/d nuPrime at nuPrime = 1e-3, EStar = 0 and 1e-2     <= 6e-9
d/d EStar at EStar = 1e-2, nuPrime = 0.2 and 1e-3     <= 3.8e-6
d/d iota (geometry + normalization), two points       <= 1.8e-5
jax.jacfwd against jax.grad                           <= 3e-12
====================================================  ======================

At ``EStar = 0`` the coefficients are even in ``EStar``, so their derivative
there is zero; the test checks that the gradient is zero to rounding.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

MONO_DECK = Path(__file__).parent / "ref" / "monoenergetic_PAS_tiny_scheme1.input.namelist"
OUTPUTS = ("d11_star", "d31_star", "d33_star")


@lru_cache(maxsize=1)
def _setup():
    import jax.numpy as jnp

    from dkx.drift_kinetic import kinetic_operator_from_namelist
    from dkx.inputs import load_sfincs_input
    from dkx.operator_build import _geometry_and_radial
    from dkx.run import _grids_from_input, _raw_with_validated_overrides

    inp = load_sfincs_input(MONO_DECK)
    raw = _raw_with_validated_overrides(inp)
    grids = _grids_from_input(inp, raw)
    geom, radial = _geometry_and_radial(nml=raw, grids=grids)
    op = kinetic_operator_from_namelist(raw)
    b0 = float(geom.b0_over_bbar)
    flux = dict(
        g_hat=float(geom.g_hat),
        i_hat=float(geom.i_hat),
        b0_over_bbar=b0,
        r_hat=float(np.sqrt(2.0 * abs(float(radial.psi_hat)) / abs(b0))),
    )
    angles = (jnp.asarray(grids.theta), jnp.asarray(grids.zeta))
    return op, flux, float(geom.iota), angles


def _dstar(nu_prime, e_star, iota=None, *, geometry_iota: bool = False):
    """``(D11*, D31*, D33*)`` at one scan point; any argument may be traced.

    With ``geometry_iota`` the operator geometry is rebuilt from a Boozer
    spectrum at the same ``iota``, so the derivative covers both the
    geometry and the normalization (``nu_n``, ``dPhiHat/dpsiHat``, ``D*``
    reference values).
    """
    import jax.numpy as jnp

    from dkx.magnetic_geometry import FluxSurfaceGeometry
    from dkx.monoenergetic import monoenergetic_database_from_operator

    op, flux, iota0, (theta, zeta) = _setup()
    iota = iota0 if iota is None else iota
    if geometry_iota:
        f = FluxSurfaceGeometry.from_fourier(
            theta=theta, zeta=zeta, bmnc=jnp.asarray([1.0, 0.06, 0.03]),
            m=jnp.asarray([0, 1, 2]), n=jnp.asarray([0, 0, 1]), n_periods=10,
            iota=iota, g_hat=flux["g_hat"], i_hat=flux["i_hat"],
        )  # fmt: skip
        op = replace(
            op,
            b_hat=f.b_hat,
            db_hat_dtheta=f.db_hat_dtheta,
            db_hat_dzeta=f.db_hat_dzeta,
            d_hat=f.d_hat,
            b_hat_sup_theta=f.b_hat_sup_theta,
            b_hat_sup_zeta=f.b_hat_sup_zeta,
            b_hat_sub_theta=f.b_hat_sub_theta,
            b_hat_sub_zeta=f.b_hat_sub_zeta,
            fsab_hat2=f.fsab_hat2(theta_weights=op.theta_weights, zeta_weights=op.zeta_weights),
        )
    db = monoenergetic_database_from_operator(
        op, [nu_prime], (e_star,), iota=iota, differentiable=True, **flux
    )
    return jnp.stack([getattr(db, name)[0, 0] for name in OUTPUTS])


def _check_against_central_differences(f, x0: float, step: float, *, mode: str = "grad") -> None:
    """Derivative of the 3-vector ``f`` at ``x0`` against central differences at ``step`` and ``step/10``."""
    import jax

    if mode == "grad":
        ad = np.array([float(jax.grad(lambda x, k=k: f(x)[k])(x0)) for k in range(len(OUTPUTS))])
    else:
        ad = np.asarray(jax.jacfwd(f)(x0))
    f_jit = jax.jit(f)
    errors = []
    for h in (step, step / 10.0):
        fd = (np.asarray(f_jit(x0 + h)) - np.asarray(f_jit(x0 - h))) / (2.0 * h)
        assert np.all(np.isfinite(fd)) and np.all(np.abs(fd) > 0.0)
        errors.append(np.abs(ad - fd) / np.abs(fd))
    coarse, fine = errors
    assert np.all(fine < 1e-4), (OUTPUTS, ad, coarse, fine)
    # Central differences converge as h**2: about 100x per factor 10 in h.
    assert np.all(coarse / fine > 30.0), (OUTPUTS, ad, coarse, fine)


@pytest.mark.parametrize(
    ("nu_prime", "e_star"),
    [(0.2, 0.0), (1e-3, 0.0), (1e-3, 1e-2)],
    ids=["nu0.2-E0", "nu1e-3-E0", "nu1e-3-E1e-2"],
)
def test_dstar_gradient_wrt_nu_prime_matches_central_differences(nu_prime: float, e_star: float) -> None:
    _check_against_central_differences(lambda x: _dstar(x, e_star), nu_prime, 1e-2 * nu_prime)


@pytest.mark.parametrize(
    ("nu_prime", "mode"), [(0.2, "grad"), (1e-3, "jacfwd")], ids=["nu0.2-grad", "nu1e-3-jacfwd"]
)
def test_dstar_derivative_wrt_e_star_matches_central_differences(nu_prime: float, mode: str) -> None:
    _check_against_central_differences(lambda x: _dstar(nu_prime, x), 1e-2, 3e-3, mode=mode)


def test_dstar_gradient_wrt_e_star_vanishes_at_zero_field() -> None:
    """The coefficients are even in EStar, so d/dEStar is zero at EStar = 0."""
    import jax

    values = np.asarray(_dstar(1e-3, 0.0))
    for k in range(len(OUTPUTS)):
        g = float(jax.grad(lambda x, k=k: _dstar(1e-3, x)[k])(0.0))
        assert abs(g) < 1e-12 * abs(values[k]), (OUTPUTS[k], g)
    # The same coefficient moves at second order: D(+h) and D(-h) agree.
    h = 1e-3
    up, down = np.asarray(_dstar(1e-3, h)), np.asarray(_dstar(1e-3, -h))
    assert np.all(np.abs(up - down) < 1e-9 * np.abs(values))
    assert np.all(np.abs(up - values) > 1e-8 * np.abs(values))


@pytest.mark.parametrize(
    ("nu_prime", "e_star"), [(0.2, 0.0), (1e-3, 1e-2)], ids=["nu0.2-E0", "nu1e-3-E1e-2"]
)
def test_dstar_gradient_wrt_iota_matches_central_differences(nu_prime: float, e_star: float) -> None:
    iota0 = _setup()[2]
    _check_against_central_differences(
        lambda x: _dstar(nu_prime, e_star, x, geometry_iota=True), iota0, 1e-2 * iota0
    )


def test_database_scan_runs_under_jit_and_matches_eager_values() -> None:
    """jax.jit of the scan (values and gradients) agrees with eager evaluation."""
    import jax

    def d11(nu_prime, e_star):
        return _dstar(nu_prime, e_star)[0]

    eager_value = float(d11(1e-3, 1e-2))
    eager_grad = np.asarray(jax.grad(d11, argnums=(0, 1))(1e-3, 1e-2))
    value, grad = jax.jit(jax.value_and_grad(d11, argnums=(0, 1)))(1e-3, 1e-2)
    np.testing.assert_allclose(float(value), eager_value, rtol=1e-11)
    np.testing.assert_allclose(np.asarray(grad), eager_grad, rtol=1e-10)


def test_concrete_inputs_keep_their_validation_and_float_scalars() -> None:
    import jax

    from dkx.constants import nu_n_from_nu_prime
    from dkx.monoenergetic import monoenergetic_database_from_operator

    op, flux, iota0, _ = _setup()
    with pytest.raises(ValueError, match="nonzero nuPrime"):
        monoenergetic_database_from_operator(op, [0.0], iota=iota0, differentiable=True, **flux)
    # A traced nuPrime still meets the check on concrete flux functions.
    with pytest.raises(ZeroDivisionError):
        jax.grad(lambda x: nu_n_from_nu_prime(nu_prime=x, b0_over_bbar=1.0, g_hat=1.0, i_hat=-1.0, iota=1.0))(1.0)
    db = monoenergetic_database_from_operator(op, [0.2], iota=iota0, **flux)
    for name in ("x0", "w0", "nu_d_hat_x0", "delta", "alpha", "g_hat", "i_hat", "iota", "b0_over_bbar", "r_hat"):
        assert type(getattr(db, name)) is float, name


def test_differentiable_scan_traces_one_solve_for_any_grid_size() -> None:
    """The differentiable scan is one batched solve: more points add only their bookkeeping.

    A loop over the points adds a whole solve to the trace per point (687
    equations for 2 points, 1926 for 6 when this test was written).
    """
    import jax
    import jax.numpy as jnp

    from dkx.monoenergetic import monoenergetic_database_from_operator

    op, flux, iota0, _ = _setup()

    def n_equations(n: int) -> int:
        def d11(nu):
            db = monoenergetic_database_from_operator(
                op, nu, (0.0, 1e-2), iota=iota0, differentiable=True, **flux
            )
            return db.d11_star

        return len(jax.make_jaxpr(d11)(jnp.linspace(0.1, 1.0, n)).eqns)

    small, large = n_equations(1), n_equations(3)
    assert large - small < small / 2, (small, large)
