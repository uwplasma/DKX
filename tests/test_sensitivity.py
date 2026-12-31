from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dkx.namelist import read_sfincs_input
from dkx.sensitivity import linear_observable_algebraic_error


def test_rhs1_moment_observables_jvp_vjp_dot_product_gates() -> None:
    """Adjoint dot-product gates through the canonical moment observables.

    Replaces the retired legacy probing-observable machinery: the canonical
    per-species moment table (``run.profile_moments_from_operator``) is a pure
    differentiable function of the state, so forward/reverse sensitivities of
    the flux/flow observables must satisfy <cotangent, J tangent> ==
    <J^T cotangent, tangent>.
    """
    from dkx.drift_kinetic import kinetic_operator_from_namelist
    from dkx.run import profile_moments_from_operator

    input_path = Path(__file__).parent / "ref" / "pas_1species_PAS_noEr_tiny.input.namelist"
    op = kinetic_operator_from_namelist(read_sfincs_input(input_path))
    rng = np.random.default_rng(12)
    state = jnp.asarray(rng.normal(size=(int(op.total_size),)), dtype=jnp.float64)
    tangent = jnp.asarray(rng.normal(size=(int(op.total_size),)), dtype=jnp.float64)
    cotangent = jnp.asarray(0.75, dtype=jnp.float64)

    diagnostic_functions = {
        "particle_flux_vm_psi_hat": lambda x: profile_moments_from_operator(op, x)[
            "particleFlux_vm_psiHat"
        ][0],
        "heat_flux_vm_psi_hat": lambda x: profile_moments_from_operator(op, x)["heatFlux_vm_psiHat"][0],
        "fsab_flow": lambda x: profile_moments_from_operator(op, x)["FSABFlow"][0],
        "fsab_jhat": lambda x: jnp.vdot(op.z_s, profile_moments_from_operator(op, x)["FSABFlow"]),
    }

    for name, diagnostic in diagnostic_functions.items():
        _, pushed = jax.jvp(diagnostic, (state,), (tangent,))
        _, pullback = jax.vjp(diagnostic, state)
        (pulled,) = pullback(cotangent)
        assert abs(float(jnp.vdot(cotangent, pushed) - jnp.vdot(pulled, tangent))) < 1.0e-10, name


@pytest.mark.parametrize("rhs_scale", [1., 1e-200, 1e200])
def test_algebraic_moment_error_recovers_manufactured_signed_error(rhs_scale, tmp_path):
    # Nonnormal, nonsymmetric operator: transposing the wrong solve changes J.
    a = jnp.array([[2., 9., 0.], [0., 3., -4.], [0., 0., 5.]])
    exact = rhs_scale * jnp.array([1., -2., 3.])
    x = exact + rhs_scale * jnp.array([.002, -.001, .003])
    c = jnp.array([1., 2., -1.])
    out = linear_observable_algebraic_error(
        rhs=a @ exact, state=x, observable_vector=c, apply=lambda x: a @ x,
        transpose_apply=lambda x: a.T @ x,
        transpose_solve=lambda b: jnp.linalg.solve(a.T, b),
        primal_rtol=.01, adjoint_rtol=1e-12,
    )
    assert out["signed_correction"] / rhs_scale == pytest.approx(float(c @ ((exact-x)/rhs_scale)), abs=1e-13)
    assert out["corrected_observable"] / rhs_scale == pytest.approx(float(c @ (exact/rhs_scale)))
    assert out["primal_relative_residual"] > 0
    assert not out["is_bound"]
    assert json.loads(json.dumps(out)) == out

    from dkx.result import Result

    result = Result(case_id="manufactured", case_name="linear", workflow="profile",
                    arrays={"objective": np.array(out["observable"])},
                    dimensions={"objective": ()}, metadata={"algebraic_error": out})
    restored = Result.load(result.save(tmp_path / "audit.nc"))
    assert restored.metadata["algebraic_error"] == out


@pytest.mark.parametrize("failure", ["primal", "adjoint", "nonfinite", "shape", "zero_rhs"])
def test_algebraic_moment_error_rejects_invalid_equations(failure):
    b = jnp.ones(2)
    x = b if failure != "primal" else b * 2
    if failure == "nonfinite":
        x = x.at[0].set(jnp.nan)
    if failure == "shape":
        x = jnp.ones(3)
    if failure == "zero_rhs":
        b, x = jnp.zeros(2), jnp.array([1e-200, 0.])
    with pytest.raises(ValueError):
        linear_observable_algebraic_error(
            rhs=b, state=x, observable_vector=jnp.ones(2), apply=lambda v: v,
            transpose_apply=lambda v: v,
            transpose_solve=lambda v: v * (2 if failure == "adjoint" else 1),
            primal_rtol=0., adjoint_rtol=0.,
        )


def test_algebraic_error_uses_the_packed_or_pinned_physical_system():
    # A zero padded row can retain a leaked column; its raw transpose is not
    # the adjoint of the active one-dimensional problem A_active = [2].
    raw = jnp.array([[2., 3.], [0., 0.]])
    pinned = raw @ jnp.diag(jnp.array([1., 0.])) + jnp.diag(jnp.array([0., 1.]))
    args = dict(rhs=jnp.array([2., 0.]), state=jnp.array([.999, 0.]),
                observable_vector=jnp.array([1., 0.]), apply=lambda x: pinned @ x,
                transpose_solve=lambda b: jnp.linalg.solve(pinned.T, b),
                primal_rtol=.01, adjoint_rtol=1e-12)
    out = linear_observable_algebraic_error(**args, transpose_apply=lambda x: pinned.T @ x)
    assert out['signed_correction'] == pytest.approx(.001)
    with pytest.raises(ValueError, match='adjoint relative residual'):
        linear_observable_algebraic_error(**args, transpose_apply=lambda x: raw.T @ x)
