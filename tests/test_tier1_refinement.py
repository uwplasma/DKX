"""Structured direct defect correction is the library recurrence, unchanged.

The structured direct factor solve is followed by iterative refinement because the
block-Thomas elimination, though backward-stable, can leave the true relative
residual a small multiple of eps above the production gate.  That recurrence
moved from a hand-rolled line in :mod:`dkx.solve` to
:func:`solvax.refine.iterative_refinement`, which owns it, reports the residual
of every sweep, and carries the float32-factor variant.

What has to hold is that the move changed nothing: one sweep of the library
recurrence is the pass it replaced, to the bit.
"""

from __future__ import annotations

import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
from solvax.refine import iterative_refinement

from dkx import solve_structured
from dkx.drift_kinetic import KineticOperator
from dkx.namelist import parse_sfincs_input_text, read_sfincs_input
from dkx.solve_common import _TIER1_REFINEMENT_SWEEPS
from dkx.solve import build_tier1_solver, solve

REF = Path(__file__).parent / "ref"


def _op() -> KineticOperator:
    return KineticOperator.from_namelist(
        read_sfincs_input(REF / "pas_1species_PAS_noEr_tiny_scheme1.input.namelist")
    )


@pytest.mark.parametrize("n_rhs", [None, 3])
def test_one_sweep_reproduces_the_hand_rolled_pass(n_rhs):
    """``x + solve(b - A x)`` is exactly what one sweep computes.

    Checked for a single vector and for a right-hand-side matrix, because the
    replaced code branched on ``b.ndim`` to decide whether to vmap the operator
    and a library that quietly disagreed there would be invisible in RHSMode 1.
    """
    op = _op()
    solver = build_tier1_solver(op)
    rng = np.random.default_rng(0)
    shape = (op.total_size,) if n_rhs is None else (op.total_size, n_rhs)
    b = jnp.asarray(rng.standard_normal(shape))
    apply2d = op.apply if b.ndim == 1 else jax.vmap(op.apply, in_axes=1, out_axes=1)

    x0 = solver.solve(b)
    hand_rolled = x0 + solver.solve(b - apply2d(x0))
    library, _ = iterative_refinement(apply2d, b, solver.solve, iterations=1)

    assert np.array_equal(np.asarray(library), np.asarray(hand_rolled))


def test_the_sweep_count_is_what_the_solver_uses():
    """A silent bump would change the cost of every structured direct solve."""
    assert _TIER1_REFINEMENT_SWEEPS == 1


def test_refinement_reports_a_decreasing_residual():
    """The per-sweep norms are the diagnostic the hand-rolled pass discarded.

    Refinement that is not converging is worth knowing about; before the move
    there was nothing to inspect.
    """
    op = _op()
    solver = build_tier1_solver(op)
    b = jnp.asarray(np.random.default_rng(1).standard_normal(op.total_size))
    _, residuals = iterative_refinement(op.apply, b, solver.solve, iterations=2)
    residuals = np.asarray(residuals)
    assert residuals.shape == (3,)
    assert residuals[-1] <= residuals[0]


def test_the_tier1_solve_still_meets_its_residual_gate():
    """End to end: the property refinement exists to deliver."""
    op = _op()
    rhs = op.rhs()
    result = solve(op, rhs, method="block_tridiagonal", tol=1e-10)
    assert result.converged
    scale = max(float(jnp.linalg.norm(rhs)), 1.0)
    assert float(jnp.linalg.norm(op.apply(result.x) - rhs)) / scale < 1e-12


def test_transposed_solve_is_refined_too():
    """The adjoint path shares the recurrence; an unrefined transpose would
    only show up as a slightly wrong gradient, which is the hardest failure to
    notice."""
    op = _op()
    solver = build_tier1_solver(op)
    from dkx.coarse_precond import _transposed_apply

    apply_t = _transposed_apply(op)
    b = jnp.asarray(np.random.default_rng(2).standard_normal(op.total_size))
    x, residuals = iterative_refinement(
        apply_t, b, lambda r: solver.solve(r, transpose=True), iterations=1
    )
    assert float(jnp.linalg.norm(apply_t(x) - b)) / float(jnp.linalg.norm(b)) < 1e-10
    assert np.asarray(residuals)[-1] <= np.asarray(residuals)[0]


def _monoenergetic(nu_prime: float) -> KineticOperator:
    deck = Path(__file__).parents[1] / "examples/sfincs_examples/monoenergetic_geometryScheme1/input.namelist"
    text = deck.read_text()
    for name, value in (("nuPrime", nu_prime), ("Ntheta", 9), ("Nzeta", 9), ("Nxi", 24)):
        text, n = re.subn(rf"(?m)^(  {name} = ).*$", rf"\g<1>{value}", text)
        assert n == 1, name
    return KineticOperator.from_namelist(parse_sfincs_input_text(text))


def _logged(nu_prime: float, **options):
    op = _monoenergetic(nu_prime)
    rhs = jnp.stack([op.rhs(1), op.rhs(2)], axis=1)
    lines: list[str] = []
    result = solve(op, rhs, tol=1e-10, emit=lines.append, **options)
    return op, rhs, result, [line for line in lines if "second correction" in line]


def _scale_first_solution(monkeypatch, factor: float) -> list:
    """Make the first solution wrong by a known factor, so rounding decides nothing."""
    first, solve_first = [], solve_structured._tier1_refined_solve_compiled

    def scaled(*args, **kwargs):
        first.append(factor * solve_first(*args, **kwargs))
        return first[-1]

    monkeypatch.setattr(solve_structured, "_tier1_refined_solve_compiled", scaled)
    return first


def test_second_correction_is_admitted(monkeypatch):
    """It repairs a first solution that is off by 1e-6; a pivoted dense solve is the reference."""
    _scale_first_solution(monkeypatch, 1 + 1e-6)
    op, rhs, result, second = _logged(1e-5, method="auto")
    assert len(second) == 1 and "accepted" in second[0]
    assert result.converged and result.method == "block_tridiagonal"

    matrix = np.asarray(jax.jit(jax.vmap(op.apply, 1, 1))(jnp.eye(op.total_size)))
    factors = scipy.linalg.lu_factor(matrix)
    dense = scipy.linalg.lu_solve(factors, np.asarray(rhs))
    dense += scipy.linalg.lu_solve(factors, np.asarray(rhs) - matrix @ dense)
    low = 3 * op.n_theta * op.n_zeta  # Legendre modes 0 to 2 carry the coefficients
    error = np.linalg.norm(np.asarray(result.x)[:low] - dense[:low], axis=0)
    assert np.all(error <= 1e-8 * np.linalg.norm(dense[:low], axis=0)), error


def test_refused_second_correction_keeps_the_first_solution(monkeypatch):
    """On refusal the structured result retains the first solution and residual.

    In ``auto`` mode the existing fallback proceeds as before.
    """
    first = _scale_first_solution(monkeypatch, 1e3)
    op, rhs, result, second = _logged(1e-7, method="block_tridiagonal")
    assert len(second) == 1 and "refused" in second[0]
    assert not result.converged
    assert np.array_equal(np.asarray(result.x), np.asarray(first[-1]))
    residual = np.linalg.norm(np.asarray(jax.vmap(op.apply, 1, 1)(result.x) - rhs), axis=0)
    np.testing.assert_allclose(np.asarray(result.residual_norms), residual, rtol=1e-6)


@pytest.mark.parametrize("nu_prime, options", [(1e-3, {}), (1e-6, {"differentiable": True, "check_adjoint": False})])
def test_second_correction_is_not_tried(nu_prime, options):
    """Not when the first correction meets the target, and not in a differentiable solve."""
    assert not _logged(nu_prime, method="block_tridiagonal", **options)[3]
