"""Algebraic error estimate for linear moments of a solved system.

For ``J = c^T x`` with ``A x = b``, the adjoint ``A^T lambda = c`` turns the
primal residual into a signed error estimate. Derivatives of DKX outputs come
from ``jax.grad`` and ``jax.jvp`` through :func:`dkx.solve.solve`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

# The JAX backend is imported below; dkx/runtime.py explains why this is here.
from .runtime import configure as _configure_runtime

_configure_runtime()

import jax.numpy as jnp

Array = Any
VectorSolver = Callable[[jnp.ndarray], jnp.ndarray]
LinearOperatorApply = Callable[[jnp.ndarray], jnp.ndarray]


def _as_vector(name: str, value: Array) -> jnp.ndarray:
    array = jnp.asarray(value, dtype=jnp.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1D vector.")
    return array


def linear_observable_algebraic_error(
    *, rhs: Array, state: Array, observable_vector: Array,
    apply: LinearOperatorApply, transpose_apply: LinearOperatorApply,
    transpose_solve: VectorSolver, primal_rtol: float, adjoint_rtol: float,
) -> dict[str, Any]:
    """Audit a linear moment's algebraic error without assembling a matrix.

    With r=b-Ax and A^T lambda=c, c^T(x_exact-x)=lambda^T r. A numerical
    adjoint leaves a remainder (c-A^T lambda)^T(x_exact-x), so this is an
    estimate, not a rigorous bound or a discretization/geometry error estimate.
    Callers supply original constrained operator actions and a qualified
    transpose solver; tighten that solve to check estimate stability. Reporting
    is synchronous and outside AD. The returned scalars fit Result.metadata.
    """
    primal_rtol, adjoint_rtol = float(primal_rtol), float(adjoint_rtol)
    if any(not math.isfinite(t) or t < 0 for t in (primal_rtol, adjoint_rtol)):
        raise ValueError("residual tolerances must be finite and nonnegative")
    b = _as_vector("rhs", rhs)

    def checked(name, value):
        v = _as_vector(name, value)
        if not v.size or v.shape != b.shape or not bool(jnp.all(jnp.isfinite(v))):
            raise ValueError(f"{name} must be finite, nonempty, and match rhs shape")
        return v

    def relative_norm(defect, reference):
        # A shared scale avoids both norm underflow and inf/inf on finite data.
        scale = jnp.maximum(jnp.max(jnp.abs(defect)), jnp.max(jnp.abs(reference)))
        scale = jnp.where(scale == 0, 1.0, scale)
        numerator = float(jnp.linalg.norm(defect / scale))
        denominator = float(jnp.linalg.norm(reference / scale))
        return numerator / denominator if denominator else (0.0 if numerator == 0 else math.inf)

    b = checked("rhs", b)
    x = checked("state", state)
    c = checked("observable_vector", observable_vector)
    r = checked("primal defect", b - checked("apply(state)", apply(x)))
    primal_residual = relative_norm(r, b)
    if primal_residual > primal_rtol:
        raise ValueError(f"original primal relative residual {primal_residual} exceeds {primal_rtol}")
    lam = checked("adjoint", transpose_solve(c))
    dual_defect = checked("adjoint defect", c - checked("transpose_apply(adjoint)", transpose_apply(lam)))
    adjoint_residual = relative_norm(dual_defect, c)
    if adjoint_residual > adjoint_rtol:
        raise ValueError(f"original adjoint relative residual {adjoint_residual} exceeds {adjoint_rtol}")
    value, correction = float(jnp.vdot(c, x)), float(jnp.vdot(lam, r))
    if not all(math.isfinite(v) for v in (value, correction, value + correction)):
        raise ValueError("nonfinite observable or algebraic correction")
    return {
        "kind": "linear_observable_algebraic_estimate",
        "observable": value, "signed_correction": correction,
        "absolute_estimate": abs(correction), "corrected_observable": value + correction,
        "primal_relative_residual": primal_residual,
        "adjoint_relative_residual": adjoint_residual,
        "primal_rtol": primal_rtol, "adjoint_rtol": adjoint_rtol,
        "is_bound": False,
    }


__all__ = ("linear_observable_algebraic_error",)
