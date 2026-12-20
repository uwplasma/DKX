"""The direct route builds its matrix instead of sampling it.

Sampling costs one operator application per column, which is what
``max_dense_size`` bounds and why this route refused every production deck: the
collaborator grid alone would need 66,004 applications. The assembly costs one
application per group of columns that share no row, so the bound does not apply
to it, and the factorization decides what the route can afford.
"""

from __future__ import annotations

import numpy as np
import pytest

import dkx
from dkx.solve import solve
from _solve_modules import solve_modules

CASE = dict(
    geometryScheme=1, inputRadialCoordinate=3, rN_wish=0.3,
    B0OverBBar=1.0, epsilon_t=-0.07, epsilon_h=0.0, iota=0.4542,
    GHat=3.7481, IHat=0.0, psiAHat=0.15596, aHat=0.5585,
    Zs=[1.0], mHats=[1.0], nHats=[1.0], THats=[1.0],
    dNHatdrHats=[-0.5], dTHatdrHats=[-1.0],
    Ntheta=5, Nzeta=1, Nxi=6, NL=4, Nx=4,
    collisionOperator=0, Delta=4.5694e-3, alpha=1.0, nu_n=0.01,
)


@pytest.fixture(scope="module")
def operator():
    return dkx.run(**CASE).operator


def _spy(monkeypatch, module, name) -> list:
    calls: list = []
    real = getattr(module, name)

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, counted)
    return calls


def test_it_assembles_rather_than_sampling_above_the_bound(operator, monkeypatch) -> None:
    """The bound counts operator applications per column; the assembly does not
    pay them, so it is not what the bound is about."""
    solve_module = solve_modules
    sampled = _spy(monkeypatch, solve_module, "materialize_csr")
    result = solve(
        operator, np.asarray(operator.rhs()), method="direct",
        tol=1e-10, max_dense_size=10,
    )
    assert result.converged
    assert sampled == [], "the route sampled the matrix column by column"
    assert float(np.asarray(result.residual_norms)[-1]) < 1e-10


def test_it_scales_the_matrix_before_factoring_it(operator, monkeypatch) -> None:
    """These rows carry streaming, collision and constraint terms at once, and a
    factorization picks its pivots from what it is handed."""
    solve_module = solve_modules
    scaled = _spy(monkeypatch, solve_module, "equilibrate")
    solve(
        operator, np.asarray(operator.rhs()), method="direct",
        tol=1e-10, max_dense_size=10,
    )
    assert len(scaled) == 1


def test_it_answers_what_the_iterative_route_answers(operator) -> None:
    """A different route to the same equation must reach the same solution."""
    rhs = np.asarray(operator.rhs())
    direct = solve(operator, rhs, method="direct", tol=1e-10, max_dense_size=10)
    iterative = solve(operator, rhs, method="gmres", tol=1e-12)
    a = np.asarray(direct.x).reshape(-1)
    b = np.asarray(iterative.x).reshape(-1)
    assert np.linalg.norm(a - b) / np.linalg.norm(b) < 1e-8


def test_it_refuses_clearly_when_it_can_neither_assemble_nor_sample(
    operator, monkeypatch
) -> None:
    """An operator whose pattern is unavailable falls back to the bound, and the
    refusal has to name both halves: the applications sampling would cost, and
    why the assembly that avoids them did not run."""
    import dkx.assembly as assembly

    def unavailable(*args, **kwargs):
        raise NotImplementedError("no pattern for this operator")

    monkeypatch.setattr(assembly, "assemble_operator", unavailable)
    with pytest.raises(RuntimeError, match="no pattern for this operator") as excinfo:
        solve(
            operator, np.asarray(operator.rhs()), method="direct",
            tol=1e-10, max_dense_size=10,
        )
    message = str(excinfo.value)
    assert "max_dense_size=10" in message
    assert "column by column" in message


def test_a_small_deck_still_samples(operator, monkeypatch) -> None:
    """Below the bound nothing changes: sampling is exact and needs no pattern."""
    solve_module = solve_modules
    sampled = _spy(monkeypatch, solve_module, "materialize_csr")
    solve(
        operator, np.asarray(operator.rhs()), method="direct",
        tol=1e-10, max_dense_size=10**6,
    )
    assert len(sampled) == 1


def _loss(op0, **kw):
    from dataclasses import replace
    import jax.numpy as jnp

    w = jnp.asarray(np.random.default_rng(0).standard_normal(op0.total_size))

    def loss(p, method="direct", k=1, **extra):
        total = 0.0
        for i in range(k):  # k operators, each with its own factorization
            op = replace(op0, t_hat=op0.t_hat * p[0] * (1.0 + 0.1 * i),
                         dphi_hat_dpsi_hat=op0.dphi_hat_dpsi_hat + p[1],
                         dphi_hat_dpsi_hat_kinetic=op0.dphi_hat_dpsi_hat_kinetic + p[1])
            x = solve(op, op.rhs(), method=method, emit=None, **kw, **extra).x
            total = total + jnp.sum(w * x)
        return total

    return loss


def _count_factorizations(monkeypatch) -> list:
    calls: list = []
    real = solve_modules._factor_direct

    def counted(*args, **kwargs):
        if not kwargs.get("matrix_only"):
            calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(solve_modules, "_factor_direct", counted)
    return calls


@pytest.mark.parametrize("collision_operator", [0, 1])
def test_gradients_flow_through_the_host_solves(collision_operator, monkeypatch) -> None:
    """Eager grad, jvp and hessian of a solution functional in temperature and
    E_r match central differences and the iterative route, at one
    factorization per operator; jit or vmap over the operator is refused."""
    import jax
    import jax.numpy as jnp

    op0 = dkx.run(**dict(CASE, collisionOperator=collision_operator)).operator
    loss = _loss(op0)
    p0 = jnp.array([1.0, 0.0])
    factored = _count_factorizations(monkeypatch)
    grad = np.asarray(jax.grad(loss)(p0))
    assert len(factored) == 1
    jax.grad(lambda p: loss(p, k=6))(p0)
    assert len(factored) == 7
    for i, e in enumerate(np.eye(2)):
        np.testing.assert_allclose(jax.jvp(loss, (p0,), (jnp.asarray(e),))[1], grad[i], rtol=1e-13)
        for h, rtol in ((1e-4, 1e-6), (1e-6, 1e-7)):  # measured 3e-8 and 2.4e-9
            fd = (loss(p0 + h * e) - loss(p0 - h * e)) / (2 * h)
            np.testing.assert_allclose(grad[i], fd, rtol=rtol)
    iterative = jax.grad(lambda p: loss(p, "gmres", differentiable=True, tol=1e-12))(p0)
    np.testing.assert_allclose(grad, iterative, rtol=1e-10)
    np.testing.assert_allclose(  # measured 1e-13
        jax.hessian(loss)(p0),
        jax.hessian(lambda p: loss(p, "gmres", differentiable=True, tol=1e-12))(p0),
        rtol=1e-9, atol=1e-12)
    for refused, p in ((jax.jit(jax.grad(loss)), p0), (jax.vmap(jax.grad(loss)), jnp.stack([p0, p0]))):
        with pytest.raises(NotImplementedError, match="differentiates eagerly only"):
            refused(p)
    rhs = op0.rhs()  # a concrete operator under jit is factored while tracing
    np.testing.assert_allclose(
        jax.jit(lambda b: solve(op0, b, method="direct", emit=None).x)(rhs),
        solve(op0, rhs, method="direct", emit=None).x, rtol=1e-12, atol=1e-15)
    with pytest.raises(ValueError, match="transpose=True needs concrete inputs"):
        jax.jit(lambda b: solve(op0, b, method="direct", transpose=True).x)(rhs)


def test_traced_solves_run_no_jax_and_factor_once(monkeypatch) -> None:
    """The callbacks run with JAX unreachable; two right-hand sides, several
    outputs and a tolerance only the rounding floor meets cost one
    factorization; stale caller factors are replaced; factors do not outlive
    the eager gradient that built them; CUDA-only is refused."""
    from dataclasses import replace
    import jax
    import jax.numpy as jnp

    host, calls = solve_modules._host_direct, []
    monkeypatch.setattr(solve_modules, "_host_direct", lambda *a: calls.append(a) or host(*a))
    op0 = dkx.run(**dict(CASE, constraintScheme=1, Ntheta=11, Nzeta=5, Nxi=8, Nx=5)).operator
    p0 = jnp.array([1.0, 0.0])
    factored = _count_factorizations(monkeypatch)
    assert np.isfinite(jax.grad(_loss(op0, tol=1e-14))(p0)).all() and len(factored) == 1

    def columns(s):
        op = replace(op0, t_hat=op0.t_hat * s)
        b = jnp.stack([op.rhs(), jnp.linspace(-1.0, 1.0, op.total_size)], axis=1)
        return solve(op, b, method="direct", emit=None).x

    jax.grad(lambda s: jnp.sum(columns(s) ** 2))(1.0)
    jax.jacrev(lambda s: columns(s)[:5, 0])(1.0)
    assert len(factored) == 3
    stale = solve(replace(op0, t_hat=op0.t_hat * 1.5), op0.rhs(), method="direct", emit=None).factors
    stale_grad = jax.grad(_loss(op0, factors=stale))(p0)
    assert len(factored) == 5  # the stale factors, then one refactorization
    np.testing.assert_allclose(stale_grad, jax.grad(_loss(op0))(p0), rtol=1e-8)

    class NoJax:
        def __getattr__(self, name):
            raise AssertionError(f"a host callback reached jax ({name})")

    import sys
    for module in [m for name, m in list(sys.modules.items()) if name.startswith(("dkx", "solvax"))]:
        for name in ("jax", "jnp"):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, NoJax())
    for transpose in (False, True):  # replayed with JAX unreachable, on stale factors too
        state, _, b = [c for c in calls if c[1] == transpose][-1]
        for replay in (state, dict(state, factors=stale, fresh=False)):
            assert np.isfinite(host(replay, transpose, b)).all()
    monkeypatch.undo()
    import gc
    import weakref

    built: list = []
    real = solve_modules._factor_direct

    def tracked(*args, **kwargs):
        out = real(*args, **kwargs)
        if not kwargs.get("matrix_only"):
            built.append(weakref.ref(out))
        return out

    monkeypatch.setattr(solve_modules, "_factor_direct", tracked)
    for i in range(5):
        jax.grad(_loss(op0))(p0 * (1.0 + 1e-3 * i))
    gc.collect()
    assert len(built) == 5 and sum(r() is not None for r in built) <= 1
    jax.jvp(_loss(op0), (p0,), (p0,))
    gc.collect()
    assert len(built) == 6 and all(r() is None for r in built)
    monkeypatch.undo()
    platforms = jax.config.jax_platforms
    jax.config.update("jax_platforms", "cuda")
    try:
        with pytest.raises(RuntimeError, match="JAX_PLATFORMS=cuda,cpu"):
            jax.grad(_loss(op0))(p0)
    finally:
        jax.config.update("jax_platforms", platforms)
