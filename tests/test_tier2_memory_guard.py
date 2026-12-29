"""The coarse preconditioner generates what it cannot afford to store.

Its dense ``(Ntheta*Nzeta)`` bands are sized exactly by the grid, so a solve
that cannot fit them is knowable before any work happens.  Five upstream decks
need 42.9-53.3 GB of them on a 24 GB machine; left to allocate, the process is
killed by the OS part way through and produces nothing -- no traceback, no
partial output, and a return code indistinguishable from any other crash.  On
the 2026-08-01 upstream campaign that cost those decks 55-90 s each before
dying.

The route out is not a smaller preconditioner but a generated one: the same
simplified operator, the same pins, eliminated from block rows built on demand
so that no band is materialized.  There are two of those, and which one runs is
the difference between a preconditioner and a solver.

``solvax.direct.block_thomas_factor_fn(..., store_offdiagonals=False)`` keeps
only the Schur LU --- a third of the bands --- and
regenerates the two off-diagonal blocks during each substitution sweep.  The
elimination runs once, so the factors are *reusable* across the tens of Krylov
applications a solve makes.  This is the route taken wherever those factors fit.
It is not yet shown to make the 42.9-53.3 GB decks complete --- they are still
killed, for a reason that is about tracing rather than sizing
(docs/benchmarks/performance.md, "Not yet demonstrated at production scale").

``solvax.direct.block_thomas_checkpointed_fn`` retains no band-sized state at
all and re-eliminates on every application, so it is much slower and is taken
only where even the Schur LU does not fit.  It is not dead: that regime is
reachable, and it is the one thing the reusable route cannot do.

Thresholds and their evidence live in
:func:`dkx.coarse_precond._coarse_bands_fit` and
:func:`dkx.coarse_precond._coarse_factors_fit`; these tests pin the behaviour,
not the constants.
"""

from __future__ import annotations

import io
import re
from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from dkx.coarse_precond import (
    _coarse_bands_fit,
    _coarse_factors_fit,
    _coarse_generated_fallback_message,
    _coarse_generated_peak_bytes,
    _coarse_reusable_fallback_message,
    _available_memory_bytes,
    _cgroup_available_bytes,
    _host_memory_bytes,
    build_coarse_preconditioner,
    coarse_preconditioner_band_bytes,
    coarse_preconditioner_factor_bytes,
)
import dkx.coarse_precond as coarse_precond
from dkx.drift_kinetic import KineticOperator
from dkx.namelist import parse_sfincs_input_text, read_sfincs_input
from dkx.solve import build_tier2_preconditioner, solve

REF = Path(__file__).parent / "ref"

# Host sizes that select each route for a given deck.  ``_coarse_bands_fit``
# compares the band bytes against RAM and ``_coarse_factors_fit`` the Schur-LU
# bytes, so half the band size sits between them by construction: too small for
# the bands, ample for a third of them.
def _ram_for_reusable(op: KineticOperator) -> float:
    return 0.5 * coarse_preconditioner_band_bytes(op)


def _small_op() -> KineticOperator:
    return KineticOperator.from_namelist(
        read_sfincs_input(REF / "er_xdot_1species_tiny.input.namelist")
    )


def _load_op(name: str) -> KineticOperator:
    return KineticOperator.from_namelist(read_sfincs_input(REF / f"{name}.input.namelist"))


def _ramped_op() -> KineticOperator:
    """The tiny PAS fixture rescaled so ``Nxi_for_x_option=1`` gives a real ramp.

    The identity rows the ramp's truncated ``(x, l)`` pairs need are one of the
    two pins that make the coarse chain invertible, so the generated route has
    to reproduce them exactly and this deck is where that shows.
    """
    text = (
        (REF / "pas_1species_PAS_noEr_tiny_scheme1.input.namelist")
        .read_text()
        .replace("Nxi = 4", "Nxi = 16")
        .replace("Nx = 3", "Nx = 5")
        .replace("Nxi_for_x_option = 0", "Nxi_for_x_option = 1")
    )
    op = KineticOperator.from_namelist(parse_sfincs_input_text(text))
    assert int(np.min(np.asarray(op.n_xi_for_x))) < op.n_xi
    return op


def test_band_size_is_the_exact_allocation():
    """Three dense TZ blocks per (species, x, L) — an allocation, not a guess."""
    op = _small_op()
    n_s, n_x, n_xi, n_t, n_z = op.f_shape
    assert coarse_preconditioner_band_bytes(op) == pytest.approx(
        3.0 * n_s * n_x * n_xi * (n_t * n_z) ** 2 * 8.0
    )


def test_band_size_grows_quadratically_in_the_angular_grid():
    """The quadratic in ``Ntheta*Nzeta`` is what makes big decks unrunnable."""
    op = _small_op()
    doubled = replace(op, n_theta=2 * op.n_theta)
    ratio = coarse_preconditioner_band_bytes(doubled) / coarse_preconditioner_band_bytes(op)
    assert ratio == pytest.approx(4.0)


def test_generating_the_rows_stores_an_order_of_magnitude_less():
    """The reason the fallback exists at all, stated as the two sizes.

    The bands hold ``3 Nxi`` dense blocks per subsystem; the checkpointed
    elimination holds ``Nxi/cs + 3 cs`` with ``cs ~ sqrt(Nxi)`` for one subsystem
    at a time, which is what turns 53.3 GB into something a 24 GB machine can run.
    """
    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    tall = replace(op, n_xi=400, n_xi_for_x=jnp.full(op.n_x, 400))
    assert _coarse_generated_peak_bytes(tall) < 0.1 * coarse_preconditioner_band_bytes(tall)


def test_the_one_shot_route_holds_one_subsystem_at_a_time(monkeypatch):
    """The printed estimate covers XLA's arguments and buffers of one application, by at most 30%."""
    monkeypatch.setattr(coarse_precond, "_coarse_memory_budget", lambda: 1.0)
    calls = {}
    monkeypatch.setattr(coarse_precond, "_apply_generated_coarse", lambda gen, v, **kw: calls.update(args=(gen, v), kw=kw) or v)
    op = _small_op()
    solve_coarse, _ = build_coarse_preconditioner(op)
    solve_coarse(op.rhs().reshape(-1))
    monkeypatch.undo()
    program = coarse_precond._apply_generated_coarse.lower(*calls["args"], **calls["kw"]).compile()
    memory = program.memory_analysis()
    held = memory.temp_size_in_bytes + memory.argument_size_in_bytes
    assert held <= _coarse_generated_peak_bytes(op) <= 1.3 * held


def test_keeping_only_the_schur_lu_is_a_third_of_the_bands():
    """The sizing the reusable route is chosen on: one of three arrays, not three.

    Stated as a ratio rather than a byte count so it pins the storage *policy*.
    One of the three ``(Nxi, m, m)`` float64 arrays survives, plus the ``(Nxi, m)``
    int32 pivots both policies keep, so the ratio is ``1/3 + 1/(6m)`` exactly ---
    which is a third to within 0.05% at a production angular grid and visibly
    above it on a tiny fixture, and the difference is the pivots rather than
    slack in the estimate.
    """
    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    tall = replace(op, n_xi=400, n_xi_for_x=jnp.full(op.n_x, 400))
    m = tall.n_theta * tall.n_zeta
    ratio = coarse_preconditioner_factor_bytes(tall) / coarse_preconditioner_band_bytes(tall)
    assert ratio == pytest.approx(1.0 / 3.0 + 1.0 / (6.0 * m))

    # The HSX deck this route exists for: 25x51 angular grid, where it is a third.
    production = replace(tall, n_theta=25, n_zeta=51)
    assert coarse_preconditioner_factor_bytes(production) / coarse_preconditioner_band_bytes(
        production
    ) == pytest.approx(1.0 / 3.0, rel=5e-4)


def test_a_deck_that_fits_keeps_the_dense_route(monkeypatch):
    """The fallback must stay out of the way wherever the fast route works."""
    assert _coarse_bands_fit(_small_op())


def test_a_deck_that_does_not_fit_is_routed_to_the_generated_one(monkeypatch):
    """And it must divert wherever the bands would be allocated into a kill."""
    monkeypatch.setattr("dkx.coarse_precond._coarse_memory_budget", lambda: 1.0)
    assert not _coarse_bands_fit(_small_op())


def test_a_deck_that_misses_the_bands_by_under_3x_keeps_reusable_factors(monkeypatch):
    """The routing decision the reusable route exists to make.

    Between the two guards there is a band of machine sizes where the three
    bands do not fit but a third of them does. A deck landing there must keep
    reusable factors rather than fall all the way to the one-shot route, because
    that is the difference between amortizing the elimination over a Krylov
    solve and repeating it every application.
    """
    op = _small_op()
    monkeypatch.setattr("dkx.coarse_precond._coarse_memory_budget", lambda: _ram_for_reusable(op))
    assert not _coarse_bands_fit(op)
    assert _coarse_factors_fit(op)


def test_a_deck_too_small_even_for_the_schur_lu_falls_all_the_way(monkeypatch):
    """The regime the checkpointed route is kept for, and the only one."""
    monkeypatch.setattr("dkx.coarse_precond._coarse_memory_budget", lambda: 1.0)
    op = _small_op()
    assert not _coarse_bands_fit(op)
    assert not _coarse_factors_fit(op)


def test_the_message_states_the_size_and_the_cost(monkeypatch):
    """A solve that silently got an order of magnitude slower is a bug report.

    The message has to say what did not fit, what runs instead, and how to get
    the fast route back.
    """
    op = _small_op()
    monkeypatch.setattr("dkx.coarse_precond._coarse_memory_budget", lambda: 1.0)
    message = _coarse_generated_fallback_message(op)
    assert f"{op.n_theta}x{op.n_zeta}" in message  # the size that did not fit
    assert "block_thomas_checkpointed_fn" in message  # what runs instead
    assert "repeats the elimination" in message  # cost of checkpointed recomputation
    assert "reduce Ntheta/Nzeta or Nxi" in message  # how to get the fast route back
    assert "GiB" in message


def test_the_reusable_message_says_what_it_keeps_and_what_it_costs(monkeypatch):
    """The route most oversized decks take must not read like the one-shot one.

    It has to say what it retains, that the factors are *reused* (which is the
    whole reason it is preferred), and how to shrink them further.
    """
    op = _small_op()
    monkeypatch.setattr("dkx.coarse_precond._coarse_memory_budget", lambda: _ram_for_reusable(op))
    message = _coarse_reusable_fallback_message(op)
    assert f"{op.n_theta}x{op.n_zeta}" in message  # the size that did not fit
    assert "store_offdiagonals=False" in message  # what runs instead
    assert "reused across Krylov applications" in message  # why it is preferred
    assert "It completes; it is not fast." not in message  # not the one-shot claim


@pytest.mark.parametrize(
    "message_fn", [_coarse_generated_fallback_message, _coarse_reusable_fallback_message]
)
def test_fallback_estimates_do_not_guarantee_completion(message_fn, monkeypatch):
    monkeypatch.setattr("dkx.coarse_precond._coarse_memory_budget", lambda: 1.0)
    message = message_fn(_small_op())
    assert "full process RSS" in message
    assert "convergence and runtime are not guaranteed" in message


def test_the_oversized_deck_builds_and_logs_its_route(monkeypatch, caplog):
    """It fires through the route callers actually take, and it produces a solver."""
    monkeypatch.setattr("dkx.coarse_precond._coarse_memory_budget", lambda: 1.0)
    with caplog.at_level("INFO", logger="dkx.coarse_precond"):
        precond, precond_t = build_tier2_preconditioner(_small_op(), "coarse")
    assert "block_thomas_checkpointed_fn" in caplog.text
    assert callable(precond) and callable(precond_t)


def test_the_reusable_route_is_what_a_near_miss_deck_builds(monkeypatch, caplog):
    """A deck that misses the bands by under 3x must report *that* route."""
    op = _small_op()
    monkeypatch.setattr("dkx.coarse_precond._coarse_memory_budget", lambda: _ram_for_reusable(op))
    with caplog.at_level("INFO", logger="dkx.coarse_precond"):
        precond, precond_t = build_tier2_preconditioner(op, "coarse")
    assert "store_offdiagonals=False" in caplog.text
    assert callable(precond) and callable(precond_t)


def test_the_sparse_route_is_not_gated(monkeypatch):
    """The other preconditioner routes stay reachable whatever the bands cost."""
    pytest.importorskip("scipy.sparse.linalg")
    monkeypatch.setattr("dkx.coarse_precond._coarse_memory_budget", lambda: 1.0)
    precond, _ = build_tier2_preconditioner(_small_op(), "sparse")
    assert callable(precond)


def test_unknown_host_memory_does_not_cost_the_fast_route(monkeypatch):
    """A platform that cannot report its RAM must not be demoted on a guess."""
    monkeypatch.setattr("dkx.coarse_precond._coarse_memory_budget", lambda: None)
    assert _coarse_bands_fit(_small_op())


def test_an_accelerator_budgets_device_arrays_on_the_card_and_host_solvers_on_the_host(monkeypatch):
    """The coarse guard reads the card; SuperLU and MUMPS, which factor on the host, keep host memory.

    Host RAM on a Perlmutter GPU node is 256 GB against 40 GB per A100: a guard reading the
    host admits 53 GiB of float64 bands that the card cannot hold.  With preallocation the
    pool is ``pool_bytes``: JAX 0.12.1 on an A4000 reports a 15.60 GiB limit and an 11.70 GiB pool.
    """
    import dkx.coarse_precond as cp
    from dkx import solve_direct

    physical, available = _host_memory_bytes(), 48 * 2**30
    monkeypatch.setattr(cp, "open", lambda *a, **k: io.StringIO(f"MemAvailable: {available // 1024} kB\n"), raising=False)
    monkeypatch.setattr(cp, "_cgroup_available_bytes", lambda: 2.0 * available)
    monkeypatch.setattr(solve_direct, "superlu_peak_bytes", lambda n: 30 * 2**30)  # fits the host, not the card
    stats = {"bytes_limit": 15.6 * 2**30, "pool_bytes": 11.7 * 2**30, "bytes_in_use": 1.7 * 2**30}

    class _Card:
        def memory_stats(self):
            return stats

    monkeypatch.setattr(cp.jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(cp.jax, "devices", lambda *a: [_Card()])
    monkeypatch.delenv("XLA_PYTHON_CLIENT_PREALLOCATE", raising=False)
    assert cp._device_memory_stats() == (11.7 * 2**30, 10.0 * 2**30)
    assert cp._coarse_memory_budget() == 10.0 * 2**30
    assert (_host_memory_bytes(), _available_memory_bytes()) == (physical, available)
    assert solve_direct.superlu_fits(10_000)
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # pool_bytes is only what has grown
    assert cp._device_memory_stats() == (15.6 * 2**30, 13.9 * 2**30)


def test_host_memory_is_readable_here():
    """Guards the assumption the routing rests on, on the platforms we run."""
    total = _host_memory_bytes()
    assert total is None or total > 2**30


# ---------------------------------------------------------------------------
# The three routes must be the same linear map.  The coarse chain is near-singular
# by construction -- its ``l = 0`` block annihilates a distribution constant on
# the flux surface, which is why the rank-one pin exists -- so two exact
# factorizations of it differ along that direction, and comparing their outputs
# on the singular deck would measure the conditioning rather than the code.  The
# equivalence is therefore stated twice: directly on the preconditioner outputs
# where the chain is well conditioned, and as a solve *residual* everywhere,
# which is well posed on every deck.  ``tests/test_sparse_precond.py`` splits
# its equivalences the same way.
# ---------------------------------------------------------------------------

AGREEMENT_CASES = {
    # Each branch of the coarse operator's collision reduction.
    "pas": lambda: _load_op("pas_1species_PAS_noEr_tiny_scheme1"),
    "fokker_planck": lambda: _load_op("quick_2species_FPCollisions_noEr"),
    "phi1_in_collision": lambda: _load_op(
        "fp_1species_FPCollisions_noEr_tiny_withPhi1_inCollision"
    ),
    # The Er term that forces recycled Krylov in the first place, and the mask pin.
    "er_xdot": _small_op,
    "ramped_nxi_for_x": _ramped_op,
}


# The two generated routes, keyed by the RAM size that selects each.  Both are
# parametrized over everywhere the checkpointed one used to be tested alone: they
# eliminate the same pinned chain and differ only in what survives it, so a
# defect in the pins or the mask would show in either.
FALLBACK_ROUTES = {
    "reusable_factors": _ram_for_reusable,
    "checkpointed": lambda op: 1.0,
}


def _generated(op: KineticOperator, monkeypatch, route: str = "checkpointed"):
    """One generated route's ``(precond, precond_t)`` for the same operator."""
    monkeypatch.setattr(
        "dkx.coarse_precond._coarse_memory_budget", lambda: FALLBACK_ROUTES[route](op)
    )
    return build_coarse_preconditioner(op)


# ``er_xdot`` pairs the Er xiDot term with a per-speed constraint border and is
# numerically singular -- ``dkx.solve``'s residual guard rejects its adjoint
# outright, and ``tests/test_sparse_precond.py`` excludes it from
# solution-vector comparisons for the same reason.  It is covered below by the
# well-posed statement instead.
WELL_CONDITIONED = sorted(set(AGREEMENT_CASES) - {"er_xdot"})


def _route_cases(cases):
    """``(route, case)`` pairs; the slow checkpointed route runs only the cheapest decks.

    Both routes eliminate the same pinned chain, so the collision-reduction
    branches are covered by the reusable route on every deck and the
    checkpointed route (2-4 min per deck) adds only its own recomputation path.
    """
    light = {"pas", "ramped_nxi_for_x", "pas_ramp"}
    return [(r, c) for r in sorted(FALLBACK_ROUTES) for c in cases if r != "checkpointed" or c in light]


@pytest.mark.parametrize(("route", "case"), _route_cases(WELL_CONDITIONED))
def test_the_two_routes_are_one_map_forward_and_transposed(
    route: str, case: str, monkeypatch
):
    """Generating the rows changes where the blocks come from and nothing else.

    Both routes are exact factorizations of the same pinned coarse operator, so
    what has to hold is that they act the same on a vector — loosely enough for
    two genuinely different eliminations of a near-singular chain, tightly
    enough to catch a dropped mask, an unpinned ``l = 0`` block or a
    transposition.
    """
    op = AGREEMENT_CASES[case]()
    dense = build_coarse_preconditioner(op)
    generated = _generated(op, monkeypatch, route)
    limit = 2e-3 if op.include_phi1 else 1e-8  # the Phi1 dense route stores float32 factors
    rng = np.random.default_rng(0)
    for _ in range(3):
        v = jnp.asarray(rng.standard_normal(op.total_size))
        for exact, cheap in zip(dense, generated):
            a, b = np.asarray(exact(v)), np.asarray(cheap(v))
            assert np.all(np.isfinite(b))
            assert np.linalg.norm(a - b) / np.linalg.norm(a) < limit


LINEAR_SOLVE_CASES = sorted(set(AGREEMENT_CASES) - {"phi1_in_collision"})


@pytest.mark.parametrize(("route", "case"), _route_cases(LINEAR_SOLVE_CASES))
def test_the_generated_route_does_not_change_the_answer(
    route: str, case: str, monkeypatch
):
    """A preconditioner may change the iteration count and nothing else.

    Stated as a residual so it stays meaningful on the near-singular decks:
    what a solver owes is a small residual, and the solution vector is compared
    only where the operator determines it.
    """
    op = AGREEMENT_CASES[case]()
    rhs = op.rhs()
    reference = solve(op, rhs, method="gmres", tol=1e-10, preconditioner="coarse")
    monkeypatch.setattr(
        "dkx.coarse_precond._coarse_memory_budget", lambda: FALLBACK_ROUTES[route](op)
    )
    generated = solve(op, rhs, method="gmres", tol=1e-10, preconditioner="coarse")
    assert reference.converged and generated.converged

    scale = max(1.0, float(jnp.linalg.norm(rhs)))
    for result in (reference, generated):
        assert float(jnp.linalg.norm(op.apply(result.x) - rhs)) / scale < 1e-9


@pytest.mark.parametrize(
    "budget",
    (
        pytest.param(lambda _op: 1.0, id="checkpointed"),
        pytest.param(_ram_for_reusable, id="reusable_factors"),
    ),
)
def test_the_generated_route_is_jit_safe_over_traced_operator_leaves(
    budget, monkeypatch
):
    """Building it under ``jax.jit`` must compile and agree with the eager build.

    The generated route closes over per-subsystem coefficient arrays and jits
    its own application — an application otherwise re-traces ``Nxi`` generated
    block rows per subsystem — so both have to survive the operator leaves
    arriving as tracers, which is how the differentiable solve and the ``Phi1``
    Newton loop reach it.  A ramped deck is used because its truncation mask is
    non-uniform, which is the part that used to host-materialize.
    """
    import jax  # noqa: PLC0415

    op = _ramped_op()
    leaves, treedef = jax.tree_util.tree_flatten(op)
    v = jnp.asarray(np.linspace(-1.0, 1.0, op.total_size), dtype=jnp.float64)
    monkeypatch.setattr("dkx.coarse_precond._coarse_memory_budget", lambda: budget(op))

    def action(values: list) -> jnp.ndarray:
        precond, _ = build_coarse_preconditioner(jax.tree_util.tree_unflatten(treedef, values))
        return precond(v)

    jitted = np.asarray(jax.jit(action)(leaves))  # compiles
    reference = np.asarray(build_coarse_preconditioner(op)[0](v))
    # Compared in norm, as the dense route's jit-safety test is: XLA is free to
    # fuse the elimination differently inside jit, and a Krylov method consumes
    # the applied vector, not its individual components.
    difference = np.linalg.norm(jitted - reference)
    assert difference <= 1e-6 * max(1.0, float(np.linalg.norm(reference))), difference


@pytest.mark.parametrize(("route", "case"), _route_cases(("full_fp", "pas_ramp")))
def test_the_generated_route_carries_the_transposed_solve(route: str, case: str, monkeypatch):
    """The adjoint runs on ``precond_t``, so it needs its own residual.

    ``SolveResult.adjoint`` records ``||A^T y - g|| / ||g||`` recomputed from
    the operator once the backward pass has executed, which is the transposed
    statement of the test above: the generated route has to reach the same
    transposed residual as the dense one, and produce the same gradient.  The
    full-FP case varies the explicit ``THat`` coefficient with prepared collision
    data fixed; the ramped PAS case scales only the RHS and exercises trimmed
    chains. Neither is a complete physical temperature derivative. A fixed
    pseudo-random cotangent also checks general linear objectives.
    """
    import jax  # noqa: PLC0415

    op0 = _ramped_op() if case == "pas_ramp" else _load_op("quick_2species_FPCollisions_noEr")
    w = jnp.asarray(np.random.default_rng(11).standard_normal(op0.total_size))
    captured: dict[str, object] = {}

    def loss(scale: jnp.ndarray) -> jnp.ndarray:
        op = op0 if case == "pas_ramp" else replace(op0, t_hat=op0.t_hat * scale)
        rhs = op.rhs() * scale if case == "pas_ramp" else op.rhs()
        result = solve(
            op, rhs, method="gmres", tol=1e-10, differentiable=True,
            preconditioner="coarse", record_adjoint=True,
        )  # fmt: skip
        captured["result"] = result
        return jnp.dot(w, result.x)

    dense_grad = float(jax.grad(loss)(jnp.asarray(1.0)))
    dense = captured["result"].adjoint
    assert dense.checked and dense.converged
    dense_adjoint = dense.worst_relative_residual
    assert 0.0 < dense_adjoint < 1e-8

    monkeypatch.setattr(
        "dkx.coarse_precond._coarse_memory_budget", lambda: FALLBACK_ROUTES[route](op0)
    )
    generated_grad = float(jax.grad(loss)(jnp.asarray(1.0)))
    generated = captured["result"].adjoint
    assert generated.checked and generated.converged
    generated_adjoint = generated.worst_relative_residual

    assert 0.0 < generated_adjoint < 1e-8
    assert abs(generated_adjoint - dense_adjoint) < 1e-8
    assert abs(generated_grad - dense_grad) <= 1e-6 * max(abs(dense_grad), 1.0)
    if case == "pas_ramp":
        np.testing.assert_allclose(generated_grad, float(loss(jnp.asarray(1.0))), rtol=1e-8, atol=1e-12)


def test_the_generated_route_solves_a_phi1_deck_to_the_same_state(monkeypatch):
    """The other border, on the decks that have one.

    A ``Phi1`` operator's border is the whole quasineutrality block with a
    *nonzero* border-border term, so ``schur_projected_precond`` eliminates
    something structurally different from the constraint-only border every other
    case here exercises -- and it wraps the f-block inverse, which is exactly the
    piece these routes replace.  A preconditioner may change the Krylov path and
    nothing else, so the Newton solve has to reach the same state to solver
    tolerance.

    Run on the reusable route only, and deliberately.  What the border cares
    about is the *interface* of the f-block inverse, which both generated routes
    present identically, so parametrizing this over both would buy no coverage
    the equivalence tests above do not already give -- and the checkpointed
    variant costs 55 s against 14 s here, on a file that is already among the
    slower ones.  The route tested is the one real decks of this size take.
    """
    route = "reusable_factors"
    from dkx.phi1 import operator_from_input, solve_phi1  # noqa: PLC0415

    op = operator_from_input(REF / "pas_1species_PAS_noEr_tiny_withPhi1_inKinetic_linear.input.namelist")
    reference = solve_phi1(op, tol=1e-9, use_preconditioner=True)
    assert reference.converged

    monkeypatch.setattr(
        "dkx.coarse_precond._coarse_memory_budget", lambda: FALLBACK_ROUTES[route](op)
    )
    generated = solve_phi1(op, tol=1e-9, use_preconditioner=True)
    assert generated.converged
    assert float(generated.residual_norm) < 1e-9

    scale = max(1.0, float(np.linalg.norm(np.asarray(reference.x))))
    assert np.linalg.norm(np.asarray(generated.x) - np.asarray(reference.x)) / scale < 1e-7


# ---------------------------------------------------------------------------
# The budget is available memory, not physical RAM
# ---------------------------------------------------------------------------
# Sizing against physical RAM admits a factor set the machine cannot actually
# hold.  Measured on filteredW7XNetCDF_2species_magneticDrifts_noEr: 14.3 GB of
# float64 factors passes "14.3 <= 24.0" on a 24 GB machine, and then thrashes --
# six hours, resident set oscillating 3.2-8.0 GB, 8.4 of 9.2 GB of swap in use,
# nothing produced.  That is a worse failure than the OOM kill this guard exists
# to prevent, because a kill at least ends.


def test_the_budget_prefers_available_memory_over_physical_ram(monkeypatch):
    monkeypatch.setattr("dkx.coarse_precond._available_memory_bytes", lambda: 4.0e9)
    monkeypatch.setattr("dkx.coarse_precond._host_memory_bytes", lambda: 64.0e9)
    assert coarse_precond._coarse_memory_budget() == 4.0e9
    # The case budget (memory_fraction) and the batch chunking choose routes and
    # sizes, so they read physical RAM: another process cannot change them.
    from dkx import batch, execution

    assert execution._host_memory_budget_bytes() == 64.0e9
    monkeypatch.setattr(batch, "_host_memory_bytes", lambda: 64.0e9)  # bound at import
    assert batch.resolve_memory_budget_bytes() == batch._DEFAULT_BUDGET_FRACTION * 64.0e9


def test_a_small_deck_keeps_its_bands_when_another_job_holds_the_memory(monkeypatch):
    """stFT9 read a 0.0 GiB budget on a loaded box and took 74.6 s warm instead of 0.4 s."""
    monkeypatch.setattr("dkx.coarse_precond._available_memory_bytes", lambda: 0.0)
    monkeypatch.setattr("dkx.coarse_precond._host_memory_bytes", lambda: 64.0e9)
    assert coarse_precond._coarse_memory_budget() == coarse_precond._COARSE_BUDGET_FLOOR
    assert _coarse_bands_fit(_small_op())


def test_the_budget_falls_back_to_physical_ram_when_available_is_unreadable(monkeypatch):
    """A platform that hides the honest number must not lose the guard entirely."""
    monkeypatch.setattr("dkx.coarse_precond._available_memory_bytes", lambda: None)
    monkeypatch.setattr("dkx.coarse_precond._host_memory_bytes", lambda: 64.0e9)
    assert coarse_precond._coarse_memory_budget() == 64.0e9


def test_factors_that_only_fit_physical_ram_are_refused(monkeypatch):
    """The exact shape of the six-hour thrash: fits the box, not the free space."""
    op = _load_op("quick_2species_FPCollisions_noEr")
    factors = coarse_precond.coarse_preconditioner_factor_bytes(op)
    # Room for the factors themselves but not for what holding them really costs.
    monkeypatch.setattr(
        "dkx.coarse_precond._coarse_memory_budget", lambda: factors * 1.05
    )
    assert not coarse_precond._coarse_factors_fit(op)
    monkeypatch.setattr(
        "dkx.coarse_precond._coarse_memory_budget",
        lambda: factors * coarse_precond._COARSE_RESIDENT_OVERHEAD * 1.01,
    )
    assert coarse_precond._coarse_factors_fit(op)


def test_the_resident_overhead_matches_what_was_measured():
    """7.2 GB of factors peaked at 8.87 GB resident: 1.23x."""
    assert 1.2 <= coarse_precond._COARSE_RESIDENT_OVERHEAD <= 1.35
    predicted = 7.2 * coarse_precond._COARSE_RESIDENT_OVERHEAD
    assert abs(predicted - 8.87) < 0.35, f"predicts {predicted:.2f} GB against 8.87 measured"


def test_the_band_route_carries_its_own_resident_overhead():
    """Bands are three arrays where the factors are one; one constant cannot serve both.

    Measured on a 62 GB box: the 42.9 GB-band decks each peaked at 58.5-58.9 GB
    and were OOM-killed 43 s in, because 42.9 * 1.25 = 53.6 had passed a ~54 GB
    budget.  Borrowing the factor route's overhead for the bands is exactly that
    bug.
    """
    assert (
        coarse_precond._COARSE_BAND_RESIDENT_OVERHEAD
        > coarse_precond._COARSE_RESIDENT_OVERHEAD
    )
    assert 42.9 * coarse_precond._COARSE_BAND_RESIDENT_OVERHEAD > 58.9, (
        "the band overhead must cover the 58.9 GB that was actually observed"
    )


def test_the_42gb_bands_are_refused_on_a_62gb_box(monkeypatch):
    """The exact configuration that was OOM-killed on benchmark."""
    op = _load_op("quick_2species_FPCollisions_noEr")
    bands = coarse_precond.coarse_preconditioner_band_bytes(op)
    # A budget that the raw band size clears but the real transient does not.
    monkeypatch.setattr("dkx.coarse_precond._coarse_memory_budget", lambda: bands * 1.3)
    assert not coarse_precond._coarse_bands_fit(op)
    monkeypatch.setattr("dkx.coarse_precond._coarse_memory_budget", lambda: bands * 1.6)
    assert coarse_precond._coarse_bands_fit(op)


def test_float32_bands_take_over_where_float64_ones_do_not_fit(monkeypatch, caplog):
    """Between the two band sizes the factors are stored in float32 and keep float64's iterations.

    The elimination runs in float64 and only the stored rows are rounded, the
    storage-only reduced precision of Anzt et al., Concurrency Computat. Pract.
    Exper. 31, e4460 (2019).  This deck is chosen because Nx = 16 makes its
    electron speed chains ill-conditioned: rounding each row before the Schur
    update instead took 232 iterations here against float64's 164.
    """
    text = (REF / "multispecies_HSX_FPCollisions_DKESTrajectories.input.namelist").read_text()
    for key, value in (("Ntheta", 5), ("Nzeta", 5), ("Nxi", 8), ("Nx", 16)):
        text, count = re.subn(rf"(?m)^(\s*{key}\s*=\s*)\S+", rf"\g<1>{value}", text)
        assert count == 1, key
    op = KineticOperator.from_namelist(parse_sfincs_input_text(text))
    rhs = op.rhs()
    reference = solve(op, rhs, method="gmres", preconditioner="coarse", tol=1e-10, emit=None)
    bands = coarse_precond.coarse_preconditioner_band_bytes(op)
    monkeypatch.setattr("dkx.coarse_precond._coarse_memory_budget", lambda: 0.8 * bands)
    assert not coarse_precond._coarse_bands_fit(op)
    assert coarse_precond._coarse_bands_fit(op, itemsize=4)
    with caplog.at_level("INFO", logger="dkx.coarse_precond"):
        result = solve(op, rhs, method="gmres", preconditioner="coarse", tol=1e-10, emit=None)
    assert "float32" in caplog.text
    assert result.converged
    assert int(result.iterations) <= 1.1 * int(reference.iterations)  # measured 170 against 164
    scale = float(jnp.max(jnp.abs(reference.x)))
    np.testing.assert_allclose(np.asarray(result.x), np.asarray(reference.x), rtol=0, atol=1e-8 * scale)


def test_float32_rows_are_inverted_on_an_accelerator_only(monkeypatch, caplog):
    """A triangular solve is latency-bound on a GPU and a stored inverse is one batched product.

    Float32 rows, warm, A/B/A/B: on an RTX A4000 the inverses took the W7-X drifts deck at
    13x31x40x6 from 3.2 to 1.75 s and a 13x31x40 W7-X PAS deck from 1.9 to 1.5 s; on 16 CPU cores
    they slowed the 672k-unknown PAS deck from 30.3 to 32.5 s, so the CPU keeps the LU.
    """
    op = _small_op()
    bands = coarse_precond.coarse_preconditioner_band_bytes(op)
    monkeypatch.setattr("dkx.coarse_precond._coarse_memory_budget", lambda: 0.8 * bands)
    seen = []
    real = coarse_precond._factor_coarse_rows
    monkeypatch.setattr(coarse_precond, "_factor_coarse_rows", lambda *a, **k: (seen.append(k["inverse"]), real(*a, **k))[1])
    for backend, inverse in (("cpu", False), ("gpu", True)):
        monkeypatch.setattr(coarse_precond.jax, "default_backend", lambda b=backend: b)
        with caplog.at_level("INFO", logger="dkx.coarse_precond"):
            build_coarse_preconditioner(op)
        assert "float32" in caplog.text
        assert seen[-1] is inverse


def test_coarse_gpu_guards_charge_the_krylov_workspace():
    from dkx.memory_model import gpu_gcrot_workspace_bytes

    op = _small_op()
    workspace = gpu_gcrot_workspace_bytes(op.total_size, restart=200, recycle_dim=8)
    bands = coarse_preconditioner_band_bytes(op)
    factors = coarse_preconditioner_factor_bytes(op)

    # Here GCROT sets the peak. One fewer byte rules out each storage route.
    dense_peak = bands + 4 * op.f_size + workspace
    assert _coarse_bands_fit(op, gpu_krylov_memory=(dense_peak, workspace))
    assert not _coarse_bands_fit(op, gpu_krylov_memory=(dense_peak - 1, workspace))
    assert not _coarse_bands_fit(op, indexed_in_loop=True, gpu_krylov_memory=(dense_peak, workspace))
    factor_peak = 2 * factors + workspace
    assert _coarse_factors_fit(op, gpu_krylov_memory=(factor_peak, workspace))
    assert not _coarse_factors_fit(op, gpu_krylov_memory=(factor_peak - 1, workspace))


def test_available_memory_stops_at_the_tightest_cgroup_limit(tmp_path) -> None:
    """A job of 8 GiB inside a slice of 6 GiB: every ancestor's ``memory.max`` binds, and inactive page cache is free."""
    gib = 2**30
    own = tmp_path / "self"
    own.write_text("0::/slice/job\n")
    for group, limit, current, cache in (("slice/job", 8 * gib, 2 * gib, gib), ("slice", 6 * gib, 3 * gib, 0)):
        (tmp_path / group).mkdir(parents=True, exist_ok=True)
        (tmp_path / group / "memory.max").write_text(f"{limit}\n")
        (tmp_path / group / "memory.current").write_text(f"{current}\n")
        (tmp_path / group / "memory.stat").write_text(f"anon 0\ninactive_file {cache}\n")
    assert _cgroup_available_bytes(str(own), str(tmp_path)) == 3 * gib
    (tmp_path / "slice" / "memory.max").write_text("max\n")
    assert _cgroup_available_bytes(str(own), str(tmp_path)) == 7 * gib
    assert _cgroup_available_bytes(str(tmp_path / "absent"), str(tmp_path)) == float("inf")
