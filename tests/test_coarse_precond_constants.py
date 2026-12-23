"""The reusable-factor coarse route must capture no arrays as XLA constants.

The route's whole claim is storage: it keeps one ``(Nxi, TZ, TZ)`` array per
subsystem instead of three, regenerating the two off-diagonal bands inside each
substitution sweep.  That claim is only true if the regeneration reads *traced*
arrays.  A concrete leaf reached from inside a lowering becomes a compile-time
constant of it, XLA holds a second copy, and the bands come back --- which is
exactly how ``filteredW7XNetCDF_2species_magneticDrifts_noEr`` was OOM-killed
at 640 s with JAX reporting ``15.52GB total`` of captured constants.

Two arrays make that happen if left closed over: the Schur LU factors, and the
``(TZ, TZ)`` ``stream``/``exb`` blocks the row generator rebuilds from.  The
second is the easy one to reintroduce by accident, because
``GeneratedBlockTridiagFactors`` carries its generator as a *static* field, so
a generator built outside the jit silently drags its closure in.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

import dkx.coarse_precond as cp
from dkx.coarse_precond import build_coarse_preconditioner
from dkx.drift_kinetic import KineticOperator
from dkx.inputs import read_sfincs_input

REF = Path(__file__).parent / "ref"

#: Two ``(TZ, TZ)`` blocks of the fixture below (9.6 KB each), so a captured
#: generator (ten of them, one per subsystem) trips it and an incidental index
#: array does not.
_CAPTURE_THRESHOLD_BYTES = 20_000


def _load_op(name: str) -> KineticOperator:
    return KineticOperator.from_namelist(read_sfincs_input(REF / f"{name}.input.namelist"))


def _captured_constant_bytes(apply, vector) -> int:
    """Bytes of concrete arrays the compiled regions of ``apply`` close over.

    Read from the traced program rather than from JAX's
    ``jax_captured_constants_warn_bytes`` lowering warning: that option does not
    exist before JAX 0.6.2, and from JAX 0.12.1, where
    ``jax_use_simplified_jaxpr_constants`` is on by default, the check behind it
    is skipped.  The closed-over arrays are the ``consts`` of the jaxprs nested in
    the trace on every version, whatever the lowering later does with them.
    """
    consts: dict[int, int] = {}

    def walk(jaxpr) -> None:
        for eqn in jaxpr.eqns:
            for param in eqn.params.values():
                for sub in param if isinstance(param, (tuple, list)) else (param,):
                    inner = sub if hasattr(sub, "eqns") else getattr(sub, "jaxpr", None)
                    if hasattr(inner, "eqns"):
                        consts.update((id(c), c.nbytes) for c in getattr(sub, "consts", ()))
                        walk(inner)

    # The top level's own consts are not counted: they reach the jit as arguments.
    walk(jax.make_jaxpr(apply)(vector).jaxpr)
    return sum(consts.values())


@pytest.fixture
def reusable_route(monkeypatch):
    """Force the route the large decks take, on a deck whose bands would fit."""
    monkeypatch.setattr(cp, "_coarse_bands_fit", lambda op, itemsize=8, **_: False)
    monkeypatch.setattr(cp, "_coarse_factors_fit", lambda op: True)


@pytest.mark.usefixtures("reusable_route")
def test_the_reusable_route_captures_no_constants():
    op = _load_op("quick_2species_FPCollisions_noEr")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # the route's own notice
        precond, precond_t = build_coarse_preconditioner(op)
    vector = jnp.zeros((op.total_size,), dtype=jnp.float64)

    assert _captured_constant_bytes(precond, vector) < _CAPTURE_THRESHOLD_BYTES
    assert _captured_constant_bytes(precond_t, vector) < _CAPTURE_THRESHOLD_BYTES


@pytest.mark.usefixtures("reusable_route")
def test_rebuilding_the_generator_outside_the_jit_is_what_captures_them():
    """The negative control: without this fix the same route does capture.

    Without it the test above could pass for the wrong reason --- a threshold
    nothing reaches, or a route that never regenerates a block at all.
    """
    op = _load_op("quick_2species_FPCollisions_noEr")
    coef = cp._truncated_coefficients(cp._strip_for_coarse(op))
    mask = op._mask()
    gen_data = cp._coarse_generated_block_data(
        op, coef, mask, None, op._fs_average_factor().reshape(-1), False
    )
    rows = cp._coarse_pinned_block_fns(coef, op.n_xi, *gen_data, False)

    # Concrete leaves, closed over rather than passed: one (TZ, TZ) block per
    # subsystem is enough to trip the threshold.
    @jax.jit
    def regenerate(index):
        return jnp.stack([row(index)[0] for row in rows])

    captured = _captured_constant_bytes(regenerate, jnp.asarray(1, dtype=jnp.int32))
    assert captured >= _CAPTURE_THRESHOLD_BYTES, (
        "closing over the generator no longer captures constants"
    )


@pytest.mark.usefixtures("reusable_route")
def test_the_rebuilt_generator_produces_identical_blocks():
    """Passing the arrays across the jit boundary must not change the operator."""
    op = _load_op("quick_2species_FPCollisions_noEr")
    coef = cp._truncated_coefficients(cp._strip_for_coarse(op))
    mask = op._mask()
    gen_data = cp._coarse_generated_block_data(
        op, coef, mask, None, op._fs_average_factor().reshape(-1), False
    )
    outside = cp._coarse_pinned_block_fns(coef, op.n_xi, *gen_data, False)

    @jax.jit
    def inside(coef_t, subs_t, floor_t, gamma_t, index):
        rows = cp._coarse_pinned_block_fns(coef_t, op.n_xi, subs_t, floor_t, gamma_t, False)
        return [jnp.stack(row(index)) for row in rows]

    index = jnp.asarray(1, dtype=jnp.int32)
    for expected, actual in zip(
        [jnp.stack(row(index)) for row in outside],
        inside(coef, *gen_data, index),
        strict=True,
    ):
        assert jnp.array_equal(expected, actual)


@pytest.mark.usefixtures("reusable_route")
def test_solves_on_the_reusable_route_release_their_factors():
    """Each solve's factors are freed with its result.

    Handed to the Krylov solve as a ``functools.partial``, the factors were baked into
    its compiled program as constants and kept alive by the compilation cache: an
    E_r scan grew by one set of factors per point (3.4 GB each at 506,010 unknowns),
    and on a GPU the program held a second copy of them.
    """
    import gc

    from dkx.solve import solve

    op = _load_op("quick_2species_FPCollisions_noEr")
    rhs = op.rhs()

    def live_bytes_after_solve() -> int:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            solve(op, rhs, method="gmres", preconditioner="coarse", tol=1e-8)
        gc.collect()
        return sum(a.nbytes for a in jax.live_arrays())

    first = live_bytes_after_solve()
    assert live_bytes_after_solve() <= first


def test_the_lazy_projection_first_applied_inside_a_jit_builds_on_every_jax():
    # The transposed bordered projection maps over its border columns; built lazily
    # under ``ensure_compile_time_eval`` that raised "Evaluation rule for 'empty'
    # not implemented" on jax 0.6.2-0.7.2 and failed every Phi1 gradient there.
    def build():
        columns = jax.lax.map(lambda j: jnp.arange(3.0) * j, jnp.arange(4.0))
        return lambda r: r + columns.sum(axis=0)

    precond = cp._lazy_projected_precond(jnp.ones(2), build)
    out = jax.jit(precond)(jnp.ones(3))
    assert jnp.allclose(out, 1.0 + jnp.arange(3.0) * 6.0)


def test_the_coarse_guards_count_the_krylov_programs_copy_of_the_factors(monkeypatch):
    """XLA's own memory analysis of the GCROT program against what the guards charge.

    On an accelerator the reusable route and the speed triangle index their factors
    inside a loop, and XLA copies them once into the program (an RTX A4000 measured
    0.94-1.06 times the stored bytes); the dense route reads unstacked rows and makes
    no copy, and XLA:CPU makes none at all. The GPU guards charge one copy to
    the reusable route and the speed triangle.
    """
    import solvax

    op = _load_op("quick_2species_FPCollisions_noEr")
    b = op.rhs().reshape(-1)

    def temp(precond, factors=()) -> float:
        def run(factors, op, b):
            pc = precond and (lambda v: jax.core.eval_jaxpr(precond, factors, v)[0])
            return solvax.krylov._gcrot_impl(op.apply, b, precond=pc, m=30, k=10, rtol=1e-8, max_restarts=3).x

        return jax.jit(run).lower(factors, op, b).compile().memory_analysis().temp_size_in_bytes

    unpreconditioned = temp(None)
    fits, factors_fit = cp._coarse_bands_fit, cp._coarse_factors_fit
    loop_copies = float(jax.default_backend() == "gpu")
    for route, charged in (("reusable", loop_copies), ("triangle", loop_copies), ("dense", 0.0)):
        monkeypatch.setattr(cp, "_coarse_bands_fit", (lambda op, itemsize=8: False) if route == "reusable" else fits)
        monkeypatch.setattr(cp, "_coarse_factors_fit", (lambda op: True) if route == "reusable" else factors_fit)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            precond, _ = build_coarse_preconditioner(op, retain_speed_triangle=route == "triangle")
        traced = jax.make_jaxpr(precond)(b)  # the factors become arguments of the program
        stored = sum(leaf.nbytes for leaf in traced.consts if leaf.ndim >= 3)
        assert stored > 0
        assert temp(traced.jaxpr, traced.consts) - unpreconditioned <= (charged + 0.1) * stored, route

    # One copy fits this budget; retaining a second copy during the solve does not.
    factors = cp.coarse_preconditioner_factor_bytes(op)
    budget = 1.5 * factors
    monkeypatch.setattr(cp, "_coarse_memory_budget", lambda: budget)
    assert factors_fit(op)
    assert not factors_fit(op, gpu_krylov_memory=(budget, 0))


def test_the_triangle_guard_charges_the_loop_copy_on_the_stored_rows():
    """A truncated ramp copies only the active factor rows, including pivots."""
    op = _load_op("quick_2species_FPCollisions_noEr")
    op = replace(op, n_xi_for_x=jnp.asarray([op.n_xi // 2] + [op.n_xi] * (op.n_x - 1)))
    n_s, n_x, n_xi, n_t, n_z = op.f_shape
    active_rows = n_s * ((n_x - 1) * n_xi + n_xi // 2)
    angles = n_t * n_z
    copied = active_rows * (3 * angles**2 * 8 + 4 * angles)
    bands = cp.coarse_preconditioner_band_bytes(op)
    workspace = int(bands * cp._COARSE_BAND_RESIDENT_OVERHEAD)
    peak = bands + 4 * op.f_size + copied + workspace

    assert cp._coarse_bands_fit(op, indexed_in_loop=True, gpu_krylov_memory=(peak, workspace))
    assert not cp._coarse_bands_fit(op, indexed_in_loop=True, gpu_krylov_memory=(peak - 1, workspace))


@pytest.mark.parametrize("reusable", [True, False], ids=["reusable", "generated"])
def test_a_second_solve_on_the_generated_routes_compiles_nothing(monkeypatch, reusable):
    """Both bands-do-not-fit routes compile once per layout, not once per solve.

    The reusable route's chain eliminations ran as eager scans over freshly built
    generators, and its layout reached SOLVAX's compile key as a new dict each time;
    the generated route built a new ``jax.jit`` per solve.  Every later solve then
    compiled again (11 programs, +60 MB of process memory and about 4 s per solve on
    this deck; the generated route spent 21-26 s of its 22-27 s compiling).
    """
    import logging

    from dkx.solve import solve

    monkeypatch.setattr(cp, "_coarse_bands_fit", lambda op, itemsize=8, **_: False)
    monkeypatch.setattr(cp, "_coarse_factors_fit", lambda op: reusable)
    op = _load_op("quick_2species_FPCollisions_noEr")
    compiled = []

    class Count(logging.Handler):
        def emit(self, record):
            if record.getMessage().startswith("Compiling"):
                compiled.append(record.getMessage().split(" ")[1])

    handler = Count()
    logger = logging.getLogger("jax")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        solve(op, op.rhs(), method="gmres", preconditioner="coarse", tol=1e-8)
        rhs = 1.1 * op.rhs()
        logger.addHandler(handler)
        try:
            with jax.log_compiles():
                solve(op, rhs, method="gmres", preconditioner="coarse", tol=1e-8)
        finally:
            logger.removeHandler(handler)
    assert compiled == []
