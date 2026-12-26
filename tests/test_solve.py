"""Referee tests for ``dkx.solve`` — the plan-§2.3 three-route auto-policy.

Tiny fixtures only (shared with ``tests/test_drift_kinetic.py``):

- structured direct (analytic block-Thomas) must match the sparse direct solve to 1e-10
  on the monoenergetic (RHSMode=3) and PAS (RHSMode=1) fixtures, and match the
  recorded Fortran v3 ``stateVector`` fixtures on the RHSMode=3 transport
  columns (the referee formerly provided by the retired probing-based
  ``solvers/block_tridiagonal_transport`` POC);
- recycled Krylov (GCROT + coarse-operator preconditioner) must converge on the
  Fokker-Planck two-species fixture, match sparse direct to 1e-8, and need
  strictly fewer iterations than the unpreconditioned solve;
- the auto-policy must pick structured direct for the PAS family and recycled Krylov for FP;
- recycling + warm start across an Er continuation must cut iterations;
- ``jax.grad`` through the differentiable structured direct solve must match finite
  differences.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import dataclasses

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse.linalg as sparse_linalg

from dkx.drift_kinetic import KineticOperator
from dkx.namelist import parse_sfincs_input_text, read_sfincs_input
from dkx.coarse_precond import _COARSE_DIAGONAL_FLOOR, _l0_pin_gamma
from _solve_modules import solve_modules
from dkx.solve import (
    _keep_lowest,
    SolveResult,
    _resolve_subsystem_batch,
    build_coarse_preconditioner,
    materialize_dense,
    solve,
    tier1_available,
    tier1_full_band_bytes,
    tier1_peak_memory_bytes,
    tier1_truncated_peak_memory_bytes,
    tier1_truncated_subsystem_width,
    tier1_truncated_tail_blocks,
)

REF = Path(__file__).parent / "ref"
KEEP = 4  # Legendre blocks the truncated kernel keeps by default for RHSMode 1


def _load_op(name: str) -> KineticOperator:
    return KineticOperator.from_namelist(read_sfincs_input(REF / f"{name}.input.namelist"))


def _load_text(name: str) -> str:
    return (REF / f"{name}.input.namelist").read_text()


def _load_sugama_op() -> KineticOperator:
    """A ``collisionOperator=3`` (improved Sugama) deck from the FP fixture text.

    Reuses the two-species Fokker-Planck namelist with ``collisionOperator``
    switched to 3 (no new golden fixture): the improved Sugama operator has the
    same dense ``(species, x)`` block layout as Fokker-Planck and defaults to
    ``constraintScheme=1``.
    """
    txt = _load_text("quick_2species_FPCollisions_noEr").replace(
        "collisionOperator = 0", "collisionOperator = 3"
    )
    return KineticOperator.from_namelist(parse_sfincs_input_text(txt))


def _dense_solve(op: KineticOperator, rhs2d: np.ndarray) -> np.ndarray:
    return sla.solve(materialize_dense(op), rhs2d)


def _rel_err(x: np.ndarray, ref: np.ndarray) -> float:
    scale = max(1.0, float(np.max(np.abs(ref))))
    return float(np.max(np.abs(x - ref))) / scale


# ---------------------------------------------------------------------------
# Structured direct == sparse direct on the structured direct family
# ---------------------------------------------------------------------------


def test_tier1_matches_dense_monoenergetic_rhsmode3() -> None:
    op = _load_op("monoenergetic_PAS_tiny_scheme1")
    rhs = jnp.stack([op.rhs(1), op.rhs(2)], axis=1)  # both transport drives
    result = solve(op, rhs, method="block_tridiagonal", tol=1e-10, atol=0.0)
    assert result.method == "block_tridiagonal"
    assert result.converged
    targets = 1e-10 * np.linalg.norm(np.asarray(rhs), axis=0)
    assert np.all(np.asarray(result.residual_norms) <= targets)
    x_ref = _dense_solve(op, np.asarray(rhs))
    assert _rel_err(np.asarray(result.x), x_ref) < 1e-10


def test_tier1_matches_dense_pas_rhsmode1() -> None:
    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    rhs = op.rhs()
    result = solve(op, rhs, method="block_tridiagonal")
    assert result.converged
    x_ref = _dense_solve(op, np.asarray(rhs)[:, None])[:, 0]
    assert _rel_err(np.asarray(result.x), x_ref) < 1e-10
    # rhs was 1-D: the solution must come back 1-D.
    assert result.x.shape == rhs.shape


@pytest.mark.parametrize("base", ("monoenergetic_PAS_tiny_scheme1", "monoenergetic_PAS_tiny_scheme11"))
def test_tier1_matches_recorded_fortran_state_vectors_rhsmode3(base: str) -> None:
    """Structured direct must reproduce the frozen v3 PETSc stateVector for both transport drives.

    This is the direct Fortran referee for the structured direct route on the
    RHSMode=3 transport columns; it replaces the equality test against the
    retired probing-based ``solvers/block_tridiagonal_transport`` POC.
    """
    from dkx.validation.fortran import read_petsc_vec

    op = _load_op(base)
    rhs = jnp.stack([op.rhs(1), op.rhs(2)], axis=1)
    result = solve(op, rhs, method="block_tridiagonal")
    assert result.converged
    x = np.asarray(result.x)
    for which_rhs in (1, 2):
        x_ref = read_petsc_vec(REF / f"{base}.whichRHS{which_rhs}.stateVector.petscbin").values
        assert _rel_err(x[:, which_rhs - 1], x_ref) < 1e-10, f"whichRHS={which_rhs}"


# ---------------------------------------------------------------------------
# Truncated structured direct: memory-driven routing, full parity, moments, gradients
# ---------------------------------------------------------------------------


def _vm_moments(op: KineticOperator, x_stack: np.ndarray) -> dict[str, np.ndarray]:
    """vm particle/heat/momentum fluxes + FSABFlow of solved states."""
    from dkx.moments import (
        FluxSurface,
        SpeciesParams,
        StateLayout,
        VelocityGrid,
        vm_flux_moments_batch,
    )
    from dkx.run import profile_moments_from_operator

    layout = StateLayout(
        n_species=op.n_species, n_x=op.n_x, n_xi=op.n_xi, n_theta=op.n_theta,
        n_zeta=op.n_zeta, include_phi1=False, constraint_scheme=op.constraint_scheme,
    )  # fmt: skip
    vgrid = VelocityGrid(x=op.x, x_weights=op.x_weights, n_xi_for_x=op.n_xi_for_x)
    surface = FluxSurface.from_operator(op)
    species = SpeciesParams.from_operator(op)
    m = vm_flux_moments_batch(
        layout, vgrid, surface, species, jnp.asarray(x_stack), delta=op.delta, alpha=op.alpha
    )
    return {
        "particleFlux": np.asarray(m.particle_flux_vm_psi_hat),
        "heatFlux": np.asarray(m.heat_flux_vm_psi_hat),
        "FSABFlow": np.asarray(m.fsab_flow),
        # Local vm momentum flux: contracts the l=1 and l=3 Legendre blocks.
        "momentumFlux": np.stack([
            np.asarray(profile_moments_from_operator(op, x)["momentumFluxBeforeSurfaceIntegral_vm"])
            for x in x_stack
        ]),
    }


@pytest.mark.parametrize("method", ["auto", "block_tridiagonal", "gmres", "direct"])
def test_complex_right_hand_side_is_refused_and_its_parts_solve_as_columns(method) -> None:
    """The operator is real: ``A x = (1 + 2i) b`` has ``x = (1 + 2i) A^-1 b``, so no route may drop the imaginary part."""
    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    b = op.rhs()
    with pytest.raises(TypeError, match="two columns"):
        solve(op, (1 + 2j) * b, method=method, emit=None)
    parts = np.asarray(solve(op, jnp.stack([b, 2 * b], axis=1), method=method, emit=None).x)
    np.testing.assert_allclose(parts[:, 1], 2 * parts[:, 0], rtol=1e-7, atol=1e-9 * np.abs(parts).max())


def test_tier1_memory_estimate_hand_computed() -> None:
    """The full-band byte formula must match a hand-computed value exactly.

    ``bytes = 3 * sum_x(Nxi_for_x) * n_species * (n_theta * n_zeta)**2 * 8`` —
    here n_theta=3, n_zeta=2 (m=6, m**2=36), n_xi=4, n_x=2, n_species=1 with
    uniform Nxi_for_x: 3 * (4+4) * 1 * 36 * 8 = 6912 bytes; the peak estimate
    is 2.5x that.  A ramped Nxi_for_x counts only the retained blocks.
    """
    fake = SimpleNamespace(
        n_theta=3, n_zeta=2, n_xi=4, n_x=2, n_species=1, n_xi_for_x=np.array([4, 4])
    )
    assert tier1_full_band_bytes(fake) == 3 * 4 * 1 * 2 * 36 * 8
    assert tier1_full_band_bytes(fake) == pytest.approx(6912.0)
    assert tier1_peak_memory_bytes(fake) == pytest.approx(2.5 * 6912.0)
    ramped = SimpleNamespace(
        n_theta=3, n_zeta=2, n_xi=4, n_x=2, n_species=1, n_xi_for_x=np.array([3, 4])
    )
    assert tier1_full_band_bytes(ramped) == 3 * (3 + 4) * 1 * 36 * 8


def test_auto_policy_selects_full_vs_truncated_by_budget() -> None:
    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    rhs = op.rhs()
    # Default (8 GB) budget dwarfs this tiny case: full factorization.
    r_full = solve(op, rhs, method="auto")
    assert r_full.method == "block_tridiagonal"
    # A deliberately tiny budget forces the truncated block-Thomas kernel.
    r_trunc = solve(op, rhs, method="auto", tier1_memory_budget_gb=1e-12)
    assert r_trunc.method == "block_tridiagonal_truncated"
    assert r_trunc.converged


def test_truncated_defect_correction_avoids_krylov_fallback() -> None:
    # One elimination leaves 1.7e-11 relative residual here; one defect correction 6e-13.
    op = _load_op("monoenergetic_PAS_tiny_scheme1")
    rhs = jnp.stack([op.rhs(1), op.rhs(2)], axis=1)
    r = solve(op, rhs, method="auto", tier1_memory_budget_gb=1e-12, tol=1e-11)
    assert r.method == "block_tridiagonal_truncated"
    assert r.converged


def test_auto_policy_truncation_invalid_falls_through_to_tier2() -> None:
    # Structured-direct-eligible operator, but the RHS carries Legendre support at l>=keep:
    # the truncated kernel would be inexact, so auto must fall back to recycled Krylov.
    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    rhs = np.asarray(op.rhs())
    n_s, n_x, n_xi, n_t, n_z = op.f_shape
    f = rhs[: op.f_size].reshape(n_s, n_x, n_xi, n_t * n_z).copy()
    f[0, 0, 3, 0] = 1.0  # inject l=3 support; keep=3 < Nxi=4 (the default 4 is full recovery here)
    rhs_bad = jnp.concatenate([jnp.asarray(f).reshape(-1), jnp.asarray(rhs[op.f_size :])])
    r = solve(op, rhs_bad, method="auto", tier1_memory_budget_gb=1e-12, tol=1e-9, tier1_keep_lowest=3)
    assert r.method == "gcrot"
    assert r.converged


@pytest.mark.parametrize("name", ["monoenergetic_PAS_tiny_scheme1", "pas_1species_PAS_noEr_tiny_scheme1"])
def test_full_recovery_checkpoints_under_a_small_budget(name: str) -> None:
    """Full-state truncated solves agree whether Schur factors are stored or checkpointed."""
    op = _load_op(name)
    rhs = op.rhs(1) if name.startswith("mono") else op.rhs()
    kw = dict(method="block_tridiagonal_truncated", tier1_keep_lowest=op.n_xi)
    stored = solve(op, rhs, tier1_memory_budget_gb=100.0, **kw)
    ckpt = solve(op, rhs, tier1_memory_budget_gb=1e-6, **kw)
    assert stored.converged and ckpt.converged
    scale = np.max(np.abs(np.asarray(stored.x)))
    assert np.max(np.abs(np.asarray(stored.x) - np.asarray(ckpt.x))) < 1e-12 * scale


@pytest.mark.parametrize(
    "name,which",
    [
        ("pas_1species_PAS_noEr_tiny_scheme1", None),  # RHSMode=1 drive
        ("monoenergetic_PAS_tiny_scheme1", (1, 2)),  # RHSMode=3 transport drives
    ],
)
def test_truncated_matches_full_lowest_blocks_and_moments(name: str, which) -> None:
    op = _load_op(name)
    if which is None:
        rhs = op.rhs()
    else:
        rhs = jnp.stack([op.rhs(w) for w in which], axis=1)

    full = solve(op, rhs, method="block_tridiagonal")
    trunc = solve(op, rhs, method="block_tridiagonal_truncated")
    assert trunc.method == "block_tridiagonal_truncated"
    assert trunc.converged

    # Four blocks where the RHSMode 1 momentum flux (l = 1 and 3) is written, three otherwise.
    keep = _keep_lowest(op, None)
    assert keep == (4 if which is None else 3)
    n_s, n_x, n_xi, n_t, n_z = op.f_shape
    n_tz = n_t * n_z
    xf, xt = np.asarray(full.x), np.asarray(trunc.x)
    ff = xf[: op.f_size].reshape(n_s, n_x, n_xi, n_tz, -1)
    ft = xt[: op.f_size].reshape(n_s, n_x, n_xi, n_tz, -1)
    # The lowest keep Legendre blocks are exact; higher blocks are zero-padded.
    dl = np.linalg.norm(ft[:, :, :keep] - ff[:, :, :keep]) / np.linalg.norm(ff[:, :, :keep])
    assert dl < 1e-10
    assert not np.any(ft[:, :, keep:])

    # The written output moments contract only l < keep, so they match.
    xf_stack = xf.T if xf.ndim == 2 else xf[None, :]
    xt_stack = xt.T if xt.ndim == 2 else xt[None, :]
    m_full, m_trunc = _vm_moments(op, xf_stack), _vm_moments(op, xt_stack)
    for key in ("particleFlux", "heatFlux", "FSABFlow"):
        a, b = m_full[key], m_trunc[key]
        rel = np.abs(a - b) / np.maximum(np.abs(a), 1e-300)
        assert rel.max() < 1e-10, f"{key}: {rel.max():.3e}"
    if which is not None:
        return  # RHSMode 2/3 write no momentum flux.
    a, b = m_full["momentumFlux"], m_trunc["momentumFlux"]
    assert np.linalg.norm(a - b) < 1e-10 * np.linalg.norm(a), np.linalg.norm(a - b) / np.linalg.norm(a)


def test_truncated_selected_tail_matches_full_constrained_solution() -> None:
    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    assert op.constraint_scheme == 2
    rhs = op.rhs()
    full = solve(op, rhs, method="block_tridiagonal")
    trunc = solve(op, rhs, method="block_tridiagonal_truncated")
    selected = np.asarray(tier1_truncated_tail_blocks(op, rhs, trunc.x))[..., 0]
    expected = np.asarray(full.x)[: op.f_size].reshape(op.f_shape)
    expected = expected[:, :, -2:].reshape(selected.shape)
    np.testing.assert_allclose(selected, expected, rtol=1e-11, atol=1e-14)


@pytest.mark.parametrize("short_chain", [False, True])
def test_ramped_truncated_selected_tail_matches_independent_full_state(short_chain) -> None:
    op = _ramped_pas_op(short_chain)
    rhs = op.rhs()
    trunc = solve(op, rhs, method="block_tridiagonal_truncated")
    selected = np.asarray(tier1_truncated_tail_blocks(op, rhs, trunc.x))[..., 0]
    reference = solve(op, rhs, method="gmres", tol=1e-12)
    f_ref = np.asarray(reference.x)[: op.f_size].reshape(op.f_shape)
    for ix, active in enumerate(np.asarray(op.n_xi_for_x)):
        np.testing.assert_allclose(
            selected[:, ix],
            f_ref[:, ix, int(active) - 2 : int(active)].reshape(selected[:, ix].shape),
            rtol=2e-10,
            atol=1e-14,
        )


def test_gradient_through_truncated_route_matches_finite_differences() -> None:
    op0 = _load_op("pas_1species_PAS_noEr_tiny_scheme1")

    def loss(t_hat_scalar: jnp.ndarray) -> jnp.ndarray:
        op = replace(op0, t_hat=jnp.reshape(t_hat_scalar, (1,)))
        # Tiny budget forces the truncated kernel; grad flows straight through
        # the block-Thomas sweeps (no full-operator IFT wrapper).
        result = solve(
            op, op.rhs(), method="auto", tier1_memory_budget_gb=1e-12, differentiable=True
        )
        return jnp.sum(result.x**2)

    t0 = float(op0.t_hat[0])
    g = float(jax.grad(loss)(jnp.asarray(t0)))
    eps = 1e-6
    fd = float((loss(jnp.asarray(t0 + eps)) - loss(jnp.asarray(t0 - eps))) / (2.0 * eps))
    assert np.isfinite(g) and np.isfinite(fd) and abs(fd) > 0.0
    np.testing.assert_allclose(g, fd, rtol=1e-4)


def test_traced_truncated_route_meets_tol_or_returns_nan() -> None:
    """Under ``jit``/``grad`` the partial truncated route is held to ``tol``.

    One elimination of these two drives leaves a 1.7e-11 relative residual on
    the retained rows; one defect correction 6e-13. ``converged`` cannot be
    read under tracing, so a traced state must meet ``tol`` or be NaN.
    """
    op0 = _load_op("monoenergetic_PAS_tiny_scheme1")
    rhs = jnp.stack([op0.rhs(1), op0.rhs(2)], axis=1)
    w = jnp.asarray(np.random.default_rng(3).standard_normal((op0.total_size, 2)))

    def state(scale, tol, differentiable=True):
        op = replace(op0, t_hat=op0.t_hat * scale)
        return solve(op, rhs, method="block_tridiagonal_truncated", tol=tol,
                     differentiable=differentiable, emit=None).x

    x = np.asarray(jax.jit(lambda s: state(s, 1e-11))(1.0))
    r = np.asarray(rhs) - np.asarray(jax.vmap(op0.apply, 1, 1)(x))
    r = r[: op0.f_size].reshape(*op0.f_shape, 2)[:, :, :2]  # rows the retained blocks fix
    assert np.all(np.linalg.norm(r.reshape(-1, 2), axis=0)
                  <= 1e-11 * np.linalg.norm(np.asarray(rhs), axis=0))
    g = float(jax.grad(lambda s: jnp.sum(w * state(s, 1e-11)))(1.0))
    eps = 1e-4  # measured agreement 8e-7; smaller steps hit solve noise
    fd = float(jnp.sum(w * (state(1 + eps, 1e-13, False) - state(1 - eps, 1e-13, False)))) / (2 * eps)
    np.testing.assert_allclose(g, fd, rtol=1e-5)
    # A tolerance below what the route reaches is NaN, value and gradient.
    assert np.all(np.isnan(np.asarray(jax.jit(lambda s: state(s, 1e-15))(1.0))))
    assert np.isnan(float(jax.jit(jax.grad(lambda s: jnp.sum(w * state(s, 1e-15))))(1.0)))


# ---------------------------------------------------------------------------
# Ramped (non-uniform Nxi_for_x) PAS decks: per-subsystem truncated structured direct
# ---------------------------------------------------------------------------


def _ramped_pas_op(short_chain: bool = False) -> KineticOperator:
    """The tiny PAS fixture rescaled so Nxi_for_x_option=1 gives a real ramp.

    ``short_chain`` gives the slowest speed node fewer Legendre blocks than the
    truncated kernel keeps (``Nxi_for_x_option=3`` allows three).
    """
    text = (
        _load_text("pas_1species_PAS_noEr_tiny_scheme1")
        .replace("Nxi = 4", "Nxi = 16")
        .replace("Nx = 3", "Nx = 5")
        .replace("Nxi_for_x_option = 0", "Nxi_for_x_option = 1")
    )
    op = KineticOperator.from_namelist(parse_sfincs_input_text(text))
    # The whole point: the production speed-dependent Legendre ramp.
    assert int(np.min(np.asarray(op.n_xi_for_x))) < op.n_xi
    if short_chain:
        op = replace(op, n_xi_for_x=jnp.asarray(op.n_xi_for_x).at[0].set(KEEP - 1))
    return op


@pytest.mark.parametrize("width", [1, "auto"])
def test_generated_factors_solve_both_physical_borders(width):
    from dkx.solve_structured import _build_generated_full_solver
    op = _ramped_pas_op()
    a = np.asarray(materialize_dense(op, pin_masked_dofs=True))
    exact = np.random.default_rng(77).normal(size=(op.total_size, 2))
    exact *= np.asarray(op.active_dof_mask())[:, None]
    rhs = jnp.asarray(a @ exact)
    rhs_t = jnp.asarray(a.T @ exact)
    def both(b, bt):
        prepared = _build_generated_full_solver(op, width)
        return prepared(b), prepared(bt, transpose=True)
    values = jax.jit(both)(rhs, rhs_t)
    for matrix, b, x in zip((a, a.T), (rhs, rhs_t), values):
        x = np.asarray(x)
        assert np.linalg.norm(matrix @ x - b) <= 1e-10 * np.linalg.norm(b)
        assert np.linalg.norm(x-exact) <= 1e-8 * np.linalg.norm(exact)


@pytest.mark.parametrize("short_chain", [False, True])
def test_ramped_pas_routes_truncated_and_matches_pinned_references(short_chain) -> None:
    """Auto must route ramped PAS decks to the per-subsystem truncated kernel.

    The solution (lowest KEEP Legendre blocks and the vm flux/flow moments)
    must match both pinned references — recycled Krylov and the dense pinned
    direct solve — to 1e-10; higher blocks are zero-padded.
    """
    op = _ramped_pas_op(short_chain)
    rhs = op.rhs()

    trunc = solve(op, rhs, method="auto")
    assert trunc.method == "block_tridiagonal_truncated"
    assert trunc.converged

    gcrot = solve(op, rhs, method="gmres", tol=1e-12)
    assert gcrot.converged
    dense = sla.solve(materialize_dense(op, pin_masked_dofs=True), np.asarray(rhs))

    n_s, n_x, n_xi, n_t, n_z = op.f_shape
    n_tz = n_t * n_z
    xt = np.asarray(trunc.x)
    ft = xt[: op.f_size].reshape(n_s, n_x, n_xi, n_tz)
    assert np.max(np.abs(ft[:, :, KEEP:])) == 0.0
    for x_ref in (np.asarray(gcrot.x), dense):
        f_ref = x_ref[: op.f_size].reshape(n_s, n_x, n_xi, n_tz)
        dl = np.linalg.norm(ft[:, :, :KEEP] - f_ref[:, :, :KEEP]) / np.linalg.norm(f_ref[:, :, :KEEP])
        assert dl < 1e-10
        # The sources of this drive are numerically zero; agree absolutely.
        np.testing.assert_allclose(
            xt[op.f_size :], x_ref[op.f_size :], atol=1e-12 * np.linalg.norm(f_ref)
        )
        m_t = _vm_moments(op, xt[None, :])
        m_ref = _vm_moments(op, x_ref[None, :])
        for key in ("particleFlux", "heatFlux", "FSABFlow"):
            rel = np.abs(m_t[key] - m_ref[key]) / np.maximum(np.abs(m_ref[key]), 1e-300)
            assert rel.max() < 1e-10, f"{key}: {rel.max():.3e}"
        a, b = m_ref["momentumFlux"], m_t["momentumFlux"]
        assert np.linalg.norm(a - b) < 1e-10 * np.linalg.norm(a), np.linalg.norm(a - b) / np.linalg.norm(a)

    # The full-band factorization cannot carry the ramp and must refuse.
    with pytest.raises(NotImplementedError, match="uniform Nxi_for_x"):
        solve(op, rhs, method="block_tridiagonal")


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("differentiable", [False, True])
def test_ramped_full_recovery_matches_original_equation_and_dense(grouped, differentiable):
    op = _ramped_pas_op()
    if grouped:
        layout = np.asarray(op.n_xi_for_x).copy()
        layout[1] = layout[0]
        op = replace(op, n_xi_for_x=jnp.asarray(layout))
    # Multiple RHSs include a manufactured active-state drive with high-L support.
    mask = op.active_dof_mask()
    manufactured = jnp.sin(jnp.arange(op.total_size, dtype=jnp.float64)) * mask
    rhs = jnp.stack([op.rhs().reshape(-1), op.apply(manufactured)], axis=1)
    reference = sla.solve(materialize_dense(op, pin_masked_dofs=True), np.asarray(rhs))
    for width in (1, "auto"):
        result = solve(op, rhs, method="auto", tier1_keep_lowest=op.n_xi,
                       subsystem_batch=width, differentiable=differentiable, tol=1e-11, emit=None)
        assert result.method == "block_tridiagonal_truncated" and result.converged
        residual = jnp.linalg.norm(jax.vmap(op.apply, in_axes=1, out_axes=1)(result.x) - rhs, axis=0)
        np.testing.assert_allclose(result.residual_norms, residual, rtol=1e-8, atol=1e-14)
        assert np.all(np.asarray(residual) <= 1e-11 * np.linalg.norm(rhs, axis=0))
        np.testing.assert_allclose(result.x, reference, rtol=1e-8, atol=1e-9)
        np.testing.assert_array_equal(np.asarray(result.x)[np.asarray(mask) == 0], 0.)


def test_ramped_full_recovery_windowed_gradient_matches_tape_and_fd():
    op = _ramped_pas_op()
    def loss(scale, window, differentiable=True):
        varied = replace(op, t_hat=op.t_hat * scale)
        result = solve(varied, varied.rhs(), tier1_keep_lowest=op.n_xi,
                       differentiable=differentiable, tier1_adjoint_window=window, emit=None)
        return jnp.sum(result.x**2)
    value, gradient = jax.jit(jax.value_and_grad(lambda t: loss(t, 2)))(1.)
    jvp = jax.jit(lambda t: jax.jvp(lambda s: loss(s, 2), (t,), (jnp.ones_like(t),)))(1.)
    np.testing.assert_allclose([value, gradient], jvp, rtol=1e-10, atol=1e-13)
    taped = jax.jit(jax.value_and_grad(lambda t: loss(t, None, False)))(1.)
    np.testing.assert_allclose([value, gradient], taped, rtol=1e-10, atol=1e-13)
    assert np.isfinite(gradient) and abs(float(gradient)) > 1e-12
    for h in (1e-3, 3e-4):
        fd = (loss(1.+h, None, False) - loss(1.-h, None, False))/(2*h)
        np.testing.assert_allclose(gradient, fd, rtol=1e-4, atol=1e-13)



@pytest.mark.parametrize("checked", [True, False])
def test_generated_full_adjoint_rejects_corrupted_pullback(monkeypatch, checked):
    solver = solve_modules
    original = solver._solve_tier1_truncated
    op = _ramped_pas_op()
    @jax.custom_vjp
    def broken(x):
        return x
    broken.defvjp(lambda x: (x, None), lambda _, g: (.5*g,))
    def corrupted(*args, **kwargs):
        result = original(*args, **kwargs)
        return replace(result, x=broken(result.x))
    monkeypatch.setattr(solver, "_solve_tier1_truncated", corrupted)
    captured = {}
    def loss(rhs):
        result = solve(op, rhs, differentiable=True, tier1_keep_lowest=op.n_xi,
                       check_adjoint=checked, record_adjoint=True, tol=1e-10, emit=None,
                       tier1_memory_budget_gb=1e-12)
        captured["result"] = result
        return jnp.sum(result.x)
    gradient = jax.jit(jax.grad(loss))
    if checked:
        assert np.isnan(gradient(op.rhs())).any()
    else:
        unchecked = gradient(op.rhs())
        unchecked.block_until_ready()
        jax.effects_barrier()
        diagnostics = captured["result"].adjoint
        assert np.linalg.norm(unchecked) > 0
        # One defect correction squares the injected inverse's half-size error.
        assert diagnostics.adjoint_records[0].relative_residual == pytest.approx(.25, rel=1e-8)
        assert diagnostics.forward_records[0].within_tolerance
        assert not diagnostics.adjoint_records[0].within_tolerance


@pytest.mark.parametrize("checked", [True, False])
def test_generated_retained_adjoint_rejects_corrupted_solve(monkeypatch, checked):
    solver = solve_modules
    build = solver._build_generated_full_solver
    def corrupted(*args):
        prepared = build(*args)
        return lambda rhs, transpose=False: jnp.zeros_like(rhs) if transpose else prepared(rhs)
    monkeypatch.setattr(solver, "_build_generated_full_solver", corrupted)
    op = _ramped_pas_op()
    captured = {}
    def loss(rhs):
        result = solve(op, rhs, differentiable=True, tier1_keep_lowest=op.n_xi,
                       check_adjoint=checked, record_adjoint=True, tol=1e-10, emit=None)
        captured["result"] = result
        return jnp.sum(result.x)
    gradient = jax.jit(jax.grad(loss))
    if checked:
        assert np.isnan(gradient(op.rhs())).any()
    else:
        value = gradient(op.rhs())
        value.block_until_ready()
        jax.effects_barrier()
        np.testing.assert_array_equal(value, 0.)
        assert not captured["result"].adjoint.adjoint_records[0].within_tolerance


@pytest.mark.parametrize("inverse_roundoff", [0., 1e-6])
def test_generated_factor_retention_respects_budget(monkeypatch, inverse_roundoff):
    solver = solve_modules
    build = solver._build_generated_full_solver
    generated = solver._solve_tier1_truncated
    def rounded_inverse(*args, **kwargs):
        result = generated(*args, **kwargs)
        return replace(result, x=result.x * (1 + inverse_roundoff))
    monkeypatch.setattr(solver, "_solve_tier1_truncated", rounded_inverse)
    calls = []
    def observed(*args):
        calls.append(True)
        return build(*args)
    monkeypatch.setattr(solver, "_build_generated_full_solver", observed)
    op = _ramped_pas_op()
    def run(budget):
        return jax.jit(lambda b: solve(
            op, b, differentiable=True, tier1_keep_lowest=op.n_xi,
            tier1_memory_budget_gb=budget, emit=None).x)(op.rhs())
    recomputed = run(1e-12)
    recomputed.block_until_ready()
    assert not calls
    retained = run(1.)
    retained.block_until_ready()
    assert calls == [True]
    assert np.linalg.norm(retained-recomputed) <= 1e-8 * np.linalg.norm(recomputed)
    for value in (retained, recomputed):
        assert np.linalg.norm(op.apply(value)-op.rhs()) <= 1e-10 * np.linalg.norm(op.rhs())


@pytest.mark.parametrize("columns", [None, 1, 2])
def test_generated_full_adjoint_padding_cannot_relax_physical_tolerance(columns):
    op = _ramped_pas_op()
    mask = op.active_dof_mask()
    rhs = op.rhs()
    if columns is not None:
        mask = jnp.broadcast_to(mask[:, None], (mask.size, columns))
        rhs = rhs[:, None] * jnp.arange(1, columns+1)[None, :]
    captured = {}
    def loss(rhs, padding_weight):
        result = solve(op, rhs, differentiable=True, tier1_keep_lowest=op.n_xi,
                       record_adjoint=True, tol=1e-10, emit=None)
        captured["result"] = result
        return jnp.vdot(mask + padding_weight*(1-mask), result.x)
    gradient = jax.jit(jax.grad(loss))
    ordinary = gradient(rhs, 0.)
    weighted = gradient(rhs, 1e12)
    weighted.block_until_ready()
    jax.effects_barrier()
    np.testing.assert_allclose(weighted, ordinary, rtol=1e-12, atol=0)
    np.testing.assert_array_equal(weighted*(1-mask), 0.)
    diagnostics = captured["result"].adjoint
    assert diagnostics.converged
    assert len(diagnostics.adjoint_records) == (columns or 1)
    for record in diagnostics.adjoint_records:
        assert record.rhs_norm == pytest.approx(float(jnp.linalg.norm(op.active_dof_mask())))


def test_gradient_through_ramped_truncated_route_matches_finite_differences() -> None:
    op0 = _ramped_pas_op()

    def loss(t_hat_scalar: jnp.ndarray) -> jnp.ndarray:
        op = replace(op0, t_hat=jnp.reshape(t_hat_scalar, (1,)))
        # Auto routes the ramp to the truncated kernel; grad flows straight
        # through the per-subsystem block-Thomas sweeps.
        result = solve(op, op.rhs(), method="auto", differentiable=True)
        return jnp.sum(result.x**2)

    t0 = float(op0.t_hat[0])
    g = float(jax.grad(loss)(jnp.asarray(t0)))
    eps = 1e-6
    fd = float((loss(jnp.asarray(t0 + eps)) - loss(jnp.asarray(t0 - eps))) / (2.0 * eps))
    assert np.isfinite(g) and np.isfinite(fd) and abs(fd) > 0.0
    np.testing.assert_allclose(g, fd, rtol=1e-6)


# ---------------------------------------------------------------------------
# Subsystem batching: concurrent per-(species, x) elimination width
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("make_op", ["uniform", "ramped", "ramped_grouped"])
def test_truncated_subsystem_batch_any_width_is_bit_identical(make_op: str) -> None:
    """Every subsystem batch width must compute identical answers.

    The width only changes how many independent (species, x) eliminations run
    concurrently (grouped by equal ``Nxi_for_x`` block count on the ramped
    path); the per-subsystem arithmetic is unchanged, so the solutions must
    agree to the bit level.  ``ramped_grouped`` repeats ``Nxi_for_x`` values
    so the equal-``n_blocks`` groups hold more than one subsystem and the
    batched group path is genuinely exercised.
    """
    if make_op == "uniform":
        op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    else:
        op = _ramped_pas_op()
        if make_op == "ramped_grouped":
            op = replace(
                op, n_xi_for_x=jnp.asarray([4, 4, 9, 16, 16], dtype=jnp.int32)
            )
    rhs = op.rhs()
    b = int(op.n_species) * int(op.n_x)
    x1 = np.asarray(
        solve(op, rhs, method="block_tridiagonal_truncated", subsystem_batch=1).x
    )
    for width in (2, b, "auto"):
        r = solve(op, rhs, method="block_tridiagonal_truncated", subsystem_batch=width)
        assert r.converged
        diff = np.max(np.abs(np.asarray(r.x) - x1))
        assert diff <= 1e-13, f"width={width}: max abs diff {diff:.3e}"


def _pas_deck(**values: str) -> KineticOperator:
    """The tiny W7-X model-field PAS deck, ramped, at odd 7 x 9 angles."""
    import re

    text = _load_text("pas_1species_PAS_noEr_tiny").replace(
        "Nxi_for_x_option = 0", "Nxi_for_x_option = 1\n  thetaDerivativeScheme = 2").replace(
        "includePhi1 = .false.", "includePhi1 = .false.\n  constraintScheme = -1")
    for key, value in dict(dict(Ntheta="7", Nzeta="9", Nxi="8", Nx="4"), **values).items():
        text = re.sub(rf"(?mi)^(\s*{key}\s*=).*$", rf"\g<1> {value}", text)
    return KineticOperator.from_namelist(parse_sfincs_input_text(text))


def _truncated_block_sizes(monkeypatch, op, rhs, **kwargs):
    """Solve on the truncated route and record the block size of every chain."""
    real, sizes = solve_modules.block_thomas_truncated_fn, set()

    def spy(block_fn, n_blocks, rhs_cols, keep, **kw):
        sizes.add(int(rhs_cols.shape[1]))
        return real(block_fn, n_blocks, rhs_cols, keep, **kw)

    monkeypatch.setattr(solve_modules, "block_thomas_truncated_fn", spy)
    solve_modules._truncated_sweeps.clear_cache()
    x = solve(op, rhs, method="block_tridiagonal_truncated", emit=None, **kwargs).x
    monkeypatch.undo()
    solve_modules._truncated_sweeps.clear_cache()
    return np.asarray(x), sizes


@pytest.mark.parametrize("make_op", [_ramped_pas_op, _pas_deck])
def test_stellarator_symmetric_decks_eliminate_half_size_chains(monkeypatch, make_op) -> None:
    """Under the angular-times-pitch reflection the drives and moments live in one
    sector, so the truncated chains are (m + 1)/2 wide and give the full answer."""
    op = make_op()
    m = op.n_theta * op.n_zeta
    rhs = op.rhs()[:, None]
    for keep in (None, op.n_xi):
        x, sizes = _truncated_block_sizes(monkeypatch, op, rhs, tier1_keep_lowest=keep)
        assert sizes == {(m + 1) // 2}
        monkeypatch.setattr(solve_modules, "_parity_sectors", lambda op, rhs: ())
        ref, sizes = _truncated_block_sizes(monkeypatch, op, rhs, tier1_keep_lowest=keep)
        assert sizes == {m}
        assert np.max(np.abs(x - ref)) <= 1e-10 * np.max(np.abs(ref))
    dense = sla.solve(materialize_dense(op, pin_masked_dofs=True), np.asarray(rhs))
    assert np.max(np.abs(x - dense)) <= 1e-10 * np.max(np.abs(dense))  # full state, last keep


def test_parity_chains_serve_any_right_hand_side_and_cotangent(monkeypatch) -> None:
    """A right-hand side or cotangent with content in both sectors takes both
    half-size chains (the bordered one too), so values and gradients stay exact."""
    op = _pas_deck()
    a = np.asarray(materialize_dense(op, pin_masked_dofs=True))
    rng = np.random.default_rng(5)
    exact = rng.normal(size=(op.total_size, 2)) * np.asarray(op.active_dof_mask())[:, None]
    rhs = jnp.asarray(a @ exact)
    assert solve_modules._parity_sectors(op, rhs) == (-1, 1)
    x, sizes = _truncated_block_sizes(monkeypatch, op, rhs, tier1_keep_lowest=op.n_xi)
    assert sizes == {(op.n_theta * op.n_zeta + 1) // 2}
    assert np.linalg.norm(x - exact) <= 1e-9 * np.linalg.norm(exact)

    g = jnp.asarray(rng.normal(size=op.total_size) * np.asarray(op.active_dof_mask()))
    def objective(b):
        return jnp.dot(g, solve(op, b, method="block_tridiagonal_truncated",
                                tier1_keep_lowest=op.n_xi, emit=None).x)
    adjoint = np.linalg.solve(a.T, np.asarray(g))
    grad = np.asarray(jax.grad(objective)(op.rhs()))
    assert np.linalg.norm(grad - adjoint) <= 1e-9 * np.linalg.norm(adjoint)
    tangent = jax.jvp(objective, (op.rhs(),), (rhs[:, 0],))[1]
    assert abs(float(tangent) - float(np.dot(adjoint, np.asarray(rhs[:, 0])))) <= 1e-9 * abs(float(tangent))


@pytest.mark.parametrize("change", [
    dict(Er="0.5", useDKESExBDrift=".true."),  # ExB anticommutes with the reflection
    dict(thetaDerivativeScheme="103"),  # an upwind stencil has no parity
])
def test_decks_breaking_the_reflection_keep_full_size_chains(monkeypatch, change) -> None:
    op = _pas_deck(**change)
    assert not solve_modules._parity_reducible(op)
    _, sizes = _truncated_block_sizes(monkeypatch, op, op.rhs()[:, None])
    assert sizes == {op.n_theta * op.n_zeta}


def test_non_stellarator_symmetric_field_and_traced_operator_are_not_reduced() -> None:
    assert not solve_modules._parity_reducible(_load_op("nonstelsym_vmec_tiny_scheme5"))
    op = _pas_deck()
    assert solve_modules._parity_reducible(op)
    seen = []
    jax.jit(lambda o: seen.append(solve_modules._parity_reducible(o)) or o.b_hat)(op)
    assert seen == [False]


def test_memory_model_bounds_the_chains_the_solve_runs(monkeypatch) -> None:
    """The model takes the sweep's own sector decision; without it (batch chunk
    sizing, a traced operator) it charges full-size chains, which is what a
    batched traced scan or a borderless right-hand side with sector +1 content
    runs. The charge bounds XLA's compiled footprint of the sweep."""
    from dkx import batch as batch_mod

    op = _pas_deck()
    full = tier1_truncated_peak_memory_bytes(op, KEEP, 1)
    footprint = batch_mod.solve_footprint_bytes(op)
    monkeypatch.setattr(solve_modules, "_parity_reducible", lambda op: False)
    assert tier1_truncated_peak_memory_bytes(op, KEEP, 1) == full
    assert batch_mod.solve_footprint_bytes(op) == footprint
    monkeypatch.undo()
    rhs = jnp.asarray(np.random.default_rng(3).normal(size=(op.total_size, 1)))
    for keep in (KEEP, op.n_xi):
        for sectors in ((-1,), (-1, 1)):
            compiled = solve_modules._truncated_sweeps.lower(
                op, rhs, keep, None, 1, False, sectors).compile().memory_analysis()
            used = compiled.temp_size_in_bytes + compiled.output_size_in_bytes + compiled.argument_size_in_bytes
            charged = tier1_truncated_peak_memory_bytes(op, keep, 1, sectors)
            assert used <= charged < tier1_truncated_peak_memory_bytes(op, keep, 1)
    unbordered = _pas_deck(constraintScheme="0")
    assert unbordered.constraint_scheme == 0 and solve_modules._parity_reducible(unbordered)
    plus = jnp.asarray(np.random.default_rng(4).normal(size=(unbordered.total_size, 1)))
    assert solve_modules._parity_sectors(unbordered, plus) == ()
    assert solve_modules._parity_sectors(unbordered, unbordered.rhs()[:, None]) == (-1,)


def test_half_size_chains_match_a_refined_reference() -> None:
    """Accuracy of the reduced solve on its own: a dense solve refined with
    two correction steps, no full-size chains involved."""
    op = _pas_deck()
    a = np.asarray(materialize_dense(op, pin_masked_dofs=True))
    rhs = np.asarray(op.rhs())[:, None]
    ref = sla.solve(a, rhs)
    for _ in range(2):
        ref = ref + sla.solve(a, rhs - a @ ref)
    assert solve_modules._parity_sectors(op, jnp.asarray(rhs)) == (-1,)
    low = lambda x: np.asarray(x)[: op.f_size].reshape(*op.f_shape, -1)[:, :, :KEEP]  # noqa: E731
    for keep in (None, op.n_xi):
        x = solve(op, jnp.asarray(rhs), method="block_tridiagonal_truncated", tier1_keep_lowest=keep, emit=None).x
        assert np.max(np.abs(low(x) - low(ref))) <= 1e-12 * np.max(np.abs(low(ref)))


def test_half_size_chains_honour_the_bounded_adjoint(monkeypatch) -> None:
    op = _pas_deck()
    g = jnp.asarray(np.random.default_rng(6).normal(size=op.total_size))
    windows = []
    real = solve_modules.block_thomas_truncated_fn

    def spy(*args, **kw):
        windows.append(kw.get("adjoint_window"))
        return real(*args, **kw)

    def grad(window):
        solve_modules._truncated_sweeps.clear_cache()
        return np.asarray(jax.grad(lambda b: jnp.dot(g, solve(
            op, b, method="block_tridiagonal_truncated", tier1_adjoint_window=window, emit=None).x))(op.rhs()))

    taped = grad(None)
    monkeypatch.setattr(solve_modules, "block_thomas_truncated_fn", spy)
    bounded = grad(op.n_xi)
    monkeypatch.undo()
    solve_modules._truncated_sweeps.clear_cache()
    assert windows and set(windows) == {op.n_xi}
    np.testing.assert_allclose(bounded, taped, rtol=1e-10, atol=1e-14 * np.max(np.abs(taped)))


def test_truncated_subsystem_width_respects_memory_budget() -> None:
    op = _ramped_pas_op()
    b = int(op.n_species) * int(op.n_x)
    # A tiny budget forces the serial minimum-memory width.
    assert tier1_truncated_subsystem_width(op, memory_budget_gb=1e-12) == 1
    # An ample budget admits the full subsystem batch.
    assert tier1_truncated_subsystem_width(op, memory_budget_gb=1024.0) == b
    # The footprint model grows with the width it models (lockstep).
    lean = tier1_truncated_peak_memory_bytes(op, subsystem_batch=1)
    wide = tier1_truncated_peak_memory_bytes(op, subsystem_batch=b)
    assert wide > lean
    # "auto" is backend-aware: serial on CPU (measured best — XLA:CPU runs
    # batched LAPACK calls serially per element), memory-budgeted elsewhere.
    if jax.default_backend() == "cpu":
        assert _resolve_subsystem_batch(op, "auto", 3) == 1
    assert _resolve_subsystem_batch(op, 4, 3) == 4
    assert _resolve_subsystem_batch(op, 10**6, 3) == b
    with pytest.raises(ValueError):
        _resolve_subsystem_batch(op, 0, 3)
    with pytest.raises(ValueError):
        _resolve_subsystem_batch(op, "wide", 3)


# ---------------------------------------------------------------------------
# Recycled Krylov on the Fokker-Planck fixture: convergence, parity, preconditioning
# ---------------------------------------------------------------------------


def test_tier2_converges_and_matches_dense_fp() -> None:
    op = _load_op("quick_2species_FPCollisions_noEr")
    ok, _ = tier1_available(op)
    assert not ok  # FP couples (species, x): structured direct must refuse
    rhs = op.rhs()
    tol = 1e-10
    result = solve(op, rhs, method="gmres", tol=tol)
    assert result.method == "gcrot"
    assert result.converged
    assert float(result.residual_norms[0]) < tol * float(jnp.linalg.norm(rhs))
    x_ref = _dense_solve(op, np.asarray(rhs)[:, None])[:, 0]
    assert _rel_err(np.asarray(result.x), x_ref) < 1e-8


def test_tier2_coarse_preconditioner_reduces_iterations() -> None:
    op = _load_op("quick_2species_FPCollisions_noEr")
    rhs = op.rhs()
    r_pc = solve(op, rhs, method="gmres", tol=1e-8)
    r_nopc = solve(
        op, rhs, method="gmres", tol=1e-8, use_preconditioner=False, max_restarts=60
    )
    assert r_pc.converged
    # The unpreconditioned Krylov stalls on this FP system (it hits its
    # iteration cap far from tolerance); the coarse-operator preconditioner
    # must converge in strictly fewer iterations than the cap it burned.
    assert not r_nopc.converged or r_pc.iterations < r_nopc.iterations
    assert r_pc.iterations < r_nopc.iterations


# ---------------------------------------------------------------------------
# Recycled Krylov on the improved Sugama fixture (collisionOperator=3): routing, parity,
# and differentiability — the momentum/energy-restoring field coupling is
# dropped from the coarse preconditioner but kept in the full operator.
# ---------------------------------------------------------------------------


def test_sugama_collisionop3_routes_tier2_matches_tier3_and_differentiates() -> None:
    op = _load_sugama_op()
    assert op.sugama is not None and op.fp is None  # collisionOperator=3 built
    assert op.constraint_scheme == 1  # {density, temperature} speed null space
    ok, _reason = tier1_available(op)
    assert not ok  # dense (species, x) collisions + constraintScheme=1: structured direct refuses

    rhs = op.rhs()
    tol = 1e-10
    # The auto policy takes the exact speed-coupled structured direct route.
    r_auto = solve(op, rhs, method="auto", tol=tol)
    assert r_auto.method == "block_tridiagonal"
    assert r_auto.converged

    # Recycled Krylov == sparse direct (host SuperLU) element-wise.
    r_direct = solve(op, rhs, method="direct")
    assert r_direct.method == "direct"
    assert _rel_err(np.asarray(r_auto.x), np.asarray(r_direct.x)) < 1e-8

    # Gradient flows through the differentiable recycled Krylov solve.  The Sugama mat is
    # exactly proportional to nu_n, so a scalar multiplier on it models a nu_n
    # scan; AD (implicit function theorem) must match a central finite
    # difference on the differentiable segment.
    base_mat = op.sugama.mat
    g = jnp.asarray(np.random.default_rng(0).standard_normal(op.total_size))

    def moment(s: float) -> jnp.ndarray:
        op_s = replace(op, sugama=replace(op.sugama, mat=s * base_mat))
        sol = solve(op_s, rhs, method="gmres", tol=1e-11, differentiable=True)
        return jnp.dot(g, sol.x)

    # auto + differentiable takes the same structured direct route.
    r_auto_diff = solve(
        replace(op, sugama=replace(op.sugama, mat=1.0 * base_mat)),
        rhs,
        method="auto",
        tol=1e-9,
        differentiable=True,
    )
    assert r_auto_diff.method == "block_tridiagonal"
    assert _rel_err(np.asarray(r_auto_diff.x), np.asarray(r_direct.x)) < 1e-8

    grad_ad = float(jax.grad(moment)(1.0))
    eps = 1e-4
    grad_fd = float((moment(1.0 + eps) - moment(1.0 - eps)) / (2 * eps))
    assert np.isfinite(grad_ad)
    assert abs(grad_ad - grad_fd) / max(1.0, abs(grad_fd)) < 1e-6


# ---------------------------------------------------------------------------
# Auto-policy selection
# ---------------------------------------------------------------------------


def test_auto_policy_selects_structured_direct_for_pas_and_fp() -> None:
    op_pas = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    r_pas = solve(op_pas, op_pas.rhs(), method="auto")
    assert r_pas.method == "block_tridiagonal"

    op_fp = _load_op("quick_2species_FPCollisions_noEr")
    r_fp = solve(op_fp, op_fp.rhs(), method="auto", tol=1e-8)
    assert r_fp.method == "block_tridiagonal"  # the speed-coupled elimination
    assert r_fp.converged
    x_ref = _dense_solve(op_fp, np.asarray(op_fp.rhs())[:, None])[:, 0]
    assert _rel_err(np.asarray(r_fp.x), x_ref) < 1e-8


def test_tier1_refuses_er_xdot_l2_coupling() -> None:
    # Er xDot couples L±2: the analytic block extraction (and hence structured direct)
    # must refuse, leaving this family to the Krylov and sparse direct routes.
    op = _load_op("er_xdot_1species_tiny")
    ok, _reason = tier1_available(op)
    assert not ok


def test_auto_policy_recovers_a_starved_tier2_solve() -> None:
    # Starve recycled Krylov (no preconditioner, tiny restart budget) on the FP
    # fixture: the auto policy must recover and still return the right answer.
    #
    # This used to assert result.method == "direct", because a cap breach fell
    # straight to the sparse direct host solve.  That fallback is a dead end at any
    # real size -- sparse direct materializes the operator column by column, so a
    # 66004-DOF deck would need 66004 matvecs -- and a user hit exactly that,
    # losing a whole radius of an Er scan to the crash.  A stalled Krylov solve
    # is a preconditioner problem, so the policy now escalates the
    # preconditioner first and only reaches sparse direct where that route can run.  What
    # matters is that a starved solve still lands on the correct answer.
    op = _load_op("quick_2species_FPCollisions_noEr")
    rhs = op.rhs()
    result = solve(
        op, rhs, method="auto", tol=1e-10, use_preconditioner=False, max_restarts=2
    )
    assert result.converged
    x_ref = _dense_solve(op, np.asarray(rhs)[:, None])[:, 0]
    assert _rel_err(np.asarray(result.x), x_ref) < 1e-8


def test_explicit_structured_request_raises_on_er_xdot() -> None:
    op = _load_op("er_xdot_1species_tiny")
    with pytest.raises(NotImplementedError):
        solve(op, op.rhs(), method="block_tridiagonal")


# ---------------------------------------------------------------------------
# Sparse direct (host SuperLU) parity
# ---------------------------------------------------------------------------


def test_tier3_direct_solve_matches_dense() -> None:
    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    rhs = op.rhs()
    result = solve(op, rhs, method="direct")
    assert result.method == "direct"
    assert result.converged
    x_ref = _dense_solve(op, np.asarray(rhs)[:, None])[:, 0]
    assert _rel_err(np.asarray(result.x), x_ref) < 1e-10


def test_superlu_keeps_the_released_solvax_024_constructor(monkeypatch) -> None:

    solve_module = solve_modules
    calls = []

    class Released024Factorization:
        def __init__(self, matrix):
            calls.append(matrix.shape)
            self.lu = sparse_linalg.splu(matrix.tocsc())

        def solve(self, rhs, *, trans="N"):
            return self.lu.solve(np.asarray(rhs), trans=trans)

    monkeypatch.setattr(solve_module, "SpluFactorization", Released024Factorization)
    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    result = solve(op, op.rhs(), method="direct")
    assert result.converged
    assert calls == [(op.total_size, op.total_size)]
    assert result.factors.backend == "superlu"


def test_mumps_budget_reserves_live_storage_and_reuses_one_factorization(monkeypatch) -> None:

    import dkx.batch as batch_module

    solve_module = solve_modules
    calls = []

    class FakeMumpsFactorization:
        def __init__(self, matrix, *, backend, memory_limit_bytes,
                     memory_safety_factor):
            calls.append((backend, memory_limit_bytes, memory_safety_factor))
            self.lu = sparse_linalg.splu(matrix.tocsc())
            self.symbolic_memory_bytes = memory_limit_bytes // 2
            self.effective_memory_bytes = memory_limit_bytes // 3
            self.closed = False

        def solve(self, rhs, *, trans="N"):
            return self.lu.solve(np.asarray(rhs), trans=trans)

        def close(self):
            self.closed = True

    monkeypatch.setattr(solve_module, "SpluFactorization", FakeMumpsFactorization)
    monkeypatch.setattr(solve_module, "_available_memory_bytes", lambda: 8.0 * 2**30)
    monkeypatch.setattr(
        solve_module, "_process_rss_bytes", lambda: (128 * 2**20, "current RSS")
    )
    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    rhs = op.rhs()
    result = solve(
        op, rhs, method="direct", direct_backend="mumps",
        direct_memory_budget_gb=1.0,
    )
    reused = solve(op, 2.0 * rhs, method="auto", factors=result.factors)
    wide_reused = solve(
        op,
        jnp.stack([rhs, 2.0 * rhs, 3.0 * rhs], axis=1),
        method="auto",
        factors=result.factors,
    )
    transposed = solve(
        op, rhs, method="auto", factors=result.factors, transpose=True
    )

    assert result.converged and reused.converged and wide_reused.converged
    assert transposed.converged
    assert len(calls) == 1
    backend, workspace, safety = calls[0]
    assert backend == "mumps" and safety == 1.2
    assert 1_000_000 <= workspace < 2**30
    assert result.factors.memory_budget_bytes == 2**30
    assert result.factors.workspace_limit_bytes == workspace
    assert result.factors.symbolic_memory_bytes == workspace // 2
    assert result.factors.effective_memory_bytes == workspace // 3
    state = np.asarray(result.x)
    measured = np.linalg.norm(np.asarray(op.apply(state)) - np.asarray(rhs))
    assert measured == pytest.approx(float(result.residual_norms[0]), rel=1e-8, abs=1e-14)

    # The workspace is the process envelope after concrete reservations, not
    # the full process budget handed to MUMPS.
    assert workspace <= 2**30 - batch_module._RUNTIME_OVERHEAD_BYTES
    result.factors.close()
    assert result.factors.lu.closed


def test_mumps_out_of_core_is_passed_through_and_needs_a_solvax_that_has_it(monkeypatch) -> None:
    solve_module = solve_modules
    seen = []

    class WithOutOfCore:
        def __init__(self, matrix, *, backend, memory_limit_bytes, memory_safety_factor,
                     out_of_core=False):
            seen.append(out_of_core)
            self.lu = sparse_linalg.splu(matrix.tocsc())
            self.symbolic_memory_bytes = self.effective_memory_bytes = 0

        def solve(self, rhs, *, trans="N"):
            return self.lu.solve(np.asarray(rhs), trans=trans)

    class WithoutOutOfCore(WithOutOfCore):
        def __init__(self, matrix, *, backend, memory_limit_bytes, memory_safety_factor):
            super().__init__(matrix, backend=backend, memory_limit_bytes=memory_limit_bytes,
                             memory_safety_factor=memory_safety_factor)

    monkeypatch.setattr(solve_module, "_available_memory_bytes", lambda: 8.0 * 2**30)
    monkeypatch.setattr(solve_module, "_process_rss_bytes", lambda: (128 * 2**20, "RSS"))
    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    kwargs = dict(method="direct", direct_backend="mumps", direct_memory_budget_gb=1.0)
    monkeypatch.setattr(solve_module, "SpluFactorization", WithOutOfCore)
    assert solve(op, op.rhs(), direct_out_of_core=True, **kwargs).converged
    assert solve(op, op.rhs(), **kwargs).converged
    assert seen == [True, False]
    monkeypatch.setattr(solve_module, "SpluFactorization", WithoutOutOfCore)
    with pytest.raises(ImportError, match="out_of_core"):
        solve(op, op.rhs(), direct_out_of_core=True, **kwargs)


def test_stale_mumps_factors_refresh_once_with_the_same_backend_and_budget(monkeypatch) -> None:

    solve_module = solve_modules
    builds = []

    class ZeroFactorization:
        def solve(self, rhs, *, trans="N"):
            return np.zeros_like(rhs)

    stale = solve_module.DirectFactors(
        lu=ZeroFactorization(), row_scale=np.ones(1), column_scale=np.ones(1),
        total_size=1, products=0, nnz=1, backend="mumps",
        memory_budget_bytes=2**30, workspace_limit_bytes=2**29,
    )

    op = SimpleNamespace(
        total_size=1, active_dof_mask=lambda: None,
        apply=lambda value: 2.0 * value,
    )

    def build_wrong_factors(op, **kwargs):
        builds.append((kwargs["direct_backend"], kwargs["memory_budget_bytes"]))
        return solve_module.DirectFactors(
            lu=ZeroFactorization(),
            row_scale=np.ones(1), column_scale=np.ones(1), total_size=1,
            products=0, nnz=1, backend=kwargs["direct_backend"],
            memory_budget_bytes=kwargs["memory_budget_bytes"],
        )

    monkeypatch.setattr(solve_module, "_factor_direct", build_wrong_factors)
    monkeypatch.setattr(
        solve_module, "_process_rss_bytes", lambda: (128 * 2**20, "current RSS")
    )
    monkeypatch.setattr(solve_module, "_available_memory_bytes", lambda: 8 * 2**30)
    result = solve_module._solve_tier3(
        op, jnp.ones((1, 1)), tol=1e-12, atol=0.0, max_dense_size=8,
        factors=stale, emit=None,
    )
    assert builds == [("mumps", 2**30)]
    assert not result.converged
    assert float(result.residual_norms[0]) == pytest.approx(1.0)


def test_mumps_large_live_rss_refuses_without_superlu_fallthrough(monkeypatch) -> None:

    solve_module = solve_modules
    constructor_calls = []

    class AdapterFactorization:
        def __init__(self, matrix, *, backend, memory_limit_bytes,
                     memory_safety_factor):
            constructor_calls.append(backend)

    monkeypatch.setattr(solve_module, "SpluFactorization", AdapterFactorization)
    monkeypatch.setattr(solve_module, "_available_memory_bytes", lambda: 4.0 * 2**30)
    monkeypatch.setattr(
        solve_module, "_process_rss_bytes", lambda: (900 * 2**20, "current RSS")
    )
    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    with pytest.raises(MemoryError, match="minus current RSS"):
        solve(
            op, op.rhs(), method="direct", direct_backend="mumps",
            direct_memory_budget_gb=1.0,
        )
    assert constructor_calls == []
    monkeypatch.setattr(
        solve_module, "_process_rss_bytes",
        lambda: (128 * 2**20, "peak RSS fallback"),
    )
    monkeypatch.setattr(solve_module, "_available_memory_bytes", lambda: None)
    with pytest.raises(RuntimeError, match="current host available memory"):
        solve(
            op, op.rhs(), method="direct", direct_backend="mumps",
            direct_memory_budget_gb=1.0,
        )
    assert constructor_calls == []


def test_mumps_capability_and_budget_fail_before_assembly(monkeypatch) -> None:

    solve_module = solve_modules

    class Released024Factorization:
        def __init__(self, matrix):
            raise AssertionError("must not construct")

    def forbidden(*args, **kwargs):
        raise AssertionError("assembly must not start")

    monkeypatch.setattr(solve_module, "SpluFactorization", Released024Factorization)
    monkeypatch.setattr(solve_module, "materialize_csr", forbidden)
    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    with pytest.raises(ValueError, match="requires a memory budget"):
        solve(op, op.rhs(), method="direct", direct_backend="mumps")
    with pytest.raises(ImportError, match="released SOLVAX 0.24"):
        solve(
            op, op.rhs(), method="direct", direct_backend="mumps",
            direct_memory_budget_gb=1.0,
        )


@pytest.mark.parametrize(
    ("backend", "budget", "falls_back", "message"),
    [
        ("mumps", 2.0, True, None),
        (None, None, False, "default SuperLU host fallback is protected"),
        ("mumps", None, False, "MUMPS requires a positive direct_memory_budget_gb"),
    ],
)
def test_large_auto_fallback_requires_explicit_budgeted_mumps(
    monkeypatch, backend, budget, falls_back, message
) -> None:

    solve_module = solve_modules
    rhs = jnp.ones((2, 1))
    stalled = SolveResult(
        x=jnp.zeros_like(rhs), method="gcrot", iterations=1,
        residual_norms=jnp.asarray([1.0]), converged=False,
        recycle=None, timings={},
    )
    op = SimpleNamespace(total_size=9000, fp=None, sugama=None)
    monkeypatch.setattr(solve_module, "_solve_tier2", lambda *args, **kwargs: stalled)
    # A host with no memory to spare: the SuperLU estimate does not fit.
    monkeypatch.setattr(solve_module, "_available_memory_bytes", lambda: 1.0e6)
    direct_calls = []

    def direct(*args, **kwargs):
        direct_calls.append(kwargs)
        return "direct-result"

    monkeypatch.setattr(solve_module, "_solve_tier3", direct)
    kwargs = dict(
        stalled=stalled, tol=1e-10, atol=0.0, x0=None, recycle=None,
        preconditioner="coarse", drop_l_coupling_in_precond=False,
        restart=2, recycle_dim=1, max_restarts=1, check_adjoint=True,
        adjoint_residual_factor=1.0, max_dense_size=8192,
        direct_backend=backend, direct_memory_budget_gb=budget,
    )
    if falls_back:
        assert solve_module._escalate_after_tier2_stall(op, rhs, **kwargs) == "direct-result"
        assert direct_calls[0]["direct_backend"] == "mumps"
        assert direct_calls[0]["direct_memory_budget_gb"] == 2.0
    else:
        with pytest.raises(RuntimeError, match=message):
            solve_module._escalate_after_tier2_stall(op, rhs, **kwargs)
        assert direct_calls == []


def test_large_auto_fallback_runs_superlu_when_its_estimate_fits(monkeypatch) -> None:
    solve_module = solve_modules
    rhs = jnp.ones((2, 1))
    stalled = SolveResult(
        x=jnp.zeros_like(rhs), method="gcrot", iterations=1,
        residual_norms=jnp.asarray([1.0]), converged=False,
        recycle=None, timings={},
    )
    op = SimpleNamespace(total_size=9000, fp=None, sugama=None)
    monkeypatch.setattr(solve_module, "_solve_tier2", lambda *args, **kwargs: stalled)
    monkeypatch.setattr(solve_module, "_available_memory_bytes", lambda: 1.0e12)
    monkeypatch.setattr(solve_module, "_solve_tier3", lambda *args, **kwargs: "direct-result")
    result = solve_module._escalate_after_tier2_stall(
        op, rhs, stalled=stalled, tol=1e-10, atol=0.0, x0=None, recycle=None,
        preconditioner="coarse", drop_l_coupling_in_precond=False,
        restart=2, recycle_dim=1, max_restarts=1, check_adjoint=True,
        adjoint_residual_factor=1.0, max_dense_size=8192,
    )
    assert result == "direct-result"


@pytest.mark.parametrize("budget", [0.0, -1.0, np.nan, np.inf])
def test_invalid_mumps_budget_is_rejected_before_auto_escalation(
    monkeypatch, budget
) -> None:

    solve_module = solve_modules
    monkeypatch.setattr(
        solve_module,
        "_escalate_after_tier2_stall",
        lambda *args, **kwargs: pytest.fail("invalid budget reached escalation"),
    )
    op = _load_op("quick_2species_FPCollisions_noEr")
    with pytest.raises(ValueError, match="finite and positive"):
        solve(
            op,
            op.rhs(),
            method="auto",
            direct_backend="mumps",
            direct_memory_budget_gb=budget,
        )


def test_mumps_reuse_admission_accounts_for_rhs_width_and_float64_conversion(
    monkeypatch,
) -> None:

    import dkx.batch as batch_module

    solve_module = solve_modules
    live_rss = 128 * 2**20
    rhs = np.empty((11, 5), dtype=np.float32)
    rhs_work_nbytes = rhs.size * np.dtype(np.float64).itemsize
    transient = (
        solve_module._MUMPS_TRANSIENT_RHS_COPIES * rhs_work_nbytes
        + batch_module._RUNTIME_OVERHEAD_BYTES
    )
    monkeypatch.setattr(
        solve_module, "_process_rss_bytes", lambda: (live_rss, "current RSS")
    )
    monkeypatch.setattr(solve_module, "_available_memory_bytes", lambda: transient)

    # Equality is admitted; either process or host headroom one byte below the
    # conservative estimate is refused before a native solve starts.
    solve_module._admit_mumps_reuse(
        rhs_nbytes=rhs_work_nbytes,
        memory_budget_bytes=live_rss + transient,
    )
    with pytest.raises(MemoryError, match="transient RHS/runtime reserve"):
        solve_module._admit_mumps_reuse(
            rhs_nbytes=rhs_work_nbytes,
            memory_budget_bytes=live_rss + transient - 1,
        )
    monkeypatch.setattr(solve_module, "_available_memory_bytes", lambda: transient - 1)
    with pytest.raises(MemoryError, match="current host availability"):
        solve_module._admit_mumps_reuse(
            rhs_nbytes=rhs_work_nbytes,
            memory_budget_bytes=live_rss + transient,
        )


# ---------------------------------------------------------------------------
# Recycling / warm start across an Er continuation
# ---------------------------------------------------------------------------


def _op_with_er(base_text: str, er: float) -> KineticOperator:
    assert "Er = 0" in base_text
    text = base_text.replace("Er = 0", f"Er = {er:.6f}")
    return KineticOperator.from_namelist(parse_sfincs_input_text(text))


def test_recycling_cuts_iterations_on_er_continuation() -> None:
    base = _load_text("quick_2species_FPCollisions_noEr")
    op1 = _op_with_er(base, 0.005)
    op2 = _op_with_er(base, 0.010)
    tol = 1e-9

    r1 = solve(op1, op1.rhs(), method="gmres", tol=tol)
    assert r1.converged

    cold = solve(op2, op2.rhs(), method="gmres", tol=tol)
    warm = solve(op2, op2.rhs(), method="gmres", tol=tol, x0=r1.x, recycle=r1.recycle)
    assert cold.converged and warm.converged
    assert warm.iterations < cold.iterations


# ---------------------------------------------------------------------------
# Differentiability: jax.grad through the structured direct solve vs finite differences
# ---------------------------------------------------------------------------


def test_gradient_through_tier1_solve_matches_finite_differences() -> None:
    op0 = _load_op("pas_1species_PAS_noEr_tiny_scheme1")

    def loss(t_hat_scalar: jnp.ndarray) -> jnp.ndarray:
        # Thread the scalar through the operator pytree (streaming/mirror
        # coefficients and the RHS drive depend on THat); the PAS collision
        # matrices stay frozen, so finite differences see the same function.
        op = replace(op0, t_hat=jnp.reshape(t_hat_scalar, (1,)))
        result = solve(op, op.rhs(), method="block_tridiagonal", differentiable=True)
        return jnp.sum(result.x**2)

    t0 = float(op0.t_hat[0])
    g = float(jax.grad(loss)(jnp.asarray(t0)))
    eps = 1e-6
    fd = float((loss(jnp.asarray(t0 + eps)) - loss(jnp.asarray(t0 - eps))) / (2.0 * eps))
    assert np.isfinite(g) and np.isfinite(fd) and abs(fd) > 0.0
    np.testing.assert_allclose(g, fd, rtol=1e-6)


# ---------------------------------------------------------------------------
# FP + constraintScheme=1 with Nxi_for_x truncation: the rectangular state
# layout embeds the packed Fortran system with exact zero rows on the
# truncated (x, L) DOFs, so the raw embedding is structurally singular and
# the naive adjoint (transposed) solve is inconsistent -> silently wrong
# gradients.  solve() must pin those DOFs (identity rows/columns) and the
# implicit-function-theorem gradient must then match finite differences.
# ---------------------------------------------------------------------------

FP_CS1_TRUNCATED_TEXT = """
&general
/
&geometryParameters
  geometryScheme = 1
/
&speciesParameters
  Zs = 1 6
  mHats = 1 6
  nHats = 0.6d+0 0.009d+0
  THats = 0.5d+0 0.8d+0
  dNHatdrHats = -0.587199 -0.00195733
  dTHatdrHats = -0.587199 -0.391466
/
&physicsParameters
  Delta = 4.5694d-3
  alpha = 1.0d+0
  nu_n = 8.4774d-3
  Er = 0
  collisionOperator = 0
  includePhi1 = .false.
/
&resolutionParameters
  Ntheta = 7
  Nzeta = 5
  Nxi = 6
  Nx = 4
/
"""


def _fp_cs1_truncated_op() -> KineticOperator:
    op = KineticOperator.from_namelist(parse_sfincs_input_text(FP_CS1_TRUNCATED_TEXT))
    # The whole point of this fixture: the default Nxi_for_x truncates L at
    # low x (constraintScheme=1 Fokker-Planck), so the rectangular embedding
    # is structurally singular.
    assert op.constraint_scheme == 1 and op.fp is not None
    assert int(np.min(np.asarray(op.n_xi_for_x))) < op.n_xi
    return op


def test_fp_cs1_truncated_embedding_is_singular_and_pinning_fixes_it() -> None:
    op = _fp_cs1_truncated_op()
    mask = np.asarray(op.active_dof_mask())
    assert mask is not None and mask.min() == 0.0

    raw = materialize_dense(op)
    # Truncated DOFs are exact zero rows of the raw embedding (Fortran v3
    # never carries them: packed indexing in indices.F90).
    assert np.max(np.abs(raw[mask == 0.0, :])) == 0.0

    pinned = materialize_dense(op, pin_masked_dofs=True)
    # Pinned rows/columns are exactly the identity...
    n = op.total_size
    eye = np.eye(n)
    assert np.array_equal(pinned[mask == 0.0, :], eye[mask == 0.0, :])
    assert np.array_equal(pinned[:, mask == 0.0], eye[:, mask == 0.0])
    # ...and the active block is untouched and nonsingular.
    act = mask == 1.0
    assert np.array_equal(pinned[np.ix_(act, act)], raw[np.ix_(act, act)])
    s = np.linalg.svd(pinned, compute_uv=False)
    assert s[-1] > 1e-8

    # The recycled Krylov solve on the physical RHS matches the pinned dense solve.
    rhs = op.rhs()
    assert float(np.max(np.abs(np.asarray(rhs)[mask == 0.0]))) == 0.0
    result = solve(op, rhs, method="gmres", tol=1e-10)
    assert result.converged
    x_ref = sla.solve(pinned, np.asarray(rhs))
    assert _rel_err(np.asarray(result.x), x_ref) < 1e-8


def test_fp_cs1_gradients_match_fd() -> None:
    """jax.grad through the differentiable recycled Krylov solve vs central FD.

    Before the truncated-DOF pinning this returned catastrophically wrong
    gradients (the adjoint system was inconsistent) while the forward solve
    converged fine — the historical silent-wrong-gradient failure.
    """
    op0 = _fp_cs1_truncated_op()

    def loss(scale: jnp.ndarray, differentiable: bool = True) -> jnp.ndarray:
        # Thread the scalar through the operator pytree (streaming/mirror and
        # the RHS drive depend on THat); the Fokker-Planck matrices stay
        # frozen, so finite differences see the same function.
        op = replace(op0, t_hat=op0.t_hat * scale)
        result = solve(
            op, op.rhs(), method="gmres", tol=1e-10, differentiable=differentiable
        )
        return jnp.sum(result.x**2)

    g = float(jax.grad(loss)(jnp.asarray(1.0)))
    eps = 1e-4
    fd = float(
        (loss(jnp.asarray(1.0 + eps), differentiable=False)
         - loss(jnp.asarray(1.0 - eps), differentiable=False)) / (2.0 * eps)
    )
    assert np.isfinite(g) and np.isfinite(fd) and abs(fd) > 0.0
    np.testing.assert_allclose(g, fd, rtol=1e-4)


def test_differentiable_solve_aborts_loudly_on_genuinely_singular_operator() -> None:
    """check_adjoint (default on) must abort instead of silently corrupting grads.

    Dropping the constraint scheme leaves the Fokker-Planck f-block with its
    physical (Maxwellian) null space, which pinning cannot fix; the stalled
    forward/adjoint GCROT solve must raise.
    """
    op0 = _fp_cs1_truncated_op()
    op_singular = replace(op0, constraint_scheme=0)
    # A generic linear functional of the solution: its cotangent is not in
    # range(A^T) of the singular operator, so the adjoint solve must stall.
    w = jnp.asarray(
        np.random.default_rng(7).standard_normal(op_singular.total_size)
    )

    def loss(scale: jnp.ndarray) -> jnp.ndarray:
        op = replace(op_singular, t_hat=op_singular.t_hat * scale)
        result = solve(
            op, op.rhs(), method="gmres", tol=1e-10, differentiable=True,
            max_restarts=10,
        )
        return jnp.dot(w, result.x)

    assert not np.isfinite(jax.grad(loss)(jnp.asarray(1.0)))


# ---------------------------------------------------------------------------
# The adjoint-residual guard.  The implicit-function-theorem VJP runs one
# *transposed* solve, and that solve is the only place in dkx where a wrong
# answer leaves no trace: the forward solution and every field of SolveResult
# stay right while jax.grad hands back garbage.  The contract is
#
#   (a) the true residual ||A^T y - g|| is recomputed from the operator (not
#       read off the Krylov method) and recorded on SolveResult.adjoint;
#   (b) a solve that misses the requested tolerance raises by default;
#   (c) backward-error estimates remain diagnostic, including when an
#       independently checked observable happens to be accurate.
# ---------------------------------------------------------------------------

# Two species with full Fokker-Planck collisions, constraintScheme=1, a finite
# Er with both the xDot and xiDot terms, and *uniform* Nxi_for_x — the shape of
# the flagship-optimization deck, at referee size.  Nothing here is truncated,
# so the active-DOF pinning is a no-op and the operator's conditioning is the
# only thing under test.
FP_CS1_ER_UNIFORM_TEXT = """
&general
  RHSMode = 1
/
&geometryParameters
  geometryScheme = 1
  helicity_n = 2
  psiAHat = 8.5714
  aHat = 1.70442623
/
&speciesParameters
  Zs = 1.0d+0 -1.0d+0
  mHats = 1.0d+0 5.446170214d-4
  nHats = 1.7 1.7
  THats = 5.0 5.0
  dNHatdrHats = -0.09 -0.09
  dTHatdrHats = -5.0 -5.0
/
&physicsParameters
  Delta = 4.5694d-3
  alpha = 1.0d+0
  nu_n = 0.00831565
  Er = 1.0
  collisionOperator = 0
  includeXDotTerm = .true.
  includeElectricFieldTermInXiDot = .true.
/
&resolutionParameters
  Ntheta = 5
  Nzeta = 5
  Nxi = 8
  NL = 4
  Nx = 4
/
&otherNumericalParameters
  xGridScheme = 5
  Nxi_for_x_option = 0
/
"""


def _tier2_grad_vs_fd(
    op0: KineticOperator, *, tol: float = 1e-10, fd_tol: float = 1e-12, seed: int = 11,
    **solve_kw,
) -> tuple[float, float, SolveResult]:
    """``jax.grad`` through the differentiable recycled Krylov solve vs central FD.

    The scalar is threaded through ``THat`` (streaming/mirror and the RHS drive
    depend on it; the collision matrices stay frozen, so finite differences see
    the same function).  The cotangent is a fixed pseudo-random vector — a
    generic linear functional, the hardest case for the adjoint solve and the
    one a composed objective actually produces.

    The gradient is taken at ``tol``; the two finite-difference solves use the
    tighter ``fd_tol``.  A central difference with step ``1e-5`` divides each
    solve's error by ``2e-5``, so at ``tol = 1e-10`` the reference alone is
    uncertain at the ``1e-5`` level these tests assert (measured 9e-6 locally
    and 2.1e-5 in CI on ``fp_1species_FPCollisions_noEr_tiny_cs4``); at
    ``1e-12`` it is 9e-10.
    """
    mask = op0.active_dof_mask()
    w = jnp.asarray(np.random.default_rng(seed).standard_normal(op0.total_size))
    if mask is not None:
        w = w * mask  # truncated DOFs carry no physics; keep the cotangent on the rest
    captured: dict[str, SolveResult] = {}

    def loss(scale: jnp.ndarray, differentiable: bool = True) -> jnp.ndarray:
        op = replace(op0, t_hat=op0.t_hat * scale)
        result = solve(
            op, op.rhs(), method="gmres", tol=tol if differentiable else fd_tol,
            differentiable=differentiable, record_adjoint=True, **solve_kw,
        )
        if differentiable:
            captured["result"] = result
        return jnp.dot(w, result.x)

    g = float(jax.grad(loss)(jnp.asarray(1.0)))
    eps = 1e-5
    fd = float(
        (loss(jnp.asarray(1.0 + eps), differentiable=False)
         - loss(jnp.asarray(1.0 - eps), differentiable=False)) / (2.0 * eps)
    )
    return g, fd, captured["result"]


def test_adjoint_residual_is_recorded_on_the_solve_result() -> None:
    """SolveResult.adjoint must carry the *true* transposed-solve residual.

    Empty when the result is handed back (the adjoint has not run yet), filled
    once the backward pass executes.  The recorded residual is recomputed from
    the operator, so it is the number a caller can act on.
    """
    op0 = KineticOperator.from_namelist(
        parse_sfincs_input_text(FP_CS1_ER_UNIFORM_TEXT)
    )
    g, fd, result = _tier2_grad_vs_fd(op0, check_adjoint=False)
    np.testing.assert_allclose(g, fd, rtol=1e-6)

    diag = result.adjoint
    assert diag is not None and not diag.checked
    assert diag.tol == 1e-10
    adj = diag.adjoint_records
    assert len(adj) == 1 and len(diag.forward_records) == 1
    rec = adj[0]
    assert rec.label.startswith("adjoint")
    assert not rec.within_tolerance and not diag.converged
    # FD agreement does not override an unmet original-equation tolerance.
    assert rec.residual_norm > rec.target
    assert rec.limit == rec.target
    assert rec.floor > rec.limit
    assert diag.worst_relative_residual == rec.relative_residual
    assert 0.0 < rec.relative_residual < 1e-6

    diag.reset()
    assert diag.records == [] and diag.worst_relative_residual == 0.0


# ||A|| = 1, ||x|| = 1e6, tol = 1e-10: rounding scale 7.1e-9, cap 32 tol ||b|| = 3.2e-9.
@pytest.mark.parametrize("residual,rhs,factor,accepted", [
    (1e-9, 1., 1., False),  # Below the diagnostic scale, above requested tol.
    (1e-9, 1., 20., True),  # Explicit expert relaxation still works.
    (1e-200, 0., 1., False),  # A nonzero defect whose squared norm underflows.
    (1e-200, 1., 0., False),  # A zero multiplier also requires an exact defect.
    (0., 0., 1., True),
    (0., np.inf, 1., False),
])
def test_adjoint_guard_does_not_promote_backward_error_to_acceptance(residual, rhs, factor, accepted):
    from dkx.solve_common import _admit

    ok, _ = _admit(jnp.array([1e6]), jnp.array([residual]), jnp.array([rhs]), (1e-10, 0., factor))
    assert bool(ok) == accepted


@pytest.mark.parametrize("correction,exact", [
    ("solve", True),  # Refined away: the defect equation is solved exactly.
    ("none", False),  # No correction: the residual rule, which this defect misses.
    ("unconverged", False),  # A correction that reports no convergence.
    ("zero", False),  # A correction that leaves the defect as it was.
    ("half", False),  # Converges, but too slowly to reach the bound in the sweeps allowed.
])
def test_jitted_adjoint_refines_a_defect_below_the_backward_error_scale(correction, exact):
    """A defect below the rounding floor is corrected, never admitted as it is."""
    from dkx.solve_common import _guarded_solve, _implicit_solve

    diagonal = jnp.array([1., 1e-12])
    def apply(x):
        return diagonal*x
    corrections = {
        "solve": lambda r: (r/diagonal, jnp.bool_(True)),
        "none": None,
        "unconverged": lambda r: (r/diagonal, jnp.bool_(False)),
        "zero": lambda r: (jnp.zeros_like(r), jnp.bool_(True)),
        "half": lambda r: (.5*r/diagonal, jnp.bool_(True)),
    }
    def adjoint(rhs):
        inaccurate = rhs/diagonal + jnp.array([0., 1e5])  # relative error 1e-7, residual 1e-7
        return _guarded_solve("adjoint (transposed)", 0, apply, rhs, inaccurate,
                              tol=1e-10, atol=0., factor=1., check=True,
                              diagnostics=None, correct=corrections[correction])
    def loss(rhs):
        x = _implicit_solve(apply, apply, rhs, lambda b: b/diagonal, adjoint)
        return jnp.dot(jnp.array([1., 1e-6]), x)
    gradient = jax.jit(jax.grad(loss))(jnp.ones(2))
    if exact:
        np.testing.assert_array_equal(gradient, [1., 1e6])
    else:
        assert np.isnan(gradient).all()


def test_singular_tier2_adjoint_returns_nan_instead_of_a_wrong_gradient() -> None:
    """A deck whose transposed solve diverges must not hand back a number.

    ``er_xidot_1species_tiny`` pairs the Er xiDot term with the per-speed
    ``constraintScheme=2`` border, which does not span the resulting null space
    (smallest singular value ~4e-19 against ``||A|| ~ 15``).  The *forward*
    solve converges to 1e-15 — the drive stays in the range of ``A`` — while
    the transposed solve against a generic cotangent diverges by 50 orders of
    magnitude.  Nothing in SolveResult would show it.
    """
    op0 = _load_op("er_xidot_1species_tiny")
    g, _, _ = _tier2_grad_vs_fd(op0, max_restarts=20)
    assert np.isnan(g)


def test_check_adjoint_false_is_the_documented_unchecked_opt_out() -> None:
    """Opting out must not raise — and must still record the residual."""
    op0 = _load_op("er_xidot_1species_tiny")
    g, fd, result = _tier2_grad_vs_fd(op0, max_restarts=20, check_adjoint=False)
    diag = result.adjoint
    assert diag is not None and not diag.checked
    rec = diag.adjoint_records[0]
    assert not rec.within_tolerance and not diag.converged
    # The unchecked path is unchecked: the caller gets the wrong gradient it
    # asked for, plus the residual that proves it wrong (the adjoint achieved
    # essentially nothing over the trivial y = 0, whose residual is ||g||).
    assert rec.relative_residual > 0.1
    assert rec.residual_norm > 1e3 * rec.limit
    # The unchecked gradient is not trustworthy here; the recorded residual
    # above is the evidence.  Its numerical value is not pinned: a stagnated
    # adjoint can land anywhere, including near the finite-difference value by
    # coincidence on a given backend, so asserting a specific error would be
    # asserting an accident.


@pytest.mark.parametrize(
    "deck",
    [
        "multispecies_quick_2species_FPCollisions_noEr",  # FP, constraintScheme=1
        "fp_1species_FPCollisions_noEr_tiny_cs3",  # FP, constraintScheme=3
        "fp_1species_FPCollisions_noEr_tiny_cs4",  # FP, constraintScheme=4
    ],
)
def test_healthy_tier2_gradients_are_exact_and_do_not_raise(deck: str) -> None:
    """No false positives: a guard that fires on good decks is worse than the bug.

    Each of these routes through the same differentiable recycled Krylov adjoint the
    guard watches, and each must come back matching finite differences with
    every recorded residual inside tolerance.
    """
    op0 = _load_op(deck)
    g, fd, result = _tier2_grad_vs_fd(op0)
    assert np.isfinite(g) and abs(fd) > 0.0
    np.testing.assert_allclose(g, fd, rtol=1e-5)
    diag = result.adjoint
    assert diag is not None and diag.converged
    assert all(r.within_tolerance for r in diag.records)


def test_flagship_shaped_fp_cs1_adjoint_is_admitted_by_its_error() -> None:
    """A near-singular adjoint at its rounding floor is admitted when it is right.

    Condition number 6e10: the transposed residual stays near 1e-8 ||g|| at any
    tolerance, above ``1e-10 ||g||``, yet the adjoint is exact to rounding, and
    the forward-error estimate admits it.
    """
    op0 = KineticOperator.from_namelist(
        parse_sfincs_input_text(FP_CS1_ER_UNIFORM_TEXT)
    )
    assert op0.constraint_scheme == 1 and op0.fp is not None
    assert op0.active_dof_mask() is None
    g, fd, result = _tier2_grad_vs_fd(op0)
    np.testing.assert_allclose(g, fd, rtol=1e-6)
    rec = result.adjoint.adjoint_records[0]
    assert rec.within_tolerance and rec.residual_norm > rec.limit
    assert rec.error_estimate <= 1e-10


def _flux_cotangent(op: KineticOperator, moment: str, species: int) -> np.ndarray:
    """d(moment of species)/dx: the cotangent a flux objective hands the adjoint."""
    from dkx.moments import (
        FluxSurface,
        SpeciesParams,
        StateLayout,
        VelocityGrid,
        vm_flux_moments_batch,
    )

    layout = StateLayout(
        n_species=op.n_species, n_x=op.n_x, n_xi=op.n_xi, n_theta=op.n_theta,
        n_zeta=op.n_zeta, include_phi1=False, constraint_scheme=op.constraint_scheme,
    )  # fmt: skip
    vgrid = VelocityGrid(x=op.x, x_weights=op.x_weights, n_xi_for_x=op.n_xi_for_x)
    surface, species_params = FluxSurface.from_operator(op), SpeciesParams.from_operator(op)
    def value(x):
        m = vm_flux_moments_batch(layout, vgrid, surface, species_params, x[None],
                                  delta=op.delta, alpha=op.alpha)
        return getattr(m, moment)[0, species]
    return np.asarray(jax.grad(value)(jnp.zeros(op.total_size)))


@pytest.mark.parametrize("moment", ["particle_flux_vm_psi_hat", "heat_flux_vm_psi_hat"])
def test_electron_flux_gradient_is_right_at_the_default_tolerance(moment) -> None:
    """An adjoint inside the requested residual can still be wrong; this one must not be.

    On the condition-6e10 deck the electron flux cotangents have small adjoints
    (||y|| ~ 0.05) whose GCROT solves meet ``1e-10 ||g||`` with a forward error
    of 8e-6, giving THat gradients wrong by about 1e-4. The reference is
    independent of the solvers under test: dense LAPACK solves with two
    refinement sweeps, and the operator's own forward-mode derivative at the
    dense state. Measured against exactly-rounded refinement on this deck the
    LAPACK adjoint is good to 1e-11, so ``1e-8`` leaves margin while sitting
    four decades below that error.
    """
    op0 = KineticOperator.from_namelist(parse_sfincs_input_text(FP_CS1_ER_UNIFORM_TEXT))
    w = _flux_cotangent(op0, moment, 1)
    def scaled(s):
        return replace(op0, t_hat=op0.t_hat * s)
    def loss(s):
        op = scaled(s)
        return jnp.dot(w, solve(op, op.rhs(), method="gmres", differentiable=True, emit=None).x)
    g = float(jax.grad(loss)(jnp.asarray(1.0)))

    a = np.asarray(jax.vmap(op0.apply, in_axes=1, out_axes=1)(jnp.eye(op0.total_size)))
    lu = sla.lu_factor(a)
    def refined(b, trans):
        x = sla.lu_solve(lu, b, trans=trans)
        for _ in range(2):
            x = x + sla.lu_solve(lu, b - (a.T if trans else a) @ x, trans=trans)
        return x
    x, lam = refined(np.asarray(op0.rhs()), 0), refined(w, 1)
    def defect(s):
        op = scaled(s)
        return op.apply(jnp.asarray(x)) - op.rhs()
    jp = np.asarray(jax.jvp(defect, (1.0,), (1.0,))[1])
    reference = -lam @ jp
    np.testing.assert_allclose(g, reference, rtol=1e-8)


@pytest.mark.parametrize("method", ["gmres", "block_tridiagonal"])
def test_rounding_floor_adjoint_gradient_matches_finite_differences(method) -> None:
    """Two-species Fokker-Planck with E_r, condition 2.5e9: an exact adjoint whose
    residual (2e-8) sits above ``tol ||g||`` (2.7e-9). Both routes return the
    gradient, equal to central differences at two steps and to each other.
    """
    op0 = _load_op("convert_fp_lhd_withEr_tiny")
    w = jnp.asarray(np.random.default_rng(1).standard_normal(op0.total_size))
    def value(s, differentiable=True):
        op = replace(op0, t_hat=op0.t_hat * s)
        kw = {"method": method, "differentiable": True} if differentiable else {"tol": 1e-12}
        return jnp.dot(w, solve(op, op.rhs(), emit=None, **kw).x)
    g = float(jax.grad(value)(jnp.asarray(1.0)))
    gmres = float(jax.grad(lambda s: jnp.dot(w, solve(
        replace(op0, t_hat=op0.t_hat * s), replace(op0, t_hat=op0.t_hat * s).rhs(),
        method="gmres", differentiable=True, emit=None).x))(jnp.asarray(1.0)))
    for h in (1e-4, 1e-5):
        fd = float((value(1.0 + h, False) - value(1.0 - h, False)) / (2*h))
        np.testing.assert_allclose(g, fd, rtol=1e-7)
    np.testing.assert_allclose(g, gmres, rtol=1e-8)


def test_slow_krylov_solve_is_admitted_and_an_unfinished_one_is_not() -> None:
    """Short cycles converge, slowly. The defect is what they removed last, so a cold
    four-cycle correction missed its 1e-2 and an accurate solve came back NaN. A solve
    stopped after two cycles is not solved, and stays NaN.
    """
    op0 = _load_op("multispecies_quick_2species_FPCollisions_noEr")
    w = jnp.asarray(np.random.default_rng(1).standard_normal(op0.total_size))
    def loss(s, **kw):
        op = replace(op0, t_hat=op0.t_hat * s)
        return jnp.dot(w, solve(op, op.rhs(), differentiable=True, emit=None, **kw).x)
    value, gradient = jax.value_and_grad(loss)(1.0, method="gmres", restart=6)
    lu_value, lu_gradient = jax.value_and_grad(loss)(1.0, method="direct")
    np.testing.assert_allclose(value, lu_value, rtol=1e-9)
    np.testing.assert_allclose(gradient, lu_gradient, rtol=1e-7)
    assert np.all(np.isnan(jax.value_and_grad(loss)(1.0, method="gmres", restart=6, max_restarts=2)))


@pytest.mark.parametrize("deck,tol,method", [
    ("output_scheme4_1species_tiny", 1e-10, "gmres"),
    ("output_scheme4_1species_tiny", 1e-10, "block_tridiagonal"),
    *((deck, 1e-6, method) for deck in ("output_scheme5_1species_tiny", "output_scheme11_1species_tiny")
      for method in ("gmres", "auto", "block_tridiagonal")),
])
def test_numerically_singular_deck_stays_nan(deck, tol, method) -> None:
    """Condition 1e19: no gradient exists, and refinement must not invent one.

    At tol 1e-6 the scheme-5 and scheme-11 adjoints carry a null component so
    large (``||A|| ||y|| / ||g||`` near 1e20 and 1e33) that every correction is
    relatively small; the conditioning cap rejects them on every route.
    """
    op0 = _load_op(deck)
    w = jnp.asarray(np.random.default_rng(11).standard_normal(op0.total_size))
    def loss(s):
        op = replace(op0, t_hat=op0.t_hat * s)
        return jnp.dot(w, solve(op, op.rhs(), method=method, tol=tol, differentiable=True, emit=None).x)
    for s in (1.0, float(np.nextafter(1.0, 2.0))):
        assert np.isnan(jax.grad(loss)(jnp.asarray(s)))


@pytest.mark.parametrize("deck", ["output_scheme5_1species_tiny", "output_scheme11_1species_tiny"])
def test_batched_gradient_of_a_singular_deck_is_nan(deck) -> None:
    """The batch route differentiates through the same admitted solve and does not certify it."""
    from dkx.batch import batched_solve

    op0 = _load_op(deck)
    def flux(s):
        r = batched_solve(op0, {"t_hat": (op0.t_hat * s)[None]}, solve_method="gmres", tol=1e-6,
                          differentiable=True, devices=None)
        return jnp.ravel(r.moments["particleFlux_vm_psiHat"])[-1], r.algebraic_converged
    gradient, certified = jax.grad(flux, has_aux=True)(jnp.asarray(1.0))
    assert np.isnan(gradient) and not np.any(certified)


def _synthetic_admission(a, exact, start, correction, rtol=None):
    """``_refined_admission`` at tol 1e-10 on a small dense system: (admitted, normwise error)."""
    from dkx.solve_common import _refined_admission

    a, exact = jnp.asarray(a), jnp.asarray(exact)
    def correct(r):
        dx = correction(r)
        if rtol is None:
            return dx, jnp.ones(r.shape[1], bool)
        return dx, jnp.linalg.norm(a @ dx - r, axis=0) <= rtol * jnp.linalg.norm(r, axis=0)
    x, ok, _, _ = _refined_admission(jnp.asarray(start)[:, None], lambda v: a @ v, (a @ exact)[:, None],
                                     (1e-10, 0.0, 1.0), correct)
    return bool(ok[0]), float(jnp.linalg.norm(x[:, 0] - exact) / jnp.linalg.norm(exact))


def _blind_to_second(r):
    return jnp.stack([r[0], jnp.zeros_like(r[1])])


def _blind_to_first(r):
    return jnp.stack([jnp.zeros_like(r[0]), r[0]])


@pytest.mark.parametrize("case,a,exact,start,correction", [
    # Near-null mode a correction cannot see; it meets a 1e-2 inner tolerance on the first defect.
    ("near-null", jnp.diag(jnp.array([1.0, 5e-13])), [2.0, 2.0], [2.0 - 1.5e-10, 0.0], _blind_to_second),
    # The same with a defect at rounding, 1e-15 against ||A|| ||x|| = 2.
    ("near-null at rounding", jnp.diag(jnp.array([1.0, 5e-16])), [2.0, 2.0], [2.0 - 1.5e-10, 0.0], _blind_to_second),
    # Non-normal: the correction cuts the residual by 1e6 and leaves the error 7e-5.
    ("non-normal", jnp.array([[1e-6, 1.0], [0.0, 1e-6]]), [1.0, 1.0], [1.0 - 1e-4, 1.0 - 1e-16], _blind_to_first),
])
def test_refined_admission_rejects_a_correction_blind_to_the_error(case, a, exact, start, correction) -> None:
    """One sweep would admit a 71% (near-null) or 7e-5 (non-normal) error; the second sweep
    acts on the defect the first left, which the blind correction cannot reduce."""
    admitted, error = _synthetic_admission(a, exact, start, correction, rtol=1e-2)
    assert error > 1e-6 and not admitted


def test_refined_admission_rejects_a_direction_hidden_below_the_visible_defect() -> None:
    """The second correction is 5e-10 and leaves only rounding, but the error is 1e-6."""
    admitted, error = _synthetic_admission(
        jnp.diag(jnp.array([1.0, 1e-6, 1e-12])), [1.0, 1e-7, 1e-6], [1.0, 0.0, 0.0],
        lambda r: jnp.stack([r[0], 0.995e6 * r[1], jnp.zeros_like(r[2])]), rtol=1e-2)
    assert error > 1e-7 and not admitted


@pytest.mark.parametrize("diagonal,b,tol,hidden", [
    # The second correction leaves 0.074 of its defect; x is 2% off (condition 3e12).
    ([1.0, 0.5738029020826885, 0.32924977043851533, 0.18892447378767907, 0.10840541133381505, 3.9034851521941114e-13],
     [0.7355830924283736, 0.37438645170626306, 0.6319814837613953, -1.404269098090749, 0.3310401549961956,
      7.159507285058778e-14], 1e-10, 2e-2),
    # The third leaves 0.28 of a defect that is only rounding; x is 7e-7 off (condition 6e10).
    ([1.0, 0.6118200426268416, 0.37432376455991034, 0.22901878158928418, 0.14011828071430318, 1.8460158595086183e-11],
     [-1.502503456040897, -2.964528837841651, -0.5434955079326346, 2.4204150122474024, 0.4348842714636474,
      1.4709274080687976e-16], 1e-12, 6e-7),
])
def test_krylov_correction_short_of_its_tolerance_is_not_accepted(diagonal, b, tol, hidden) -> None:
    """Accepting either correction would return an error far above tol: the defect hides it."""
    from dkx.solve_common import _refined_admission
    from dkx.solve_krylov import _DEFECT_RESTARTS, _DEFECT_RTOL, gcrot

    a, b = jnp.diag(jnp.array(diagonal)).at[0, -1].set(0.25), jnp.array(b)
    exact = jnp.linalg.solve(a, b)
    def krylov(r, rtol, cycles):
        return gcrot(lambda v: a @ v, r, m=2, k=1, rtol=rtol, atol=0.0, max_restarts=cycles).x
    def correct(r):
        dx = krylov(r, _DEFECT_RTOL, _DEFECT_RESTARTS)
        return dx, jnp.linalg.norm(a @ dx - r) <= _DEFECT_RTOL * jnp.linalg.norm(r)
    start = krylov(b, tol, 200)
    assert jnp.linalg.norm(a @ start - b) <= tol * jnp.linalg.norm(b)
    assert jnp.linalg.norm(start - exact) > hidden * jnp.linalg.norm(exact)
    _, admitted, _, _ = _refined_admission(start, lambda v: a @ v, b, (tol, 0.0, 1.0), correct)
    assert not admitted


def test_refined_admission_is_normwise() -> None:
    """A component of relative size 1e-10 may stay off by a large fraction: the bound is on ||x||."""
    admitted, error = _synthetic_admission(jnp.eye(2), [1.0, 1e-10], [1.0, 0.0], lambda r: 0.51 * r)
    assert admitted and error <= 1e-10


@pytest.mark.parametrize("method", ["gmres", "block_tridiagonal"])
def test_refined_admission_under_vmap(method) -> None:
    """The refinement loop is traced: a vmapped gradient equals the looped one."""
    op0 = _load_op("pas_1species_PAS_noEr_tiny")
    w = jnp.asarray(np.random.default_rng(1).standard_normal(op0.total_size))
    def loss(s):
        op = replace(op0, t_hat=op0.t_hat * s)
        return jnp.dot(w, solve(op, op.rhs(), method=method, differentiable=True, emit=None).x)
    scales = jnp.array([0.9, 1.0, 1.1])
    batched = np.asarray(jax.jit(jax.vmap(jax.grad(loss)))(scales))
    looped = np.array([float(jax.grad(loss)(s)) for s in scales])
    assert np.all(np.isfinite(batched))
    np.testing.assert_allclose(batched, looped, rtol=1e-9)


def test_adjoint_guard_survives_jit() -> None:
    """Production gradients run under ``jit``; the guard has to fire there too.

    ``record_adjoint`` executes inside the compiled backward pass, so both
    the recording and the NaN gate must survive compilation — the alternative is a
    check that quietly stops existing exactly where it matters.
    """
    op0 = _load_op("multispecies_quick_2species_FPCollisions_noEr")
    captured: dict[str, SolveResult] = {}
    w = jnp.asarray(np.random.default_rng(11).standard_normal(op0.total_size))

    def loss(scale: jnp.ndarray, op_base: KineticOperator = op0) -> jnp.ndarray:
        op = replace(op_base, t_hat=op_base.t_hat * scale)
        result = solve(op, op.rhs(), method="gmres", tol=1e-10, differentiable=True, record_adjoint=True)
        captured["result"] = result
        return jnp.dot(w, result.x)

    g = float(jax.jit(jax.grad(loss))(jnp.asarray(1.0)))
    assert np.isfinite(g)
    diag = captured["result"].adjoint
    assert diag is not None and diag.converged
    assert [r.label for r in diag.records] == ["forward", "adjoint (transposed)"]

    op_singular = _load_op("er_xidot_1species_tiny")
    ws = jnp.asarray(np.random.default_rng(11).standard_normal(op_singular.total_size))

    def loss_singular(scale: jnp.ndarray) -> jnp.ndarray:
        op = replace(op_singular, t_hat=op_singular.t_hat * scale)
        result = solve(
            op, op.rhs(), method="gmres", tol=1e-10, differentiable=True,
            max_restarts=20,
        )
        return jnp.dot(ws, result.x)

    assert np.isnan(jax.jit(jax.grad(loss_singular))(jnp.asarray(1.0)))



@pytest.mark.parametrize("checked", [True, False])
def test_structured_adjoint_rechecks_original_equation(monkeypatch, checked):
    solver = solve_modules
    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    original = solver.build_tier1_solver

    def corrupted(operator):
        factors = original(operator)
        return SimpleNamespace(
            **{name: getattr(factors, name) for name in ("factors", "z_fwd", "z_t", "gamma")},
            solve=lambda b, transpose=False: jnp.zeros_like(b) if transpose else factors.solve(b),
        )
    monkeypatch.setattr(solver, "build_tier1_solver", corrupted)
    captured = {}
    def loss(rhs):
        result = solve(op, rhs, method="block_tridiagonal", differentiable=True,
                       check_adjoint=checked, record_adjoint=True, tol=1e-10)
        captured["result"] = result
        return jnp.sum(result.x)
    gradient = jax.jit(jax.grad(loss))
    if checked:
        assert np.isnan(gradient(op.rhs())).any()
    else:
        np.testing.assert_array_equal(gradient(op.rhs()), 0.)
        jax.effects_barrier()
        diagnostics = captured["result"].adjoint
        assert not diagnostics.checked and not diagnostics.converged
        assert diagnostics.forward_records[0].within_tolerance
        assert diagnostics.adjoint_records[0].relative_residual == pytest.approx(1.)


@pytest.mark.parametrize("method", ["block_tridiagonal", "gmres"])
def test_adjoint_records_stay_bounded_and_refresh_each_rhs_under_jit(method):
    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    rhs = jnp.stack([op.rhs(), .5*op.rhs()], axis=1)
    captured = {}
    def loss(b):
        result = solve(op, b, method=method, differentiable=True, tol=1e-10, record_adjoint=True)
        captured["result"] = result
        return jnp.sum(result.x**2)
    compiled = jax.jit(jax.value_and_grad(loss))
    for scale in (1., 2., 3.):
        _, gradient = compiled(scale*rhs)
        gradient.block_until_ready()
        jax.effects_barrier()
        diagnostics = captured["result"].adjoint
        assert diagnostics.checked and diagnostics.converged
        for records in (diagnostics.forward_records, diagnostics.adjoint_records):
            assert len(records) == 2 and {r.rhs_index for r in records} == {0, 1}
            assert all(r.residual_norm <= r.target for r in records)
        for record in diagnostics.forward_records:
            assert record.rhs_norm == pytest.approx(scale*np.linalg.norm(rhs[:, record.rhs_index]))
        assert np.linalg.norm(gradient[:, 0]) > 0
        assert np.linalg.norm(gradient[:, 1]-.5*gradient[:, 0]) <= 1e-12*np.linalg.norm(.5*gradient[:, 0])


@pytest.mark.parametrize("method,deck", [("gmres", "multispecies_quick_2species_FPCollisions_noEr"),
                                         ("block_tridiagonal", "pas_1species_PAS_noEr_tiny_scheme1")])
def test_checked_solve_is_refined_and_unchecked_matches_plain(method, deck) -> None:
    """The unchecked path observes only; the checked one refines toward the same answer.

    Plain and unchecked differentiable solves return the same bits. The checked
    solve adds defect corrections until the last one is below ``tol ||x||``,
    so it may differ from them by the plain solution's own error.
    """
    op0 = _load_op(deck)
    rhs = op0.rhs()
    checked = solve(op0, rhs, method=method, tol=1e-10, differentiable=True)
    unchecked = solve(
        op0, rhs, method=method, tol=1e-10, differentiable=True, check_adjoint=False
    )
    plain = solve(op0, rhs, method=method, tol=1e-10)
    assert np.array_equal(np.asarray(unchecked.x), np.asarray(plain.x))
    x, x_plain = np.asarray(checked.x), np.asarray(plain.x)
    assert np.all(np.isfinite(x))
    assert np.linalg.norm(x - x_plain) <= 1e-8 * np.linalg.norm(x_plain)
    assert plain.adjoint is None  # non-differentiable solves run no adjoint


# ---------------------------------------------------------------------------
# jit-safety: the Nxi_for_x truncation mask must not host-materialize, so the
# coarse preconditioner and the differentiable solve stay traceable and reuse
# their compilation.  Regression guard for the two former
# ``np.asarray(op._mask())`` host round-trips (solve.py / drift_kinetic.py) that
# blocked jit-over-operator-leaves, vmap batching, and cross-eval jit reuse.
# ---------------------------------------------------------------------------


def test_coarse_preconditioner_is_jit_safe_over_traced_operator_leaves() -> None:
    """``build_coarse_preconditioner`` must build when the operator *leaves* are
    tracers (regression for ``mask = np.asarray(op._mask())`` at its top).

    A ramped ``Nxi_for_x`` deck makes the truncation mask non-uniform; the
    preconditioner action under jit-over-leaves must match the eager build.
    """
    op = _ramped_pas_op()
    leaves, treedef = jax.tree_util.tree_flatten(op)
    v = jnp.asarray(np.linspace(-1.0, 1.0, op.total_size), dtype=jnp.float64)

    def precond_action(ls: list) -> jnp.ndarray:
        precond, _ = build_coarse_preconditioner(jax.tree_util.tree_unflatten(treedef, ls))
        return precond(v)

    jitted = jax.jit(precond_action)(leaves)  # compiles (was a Tracer error)
    ref, ref_t = build_coarse_preconditioner(op)
    # The preconditioner is a dense factorization; XLA is free to fuse it
    # differently inside jit than out, and the two orderings differ in the last
    # few digits on some backends.  What must hold is that jit does not change
    # what the preconditioner *is* -- a Krylov method corrects any residual
    # error in its application -- so this compares the applied vectors in norm,
    # the quantity a Krylov method actually consumes.  An element-wise relative
    # check would instead be dominated by near-zero components, where a 1e-8
    # absolute wobble reads as a large relative one.
    reference = np.asarray(ref(v))
    difference = np.linalg.norm(np.asarray(jitted) - reference)
    assert difference <= 1e-6 * max(1.0, float(np.linalg.norm(reference))), difference

    # The nested JIT must retain the direct linear-transpose contract on JAX 0.9.
    transposed = jax.linear_transpose(ref, jnp.zeros_like(v))(v)[0]
    reference_t = np.asarray(ref_t(v))
    assert np.linalg.norm(np.asarray(transposed) - reference_t) <= 1e-6 * max(
        1.0, float(np.linalg.norm(reference_t))
    )


# ---------------------------------------------------------------------------
# The adaptive l=0 null-space pin.  The simplified l=0 diagonal block is
# annihilated by streaming, mirror, ExB and pitch-angle scattering on a
# distribution constant over the flux surface, so *something* must regularize
# it or the coarsest block-Thomas divides by zero.  Doing that unconditionally,
# at the mean |diagonal| over all L, made the pin dominate the very block it
# regularized: 87 GCROT iterations against 21 on the NCSX 11x21x41x5 recycled Krylov
# ladder.  The contract now is that the pin is sized by the invertibility floor
# and fires only where the block really is singular.
# ---------------------------------------------------------------------------


def test_l0_pin_is_floor_sized_and_off_on_a_regular_block() -> None:
    """The pin tops the null direction up to the floor, and stops there.

    ``(gamma * ones (x) c0) @ ones = gamma * sum(c0)`` is the row sum the pin
    adds to the ``l = 0`` block, so that product — not ``gamma`` itself, whose
    sign follows ``sum(c0)`` and hence the Jacobian sign convention — is the
    quantity with a contract.
    """
    band = jnp.asarray([[2.0]])
    c0 = jnp.asarray([0.25, 0.75])  # sum(c0) = 1.0
    floor = _COARSE_DIAGONAL_FLOOR * 2.0  # floor * band

    # Exactly singular in the pinned direction -> pinned up to the floor.
    singular = _l0_pin_gamma(jnp.zeros((1, 1)), band, c0)
    assert float(singular[0, 0] * jnp.sum(c0)) == pytest.approx(floor, rel=1e-12)

    # Half the floor missing -> exactly half the floor supplied (adaptive, not
    # a switch: the pin supplies the shortfall).
    half = _l0_pin_gamma(jnp.asarray([[0.5 * floor]]), band, c0)
    assert float(half[0, 0] * jnp.sum(c0)) == pytest.approx(0.5 * floor, rel=1e-12)

    # A block whose own l=0 diagonal already clears the floor gets no pin.
    regular = _l0_pin_gamma(jnp.asarray([[1e-3]]), band, c0)
    assert float(regular[0, 0]) == 0.0


def test_coarse_preconditioner_stays_finite_on_an_exactly_singular_l0_block() -> None:
    """A collisionless, drift-free f-block must still factor.

    ``nu_n=0`` with ``Er=0`` leaves the coarse f-block's diagonal EXACTLY zero —
    only streaming and the mirror force couple ``L`` — which is the case the pin
    exists for.  (Collisionless pitch-angle-scattering decks route to the
    structured direct solver, but the ``Phi1`` Newton inner solve forces the coarse
    preconditioner for every deck.)  Both the preconditioner and its transpose
    must come back finite rather than dividing by zero.
    """
    txt = _load_text("pas_1species_PAS_noEr_tiny").replace("nu_n = 8.4774d-3", "nu_n = 0d+0")
    op = KineticOperator.from_namelist(parse_sfincs_input_text(txt))
    precond, precond_t = build_coarse_preconditioner(op)
    v = jnp.asarray(np.linspace(-1.0, 1.0, op.total_size), dtype=jnp.float64)
    for apply in (precond, precond_t):
        assert np.all(np.isfinite(np.asarray(apply(v))))
    # The deck still solves through recycled Krylov on that preconditioner.
    result = solve(op, op.rhs(), method="gmres", tol=1e-10)
    assert result.converged


def test_jit_value_and_grad_through_differentiable_solve_compiles_once() -> None:
    """The differentiable solve must be jittable end-to-end and *reuse* its
    compilation.

    ``jax.jit(value_and_grad(...))`` around the differentiable structured direct solve must
    compile exactly once and NOT retrace when only the operator leaf VALUES
    change — the optimization inner loop that used to recompile per eval.  The
    jitted gradient still matches central finite differences.
    """
    op0 = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    traces = {"n": 0}

    def loss(t_vec: jnp.ndarray) -> jnp.ndarray:
        traces["n"] += 1  # increments once per trace (i.e. per compile)
        op = replace(op0, t_hat=t_vec)
        res = solve(op, op.rhs(), method="block_tridiagonal", differentiable=True)
        return jnp.sum(res.x**2)

    vg = jax.jit(jax.value_and_grad(loss))
    p0 = jnp.reshape(op0.t_hat[0], (1,))
    val0, g0 = vg(p0)
    n_after_first = traces["n"]
    val1, _ = vg(p0 * 1.3)  # different leaf VALUE, identical shape/dtype
    val2, _ = vg(p0 * 0.6)
    # compiled exactly once; new values reuse the executable (no retrace)
    assert n_after_first == 1
    assert traces["n"] == 1
    assert np.isfinite(float(g0[0]))
    assert float(val0) != float(val1) != float(val2)

    # the jitted AD gradient matches central finite differences
    def loss_plain(t: float) -> float:
        op = replace(op0, t_hat=jnp.reshape(jnp.asarray(t), (1,)))
        return float(jnp.sum(solve(op, op.rhs(), method="block_tridiagonal").x**2))

    t0 = float(op0.t_hat[0])
    eps = 1e-6
    fd = (loss_plain(t0 + eps) - loss_plain(t0 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(float(g0[0]), fd, rtol=1e-5)


# ---------------------------------------------------------------------------
# Optional-dependency policy: solvax is optional until its PyPI release.
# ---------------------------------------------------------------------------


def test_solve_importable_without_solvax_and_fails_loudly_on_use() -> None:
    """``import dkx.solve`` must work without solvax; use must raise clearly.

    Runs in a subprocess (this session already imported solvax) and hides the
    package by poisoning ``sys.modules`` before the import.
    """
    import subprocess
    import sys

    code = "\n".join(
        [
            "import sys",
            "for m in ('solvax', 'solvax.direct', 'solvax.implicit', 'solvax.krylov',",
            "          'solvax.native', 'solvax.operators'):",
            "    sys.modules[m] = None  # poisoned: import raises ImportError",
            "import dkx.solve as solve_mod",
            # dkx.coarse_precond is the package's one solvax import guard;
            # dkx.solve re-exports _require_solvax from it rather than keeping
            # a second copy of the message.
            "import dkx.coarse_precond as precond_mod",
            "assert precond_mod._SOLVAX_IMPORT_ERROR is not None",
            "try:",
            "    solve_mod._require_solvax()",
            "except ImportError as exc:",
            "    assert 'solvax' in str(exc)",
            "else:",
            "    raise SystemExit('expected ImportError on solvax use')",
            "print('guarded-import-ok')",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert proc.returncode == 0, proc.stderr
    assert "guarded-import-ok" in proc.stdout


# ---------------------------------------------------------------------------
# Size-aware device routing (solve(device=...))
# ---------------------------------------------------------------------------


def test_resolve_solve_device_semantics_on_cpu_host() -> None:
    """The routing knob on a CPU-default host: inert except explicit errors."""
    from dkx.solve import _resolve_solve_device

    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    assert jax.default_backend() == "cpu", "test assumes a CPU-default test host"
    # auto/default/cpu: no movement on a CPU host.
    assert _resolve_solve_device("auto", "block_tridiagonal", op, False) is None
    assert _resolve_solve_device("default", "gmres", op, False) is None
    assert _resolve_solve_device("cpu", "gmres", op, False) is None
    assert _resolve_solve_device(None, "gmres", op, False) is None
    # traced: always inert (jit-safety), whatever the request.
    cpu0 = jax.local_devices(backend="cpu")[0]
    assert _resolve_solve_device(cpu0, "gmres", op, True) is None
    # explicit device object passes through untraced.
    assert _resolve_solve_device(cpu0, "gmres", op, False) is cpu0
    # sparse direct is a host solve already: no movement.
    assert _resolve_solve_device(cpu0, "direct", op, False) is None
    # accelerator request on a CPU-only host is a loud error.
    with pytest.raises(ValueError, match="default JAX backend is CPU"):
        _resolve_solve_device("gpu", "gmres", op, False)
    with pytest.raises(ValueError, match="unknown solve device"):
        _resolve_solve_device("quantum", "gmres", op, False)


def test_solve_on_explicit_second_cpu_device_matches_and_returns_home() -> None:
    """Real move/move-back exercise using two host CPU devices in a subprocess.

    ``--xla_force_host_platform_device_count=2`` must be set before jax import,
    so this runs in a fresh interpreter: solve on cpu:1 with inputs on cpu:0,
    check the answer matches the unrouted solve and comes back on cpu:0.
    """
    import subprocess
    import sys

    deck = REF / "pas_1species_PAS_noEr_tiny_scheme1.input.namelist"
    code = "\n".join(
        [
            "import os",
            "os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') +",
            "    ' --xla_force_host_platform_device_count=2').strip()",
            "import jax, numpy as np",
            "from dkx.drift_kinetic import KineticOperator",
            "from dkx.namelist import read_sfincs_input",
            "from dkx.solve import solve",
            f"op = KineticOperator.from_namelist(read_sfincs_input({str(deck)!r}))",
            "rhs = op.rhs()",
            "cpu0, cpu1 = jax.local_devices(backend='cpu')[:2]",
            "rhs0 = jax.device_put(rhs, cpu0)",
            "ref = solve(op, rhs0, device='default')",
            "routed = solve(op, rhs0, device=cpu1)",
            "assert routed.method == ref.method",
            "err = float(np.max(np.abs(np.asarray(routed.x) - np.asarray(ref.x))))",
            "assert err < 1e-12, f'routed answer differs: {err}'",
            "assert routed.x.devices() == {cpu0}, routed.x.devices()",
            "print('device-routing-ok')",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600
    )
    assert proc.returncode == 0, proc.stderr
    assert "device-routing-ok" in proc.stdout


def test_truncated_bounded_adjoint_matches_taped_gradient() -> None:
    # tier1_adjoint_window selects solvax's structure-preserving custom VJP for
    # the truncated kernel. The primal is unchanged, a full window reproduces
    # the taped gradient exactly (solvax pins full-window bitwise equality on
    # the generated path), and a small window agrees to the O(rho^{2w}) decay
    # of the block-dominant collisional operator.
    import inspect as _inspect

    from solvax.direct import block_thomas_truncated_fn as _fn

    if "params" not in _inspect.signature(_fn).parameters:
        pytest.skip("installed solvax predates params/adjoint_window (needs >= 0.8.7)")

    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    rhs = op.rhs()
    n_xi = int(op.n_xi)

    kwargs = dict(method="block_tridiagonal_truncated", tol=1e-10)
    r_taped = solve(op, rhs, **kwargs)
    r_bounded = solve(op, rhs, tier1_adjoint_window=n_xi, **kwargs)
    assert r_bounded.method == r_taped.method
    np.testing.assert_allclose(
        np.asarray(r_bounded.x), np.asarray(r_taped.x), rtol=0.0, atol=0.0
    )

    def loss(scale: jnp.ndarray, window: int | None) -> jnp.ndarray:
        scaled = replace(op, t_hat=op.t_hat * scale)
        return jnp.sum(solve(scaled, rhs, tier1_adjoint_window=window, **kwargs).x ** 2)

    one = jnp.asarray(1.0)
    g_taped = jax.grad(lambda s: loss(s, None))(one)
    g_full = jax.grad(lambda s: loss(s, n_xi))(one)
    np.testing.assert_allclose(float(g_full), float(g_taped), rtol=1e-12)
    g_small = jax.grad(lambda s: loss(s, 4))(one)
    np.testing.assert_allclose(float(g_small), float(g_taped), rtol=1e-6)


def test_truncated_bounded_adjoint_is_subsystem_batch_invariant() -> None:
    # The bounded adjoint (tier1_adjoint_window) and subsystem batching
    # (subsystem_batch) are orthogonal knobs that meet inside solve_one: on
    # accelerators subsystem_batch > 1 vmaps solve_one, and therefore vmaps the
    # generated-block custom VJP of block_thomas_truncated_fn. This pins that
    # the custom VJP is vmap-safe in both directions — the primal and the
    # gradient must be identical at width 1 (serial) and width B (fully
    # batched), on a genuinely multi-subsystem op (B = n_species * n_x = 3).
    import inspect as _inspect

    from solvax.direct import block_thomas_truncated_fn as _fn

    if "params" not in _inspect.signature(_fn).parameters:
        pytest.skip("installed solvax predates params/adjoint_window (needs >= 0.8.7)")

    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    b = int(op.n_species * op.n_x)
    assert b > 1  # guards the test's premise (would be vacuous at B=1)
    rhs = op.rhs()
    n_xi = int(op.n_xi)
    kwargs = dict(method="block_tridiagonal_truncated", tol=1e-10)

    x_serial = solve(op, rhs, subsystem_batch=1, tier1_adjoint_window=n_xi, **kwargs).x
    x_batched = solve(op, rhs, subsystem_batch=b, tier1_adjoint_window=n_xi, **kwargs).x
    # Serial and batched accelerator reductions need not round identically.
    # Compare relative to the state scale, including components near zero.
    reference = np.asarray(x_serial)
    assert np.linalg.norm(reference) > 0
    assert np.linalg.norm(np.asarray(x_batched)-reference) <= 64*np.finfo(float).eps*np.linalg.norm(reference)

    def loss(scale: jnp.ndarray, width: int) -> jnp.ndarray:
        scaled = replace(op, t_hat=op.t_hat * scale)
        return jnp.sum(
            solve(scaled, rhs, subsystem_batch=width, tier1_adjoint_window=n_xi, **kwargs).x
            ** 2
        )

    one = jnp.asarray(1.0)
    g_serial = jax.grad(lambda s: loss(s, 1))(one)
    g_batched = jax.grad(lambda s: loss(s, b))(one)
    np.testing.assert_allclose(float(g_batched), float(g_serial), rtol=1e-12)



def test_tier1_adjoint_window_is_reverse_mode_only() -> None:
    """The bounded path is a custom_vjp, so forward mode raises through it.

    Not a defect to fix --- JAX cannot push a JVP through a ``custom_vjp`` ---
    but a restriction a caller has to know, because
    :func:`dkx.sensitivity.jvp_flux` is forward mode. A study mixing the two
    must leave ``tier1_adjoint_window`` unset on its forward-mode calls.
    Pinned here so the docstring cannot drift from the behaviour, and so we
    notice if JAX ever grows a fallback.
    """
    import inspect as _inspect

    from solvax.direct import block_thomas_truncated_fn as _fn

    if "params" not in _inspect.signature(_fn).parameters:
        pytest.skip("installed solvax predates params/adjoint_window")

    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    rhs = op.rhs()
    n_xi = int(op.n_xi)
    kwargs = dict(method="block_tridiagonal_truncated", tol=1e-10)

    def loss(scale: jnp.ndarray, window: int | None) -> jnp.ndarray:
        scaled = replace(op, t_hat=op.t_hat * scale)
        return jnp.sum(solve(scaled, rhs, tier1_adjoint_window=window, **kwargs).x ** 2)

    one = jnp.asarray(1.0)
    reverse = jax.grad(lambda s: loss(s, None))(one)
    forward = jax.jacfwd(lambda s: loss(s, None))(one)
    np.testing.assert_allclose(float(forward), float(reverse), rtol=1e-8)

    with pytest.raises(TypeError, match="forward-mode"):
        jax.jacfwd(lambda s: loss(s, n_xi))(one)


# ---------------------------------------------------------------------------
# Convergence is judged independently for each right-hand side
# ---------------------------------------------------------------------------
def test_each_rhs_column_has_its_own_relative_target() -> None:
    from dkx.solve_common import _converged_flag

    rhs = np.diag([1.0, 1e6])
    residuals = np.array([1e-5, 0.0])
    assert not _converged_flag(residuals, rhs, tol=1e-10, atol=0.0)
    assert _converged_flag(residuals, rhs, tol=1e-10, atol=1e-5)


def test_zero_rhs_requires_the_explicit_absolute_tolerance() -> None:
    from dkx.solve_common import _converged_flag

    rhs = np.zeros((2, 1))
    assert _converged_flag(np.array([0.0]), rhs, tol=1e-10, atol=0.0)
    assert not _converged_flag(np.array([1e-30]), rhs, tol=1e-10, atol=0.0)
    assert _converged_flag(np.array([1e-12]), rhs, tol=1e-10, atol=1e-12)


def test_rounding_residual_is_accepted_at_every_rhs_scale_and_a_miss_is_not() -> None:
    """``solve`` accepts what rounding leaves, for a tiny and a normal column alike.

    ``A (c x) = c b``: scaling the drive scales the answer, so the relative
    residual of a direct solve does not depend on ``c``. At ``tol = 1e-18``
    (below eps) the 111-unknown tokamak deck leaves about 7e-18 relative, which
    is rounding; main reported it unconverged at every scale. One short GMRES
    cycle on the same columns is a real miss and stays rejected.
    """
    op = _load_op("output_scheme1_tokamak_1species_tiny")
    b = op.rhs()
    rhs = jnp.stack([1e-10 * b, b], axis=1)
    direct = solve(op, rhs, method="block_tridiagonal", tol=1e-18)
    relative = np.asarray(direct.residual_norms) / np.linalg.norm(np.asarray(rhs), axis=0)
    assert direct.converged and np.all(relative < 1e-13)  # rounding: 7e-18 here, 8e-15 on another BLAS
    np.testing.assert_allclose(direct.x[:, 0], 1e-10 * direct.x[:, 1], rtol=0,
                               atol=1e-12 * float(jnp.max(jnp.abs(1e-10 * direct.x[:, 1]))))
    stalled = solve(op, rhs, method="gmres", tol=1e-10, use_preconditioner=False,
                    restart=2, max_restarts=1)
    assert not stalled.converged
    zero = solve(op, jnp.zeros_like(b), method="block_tridiagonal", tol=1e-10)
    assert zero.converged and not np.any(np.asarray(zero.x))
    assert solve(op, rhs, method="block_tridiagonal", tol=0.0).converged  # tol = 0: the rounding floor


@pytest.mark.parametrize("half_chains", [False, True])
def test_the_truncated_first_sweep_is_always_corrected(monkeypatch, half_chains) -> None:
    """The rounding floor never stands in for the truncated route's defect correction.

    With a Z = 6 impurity at nu_n = 0.1 the first full-size sweep's retained
    blocks are 1e-6 off while its normwise backward error is a few eps, inside
    the floor; one correction brings them within the requested 1e-10 of the
    sparse direct solution (3e-12 to 3e-11, depending on the processor). The deck is stellarator
    symmetric: its half-size first sweep is 2e-16 off and meets tol = 1e-10
    outright, so the contract is exercised there at tol = 0, which every first
    sweep misses.
    """
    import re

    if not half_chains:
        monkeypatch.setattr(solve_modules, "_parity_sectors", lambda op, rhs: ())

    from dkx.solve_structured import _solve_tier1_truncated

    text = _load_text("pas_1species_PAS_noEr_tiny_scheme1")
    for key, value in dict(Zs="1 6", mHats="1.0d+0 6.0d+0", nHats="1.0d+0 0.01d+0", THats="0.5d+0 0.5d+0",
                           dNHatdrHats="-6.0d+0 -6.0d-2", dTHatdrHats="-3.0d+0 -3.0d+0", nu_n="0.1",
                           Ntheta="11", Nxi="60", Nx="4").items():
        text = re.sub(rf"(?mi)^(\s*{key}\s*=).*$", rf"\g<1> {value}", text)
    op = KineticOperator.from_namelist(parse_sfincs_input_text(text))
    rhs = op.rhs()[:, None]
    assert bool(solve_modules._parity_sectors(op, rhs)) == half_chains
    low = lambda x: np.asarray(x)[: op.f_size].reshape(*op.f_shape, -1)[:, :, :3]  # noqa: E731
    ref = low(solve(op, rhs, method="direct", emit=None).x)
    err = lambda x: np.linalg.norm(low(x) - ref) / np.linalg.norm(ref)  # noqa: E731
    if half_chains:
        assert _solve_tier1_truncated(op, rhs, keep=3, tol=1e-10, atol=0.0).converged
    first = _solve_tier1_truncated(op, rhs, keep=3, tol=0.0 if half_chains else 1e-10, atol=0.0)
    assert not first.converged and (half_chains or err(first.x) > 1e-7)
    for tol in (1e-10, 0.0):
        result = solve(op, rhs, method="block_tridiagonal_truncated", tol=tol, emit=None)
        # 1e-10 is what the solve is asked for; the full-size chains reach 3e-11 on some x86 processors.
        assert err(result.x) < (1e-12 if half_chains else 1e-10)
        target = tol * np.linalg.norm(rhs)
        assert result.converged == bool(np.all(np.asarray(result.residual_norms) <= target))


def test_invalid_residual_or_rhs_norm_is_rejected() -> None:
    from dkx.solve_common import _converged_flag

    rhs = np.diag([1.0, 1e6])
    assert not _converged_flag(np.array([np.nan, 0.0]), rhs, tol=1e-10, atol=0.0)
    assert not _converged_flag(np.array([-1.0, 0.0]), rhs, tol=1e-10, atol=0.0)
    rhs[0, 0] = np.inf
    assert not _converged_flag(np.array([0.0, 0.0]), rhs, tol=1e-10, atol=0.0)


@pytest.mark.parametrize(
    ("tolerance", "value"),
    [("tol", -1e-10), ("tol", np.nan), ("atol", -1e-10), ("atol", np.nan)],
)
def test_invalid_residual_tolerances_are_rejected(tolerance, value) -> None:
    op = _load_op("pas_1species_PAS_noEr_tiny_scheme1")
    kwargs = {tolerance: value}
    with pytest.raises(ValueError, match=rf"{tolerance} must be finite and nonnegative"):
        solve(op, op.rhs(), method="block_tridiagonal", **kwargs)


# ---------------------------------------------------------------------------
# Reusing a built preconditioner across a sweep (plan.md Phase G)
# ---------------------------------------------------------------------------


def test_a_reused_preconditioner_gives_the_same_answer() -> None:
    """The preconditioner must not change the converged solution, only the path.

    This is the property that makes reuse safe at all, and it is the same one
    SFINCS relies on to precondition with a deliberately different, cheaper
    matrix. If reuse moved the answer, the whole scheme would be unsound rather
    than merely slower.
    """
    from dkx.solve import build_tier2_preconditioner

    op = _load_sugama_op()
    rhs = op.rhs()
    built = solve(op, rhs, method="gmres", tol=1e-10)
    reused = solve(op, rhs, method="gmres", tol=1e-10,
                   precond=build_tier2_preconditioner(op, "coarse"))  # fmt: skip
    assert built.converged and reused.converged
    assert _rel_err(np.asarray(reused.x), np.asarray(built.x)) < 1e-9


def test_a_preconditioner_built_elsewhere_still_converges_on_a_neighbour() -> None:
    """A sweep reuses one build across nearby operators; convergence must hold.

    The collisionality is scaled by 15%, which is wider than the step an Er or
    nu scan takes between points. A preconditioner is an approximation to begin
    with, so the question is never whether it is exact for the neighbour but
    whether the iteration count stays sane -- and that is what is asserted,
    rather than a fixed count that would pin machine-specific noise.
    """
    from dataclasses import replace

    from dkx.solve import build_tier2_preconditioner

    op = _load_sugama_op()
    rhs = op.rhs()
    neighbour = replace(op, sugama=replace(op.sugama, mat=1.15 * op.sugama.mat))

    own = solve(neighbour, rhs, method="gmres", tol=1e-10)
    borrowed = solve(neighbour, rhs, method="gmres", tol=1e-10,
                     precond=build_tier2_preconditioner(op, "coarse"))  # fmt: skip

    assert borrowed.converged
    assert _rel_err(np.asarray(borrowed.x), np.asarray(own.x)) < 1e-9
    assert borrowed.iterations < 3 * own.iterations, (
        f"borrowed preconditioner took {borrowed.iterations} against "
        f"{own.iterations} for its own: reuse has stopped paying"
    )


def test_omitting_precond_still_builds_one() -> None:
    """The parameter is opt-in; the default path is unchanged."""
    op = _load_sugama_op()
    result = solve(op, op.rhs(), method="gmres", tol=1e-10)
    assert result.converged and result.method == "gcrot"


def test_recycle_dim_zero_is_refused_by_name() -> None:
    """solvax's GCROT cannot recycle zero directions; say so rather than crash.

    Left unguarded this dies inside jax indexing with "index is out of bounds
    for axis 1 with size 0" -- a traceback naming neither the parameter the
    caller set nor DKX. Plain restarted FGMRES is not reachable through this
    route, and the message says which alternatives are.
    """
    op = _load_sugama_op()
    with pytest.raises(ValueError, match="recycle_dim=0"):
        solve(op, op.rhs(), method="gmres", tol=1e-8, recycle_dim=0)


def test_one_recycled_direction_is_enough_to_run() -> None:
    """The guard's boundary: 1 must work, or the message would be wrong."""
    op = _load_sugama_op()
    assert solve(op, op.rhs(), method="gmres", tol=1e-8, recycle_dim=1).converged


def test_only_the_krylov_route_returns_a_preconditioner() -> None:
    """The route decides, so the caller must not guess ahead of it.

    An earlier attempt at scan reuse built a preconditioner whenever the method
    was "auto", which meant a case landing on the structured-direct route paid
    for one it never used -- measurably slower. Returning what the solve
    actually built removes the guess: a direct point hands back None and the
    next point builds nothing.
    """
    op = _load_sugama_op()
    rhs = op.rhs()
    assert solve(op, rhs, method="gmres", tol=1e-9).precond is not None
    assert solve(op, rhs, method="direct").precond is None


def test_a_returned_preconditioner_can_be_fed_straight_back() -> None:
    """The round trip is the whole point: solve, then reuse without rebuilding."""
    from dataclasses import replace

    op = _load_sugama_op()
    rhs = op.rhs()
    first = solve(op, rhs, method="gmres", tol=1e-10)

    neighbour = replace(op, sugama=replace(op.sugama, mat=1.05 * op.sugama.mat))
    reused = solve(neighbour, rhs, method="gmres", tol=1e-10, precond=first.precond)
    own = solve(neighbour, rhs, method="gmres", tol=1e-10)

    assert reused.converged
    assert _rel_err(np.asarray(reused.x), np.asarray(own.x)) < 1e-9


def test_the_er_scan_threads_the_preconditioner_it_was_given() -> None:
    """ErSolveState carries it forward, and carries None when there is none."""
    from dkx.er import ErSolveState

    assert "precond" in {f.name for f in dataclasses.fields(ErSolveState)}
    assert ErSolveState(x=None, recycle=None, result=None).precond is None


def _check_with_cold_jax(check) -> None:
    """Measure executable counts before any other solve has populated JAX's caches."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as child:
        child.submit(check).result()


def test_coupled_preconditioner_compiles_once_across_rebuilds() -> None:
    _check_with_cold_jax(_check_coupled_compile_count)


def _check_coupled_compile_count() -> None:
    from dkx.structured_direct import _solve_jit, coupled_preconditioner

    op = _load_op("quick_2species_FPCollisions_noEr")
    r = jnp.asarray(np.random.default_rng(0).standard_normal(op.total_size))
    assert _solve_jit._cache_size() == 0
    outs = []
    for _ in range(2):
        precond, precond_t = coupled_preconditioner(op, 2)
        outs.append(np.asarray(precond(r)))
        precond_t(r)
        assert _solve_jit._cache_size() == 2  # forward + transposed, once each
    np.testing.assert_allclose(outs[0], outs[1])


def test_truncated_sweeps_compile_once_across_solves_and_fields() -> None:
    _check_with_cold_jax(_check_truncated_compile_count)


def _check_truncated_compile_count() -> None:
    from dkx.solve_structured import _solve_tier1_truncated, _truncated_sweeps

    op = _ramped_pas_op()
    rhs = jnp.asarray(np.random.default_rng(1).standard_normal((op.total_size, 1)))
    assert _truncated_sweeps._cache_size() == 0
    first = _solve_tier1_truncated(op, rhs, keep=2, tol=1e-10, atol=0.0)
    assert _truncated_sweeps._cache_size() == 1
    other = replace(op, dphi_hat_dpsi_hat=op.dphi_hat_dpsi_hat + 0.25)  # another field: same layout
    second = _solve_tier1_truncated(other, 2.0 * rhs, keep=2, tol=1e-10, atol=0.0)
    assert _truncated_sweeps._cache_size() == 1
    np.testing.assert_allclose(np.asarray(second.x), 2.0 * np.asarray(first.x), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("method,deck", [("block_tridiagonal", "pas_1species_PAS_noEr_tiny_scheme1"),
                                         ("gmres", "multispecies_quick_2species_FPCollisions_noEr")])
def test_differentiable_solve_has_no_host_callback_and_matches_finite_difference(method, deck):
    op0 = _load_op(deck)
    w = jnp.asarray(np.random.default_rng(5).standard_normal(op0.total_size))

    def loss(scale):
        op = replace(op0, t_hat=op0.t_hat * scale)
        return jnp.dot(w, solve(op, op.rhs(), method=method, tol=1e-12, differentiable=True, emit=None).x)

    assert "callback" not in str(jax.make_jaxpr(jax.grad(loss))(1.0))
    gradient = float(jax.jit(jax.grad(loss))(1.0))
    h = 1e-5
    np.testing.assert_allclose(gradient, float((loss(1 + h) - loss(1 - h)) / (2 * h)), rtol=1e-5)
    np.testing.assert_allclose(float(jax.jit(loss)(1.0)), float(loss(1.0)), rtol=1e-12)
