"""Solver policy for a :class:`KineticOperator`.

Given the drift-kinetic operator (:mod:`dkx.drift_kinetic`) and one or more
right-hand sides, select a supported route and verify its original equations.

The three routes are named as a case file's ``[solver] method`` names them:
``structured_direct``, ``recycled_krylov``, ``sparse_direct_referee``.  Code
identifiers in this module retain the former numbering. ``tier1`` refers to
structured direct, ``tier2`` to recycled Krylov, and ``tier3`` to sparse direct.

Structured direct (``solvax.direct`` block Thomas over Legendre modes)
    Available when :meth:`KineticOperator.to_block_tridiagonal` succeeds (the
    DKES-trajectory / pitch-angle-scattering family: streaming+mirror couple
    L±1, ExB and PAS are diagonal in L, no Er xDot/xiDot L±2 terms, no
    Fokker-Planck (species,x) coupling).  For that family the (species, x)
    axes are independent in the f-block. With ``constraintScheme=2``, the
    bordered source and constraint rows are diagonal over (species, x), so the full system splits into ``n_species * n_x`` independent
    block-tridiagonal systems of ``n_xi`` dense (Ntheta*Nzeta) blocks with a
    rank-one border each.  The border is absorbed exactly with the rank-one
    trick ``A~ = A + gamma B C`` (algebraically exact for any ``gamma != 0``,
    inherited from the retired probing-based RHSMode=3 solver POC) and
    the batch is solved by ``vmap``-ed ``solvax.block_thomas_factor`` /
    ``block_thomas_solve``.  Multi-RHS shares one elimination.
    Full Fokker-Planck and improved Sugama decks of the same trajectory
    family take the speed-coupled form of this route
    (:mod:`dkx.structured_direct`): one chain whose blocks couple every
    (species, x) pair, taken by ``auto`` when it fits the memory budget and
    its flop cap.

Recycled Krylov - preconditioned, with subspace recycling (``solvax.krylov.gcrot``)
    Matrix-free FGMRES+recycling on :meth:`KineticOperator.apply`,
    right-preconditioned by an exact structured direct solve of the
    SFINCS-simplified coarse operator (the Fortran ``preconditionerOptions``
    idiom): ``preconditioner_species=1`` (self-collisions only) and
    ``preconditioner_x=1`` (x-diagonal collisions) reduce Fokker-Planck to a
    PAS-like L-diagonal coefficient; the Er L±2 terms are dropped, which is
    Fortran's ``preconditioner_xi=1`` applied unconditionally.  The bordered
    constraint rows are eliminated exactly through
    ``solvax.operators.schur_projected_precond``.  The recycle pair (C, U) is
    returned for warm-starting continuation (Er scans, Newton steps); where its
    dense bands exceed RAM it eliminates a generated operator instead.  The
    preconditioner itself, its pins and the routing between its three storage
    policies live in :mod:`dkx.coarse_precond`.

Sparse direct - host fallback and cross-check (``solvax.native.SpluFactorization``)
    Assembles the operator into CSR and factors it on the host; small operators
    may instead use column sampling, limited by ``max_dense_size``. SuperLU remains
    the default; the optional MUMPS adapter is an explicit experimental choice.
    Eager grad/jvp run its solves as host callbacks; prints a one-line notice. Used on
    explicit request (``method="direct"``) or when recycled Krylov breaches
    its iteration cap under ``method="auto"``.

Differentiability: full-state structured and recycled Krylov routes use
``solvax.implicit.linear_solve`` when ``differentiable=True``. Full-factor
structured solves reuse factors for the transpose. Generated full recovery
retains Schur factors and refines with the original action when its storage
estimate fits the budget; otherwise it uses the generated RHS map's pullback,
including its setup. Partial generated
recovery retains its reduced-system derivative, with one in-graph defect
correction when the retained rows miss ``tol``. Sparse direct differentiates
eagerly: its host solves sit in ``custom_linear_solve``.

Full-state implicit routes refine each forward/transpose solve with defect
corrections against their original physical actions and admit it by the size
of the last correction and a conditioning cap. Unless ``check_adjoint=False``,
a solve whose error estimate stays above ``max(tol, 32 eps)`` returns NaN,
traced, so the solve stays jit-compilable; ``record_adjoint=True`` also records bounded
:class:`AdjointDiagnostics` through a host callback. Padded coordinates cannot
enlarge the generated full route's physical adjoint tolerance.

Fortran correspondence: ``solver.F90`` (KSP setup / preconditioner matrix
``whichMatrix=0``), ``preconditioner.F90`` (the ``preconditioner_*`` knobs),
and the PETSc ``Pmat`` idiom of production SFINCS.
"""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any, Callable

# The JAX backend is imported below; dkx/runtime.py explains why this is here.
from .runtime import configure as _configure_runtime

_configure_runtime()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from dkx import require_float64  # noqa: E402
from dkx.coarse_precond import (  # noqa: E402
    _require_solvax,
    build_coarse_preconditioner,
)
from dkx.drift_kinetic import KineticOperator  # noqa: E402
from dkx.structured_direct import (  # noqa: E402,F401  (re-exported: dkx.solve API)
    _TIER1_BUDGET_ENV,
    _TIER1_BUDGET_GB_DEFAULT,
    _TIER1_KEEP_LOWEST_DEFAULT,
    _keep_lowest,
    CoupledSolver,
    _coupled_route_fits,
    _is_traced,
    _parity_reducible,
    _resolve_subsystem_batch,
    _rhs_confined_to_lowest_blocks,
    _tier1_budget_bytes,
    _truncation_supported,
    _uniform_nxi_for_x,
    build_coupled_solver,
    coupled_available,
    coupled_flops,
    coupled_peak_memory_bytes,
    tier1_available,
    tier1_full_band_bytes,
    tier1_peak_memory_bytes,
    tier1_truncated_peak_memory_bytes,
    tier1_truncated_subsystem_width,
)

from dkx.solve_common import (  # noqa: E402,F401  (re-exported: dkx.solve API)
    AdjointDiagnostics,
    DEFAULT_ADJOINT_RESIDUAL_FACTOR,
    SolveResidualRecord,
    SolveResult,
    _AUTO_RESTART_PROBE,
    _admit,
    _as_columns,
    _converged_flag,
    _krylov_basis_budget_bytes,
)
from dkx.solve_structured import (  # noqa: E402,F401  (re-exported: dkx.solve API)
    Tier1Solver,
    _generated_full_factor_bytes,
    _parity_sectors,
    _solve_generated_full,
    _solve_tier1,
    _solve_tier1_truncated,
    build_structured_solver,
    build_tier1_solver,
    tier1_truncated_tail_blocks,
)
from dkx.solve_direct import (  # noqa: E402,F401  (re-exported: dkx.solve API)
    DirectFactors,
    _solve_tier3,
    materialize_csr,
    materialize_dense,
)
from dkx.solve_krylov import (  # noqa: E402,F401  (re-exported: dkx.solve API)
    _auto_preconditioner,
    _escalate_after_tier2_stall,
    _resolve_preconditioner,
    _solve_tier2,
    build_tier2_preconditioner,
)

__all__ = [
    "DirectFactors",
    "SolveResult",
    "Tier1Solver",
    "auto_solve_peak_memory_bytes",
    "build_coarse_preconditioner",
    "build_tier1_solver",
    "build_tier2_preconditioner",
    "materialize_csr",
    "materialize_dense",
    "solve",
    "tier1_available",
    "tier1_full_band_bytes",
    "tier1_peak_memory_bytes",
    "tier1_truncated_peak_memory_bytes",
    "tier1_truncated_subsystem_width",
    "tier1_truncated_tail_blocks",
]

# Route lines mark the start of each compile and solve phase; flushed so they
# appear while a cold compile runs, not after it.
_print_flushed = functools.partial(print, flush=True)


# =============================================================================
# The auto-policy entry point
# =============================================================================


def _auto_route_structural(
    op: KineticOperator,
    budget_gb: float | None = None,
    keep_lowest: int | None = _TIER1_KEEP_LOWEST_DEFAULT,
) -> str:
    """The ``method="auto"`` structured route decided from operator structure.

    The RHS-free twin of :func:`_auto_route`, for callers that must predict the
    route without a right-hand side (the memory model behind
    :func:`auto_solve_peak_memory_bytes` and the batched-scan chunk sizing in
    :mod:`dkx.batch`).  The one RHS-dependent check -
    :func:`_rhs_confined_to_lowest_blocks` - is replaced by the structural
    RHSMode 1/2/3 guarantee (drives on ``l <= 2``, moments on ``l <= 3``), exactly
    the fallback :func:`_auto_route` itself uses when the RHS is traced.  Any
    change to the routing conditions must be applied to both functions.

    Returns ``"block_tridiagonal"``, ``"block_tridiagonal_truncated"``, or
    ``"gmres"``.
    """
    ok, _reason = tier1_available(op)
    if not ok:
        return "block_tridiagonal" if _coupled_route_fits(op, budget_gb) else "gmres"
    budget_bytes, _ = _tier1_budget_bytes(budget_gb)
    keep = _keep_lowest(op, keep_lowest)
    sup_ok, _sup_reason = _truncation_supported(op, keep)
    if _uniform_nxi_for_x(op) and tier1_peak_memory_bytes(op) <= budget_bytes:
        return "block_tridiagonal"
    if sup_ok and int(op.rhs_mode) in (1, 2, 3):
        return "block_tridiagonal_truncated"
    return "gmres"

def _moments_take_truncated(op: KineticOperator, keep: int, moments_only: bool, supported: bool) -> bool:
    """Whether a caller that reads only the written moments takes the truncated
    route although the full bands fit.

    The lowest ``keep`` Legendre blocks carry every RHSMode 1/2/3 drive and
    every written moment (:func:`dkx.structured_direct._keep_lowest`), and the
    truncated elimination returns exactly those blocks. With ``keep == Nxi`` it
    would recover the whole state at a higher cost than the full bands, and with
    fewer blocks than the default it would drop part of a moment (``L = 3`` of
    the RHSMode 1 momentum flux). It is taken only where its chains are half
    size (:func:`_parity_reducible`): with full-size chains it saves memory but not time (19 x 31 x 48 x 5 with
    ``E_r``: 29 to 34 s against 18 to 20 s for the full bands).
    """
    return (moments_only and supported and _keep_lowest(op, None) <= keep < op.n_xi
            and int(op.rhs_mode) in (1, 2, 3) and _parity_reducible(op))


def auto_solve_peak_memory_bytes(
    op: KineticOperator,
    budget_gb: float | None = None,
    keep_lowest: int | None = _TIER1_KEEP_LOWEST_DEFAULT,
) -> float:
    """Peak-memory estimate of the solve ``method="auto"`` would run on ``op``.

    Follows the auto-router's own decision (:func:`_auto_route_structural`) so
    the estimate models the kernel that actually executes: a solve that routes
    to the truncated block-Thomas kernel is charged its truncated working set
    (:func:`tier1_truncated_peak_memory_bytes`) - the full Legendre bands are
    never allocated on that route, and charging their factorization peak
    overstates a ramped or budget-forced production solve by ~46x.  The
    full-band route keeps the factorization peak
    (:func:`tier1_peak_memory_bytes`); the recycled Krylov GCROT fallback keeps
    it too, as a deliberately conservative stand-in (its matvec working set is
    smaller, but it has no validated model of its own).
    """
    route = _auto_route_structural(op, budget_gb, keep_lowest)
    if route == "block_tridiagonal" and not tier1_available(op)[0]:
        return coupled_peak_memory_bytes(op)
    if route == "block_tridiagonal_truncated":
        peak = tier1_truncated_peak_memory_bytes(op, keep_lowest=keep_lowest)
        # Full-state AD can retain Schur factors across primal/transpose calls.
        # Include that optional state in batch sizing even for forward callers.
        if _keep_lowest(op, keep_lowest) >= op.n_xi:
            peak += 2 * _generated_full_factor_bytes(op)
        return peak
    return tier1_peak_memory_bytes(op)

def _auto_route(
    op: KineticOperator,
    rhs2d: jnp.ndarray,
    budget_gb: float | None,
    keep_lowest: int | None,
    subsystem_batch: int | str = "auto",
    emit: Callable[[str], None] | None = _print_flushed,
    moments_only: bool = False,
) -> str:
    """Pick the route for ``method="auto"`` and print a Fortran-style one-liner.

    Structural changes to the routing conditions here must be mirrored in
    :func:`_auto_route_structural` (the RHS-free twin used by the memory
    model).
    """
    ok, _reason = tier1_available(op)
    if not ok:
        if _coupled_route_fits(op, budget_gb, int(rhs2d.shape[1])):
            if emit is not None:
                emit(
                    "[dkx.solve] structured direct route: speed-coupled block "
                    f"elimination over L; peak estimate "
                    f"{coupled_peak_memory_bytes(op) / 2.0**30:.2f} GB, "
                    f"{coupled_flops(op) / 1e9:.0f} GFlop."
                )
            return "block_tridiagonal"
        if emit is not None:
            emit(f"[dkx.solve] recycled Krylov route: {_reason.rstrip('.')}.")
        return "gmres"

    peak = tier1_peak_memory_bytes(op)
    bands = tier1_full_band_bytes(op)
    budget_bytes, budget_gb_val = _tier1_budget_bytes(budget_gb)
    peak_gb = peak / 2.0**30
    uniform = _uniform_nxi_for_x(op)
    keep = _keep_lowest(op, keep_lowest)
    sup_ok, sup_reason = _truncation_supported(op, keep)

    def rhs_valid() -> bool:
        # Under trace the RHS support is unreadable; trust the structural RHSMode
        # 1/2/3 guarantee (drives on l <= 2, moments on l <= 3).
        rhs_ok = _rhs_confined_to_lowest_blocks(op, rhs2d, keep)
        return rhs_ok if rhs_ok is not None else (int(op.rhs_mode) in (1, 2, 3))

    moments = (_moments_take_truncated(op, keep, moments_only, sup_ok) and rhs_valid()
               and _parity_sectors(op, rhs2d) == (-1,))
    if uniform and peak <= budget_bytes and not moments:
        if emit is not None:
            emit(
                f"[dkx.solve] structured direct route: full factorization; "
                f"peak estimate {peak_gb:.2f} GB <= budget {budget_gb_val:.1f} GB "
                f"(bands {bands / 2.0**30:.2f} GB x2.5)."
            )
        return "block_tridiagonal"

    if sup_ok and rhs_valid():
        because = (
            "the caller reads only the moments"
            if moments
            else "non-uniform Nxi_for_x (per-subsystem n_blocks = Nxi_for_x[ix]; "
            "the full bands do not support the ramp)"
            if not uniform
            else f"peak estimate {peak_gb:.2f} GB > budget {budget_gb_val:.1f} GB "
            f"(bands {bands / 2.0**30:.2f} GB x2.5)"
        )
        width = _resolve_subsystem_batch(op, subsystem_batch, keep)
        n_sub = max(1, int(op.n_species) * int(op.n_x))
        trunc_gb = (
            tier1_truncated_peak_memory_bytes(op, keep, subsystem_batch=width) / 2.0**30
        )
        if emit is not None:
            emit(
                f"[dkx.solve] memory-bounded structured direct route: "
                f"truncated block-Thomas (keep_lowest={keep}); {because}, "
                f"solving the lowest {keep} Legendre blocks "
                f"with subsystem batch width {width} of {n_sub} "
                f"(working-set estimate {trunc_gb:.2f} GB)."
            )
        return "block_tridiagonal_truncated"

    why = sup_reason if not sup_ok else "RHS/output needs Legendre modes l >= keep"
    blocker = (
        "non-uniform Nxi_for_x rules out the full bands"
        if not uniform
        else f"full-band estimate {peak_gb:.2f} GB > budget {budget_gb_val:.1f} GB"
    )
    if emit is not None:
        emit(
            f"[dkx.solve] structured direct route unavailable: {blocker} and "
            f"truncation is invalid ({why}); using the recycled Krylov solve."
        )
    return "gmres"

def _cpu_device_or_none() -> "jax.Device | None":
    """The first host-CPU device, or ``None`` when the CPU backend is absent
    (e.g. ``JAX_PLATFORMS=cuda`` initializes only the CUDA platform)."""
    try:
        return jax.local_devices(backend="cpu")[0]
    except RuntimeError:
        return None

def _single_device_of(arr: jnp.ndarray) -> "jax.Device | None":
    """The unique device holding ``arr``, or ``None`` (sharded/unknown)."""
    try:
        devices = arr.devices()
    except Exception:
        return None
    if len(devices) != 1:
        return None
    return next(iter(devices))

def _resolve_solve_device(
    device: "str | jax.Device | None",
    chosen: str,
    op: KineticOperator,
    traced: bool,
) -> "jax.Device | None":
    """Map the ``solve(device=...)`` knob to a target device (or ``None``).

    ``None`` means "stay put" (no array movement).  Under jit/grad tracing the
    knob is inert: arrays cannot be moved mid-trace, and the enclosing ``jit``
    already pinned the computation's devices.
    """
    if traced or chosen == "direct":  # sparse direct is a host solve already
        return None
    if device is None:
        device = "auto"
    if isinstance(device, jax.Device):
        return device
    device = str(device).strip().lower()
    if device in ("auto", "default"):
        return None
    backend = jax.default_backend()
    if device == "cpu":
        if backend == "cpu":
            return None
        cpu = _cpu_device_or_none()
        if cpu is None:
            raise ValueError(
                "solve(device='cpu') requested but no CPU backend is available "
                "(JAX_PLATFORMS excludes 'cpu'?)."
            )
        return cpu
    if device in ("gpu", "cuda", "tpu", "accelerator"):
        if backend == "cpu":
            raise ValueError(
                f"solve(device={device!r}) requested but the default JAX backend is CPU "
                "(no accelerator available)."
            )
        return None
    raise ValueError(
        f"unknown solve device {device!r}; expected 'auto', 'default', 'cpu', "
        "'gpu', or a jax.Device"
    )

def solve(
    op: KineticOperator,
    rhs: jnp.ndarray,
    *,
    method: str = "auto",
    tol: float = 1e-10,
    atol: float = 0.0,
    x0: jnp.ndarray | None = None,
    recycle: tuple[jnp.ndarray, jnp.ndarray] | None = None,
    differentiable: bool = False,
    check_adjoint: bool = True,
    record_adjoint: bool = False,
    adjoint_residual_factor: float = DEFAULT_ADJOINT_RESIDUAL_FACTOR,
    use_preconditioner: bool = True,
    preconditioner: str | None = None,
    drop_l_coupling_in_precond: bool = False,
    restart: int | None = None,
    recycle_dim: int = 8,
    max_restarts: int = 200,
    max_dense_size: int = 8192,
    krylov_memory_budget_gb: float | None = None,
    tier1_memory_budget_gb: float | None = None,
    direct_backend: str | None = None,
    direct_memory_budget_gb: float | None = None,
    direct_out_of_core: bool = False,
    tier1_keep_lowest: int | None = _TIER1_KEEP_LOWEST_DEFAULT,
    subsystem_batch: int | str = "auto",
    tier1_adjoint_window: int | None = None,
    device: str | jax.Device | None = None,
    emit: Callable[[str], None] | None = _print_flushed,
    precond: tuple[Callable, Callable] | None = None,
    factors: Any = None,
    transpose: bool = False,
    outputs: str = "state",
) -> SolveResult:
    """Solve ``K x = rhs`` with the selected solver policy.

    Policy (``method="auto"``):

    1. **structured direct** (``"block_tridiagonal"``) when
       :func:`tier1_available` - PAS/DKES family, exact direct solve,
       multi-RHS in one elimination;
    2. **recycled Krylov** (``"gmres"``) otherwise - GCROT-recycled FGMRES on
       the matrix-free operator, right-preconditioned by an exact structured
       direct solve of the Fortran-style simplified coarse operator;
    3. **sparse direct** (``"direct"``) on explicit request, or automatically
       when recycled Krylov breaches its iteration cap - host factorization of
       the materialized matrix, loud. SuperLU is the
       default; MUMPS is an explicit experimental option.

    Args:
        op: the kinetic operator (:class:`dkx.drift_kinetic.KineticOperator`).
        rhs: right-hand side(s), ``(total_size,)`` or ``(total_size, n_rhs)``
            - e.g. columns of :meth:`KineticOperator.rhs` for RHSMode 2/3.
        method: ``"auto"`` | ``"block_tridiagonal"`` | ``"gmres"`` |
            ``"direct"``.  Explicit route requests raise if unsupported.
        tol: relative residual tolerance (on ``||rhs||``, per column). A
            column is converged when ``||r|| <= max(atol, tol ||b||)``.
            Eager full-state direct solves can also accept a residual inside
            the rounding floor if a defect solve estimates a relative state
            correction of at most ``max(tol, 32 eps)``.
        atol: absolute residual floor.
        x0: warm-start solution (recycled Krylov), same shape as ``rhs``.
        recycle: GCROT recycle pair from a previous :class:`SolveResult`
            (recycled Krylov continuation warm start).
        differentiable: wrap the solution in
            ``solvax.implicit.linear_solve`` so ``jax.grad`` flows through
            (full-state structured and recycled Krylov; sparse direct
            differentiates eagerly whenever its inputs are traced, holds every
            solve to ``tol`` itself and returns NaN on a miss, so
            ``check_adjoint`` does not apply).
            Generated full recovery builds its transpose from the generated
            RHS pullback; partial recovery retains the reduced-system derivative.
        check_adjoint: (differentiable routes, default on) refine the forward
            and the adjoint (transposed) solve with two to four defect
            corrections ``A dx = b - A x`` from the route's own factors or
            preconditioner, and return NaN, in-graph, for a column whose last
            correction is unconverged or above ``factor * max(tol, 32 eps)
            ||x||``, or whose ``||A|| ||x||`` exceeds ``||b|| / (32 eps)``. A residual bounds nothing on an ill-conditioned system:
            an adjoint can meet ``tol ||g||`` and give a wrong gradient, or sit
            at its rounding floor and be exact. Partial truncated recovery
            keeps the residual test on the rows its retained blocks fix.
            ``False`` skips the check and the refinement.
        record_adjoint: (default off) also record those residuals in
            :attr:`SolveResult.adjoint`, which costs a host callback per
            solve.
        adjoint_residual_factor: how far over its bound a differentiable
            solve may land before ``check_adjoint`` calls it a failure
            (default 1): the admitted relative correction is ``factor *
            max(tol, 32 eps)`` (on partial truncated recovery, the residual
            limit under ``tol``). Raising the factor is an explicit
            relaxation, not an observable-accuracy certificate.


    Operators with a truncated Legendre resolution (non-uniform ``Nxi_for_x``)
    are structurally singular in the rectangular state layout: the truncated
    DOFs are exact zero rows of :meth:`KineticOperator.apply` (Fortran v3
    never carries them - packed indexing in ``indices.F90``).  The recycled
    Krylov and sparse direct routes therefore solve the *pinned* system
    ``(A M + I - M) x = rhs`` with ``M`` the active-DOF projector
    (:meth:`KineticOperator.active_dof_mask`): it is nonsingular, agrees with
    ``A`` on the physical subspace, and forces
    ``x = rhs = 0`` on the truncated DOFs, so solutions, residuals, and
    implicit-function-theorem gradients all match the packed Fortran system.
    The truncated structured direct kernel is consistent with the same
    pinning: it eliminates each closed (species, x) subsystem with its own
    ``n_blocks = Nxi_for_x[ix]`` (exactly the packed Fortran system) and
    zero-pads everything above, so ramped PAS/DKES decks route through it;
    only the full structured direct factorization requires uniform
    ``Nxi_for_x``.
        use_preconditioner: recycled-Krylov preconditioner on/off (legacy
            boolean; a non-``None`` ``preconditioner`` overrides it).
        preconditioner: recycled-Krylov preconditioner. Options follow.

            ``"coarse"``
                the classical one (:func:`build_coarse_preconditioner`): an
                exact batched block-Thomas factorization of the
                SFINCS-simplified operator, with dense ``Ntheta*Nzeta``
                blocks.  ``O(Nxi Nspecies Nx (Ntheta Nzeta)**3)`` time and
                ``O(Nxi Nspecies Nx (Ntheta Nzeta)**2)`` memory *per solve*.
            ``"sparse"``
                the same simplified operator, inverted *exactly* but in a
                fill-reducing elimination order
                (:mod:`dkx.sparse_precond`): the angular blocks carry the 3- or
                5-point ``createGrids.F90`` stencils, and eliminating ``L``
                first is what fills them in, so ``dkx`` assembles the operator
                in CSR and factors it with host SuperLU - which is what the
                Fortran reference does with MUMPS.  Same map as ``"coarse"`` to
                factorization round-off; it cannot run with traced operator
                leaves, since the assembly reads values on the host.
            ``"none"``
                unpreconditioned GCROT.

            ``"coupled"``
                the speed-coupled elimination of
                :mod:`dkx.structured_direct`, exact at ``l < 2`` and
                ``(species, x)``-diagonal in the tail, for Fokker-Planck and
                Sugama decks (``E_r``/drift ``l +- 2`` terms left out).

            ``"sparse_triangle"``
                sparse LU with the self-species collision operator's upper
                speed triangle retained. Same map as ``"coarse_triangle"``;
                reads each existing sparse factor once by back-substitution.

            ``None`` (the default) keeps the historical behaviour selected by
            ``use_preconditioner``, so nothing changes silently.  A
            preconditioner changes the iteration count and runtime while
            leaving the equation unchanged.
        drop_l_coupling_in_precond: sever the L±1 coupling in the coarse
            operator.  Not Fortran's ``preconditioner_xi``, which drops L±2,
            and expensive; see :func:`dkx.coarse_precond.build_coarse_preconditioner`.
        restart: FGMRES cycle size ``m``. ``None`` (the default) selects the
            memory-aware policy: cycles of 30. A host-controlled,
            non-differentiable ``method="auto"`` solve with freshly built
            factors runs five of them, then two cycles of 100, then continues
            from its iterate at the longest restart, at most 1,000 and at most
            ``total_size``, whose
            GCROT basis fits ``krylov_memory_budget_gb``. The coupled
            preconditioner keeps both the Arnoldi and preconditioned bases.
            Its GPU budget also covers XLA workspace copies.
            Probe and wide cycles together use at most ``30 * max_restarts``
            inner steps per RHS (the remainder rounded down to whole wide
            cycles), and the escalation ladder's larger-budget rung uses the
            same wide restart. An integer fixes the cycle size everywhere;
            explicit methods, traced and differentiable solves and
            caller-supplied preconditioners always use a fixed size.
        recycle_dim: GCROT recycle directions ``k``.
        max_restarts: recycled-Krylov outer-cycle cap (what makes ``auto``
            fall through to the sparse direct route).
        max_dense_size: sparse direct materialization guard.
        krylov_memory_budget_gb: memory (GB, ``2**30`` bytes) the widened
            FGMRES basis of the ``restart=None`` policy may take. ``None`` reads
            the ``DKX_KRYLOV_MEMORY_BUDGET_GB`` environment variable, else a
            quarter of the memory available when the solve widens (256 MiB
            where available memory cannot be read). With automatic
            preconditioner selection this value also caps the coupled peak
            estimate for the initial restart. On a GPU, available memory
            refers to the JAX allocator pool on the selected device.
        tier1_memory_budget_gb: budget (GB) above which ``method="auto"``
            prefers the memory-lean truncated structured direct kernel over
            the full-band factorization.  ``None`` reads the ``DKX_TIER1_MEMORY_BUDGET_GB``
            environment variable, else the 8 GB default.  The full-band peak is
            estimated by :func:`tier1_peak_memory_bytes`.
        direct_backend: sparse-direct factor backend. ``None`` preserves the
            released default, SuperLU; ``"mumps"`` explicitly selects the
            optional SOLVAX MUMPS adapter. Stored factors retain their backend.
        direct_memory_budget_gb: process budget for an explicit MUMPS backend.
            DKX subtracts measured current process RSS (or a conservative
            process high-water fallback), projected COO, RHS-shaped buffers and
            runtime headroom, intersects that remainder with current host
            availability, and passes only the result to MUMPS. Ignored by SuperLU.
        direct_out_of_core: MUMPS only: keep the factors on disk (see
            :class:`dkx.api.SolverOptions`); admission uses MUMPS's out-of-core
            memory estimate.
        tier1_keep_lowest: number of Legendre blocks the truncated structured
            direct kernel computes exactly (default ``None``: 4 for RHSMode 1, whose
            vm momentum flux reads ``l = 3``, and 3 otherwise; see
            :func:`dkx.structured_direct._keep_lowest`).
        subsystem_batch: how many of the ``B = n_species * n_x`` independent
            (species, x) subsystems the truncated structured direct kernel
            eliminates concurrently.  ``"auto"`` (default) is backend-aware: width 1 on
            the CPU backend (XLA:CPU runs batched LAPACK factor/solve calls
            serially per batch element, so wider sweeps measure
            neutral-to-slower - see :func:`_resolve_subsystem_batch`), and on
            accelerators the widest width whose modeled footprint
            (:func:`tier1_truncated_peak_memory_bytes`) fits the memory
            budget (:func:`tier1_truncated_subsystem_width`).  An integer
            fixes the width (clamped to ``[1, B]``; 1 is the fully serial
            minimum-memory sweep).  Any width computes identical
            per-subsystem arithmetic - the knob trades memory for batched
            parallel work.  Ignored by the non-truncated routes.
        tier1_adjoint_window: opt-in bounded reverse mode for the truncated
            structured direct kernel.  ``None`` (default)
            keeps the taped gradient - bit-identical behavior to previous
            releases.  An integer ``w`` selects solvax's structure-preserving
            custom VJP: ``jax.grad`` through the truncated solve then runs at
            ``O((keep + w) m^2)`` memory per (species, x) subsystem instead of
            taping the full ``Nxi`` sweep, with an exact right-hand-side
            gradient and ``O(rho^{2w})`` coefficient-gradient error;
            ``w >= Nxi`` reproduces the taped gradient exactly.

            **Reverse mode only.**  The bounded path is a ``jax.custom_vjp``,
            and JAX cannot push forward-mode autodiff through one, so
            ``jax.jacfwd`` and ``jax.jvp`` over a solve that sets this option
            raise ``TypeError: can't apply forward-mode autodiff (jvp) to a
            custom_vjp function`` rather than falling back.  That matters here
            because :func:`dkx.sensitivity.jvp_flux` is forward mode: a
            sensitivity study that mixes the two must leave
            ``tier1_adjoint_window=None`` on the forward-mode calls.  Choosing
            the window is therefore a per-call-site decision, not a global
            switch.  See :func:`_solve_tier1_truncated`.
        device: where to run the solve.  ``"cpu"``/``"gpu"`` force a backend
            and a ``jax.Device`` pins the solve to that device: inputs are
            moved with ``jax.device_put`` and the solution is returned on
            the device that held ``rhs``.  ``"auto"`` (the default) and
            ``"default"`` leave placement alone: the GPU won every measured
            size (docs/benchmarks/performance.md).  Under
            ``jit``/``grad`` tracing the knob is inert (arrays cannot move
            mid-trace), so jitted callers are unaffected.
        emit: route-status sink. The default prints one physical route
            description; ``None`` suppresses routine route presentation while
            retaining exceptions and convergence failures.
        factors: a factorization a previous solve of this operator returned in
            :attr:`SolveResult.factors` --- a :class:`Tier1Solver` on the
            structured direct route, a :class:`DirectFactors` on the sparse
            one.  The route then skips building one and the solve is a
            triangular substitution, which is what makes a transport matrix,
            an adjoint and a line search cost solves rather than
            factorizations.  Only the two direct routes take it; the recycled
            Krylov route's reusable object is its preconditioner
            (``precond``), which is a different thing and is reused on
            different terms.

            Factors of a *different* operator are accepted deliberately: they
            are then an approximate inverse, and the route corrects the defect
            against the operator actually passed in.  What makes that bounded
            rather than a gamble is the check that follows: the original
            residual is recomputed, and a solve that misses its tolerance
            factorizes once and repeats, at a cost of one factorization and a
            few applies.  Stale factors have been measured to cost a Krylov
            solve 6,000 iterations before it gave up
            (2026-09-07 recycling-and-preconditioner-reuse study);
            this route cannot, because it never iterates.  Reuse across
            operators is a host decision --- nothing here refreshes on its own,
            and no default changes.
        outputs: what the caller reads from the result. ``"state"`` (default)
            is the whole solution vector and leaves every route as it was.
            ``"moments"`` declares that only the written moments are read
            (fluxes, flows, the bootstrap current, the transport matrix), all
            of which live on the lowest Legendre blocks: ``method="auto"``
            then takes the truncated structured direct route also when the
            full bands fit, wherever that route is valid and eliminates
            half-size chains (a stellarator-symmetric deck without ``E_r``, on
            concrete inputs), and the returned vector is zero above the
            retained blocks. It never changes an explicitly requested
            ``method``, a solve with stored ``factors``, one with
            ``tier1_keep_lowest = Nxi``, or a traced, transposed or
            differentiable solve.
        transpose: solve ``A^T x = rhs`` instead of ``A x = rhs``, on the two
            direct routes, from the same factors.  This is the adjoint of
            §5.2: with ``factors`` from the primal, a gradient's linear algebra
            is one substitution rather than a second factorization.  Not
            available with ``differentiable=True`` --- a differentiable solve
            builds its own transposed solve through
            ``solvax.implicit.linear_solve`` and the two must not be nested.

    Auto-policy structured routing (``method="auto"``, when
    :func:`tier1_available` is true):

    ================================  =============================================
    condition                         route
    ================================  =============================================
    uniform, peak estimate <= budget  full ``"block_tridiagonal"`` (any output
                                      mode, multi-RHS factor reuse)
    ramped Nxi_for_x or estimate >    ``"block_tridiagonal_truncated"`` when the
    budget                            truncation is valid (lowest ``keep`` blocks
                                      only, ~O(keep m^2) memory; ramps solved with
                                      per-subsystem ``n_blocks = Nxi_for_x[ix]``)
    …and truncation invalid           ``"gcrot"`` recycled Krylov, with a
                                      printed notice (high-l output the
                                      truncation cannot supply)
    ================================  =============================================

    "Truncation valid" means the operator admits the truncated kernel
    (:func:`_truncation_supported`) and the RHS support is confined to
    ``l < keep`` (:func:`_rhs_confined_to_lowest_blocks`; under jit/grad the
    structural ``rhs_mode in {1,2,3}`` guarantee is used).

    Returns:
        A :class:`SolveResult`; ``x`` matches the shape of ``rhs``.
    """
    _require_solvax()
    method = str(method).strip().lower()
    # "direct" and "iterative" are the names to reach for: they say what the
    # route does rather than how it is built.  The implementation names stay
    # accepted because the benchmarks and the solver trace speak them.
    method = {"iterative": "gmres"}.get(method, method)
    if method not in {
        "auto",
        "block_tridiagonal",
        "block_tridiagonal_truncated",
        "gmres",
        "direct",
    }:
        raise ValueError(
            f"unknown method {method!r}; use 'auto' (default), 'direct', or 'iterative'"
        )
    if outputs not in ("state", "moments"):
        raise ValueError(f"outputs must be 'state' or 'moments'; got {outputs!r}")
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError(f"tol must be finite and nonnegative; got {tol!r}")
    if not np.isfinite(atol) or atol < 0.0:
        raise ValueError(f"atol must be finite and nonnegative; got {atol!r}")
    if direct_backend is not None:
        direct_backend = str(direct_backend).strip().lower()
        if direct_backend not in {"superlu", "mumps"}:
            raise ValueError("direct_backend must be None, 'superlu', or 'mumps'")
    auto_restart = restart is None
    if auto_restart:
        restart = _AUTO_RESTART_PROBE
    elif isinstance(restart, (bool, np.bool_)) or int(restart) != restart or restart < 1:
        raise ValueError(f"restart must be None or a positive integer; got {restart!r}")
    restart = int(restart)
    if krylov_memory_budget_gb is not None:
        _krylov_basis_budget_bytes(krylov_memory_budget_gb)  # validate early
    if direct_memory_budget_gb is not None:
        if (isinstance(direct_memory_budget_gb, (bool, np.bool_))
                or not np.isfinite(direct_memory_budget_gb)
                or direct_memory_budget_gb <= 0.0):
            raise ValueError("direct_memory_budget_gb must be finite and positive")
    if method == "block_tridiagonal_truncated":
        ok, reason = tier1_available(op)
        if not ok:
            raise NotImplementedError(
                f"truncated structured direct route unavailable: {reason}"
            )
        keep = _keep_lowest(op, tier1_keep_lowest)
        sup_ok, sup_reason = _truncation_supported(op, keep)
        if not sup_ok:
            raise NotImplementedError(
                f"truncated structured direct route unavailable: {sup_reason}"
            )
    if transpose and differentiable:
        raise ValueError(
            "transpose=True is the explicit adjoint on stored factors; a "
            "differentiable solve already builds its own transposed solve, so "
            "pass one or the other"
        )
    if (factors is not None or transpose) and method in {"gmres", "iterative"}:
        raise ValueError(
            "stored factors and the explicit transpose belong to the direct "
            "routes; the recycled Krylov route reuses a preconditioner "
            "instead (precond=)"
        )
    require_float64()
    rhs2d, squeeze = _as_columns(rhs)
    if rhs2d.shape[0] != op.total_size:
        raise ValueError(
            f"rhs has {rhs2d.shape[0]} rows; operator expects {op.total_size}"
        )

    chosen = method
    if method == "auto" and factors is not None:
        # A factorization in hand names its own route: the policy that would
        # otherwise choose one cannot pick a route that then ignores it.
        chosen = (
            "block_tridiagonal"
            if isinstance(factors, (Tier1Solver, CoupledSolver))
            else "direct"
        )
    elif method == "auto":
        chosen = _auto_route(
            op,
            rhs2d,
            tier1_memory_budget_gb,
            tier1_keep_lowest,
            subsystem_batch,
            emit,
            # The truncated elimination has no transposed or recorded adjoint solve.
            moments_only=outputs == "moments" and not (transpose or differentiable),
        )
    if method != "auto":
        route_reason = f"requested method {method!r}"
    elif factors is not None:
        route_reason = f"auto: reused the stored {chosen} factorization"
    elif chosen == "gmres":
        route_reason = "auto: " + (
            tier1_available(op)[1] or "no structured direct route fits the memory budget"
        ) + "; recycled Krylov (gcrot)"
    elif chosen == "block_tridiagonal_truncated":
        # Only the moments rule picks this route when the full bands were available.
        bands_fit = (_uniform_nxi_for_x(op)
                     and tier1_peak_memory_bytes(op) <= _tier1_budget_bytes(tier1_memory_budget_gb)[0])
        route_reason = "auto: truncated block-Thomas direct solve (" + (
            "only the moments are read" if outputs == "moments" and bands_fit
            else "full bands do not fit or Nxi_for_x is ramped") + ")"
    else:
        route_reason = f"auto: {chosen} direct solve (operator is block-tridiagonal in Legendre index and fits the memory budget)"
    if factors is not None and not isinstance(
        factors, (Tier1Solver, CoupledSolver) if chosen == "block_tridiagonal" else DirectFactors
    ):
        raise TypeError(
            f"the {chosen!r} route factors a "
            f"{'Tier1Solver' if chosen == 'block_tridiagonal' else 'DirectFactors'}"
            f"; it was handed a {type(factors).__name__}"
        )
    if transpose and chosen not in ("block_tridiagonal", "direct"):
        raise NotImplementedError(
            f"the {chosen!r} route has no transposed solve on stored factors"
        )

    target_device = _resolve_solve_device(
        device, chosen, op, _is_traced(rhs2d, *jax.tree_util.tree_leaves(op))
    )
    home_device: jax.Device | None = None
    if target_device is not None:
        home = _single_device_of(rhs2d)
        if home is not None and home != target_device:
            home_device = home
            op = jax.device_put(op, target_device)
            rhs2d = jax.device_put(rhs2d, target_device)
            if x0 is not None:
                x0 = jax.device_put(x0, target_device)
            if recycle is not None:
                recycle = jax.device_put(recycle, target_device)

    if chosen in ("block_tridiagonal", "block_tridiagonal_truncated"):
        def solve_full():
            return _solve_tier1(
                op, rhs2d, tol=tol, atol=atol, differentiable=differentiable,
                check_adjoint=check_adjoint, adjoint_residual_factor=adjoint_residual_factor,
                record_adjoint=record_adjoint, factors=factors, transpose=transpose, emit=emit,
            )

        if chosen == "block_tridiagonal":
            result = solve_full()
        else:
            keep = _keep_lowest(op, tier1_keep_lowest)
            if differentiable and keep == op.n_xi:
                result = _solve_generated_full(
                    op, rhs2d, tol=tol, atol=atol, subsystem_batch=subsystem_batch,
                    adjoint_window=tier1_adjoint_window, check_adjoint=check_adjoint,
                    record_adjoint=record_adjoint,
                    adjoint_residual_factor=adjoint_residual_factor,
                    memory_budget_gb=tier1_memory_budget_gb,
                )
            else:
                result = _solve_tier1_truncated(
                    op, rhs2d, keep=keep, tol=tol, atol=atol,
                    subsystem_batch=subsystem_batch, adjoint_window=tier1_adjoint_window,
                    memory_budget_gb=tier1_memory_budget_gb,
                )
                # One defect correction before the dense Krylov fallback: at low
                # collisionality ||A|| ||x|| >> ||b|| leaves the elimination's
                # rounding just above tol. Rows l < keep-1 see only solved blocks,
                # so their residual is exact; row keep-1 belongs to the reduced system.
                # A full-state solve (keep == Nxi) corrects every row.
                cut = op.n_xi if keep == op.n_xi else keep - 1
                def low_residual(x):
                    r = rhs2d - jax.vmap(op.apply, 1, 1)(x)
                    f = r[: op.f_size].reshape(*op.f_shape, -1).at[:, :, cut:].set(0.0)
                    return r.at[: op.f_size].set(f.reshape(op.f_size, -1))
                def solve_defect(defect):
                    return _solve_tier1_truncated(
                        op, defect, keep=keep, tol=tol, atol=atol,
                        subsystem_batch=subsystem_batch, adjoint_window=tier1_adjoint_window,
                        memory_budget_gb=tier1_memory_budget_gb,
                    ).x
                def corrected(x):
                    return x + solve_defect(low_residual(x))
                x = result.x
                if differentiable:
                    # ``converged`` is blind under tracing: test, correct and
                    # guard in-graph, as the full-state routes do.
                    def admit(x, factor=1.0):
                        return _admit(x, low_residual(x), rhs2d, (tol, atol, factor))[0]
                    x = jax.lax.cond(jnp.all(admit(x)), lambda v: v, corrected, x)
                    if check_adjoint:
                        # A product, so the gradient is NaN too, not zero.
                        x = x * jnp.where(admit(x, adjoint_residual_factor), 1.0, jnp.nan)
                elif not result.converged:
                    x = corrected(x)
                if x is not result.x:
                    defect = low_residual(x)
                    res = jnp.linalg.norm(defect, axis=0)
                    correction = None
                    if not differentiable and keep == op.n_xi:
                        correction = lambda: solve_defect(defect)  # noqa: E731
                    converged = _converged_flag(
                        res, rhs2d, tol, atol, op, x, emit, correction=correction,
                    )
                    result = replace(result, x=x, residual_norms=res, converged=converged)
                if (method == "auto" and not differentiable and not result.converged
                        and _uniform_nxi_for_x(op)
                        and tier1_peak_memory_bytes(op) <= _tier1_budget_bytes(tier1_memory_budget_gb)[0]):
                    # The moments rule chose truncation although the full bands
                    # fit. They round less at low collisionality.
                    chosen = "block_tridiagonal"
                    route_reason = ("auto: full block-Thomas direct solve (the truncated "
                                    "solve for the moments missed the tolerance)")
                    if emit is not None:
                        emit(f"[dkx.solve] {route_reason}")
                    result = solve_full()
        if method == "auto" and not result.converged and not differentiable:
            # Structured elimination has no pivoting across blocks: on
            # near-singular systems (e.g. a nu_n=0 collisionless deck, whose
            # bordered constraint leaves the operator with condition numbers
            # ~1e18) its residual can miss the tolerance even though the
            # system is consistent.  Mirror the recycled-Krylov -> sparse-direct
            # pattern and fall through to the preconditioned Krylov route.
            relative = np.asarray(result.residual_norms) / np.linalg.norm(np.asarray(rhs2d), axis=0)
            print(
                "[dkx.solve] the structured direct solve missed the tolerance "
                f"(relative residuals={relative}, tol={tol:.1e}); "
                "falling back to the recycled Krylov route.",
                flush=True,
            )
            route_reason = (
                f"auto: structured {chosen} direct solve missed the tolerance on this "
                "operator; recycled Krylov (gcrot)"
            )
            chosen = "gmres"
    if chosen in ("block_tridiagonal", "block_tridiagonal_truncated"):
        pass  # structured direct result stands.
    elif chosen == "gmres":
        first_kind = (
            _auto_preconditioner(
                op, krylov_memory_budget_gb, restart=restart, recycle_dim=recycle_dim,
                device=target_device or _single_device_of(rhs2d), emit=emit,
            )
            if method == "auto" and preconditioner is None and use_preconditioner
            and not differentiable and precond is None
            else _resolve_preconditioner(preconditioner, use_preconditioner)
        )
        result = _solve_tier2(
            op,
            rhs2d,
            tol=tol,
            atol=atol,
            x0=x0,
            recycle=recycle,
            preconditioner=first_kind,
            prebuilt_precond=precond,
            auto_restart_recovery=method == "auto" and not differentiable and auto_restart,
            krylov_memory_budget_gb=krylov_memory_budget_gb,
            drop_l_coupling_in_precond=drop_l_coupling_in_precond,
            restart=restart,
            recycle_dim=recycle_dim,
            max_restarts=max_restarts,
            differentiable=differentiable,
            check_adjoint=check_adjoint,
            record_adjoint=record_adjoint,
            adjoint_residual_factor=adjoint_residual_factor,
            emit=emit,
        )
        if method == "auto" and not result.converged and not differentiable:
            result = _escalate_after_tier2_stall(
                op,
                rhs2d,
                stalled=result,
                tol=tol,
                atol=atol,
                x0=x0,
                recycle=recycle,
                preconditioner=first_kind,
                drop_l_coupling_in_precond=drop_l_coupling_in_precond,
                restart=restart,
                recycle_dim=recycle_dim,
                max_restarts=max_restarts,
                check_adjoint=check_adjoint,
                adjoint_residual_factor=adjoint_residual_factor,
                max_dense_size=max_dense_size,
                direct_backend=direct_backend,
                direct_memory_budget_gb=direct_memory_budget_gb,
                direct_out_of_core=direct_out_of_core,
                auto_restart=auto_restart,
                krylov_memory_budget_gb=krylov_memory_budget_gb,
            )
    else:  # direct
        result = _solve_tier3(
            op, rhs2d, tol=tol, atol=atol, max_dense_size=max_dense_size,
            direct_backend=direct_backend,
            direct_memory_budget_gb=direct_memory_budget_gb,
            direct_out_of_core=direct_out_of_core,
            factors=factors, transpose=transpose, emit=emit,
        )

    if home_device is not None:
        # Return the solution (and warm-start state) on the device that held
        # the inputs, so downstream pipelines are unaffected by the routing.
        result = replace(
            result,
            x=jax.device_put(result.x, home_device),
            residual_norms=jax.device_put(result.residual_norms, home_device),
            recycle=(
                None
                if result.recycle is None
                else jax.device_put(result.recycle, home_device)
            ),
        )

    result = replace(result, route_reason=route_reason)
    if squeeze:
        result = replace(result, x=result.x[:, 0])
    return result
