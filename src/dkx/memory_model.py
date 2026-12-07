"""Memory estimates used to admit solver routes."""

from __future__ import annotations

from typing import TYPE_CHECKING

# GCROT keeps V and Z, and XLA can allocate a working copy of each.
_GPU_GCROT_BASIS_ARRAYS = 4

if TYPE_CHECKING:
    from dkx.drift_kinetic import KineticOperator


def gpu_gcrot_workspace_bytes(total_size: int, restart: int, recycle_dim: int) -> int:
    """Float64 GCROT workspace with V, Z, recycled directions and XLA copies."""
    vectors = _GPU_GCROT_BASIS_ARRAYS * (restart + recycle_dim) + 14
    return 8 * total_size * vectors


def coupled_precond_peak_bytes(
    op: KineticOperator,
    keep: int,
    *,
    restart: int = 30,
    recycle_dim: int = 8,
    gpu: bool = False,
) -> float:
    """Estimate the peak for building and using the coupled preconditioner.

    The dense low-L factors use float64. The float32 tail is scanned with a
    fixed number of pairs per row, including padded speed nodes on ramped decks.
    GPU elimination and GCROT run in separate phases and share the stored
    factors. GCROT keeps both the Arnoldi and preconditioned bases. The GPU
    estimate covers live allocator memory for this restart size.
    """
    from dkx.structured_direct import _layout

    angles = op.n_theta * op.n_zeta
    pairs = [len(row) for row in _layout(op)]
    kept = min(max(int(keep), 2), len(pairs))
    dense = sum(8 * (p * angles) ** 2 for p in pairs[:kept])
    largest_block = 8 * (pairs[0] * angles) ** 2
    if not gpu:
        tail = 4 * sum(pairs[kept:]) * angles**2
        return float(dense + tail + 3 * largest_block + 2.5 * 2**30)

    tail_width = pairs[kept] if kept < len(pairs) else 0
    tail_slots = tail_width * (len(pairs) - kept)
    tail = 4 * tail_slots * angles**2
    bands = 16 * sum(pairs[1:kept]) * angles**2
    if tail_width:
        bands += 4 * (tail_width + 3 * op.n_species) * angles**2
    pivots = 4 * (sum(pairs[:kept]) + tail_slots) * angles
    border = 8 * op.f_size * (4 * op.extra_size + 3 * op.n_species)
    storage = dense + tail + bands + pivots + border

    gcrot = gpu_gcrot_workspace_bytes(op.total_size, restart, recycle_dim)
    # Assembly and CUDA LU can keep four dense block buffers and two
    # per-pair angular buffers live. The floor covers smaller JAX workspaces.
    build_workspace = 4 * largest_block + 16 * pairs[0] * angles**2
    solve_workspace = dense + gcrot
    return float(storage + max(build_workspace, solve_workspace) + 256 * 2**20)
