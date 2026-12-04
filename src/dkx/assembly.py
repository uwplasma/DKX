"""Assembling the kinetic operator as a sparse matrix, from products with it.

The operator is matrix-free, and the sparse direct route wants a matrix. Reading
one column per operator application costs ``total_size`` applications --
633,604 on the ``Nxi = 120, Nx = 16`` deck that motivated this -- which is why
:func:`dkx.solve.materialize_csr` is confined to small decks and the direct
route is guarded off above ``max_dense_size``.

The couplings are known, so the matrix can be recovered from far fewer products
(:func:`solvax.compression.matrix_from_products`). Per f-block row
``(s, x, l, theta, zeta)`` the operator reaches:

* ``|l' - l| <= 2`` at the same ``(s, x)`` and the angular stencil of
  ``ddtheta``/``ddzeta`` -- streaming, mirror, ExB and the magnetic drifts;
* every ``(s', x')`` at the same ``(theta, zeta)`` and ``|l' - l| <= 2`` -- the
  collision operator is dense in speed and couples species, and the ``E_r``
  speed derivative is dense in speed through ``ddx``.

That is about 200 entries per row rather than 633,604, and the number of
products is the number of column groups, which is near that bound.

The border is not recovered this way. Its rows are dense, and a dense row makes
every pair of columns conflict, which would force one product per column and
undo the method. :func:`dkx.coarse_precond._materialize_full_border` already probes
``B``, ``C`` and ``D`` exactly with ``extra_size`` products, so the bordered matrix is
assembled from those pieces around the recovered f-block.

The pattern must cover every coupling: an entry outside it lands on another
column of the same group and corrupts that one too. The recovery is therefore
checked against the operator on random vectors before it is returned, and the
check is not optional -- a wrong matrix factors successfully and answers a
different question.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from dkx.drift_kinetic import KineticOperator

#: Legendre half-bandwidth the pattern assumes: streaming and mirror couple
#: ``l +- 1``, the magnetic drifts ``l +- 2``.
_L_BANDWIDTH = 2


@dataclass(frozen=True)
class AssembledOperator:
    """The bordered operator as CSR, with the evidence that it is the operator.

    Attributes:
        matrix: scipy CSR of the full bordered operator, ``total_size`` square.
        products: how many operator applications the recovery cost.
        relative_error: largest relative difference against the operator on
            random vectors; the recovery is rejected above ``tolerance``.
    """

    matrix: object
    products: int
    relative_error: float


def _angular_pattern(op: KineticOperator, sparse):
    """Nonzero pattern of one angular block: what ``theta``/``zeta`` reach."""
    eye_theta = sparse.identity(op.n_theta, format="csr", dtype=bool)
    eye_zeta = sparse.identity(op.n_zeta, format="csr", dtype=bool)
    eye = sparse.kron(eye_theta, eye_zeta, format="csr").astype(bool)
    # Streaming uses the centred derivatives while tangential magnetic drifts
    # use separate plus/minus upwind derivatives.  Their supports need not be
    # equal: at low odd resolution the upwind stencil can reach one point
    # farther around the periodic grid.
    d_theta = sparse.kron(
        sparse.csr_matrix(_angular_support(op, "theta")), eye_zeta, format="csr"
    ).astype(bool)
    d_zeta = sparse.kron(
        eye_theta, sparse.csr_matrix(_angular_support(op, "zeta")), format="csr"
    ).astype(bool)
    return (eye + d_theta + d_zeta).astype(bool)


def _angular_support(op: KineticOperator, axis: str) -> np.ndarray:
    """Union of the active centred and magnetic-upwind derivative supports."""
    matrices = [getattr(op, f"dd{axis}")]
    if getattr(op, "with_magnetic_drifts", False):
        matrices.extend(
            matrix
            for suffix in ("plus", "minus")
            if (matrix := getattr(op, f"dd{axis}_magdrift_{suffix}", None)) is not None
        )
    return np.logical_or.reduce([np.asarray(matrix) != 0.0 for matrix in matrices])


def _cyclic_radius(matrix) -> int:
    """How far a derivative reaches on its periodic grid, in points."""
    pattern = np.asarray(matrix) != 0.0
    n = pattern.shape[0]
    rows, columns = np.nonzero(pattern)
    distance = np.abs(rows - columns)
    return int(np.max(np.minimum(distance, n - distance)), ) if rows.size else 0


def _angular_classes(n: int, radius: int) -> list[np.ndarray]:
    """Partition a periodic grid into classes that clear twice the stencil.

    Asking the separation to *divide* the grid is sufficient but wasteful
    when the grid length is unhelpful: at ``n = 11``
    with radius 2, the only divisor above 4 is 11 itself, so every point
    becomes its own class, while ``{0, 5}`` is perfectly legal -- its two
    cyclic gaps are 5 and 6, both above 4. Dropping the divisibility gives
    ``{0,5} {1,6} {2,7} {3,8} {4,9} {10}``: six classes where the stride rule
    gives eleven, and the assembly costs one product per class.

    Members of a class are a full ``2 * radius + 1`` apart by construction, and
    the wrap-around gap back to the first member is checked before a member is
    added, so every pair clears the stencil in both directions. Where a dividing stride is
    already tight this reproduces it exactly.
    """
    step = 2 * radius + 1
    if step >= n:
        return [np.array([i]) for i in range(n)]
    taken = np.zeros(n, dtype=bool)
    classes: list[np.ndarray] = []
    for start in range(n):
        if taken[start]:
            continue
        members = [start]
        taken[start] = True
        candidate = start + step
        # The gap that closes the circle is the one the stride rule buys with
        # divisibility; check it rather than require it.
        while candidate < n and not taken[candidate] and n - candidate + start > 2 * radius:
            members.append(candidate)
            taken[candidate] = True
            candidate += step
        classes.append(np.asarray(members))
    return classes


def f_block_pattern(op: KineticOperator, *, l_bandwidth: int = _L_BANDWIDTH):
    """Sparsity pattern of the f-block, as a boolean CSR of ``(f_size, f_size)``.

    A superset: it is built from which indices each term can reach, not from
    values, so a coefficient that happens to vanish still occupies a slot.
    """
    import scipy.sparse as sparse  # noqa: PLC0415

    n_s, n_x, n_xi, n_theta, n_zeta = op.f_shape
    n_tz = n_theta * n_zeta
    angular = _angular_pattern(op, sparse)
    dense_tz = sparse.identity(n_tz, format="csr", dtype=bool)

    # Legendre couplings, as a banded (n_xi, n_xi) pattern.
    offsets = range(-l_bandwidth, l_bandwidth + 1)
    l_band = sparse.diags(
        [np.ones(n_xi - abs(k), dtype=bool) for k in offsets],
        list(offsets), format="csr", dtype=bool,
    )  # fmt: skip
    # Speed and species: dense, at the same angular point.
    sx = n_s * n_x
    sx_dense = sparse.csr_matrix(np.ones((sx, sx), dtype=bool))
    sx_eye = sparse.identity(sx, format="csr", dtype=bool)

    # (s, x) outer index, then l, then (theta, zeta): the state's own order.
    same_sx = sparse.kron(sx_eye, sparse.kron(l_band, angular, format="csr"), format="csr")
    across_sx = sparse.kron(sx_dense, sparse.kron(l_band, dense_tz, format="csr"), format="csr")
    pattern = (same_sx + across_sx).astype(bool).tocsr()
    pattern.eliminate_zeros()
    return pattern


def f_block_groups(op: KineticOperator, *, l_bandwidth: int = _L_BANDWIDTH) -> list[np.ndarray]:
    """Column groups for the f-block pattern, from the operator's own strides.

    A greedy colouring would have to walk the pattern's row density times its
    nonzero count, which is minutes of Python at the sizes this exists for. The
    strides give the same property directly: two columns of a group differ by
    more than the angular stencil, by more than the Legendre bandwidth, or sit
    at the same ``(theta, zeta)`` with different ``(s, x)`` -- which the collision
    coupling forbids, so ``(s, x)`` enters the group key.
    """
    n_s, n_x, n_xi, n_theta, n_zeta = op.f_shape
    theta_classes = _angular_classes(n_theta, _cyclic_radius(_angular_support(op, "theta")))
    zeta_classes = _angular_classes(n_zeta, _cyclic_radius(_angular_support(op, "zeta")))
    # Legendre is a band, not a circle, so a stride past the bandwidth is enough.
    stride_l = min(2 * l_bandwidth + 1, n_xi)
    index = np.arange(op.f_size).reshape(n_s * n_x, n_xi, n_theta, n_zeta)
    groups: list[np.ndarray] = []
    for sx in range(n_s * n_x):
        for l0 in range(stride_l):
            rows = index[sx, l0::stride_l]
            for theta in theta_classes:
                for zeta in zeta_classes:
                    block = rows[:, theta][:, :, zeta]
                    if block.size:
                        groups.append(block.reshape(-1))
    return groups


def assemble_operator(
    op: KineticOperator, *, tolerance: float = 1.0e-10, samples: int = 3, pinned: bool = True
) -> AssembledOperator:
    """Recover the bordered operator as CSR and check it against the operator.

    Args:
        op: the kinetic operator.
        tolerance: largest relative difference accepted on random vectors.
        samples: how many random vectors the check uses.
        pinned: assemble ``A M + (I - M)`` with ``M`` the active-DOF projector,
            which is the system the solver poses. The rectangular layout keeps
            the ``l >= Nxi_for_x(x)`` degrees of freedom as exact zero rows, so
            the raw operator is structurally singular and nothing can factor it;
            pinning replaces those rows with trivial identity equations and
            leaves the active subspace untouched (:func:`dkx.solve._pinned_matvecs`).

    Returns:
        The assembled operator, its cost in products, and the check's result.

    Raises:
        RuntimeError: if the recovered matrix does not reproduce the operator,
            which means the pattern missed a coupling.
    """
    import scipy.sparse as sparse  # noqa: PLC0415
    from solvax.compression import matrix_from_products, verify_products  # noqa: PLC0415

    from dkx.coarse_precond import _materialize_full_border  # noqa: PLC0415

    f_size, extra = op.f_size, op.extra_size
    shape = op.f_shape
    mask = op.active_dof_mask() if pinned else None
    mask_f = None if mask is None else jnp.asarray(mask)[:f_size]

    def apply_f(vector: jnp.ndarray) -> jnp.ndarray:
        if mask_f is None:
            active = vector
        else:
            active = mask_f * vector
        out = jnp.reshape(op.apply_f(jnp.reshape(active, shape)), (f_size,))
        return out if mask_f is None else out + (1.0 - mask_f) * vector

    apply_f = jax.jit(apply_f)
    pattern = f_block_pattern(op)
    groups = f_block_groups(op)
    block = matrix_from_products(apply_f, pattern, groups=groups)
    block.eliminate_zeros()

    if extra:
        b_cols, c_rows, d_block = _materialize_full_border(op)
        matrix = sparse.bmat(
            [
                [block, sparse.csr_matrix(np.asarray(b_cols))],
                [sparse.csr_matrix(np.asarray(c_rows)), sparse.csr_matrix(np.asarray(d_block))],
            ],
            format="csr",
        )
        products = len(groups) + 2 * extra
    else:
        matrix, products = block, len(groups)

    def apply_full(vector: jnp.ndarray) -> jnp.ndarray:
        if mask is None:
            return op.apply(vector)
        return op.apply(jnp.asarray(mask) * vector) + (1.0 - jnp.asarray(mask)) * vector

    error = verify_products(matrix, jax.jit(apply_full), samples=samples)
    if not np.isfinite(error) or error > tolerance:
        raise RuntimeError(
            f"the assembled matrix does not reproduce the operator (relative "
            f"difference {error:.3e} > {tolerance:.1e}). The pattern in "
            f"dkx.assembly missed a coupling; widen it rather than raising the "
            f"tolerance, because the factorization of a matrix that is not the "
            f"operator succeeds and answers a different question."
        )
    return AssembledOperator(matrix=matrix, products=products, relative_error=float(error))
