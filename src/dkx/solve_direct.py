"""Sparse direct route of :func:`dkx.solve.solve` (code name ``tier3``).

Host CSR assembly, SuperLU or MUMPS factors, refinement and factor reuse;
differentiable through host callbacks (:func:`_traced_direct`). The referee
and the fallback when recycled Krylov stalls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from typing import Callable
from collections import OrderedDict
from functools import partial
import hashlib
import inspect
import threading
import time

# The JAX backend is imported below; dkx/runtime.py explains why this is here.
from .runtime import configure as _configure_runtime

_configure_runtime()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

try:  # noqa: E402
    from solvax.equilibration import equilibrate
    from solvax.native import SpluFactorization
    from solvax.native_eigen import sparse_operator_matrix
except ImportError:
    SpluFactorization = None  # type: ignore[assignment, misc]
    equilibrate = None  # type: ignore[assignment, misc]
    sparse_operator_matrix = None  # type: ignore[assignment, misc]

from dkx.coarse_precond import (  # noqa: E402
    _available_memory_bytes,
    _require_solvax,
)
from dkx.drift_kinetic import (  # noqa: E402
    KineticOperator,
)
from dkx.solve_common import (  # noqa: E402
    _ADJOINT_FLOOR_MAX_RELATIVE,
    _ADJOINT_FLOOR_SLACK,
    _ADJOINT_NORM_PROBES,
    _EPS64,
    SolveResult,
    _converged_flag,
    _pinned_matvecs,
    _say,
)
from dkx.structured_direct import (  # noqa: E402
    _is_traced,
)

# =============================================================================
# Sparse direct - host fallback and independent cross-check
# =============================================================================


# Peak resident memory of the SuperLU route (whole process) on the HSX QHS full-FP deck
# (Nxi = 20, Ntheta x Nzeta = 11 x 15, two species, Nx = 3 to 13, E_r terms on), fitted as
# base + coefficient * (n / 66,004)^exponent to six runs on 4 laptop threads:
# n = 19,804 / 33,004 / 46,204 / 85,804 -> 3.6 / 5.7 / 7.8 / 14.4 GB (31 / 111 / 375 / 2,341 s),
# Nxi = 40, Nx = 3 (39,604) -> 6.7 GB, and 66,004 -> 9.9 GB (47 min, loaded 8-core host).
# The fit is within 8% of every point; the largest measured size is 85,804, so beyond it
# the exponent is an extrapolation and the safety factor carries it.
_SUPERLU_REFERENCE_SIZE = 66004
_SUPERLU_BASE_BYTES = 2.04e9
_SUPERLU_FACTOR_BYTES = 8.59e9
_SUPERLU_MEMORY_EXPONENT = 1.28
_SUPERLU_SAFETY = 1.25


def superlu_peak_bytes(total_size: int) -> float:
    """Estimated peak RSS of the assembled SuperLU route at ``total_size`` unknowns."""
    scale = (float(total_size) / _SUPERLU_REFERENCE_SIZE) ** _SUPERLU_MEMORY_EXPONENT
    return _SUPERLU_SAFETY * (_SUPERLU_BASE_BYTES + _SUPERLU_FACTOR_BYTES * scale)


def superlu_fits(total_size: int) -> bool:
    """Whether the estimated SuperLU peak fits the memory available now."""
    available = _available_memory_bytes()
    return available is not None and superlu_peak_bytes(total_size) <= available


def materialize_csr(
    op: KineticOperator, *, column_chunk: int = 1024, pin_masked_dofs: bool = False
):
    """Materialize the full bordered operator as a scipy CSR matrix.

    ``solvax.native_eigen.sparse_operator_matrix`` owns the sampling: it
    applies the matrix-free operator to identity columns in vmapped chunks and
    sparsifies each chunk as it lands, so no dense ``O(total_size**2)`` array
    is ever formed.  The kinetic operator is a stencil (about 9 of 1121
    entries per angular row; see :mod:`dkx.sparse_precond`), so CSR is what the
    matrix actually is.

    The cost that is *not* removed is the sampling itself: ``total_size``
    operator applications, one per column.  That, not the intermediate, is what
    ``max_dense_size`` guards.

    Args:
        op: the kinetic operator.
        column_chunk: identity columns per vmapped batch.
        pin_masked_dofs: materialize the pinned operator (identity rows and
            columns on the DOFs truncated by ``Nxi_for_x``; see
            :func:`_pinned_matvecs`) instead of the raw rectangular embedding,
            which has exact zero rows on those DOFs.
    """
    _require_solvax()
    apply = _pinned_matvecs(op)[0] if pin_masked_dofs else op.apply
    prototype = jnp.zeros((op.total_size,), dtype=jnp.float64)
    return sparse_operator_matrix(apply, prototype, batch_size=column_chunk)

def materialize_dense(
    op: KineticOperator, *, column_chunk: int = 1024, pin_masked_dofs: bool = False
) -> np.ndarray:
    """:func:`materialize_csr` as a dense numpy matrix, for referee tests.

    Densifying costs ``O(total_size**2)`` memory, which is why the sparse
    direct route uses the CSR form directly and only tests come through here.
    """
    return materialize_csr(
        op, column_chunk=column_chunk, pin_masked_dofs=pin_masked_dofs
    ).toarray()

@dataclass(frozen=True)
class DirectFactors:
    """Sparse factors of the equilibrated assembled operator, kept to reuse.

    The sparse direct route spends nearly all of its time building this: the
    assembly, the Ruiz scaling and the factorization. The solve that follows is
    two triangular substitutions. Production never asks for one solve --- a
    transport matrix is three right-hand sides of one operator and a gradient is
    one transposed solve --- so the factors are returned rather than dropped,
    and :func:`solve` takes them back.

    The transpose comes from the same factors. With ``A_s = D_r A D_c`` the
    scaled system that was factored, ``A^T y = g`` is ``A_s^T z = D_c g`` with
    ``y = D_r z``. The backend applies its transpose solve and the
    factorization is never repeated.

    Attributes:
        lu: the stored :class:`solvax.native.SpluFactorization`.
        row_scale, column_scale: the Ruiz diagonals ``D_r`` and ``D_c``.
        total_size: the operator size these factors were built for; a
            right-hand side of any other length is refused.
        products: operator applications the assembly cost (0 when the matrix
            was sampled column by column instead).
        nnz: nonzeros in the factored matrix.
    """

    lu: Any
    row_scale: np.ndarray
    column_scale: np.ndarray
    total_size: int
    products: int
    nnz: int
    backend: str = "superlu"
    memory_budget_bytes: int | None = None
    workspace_limit_bytes: int | None = None

    @property
    def symbolic_memory_bytes(self) -> int | None:
        """Backend symbolic estimate, when the backend exposes one."""
        return getattr(self.lu, "symbolic_memory_bytes", None)

    @property
    def effective_memory_bytes(self) -> int | None:
        """Backend effective factor memory, when the backend exposes one."""
        return getattr(self.lu, "effective_memory_bytes", None)

    def close(self) -> None:
        """Release native factor storage when the backend supports it."""
        close = getattr(self.lu, "close", None)
        if close is not None:
            close()

    def __enter__(self) -> DirectFactors:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def solve(self, rhs: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        """Apply the stored factors to ``rhs`` (all columns at once).

        Args:
            rhs: ``(total_size,)`` or ``(total_size, n_rhs)``, concrete.
            transpose: solve ``A^T x = rhs`` instead of ``A x = rhs``.

        Returns:
            The solution, shaped like ``rhs``.
        """
        b = np.asarray(rhs)
        squeeze = b.ndim == 1
        if squeeze:
            b = b[:, None]
        if b.shape[0] != self.total_size:
            raise ValueError(
                f"stored factors are of size {self.total_size}; this "
                f"right-hand side has {b.shape[0]} rows"
            )
        pre, post = (
            (self.column_scale, self.row_scale)
            if transpose
            else (self.row_scale, self.column_scale)
        )
        solve = getattr(self.lu, "_solve_numpy", self.lu.solve)  # NumPy in, NumPy out
        y = np.asarray(solve(b * pre[:, None], trans="T" if transpose else "N"))
        x = y * post[:, None]
        return x[:, 0] if squeeze else x

_MUMPS_MEMORY_SAFETY_FACTOR = 1.2

_MUMPS_MINIMUM_BUDGET_BYTES = 1_000_000

# Conservative equivalent full-RHS buffers beyond the caller-owned RHS, which
# current RSS already includes: scaled RHS; native per-column results; native
# stacked result; host/JAX conversion; equilibrated solution; JAX apply output;
# and defect/correction destination.  These do not all peak simultaneously, but
# summing them avoids claiming allocator/JAX lifetime precision we do not have.
_MUMPS_TRANSIENT_RHS_COPIES = 7

def _process_rss_bytes() -> tuple[int | None, str]:
    """RSS evidence in bytes and its metric: current, peak fallback, or unavailable."""
    try:
        import psutil  # type: ignore[import-not-found]  # noqa: PLC0415

        return int(psutil.Process().memory_info().rss), "current RSS"
    except Exception:
        from .profiling import _peak_rss_mb  # noqa: PLC0415

        peak_mib = _peak_rss_mb()
        # _peak_rss_mb converts Linux KiB/macOS bytes to MiB-like units. This
        # fallback is deliberately a high-water value, hence conservative.
        if peak_mib is None:
            return None, "RSS unavailable"
        return int(float(peak_mib) * 2.0**20), "peak RSS fallback"

def _mumps_workspace_limit_bytes(
    scaled_matrix,
    *,
    rhs_nbytes: int,
    memory_budget_bytes: int,
) -> int:
    """MUMPS workspace left after DKX's live host allocations and headroom."""
    from .batch import _RUNTIME_OVERHEAD_BYTES  # local: batch imports solve

    live_rss, rss_metric = _process_rss_bytes()
    available = _available_memory_bytes()
    if live_rss is None or available is None:
        raise RuntimeError(
            f"MUMPS memory admission requires process RSS evidence ({rss_metric}) "
            "and current host available memory; neither physical RAM nor the "
            "process budget alone is a safe shared-host guard"
        )
    index_bytes = int(scaled_matrix.indices.dtype.itemsize)
    coo_bytes = int(scaled_matrix.data.nbytes + 2 * scaled_matrix.nnz * index_bytes)
    # RSS already includes the operator, both CSR matrices, JAX caches, unrelated
    # arrays and any stale native factors. Reserve the future PyMUMPS COO copy,
    # conservative solve transients, and the measured runtime/allocator allowance.
    future_reserve = int(
        coo_bytes
        + _MUMPS_TRANSIENT_RHS_COPIES * rhs_nbytes
        + _RUNTIME_OVERHEAD_BYTES
    )
    process_remaining = int(memory_budget_bytes) - int(live_rss) - future_reserve
    available_remaining = float(available) - future_reserve
    workspace = int(min(process_remaining, available_remaining))
    if workspace < _MUMPS_MINIMUM_BUDGET_BYTES:
        raise MemoryError(
            "MUMPS factorization refused before symbolic analysis: "
            f"process budget {int(memory_budget_bytes)} bytes minus {rss_metric} "
            f"{int(live_rss)} bytes and future COO/RHS/runtime reserve {future_reserve} "
            f"leaves {process_remaining} bytes; current host availability leaves "
            f"{available_remaining:.0f} bytes"
        )
    return workspace

def _admit_mumps_reuse(*, rhs_nbytes: int, memory_budget_bytes: int) -> None:
    """Recheck solve-only headroom when retained MUMPS factors take a new RHS.

    Factor-build admission remains separate because it also reserves projected
    COO storage and derives the native workspace limit after grouped assembly.
    """
    from .batch import _RUNTIME_OVERHEAD_BYTES  # local: batch imports solve

    live_rss, rss_metric = _process_rss_bytes()
    available = _available_memory_bytes()
    if live_rss is None or available is None:
        raise RuntimeError(
            f"MUMPS factor reuse requires process RSS evidence ({rss_metric}) "
            "and current host available memory"
        )
    transient = int(
        _MUMPS_TRANSIENT_RHS_COPIES * rhs_nbytes + _RUNTIME_OVERHEAD_BYTES
    )
    process_remaining = int(memory_budget_bytes) - int(live_rss) - transient
    available_remaining = float(available) - transient
    if process_remaining < 0 or available_remaining < 0:
        raise MemoryError(
            "MUMPS factor reuse refused before solve: "
            f"process budget {int(memory_budget_bytes)} bytes minus {rss_metric} "
            f"{int(live_rss)} bytes and transient RHS/runtime reserve {transient} "
            f"leaves {process_remaining} bytes; current host availability leaves "
            f"{available_remaining:.0f} bytes"
        )

def _factor_direct(
    op: KineticOperator,
    *,
    max_dense_size: int,
    direct_backend: str = "superlu",
    memory_budget_bytes: int | None = None,
    rhs_nbytes: int = 0,
    emit: Callable[[str], None] | None,
    out_of_core: bool = False,
    built: tuple | None = None,
) -> DirectFactors:
    """Assemble (unless ``built`` holds the matrix and products), equilibrate and factor."""
    if direct_backend == "mumps":
        if "backend" not in inspect.signature(SpluFactorization).parameters:
            raise ImportError(
                "direct_backend='mumps' requires a SOLVAX release containing "
                "the optional MUMPS adapter; released SOLVAX 0.24 supports the "
                "default SuperLU backend only"
            )
        if memory_budget_bytes is None:
            raise ValueError("direct_backend='mumps' requires a memory budget")
        if out_of_core and "out_of_core" not in inspect.signature(SpluFactorization).parameters:
            raise ImportError("direct_out_of_core requires a SOLVAX release with out_of_core")
    matrix, products = built or _direct_matrix(op, max_dense_size, direct_backend, emit)
    # A factorization chooses its pivots from the matrix it is handed, and these
    # rows carry streaming, collision and constraint terms at once. Scaling
    # first is what keeps those pivots meaningful.
    scaling = equilibrate(matrix)
    workspace_limit = None
    if direct_backend == "superlu":
        # Keep the released SOLVAX 0.24 constructor path byte-for-byte simple.
        lu = SpluFactorization(scaling.matrix)
    else:
        workspace_limit = _mumps_workspace_limit_bytes(
            scaling.matrix, rhs_nbytes=rhs_nbytes,
            memory_budget_bytes=memory_budget_bytes,
        )
        lu = SpluFactorization(
            scaling.matrix,
            backend="mumps",
            memory_limit_bytes=workspace_limit,
            memory_safety_factor=_MUMPS_MEMORY_SAFETY_FACTOR,
            **({"out_of_core": True} if out_of_core else {}),
        )
    return DirectFactors(
        lu=lu,
        row_scale=np.asarray(scaling.row_scale),
        column_scale=np.asarray(scaling.column_scale),
        total_size=op.total_size,
        products=products,
        nnz=int(matrix.nnz),
        backend=direct_backend,
        memory_budget_bytes=memory_budget_bytes,
        workspace_limit_bytes=workspace_limit,
    )

def _direct_matrix(op, max_dense_size, direct_backend, emit):
    """The pinned operator as CSR, and the products its assembly cost (0 if sampled)."""
    n = op.total_size
    assembled = None
    if n > max_dense_size:
        # Sampling costs one operator application per column, which is what
        # max_dense_size bounds. The assembly costs one per group of columns
        # that share no row -- 8,800 for 633,600 unknowns -- so that bound does
        # not apply to it, and what the route can afford is the factorization.
        try:
            from dkx.assembly import assemble_operator  # noqa: PLC0415

            assembled = assemble_operator(op)
        except Exception as exc:  # the refusal is the fallback, not a crash
            raise RuntimeError(
                f"sparse direct materialization refused: total_size={n} > "
                f"max_dense_size={max_dense_size}, i.e. {n} operator "
                "applications to sample the matrix column by column, and the "
                f"assembly that would avoid them is unavailable here ({exc}). "
                "Raise max_dense_size explicitly to sample anyway."
            ) from exc
    if assembled is None:
        _say(
            emit,
            f"[dkx.solve] sparse direct route (host {direct_backend}, n={n}): "
            "host fallback path.",
        )
        matrix = materialize_csr(op, pin_masked_dofs=True)
    else:
        _say(
            emit,
            f"[dkx.solve] sparse direct route (host {direct_backend}, n={n}): assembled "
            f"from {assembled.products} products, {assembled.matrix.nnz} "
            "nonzeros; host fallback path.",
        )
        matrix = assembled.matrix
    return matrix, 0 if assembled is None else int(assembled.products)

#: Defect-correction sweeps the sparse direct route runs on its stored factors.
#: One is what a fresh factorization needs to turn the factorization's residual
#: into the solution's. Reused factors are a solve of a *neighbouring* operator
#: corrected by the current one, so they get a bounded few more before the
#: route gives up on them and factorizes again.
_DIRECT_REFINEMENT_SWEEPS = 1

_DIRECT_REUSE_REFINEMENT_SWEEPS = 4

def _direct_refine(
    op: KineticOperator,
    factors: DirectFactors,
    rhs: np.ndarray,
    *,
    transpose: bool,
    sweeps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve with ``factors`` and correct the defect against ``op`` itself.

    The correction is what makes reuse safe: the defect is measured with the
    *current* operator and only the inverse comes from the stored factors, so a
    solve of a neighbouring operator converges to this one's answer when the
    factors are close enough and visibly fails to when they are not.
    """
    apply = _pinned_matvecs(op)[1 if transpose else 0]
    apply2d = jax.vmap(apply, in_axes=1, out_axes=1)
    x = factors.solve(rhs, transpose=transpose)
    defect = rhs - np.asarray(apply2d(jnp.asarray(x)))
    for _ in range(sweeps):
        x = x + factors.solve(defect, transpose=transpose)
        defect = rhs - np.asarray(apply2d(jnp.asarray(x)))
    # The last sweep already measured the defect of the solution it produced;
    # the caller's convergence check is that defect and costs no further apply.
    return x, defect

#: Factors and matrices of traced solves, by operator, backend and budget. An
#: entry is released once both a forward and a transposed solve have used it, in
#: either order (XLA may run them in either), so a gradient leaves none behind;
#: forward-only and tangent use keeps at most ``_TRACED_CACHE_SIZE``, oldest
#: dropped first. The lock serializes the callbacks.
_TRACED_CACHE: OrderedDict = OrderedDict()
_TRACED_CACHE_SIZE = 4
_TRACED_LOCK = threading.Lock()


def _host_direct(factors, matrix, b, *, transpose, sweeps, tol, atol):
    """NumPy/SciPy solve with defect correction against the CSR matrix.

    Accepts a column inside ``tol``, or at the rounding floor when the defect
    solve bounds the forward error, as :func:`_converged_flag` does; NaN otherwise.
    """
    a = matrix.T if transpose else matrix
    x = factors.solve(b, transpose=transpose)
    defect = b - a @ x
    for _ in range(sweeps):
        x = x + factors.solve(defect, transpose=transpose)
        defect = b - a @ x
    res, bn, xn = (np.linalg.norm(v, axis=0) for v in (defect, b, x))
    ok = res <= np.maximum(atol, tol * bn)
    if np.all(np.isfinite(res)) and not np.all(ok):
        probes = np.random.default_rng(0).choice([-1.0, 1.0], (a.shape[1], _ADJOINT_NORM_PROBES))
        a_norm = np.max(np.linalg.norm(a @ probes, axis=0)) / np.sqrt(a.shape[1])
        floor = np.minimum(_ADJOINT_FLOOR_SLACK * _EPS64 * (a_norm * xn + bn),
                           _ADJOINT_FLOOR_MAX_RELATIVE * bn)
        dx = np.linalg.norm(factors.solve(defect, transpose=transpose), axis=0)
        ok |= (xn > 0) & (res <= floor) & (dx <= max(tol, _ADJOINT_FLOOR_SLACK * _EPS64) * xn)
    return x, bool(np.all(ok & np.isfinite(res)))


def _traced_direct(op, rhs2d, *, factors, build, factor, admit, options, tol, atol):
    """``A x = b`` under jit/grad/jvp/vmap by implicit differentiation.

    ``custom_linear_solve`` takes ``dA/dp`` from the traced pinned operator;
    each solve is a ``pure_callback`` that runs NumPy/SciPy on stored factors.
    The matrix and its factors are built outside the callbacks when the
    operator is concrete while tracing (eager grad/jvp). When it is not (an
    operator traced by jit or vmap), the first callback for that operator has
    to assemble it with the operator's own JAX products: the one JAX call left
    inside a callback. Caller ``factors`` come first, are corrected against
    the operator and replaced by a fresh factorization when they miss ``tol``.
    """
    leaves, treedef = jax.tree_util.tree_flatten(jax.lax.stop_gradient(op))
    cores = [np.ndim(leaf) for leaf in leaves]

    def key_of(leaves):
        digest = hashlib.blake2b(f"{treedef}{options}{id(factors)}".encode(), digest_size=16)
        for leaf in leaves:
            digest.update(f"{leaf.shape}{leaf.dtype.str}".encode() + leaf.tobytes())
        return digest.digest()

    def entry(leaves, key, use):
        if key not in _TRACED_CACHE:
            concrete = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(v) for v in leaves])
            built = build(concrete)
            _TRACED_CACHE[key] = [factors or factor(concrete, built), built, concrete, factors is None, set()]
        elif admit is not None:
            admit()
        value = _TRACED_CACHE.pop(key)
        value[4].add(use)
        if not {False, True} <= value[4]:
            _TRACED_CACHE[key] = value
            while len(_TRACED_CACHE) > _TRACED_CACHE_SIZE:
                _TRACED_CACHE.popitem(last=False)
        return value

    def solve_one(transpose, leaves, b):
        key = key_of(leaves)
        lu, built, concrete, fresh, _ = value = entry(leaves, key, transpose)
        x, ok = _host_direct(lu, built[0], b, transpose=transpose, tol=tol, atol=atol,
                             sweeps=_DIRECT_REFINEMENT_SWEEPS if fresh else _DIRECT_REUSE_REFINEMENT_SWEEPS)
        if not ok and not fresh:
            lu = value[0] = factor(concrete, built)
            value[3] = True
            x, ok = _host_direct(lu, built[0], b, transpose=transpose, tol=tol,
                                 atol=atol, sweeps=_DIRECT_REFINEMENT_SWEEPS)
        return x if ok else np.full(b.shape, np.nan)

    def run(transpose, b, *leaves):
        # vmap_method="expand_dims": leading batch axes, size 1 where unbatched.
        leaves = [np.asarray(v) for v in leaves]
        b = np.asarray(b)
        batch = np.broadcast_shapes(b.shape[:-2], *(v.shape[: v.ndim - c] for v, c in zip(leaves, cores)))
        with _TRACED_LOCK:
            if all(v.shape[: v.ndim - c] == (1,) * (v.ndim - c) for v, c in zip(leaves, cores)):
                # One operator: every batched right-hand side is a column of one solve.
                cols = np.broadcast_to(b, batch + b.shape[-2:]).reshape(-1, *b.shape[-2:])
                x = solve_one(transpose, [v.reshape(v.shape[v.ndim - c:]) for v, c in zip(leaves, cores)],
                              np.concatenate(list(cols), axis=1))
                return np.stack(np.split(x, len(cols), axis=1)).reshape(batch + b.shape[-2:])
            out = []
            for i in np.ndindex(*batch):
                pick = [np.broadcast_to(v, batch + v.shape[v.ndim - c:])[i] for v, c in zip(leaves, cores)]
                out.append(solve_one(transpose, pick, np.broadcast_to(b, batch + b.shape[-2:])[i]))
            return np.stack(out).reshape(batch + b.shape[-2:])

    if not _is_traced(*leaves):
        with _TRACED_LOCK:  # build now, outside any callback
            entry([np.asarray(v) for v in leaves], key_of([np.asarray(v) for v in leaves]), None)

    def callback(transpose):
        return lambda _, b: jax.pure_callback(
            partial(run, transpose), jax.ShapeDtypeStruct(b.shape, b.dtype), b, *leaves,
            vmap_method="expand_dims",
        )

    apply = jax.vmap(_pinned_matvecs(op)[0], 1, 1)
    return jax.lax.custom_linear_solve(apply, rhs2d, callback(False), transpose_solve=callback(True))


def _solve_tier3(
    op: KineticOperator,
    rhs2d: jnp.ndarray,
    *,
    tol: float,
    atol: float,
    max_dense_size: int,
    direct_backend: str | None = None,
    direct_memory_budget_gb: float | None = None,
    direct_out_of_core: bool = False,
    factors: DirectFactors | None = None,
    transpose: bool = False,
    emit: Callable[[str], None] | None = print,
) -> SolveResult:
    _require_solvax()
    traced = _is_traced(rhs2d, *jax.tree_util.tree_leaves(op))
    if traced and transpose:
        raise ValueError("transpose=True needs concrete inputs; jax.grad builds the adjoint")
    platforms = jax.config.jax_platforms
    if traced and platforms and "cpu" not in platforms.lower():
        raise RuntimeError(
            "a traced direct solve runs on the host through jax.pure_callback, which "
            f"needs the CPU platform; JAX_PLATFORMS is {platforms!r}: use "
            "JAX_PLATFORMS=cuda,cpu or leave it unset"
        )
    if factors is not None and factors.total_size != op.total_size:
        raise ValueError(
            f"the factors passed in are of size {factors.total_size} and this "
            f"operator is {op.total_size}; a factorization is only reusable "
            "for an operator of its own shape"
        )
    rhs = rhs2d if traced else np.asarray(rhs2d)
    if rhs.ndim == 1:
        rhs = rhs[:, None]
    # The native matrix is float64 in DKX.  Account for conversion to that dtype
    # when a caller supplies narrower RHS storage.
    rhs_work_nbytes = int(rhs.size * max(rhs.dtype.itemsize, np.dtype(np.float64).itemsize))

    requested_budget_bytes = (
        None if direct_memory_budget_gb is None
        else int(float(direct_memory_budget_gb) * 2.0**30)
    )
    if factors is not None:
        if direct_backend is not None and direct_backend != factors.backend:
            raise ValueError(
                f"stored factors use {factors.backend!r}, not requested "
                f"direct_backend={direct_backend!r}"
            )
        if (requested_budget_bytes is not None
                and factors.memory_budget_bytes is not None
                and requested_budget_bytes != factors.memory_budget_bytes):
            raise ValueError("a reused factorization retains its original memory budget")
        backend = factors.backend
        memory_budget_bytes = factors.memory_budget_bytes
    else:
        backend = "superlu" if direct_backend is None else direct_backend
        memory_budget_bytes = requested_budget_bytes
    if backend == "mumps" and memory_budget_bytes is None:
        raise ValueError("direct_backend='mumps' requires a memory budget")
    if traced:
        factor = partial(
            _factor_direct, max_dense_size=max_dense_size, direct_backend=backend,
            memory_budget_bytes=memory_budget_bytes, rhs_nbytes=rhs_work_nbytes, emit=emit,
            out_of_core=direct_out_of_core,
        )
        x = _traced_direct(
            op, jnp.asarray(rhs), factors=factors, tol=tol, atol=atol,
            build=lambda o: _direct_matrix(o, max_dense_size, backend, emit),
            factor=lambda o, built: factor(o, built=built),
            admit=None if backend != "mumps" else partial(
                _admit_mumps_reuse, rhs_nbytes=rhs_work_nbytes,
                memory_budget_bytes=memory_budget_bytes),
            options=(max_dense_size, backend, memory_budget_bytes, direct_out_of_core),
        )
        res = jnp.linalg.norm(rhs - jax.vmap(_pinned_matvecs(op)[0], 1, 1)(x), axis=0)
        # Under tracing ``converged`` stays True, as on every traced route: a
        # solve that misses ``tol`` returns NaN instead.
        return SolveResult(x=x, method="direct", iterations=None, residual_norms=res,
                           converged=True, recycle=None, timings={})

    def _build_factors() -> DirectFactors:
        if backend == "superlu":
            # Preserve the original internal call shape for released defaults
            # and tests/downstream code that monkeypatch the private builder.
            return _factor_direct(op, max_dense_size=max_dense_size, emit=emit)
        return _factor_direct(
            op, max_dense_size=max_dense_size, direct_backend=backend,
            memory_budget_bytes=memory_budget_bytes, rhs_nbytes=rhs_work_nbytes, emit=emit,
            out_of_core=direct_out_of_core,
        )

    reused = factors is not None
    if reused and backend == "mumps":
        _admit_mumps_reuse(
            rhs_nbytes=rhs_work_nbytes,
            memory_budget_bytes=memory_budget_bytes,
        )
    t0 = time.perf_counter()
    if factors is None:
        factors = _build_factors()
    t1 = time.perf_counter()
    x2d, defect = _direct_refine(
        op, factors, rhs, transpose=transpose,
        sweeps=(
            _DIRECT_REUSE_REFINEMENT_SWEEPS if reused else _DIRECT_REFINEMENT_SWEEPS
        ),
    )
    t2 = time.perf_counter()

    res = jnp.asarray(np.linalg.norm(defect, axis=0))
    if reused and not _converged_flag(res, rhs, tol, atol):
        # The staleness test is the original residual, and it costs the applies
        # the correction already paid for. Recovery is one factorization, not an
        # unbounded wait: factors built at one Er have been measured to stall a
        # Krylov solve for 6,000 iterations at another.
        _say(
            emit,
            "[dkx.solve] the stored factors did not solve this operator "
            f"(residuals={np.asarray(res)} after "
            f"{_DIRECT_REUSE_REFINEMENT_SWEEPS} corrections); factorizing it.",
        )
        t0 = time.perf_counter()
        factors = _build_factors()
        t1 = time.perf_counter()
        x2d, defect = _direct_refine(
            op, factors, rhs, transpose=transpose,
            sweeps=_DIRECT_REFINEMENT_SWEEPS,
        )
        t2 = time.perf_counter()
        res = jnp.asarray(np.linalg.norm(defect, axis=0))
        reused = False

    return SolveResult(
        x=jnp.asarray(x2d),
        method="direct",
        iterations=None,
        residual_norms=res,
        converged=_converged_flag(
            res, rhs, tol, atol, op, x2d, emit,
            correction=lambda: factors.solve(defect, transpose=transpose),
        ),
        recycle=None,
        timings={"build": 0.0 if reused else t1 - t0, "solve": t2 - t1},
        factors=factors,
    )
