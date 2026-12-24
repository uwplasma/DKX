"""The coarse preconditioner, and the generated block rows it is built from.

:func:`build_coarse_preconditioner` inverts the SFINCS-simplified coarse
operator exactly and hands the result to :mod:`dkx.solve` as the recycled
Krylov right-preconditioner.  It lives here rather than in ``dkx/solve.py``
because it is a self-contained owner with a drop-in sibling,
:mod:`dkx.sparse_precond`, that reproduces its pins and imports the pieces
from this module.

The simplified operator is block-tridiagonal over Legendre modes and uncoupled
over ``(species, x)``, so one block-Thomas factorization per subsystem inverts
it.  What differs between the three routes below is only where the blocks are
kept.

**Dense bands.**  Factor the pinned generated rows once, inside one compiled
computation, and keep both off-diagonal bands beside the Schur LU.  Only the
rows each subsystem's ``Nxi_for_x`` keeps are factored and stored; the truncated
rows are an uncoupled ``(1 + floor) I`` and are applied as exactly that.  Fastest
to apply and the default wherever the bands fit.

**Reusable factors, Schur LU only.**  ``solvax.direct.block_thomas_factor_fn``
with ``store_offdiagonals=False`` eliminates the same pinned chain from the
generated rows of :func:`_coarse_subsystem_block_fn` and keeps only the Schur
LU, regenerating the off-diagonal blocks during each substitution sweep.  A
third of the band state.  The elimination still runs
exactly once, so the factors are *reusable*: a Krylov application performs
triangular solves and two block regenerations per row, and no factorization.
Exact, reusable and iteration-for-iteration identical to the dense route where
both fit.  Its storage claim holds only because the generators are rebuilt from
traced leaves inside the application: closed over, their ``(Ntheta*Nzeta)``
blocks become captured constants and the unstored bands reappear
(docs/benchmarks/performance.md).

**Checkpointed, one-shot.**  ``solvax.direct.block_thomas_checkpointed_fn``
retains no band-sized state at all, at the cost of re-eliminating on every
application.  It is the route of last resort, for chains where even the Schur LU
does not fit.

The routing between them is by measured size, not preference
(:func:`_coarse_bands_fit`, :func:`_coarse_factors_fit`): the band and factor
sizes are exact allocations known from the grid before any work happens, which
is what lets an oversized deck be diverted rather than killed part way through.

The chain the three routes share is **singular without its pins**.  Its ``l = 0``
block annihilates a distribution constant on the flux surface, and the
``Nxi_for_x`` truncation leaves whole ``(x, l)`` rows identically zero.
:func:`_coarse_subsystem_block_fn` folds in all three regularizations --- the
``1e-8`` diagonal floor, identity rows on the truncated pairs, and the rank-one
``l = 0`` pin --- and every route must use it, because the floor alone still
returns ``nan``.

Fortran correspondence: ``preconditioner.F90`` (the ``preconditioner_*`` knobs)
and the PETSc ``Pmat`` idiom of production SFINCS.
"""

from __future__ import annotations

import functools
import logging
import math
import os
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

# The JAX backend is imported below; dkx/runtime.py explains why this is here.
from .runtime import configure as _configure_runtime

_configure_runtime()

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import lu_factor, lu_solve

# solvax is a core dependency (installed automatically with dkx), but keep this
# module importable without it and raise a clear error on first use so broken or
# partial environments fail with an actionable message.  This is the package's
# one solvax import guard; ``dkx.solve`` imports :func:`_require_solvax` from
# here rather than keeping a second copy of the same message.
try:
    from solvax.direct import (
        block_thomas_checkpointed_fn,
        block_thomas_factor_fn,
        block_thomas_solve,
    )
    from solvax.operators import schur_projected_precond

    _SOLVAX_IMPORT_ERROR: BaseException | None = None
except ImportError as _solvax_exc:  # pragma: no cover - exercised by env, not tests
    block_thomas_checkpointed_fn = None  # type: ignore[assignment]
    block_thomas_factor_fn = None  # type: ignore[assignment]
    block_thomas_solve = None  # type: ignore[assignment]
    schur_projected_precond = None  # type: ignore[assignment]
    _SOLVAX_IMPORT_ERROR = _solvax_exc

from dkx.drift_kinetic import KineticOperator


def _require_solvax() -> None:
    """Raise a clear error when the ``solvax`` core dependency is missing."""
    if _SOLVAX_IMPORT_ERROR is not None:
        raise ImportError(
            "dkx requires the 'solvax' package for its solver "
            "routes. solvax is a core dependency: `pip install dkx` "
            "pulls it in automatically (the `dkx[structured]` extra is "
            "a no-op alias). To install it directly: `pip install solvax` or "
            "`pip install git+https://github.com/uwplasma/SOLVAX`."
        ) from _SOLVAX_IMPORT_ERROR


def _transposed_apply(op: KineticOperator) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """The transposed matvec ``w -> A^T w`` via ``jax.linear_transpose``.

    The transposition is taken once, here, rather than on every application:
    ``jax.linear_transpose`` traces the operator to build it, and an adjoint
    applies the result several times -- a defect correction and a residual check
    at least. Taking it inside ``apply_t`` re-traced the whole operator per
    application. The returned callable belongs to the trace context it was built
    in, as it did before, so callers still build one per solve.
    """
    primal = jax.ShapeDtypeStruct((op.total_size,), jnp.float64)
    transposed = jax.linear_transpose(op.apply, primal)

    def apply_t(w: jnp.ndarray) -> jnp.ndarray:
        (out,) = transposed(w)
        return out

    return apply_t

# Multiple of physical RAM the ``"coarse"`` Krylov preconditioner's dense bands
# may claim before :func:`_coarse_bands_fit` sends the solve down the generated
# route.  Set at 1.0 -- "the arrays alone do not fit in RAM" -- because that
# needs no tuning and the measured outcomes separate cleanly on either side: on
# the 2026-08-01 upstream campaign (24 GB machine) every deck up to 16.9 GB of
# bands completed and every deck from 42.9 GB was killed.  The transient is
# charged separately, by _COARSE_BAND_RESIDENT_OVERHEAD, rather than by shrinking
# this fraction, so that the fraction stays a policy and the overhead stays a
# measurement.
_TIER2_GUARD_FRACTION = 1.0

def coarse_preconditioner_band_bytes(op: KineticOperator) -> float:
    """Bytes the ``"coarse"`` Krylov preconditioner allocates for its bands.

    Three dense ``(Ntheta*Nzeta)`` blocks per ``(species, x, L)``: the Schur LU and
    the two off-diagonal bands the dense route retains, pivots aside.  Exact for an
    untruncated deck.  With an ``Nxi_for_x`` ramp the route stores only the active
    rows (:func:`_coarse_row_layout`), so this bounds it from above and the guard
    built on it stays conservative.
    """
    n_s, n_x, n_xi, n_t, n_z = op.f_shape
    return 3.0 * n_s * n_x * n_xi * (n_t * n_z) ** 2 * 8.0

def _device_memory_stats(device: jax.Device | None = None) -> tuple[float, float] | None:
    """``(pool, free)`` bytes in the selected accelerator's JAX allocator.
    The default accelerator is used when no device is specified. Returns
    ``None`` on a CPU or when the backend does not report its pool.

    The pool is ``bytes_limit``, or ``pool_bytes`` when XLA preallocated a smaller
    one: on JAX 0.12.1 with preallocation an A4000 reports a 15.60 GiB limit and an
    11.70 GiB pool, and a 13 GiB array does not fit.
    """
    platform = jax.default_backend() if device is None else device.platform
    if platform == "cpu":
        return None
    try:
        card = jax.devices()[0] if device is None else device
        stats = card.memory_stats() or {}
    except Exception:  # noqa: BLE001 - backends without memory_stats
        return None
    sizes = [stats.get("bytes_limit")]
    if os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "true").lower() not in ("false", "0"):
        sizes.append(stats.get("pool_bytes"))  # without preallocation it is what has grown so far
    sizes = [float(v) for v in sizes if v]
    return (min(sizes), min(sizes) - float(stats.get("bytes_in_use") or 0)) if sizes else None

def _resident_memory_bytes(host: Callable[[], float | None], which: int) -> float | None:
    """Memory where the solve's arrays live: the accelerator's pool (``which=0``) or
    its free part (``which=1``) when there is one, else ``host()``.

    On a GPU the operator, the bands and the Krylov basis live in device memory: a
    Perlmutter node has 256 GB of host RAM against 40 GB per A100.  The host-side
    direct solvers (SuperLU, MUMPS) keep reading host memory.
    """
    device = _device_memory_stats()
    return host() if device is None else device[which]

def _host_memory_bytes() -> float | None:
    """Physical RAM, or ``None`` when it cannot be read on this platform."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        return float(pages) * float(os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):
        return None

def _cgroup_available_bytes(own: str = "/proc/self/cgroup", root: str = "/sys/fs/cgroup") -> float:
    """Memory left under the tightest cgroup v2 limit of this process (containers, Slurm, systemd), or infinity."""
    left = math.inf
    try:
        path = next(line[3:].strip("/") for line in Path(own).read_text().splitlines() if line.startswith("0::"))
    except (OSError, StopIteration):
        return left
    for group in (Path(root, path), *Path(root, path).parents):
        try:  # page cache on the inactive list is given back before the limit kills
            limit = float((group / "memory.max").read_text().replace("max", "inf"))
            stat = dict(line.split() for line in (group / "memory.stat").read_text().splitlines())
            used = float((group / "memory.current").read_text()) - float(stat["inactive_file"])
        except (OSError, ValueError, KeyError):
            continue
        left = min(left, max(limit - used, 0.0))
    return left

def _available_memory_bytes() -> float | None:
    """Memory the OS can hand out *now*, or ``None`` where it cannot be read.

    Physical RAM is the wrong number to size a preconditioner against, and the
    difference is not academic: ``filteredW7XNetCDF_2species_magneticDrifts_noEr``
    wants 14.3 GB of float64 factors, which passes ``14.3 <= 24.0`` on a 24 GB
    machine and then thrashes, because ~10 GB of that machine was already spoken
    for.  Measured, it ran **six hours** with its resident set oscillating between
    3.2 and 8.0 GB and 8.4 of 9.2 GB of swap in use, and produced nothing --- a
    worse outcome than the OOM kill this guard was written to prevent, because a
    kill at least ends.
    """
    try:  # Linux states it directly, and it is the honest number.
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return min(float(line.split()[1]) * 1024.0, _cgroup_available_bytes())
    except (OSError, ValueError, IndexError):
        pass
    try:  # macOS: free + inactive + speculative are all reclaimable
        out = subprocess.run(
            ["vm_stat"], capture_output=True, text=True, check=True, timeout=5
        ).stdout
        page = float(os.sysconf("SC_PAGE_SIZE"))
        wanted = ("Pages free:", "Pages inactive:", "Pages speculative:")
        pages = sum(
            float(line.split()[-1].rstrip("."))
            for line in out.splitlines()
            if line.startswith(wanted)
        )
        return pages * page if pages else None
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None

#: Resident bytes the reusable route actually costs per byte of stored factors.
#: Measured: 7.2 GB of factors peaked at 8.87 GB RSS.
_COARSE_RESIDENT_OVERHEAD = 1.25
#: The same ratio for the *dense band* route, which is not the same number and
#: must not borrow the one above.  Measured on a 62 GB box: three runs of the
#: 42.9 GB-band decks each peaked at 58.5-58.9 GB, i.e. **1.37x**, and were
#: OOM-killed 43 s in because ``42.9 * 1.25 = 53.6`` had passed a ~54 GB budget.
#: An earlier 24 GB-box note put bands at 0.69x (16.9 GB peaking at 11.7 GB);
#: that is not reproducible where there is room to materialize, so the guard
#: takes the conservative measurement.  Bands are three arrays where the factors
#: are one, so a larger transient than the factor route is what to expect.
_COARSE_BAND_RESIDENT_OVERHEAD = 1.45

#: Allocations the guard never refuses.  Refusing a few megabytes saves nothing and
#: costs a far slower route: a 7x9x16 W7-X deck (3 MB of bands) read a 0.0 GiB
#: budget while another job held the machine's memory, was sent to the one-shot
#: route and took 74.6 s warm instead of 0.4 s (office, 2026-11-16).
_COARSE_BUDGET_FLOOR = 2.0**30

def _coarse_memory_budget() -> float | None:
    """What the preconditioner may claim: available memory, else physical RAM,
    and never less than :data:`_COARSE_BUDGET_FLOOR` (or the RAM, if smaller)."""
    available = _resident_memory_bytes(_available_memory_bytes, 1)
    physical = _resident_memory_bytes(_host_memory_bytes, 0)
    if available is None:
        return physical
    return max(available, _COARSE_BUDGET_FLOOR if physical is None else min(_COARSE_BUDGET_FLOOR, physical))

def coarse_preconditioner_factor_bytes(op: KineticOperator) -> float:
    """Bytes the reusable Schur-LU-only factors retain.

    One dense ``(Ntheta*Nzeta)`` LU per active ``(species, x, L)`` row plus its pivots --- the
    two off-diagonal bands are not stored, because
    :func:`_coarse_subsystem_block_fn` regenerates them.  That is
    :func:`coarse_preconditioner_band_bytes` divided by three, plus the pivots on
    an untruncated deck.

    Exact for static ``Nxi_for_x``: each subsystem retains ``max(1, Nxi_for_x)``
    rows, and truncated identity tails have no factor. A
    traced ``Nxi_for_x`` uses the rectangular layout, since its active lengths are
    not available while compiling. The dense-band and checkpointed-route sizing
    policies intentionally remain rectangular.
    """
    _n_s, _n_x, _n_xi, n_t, n_z = op.f_shape
    _order, counts = _coarse_row_layout(op)
    blocks = float(sum(counts))
    m = float(n_t * n_z)
    return blocks * (m * m * 8.0 + m * 4.0)  # LU + int32 pivots

def _coarse_generated_peak_bytes(op: KineticOperator) -> float:
    """Memory of one application of the *generated* coarse route, its arguments included.

    Arguments: four dense ``(TZ, TZ)`` arrays for each of the ``S X`` subsystems (streaming and
    three drift parts), the ExB block and the state.  Working memory, for one subsystem at a time:
    one Schur checkpoint per ``cs = ceil(sqrt(Nxi))`` rows and one segment's recomputed factors,
    ``Nxi / cs + 3 cs`` blocks against the bands' ``3 Nxi``, and 18 blocks to generate and
    eliminate a row.  The 18 is not derived: XLA on CPU takes 15 to 17.  GPU is not measured, so
    this number is printed and no route is chosen on it.
    """
    n_s, n_x, n_xi, n_t, n_z = op.f_shape
    cs = math.isqrt(n_xi - 1) + 1 if n_xi > 1 else 1
    blocks = 4 * n_s * n_x + 1 + -(-n_xi // cs) + 3 * cs + 18
    return (blocks * (n_t * n_z) ** 2 + op.f_size) * 8.0

def _coarse_bands_fit(
    op: KineticOperator, itemsize: int = 8, *, indexed_in_loop: bool = False,
    gpu_krylov_memory: tuple[float, int] | None = None,
) -> bool:
    """Whether the coarse preconditioner's dense bands fit this machine.

    Measured on the 2026-08-01 upstream campaign: five decks were killed by the OS
    55-90 s in, at 13-15 GB resident on a 24 GB machine, having produced nothing --
    the least debuggable failure there is, and avoidable because
    :func:`coarse_preconditioner_band_bytes` is exact up front.
    An unreadable memory size also keeps the dense route, rather than demoting
    a working deck on a guess.

    The budget is *available* memory, not physical RAM: see
    :func:`_available_memory_bytes` for the six-hour thrash that measuring
    against physical RAM admits.
    """
    bands = coarse_preconditioner_band_bytes(op) * itemsize / 8
    build_peak = bands * _COARSE_BAND_RESIDENT_OVERHEAD
    if gpu_krylov_memory is not None:
        budget, krylov_workspace = gpu_krylov_memory
        solve_storage = bands + 4 * op.f_size
        if indexed_in_loop:
            # XLA copies the stored rows into the layout used by the speed loop.
            _, counts = _coarse_row_layout(op)
            angles = op.n_theta * op.n_zeta
            solve_storage += sum(counts) * (3 * angles**2 * itemsize + 4 * angles)
        return max(build_peak, solve_storage + krylov_workspace) <= budget
    budget = _coarse_memory_budget()
    return budget is None or build_peak <= _TIER2_GUARD_FRACTION * budget

def _coarse_factors_fit(
    op: KineticOperator, *, gpu_krylov_memory: tuple[float, int] | None = None,
) -> bool:
    """Whether the reusable Schur-LU-only factors fit where the bands did not.

    Same guard, same fraction, one third of the arrays --- so a deck that misses
    the dense route by less than 3x lands here rather than on the one-shot
    checkpointed route, and keeps reusable factors.  That distinction is the
    whole cost model: a preconditioner is applied tens of times per solve, and
    only this side of the branch amortizes its elimination over them.

    Against *available* memory and with the measured resident overhead, because
    this is the branch where getting it wrong hurts most: the factors are held
    for the life of the preconditioner, so a set that does not fit does not get
    killed, it thrashes (:func:`_available_memory_bytes`).
    """
    factors = coarse_preconditioner_factor_bytes(op)
    build_peak = factors * _COARSE_RESIDENT_OVERHEAD
    if gpu_krylov_memory is not None:
        budget, krylov_workspace = gpu_krylov_memory
        # XLA keeps one copy alongside the indexed substitution scan.
        return max(build_peak, 2 * factors + krylov_workspace) <= budget
    budget = _coarse_memory_budget()
    return budget is None or build_peak <= _TIER2_GUARD_FRACTION * budget

def _coarse_route_preamble(
    op: KineticOperator, gpu_krylov_memory: tuple[float, int] | None = None,
) -> str:
    """Report allocation estimates in the units used by the guard."""
    if gpu_krylov_memory is None:
        budget = _coarse_memory_budget()
        krylov_note = ""
    else:
        budget, workspace = gpu_krylov_memory
        krylov_note = f" ({workspace / 2**30:.2f} GiB GCROT workspace during the solve)"
    return (
        f"coarse dense-band estimate {coarse_preconditioner_band_bytes(op) / 2**30:.1f} GiB "
        f"({op.n_theta}x{op.n_zeta} angular grid, Nxi={op.n_xi}, "
        f"{op.n_species} species, Nx={op.n_x}); memory guard budget "
        f"{'unknown' if budget is None else format(budget / 2**30, '.1f')} GiB{krylov_note}. "
    )

def _coarse_memory_scope() -> str:
    """Keep allocation estimates separate from solve qualification."""
    return (
        " Estimates exclude full process RSS; convergence and runtime are not guaranteed. "
        "Use more available memory or reduce Ntheta/Nzeta or Nxi and recheck resolution."
    )

def _coarse_reusable_fallback_message(
    op: KineticOperator, gpu_krylov_memory: tuple[float, int] | None = None,
) -> str:
    """Describe retained factors and the extra work per substitution."""
    return (
        f"{_coarse_route_preamble(op, gpu_krylov_memory)}Keeping Schur LU factors with "
        f"solvax block_thomas_factor_fn(store_offdiagonals=False): "
        f"{coarse_preconditioner_factor_bytes(op) / 2**30:.1f} GiB at "
        f"float64. Factors are reused across Krylov applications; "
        f"each substitution regenerates the off-diagonal blocks without refactorization."
        f"{_coarse_memory_scope()}"
    )

def _coarse_generated_fallback_message(
    op: KineticOperator, gpu_krylov_memory: tuple[float, int] | None = None,
) -> str:
    """Describe checkpointed recomputation without promising completion."""
    return (
        f"{_coarse_route_preamble(op, gpu_krylov_memory)}"
        f"Schur LU estimate {coarse_preconditioner_factor_bytes(op) / 2**30:.1f} GiB "
        f"at float64 also fails admission. Using solvax "
        f"block_thomas_checkpointed_fn, estimated memory "
        f"{_coarse_generated_peak_bytes(op) / 2**30:.2f} GiB. "
        f"Each Krylov application repeats the elimination instead of reusing factors."
        f"{_coarse_memory_scope()}"
    )

#: Legendre rows that keep the magnetic drifts in the coarse operator, matching
#: Fortran's ``preconditioner_magnetic_drifts_max_L`` default
#: (``globalVariables.F90:212``; the loop bound at ``populateMatrix.F90`` 544/671).
#: Only the L-diagonal half is carried --- the L+-2 half would make the chain
#: pentadiagonal, which block-Thomas cannot factor.
_COARSE_DRIFT_MAX_L = 2

def _truncated_coefficients(op: KineticOperator) -> dict[str, jnp.ndarray]:
    """Compact per-term coefficient matrices for the on-the-fly Legendre blocks.

    Mirrors :meth:`KineticOperator.legendre_blocks` exactly (same analytic
    streaming/mirror/ExB/PAS coefficients), but keeps only the per-term factors
    so the ``(m, m)`` blocks can be assembled inside
    ``solvax.direct.block_thomas_truncated_fn`` without ever materializing the
    full ``(n_xi, ...)`` bands.  Everything here is a differentiable function of
    the operator pytree, so gradients flow to the physics inputs.
    """
    n_tz = op.n_theta * op.n_zeta
    eye_t = jnp.eye(op.n_theta, dtype=jnp.float64)
    eye_z = jnp.eye(op.n_zeta, dtype=jnp.float64)
    d_theta_tz = jnp.kron(op.ddtheta, eye_z)
    d_zeta_tz = jnp.kron(eye_t, op.ddzeta)

    sqrt_t_over_m = jnp.sqrt(op.t_hat / op.m_hat)  # (S,)
    v_theta = (op.b_hat_sup_theta / op.b_hat).reshape((-1,))
    v_zeta = (op.b_hat_sup_zeta / op.b_hat).reshape((-1,))
    stream = sqrt_t_over_m[:, None, None] * (
        v_theta[None, :, None] * d_theta_tz[None, :, :]
        + v_zeta[None, :, None] * d_zeta_tz[None, :, :]
    )  # (S, TZ, TZ)
    mirror_geom = op.b_hat_sup_theta * op.db_hat_dtheta + op.b_hat_sup_zeta * op.db_hat_dzeta
    mirror = -sqrt_t_over_m[:, None] * (mirror_geom / (2.0 * op.b_hat**2)).reshape((-1,))[None, :]
    if op.with_exb:
        coef_theta, coef_zeta = op._exb_coefficients()
        exb = (
            coef_theta.reshape((-1,))[:, None] * d_theta_tz
            + coef_zeta.reshape((-1,))[:, None] * d_zeta_tz
        )  # (TZ, TZ)
    else:
        exb = jnp.zeros((n_tz, n_tz), dtype=jnp.float64)

    b0 = jnp.ones((n_tz,), dtype=jnp.float64)
    c0 = op._fs_average_factor().reshape((-1,))
    pas_coef = op.pas.coef if op.pas is not None else jnp.zeros(
        (op.n_species, op.n_x, op.n_xi), dtype=jnp.float64
    )  # (S, X, L)
    # Conditioning-friendly rank-one scale per (S, X) (any nonzero value is
    # algebraically exact) - identical recipe to the benchmark's TruncatedTier1.
    exb_diag_mean = jnp.mean(jnp.abs(jnp.diagonal(exb)))
    scale = jnp.mean(jnp.abs(pas_coef), axis=2) + exb_diag_mean  # (S, X)
    scale = jnp.where(scale > 0.0, scale, 1.0)
    gamma = scale / jnp.max(jnp.abs(c0))  # (S, X)
    return {
        "stream": stream, "mirror": mirror, "exb": exb, "pas": pas_coef,
        "cl": op.xi_coupling_lower, "cu": op.xi_coupling_upper,
        "b0": b0, "c0": c0, "gamma": gamma,
    }  # fmt: skip

def _truncated_blocks(
    params: tuple[jnp.ndarray, ...],
    k: jnp.ndarray,
    *,
    n_xi: int,
    shift_border: bool,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Analytic ``(L_k, D_k, U_k)`` as a pure function of ``(params, k)``.

    ``params`` carries every differentiable array entering the blocks
    (``(stream, mirror, pas_row, x_val, gamma, exb, b0, c0, cl, cu)``) so the
    same function serves both the legacy closure form (via
    :func:`_truncated_block_fn`) and solvax's structure-preserving
    ``params``/``adjoint_window`` custom VJP, which requires the
    differentiable inputs to be explicit arguments rather than closed-over
    tracers.  Only the static ints/bools stay in the closure.
    """
    stream, mirror, pas_row, x_val, gamma, exb, b0, c0, cl, cu = params
    m = exb.shape[0]
    idx = jnp.arange(m)
    kf = k.astype(jnp.float64)
    cl_k = jnp.take(cl, k)
    lower = (x_val * cl_k) * stream
    lower = lower.at[idx, idx].add((x_val * (-cl_k * (kf - 1.0))) * mirror)
    cu_k = jnp.take(cu, jnp.minimum(k, n_xi - 1))
    upper = (x_val * cu_k) * stream
    upper = upper.at[idx, idx].add((x_val * (cu_k * (kf + 2.0))) * mirror)
    diag = exb.at[idx, idx].add(jnp.take(pas_row, k))
    if shift_border:
        diag = jnp.where(k == 0, diag + gamma * jnp.outer(b0, c0), diag)
    return lower, diag, upper

def _truncated_params(
    coef: dict[str, jnp.ndarray],
    stream: jnp.ndarray,
    mirror: jnp.ndarray,
    pas_row: jnp.ndarray,
    x_val: jnp.ndarray,
    gamma: jnp.ndarray,
) -> tuple[jnp.ndarray, ...]:
    """The differentiable-parameter pytree consumed by :func:`_truncated_blocks`."""
    return (
        stream, mirror, pas_row, x_val, gamma,
        coef["exb"], coef["b0"], coef["c0"], coef["cl"], coef["cu"],
    )

def _truncated_block_fn(
    coef: dict[str, jnp.ndarray],
    n_xi: int,
    stream: jnp.ndarray,
    mirror: jnp.ndarray,
    pas_row: jnp.ndarray,
    x_val: jnp.ndarray,
    gamma: jnp.ndarray,
    *,
    shift_border: bool,
) -> Callable[[jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
    """Analytic ``(L_k, D_k, U_k)`` for one (species, x) subsystem - as legendre_blocks.

    With ``shift_border`` the rank-one border ``gamma * outer(b0, c0)`` is added
    to the ``l=0`` diagonal block (the exact ``A~ = A + gamma B C`` absorption);
    without it the raw physical blocks are returned (used for residual checks).
    The block algebra lives in :func:`_truncated_blocks`; this wrapper only
    closes over the parameter pytree for the legacy index-only signature.
    """
    params = _truncated_params(coef, stream, mirror, pas_row, x_val, gamma)

    def block_fn(k: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return _truncated_blocks(params, k, n_xi=n_xi, shift_border=shift_border)

    return block_fn

def _dense_collision_diagonal(mat: jnp.ndarray) -> jnp.ndarray:
    """(S, X, L) self-species, x-diagonal reduction of a dense collision block.

    ``mat`` is the ``(S, S, L, X, X)`` block layout shared by the Fokker-Planck
    (``op.fp.mat``, ``collisionOperator=1``) and improved-Sugama
    (``op.sugama.mat``, ``collisionOperator=3``) operators.  Keeping only
    ``mat[s, s, l, x, x]`` is the Fortran ``preconditioner_species=1`` +
    ``preconditioner_x=1`` simplification: it drops the cross-species and
    off-x-diagonal coupling - for the improved Sugama operator this discards the
    field-particle (momentum/energy-restoring) back-reaction entirely - leaving
    a PAS-like coefficient (diagonal in everything but L).  The dropped terms
    only degrade the *preconditioner*; the full operator GCROT solves keeps
    them, so the recycled Krylov iteration corrects the approximation.
    """
    coef = jnp.diagonal(mat, axis1=0, axis2=1)  # (L, X, X, S)
    coef = jnp.diagonal(coef, axis1=1, axis2=2)  # (L, S, X)
    return jnp.transpose(coef, (1, 2, 0))  # (S, X, L)

def _collision_phi1_diagonal(op: KineticOperator) -> jnp.ndarray:
    """(S, X, L) self-species, x-diagonal of the Phi1-in-collision operator.

    The ``includePhi1InCollisionOperator`` Fokker-Planck operator
    (``op.fp_phi1``, ``collisionOperator=0`` with poloidally varying densities)
    stores its coefficients as compact ``k_nu``/``k_cd``/``k_ce``/``k_rosen``
    kernels (not a dense ``(S,S,L,X,X)`` ``mat``), so its coarse diagonal cannot
    be sliced like :func:`_dense_collision_diagonal`.  It is however *diagonal in
    L and in ``(theta, zeta)``* (collisions are local in real space), so probing
    one constant-in-angle unit block per ``(species, x)`` and reading the
    angle-averaged self ``(s, x, l)`` response recovers the exact self-species
    x-diagonal ``preconditioner_species=1 + preconditioner_x=1`` reduction --
    the same PAS-like coefficient the ``op.fp``/``op.sugama`` branches take.  The
    densities are evaluated at ``Phi1=0`` (``n_pol=nHat``); the small Phi1 shift
    only perturbs the *preconditioner* diagonal, which GCROT corrects.
    """
    from dkx.collisions import apply_fokker_planck_v3_phi1  # noqa: PLC0415

    n_s, n_x, n_xi, n_t, n_z = op.f_shape
    ph = jnp.zeros((n_t, n_z), dtype=jnp.float64)
    k = n_s * n_x
    probes = jnp.eye(k, dtype=jnp.float64).reshape(k, n_s, n_x, 1, 1, 1) * jnp.ones(
        (1, 1, 1, n_xi, n_t, n_z), dtype=jnp.float64
    )
    y = jax.vmap(lambda f: apply_fokker_planck_v3_phi1(op.fp_phi1, f, phi1_hat=ph))(probes)
    factor = op._fs_average_factor()  # (T, Z)
    y_avg = jnp.einsum("tz,ksxltz->ksxl", factor, y) / jnp.sum(factor)
    y_avg = y_avg.reshape(n_s, n_x, n_s, n_x, n_xi)
    idx_s = jnp.arange(n_s)[:, None]
    idx_x = jnp.arange(n_x)[None, :]
    return y_avg[idx_s, idx_x, idx_s, idx_x, :]  # (S, X, L)

def _materialize_borders(op: KineticOperator) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Exact border columns ``B`` (f_size, extra) and rows ``C`` (extra, f_size).

    Probed from the operator itself (``extra_size`` matvecs + ``extra_size``
    transposed matvecs - cheap: the border is tiny).
    """
    n, fs, ex = op.total_size, op.f_size, op.extra_size
    basis = jnp.zeros((n, ex), dtype=jnp.float64)
    basis = basis.at[fs + jnp.arange(ex), jnp.arange(ex)].set(1.0)
    b_cols = jax.vmap(op.apply, in_axes=1, out_axes=1)(basis)[:fs]
    apply_t = _transposed_apply(op)
    c_rows = jax.vmap(apply_t, in_axes=1, out_axes=1)(basis)[:fs].T
    return b_cols, c_rows

def _materialize_full_border(
    op: KineticOperator,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Border columns ``B``, rows ``C``, and border-border block ``D`` of a Phi1 op.

    For a Phi1-augmented operator the whole block after the f-block --
    ``[ Phi1(theta,zeta) | lambda | sources ]`` of size ``p = phi1_size +
    extra_size`` -- is treated as the border of ``[[A, B], [C, D]]``.  Unlike
    the plain constraint border (``[[A, B], [C, 0]]``), ``D`` is *nonzero*: the
    quasineutrality rows carry the adiabatic ``Phi1`` diagonal and the ``+lambda``
    coupling, and the ``<Phi1>=0`` row couples ``Phi1`` (populateMatrix.F90 QN
    block).  All three pieces are probed exactly from the Jacobian JVP
    (:meth:`KineticOperator.apply`, which is ``d residual_phi1`` at
    ``phi1_lin_state``) and its transpose -- ``p`` forward + ``p`` transposed
    matvecs, cheap because the border (``~Ntheta*Nzeta``) is small.

    Returns ``(b_cols, c_rows, d_block)`` with shapes ``(f_size, p)``,
    ``(p, f_size)`` and ``(p, p)``.
    """
    n, fs = op.total_size, op.f_size
    p = n - fs
    basis = jnp.zeros((n, p), dtype=jnp.float64)
    basis = basis.at[fs + jnp.arange(p), jnp.arange(p)].set(1.0)
    applied = jax.vmap(op.apply, in_axes=1, out_axes=1)(basis)  # (n, p)
    b_cols = applied[:fs]  # f-rows response to the border columns
    d_block = applied[fs:]  # border-rows response to the border columns
    apply_t = _transposed_apply(op)
    c_rows = jax.vmap(apply_t, in_axes=1, out_axes=1)(basis)[:fs].T
    return b_cols, c_rows, d_block

# Invertibility floor of the coarse f-block, relative to the operator's own band
# magnitude.  1e-8 is tiny enough to leave a real diagonal -- and the tightly
# clustered preconditioning it gives -- untouched, yet keeps an all-zero-diagonal
# collisionless deck out of an exact-zero pivot.
_COARSE_DIAGONAL_FLOOR = 1e-8

def _l0_pin_gamma(defect: jnp.ndarray, band: jnp.ndarray, c0: jnp.ndarray) -> jnp.ndarray:
    """``(S, X)`` weight of the rank-one ``ones (x) c0`` pin on the ``l = 0`` block.

    The simplified ``l = 0`` diagonal block ``A_0`` has one *known* null vector: a
    distribution constant on the flux surface, annihilated by streaming, by the
    mirror force, by ExB, and by pitch-angle scattering (``nu l(l+1)/2 = 0`` at
    ``l = 0``).  ``defect = max_i |sum_j (A_0)_ij|`` is exactly that vector's
    residual, so it measures how singular ``A_0`` really is in the one direction
    this pin removes -- and it is what makes the pin adaptive rather than
    unconditional.  With ``sum_j (ones (x) c0)_ij = sum(c0)`` the added row sum is
    ``gamma sum(c0)``, so ``gamma sum(c0) = max(0, floor * band - defect)`` tops
    the constant direction up to the isotropic floor's level where the block
    really is singular there and switches the pin off completely -- ``gamma = 0``
    -- as soon as the block's own ``l = 0`` diagonal exceeds it.  Sizing it by the
    floor rather than by the mean ``|diagonal|`` over *all* ``L`` (which the
    ``nu l(l+1)/2`` collision diagonal makes ~1e3 times larger at high ``l``)
    is what keeps the coarse operator close to the operator it preconditions.
    """
    return jnp.maximum(_COARSE_DIAGONAL_FLOOR * band - defect, 0.0) / jnp.sum(c0)

def _coarse_subsystem_block_fn(
    coef: dict[str, jnp.ndarray], n_xi: int, sub: tuple[jnp.ndarray, ...], *,
    drop_l_coupling: bool, floor: jnp.ndarray | None = None, gamma: jnp.ndarray | None = None,
) -> Callable[[jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]]:  # fmt: skip
    """``(L_j, D_j, U_j)`` of one coarse subsystem from a traced ``j``, pins folded in.

    ``sub`` is ``(stream, mirror, pas_row, x, mask_row, coll_row)``; ``floor`` and
    ``gamma`` add the three regularizations that make the chain invertible -- floor,
    identity rows on the ``(x, l)`` pairs ``Nxi_for_x`` truncates, rank-one pin of the
    ``l = 0`` null vector -- all load-bearing (floor alone leaves it singular and the
    solve returns ``nan``), and ``None`` gives the unregularized blocks that size them.
    ``j`` is traced, which is why :meth:`KineticOperator.legendre_blocks` cannot serve.
    """
    stream, mirror, pas_row, x_val, mask_row, coll_row, d1, d2, d3, dxi = sub
    params = _truncated_params(
        coef, stream, mirror, pas_row, x_val, jnp.asarray(0.0, dtype=jnp.float64)
    )
    idx = jnp.arange(int(stream.shape[0]))
    l0_pin = None if gamma is None else gamma * jnp.outer(coef["b0"], coef["c0"])

    def block_fn(j: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        lower, diag, upper = _truncated_blocks(params, j, n_xi=n_xi, shift_border=False)
        # ``legendre_blocks`` bakes the Nxi_for_x row/column masks into every block
        # and zeroes the off-diagonal blocks at the ends of the chain; do that here.
        m_j = jnp.take(mask_row, j)
        m_lo = jnp.where(j > 0, jnp.take(mask_row, jnp.maximum(j - 1, 0)), 0.0)
        m_up = jnp.where(j < n_xi - 1, jnp.take(mask_row, jnp.minimum(j + 1, n_xi - 1)), 0.0)
        lower, upper, diag = lower * (m_j * m_lo), upper * (m_j * m_up), diag * m_j
        if drop_l_coupling:
            lower, upper = jnp.zeros_like(lower), jnp.zeros_like(upper)
        added = jnp.take(coll_row, j) * m_j
        if floor is not None:
            added = added + floor + (1.0 - m_j)
        diag = diag.at[idx, idx].add(added)
        # Magnetic drifts, L-diagonal half only, up to _COARSE_DRIFT_MAX_L --- the
        # rows Fortran keeps.  d1/d2/d3/dxi already carry base, the geometric
        # factors and x^2; only the scalar L coefficients are left.
        dc = KineticOperator.magnetic_drift_diagonal_coefficients(j)
        keep = jnp.where(j <= _COARSE_DRIFT_MAX_L, 1.0, 0.0) * m_j
        diag = diag + keep * (dc["c1"] * d1 + dc["c2"] * d2 + dc["c3"] * d3)
        diag = diag.at[idx, idx].add(keep * dc["xi"] * dxi)
        if l0_pin is not None:
            diag = diag + jnp.where(j == 0, 1.0, 0.0) * l0_pin
        return lower, diag, upper

    return block_fn

def _strip_for_coarse(op: KineticOperator) -> KineticOperator:
    """The SFINCS-simplified operator the coarse preconditioner is built from.

    Everything that breaks the block-tridiagonal-in-``L`` structure is dropped:
    the dense collision operators (reduced to an x-diagonal separately), the
    ``E_r`` ``xDot``/``xiDot`` terms, the tangential magnetic drifts and the
    ``Phi1`` coupling.  GCROT corrects for all of it.
    """
    return replace(
        op, fp=None, sugama=None, fp_phi1=None, with_er_xidot=False, with_er_xdot=False,
        with_magnetic_drifts=False, external_phi1_hat=None, include_phi1=False,
        include_phi1_in_kinetic=False,
    )  # fmt: skip

def _coarse_pinned_block_fns(
    coef: dict[str, jnp.ndarray], n_xi: int, subs: list[tuple[jnp.ndarray, ...]],
    floor: jnp.ndarray, gamma: jnp.ndarray, drop_l_coupling: bool,
) -> list[Callable[[jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]]]:  # fmt: skip
    """The pinned row generators, rebuilt from whatever arrays are handed in.

    Split from :func:`_coarse_generated_block_data` so the generators can be
    rebuilt *inside* a jitted application from traced leaves; see
    :func:`build_coarse_preconditioner` for why that matters.
    """
    return [
        _coarse_subsystem_block_fn(
            coef, n_xi, sub, drop_l_coupling=drop_l_coupling,
            floor=floor[b], gamma=gamma[b],
        )  # fmt: skip
        for b, sub in enumerate(subs)
    ]

@functools.partial(jax.jit, static_argnames=("n_xi", "drop_l_coupling"))
def _coarse_row_stats(coef, subs, *, n_xi: int, drop_l_coupling: bool):
    """``(band, l = 0 defect)`` of every unregularized chain.

    Reductions over ``L``, not storage: one live block per step, and ``lax.map``
    rather than ``vmap`` so a step holds one subsystem's blocks, not the batch's.
    """

    def stats(sub):
        block_fn = _coarse_subsystem_block_fn(coef, n_xi, sub, drop_l_coupling=drop_l_coupling)

        def step(worst, j):
            lo, di, up = block_fn(j)
            return jnp.maximum(worst, jnp.max(jnp.abs(jnp.stack([lo, di, up])))), None

        start = jnp.asarray(0.0, dtype=jnp.float64)
        band, _ = jax.lax.scan(step, start, jnp.arange(n_xi, dtype=jnp.int32))
        diag0 = block_fn(jnp.asarray(0, dtype=jnp.int32))[1]
        return band, jnp.max(jnp.abs(jnp.sum(diag0, axis=-1)))

    return jax.lax.map(stats, subs)

def _coarse_generated_block_data(
    op: KineticOperator, coef: dict[str, jnp.ndarray], mask: jnp.ndarray,
    coll_diag: jnp.ndarray | None, c0: jnp.ndarray, drop_l_coupling: bool,
    *, stacked: bool = False,
) -> tuple[list[tuple[jnp.ndarray, ...]], jnp.ndarray, jnp.ndarray]:  # fmt: skip
    """``(subs, floor, gamma)`` --- every array the pinned row generators close over.

    Returned as data rather than baked into closures so that a caller who needs
    the generators on the far side of a jit boundary can pass these across as
    arguments and rebuild them there with :func:`_coarse_pinned_block_fns`.
    ``subs`` is one tuple per subsystem, or with ``stacked`` one tuple of arrays
    with a leading subsystem axis, the form :func:`_factor_coarse_rows` takes.

    ``band``, the ``l = 0`` defect and the mean diagonal come from
    :func:`_coarse_row_stats`, streamed off the unregularized generator.
    """
    n_s, n_x, n_xi = op.n_species, op.n_x, op.n_xi
    batch = n_s * n_x
    mask_b = jnp.tile(mask, (n_s, 1))  # (B, L)
    zeros = jnp.zeros((batch, n_xi), dtype=jnp.float64)
    n_tz = op.n_theta * op.n_zeta
    parts = op.magnetic_drift_diagonal_parts()
    if parts is None:
        z_mat = jnp.zeros((batch, n_tz, n_tz), dtype=jnp.float64)
        d1 = d2 = d3 = z_mat
        dxi = jnp.zeros((batch, n_tz), dtype=jnp.float64)
    else:
        # Fold x^2 and the species index in here, so the generator carries three
        # (TZ, TZ) matrices per subsystem instead of the six per species plus a
        # per-row combination --- and so every leaf crosses the jit boundary as
        # data (see build_coarse_preconditioner on captured constants).
        x2 = jnp.tile(op.x * op.x, n_s)[:, None, None]  # (B,1,1)
        rep = lambda m: jnp.repeat(m, n_x, axis=0)  # noqa: E731  (S,..)->(B,..)
        d1 = x2 * rep(parts["mt1"] + parts["mz1"])
        d2 = x2 * rep(parts["mt2"] + parts["mz2"])
        d3 = x2 * rep(parts["mt3"] + parts["mz3"])
        dxi = x2[:, :, 0] * rep(parts["xi"])
    subs = (
        jnp.repeat(coef["stream"], n_x, axis=0), jnp.repeat(coef["mirror"], n_x, axis=0),
        coef["pas"].reshape(batch, n_xi), jnp.tile(op.x, n_s), mask_b,
        zeros if coll_diag is None else coll_diag.reshape(batch, n_xi),
        d1, d2, d3, dxi,
    )  # fmt: skip
    band, defect = _coarse_row_stats(
        coef, subs, n_xi=n_xi, drop_l_coupling=bool(drop_l_coupling)
    )  # (B,), (B,)
    band = jnp.where(band > 0.0, band, 1.0)
    floor = _COARSE_DIAGONAL_FLOOR * band  # (B,)
    gamma = _l0_pin_gamma(defect.reshape(n_s, n_x), band.reshape(n_s, n_x), c0).reshape(-1)
    return (subs if stacked else list(zip(*subs))), floor, gamma


_LAYOUTS: dict = {}


def _interned(layout: tuple) -> tuple:
    """One object per distinct layout. SOLVAX keys a compiled solve on the identity of
    the static values a preconditioner closes over, so an equal layout rebuilt for each
    Newton step would compile (and keep) a new executable every time."""
    return _LAYOUTS.setdefault(layout, layout)


def _coarse_row_layout(op: KineticOperator) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """``(order, counts)``: which subsystems the dense route factors at each Legendre row.

    Subsystem ``b = s * n_x + x`` keeps rows ``l < Nxi_for_x[x]``, and never fewer
    than one, because the ``l = 0`` pin is not masked.  Past that cut the mask zeroes
    both off-diagonal blocks on either side, and the diagonal is ``(1 + floor) I``,
    so those rows are an uncoupled scaled identity that needs no factor.

    ``order`` lists the subsystems longest chain first (stably), so the ``counts[l]``
    subsystems active at row ``l`` are ``order[:counts[l]]``: every row's set is a
    prefix of the row before it, and the coupling between rows ``l`` and ``l + 1``
    pairs the first ``counts[l + 1]`` entries of each.  A traced ``n_xi_for_x`` has
    no static lengths and keeps the full rectangle.

    Ties break on the speed and then the species, so one speed's subsystems are
    adjacent in every row: a chain's length depends only on its speed, so the
    entries before a speed's group are at least as long and stay active for as
    long, which puts that group at the same static offset in every row it is
    active in.  :func:`_split_factors_by_speed` slices one speed's chain
    there.
    """
    batch = op.n_species * op.n_x
    if isinstance(op.n_xi_for_x, jax.core.Tracer):
        order = tuple(s * op.n_x + x for x in range(op.n_x) for s in range(op.n_species))
        return _interned((order, (batch,) * op.n_xi))
    keep = [min(max(int(n), 1), op.n_xi) for n in np.asarray(op.n_xi_for_x)]
    length = [keep[b % op.n_x] for b in range(batch)]
    order = tuple(sorted(range(batch), key=lambda b: (-length[b], b % op.n_x, b // op.n_x)))
    counts = tuple(sum(n > ell for n in length) for ell in range(max(length)))
    return _interned((order, counts))


def _coarse_chain_lengths(rows: tuple[tuple[int, ...], tuple[int, ...]]) -> tuple[int, ...]:
    """Static active-chain length for each original subsystem index."""
    order, counts = rows
    lengths = [0] * len(order)
    for count in counts:
        for subsystem in order[:count]:
            lengths[subsystem] += 1
    return tuple(lengths)


def _factor_coarse_active_chains(gen, *, rows: tuple, n_xi: int, drop_l_coupling: bool):
    """Factor each generated chain through its last non-identity row only.

    One compiled program per chain length, with the generator arrays as arguments:
    run eagerly, each chain's elimination scan closed over freshly built generators
    and compiled again on every solve (ten compilations and ~60 MB of process memory
    per solve on a 10-chain deck).  One call per chain, not one program for all of
    them, so the working set stays one chain's.
    """
    coef, subs, floor, gamma = gen
    lengths = _coarse_chain_lengths(rows)
    return tuple(
        _factor_chain(coef, sub, floor[b], gamma[b], n_xi=n_xi, length=length, drop_l_coupling=drop_l_coupling)
        for b, (sub, length) in enumerate(zip(subs, lengths, strict=True))
    ), lengths


@functools.partial(jax.jit, static_argnames=("n_xi", "length", "drop_l_coupling"))
def _factor_chain(coef, sub, floor, gamma, *, n_xi, length, drop_l_coupling):
    block_fn = _coarse_subsystem_block_fn(coef, n_xi, sub, drop_l_coupling=drop_l_coupling, floor=floor, gamma=gamma)
    return replace(block_thomas_factor_fn(block_fn, length, store_offdiagonals=False), block_fn=None)


#: Largest 1-norm condition number of a Legendre-row block for which its explicit
#: inverse replaces the LU in the apply.  Inverting loses ``cond * eps`` and the
#: inverse loses what an LU solve keeps on a near-singular block: the 2-species
#: magnetic-drift test deck (cond up to 1e16) went from 18 GCROT iterations to
#: 6000 without converging.  The choice is made per row: the ill-conditioned rows
#: are the lowest Legendre ones (W7-X PAS, 672,610 unknowns: l = 0 at 6e9, every
#: other row below 3e6; HSX PAS: l = 0 to 4, up to 2.5e10), so the other rows keep
#: their inverses and nothing is eliminated twice.
_INVERSE_COND_LIMIT = 1e7


#: Products with float32 factors.  XLA's default precision on an Ampere or newer GPU
#: rounds float32 operands to TF32 (10-bit mantissa): on an A100 that moved the
#: Phi1 test deck's coarse map by 0.33 against 3e-4 in float32.
_mm = functools.partial(jnp.matmul, precision=jax.lax.Precision.HIGHEST)


def _row_solve(solver: tuple, v, *, transpose: bool):
    """``Delta^-1 v`` (or ``Delta^-T v``) for every active chain of one row.

    ``solver`` is ``(inverse,)``, applied as a batched product, or ``(lu, piv)``,
    applied as triangular solves.
    """
    if len(solver) == 1:
        return jax.vmap(lambda b, x: _mm(x, b) if transpose else _mm(b, x))(solver[0], v)
    return jax.vmap(lambda a, q, b: lu_solve((a, q), b, trans=1 if transpose else 0))(*solver, v)


def _row_segments(counts: tuple[int, ...]) -> tuple[tuple[int, int, int], ...]:
    """``(start, stop, count)`` runs of Legendre rows with the same active chains: at most
    ``n_x`` of them, since a chain's length depends only on its speed."""
    cuts = [0, *(l for l in range(1, len(counts)) if counts[l] != counts[l - 1]), len(counts)]
    return tuple((a, b, counts[a]) for a, b in zip(cuts, cuts[1:]))


@functools.partial(
    jax.jit, static_argnames=("n_xi", "rows", "drop_l_coupling", "inverse", "store")
)
def _factor_coarse_rows(
    coef, subs, floor, gamma, *, n_xi: int, rows: tuple, drop_l_coupling: bool,
    inverse: bool = False, store=None,
):  # fmt: skip
    """Block-Thomas elimination of every active row, one Legendre row at a time.

    Row ``l`` generates the blocks of its ``counts[l]`` active subsystems together,
    subtracts the Schur coupling of the ``counts[l + 1]`` that continue to row
    ``l + 1``, and factors them in one batched LU: the recurrence
    ``solvax.direct.block_thomas_factor_fn`` runs per chain, batched across chains.
    No band exists before elimination, the retained state is three ``m x m`` blocks
    per active row plus pivots, and the working set is one row's blocks.  The
    generator arrays are arguments, never closures, so none becomes a captured
    constant (tests/test_coarse_precond_constants.py).

    One ``lax.scan`` per run of equal ``counts`` (:func:`_row_segments`) eliminates the
    rows, so the program does not grow with ``Nxi``; a run starts from the row above
    it padded with identity solves and zero couplings, which subtract nothing.
    Returns, per run, the stacked rows ``(delta, delta_piv, lower, upper)``, each
    shaped ``(rows, counts[l], ...)``, and the largest 1-norm condition number of a
    row block.  With ``inverse`` each run also carries ``ok``, shaped ``(rows,)``:
    ``delta`` is the explicit inverse on the rows whose blocks are all within
    :data:`_INVERSE_COND_LIMIT` and the LU on the others, and the Schur update below
    each row uses the same choice.  Without it ``delta`` is the LU.  ``store`` keeps the returned blocks at that (lower) precision,
    the elimination itself staying in float64.
    """
    order, counts = rows
    take = functools.partial(jnp.take, indices=jnp.asarray(order), axis=0)
    subs, floor, gamma = jax.tree_util.tree_map(take, (subs, floor, gamma))

    def row_blocks(sub, fl, ga, ell):
        generate = _coarse_subsystem_block_fn(
            coef, n_xi, sub, drop_l_coupling=drop_l_coupling, floor=fl, gamma=ga
        )
        return generate(ell)

    block = jax.eval_shape(
        row_blocks, tuple(a[0] for a in subs), floor[0], gamma[0], jnp.zeros((), jnp.int32)
    )[1]
    m, low = block.shape[-1], block.dtype

    def step(nxt, ell, c):
        head = (tuple(a[:c] for a in subs), floor[:c], gamma[:c])
        lower, diag, upper = jax.vmap(row_blocks, in_axes=(0, 0, 0, None))(*head, ell)
        mat, piv, below = nxt[0], nxt[1], nxt[2]
        coupled = jax.lax.cond(
            nxt[4],
            lambda: _row_solve((mat,), below, transpose=False),
            lambda: _row_solve((mat, piv), below, transpose=False),
        ) if inverse else _row_solve((mat, piv), below, transpose=False)
        diag = diag - upper @ coupled
        lu, piv = jax.vmap(lu_factor)(diag)
        if not inverse:
            return (lu, piv, lower, upper, jnp.zeros((), bool)), jnp.zeros(())
        eye = jnp.eye(m, dtype=diag.dtype)
        inv = jax.vmap(lambda a, q: lu_solve((a, q), eye))(lu, piv)
        one_norm = lambda a: jnp.max(jnp.sum(jnp.abs(a), axis=-2), axis=-1)  # noqa: E731
        cond = jnp.max(one_norm(diag) * one_norm(inv))
        ok = cond <= _INVERSE_COND_LIMIT
        return (jnp.where(ok, inv, lu), piv, lower, upper, ok), cond

    def pad(fac, c):  # no-op rows for the chains that stop at the row below
        # The identity is its own inverse and its own LU, so it pads either kind of row.
        fac = None if fac is None else tuple(a.astype(low) if a.dtype == store else a for a in fac)
        k = c - (0 if fac is None else fac[0].shape[0])
        eye = jnp.broadcast_to(jnp.eye(m, dtype=low), (k, m, m))
        piv = jnp.broadcast_to(jnp.arange(m, dtype=jnp.int32), (k, m))
        fill = (eye, piv, jnp.zeros_like(eye), jnp.zeros_like(eye))
        if fac is None:
            return (*fill, jnp.asarray(inverse))
        return (*(jnp.concatenate([a, f]) for a, f in zip(fac[:4], fill)), fac[4])

    fac = None
    runs = _row_segments(counts)
    segments: list = [None] * len(runs)
    cond = jnp.zeros(())
    for i in reversed(range(len(runs))):
        start, stop, c = runs[i]

        def body(carry, ell, c=c):
            row, row_cond = step(carry, ell, c)
            kept = row if store is None else tuple(a.astype(store) if a.dtype == low else a for a in row)
            return row, (kept, row_cond)

        _, (segments[i], conds) = jax.lax.scan(
            body, pad(fac, c), jnp.arange(start, stop, dtype=jnp.int32), reverse=True
        )
        fac = tuple(a[0] for a in segments[i])
        cond = jnp.maximum(cond, jnp.max(conds))
    return tuple(seg if inverse else seg[:4] for seg in segments), cond


#: The f-block terms the coarse preconditioner does not represent, and the
#: operator fields that restore each one. ``fokker_planck`` is special: the
#: preconditioner keeps the collision operator's self-species, x-diagonal part
#: (``preconditioner_species=1`` and ``preconditioner_x=1``), so what it drops
#: is the cross-species and off-x-diagonal remainder, not the whole operator.
#: The bordered constraint and ``Phi1`` rows are absent because that border is
#: eliminated *exactly* by a Schur complement.
_DROPPED_F_TERMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("fokker_planck", ("fp", "sugama")),
    ("phi1_in_collisions", ("fp_phi1",)),
    ("er_xdot", ("with_er_xdot",)),
    ("er_xidot", ("with_er_xidot",)),
    ("magnetic_drifts", ("with_magnetic_drifts",)),
)


@functools.partial(jax.jit, static_argnames=("transpose", "rows"))
def _apply_dense_coarse_factors(factors, floor, rhs, *, transpose, rows):
    """Both block-Thomas sweeps over Legendre rows, each row one batched solve.

    The substitutions of ``solvax.direct.block_thomas_solve``, run row by row across
    every chain active at that row instead of chain by chain, so the kernels
    launched per application scale with the longest chain and each covers the
    largest batch.  A truncated row is ``(1 + floor) I`` with no coupling in or
    out, so dividing it is what the substitution through it computes; the division
    runs at the factors' precision, as that substitution's triangular solve would.
    Dynamic factors reuse compilation across builds.
    """
    order, counts = rows
    m = factors[0][-1].shape[-1]
    g = rhs.reshape(floor.shape[0], -1, m)
    low = factors[0][-1].dtype
    out = (g.astype(low) / (1.0 + floor).astype(low)[:, None, None]).astype(g.dtype)
    work = jnp.result_type(g, factors[0][-2])

    def tsolve(solver, v):
        return _row_solve(solver, v.astype(low), transpose=transpose).astype(work)

    def couple(block, v):
        # ``v @ block`` is ``block^T v`` without a transposed operand, whose fusion
        # with the product XLA reorders differently inside and outside a jit.  A float32
        # band is applied in float32: promoting it would copy the band in float64.
        return jax.vmap(lambda b, x: _mm(x, b) if transpose else _mm(b, x))(block, v.astype(block.dtype)).astype(work)

    rows_b = np.concatenate([np.asarray(order[:c]) for c in counts])
    rows_l = np.concatenate([np.full(c, ell) for ell, c in enumerate(counts)])
    starts = np.cumsum((0, *counts))
    packed = g[rows_b, rows_l]
    sigma: list = [None] * len(counts)
    for ell in reversed(range(len(counts))):
        s = packed[starts[ell] : starts[ell + 1]]
        if ell + 1 < len(counts):
            n = counts[ell + 1]
            *solver, lower_next, _ = factors[ell + 1]
            down = lower_next if transpose else factors[ell][-1][:n]
            s = jnp.concatenate([s[:n] - couple(down, tsolve(solver, sigma[ell + 1])), s[n:]])
        sigma[ell] = s
    solution: list = []
    for ell, (*solver, lower, _) in enumerate(factors):
        s = sigma[ell]
        if ell > 0:
            up = factors[ell - 1][-1][: counts[ell]] if transpose else lower
            s = s - couple(up, solution[-1][: counts[ell]])
        solution.append(tsolve(solver, s))
    # Unique rows: the only scatter ``jax.linear_transpose`` accepts.
    out = out.at[rows_b, rows_l].set(jnp.concatenate(solution), unique_indices=True)
    return out.reshape(rhs.shape)


def _unstack(runs: list) -> tuple:
    """Per-row ``(*solver, lower, upper)`` from the stacked runs of
    :func:`_factor_coarse_rows`, releasing each run once sliced: ``(inverse,)`` on
    the rows it inverted, ``(lu, piv)`` on the others."""
    rows: list = []
    for i in range(len(runs)):
        run, runs[i] = runs[i], None
        arrays, ok = (run[:4], run[4]) if len(run) == 5 else (run, None)
        if isinstance(ok, jax.core.Tracer):
            raise ValueError("per-row inverses need concrete factors; eliminate a traced operator with inverse=False")
        ok = np.zeros(run[0].shape[0], bool) if ok is None else np.asarray(ok)
        for j in range(arrays[0].shape[0]):
            mat, piv, lower, upper = (a[j] for a in arrays)
            rows.append((mat, lower, upper) if ok[j] else (mat, piv, lower, upper))
    return tuple(rows)


def _split_factors_by_speed(factors: list, rows: tuple, n_species: int) -> tuple:
    """The stored runs of rows regrouped by speed, emptying ``factors``.

    The speed-triangle apply reads one speed's chain at a time.  Slicing the
    stacked ``(counts[l], m, m)`` arrays inside the compiled apply makes XLA
    materialize every slice, a second copy of the bands on each application
    (1.7 GB of the 3.7 GB GCROT temporary on the W7-X deck).  Regrouping once here
    leaves nothing to copy there.  Each stacked row is released as soon as it is
    placed, so the transient is one row, not the whole set.

    Returns ``(stacks, lengths, offsets)``.  Each stack is one factor component
    with shape ``(sum(lengths), n_species, ...)``: speed ``x``'s chain is the
    ``lengths[x]`` entries from ``offsets[x]``.  Chains of different speeds have
    different lengths, so they are concatenated, not padded, and the apply reads
    a chain at a dynamic offset; one program then serves every speed.
    """
    order, counts = rows
    n_x = len(order) // n_species
    starts = [order.index(x) for x in range(n_x)]
    lengths = np.asarray([sum(c > start for c in counts) for start in starts], dtype=np.int32)
    offsets = np.concatenate(([0], np.cumsum(lengths)[:-1])).astype(np.int32)
    stacks = [
        jnp.empty((int(lengths.sum()), n_species, *ref.shape[2:]), dtype=ref.dtype)
        for ref in factors[0]
    ]
    for i, (a, _, c) in enumerate(_row_segments(counts)):
        run, factors[i] = factors[i], None
        for x, start in enumerate(starts):
            if c > start:
                for k, arr in enumerate(run):
                    stacks[k] = _place(stacks[k], arr[:, start : start + n_species], int(offsets[x]) + a)
        del run
    return tuple(stacks), jnp.asarray(lengths), jnp.asarray(offsets)


@functools.partial(jax.jit, donate_argnums=0)
def _place(stack, block, index):
    """``stack[index : index + len(block)] = block`` in place."""
    return jax.lax.dynamic_update_slice_in_dim(stack, block, index, 0)


@functools.partial(jax.jit, static_argnames=("transpose",))
def _apply_speed_triangle(stacks, lengths, offsets, floor, upper, rhs, *, transpose):
    """The exact speed triangle: back-substitution over ``x``, one program for all speeds.

    ``M = D + U`` with ``D`` the speed-diagonal blocks and ``U`` strictly upper in
    ``x``, so the last speed is solved outright and
    ``y_x = D_x^-1 (r_x - sum_{x' > x} U[x, x'] y_{x'})`` needs only the speeds
    above it; the adjoint's ``U^T`` is strictly lower and runs the other way.  The
    speeds are a ``lax.scan`` whose body reads its chain from ``stacks``
    (:func:`_split_factors_by_speed`) at a dynamic offset, so no speed is a static
    argument.  Within a speed, subsystem ``b = s * n_x + x`` is its own Legendre
    chain and its solve is the two sweeps of :func:`_apply_dense_coarse_factors`,
    loops of ``lengths[x]`` rows; the rows past it are ``g / (1 + floor)``.
    """
    n_x, n_xi = lengths.shape[0], upper.shape[1]
    n_s = floor.size // n_x
    n_tz = rhs.size // (n_s * n_x * n_xi)
    low = stacks[-1].dtype
    work = jnp.result_type(rhs, stacks[-2])
    g = rhs.reshape(n_s, n_x, n_xi, n_tz)

    def couple(block, v):
        return jax.vmap(lambda b, x: x @ b if transpose else b @ x)(block, v)

    def tsolve(solver, v):
        return _row_solve(solver, v.astype(low), transpose=transpose).astype(work)

    def one_speed(off, length, floor_x, g_x):
        """``D_x^-1 g_x`` for ``g_x`` of shape ``(n_s, n_xi, n_tz)``."""

        def row(ell):
            *solver, lower, upper_l = (
                jax.lax.dynamic_index_in_dim(a, off + ell, 0, keepdims=False) for a in stacks
            )
            return tuple(solver), lower, upper_l

        out = (g_x.astype(low) / (1.0 + floor_x).astype(low)[:, None, None]).astype(g_x.dtype)
        zero = jnp.zeros_like(g_x[:, 0]).astype(work)

        def sweep_down(i, state):
            carry, sigma = state
            ell = length - 1 - i
            solver, lower, upper_l = row(ell)
            s = g_x[:, ell] - (carry if transpose else couple(upper_l, carry))
            t = tsolve(solver, s)
            return (couple(lower, t) if transpose else t), sigma.at[:, ell].set(s)

        _, sigma = jax.lax.fori_loop(0, length, sweep_down, (zero, jnp.zeros_like(g_x, dtype=work)))

        def sweep_up(ell, state):
            carry, y_all = state
            solver, lower, upper_l = row(ell)
            s = sigma[:, ell] - (carry if transpose else couple(lower, carry))
            y = tsolve(solver, s)
            return (couple(upper_l, y) if transpose else y), y_all.at[:, ell].set(y.astype(y_all.dtype))

        _, solved = jax.lax.fori_loop(0, length, sweep_up, (zero, out))
        return solved

    floor_x = floor.reshape(n_s, n_x).T
    blocks = jnp.moveaxis(upper, 2 if transpose else 3, 0)  # (n_x, n_s, n_xi, n_x')

    def over_speeds(done, xs):
        x, off, length, f_x, block = xs
        r = jax.lax.dynamic_index_in_dim(g, x, 1, keepdims=False)
        r = r - jax.lax.dynamic_index_in_dim(done, x, 1, keepdims=False)
        y = one_speed(off, length, f_x, r)
        return done + jnp.einsum("slx,slt->sxlt", block, y), y

    xs = (jnp.arange(n_x), offsets, lengths, floor_x, blocks)
    _, columns = jax.lax.scan(over_speeds, jnp.zeros_like(g), xs, reverse=not transpose)
    return jnp.moveaxis(columns, 0, 1).reshape(rhs.shape)


def _collision_diagonal_only(coll):
    """The collision operator reduced to what the preconditioner keeps.

    ``coll.mat`` is ``(S, S, L, X, X)``; retaining only ``mat[s, s, l, x, x]``
    is the Fortran ``preconditioner_species=1`` + ``preconditioner_x=1``
    simplification that :func:`_dense_collision_diagonal` folds into the coarse
    bands. Masking the dense block reproduces it as an operator, so the true
    preconditioner can be applied through the ordinary code path.
    """
    if coll is None:
        return None
    mat = coll.mat
    n_species, _, _, n_x, _ = mat.shape
    keep = (
        jnp.eye(n_species)[:, :, None, None, None]
        * jnp.eye(n_x)[None, None, None, :, :]
    )
    return replace(coll, mat=mat * keep)


def _coarse_operator(op: KineticOperator) -> KineticOperator:
    """The operator the coarse preconditioner actually inverts.

    :func:`_strip_for_coarse` removes the dense collision operators outright,
    and :func:`build_coarse_preconditioner` then adds their diagonal back into
    the bands. This composes both steps into one operator, so ``A - M`` can be
    measured against what the preconditioner represents rather than against a
    collisionless operator it never uses.
    """
    stripped = _strip_for_coarse(op)
    return replace(
        stripped,
        fp=_collision_diagonal_only(op.fp),
        sugama=_collision_diagonal_only(op.sugama),
    )


@dataclass(frozen=True)
class DroppedCouplings:
    """How far the coarse preconditioner is from the operator, and why.

    ``weights`` gives each mechanism's share of ``||(A - M) f||``, and
    ``relative_residual_operator`` is ``||(A - M) f|| / ||A f||``: how much of
    the operator's action the preconditioner does not represent. ``dominant``
    names the largest mechanism, which is what decides whether a deck needs a
    stronger preconditioner, an exact route extended to its structure, or
    neither.

    The split is exact rather than statistical. The drift-kinetic operator is a
    sum of terms, so ``(A - M) f`` is identically the sum of the dropped terms
    applied to ``f``; :func:`dropped_couplings` measures each by restoring it
    alone on top of ``M``.
    """

    weights: dict[str, float]
    relative_residual_operator: float
    probes: int

    @property
    def dominant(self) -> str | None:
        """The mechanism carrying the largest share, or ``None`` if M is exact."""
        active = {k: v for k, v in self.weights.items() if v > 0.0}
        return max(active, key=active.__getitem__) if active else None


def dropped_couplings(
    op: KineticOperator, *, probes: int = 4, seed: int = 0
) -> DroppedCouplings:
    """Split ``A - M`` by physical mechanism for one operator, matrix-free.

    ``M`` is the SFINCS-simplified operator the coarse preconditioner inverts
    exactly (:func:`build_coarse_preconditioner`), including the collision
    diagonal it retains. Every deck that leaves the pitch-angle-scattering
    family is preconditioned by it, so when the recycled Krylov route converges
    slowly the question is which dropped coupling is responsible. This answers
    it in a few operator applications, with no assembly and no solve, on random
    probes of the f-block.

    Norms are Frobenius over the probe responses. Shares need not sum to one:
    the mechanisms are summed inside the norm, so cancellation between them
    makes the total smaller than the sum of the parts, and a share above one
    states that two mechanisms partly cancel rather than an error.

    This is an operator-norm attribution, not a convergence prediction. Krylov
    convergence depends on the spectrum of ``M^-1 A``; a mechanism that
    dominates ``A - M`` is the one worth addressing first, but the size of
    ``relative_residual_operator`` does not by itself forecast an iteration
    count.
    """
    if probes < 1:
        raise ValueError(f"probes must be positive, got {probes}")
    coarse = _coarse_operator(op)
    restorable = [
        (name, {field: getattr(op, field) for field in fields})
        for name, fields in _DROPPED_F_TERMS
        if any(
            getattr(op, field) is not getattr(coarse, field)
            for field in fields
            if getattr(op, field) is not None or getattr(coarse, field) is not None
        )
        or any(
            getattr(op, field) != getattr(coarse, field)
            for field in fields
            if isinstance(getattr(op, field), bool)
        )
    ]

    generator = np.random.default_rng(seed)
    totals = {name: 0.0 for name, _ in restorable}
    residual_norm = 0.0
    operator_norm = 0.0
    for _ in range(probes):
        f = jnp.asarray(generator.standard_normal(op.f_shape), dtype=jnp.float64)
        base = coarse.apply_f(f)
        full = op.apply_f(f)
        residual_norm += float(jnp.linalg.norm(full - base))
        operator_norm += float(jnp.linalg.norm(full))
        for name, fields in restorable:
            delta = replace(coarse, **fields).apply_f(f) - base
            totals[name] += float(jnp.linalg.norm(delta))

    weights = {
        name: (total / residual_norm if residual_norm > 0.0 else 0.0)
        for name, total in totals.items()
    }
    relative = residual_norm / operator_norm if operator_norm > 0.0 else 0.0
    return DroppedCouplings(weights, float(relative), int(probes))



def _strict_upper_speed_coupling(op: KineticOperator, mask: jnp.ndarray):
    """``U[s, l, x, x']`` for ``x' > x``: the speed coupling above the diagonal.

    The coarse preconditioner keeps ``mat[s, s, l, x, x]`` and drops the rest,
    which is Fortran ``preconditioner_x = 1``. Retaining this block as well is
    ``preconditioner_x = 2``, the upper triangle. For the linearized
    Fokker-Planck operator that is very nearly the whole coupling, because the
    Rosenbluth potentials make it an integral operator in speed whose strict
    lower triangle is four to five orders of magnitude smaller
    (2026-09-07 collision-speed-structure study).

    ``None`` when there is no dense collision operator to retain.
    """
    collision = op.fp if op.fp is not None else op.sugama
    if collision is None:
        return None
    mat = collision.mat  # (S, S, L, X, X)
    n_species = mat.shape[0]
    self_species = mat[jnp.arange(n_species), jnp.arange(n_species)]  # (S, L, X, X)
    strictly_upper = jnp.triu(self_species, k=1)
    # The same Nxi_for_x truncation the diagonal gets, applied on the row index.
    return strictly_upper * mask.T[None, :, :, None]


@functools.partial(
    jax.jit, static_argnames=("transpose", "n_xi", "lengths", "batch", "n_tz", "drop_l_coupling")
)
def _apply_reusable_coarse_factors(facs, gen, v, *, transpose, n_xi, lengths, batch, n_tz, drop_l_coupling):
    """Both substitution sweeps of the reusable route, its off-diagonal blocks regenerated.

    The factors and the arrays the generators rebuild blocks from are arguments, never
    closed over: a concrete leaf reached from inside a lowering is a compile-time
    constant of it, and XLA holds a second copy.  Closing over the generator brought
    the unstored bands back as constants: "15.52GB total", OOM-killed at 640 s, on
    filteredW7XNetCDF_2species_magneticDrifts_noEr (tests/test_coarse_precond_constants.py).
    Serial over the 5-10 subsystems for the reason given in
    :func:`build_coarse_preconditioner`.
    """
    coef_t, subs_t, floor_t, gamma_t = gen
    block_fns = _coarse_pinned_block_fns(coef_t, n_xi, subs_t, floor_t, gamma_t, drop_l_coupling)
    g = v.reshape(batch, n_xi, n_tz)
    low = facs[0].delta_lu.dtype
    out = (g.astype(low) / (1.0 + floor_t).astype(low)[:, None, None]).astype(g.dtype)
    for b, (fac, block_fn, length) in enumerate(zip(facs, block_fns, lengths, strict=True)):
        out = out.at[b, :length].set(
            block_thomas_solve(replace(fac, block_fn=block_fn), g[b, :length], transpose=transpose)
        )
    return out.reshape(v.shape)


@functools.partial(jax.jit, static_argnames=("transpose", "n_xi", "batch", "n_tz", "drop_l_coupling"))
def _apply_generated_coarse(gen, v, *, transpose, n_xi, batch, n_tz, drop_l_coupling):
    """The checkpointed route: each application eliminates the generated rows again.

    ``lax.map`` over the stacked subsystems, as in :func:`_coarse_row_stats`: one trace, and
    one subsystem's blocks and checkpoints live at a time.
    """
    coef, subs, floor, gamma = gen

    def eliminate(chain):
        sub, floor_b, gamma_b, rhs = chain
        block_fn = _coarse_subsystem_block_fn(
            coef, n_xi, sub, drop_l_coupling=drop_l_coupling, floor=floor_b, gamma=gamma_b)
        return block_thomas_checkpointed_fn(block_fn, n_xi, rhs, transpose=transpose)

    return jax.lax.map(eliminate, (subs, floor, gamma, v.reshape(batch, n_xi, n_tz))).reshape(v.shape)


def build_coarse_preconditioner(
    op: KineticOperator, *, drop_l_coupling: bool = False,
    retain_speed_triangle: bool | int = False,
    gpu_krylov_memory: tuple[float, int] | None = None,
) -> tuple[Callable[[jnp.ndarray], jnp.ndarray], Callable[[jnp.ndarray], jnp.ndarray]]:
    """Structured direct solve of the SFINCS-simplified coarse operator.

    The result is exact, and is used as the Krylov right-preconditioner.

    Mirrors the Fortran ``preconditionerOptions`` defaults: collisions become
    self-species and x-diagonal (the dense (species, x)-coupled Fokker-Planck
    ``op.fp`` and improved-Sugama ``op.sugama`` operators reduce to their
    PAS-like L-diagonal - for Sugama this drops the field-particle
    momentum/energy-restoring coupling, kept only in the full operator GCROT
    solves), the Er L±2 xDot/xiDot terms and the tangential magnetic-drift
    L±2 terms are dropped (Fortran's ``preconditioner_xi=1``, unconditional here);
    ``drop_l_coupling`` severs the dominant L±1 coupling too, a separate and far
    stronger cut measured at 6000 iterations to 0.77 against 19 with it kept.
    The result is block-tridiagonal over L and uncoupled over (species, x), so
    one batched block-Thomas factorization inverts it exactly; the bordered
    constraint rows of the *full* operator are then eliminated exactly with
    ``solvax.operators.schur_projected_precond``.

    When ``op.include_phi1`` the operator is the Jacobian of the nonlinear Phi1
    residual and its border is the whole quasineutrality block
    ``[Phi1(theta,zeta) | lambda | sources]`` with a *nonzero* border-border
    block ``D`` (the QN adiabatic Phi1 diagonal, the ``+lambda`` coupling, and
    the ``<Phi1>=0`` row).  That full border is eliminated exactly with the
    generalized bordered Schur complement --
    the coarse f-block solve plus a dense ``~Ntheta*Nzeta`` Schur solve -- so
    the coarse preconditioner is Phi1-aware and the Newton inner Krylov solve
    converges in far fewer iterations (:func:`dkx.phi1.solve_phi1`).

    Three routes to the same inverse, chosen by what fits (module docstring).  The
    default factors the pinned rows once and keeps all three dense
    ``(Ntheta*Nzeta)`` bands of every active chain, which is what makes the
    preconditioner cheap to apply.  Where they exceed
    RAM (:func:`_coarse_bands_fit`; 42.9-53.3 GB on five upstream decks) the same
    pinned operator is eliminated from the generated rows of
    :func:`_coarse_subsystem_block_fn` instead --- keeping only the Schur LU
    (:func:`_coarse_factors_fit`, a third of the bands, still reusable), or, where
    even that does not fit, re-eliminating on every application through
    ``solvax.direct.block_thomas_checkpointed_fn`` (docs/benchmarks/performance.md, "Running
    the decks the bands do not fit").

    Every route uses the *same* pinned generator or its dense equivalent, because
    the coarse chain is singular without all three pins and a route that reproduced
    only two would return ``nan`` rather than a worse preconditioner.

    ``retain_speed_triangle`` also keeps the collision operator's
    strictly upper speed coupling, Fortran ``preconditioner_x = 2``.  The bands
    and their factorization are unchanged; the apply becomes a back-substitution
    over ``x``, ``y_x = D_x^-1 (r_x - sum_{x' > x} U_{x,x'} y_{x'})``, reusing
    the same block-Thomas factors and adding no factorization.  It trades a much
    closer approximation of the operator against an apply that is sequential in
    ``x`` where the default is one batched solve, so it stays opt-in until that
    is measured.  Only the dense-band route implements it.

    ``gpu_krylov_memory`` carries the selected GPU's available bytes and the
    GCROT workspace when built for a solve.

    Returns:
        ``(precond, precond_t)`` - approximate inverses of ``K`` and ``K^T`` on flat
        ``(total_size,)`` vectors.  The dense and Schur-LU routes share one
        factorization between the forward and transposed applications; the one-shot
        route shares the pins and the row generator instead.
    """
    _require_solvax()
    n_s, n_x, n_xi, n_t, n_z = op.f_shape
    n_tz = n_t * n_z
    batch = n_s * n_x

    stripped = _strip_for_coarse(op)
    # Keep the Nxi_for_x truncation mask a jnp array (no host materialization) so the
    # coarse preconditioner stays traceable when the operator leaves are tracers
    # (jit-over-leaves / vmap / the differentiable kernel): the shape is static, only
    # the boolean pattern depends on the traced ``n_xi_for_x``.
    mask = op._mask()  # (X, L)
    # Fokker-Planck (collisionOperator=1) or improved Sugama (=3), reduced to its
    # PAS-like self-species x-diagonal -- for Sugama that drops the field-particle
    # coupling, kept only in the full operator GCROT solves.  op.fp_phi1 has no dense
    # mat to slice, so its diagonal is probed instead; without it a Phi1-in-collision
    # coarse f-block is singular.  None rather than zeros: on a 17 GB band an
    # all-zero add is a full-size pass for nothing.
    coll_diag = None  # (S, X, L)
    for coll in (op.fp, op.sugama):
        if coll is not None:
            coll_diag = _dense_collision_diagonal(coll.mat) * mask[None, :, :]
    if op.fp_phi1 is not None:
        coll_diag = _collision_phi1_diagonal(op) * mask[None, :, :]
    # Every route eliminates the same pinned rows, generated from these arrays.
    # They also carry the magnetic drifts SFINCS keeps in its preconditioner, the
    # L-diagonal half only: on a reduced-resolution W7-X deck with the production
    # physics (194,404 unknowns) that is 5838 -> 2163 GCROT iterations and
    # 900 s -> 337 s (tests/test_magnetic_drift_diagonal.py).
    c0 = op._fs_average_factor().reshape(-1)
    stripped._check_block_extraction_supported()
    coef = _truncated_coefficients(stripped)
    subs, floor, gamma = _coarse_generated_block_data(
        op, coef, mask, coll_diag, c0, drop_l_coupling, stacked=True
    )
    factors = None  # the one-shot checkpointed route keeps none

    memory = {} if gpu_krylov_memory is None else {"gpu_krylov_memory": gpu_krylov_memory}
    bands_memory = dict(memory, indexed_in_loop=bool(retain_speed_triangle)) if memory else memory
    dense = _coarse_bands_fit(op, **bands_memory)
    # Where float64 bands do not fit but float32 ones do, keep the bands and store
    # them in float32, as the Phi1 border does: the elimination runs in float64 and
    # only the kept rows are rounded, which keeps float64's iteration count.
    # Rounding before the Schur update instead lost the HSX Nx = 16 chains.
    f32 = not dense and not retain_speed_triangle and _coarse_bands_fit(op, itemsize=4, **memory)
    if f32:
        logging.getLogger(__name__).info(
            f"{_coarse_route_preamble(op, gpu_krylov_memory)}Storing the coarse factors in float32.",
        )
    if dense or f32:
        # Rows go straight from the generator into the elimination, so no band is
        # materialized first, and only the rows each chain keeps are stored.
        rows = _coarse_row_layout(op)
        factor = functools.partial(
            _factor_coarse_rows, coef, subs, floor, gamma, n_xi=n_xi, rows=rows,
            drop_l_coupling=bool(drop_l_coupling),
            # A Phi1 border needs the factors applied ``p ~ Ntheta Nzeta`` times to build
            # its Schur complement, and they only precondition: keep them in float32.
            store=jnp.float32 if op.include_phi1 or f32 else None,
        )  # fmt: skip
        # Explicit inverses on the rows whose blocks are well conditioned, decided in
        # the one elimination.  A traced operator cannot be inspected and keeps the LU.
        # So do float32 rows on a CPU: there the inverses sped the W7-X drifts deck up
        # 1.26x (16 cores, 170 -> 135 s) but slowed the 8-iteration 672k PAS deck 7%
        # (30.3 -> 32.5 s warm).  On a GPU, where a triangular solve is latency-bound,
        # they were never slower (A4000: drifts 3.2 -> 1.75 s, PAS 1.9 -> 1.5 s warm).
        traced = any(isinstance(a, jax.core.Tracer) for a in jax.tree_util.tree_leaves((subs, floor, gamma)))
        factors = list(factor(inverse=not (traced or (f32 and jax.default_backend() == "cpu")))[0])
        upper = (
            _strict_upper_speed_coupling(op, mask) if retain_speed_triangle else None
        )
        # ``True`` is the exact inverse of D + U, which one back-substitution over
        # x reaches; an integer instead truncates the nilpotent series of D^-1 U,
        # trading exactness in M for an apply that stays batched over all speeds.
        sweeps = 0 if retain_speed_triangle is True else int(retain_speed_triangle or 0)
        split = lengths = offsets = None
        if upper is not None and retain_speed_triangle is True:
            # The speed-triangle apply reads whole chains, so its rows share one kind.
            if traced:
                factors = [run[:4] for run in factors]
            elif all(bool(np.all(np.asarray(run[4]))) for run in factors):
                factors = [(run[0], run[2], run[3]) for run in factors]
            else:
                factors = [run[:4] for run in factor(inverse=False)[0]]
            split, lengths, offsets = _split_factors_by_speed(factors, rows, n_s)  # empties the list
            factors = None
        else:
            factors = _unstack(factors)

        def _a_inv(transpose: bool) -> Callable[[jnp.ndarray], jnp.ndarray]:
            # A plain function, not a ``functools.partial``: SOLVAX's Krylov entry
            # points pass the arrays in a function's closure cells to the compiled
            # solve as arguments, but a partial's arrays are baked into it as
            # constants, which XLA holds again at compile time.
            def apply(v: jnp.ndarray) -> jnp.ndarray:
                return _apply_dense_coarse_factors(
                    factors, floor, v, transpose=transpose, rows=rows
                )

            def apply_back_substitution(v: jnp.ndarray) -> jnp.ndarray:
                return _apply_speed_triangle(
                    split, lengths, offsets, floor, upper, v, transpose=transpose
                )

            def apply_triangular(v: jnp.ndarray) -> jnp.ndarray:
                # D^-1 U is nilpotent of index n_x, so y_{k+1} = D^-1 (r - U y_k)
                # converges in n_x - 1 corrections; ``sweeps`` stops it earlier.
                def couple(y: jnp.ndarray) -> jnp.ndarray:
                    # (U y)[s, x, l, tz] = sum_{x'} U[s, l, x, x'] y[s, x', l, tz],
                    # transposed for the adjoint, where U^T is strictly lower.
                    subscripts = "slxy,sylt->sxlt" if not transpose else "slyx,sylt->sxlt"
                    return jnp.einsum(subscripts, upper, y)

                g = v.reshape(n_s, n_x, n_xi, n_tz)
                y = apply(g)
                for _ in range(sweeps):
                    y = apply(g - couple(y))
                return y.reshape(v.shape)

            if upper is None:
                return apply
            return apply_triangular if sweeps else apply_back_substitution

        a_inv, a_inv_t = _a_inv(False), _a_inv(True)
    else:
        if retain_speed_triangle:
            raise NotImplementedError(
                "retain_speed_triangle is implemented for the dense-band route only; "
                "this operator's bands do not fit, so the coarse preconditioner is "
                "built from generated rows instead"
            )
        # The bands do not fit in RAM.  Both remaining routes eliminate the same
        # pinned chain from generated rows and materialize no band; they differ in
        # what survives the elimination, which is what decides whether the result
        # can be applied tens of times per solve or has to be rebuilt each time.
        reusable = _coarse_factors_fit(op, **memory)
        logging.getLogger(__name__).info(
            _coarse_reusable_fallback_message(op, gpu_krylov_memory) if reusable
            else _coarse_generated_fallback_message(op, gpu_krylov_memory),
        )  # fmt: skip

        if reusable:
            # Keep the Schur LU and nothing else: one (active Nxi, TZ, TZ) array per
            # subsystem instead of three, with the off-diagonal blocks regenerated
            # from the same pinned generator inside each substitution sweep.  The
            # elimination runs here, once, and every later application is two
            # triangular solves and two block regenerations per row -- so unlike the
            # checkpointed route below these factors amortize over a Krylov solve.
            # The generators are rebuilt inside the factorization and the apply from
            # their arrays, so the factors keep none: their ``block_fn`` would close
            # over the stream and ExB blocks the route avoided storing.
            gen = (coef, list(zip(*subs)), floor, gamma)
            factors, lengths = _factor_coarse_active_chains(
                gen, rows=_coarse_row_layout(op), n_xi=n_xi, drop_l_coupling=bool(drop_l_coupling)
            )
            static = _interned((("n_xi", n_xi), ("lengths", tuple(lengths)), ("batch", batch),
                                ("n_tz", n_tz), ("drop_l_coupling", bool(drop_l_coupling))))  # fmt: skip

            def _a_inv(transpose: bool) -> Callable[[jnp.ndarray], jnp.ndarray]:
                # A plain function whose closure holds the arrays: SOLVAX passes them
                # to the compiled solve as arguments.  A ``functools.partial`` bakes
                # them into it as constants, which the compilation cache then keeps
                # alive: an E_r scan grew by one set of factors per point, and a GPU
                # held a second copy inside the program.
                def apply(v: jnp.ndarray) -> jnp.ndarray:
                    return _apply_reusable_coarse_factors(factors, gen, v, transpose=transpose, **dict(static))

                return apply

        else:

            gen = (coef, subs, floor, gamma)
            static = _interned((("n_xi", n_xi), ("batch", batch), ("n_tz", n_tz),
                                ("drop_l_coupling", bool(drop_l_coupling))))  # fmt: skip

            def _a_inv(transpose: bool) -> Callable[[jnp.ndarray], jnp.ndarray]:
                # A plain function over module-level compiled code, as on the reusable
                # route: a ``jax.jit`` built here compiled again for every solve and
                # held the generator arrays as constants of each program.
                def apply(v: jnp.ndarray) -> jnp.ndarray:
                    return _apply_generated_coarse(gen, v, transpose=transpose, **dict(static))

                return apply

        a_inv, a_inv_t = _a_inv(False), _a_inv(True)
    if factors is not None and not _any_traced(op):
        # Finish the asynchronously dispatched factorization here, so a caller's
        # build timing is the elimination rather than dispatch latency, without
        # compiling and discarding an extra application to find out.
        jax.block_until_ready(factors)
    if op.include_phi1:
        # Phi1-augmented operator: the border is the whole quasineutrality block
        # ``[Phi1(theta,zeta) | lambda | sources]`` with a NONZERO border-border
        # block ``D`` (the QN rows carry the adiabatic Phi1 diagonal + the
        # ``+lambda`` coupling and the ``<Phi1>=0`` row couples Phi1), so the
        # constraint-only ``schur_projected_precond`` (which assumes ``D=0``)
        # does not apply.  Eliminate the full border exactly with the generalized
        # bordered Schur complement -- the coarse structured f-block solve plus a
        # dense ``p x p`` (``p ~ Ntheta*Nzeta``) Schur solve over the Phi1/border
        # block.  The Phi1->f coupling (``B``), the QN-from-f rows (``C``) and the
        # Phi1/lambda border block (``D``) are all probed exactly from the
        # Jacobian JVP, so only the f-block is approximated (GCROT corrects it).
        fs, n = op.f_size, op.total_size

        def apply_op(v: jnp.ndarray) -> jnp.ndarray:
            return op.apply(v)  # a plain closure over ``op``: its arrays become jit arguments

        precond = _bordered_precond(apply_op, a_inv, fs, n, store=jnp.float32)
        precond_t = _lazy_projected_precond(
            op, lambda: _bordered_precond(_transposed_apply(op), a_inv_t, fs, n, store=jnp.float32), a_inv_t
        )
        return precond, precond_t
    if op.extra_size == 0:
        return a_inv, a_inv_t
    # ``D`` is not zero with a speed node at x = 0: that constraint row reads its own source.
    b_cols, c_rows, d = _materialize_full_border(op)
    precond = schur_projected_precond(a_inv, b_cols, c_rows, d_block=d)
    precond_t = _lazy_projected_precond(
        op, lambda: schur_projected_precond(a_inv_t, c_rows.T, b_cols.T, d_block=d.T),
        a_inv_t, c_rows, b_cols, d,
    )
    return precond, precond_t


def _any_traced(*trees: object) -> bool:
    return any(
        isinstance(leaf, jax.core.Tracer) for leaf in jax.tree_util.tree_leaves(trees)
    )


def _bordered_precond(
    apply_fn: Callable[[jnp.ndarray], jnp.ndarray],
    a_inv: Callable[[jnp.ndarray], jnp.ndarray],
    f_size: int,
    n: int,
    *,
    chunk: int = 8,
    store=jnp.float64,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Exact bordered-Schur preconditioner of ``[[A, B], [C, D]]`` from matvecs alone.

    The same projection as ``solvax.operators.schur_projected_precond`` --
    ``y = S^-1 (C a_inv(r_f) - r_b)``, ``x = a_inv(r_f - B y)``, ``S = C A^-1 B - D``
    -- but the border is never materialized. ``B``, ``C`` and ``D`` are read from
    ``apply_fn`` (``[u, 0] -> [A u, C u]``, ``[0, e_j] -> [B e_j, D e_j]``), and only
    ``A^-1 B`` is kept, one ``(p, f_size)`` array. Materializing ``B`` and ``C`` as
    well, and mapping ``a_inv`` over all ``p`` columns at once, cost five border-sized
    arrays and a transient of the block-Thomas intermediates times ``p`` on W7-X
    Phi1 decks (``p ~ Ntheta Nzeta``). Columns are processed ``chunk`` at a time, and ``A^-1 B`` is kept at ``store`` precision.
    """
    p = n - f_size

    def column(j):
        out = apply_fn(jnp.zeros((n,), jnp.float64).at[f_size + j].set(1.0))
        ainv = a_inv(out[:f_size])
        top = jnp.concatenate([ainv.astype(jnp.float64), jnp.zeros((p,), jnp.float64)])
        return ainv.astype(store), apply_fn(top)[f_size:] - out[f_size:]

    ainv_rows, schur_cols = jax.lax.map(column, jnp.arange(p), batch_size=chunk)
    schur_lu = jax.scipy.linalg.lu_factor(schur_cols.T)

    def precond(r: jnp.ndarray) -> jnp.ndarray:
        a_rhs = a_inv(r[:f_size])
        top = jnp.concatenate([a_rhs.astype(jnp.float64), jnp.zeros((p,), jnp.float64)])
        y = jax.scipy.linalg.lu_solve(schur_lu, apply_fn(top)[f_size:] - r[f_size:])
        return jnp.concatenate([a_rhs - _mm(y.astype(ainv_rows.dtype), ainv_rows), y])

    return precond


#: jax < 0.8 cannot run a ``lax.map``/``scan`` with stacked outputs under
#: ``jax.ensure_compile_time_eval`` ("Evaluation rule for 'empty' not
#: implemented"), which the deferred build below needs inside a trace.
_DEFER_UNDER_TRACE = jax.__version_info__ >= (0, 8)


def _lazy_projected_precond(
    op: KineticOperator,
    build: Callable[[], Callable[[jnp.ndarray], jnp.ndarray]],
    *deps: object,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """``build()``, deferred to the first application.

    The projection applies ``a_inv`` to every border column when it is built. For
    the transposed preconditioner those are transposed coarse applications that a
    non-differentiable solve never uses: on the NCSX ``(21, 37, 61, 8)`` baseline
    about 6 s and a 6.5 GiB transient per build, root retries included
    (2026-09-13 preconditioner-cost-anatomy study).

    A first call on a concrete vector builds the projection exactly as the eager
    route did. A first call inside a trace (a jitted Krylov loop) builds under
    ``jax.ensure_compile_time_eval``, so the cached projection holds concrete
    arrays and its border columns are not recomputed on every traced
    application. An operator or ``deps`` that are themselves traced (jit over
    operator leaves) are built eagerly, as before, so no tracer is cached beyond
    its trace. Below jax 0.8 the projection is built at once (``_DEFER_UNDER_TRACE``).
    """
    if _any_traced(op, *deps) or not _DEFER_UNDER_TRACE:
        return build()
    built: list[Callable[[jnp.ndarray], jnp.ndarray]] = []

    def precond_t(r: jnp.ndarray) -> jnp.ndarray:
        if not built:
            if isinstance(r, jax.core.Tracer):
                with jax.ensure_compile_time_eval():
                    built.append(build())
            else:
                built.append(build())
        return built[0](r)

    return precond_t
