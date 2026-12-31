"""End-to-end RHSMode=1/2/3 runs on the canonical stack.

The single-call drivers for the SFINCS v3 linear modes (``sfincs_main.F90`` /
``solver.F90``): parse and validate the input (:mod:`dkx.inputs`),
build the drift-kinetic operator (:mod:`dkx.drift_kinetic`), solve with
the three-route policy (:mod:`dkx.solve`), assemble the diagnostic
moments (:mod:`dkx.moments`), emit the Fortran-parity stdout blocks
(:mod:`dkx.console`), and write ``sfincsOutput``
(:mod:`dkx.writer`).  No legacy ``problems``/``operators``/``outputs``
modules are imported.

- :func:`run_transport_matrix` - RHSMode=2/3, the whichRHS transport-matrix
  loop (structured direct for the PAS/DKES family).
- :func:`run_profile` - RHSMode=1, the single-RHS profile-gradient solve with
  the full per-species diagnostic table (structured direct for PAS, recycled
  Krylov for Fokker-Planck).  The validateInput.F90 RHSMode=3 monoenergetic
  forcing adapter is *not* applied here.
"""

from __future__ import annotations

import dataclasses
import os
import time
from dataclasses import dataclass, replace
import sys as _sys
import types as _types
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable

import jax
import numpy as np

from dkx import console
from dkx.api import SolverOptions
from dkx.config import Case
from dkx.constants import RadialCoordinates
from dkx.drift_kinetic import KineticOperator, kinetic_operator_build_from_namelist
from dkx.operator_build import _n_periods_from_namelist
from dkx.inputs import (
    RawNamelist,
    SfincsInput,
    load_sfincs_input,
    parse_sfincs_input_text,
    sfincs_input_from_raw,
)
from dkx.magnetic_geometry import FluxSurfaceGeometry
from dkx.namelist import read_sfincs_input
from dkx.moments import (
    classical_fluxes,
    ntv_kernel,
    ntv_moments,
    rhsmode1_moments,
    transport_matrix_from_state_vectors,
    transport_moments_table,
)
from dkx.phase_space import Grids, make_grids
from dkx.profiling import make_emit, maybe_profiler
from dkx.solve import SolveResult, solve
from dkx.variational import d11_bounds_supported, monoenergetic_d11_bounds
from dkx.writer import (
    _effective_flux_functions,
    _geometry_extras,
    _u_hat,
    operator_containers,
    write_geometry_output,
    write_geometry_solver_trace,
    write_profile_output,
    write_run_solver_trace,
    write_transport_output,
)

if TYPE_CHECKING:
    from dkx.result import Result

__all__ = [
    "GeometryRun",
    "ProfileRun",
    "TransportRun",
    "profile_moments_from_operator",
    "run_geometry",
    "run_profile",
    "run_transport_matrix",
]


def _profiled_operator_build(raw: RawNamelist):
    """Build an operator with timeout-safe, opt-in phase progress."""

    profiler = maybe_profiler(emit=make_emit(stream=_sys.stderr))
    if profiler is not None:
        profiler.mark("operator_build.start")
    build = kinetic_operator_build_from_namelist(raw)
    if profiler is not None:
        # Operator construction dispatches JAX work asynchronously. Synchronize
        # only in profiling mode so the completion event owns that work.
        import jax  # noqa: PLC0415

        jax.block_until_ready(jax.tree_util.tree_leaves(build.operator))
        profiler.mark("operator_build.complete")
    return build


@dataclass(frozen=True)
class TransportRun:
    """Result of one RHSMode=2/3 canonical-stack run.

    Attributes:
        input: the validated typed input.
        operator: the drift-kinetic operator the states were solved with.
        transport_matrix: RHSMode=3 monoenergetic 2x2 or RHSMode=2 Onsager 3x3
            matrix (``diagnostics.F90`` normalization).
        state_vectors: solved states, shape ``(n_rhs, total_size)``.
        solve_result: the :class:`dkx.solve.SolveResult` (method,
            residuals, timings) of the shared multi-RHS solve.
        moments: RHSMode=2/3 diagnostic table keyed by sfincsOutput.h5 names
            (:func:`dkx.moments.transport_moments_table` orders).
        output_path: written output file, or ``None``.
        d11_bounds: RHSMode=3 variational D11 bounds
            (:func:`dkx.variational.monoenergetic_d11_bounds`) keyed by
            the JAX-only output names, or ``None`` when not applicable.
    """

    input: SfincsInput
    operator: KineticOperator
    transport_matrix: np.ndarray
    state_vectors: np.ndarray
    solve_result: SolveResult
    moments: Dict[str, np.ndarray]
    output_path: Path | None
    d11_bounds: Dict[str, np.ndarray] | None = None


@dataclass(frozen=True)
class ProfileRun:
    """Result of one RHSMode=1 canonical-stack run.

    Attributes:
        input: the validated typed input.
        operator: the drift-kinetic operator the state was solved with.
        state_vector: the solved state, shape ``(total_size,)``.
        solve_result: the :class:`dkx.solve.SolveResult` (method,
            residuals, timings) of the single-RHS solve.
        moments: the full RHSMode=1 per-species diagnostic table keyed by
            sfincsOutput.h5 names (:func:`dkx.moments.rhsmode1_moments`
            orders, species axis leading), including NTV and the classical
            fluxes (``classicalParticleFlux_psiHat``/``classicalHeatFlux_psiHat``).
        output_path: written output file, or ``None``.
    """

    input: SfincsInput
    operator: KineticOperator
    state_vector: np.ndarray
    solve_result: SolveResult
    moments: Dict[str, np.ndarray]
    output_path: Path | None


def _emit_lines(emit: Callable[[str], None] | None, lines: Iterable[str]) -> None:
    if emit is None:
        return
    for line in lines:
        emit(line)


def _typed_sections_match(a: SfincsInput, b: SfincsInput) -> bool:
    return all(
        getattr(a, attr) == getattr(b, attr)
        for attr in ("general", "geometry", "species", "physics", "resolution", "other", "preconditioner")
    ) and dict(a.export_f) == dict(b.export_f)


def _resolve_run_input(source: str | Path | SfincsInput) -> tuple[SfincsInput, Path | None, str]:
    """Normalize a run input to ``(validated input, source path or None, display name)``.

    A path is loaded exactly as before (``load_sfincs_input``).  An in-memory
    :class:`SfincsInput` runs without touching disk. If it has no parsed
    ``raw`` deck or its typed sections differ from that deck, DKX rebuilds
    the namelist with :meth:`SfincsInput.to_namelist` (so the operator builder and the
    output writers see exactly the typed values, and the ``input.namelist``
    provenance dataset stores the serialized text).
    """
    if not isinstance(source, SfincsInput):
        path = Path(source)
        return load_sfincs_input(path), path, path.name
    inp = source
    if inp.raw is not None:
        validated = sfincs_input_from_raw(inp.raw)
        if _typed_sections_match(inp, validated) or _typed_sections_match(
            inp, sfincs_input_from_raw(inp.raw, validate=False)
        ):
            path = inp.raw.source_path
            return validated, path, (path.name if path is not None else "input.namelist")
    # Fully explicit serialization: the operator builder reads raw keys with
    # its own fallbacks, so every typed value is spelled out (a compact deck
    # omitting a Fortran-default geometryScheme would not build).
    source_path = inp.raw.source_path if inp.raw is not None else None
    raw = parse_sfincs_input_text(inp.to_namelist(include_defaults=True), source_path=source_path)
    return (
        sfincs_input_from_raw(raw),
        source_path,
        (source_path.name if source_path is not None else "input.namelist"),
    )


def _raw_with_validated_overrides(inp: SfincsInput) -> RawNamelist:
    """Fold the validateInput.F90 RHSMode=3 hard overrides back into the raw deck.

    The operator builder reads the raw namelist directly; monoenergetic decks
    may rely on v3's forced settings (``Nx=1``, PAS collisions, DKES ExB, no
    xDot/xiDot Er terms), which :func:`dkx.inputs._validate` applies to
    the typed sections only.
    """
    raw = inp.raw
    if raw is None:
        raise ValueError("run_transport_matrix requires an input parsed from a namelist file.")
    if inp.general.rhs_mode != 3:
        return raw
    groups = {name: dict(values) for name, values in raw.groups.items()}
    phys = groups.setdefault("physicsparameters", {})
    phys["COLLISIONOPERATOR"] = inp.physics.collision_operator
    phys["USEDKESEXBDRIFT"] = inp.physics.use_dkes_exb_drift
    phys["INCLUDEXDOTTERM"] = inp.physics.include_x_dot_term
    phys["INCLUDEELECTRICFIELDTERMINXIDOT"] = inp.physics.include_electric_field_term_in_xi_dot
    phys["INCLUDEPHI1"] = inp.physics.include_phi1
    phys["INCLUDETEMPERATUREEQUILIBRATIONTERM"] = inp.physics.include_temperature_equilibration_term
    groups.setdefault("resolutionparameters", {})["NX"] = inp.resolution.n_x
    # validateInput.F90 also resets the species to one unit species with zero gradients.
    groups["speciesparameters"] = {"ZS": 1.0, "MHATS": 1.0, "NHATS": 1.0, "THATS": 1.0}
    groups.setdefault("othernumericalparameters", {})["NXI_FOR_X_OPTION"] = inp.other.n_xi_for_x_option
    return replace(raw, groups=groups, indexed={**raw.indexed, "speciesparameters": {}})


def _grids_from_input(inp: SfincsInput, raw: RawNamelist) -> Grids:
    """The same :func:`make_grids` call the operator builder performs."""
    res, other = inp.resolution, inp.other
    return make_grids(
        n_theta=res.n_theta,
        n_zeta=res.n_zeta,
        n_xi=res.n_xi,
        n_x=res.n_x,
        n_l=res.n_l,
        n_periods=_n_periods_from_namelist(nml=raw),
        theta_derivative_scheme=other.theta_derivative_scheme,
        zeta_derivative_scheme=other.zeta_derivative_scheme,
        magnetic_drift_derivative_scheme=other.magnetic_drift_derivative_scheme,
        x_grid_scheme=other.x_grid_scheme,
        x_grid_k=other.x_grid_k,
        x_max=res.x_max,
        x_dot_derivative_scheme=other.x_dot_derivative_scheme,
        n_xi_for_x_option=other.n_xi_for_x_option,
        monoenergetic=(inp.general.rhs_mode == 3),
    )


def _min_x_for_l(n_xi_for_x: np.ndarray, n_xi: int) -> list[int]:
    """First (1-based) speed index carrying each Legendre mode (createGrids.F90)."""
    n_x = int(n_xi_for_x.shape[0])
    out: list[int] = []
    for ell in range(int(n_xi)):
        idx = np.nonzero(n_xi_for_x > ell)[0]
        out.append(int(idx[0] + 1) if idx.size else n_x)
    return out


def _startup_lines(
    *, inp: SfincsInput, op: KineticOperator, grids: Grids, input_name: str
) -> list[str]:
    """Banner through 'The matrix is N x N elements.' (sfincs_main/createGrids)."""
    lines: list[str] = []
    lines += console.banner_lines(n_procs=1)
    lines += console.namelist_read_lines(input_name=input_name)
    if inp.general.rhs_mode == 3:
        lines.append(
            console.list_print(
                "Since RHSMode=3, ignoring the requested values of Zs, nHats, THats, "
                "nu_n, Er, and dPhiHatd*."
            )
        )
    lines += console.physics_parameter_lines(
        n_species=op.n_species,
        delta=inp.physics.delta,
        alpha=inp.physics.alpha,
        nu_n=inp.physics.nu_n,
        include_phi1=inp.physics.include_phi1,
        include_phi1_in_kinetic_equation=inp.physics.include_phi1_in_kinetic_equation,
        quasineutrality_option=inp.physics.quasineutrality_option,
        read_external_phi1=inp.physics.read_external_phi1,
    )
    n_xi_for_x = np.asarray(grids.n_xi_for_x)
    lines += console.grid_summary_lines(
        n_theta=op.n_theta,
        n_zeta=op.n_zeta,
        n_xi=op.n_xi,
        n_l=inp.resolution.n_l,
        n_x=op.n_x,
        solver_tolerance=inp.resolution.solver_tolerance,
        theta_derivative_scheme=inp.other.theta_derivative_scheme,
        zeta_derivative_scheme=inp.other.zeta_derivative_scheme,
        use_iterative_linear_solver=inp.other.use_iterative_linear_solver,
        n_xi_for_x_option=inp.other.n_xi_for_x_option,
        x=[float(v) for v in np.asarray(grids.x)],
        n_xi_for_x=[int(v) for v in n_xi_for_x],
        min_x_for_l=_min_x_for_l(n_xi_for_x, op.n_xi),
        matrix_size=op.total_size,
        x_grid_scheme=inp.other.x_grid_scheme,
        n_x_potentials_per_vth=inp.resolution.n_x_potentials_per_vth,
        x_max=inp.resolution.x_max,
    )
    return lines


def _deck_tolerance(inp: SfincsInput) -> float:
    """The deck's ``solverTolerance``: what ``tol=None`` means for a deck-driven solve."""
    try:
        if inp.raw is not None:
            return float(inp.raw.group("resolutionParameters").get("SOLVERTOLERANCE", 1e-10))
        return float(inp.resolution.solver_tolerance)
    except (TypeError, ValueError):
        return 1e-10


def run_transport_matrix(
    namelist_path: str | Path | SfincsInput,
    *,
    method: str = "auto",
    tol: float | None = None,
    solver: SolverOptions | None = None,
    out_path: str | Path | None = None,
    overwrite: bool = True,
    fortran_layout: bool = True,
    solver_trace_path: str | Path | None = None,
    emit: Callable[[str], None] | None = None,
) -> TransportRun:
    """Run a SFINCS v3 RHSMode=2/3 transport-matrix calculation end to end.

    Args:
        namelist_path: SFINCS ``input.namelist`` file (validated on load; the
            RHSMode=3 monoenergetic hard overrides of validateInput.F90
            apply), or an in-memory :class:`dkx.inputs.SfincsInput`
            (runs without touching disk).
        method: :func:`dkx.solve.solve` method (``"auto"`` picks
            the structured direct route for the PAS/DKES family).
        tol: relative residual tolerance per whichRHS column; ``None`` reads the
            deck's ``solverTolerance`` (``1e-10`` if the deck omits it).
        solver: full typed knob set (:class:`dkx.api.SolverOptions`)
            for the multi-RHS solve; when given, it supersedes
            ``method`` and ``tol``.
        out_path: optional ``sfincsOutput`` file (``.h5``, ``.nc``, or ``.npz``)
            written by :func:`dkx.writer.write_transport_output`.
        overwrite: when ``False``, raise :class:`FileExistsError` if
            ``out_path`` already exists.
        fortran_layout: store the Fortran column-major dataset layout in
            ``out_path`` (default); ``False`` stores Python-native layout.
        solver_trace_path: optional JSON sidecar path; when set, a versioned
            :class:`dkx.solver_trace.SolverTrace` is written from
            the shared multi-RHS :class:`dkx.solve.SolveResult`.
        emit: per-line stdout sink for the Fortran-parity print blocks
            (``print`` reproduces the v3 console flow); ``None`` (default) silences it.

    Returns:
        A :class:`TransportRun` with the transport matrix, states, solver
        stats, and moments tables.
    """
    inp, source_path, input_name = _resolve_run_input(namelist_path)
    if solver is None:
        solver = SolverOptions(method=method, tol=_deck_tolerance(inp) if tol is None else tol)
    rhs_mode = inp.general.rhs_mode
    if rhs_mode not in (2, 3):
        raise NotImplementedError(
            "run_transport_matrix supports RHSMode 2 and 3; use run_profile for RHSMode=1."
        )

    raw = _raw_with_validated_overrides(inp)
    build = _profiled_operator_build(raw)
    op, grids = build.operator, build.grids
    geom: FluxSurfaceGeometry = build.geometry
    radial: RadialCoordinates = build.radial

    _emit_lines(emit, _startup_lines(inp=inp, op=op, grids=grids, input_name=input_name))
    if rhs_mode == 3 and op.pas is not None:
        from dkx.monoenergetic import (  # noqa: PLC0415
            _monoenergetic_nu_star,
            _warn_if_pitch_underresolved,
        )

        _warn_if_pitch_underresolved(_monoenergetic_nu_star(op, geom), op.n_xi)

    import jax.numpy as jnp  # noqa: PLC0415

    n_rhs = 3 if rhs_mode == 2 else 2
    rhs = jnp.stack([op.rhs(which_rhs) for which_rhs in range(1, n_rhs + 1)], axis=1)

    _emit_lines(emit, [console.entering_solver_line(), console.main_solve_begin_line()])
    t0 = time.perf_counter()
    result = solve(op, rhs, **solver.solve_kwargs())
    solve_seconds = time.perf_counter() - t0
    _emit_lines(emit, [console.main_solve_done_line(seconds=solve_seconds)])
    if not result.converged:
        raise RuntimeError(
            f"transport-matrix solve did not converge (method={result.method}, "
            f"residuals={np.asarray(result.residual_norms)!r})"
        )

    state_vectors = np.asarray(result.x, dtype=np.float64).T  # (n_rhs, total_size)
    layout, vgrid, surface, species = operator_containers(op)
    transport_matrix = np.asarray(
        transport_matrix_from_state_vectors(
            layout, vgrid, surface, species, jnp.asarray(state_vectors),
            rhs_mode=rhs_mode, delta=op.delta, alpha=op.alpha,
            g_hat=float(geom.g_hat), i_hat=float(geom.i_hat),
            iota=float(geom.iota), b0_over_bbar=float(geom.b0_over_bbar),
        ),  # fmt: skip
        dtype=np.float64,
    )
    moments_table: Dict[str, np.ndarray] = {
        key: np.asarray(val, dtype=np.float64)
        for key, val in transport_moments_table(
            layout, vgrid, surface, species, jnp.asarray(state_vectors),
            rhs_mode=rhs_mode, delta=op.delta, alpha=op.alpha,
        ).items()  # fmt: skip
    }

    _emit_lines(emit, console.transport_matrix_lines(transport_matrix))

    d11_bounds: Dict[str, np.ndarray] | None = None
    if rhs_mode == 3 and d11_bounds_supported(op):
        # Variational entropy-production bounds bracketing transportMatrix[0][0]
        # (JAX-only diagnostic; see dkx.variational).
        bounds = monoenergetic_d11_bounds(
            op, jnp.asarray(state_vectors[0]),
            g_hat=float(geom.g_hat), i_hat=float(geom.i_hat),
            iota=float(geom.iota), b0_over_bbar=float(geom.b0_over_bbar),
        )  # fmt: skip
        d11_bounds = {
            "transportCoeffD11UpperBound": np.asarray(bounds.upper, dtype=np.float64),
            "transportCoeffD11LowerBound": np.asarray(bounds.lower, dtype=np.float64),
            "transportCoeffD11BoundGap": np.asarray(bounds.gap, dtype=np.float64),
        }

    output_path: Path | None = None
    if out_path is not None:
        elapsed = np.full((n_rhs,), solve_seconds / n_rhs, dtype=np.float64)
        solver_diagnostics: Dict[str, np.ndarray] | None = None
        if os.environ.get("DKX_WRITE_SOLVER_DIAGNOSTICS", "").strip().lower() in {
            "1", "true", "yes", "on",
        }:
            # Per-whichRHS residual diagnostics (the retired transport writer's
            # opt-in debug datasets, pinned by the write-output end-to-end test).
            residuals = np.atleast_1d(
                np.asarray(result.residual_norms, dtype=np.float64)
            ).reshape((n_rhs,))
            rhs_norms = np.linalg.norm(np.asarray(rhs, dtype=np.float64), axis=0).reshape((n_rhs,))
            rel = np.full((n_rhs,), np.nan, dtype=np.float64)
            valid = np.isfinite(residuals) & np.isfinite(rhs_norms) & (rhs_norms > 0.0)
            rel[valid] = residuals[valid] / rhs_norms[valid]
            solver_diagnostics = {
                "transportResidualNorms": residuals,
                "transportRhsNorms": rhs_norms,
                "transportRelativeResidualNorms": rel,
                "transportMaxResidualNorm": np.asarray(np.max(np.abs(residuals)), dtype=np.float64),
                "transportMaxRelativeResidualNorm": np.asarray(np.max(np.abs(rel)), dtype=np.float64),
            }
        output_path = write_transport_output(
            path=out_path, inp=inp, op=op, grids=grids, geom=geom, radial=radial,
            state_vectors=state_vectors, transport_matrix=transport_matrix,
            elapsed_times=elapsed, solver_diagnostics=solver_diagnostics,
            variational_diagnostics=d11_bounds, moments_table=moments_table,
            overwrite=overwrite, fortran_layout=fortran_layout,
        )  # fmt: skip

    if solver_trace_path is not None:
        rhs_norm = float(np.max(np.linalg.norm(np.asarray(rhs, dtype=np.float64), axis=0)))
        write_run_solver_trace(
            path=solver_trace_path, inp=inp, op=op, solve_result=result,
            rhs_norm=rhs_norm, solver_tol=float(solver.tol), selected_path="transport_matrix",
            elapsed_seconds=solve_seconds, input_namelist=source_path, output_path=out_path,
            compute_solution=False, compute_transport_matrix=True,
        )  # fmt: skip

    _emit_lines(emit, [console.goodbye_line()])
    return TransportRun(
        input=inp,
        operator=op,
        transport_matrix=transport_matrix,
        state_vectors=state_vectors,
        solve_result=result,
        moments=moments_table,
        output_path=output_path,
        d11_bounds=d11_bounds,
    )


# ---------------------------------------------------------------------------
# RHSMode=1: single-RHS profile-gradient run
# ---------------------------------------------------------------------------


def profile_moments_from_operator(
    op: KineticOperator,
    state_vector,
    *,
    ntv_kernel_tz=None,
) -> Dict[str, "np.ndarray"]:
    """Pure RHSMode=1 per-species moment table of a solved state (differentiable).

    Thin functional wrapper over :func:`dkx.moments.rhsmode1_moments`
    on the operator's own containers; every output is a jax array traced from
    ``op``'s species/geometry fields and ``state_vector``, so ``jax.grad`` of
    any entry (for example ``FSABjHat``) flows through both the moment
    integrals. With ``differentiable=True`` in :func:`dkx.solve.solve`, it
    also flows through the implicit solve.

    Args:
        op: the canonical operator (defines layout, grids, geometry, species).
        state_vector: solved state, shape ``(total_size,)``.
        ntv_kernel_tz: optional NTV geometric kernel ``(T, Z)``
            (:func:`dkx.moments.ntv_kernel`); when given, the ``NTV``
            and ``NTVBeforeSurfaceIntegral`` placeholders are replaced.

    Returns:
        The h5-named moment table with the species axis leading.
    """
    table = dict(_profile_moments_compiled(op, state_vector))
    if ntv_kernel_tz is not None:
        table.update(_profile_ntv_compiled(op, state_vector, ntv_kernel_tz))
    return table


def _profile_moments(op: KineticOperator, state_vector):
    """The moment table of :func:`profile_moments_from_operator`, NTV aside."""
    import jax.numpy as jnp  # noqa: PLC0415

    layout, vgrid, surface, species = operator_containers(op)
    return dict(
        rhsmode1_moments(
            layout, vgrid, surface, species, jnp.asarray(state_vector, dtype=jnp.float64),
            delta=op.delta, alpha=op.alpha, phi1_from_state=bool(op.include_phi1),
            phi1_hat=op.external_phi1_hat,
        )  # fmt: skip
    )


def _profile_ntv(op: KineticOperator, state_vector, ntv_kernel_tz):
    """The ``NTV`` entries of :func:`profile_moments_from_operator`."""
    import jax.numpy as jnp  # noqa: PLC0415

    layout, vgrid, surface, species = operator_containers(op)
    x_full = jnp.asarray(state_vector, dtype=jnp.float64)
    before, ntv = ntv_moments(layout, vgrid, surface, species, x_full, kernel=ntv_kernel_tz)
    return {"NTVBeforeSurfaceIntegral": before, "NTV": ntv}


# The moment integrals are several hundred small primitives. Compiled, a caller
# that does not ``jit`` (an eager ``jax.value_and_grad`` of an objective built on
# them, say) dispatches, linearizes and transposes them once instead of one at a
# time. The NTV entries are a separate program so that asking for them does not
# change how XLA fuses the fluxes: a run with and one without the NTV kernel
# (``run_profile`` and ``run_case``) get bitwise-identical flux integrals.
_profile_moments_compiled = jax.jit(_profile_moments)
_profile_ntv_compiled = jax.jit(_profile_ntv)


def _ntv_kernel_for(inp: SfincsInput, op: KineticOperator, geom: FluxSurfaceGeometry):
    """NTV kernel for the run's geometry (zero for VMEC scheme 5, as in v3)."""
    import jax.numpy as jnp  # noqa: PLC0415

    if inp.geometry.geometry_scheme == 5:
        return jnp.zeros_like(jnp.asarray(op.b_hat))
    _, _, surface, _ = operator_containers(op)
    _b0_eff, g_eff, i_eff = _effective_flux_functions(op, geom)
    return ntv_kernel(
        surface, u_hat=jnp.asarray(_u_hat(geom)), g_hat=g_eff, i_hat=i_eff, iota=float(geom.iota)
    )


def _species_results_console_lines(
    *, op: KineticOperator, moments: Dict[str, np.ndarray]
) -> tuple[str, ...]:
    """The diagnostics.F90 per-species results table from the moment dict."""
    mach = np.asarray(moments["MachUsingFSAThermalSpeed"], dtype=np.float64)  # (S,T,Z)
    sources = np.asarray(moments["sources"], dtype=np.float64) if "sources" in moments else None
    entries: list[dict] = []
    for s in range(op.n_species):
        entry: dict = {
            key: float(np.asarray(moments[key], dtype=np.float64)[s])
            for key in (
                "FSADensityPerturbation", "FSABFlow", "FSAPressurePerturbation", "NTV",
                "particleFlux_vm0_psiHat", "particleFlux_vm_psiHat",
                "momentumFlux_vm0_psiHat", "momentumFlux_vm_psiHat",
                "heatFlux_vm0_psiHat", "heatFlux_vm_psiHat",
            )  # fmt: skip
        }
        entry["classicalParticleFlux"] = float(moments["classicalParticleFlux_psiHat"][s])
        entry["classicalHeatFlux"] = float(moments["classicalHeatFlux_psiHat"][s])
        entry["MachMax"] = float(np.max(mach[s]))
        entry["MachMin"] = float(np.min(mach[s]))
        if sources is not None:
            if op.constraint_scheme in (1, 3, 4):
                entry["particleSource"] = float(sources[0, s])
                entry["heatSource"] = float(sources[1, s])
            elif op.constraint_scheme == 2:
                entry["sources"] = [float(v) for v in sources[:, s]]
        entries.append(entry)
    return console.species_results_lines(
        species_results=entries,
        fsab_j_hat=float(np.asarray(moments["FSABjHat"], dtype=np.float64)),
        include_phi1=False,
        constraint_scheme=op.constraint_scheme,
    )


def run_profile(
    namelist_path: str | Path | SfincsInput,
    *,
    method: str = "auto",
    tol: float | None = None,
    solver: SolverOptions | None = None,
    out_path: str | Path | None = None,
    overwrite: bool = True,
    fortran_layout: bool = True,
    solver_trace_path: str | Path | None = None,
    emit: Callable[[str], None] | None = None,
) -> ProfileRun:
    """Run a SFINCS v3 RHSMode=1 profile-gradient calculation end to end.

    Args:
        namelist_path: SFINCS ``input.namelist`` file (validated on load), or
            an in-memory :class:`dkx.inputs.SfincsInput` (runs without
            touching disk; a programmatic input's serialized
            :meth:`~dkx.inputs.SfincsInput.to_namelist` text becomes the
            output's ``input.namelist`` provenance dataset).  The
            RHSMode=3 monoenergetic forcing adapter is *not* applied: RHSMode=1
            keeps the deck's collision operator, Er terms, and speed grid.
        method: :func:`dkx.solve.solve` method (``"auto"`` picks
            structured direct for the PAS/DKES family and recycled Krylov for
            Fokker-Planck collisions).
        tol: relative residual tolerance for the single-RHS solve; ``None`` reads
            the deck's ``solverTolerance`` (``1e-10`` if the deck omits it).
        solver: full typed knob set (:class:`dkx.api.SolverOptions`) for
            the single-RHS solve; when given, it supersedes ``method``
            and ``tol``.  ``includePhi1`` decks route to the Newton-Krylov
            Phi1 solve, whose tolerances stay on the
            ``DKX_PHI1_NEWTON_TOL``/``DKX_PHI1_GMRES_TOL`` knobs.
        out_path: optional ``sfincsOutput`` file (``.h5``, ``.nc``, or ``.npz``)
            written by :func:`dkx.writer.write_profile_output`.
        overwrite: when ``False``, raise :class:`FileExistsError` if
            ``out_path`` already exists.
        fortran_layout: store the Fortran column-major dataset layout in
            ``out_path`` (default); ``False`` stores Python-native layout.
        solver_trace_path: optional JSON sidecar path; when set, a versioned
            :class:`dkx.solver_trace.SolverTrace` is written from
            the single-RHS :class:`dkx.solve.SolveResult`.
        emit: per-line stdout sink for the Fortran-parity print blocks
            (``print`` reproduces the v3 console flow); ``None`` (default) silences it.

    Returns:
        A :class:`ProfileRun` with the state, solver stats, and the full
        per-species moment table.
    """
    inp, source_path, input_name = _resolve_run_input(namelist_path)
    if solver is None:
        solver = SolverOptions(method=method, tol=_deck_tolerance(inp) if tol is None else tol)
    general = inp.general
    if general.rhs_mode in (2, 3):
        raise NotImplementedError(
            "run_profile supports RHSMode 1, 4 and 5; use run_transport_matrix for RHSMode 2/3."
        )
    raw = inp.raw
    if raw is None:
        raise ValueError("run_profile requires an input parsed from a namelist file.")
    if general.rhs_mode > 3:  # the same kinetic equation, plus derivatives of its solution
        raw = replace(raw, groups={**raw.groups, "general": {**raw.group("general"), "RHSMODE": 1}})
    if inp.general.ambipolar_solve:
        from dkx.er import _raw_with_er, find_ambipolar_er  # noqa: PLC0415

        root = find_ambipolar_er(
            raw, er_bracket=(inp.general.er_min, inp.general.er_max), max_iter=inp.general.n_er_ambipolar_solve,
            field_tol=inp.general.er_search_tolerance_dx, solve_method=solver.method, tol=solver.tol, emit=emit,
        )  # fmt: skip
        if not root.converged:
            raise RuntimeError(f"ambipolarSolve = .true. found no root of the radial current: {root.message}")
        raw = _raw_with_er(raw, root.er)
        inp = replace(inp, physics=replace(inp.physics, er=root.er), raw=raw)

    build = _profiled_operator_build(raw)
    op, grids = build.operator, build.grids
    geom: FluxSurfaceGeometry = build.geometry
    radial: RadialCoordinates = build.radial

    _emit_lines(emit, _startup_lines(inp=inp, op=op, grids=grids, input_name=input_name))

    _emit_lines(emit, [console.entering_solver_line(), console.main_solve_begin_line()])
    t0 = time.perf_counter()
    if op.include_phi1:
        # includePhi1 makes the DKE nonlinear (quasineutrality); the canonical
        # Newton solve in dkx.phi1 wraps solve() as its inner linear step.
        import jax.numpy as jnp  # noqa: PLC0415

        from dkx.phi1 import solve_phi1_history  # noqa: PLC0415

        # v3 SNES parity tolerances (the retired writer's defaults): the
        # Newton and inner-Krylov tolerances control how many Newton iterates
        # are ACCEPTED, and the sfincsOutput NIterations axis stores one entry
        # per accepted iterate.  1e-12/1e-12 reproduces the Fortran fixtures'
        # per-iteration axis; both stay env-overridable as before.
        def _env_tol(name: str, default: float) -> float:
            raw_val = os.environ.get(name, "").strip()
            if not raw_val:
                return default
            try:
                return float(raw_val)
            except ValueError:
                return default

        newton_tol = _env_tol("DKX_PHI1_NEWTON_TOL", 1.0e-12)
        gmres_tol = _env_tol("DKX_PHI1_GMRES_TOL", 1.0e-12)
        phi1_result, phi1_history = solve_phi1_history(
            op, tol=newton_tol, gmres_tol=gmres_tol, emit=emit
        )
        state_history = [np.asarray(x, dtype=np.float64).reshape((-1,)) for x in phi1_history]
        state_vector = np.asarray(phi1_result.x, dtype=np.float64).reshape((-1,))
        op = phi1_result.operator  # carries phi1_lin_state = solved state
        result = SolveResult(
            x=jnp.reshape(phi1_result.x, (-1, 1)),
            method="phi1_newton_krylov",
            iterations=phi1_result.inner_iterations_total,
            residual_norms=jnp.asarray([phi1_result.residual_norm], dtype=jnp.float64),
            converged=phi1_result.converged,
            recycle=None,
            timings=phi1_result.timings or {},
        )
    else:
        rhs = op.rhs()
        result = solve(op, rhs, **solver.solve_kwargs())
        state_vector = np.asarray(result.x, dtype=np.float64).reshape((-1,))
        state_history = None
    solve_seconds = time.perf_counter() - t0
    _emit_lines(emit, [console.main_solve_done_line(seconds=solve_seconds)])
    if not result.converged:
        raise RuntimeError(
            f"RHSMode=1 solve did not converge (method={result.method}, "
            f"residuals={np.asarray(result.residual_norms)!r})"
        )

    table = profile_moments_from_operator(
        op, state_vector, ntv_kernel_tz=_ntv_kernel_for(inp, op, geom)
    )
    moments: Dict[str, np.ndarray] = {
        key: np.asarray(val, dtype=np.float64) for key, val in table.items()
    }

    # Classical fluxes at the run's gradients (classicalTransport.F90).
    _, _, surface, species = operator_containers(op)
    gpsipsi, diotadpsi_hat = _geometry_extras(inp=inp, grids=grids, geom=geom, radial=radial)
    pf, hf = classical_fluxes(
        use_phi1=False, surface=surface, species=species,
        gpsipsi=gpsipsi, phi1_hat=np.zeros_like(gpsipsi),
        alpha=op.alpha, delta=op.delta, nu_n=inp.physics.nu_n,
        dn_hat_dpsi_hat=op.dn_hat_dpsi_hat, dt_hat_dpsi_hat=op.dt_hat_dpsi_hat,
    )  # fmt: skip
    moments["classicalParticleFlux_psiHat"] = np.asarray(pf, dtype=np.float64)
    moments["classicalHeatFlux_psiHat"] = np.asarray(hf, dtype=np.float64)

    if general.rhs_mode > 3:
        from dkx.sensitivity import deck_sensitivities  # noqa: PLC0415

        moments.update(deck_sensitivities(inp, **solver.solve_kwargs()))

    _emit_lines(emit, _species_results_console_lines(op=op, moments=moments))

    output_path: Path | None = None
    if out_path is not None:
        residual_norms = np.atleast_1d(np.asarray(result.residual_norms, dtype=np.float64))
        residual_norm = float(np.max(residual_norms)) if residual_norms.size else None
        output_path = write_profile_output(
            path=out_path, inp=inp, op=op, grids=grids, geom=geom, radial=radial,
            state_vector=state_vector, state_history=state_history,
            elapsed_seconds=solve_seconds,
            converged=bool(result.converged) if op.include_phi1 else None,
            solver_method=result.method, solver_requested_method=result.method,
            residual_norm=residual_norm,
            geometry_extras=(gpsipsi, diotadpsi_hat), moments_table=moments,
            overwrite=overwrite, fortran_layout=fortran_layout,
        )  # fmt: skip

    if solver_trace_path is not None:
        try:
            rhs_norm = float(np.linalg.norm(np.asarray(op.rhs(), dtype=np.float64)))
        except Exception:  # noqa: BLE001
            rhs_norm = 0.0
        write_run_solver_trace(
            path=solver_trace_path, inp=inp, op=op, solve_result=result,
            rhs_norm=rhs_norm, solver_tol=float(solver.tol), selected_path="rhsmode1_solution",
            elapsed_seconds=solve_seconds, input_namelist=source_path, output_path=out_path,
            compute_solution=True, compute_transport_matrix=False,
        )  # fmt: skip

    _emit_lines(emit, [console.goodbye_line()])
    return ProfileRun(
        input=inp,
        operator=op,
        state_vector=state_vector,
        solve_result=result,
        moments=moments,
        output_path=output_path,
    )


# ---------------------------------------------------------------------------
# Geometry-only: write the base/geometry output datasets without solving
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GeometryRun:
    """Result of one ``--geometry-only`` canonical-stack write (no solve)."""

    input: SfincsInput
    operator: KineticOperator
    output_path: Path


def run_geometry(
    namelist_path: str | Path | SfincsInput,
    *,
    out_path: str | Path,
    overwrite: bool = True,
    fortran_layout: bool = True,
    solver_trace_path: str | Path | None = None,
    emit: Callable[[str], None] | None = None,
) -> GeometryRun:
    """Write the geometry-only ``sfincsOutput`` file for a deck without solving.

    Builds the canonical operator, grids, and flux-surface geometry exactly as
    :func:`run_profile`/:func:`run_transport_matrix` would, then emits the
    state-independent base/geometry datasets (``NIterations=0``) via
    :func:`dkx.writer.write_geometry_output`.

    Args:
        namelist_path: SFINCS ``input.namelist`` file (validated on load), or
            an in-memory :class:`dkx.inputs.SfincsInput`.
        out_path: output file; the suffix selects ``.h5``/``.nc``/``.npz``.
        overwrite: when ``False``, raise :class:`FileExistsError` if
            ``out_path`` already exists.
        fortran_layout: store the Fortran column-major dataset layout
            (default); ``False`` stores Python-native layout.
        solver_trace_path: optional JSON sidecar path; when set, a
            ``selected_path="geometry_only"`` trace is written (no solve ran).
        emit: per-line stdout sink for the startup print block; ``None``
            silences it.

    Returns:
        A :class:`GeometryRun` with the resolved output path.
    """
    t0 = time.perf_counter()
    inp, source_path, input_name = _resolve_run_input(namelist_path)
    raw = inp.raw if inp.general.rhs_mode == 1 else _raw_with_validated_overrides(inp)
    if raw is None:
        raise ValueError("run_geometry requires an input parsed from a namelist file.")

    build = kinetic_operator_build_from_namelist(raw)
    op, grids = build.operator, build.grids
    geom: FluxSurfaceGeometry = build.geometry
    radial: RadialCoordinates = build.radial

    _emit_lines(emit, _startup_lines(inp=inp, op=op, grids=grids, input_name=input_name))

    output_path = write_geometry_output(
        path=out_path, inp=inp, op=op, grids=grids, geom=geom, radial=radial,
        overwrite=overwrite, fortran_layout=fortran_layout,
    )  # fmt: skip

    if solver_trace_path is not None:
        write_geometry_solver_trace(
            path=solver_trace_path, inp=inp, op=op,
            elapsed_seconds=time.perf_counter() - t0,
            input_namelist=source_path, output_path=out_path,
        )  # fmt: skip

    _emit_lines(emit, [console.goodbye_line()])
    return GeometryRun(input=inp, operator=op, output_path=output_path)


# ---------------------------------------------------------------------------
# Namelist-level dispatch: one entry point for "solve this deck and write out"
# ---------------------------------------------------------------------------


def run_from_namelist(
    namelist_path: str | Path | SfincsInput,
    *,
    out_path: str | Path,
    method: str = "auto",
    tol: float | None = None,
    solver: SolverOptions | None = None,
    overwrite: bool = True,
    fortran_layout: bool = True,
    solver_trace_path: str | Path | None = None,
    emit: Callable[[str], None] | None = None,
    geometry_only: bool = False,
) -> GeometryRun | ProfileRun | TransportRun:
    """Run a deck end to end and write its output file, dispatching on RHSMode.

    This is the Python equivalent of the ``dkx write-output`` CLI flow:
    ``geometry_only`` routes to :func:`run_geometry`, RHSMode=1 to
    :func:`run_profile`, and RHSMode=2/3 to :func:`run_transport_matrix`.

    Args:
        namelist_path: SFINCS ``input.namelist`` file (validated on load), or
            an in-memory :class:`dkx.inputs.SfincsInput` (runs without
            touching disk).
        out_path: output file; the suffix selects ``.h5``/``.nc``/``.npz``.
        method: :func:`dkx.solve.solve` method for the solve runs.
        tol: relative residual tolerance; ``None`` reads the deck's
            ``solverTolerance`` (``1e-10`` if the deck omits it), as in
            :func:`run_profile`.
        solver: full typed knob set (:class:`dkx.api.SolverOptions`);
            when given, it supersedes ``method`` and ``tol``.
        overwrite: when ``False``, raise :class:`FileExistsError` if
            ``out_path`` already exists.
        fortran_layout: store the Fortran column-major dataset layout
            (default); ``False`` stores Python-native layout.
        solver_trace_path: optional JSON sidecar path for a versioned
            :class:`dkx.solver_trace.SolverTrace`.
        emit: per-line stdout sink for the Fortran-parity print blocks;
            ``None`` (default) silences them.

    Returns:
        The underlying :class:`GeometryRun`, :class:`ProfileRun`, or
        :class:`TransportRun` (all carry ``output_path``).
    """
    if not isinstance(namelist_path, SfincsInput):
        namelist_path = Path(namelist_path)
    if geometry_only:
        return run_geometry(
            namelist_path,
            out_path=out_path,
            overwrite=overwrite,
            fortran_layout=fortran_layout,
            solver_trace_path=solver_trace_path,
            emit=emit,
        )
    if isinstance(namelist_path, SfincsInput):
        rhs_mode = int(namelist_path.general.rhs_mode)
    else:
        rhs_mode = int(read_sfincs_input(namelist_path).group("general").get("RHSMODE", 1))
    if rhs_mode not in (2, 3):
        return run_profile(
            namelist_path,
            method=method,
            tol=tol,
            solver=solver,
            out_path=out_path,
            overwrite=overwrite,
            fortran_layout=fortran_layout,
            solver_trace_path=solver_trace_path,
            emit=emit,
        )
    return run_transport_matrix(
        namelist_path,
        method=method,
        tol=tol,
        solver=solver,
        out_path=out_path,
        overwrite=overwrite,
        fortran_layout=fortran_layout,
        solver_trace_path=solver_trace_path,
        emit=emit,
    )


def _with_parameters(case: SfincsInput, parameters: dict[str, Any]) -> SfincsInput:
    """Return ``case`` with SFINCS input parameters overridden by Fortran name.

    Each section declares its Fortran spelling in the field metadata, so the
    override lands in the section that owns the name rather than requiring the
    caller to know which one that is.  An unknown name is an error rather than
    a silent no-op --- a mistyped ``Ntheta`` that quietly did nothing would be
    a convergence scan that never changed resolution.
    """
    owners: dict[str, tuple[str, str]] = {}
    for section_name in ("general", "geometry", "species", "physics", "resolution",
                         "other", "preconditioner"):  # fmt: skip
        section = getattr(case, section_name)
        for field_info in dataclasses.fields(section):
            fortran = field_info.metadata.get("nml")
            if fortran:
                owners[fortran.lower()] = (section_name, field_info.name)

    updates: dict[str, dict[str, Any]] = {}
    unknown = []
    for name, value in parameters.items():
        owner = owners.get(name.lower())
        if owner is None:
            unknown.append(name)
            continue
        section_name, attribute = owner
        updates.setdefault(section_name, {})[attribute] = value
    if unknown:
        raise TypeError(
            f"unknown SFINCS input parameter(s): {', '.join(sorted(unknown))}. "
            "Names are the Fortran namelist spellings, e.g. Ntheta, Nzeta, rN_wish."
        )
    replaced = {name: dataclasses.replace(getattr(case, name), **values)
                for name, values in updates.items()}  # fmt: skip
    return dataclasses.replace(case, **replaced)

def run(
    case: "str | Path | SfincsInput | Case | None" = None,
    *,
    out_path: "str | Path | None" = None,
    method: str = "auto",
    tol: float | None = None,
    emit: Callable[[str], None] | None = None,
    **parameters: Any,
) -> "GeometryRun | ProfileRun | TransportRun | Result":
    """Solve one case and return its result.  The entry point to reach for first.

    Native and compatibility inputs share this entry point:

    - ``run(Case.from_file("case.toml"))`` --- the native physical schema,
      normalized directly into the accepted numerical kernels and returned as
      an immutable :class:`dkx.Result`.

    - ``run("input.namelist")`` --- an SFINCS deck on disk, exactly as the
      Fortran code would read it.
    - ``run(geometryScheme=1, Ntheta=15, ...)`` --- no file at all; the
      parameters are the ones a deck would carry, passed as keywords.
    - ``run(deck, Ntheta=25)`` --- a deck with a few parameters overridden,
      which is what a convergence scan is.

    Which calculation runs is read from the case rather than chosen by the
    caller: ``RHSMode=1`` gives profile-gradient fluxes and flows,
    ``RHSMode=2/3`` a transport matrix.  ``out_path`` writes an ``sfincsOutput``
    file whose suffix picks the format (``.h5``, ``.nc``, ``.npz``); omit it to
    keep the run in memory.

    ``method`` selects the linear solve: ``"auto"`` (default) picks a route
    from the operator's structure, ``"direct"`` forces the sparse direct
    (host SuperLU) factorization of the assembled matrix, ``"iterative"`` forces the preconditioned Krylov route.

    Args:
        case: native :class:`dkx.Case`, deck path, an in-memory
            :class:`~dkx.inputs.SfincsInput`, or ``None`` to build a
            compatibility input from ``parameters`` alone.
        out_path: output file to write; ``None`` keeps the result in memory only.
        method: ``"auto"``, ``"direct"`` or ``"iterative"``.
        tol: relative residual tolerance for deck inputs; ``None`` reads the
            deck's ``solverTolerance``.  A native :class:`dkx.Case` carries its
            own tolerance and ignores ``tol``.
        emit: sink for the Fortran-parity progress block; ``None`` is silent.
        **parameters: SFINCS input parameters, overriding the case.

    Returns:
        Native inputs return :class:`dkx.Result`. Compatibility inputs return
        :class:`ProfileRun` (RHSMode=1) or :class:`TransportRun` (RHSMode=2/3).

    Example:
        >>> run = dkx.run("input.namelist")            # doctest: +SKIP
        >>> float(run.moments["FSABjHat"])             # doctest: +SKIP
    """
    if case is None and not parameters:
        raise TypeError(
            "run() needs a case: a deck path, an SfincsInput, or input parameters "
            "as keywords, e.g. run(geometryScheme=1, Ntheta=15, ...)"
        )
    if isinstance(case, Case):
        if parameters:
            raise TypeError(
                "native Case fields cannot be overridden with SFINCS namelist keywords; "
                "construct a replaced immutable Case instead"
            )
        from dkx.execution import run_case  # noqa: PLC0415

        return run_case(case, out_path=out_path, emit=emit)
    if case is None:
        case = SfincsInput.from_params(**parameters)
    elif parameters:
        base = case if isinstance(case, SfincsInput) else sfincs_input_from_raw(
            read_sfincs_input(Path(case)))
        case = _with_parameters(base, parameters)
    if out_path is not None:
        return run_from_namelist(case, out_path=out_path, method=method, tol=tol, emit=emit)
    rhs_mode = int(
        case.general.rhs_mode if isinstance(case, SfincsInput)
        else read_sfincs_input(Path(case)).group("general").get("RHSMODE", 1)
    )
    driver = run_profile if rhs_mode not in (2, 3) else run_transport_matrix
    return driver(case, method=method, tol=tol, emit=emit)


# ``dkx.run`` has to be two things at once: the module that holds run_profile,
# run_transport_matrix and the moment helpers, and the callable a user reaches
# for first.  Python binds a submodule onto its package on import, so a plain
# function export loses the slot the moment anything does `from dkx.run import
# ...` -- order-dependent, silent, and it reads as the package being broken.
# Making the module callable settles it in the one place that cannot disagree
# with itself: `dkx.run(case)`, `dkx.run.run_profile`, `from dkx.run import x`
# and `monkeypatch.setattr("dkx.run.run_profile", ...)` all work, in any order.
class _CallableModule(_types.ModuleType):
    def __call__(self, *args, **kwargs):
        return run(*args, **kwargs)


_sys.modules[__name__].__class__ = _CallableModule
