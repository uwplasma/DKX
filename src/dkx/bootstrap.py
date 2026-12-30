"""Kinetic bootstrap current as an objective term on a VMEX equilibrium.

``vmex.core.bootstrap.RedlBootstrapMismatch`` drives a VMEC equilibrium toward
the Redl *analytic* bootstrap current.  This module is the drift-kinetic
counterpart: DKX solves the linearized drift-kinetic equation on the same
equilibrium and returns :math:`\\langle j_\\parallel B\\rangle` itself.  Redl
is a fit valid in the banana regime for a quasisymmetric field; the kinetic
current is a solve on the actual geometry.

Two terms, one per derivative lane of ``vmex.optimize``:

- :class:`KineticBootstrapMismatch` is traced (VMEX state -> Boozer spectrum
  -> DKX), so VMEX's implicit Jacobian differentiates it.  Same residual and
  interface as ``RedlBootstrapMismatch``; one import and one tuple::

      from dkx.bootstrap import KineticBootstrapMismatch

      kinetic = KineticBootstrapMismatch(profiles, surfaces=SURFACES)
      objective_function_terms.append((kinetic, 0.0, KINETIC_WEIGHT))

- :class:`KineticBootstrapCurrent` is a host term on the written wout
  (VMEC-file route, optionally at the ambipolar root), for problems built with
  ``derivative_method="finite_difference"``.  Each residual evaluation costs
  one DKX solve per surface (per ``E_r`` point when ``ambipolar=True``), so
  keep ``surfaces`` short.
"""

from __future__ import annotations

import os
import tempfile
import warnings
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from dkx.units import PARALLEL_CURRENT

__all__ = ["AmbipolarBootstrapSummary", "DEFAULT_COLLISION_OPERATOR", "DEFAULT_ER_BRACKET",
           "DEFAULT_RESOLUTION", "KineticBootstrapCurrent", "KineticBootstrapMismatch",
           "calibrate_lbd_equilibrium", "check_bootstrap_jacobian_fd",
           "edge_weighted_stability_profile", "evaluate_ambipolar_bootstrap",
           "plot_ambipolar_bootstrap_summary", "plot_bootstrap_optimization_summary",
           "plot_kinetic_bootstrap_current"]  # fmt: skip

#: Grid for one bootstrap-current solve with spectral angles. On two precise-QA surfaces and a QH one it
#: is within about 2.1 % of 29 x 47 x 64 x 7 at ``E_r = 0`` (docs/physics/reduced_models.md).
DEFAULT_RESOLUTION: dict[str, int] = {"n_theta": 21, "n_zeta": 31, "n_xi": 48, "n_x": 5}

#: ``E_r`` values (kV/m) bracketing the ion root, used only when the ambipolar
#: root is requested.
DEFAULT_ER_BRACKET: tuple[float, ...] = (-8.0, -4.0, -2.0, -1.0, -0.4, 0.4, 1.0, 2.0)

#: The full linearized Fokker-Planck operator, and not a cheaper one.  The
#: bootstrap current *is* the parallel-momentum moment, which is exactly what
#: pitch-angle scattering gets wrong: it has no momentum-restoring term.
#: On ``wout_LandremanPaul2021_QA_beta2p5_bootstrap`` at s = 0.75, with n0 =
#: 2e20 m^-3, T0 = 11.25 keV, E_r = 0 and ``21 x 31 x 32 x 5``, pitch-angle
#: scattering gives 1.28x the full Fokker-Planck current and the
#: momentum-corrected route (``dkx.momentum_correction``) 0.93x. The traced
#: pitch-angle row in ``examples/advanced`` is 1.5-1.6x Redl on its own
#: equilibrium and coarser grid.
DEFAULT_COLLISION_OPERATOR: int = 0

#: A fixed scale of 1 MA T/m^2 keeps each residual in VMEX plotting units
#: and keeps its normalization independent of the equilibrium. The tuple
#: weight provides the remaining scaling.
DEFAULT_REFERENCE_CURRENT: float = 1.0e6

_TEMPLATE = """&general
  RHSMode = 1
/
&geometryParameters
  geometryScheme = 5
  equilibriumFile = "{equilibrium}"
  VMECRadialOption = 0
  VMEC_Nyquist_option = 2
  inputRadialCoordinate = 3
  rN_wish = {r_n:.10g}
/
&speciesParameters
  Zs = 1.0d+0 -1.0d+0
  mHats = 1.0d+0 5.446170214d-4
  nHats = {n_hat:.10g} {n_hat:.10g}
  THats = {ti_hat:.10g} {te_hat:.10g}
  dNHatdrHats = {dn_drhat:.10g} {dn_drhat:.10g}
  dTHatdrHats = {dti_drhat:.10g} {dte_drhat:.10g}
/
&physicsParameters
  Delta = 4.5694d-3
  alpha = 1.0d+0
  nu_n = 8.330d-3
  Er = {er:.10g}
  collisionOperator = {collision_operator}
/
&resolutionParameters
  Ntheta = {n_theta}
  Nzeta = {n_zeta}
  Nxi = {n_xi}
  NL = 4
  Nx = {n_x}
  solverTolerance = 1d-8
/
&otherNumericalParameters{angles}
/
&preconditionerOptions
/
"""


def _minor_radius(equilibrium: str | Path) -> float:
    """``aHat = Aminor_p`` from the wout (``geometry.F90:130``), NetCDF or text."""
    from dkx.magnetic_geometry import read_vmec_wout  # noqa: PLC0415

    value = float(read_vmec_wout(equilibrium).aminor_p)
    if not value > 0.0:
        raise ValueError(f"wout {str(equilibrium)!r} has Aminor_p={value!r}; it must be positive")
    return value


def _polynomial(coefficients: Any, s: float) -> tuple[float, float]:
    """Value and ``d/ds`` of ``sum_k c[k] s**k`` (the simsopt/VMEX convention)."""
    c = np.atleast_1d(np.asarray(coefficients, dtype=float))
    value = 0.0
    dds = 0.0
    for k in range(c.size - 1, -1, -1):
        dds = dds * s + value
        value = value * s + float(c[k])
    return value, dds


@dataclass
class KineticBootstrapCurrent:
    """DKX ``<j.B>`` on ``surfaces`` of a VMEX equilibrium, as a residual vector.

    ``profiles`` is any object carrying ``ne_coeffs`` [m^-3],
    ``Te_coeffs`` [eV] and ``Ti_coeffs`` [eV] --- polynomial coefficients in
    ``s``, lowest order first.  ``vmex.core.bootstrap.KineticProfiles`` is
    exactly that, so the same profile object feeds this term and the Redl one
    and the two are guaranteed to describe the same plasma.

    The residual for surface :math:`i` is
    :math:`\\langle j_\\parallel B\\rangle_i / \\mathrm{reference\\_current}`
    against target 0, so with the default scale a residual row is that surface's
    current in MA T/m\\ :sup:`2`.  A finite-beta stellarator carries a few tenths
    of that, which puts the rows in the same range as a Redl ``f_boot`` term and
    makes the tuple weight the only knob worth turning.

    ``er_kV_per_m`` is the prescribed radial electric field; the default of zero
    is the standard choice for a bootstrap-current objective, because
    :math:`\\langle j_\\parallel B\\rangle` depends on :math:`E_r` far more
    weakly than the radial fluxes do.  The grid error is not smaller there: on a
    precise-QA surface it is largest at zero field.  Set ``ambipolar=True`` to solve for the
    ambipolar root at every surface instead --- physically the better answer
    for regular stellarator roots, and ``len(er_values)`` times the cost.

    ``spectral_angles=False`` solves with fourth-order finite differences in both angles
    instead of Fourier derivatives.  They need more ``n_theta`` (docs/physics/reduced_models.md).
    """

    profiles: Any
    surfaces: Sequence[float] = (0.25, 0.5, 0.75)
    resolution: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_RESOLUTION))
    er_kV_per_m: float = 0.0
    ambipolar: bool = False
    er_values: Sequence[float] = DEFAULT_ER_BRACKET
    reference_current: float = DEFAULT_REFERENCE_CURRENT
    collision_operator: int = DEFAULT_COLLISION_OPERATOR
    verbose: bool = False
    spectral_angles: bool = True

    name = "j_boot_dkx"

    def __post_init__(self) -> None:
        self.surfaces = np.atleast_1d(np.asarray(self.surfaces, dtype=float))
        self.reference_current = float(self.reference_current)
        if not np.isfinite(self.reference_current) or self.reference_current <= 0.0:
            raise ValueError("reference_current must be finite and positive.")
        self._cache: tuple[Any, np.ndarray] | None = None
        self._grid_warned = False

    # -- plasma and deck ------------------------------------------------------

    def plasma_at(self, s: float, *, a_hat: float) -> dict[str, float]:
        """The ``&speciesParameters`` entries for surface ``s``.

        SFINCS normalizes to ``nBar = 1e20 m^-3`` and ``TBar = 1 keV``
        (:mod:`dkx.units`).  The deck leaves
        ``inputRadialCoordinateForGradients`` at the v3 default of 4, because
        that is the only code that drives the potential with ``Er`` --- any
        other choice raises "Er != 0 with a non-Er
        inputRadialCoordinateForGradients", which ``ambipolar=True`` would hit
        immediately.  Code 4 wants ``d/drHat``, and the profile polynomials are
        in ``s``, so the chain rule is
        ``d/drHat = (1/aHat) d/drN = (2 sqrt(s) / aHat) d/ds``.
        """
        ne, dne = _polynomial(self.profiles.ne_coeffs, s)
        te, dte = _polynomial(self.profiles.Te_coeffs, s)
        ti, dti = _polynomial(self.profiles.Ti_coeffs, s)
        to_r_hat = 2.0 * float(np.sqrt(max(s, 0.0))) / float(a_hat)
        return {
            "n_hat": ne / 1.0e20, "dn_drhat": dne / 1.0e20 * to_r_hat,
            "te_hat": te / 1.0e3, "dte_drhat": dte / 1.0e3 * to_r_hat,
            "ti_hat": ti / 1.0e3, "dti_drhat": dti / 1.0e3 * to_r_hat,
        }  # fmt: skip

    def namelist(self, equilibrium: str | Path, s: float, *, er: float,
                 a_hat: float | None = None) -> str:  # fmt: skip
        """The full DKX input deck for one surface of one equilibrium.

        ``a_hat`` defaults to the equilibrium's own ``Aminor_p``; pass it
        explicitly only to build a deck without touching the file.
        """
        if a_hat is None:
            a_hat = _minor_radius(equilibrium)
        return _TEMPLATE.format(
            equilibrium=str(equilibrium), r_n=float(np.sqrt(max(s, 0.0))), er=float(er),
            collision_operator=int(self.collision_operator),
            angles="\n  thetaDerivativeScheme = 0\n  zetaDerivativeScheme = 0" if self.spectral_angles else "",
            **self.plasma_at(float(s), a_hat=a_hat), **self.resolution,
        )  # fmt: skip

    # -- evaluation -----------------------------------------------------------

    def current_profile(self, eq: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(s, <j.B>)`` in A T/m^2 --- the unit of the VMEC ``jdotb``.

        Surfaces DKX cannot solve are reported as ``nan`` rather than as zero:
        a failed solve is not a device with no bootstrap current.
        """
        return np.asarray(self.surfaces, dtype=float), self._evaluate(eq)

    def residuals(self, eq: Any) -> np.ndarray:
        """``<j.B> / reference_current`` per surface; target 0."""
        values = np.asarray(self._evaluate(eq), dtype=float)
        if not np.all(np.isfinite(values)):
            raise RuntimeError("bootstrap-current evaluation returned a nonfinite surface value.")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            residuals = values / self.reference_current
        if not np.all(np.isfinite(residuals)):
            raise RuntimeError("bootstrap-current residuals must be finite.")
        return residuals

    def profile(self, eq: Any) -> np.ndarray:
        """Per-surface squared residuals (``sum = total``)."""
        r = self.residuals(eq)
        with np.errstate(over="ignore", invalid="ignore"):
            squared = r * r
        if not np.all(np.isfinite(squared)):
            raise RuntimeError("bootstrap-current objective profile must be finite.")
        return squared

    def total(self, eq: Any) -> float:
        """Scalar objective ``sum(residuals**2)``."""
        total = float(np.sum(self.profile(eq)))
        if not np.isfinite(total):
            raise RuntimeError("bootstrap-current objective total must be finite.")
        return total

    def J(self, eq: Any) -> np.ndarray:
        """Objective-term entry point for ``vmex.optimize`` least squares."""
        return self.residuals(eq)

    __call__ = J

    # -- internals ------------------------------------------------------------

    def _evaluate(self, eq: Any) -> np.ndarray:
        """One DKX solve per surface, memoized for the equilibrium object itself.

        The reporter asks for ``total`` right after the optimizer has asked for
        ``residuals`` on the same equilibrium; without this the second call pays
        for every solve again.  The cache holds one entry and keeps a strong
        reference to the equilibrium, because identity is the key and a freed
        object's ``id`` can be handed to its successor.
        """
        cached = self._cache
        if cached is not None and cached[0] is eq:
            return cached[1]
        with tempfile.TemporaryDirectory() as work:
            path = self._wout_path(eq, Path(work))
            self._warn_if_coarse(path)
            values = np.array([self._one_surface(path, float(s), Path(work))
                               for s in self.surfaces], dtype=float)  # fmt: skip
        self._cache = (eq, values)
        return values

    def _warn_if_coarse(self, equilibrium: Path) -> None:
        """Warn, once, at the first equilibrium on which the grid is below what the automatic-resolution rule asks for.

        Until then every new equilibrium is read again, about 20 ms for three surfaces.
        """
        if self._grid_warned:
            return
        import warnings  # noqa: PLC0415

        from dkx.auto_grid import choose_grid, field_shapes  # noqa: PLC0415
        from dkx.config import SpeciesConfig  # noqa: PLC0415

        shapes = field_shapes("vmec", equilibrium.resolve(), [float(s) for s in self.surfaces], Path.cwd())
        if shapes is None:  # unreadable: the solve reports that itself
            return
        ne, te, ti = ([_polynomial(c, float(s))[0] for s in self.surfaces] for c in
                      (self.profiles.ne_coeffs, self.profiles.Te_coeffs, self.profiles.Ti_coeffs))
        density = tuple(ne)
        grid = choose_grid([SpeciesConfig("ion", 1.0, 1.0, density, tuple(t / 1e3 for t in ti)),
                            SpeciesConfig("electron", -1.0, 5.4858e-4, density, tuple(t / 1e3 for t in te))], shapes)
        used = tuple(self.resolution[key] for key in ("n_theta", "n_zeta", "n_xi", "n_x"))
        if any(have < want for have, want in zip(used, grid.sizes)):
            wanted = f" (about {grid.pitch_wanted:.0f} pitch modes)" if grid.beyond_ladder else ""
            warnings.warn(
                f"KineticBootstrapCurrent solves on {used} (n_theta, n_zeta, n_xi, n_x), below the {grid.sizes} the "
                f"automatic-resolution rule asks for on these surfaces{wanted}. Refine `resolution` one direction at a time, "
                "n_theta first, then n_xi, and compare.", UserWarning, stacklevel=3)
            self._grid_warned = True  # only now: an unreadable file or a warning raised as an error leaves it to do

    @staticmethod
    def _wout_path(eq: Any, work: Path) -> Path:
        """A wout on disk for ``eq``, written only when it is not already a file."""
        if isinstance(eq, (str, Path)):
            return Path(eq).expanduser()
        from vmex import write_wout  # noqa: PLC0415

        return Path(write_wout(work / "wout_objective.nc", getattr(eq, "wout", eq)))

    def _one_surface(self, equilibrium: Path, s: float, work: Path) -> float:
        import warnings  # noqa: PLC0415

        from dkx.api import batched_er_scan  # noqa: PLC0415
        from dkx.run import run_profile  # noqa: PLC0415

        deck = work / f"in_{s:.6f}.namelist"
        a_hat, width = _minor_radius(equilibrium), 0.0
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if self.ambipolar:
                    er = np.asarray(self.er_values, dtype=float)
                    deck.write_text(self.namelist(equilibrium, s, er=0.0, a_hat=a_hat))
                    scan = batched_er_scan(deck, er, retain_full_state=True)
                    accepted = np.asarray(scan.algebraic_converged)
                    current = np.asarray(scan.radial_current, dtype=float).ravel()
                    j_par = np.asarray(scan.moments["FSABjHat"], dtype=float).ravel()
                    if (
                        accepted.dtype != np.dtype(bool)
                        or accepted.shape != er.shape
                        or current.shape != er.shape
                        or j_par.shape != er.shape
                        or not np.all(accepted)
                        or not np.all(np.isfinite(current))
                        or not np.all(np.isfinite(j_par))
                    ):
                        return float("nan")
                    root = self._ion_root(er, current)
                    if root is None:
                        return float("nan")
                    value, width = self._refined_root_current(deck, er, current, j_par, root)
                else:
                    deck.write_text(
                        self.namelist(equilibrium, s, er=self.er_kV_per_m, a_hat=a_hat))
                    # emit=None: run_profile prints a per-run banner by default,
                    # and an optimization makes hundreds of these calls.
                    run = run_profile(deck, emit=None)
                    value = float(np.asarray(run.moments["FSABjHat"]).reshape(()))
        except Exception as exc:  # pragma: no cover - equilibrium-dependent
            if self.verbose:
                print(f"  {self.name}: s={s:.3f} unavailable ({type(exc).__name__}: {exc})")
            return float("nan")
        if width:
            warnings.warn(f"{self.name}: ambipolar E_r at s={s:.3f} not converged after the refinement solves; "
                          f"J_r changes sign within {width:.2g} kV/m", UserWarning, stacklevel=2)
        return value * PARALLEL_CURRENT

    @staticmethod
    def _refined_root_current(deck: Path, er: np.ndarray, current: np.ndarray,
                              j_par: np.ndarray, root: float) -> tuple[float, float]:
        """``FSABjHat`` solved at the Brent-refined root, and the width in kV/m of an unconverged root, else 0.

        The bracket root is refined by :func:`dkx.representative._refine_root`
        (the radial scan's refinement, same budget and tolerances).  The
        current is read from the solve at the returned field; when no refining
        solve was needed or admitted, it is interpolated.
        """
        from dkx.api import batched_er_scan  # noqa: PLC0415
        from dkx.representative import _refine_root  # noqa: PLC0415

        def one(x: float) -> tuple[float, Any]:
            scan = batched_er_scan(deck, np.array([x]), retain_full_state=True)
            ok = np.asarray(scan.algebraic_converged)
            fx = float(np.asarray(scan.radial_current, dtype=float).ravel()[0])
            jx = float(np.asarray(scan.moments["FSABjHat"], dtype=float).ravel()[0])
            admitted = ok.dtype == np.dtype(bool) and bool(np.all(ok)) and np.isfinite(jx)
            return (fx if admitted else float("nan")), jx

        refined, evals, width = _refine_root(one, er, current, root)
        for x, fx, jx in evals:
            if x == refined and np.isfinite(fx):
                return float(jx), width
        order = np.argsort(er)
        return float(np.interp(refined, er[order], j_par[order])), width

    @staticmethod
    def _ion_root(er: np.ndarray, radial_current: np.ndarray) -> float | None:
        """Provisional most-negative bracketed ``J_r(E_r)`` zero by interpolation."""
        order = np.argsort(er)
        x, y = er[order], radial_current[order]
        for i in range(x.size - 1):
            if y[i] == 0.0:
                return float(x[i])
            if y[i] * y[i + 1] < 0.0:
                return float(x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
        return None



#: Kinetic grid of :class:`KineticBootstrapMismatch`.  ``Nxi = 48``: on the VMEX
#: QA beta = 2.5% deck (published profiles, 13 x 19 angles, PAS) ``<j.B>`` is
#: within 1.1% of ``Nxi = 96-128`` at ``|E_r| >= 5`` kV/m and 3% at
#: ``|E_r| <= 1`` kV/m, where ``Nxi = 16`` was 16-44% low (plan.md 16.7).  With
#: spectral angles ``<j.B>`` is within 12% of 19 x 19 x 64 x 4 on a QA, a QH and a QI field
#: (docs/physics/reduced_models.md).
DEFAULT_TRACED_RESOLUTION: dict[str, int] = {"Ntheta": 11, "Nzeta": 11, "Nxi": 48, "NL": 4, "Nx": 4}
#: Grid of the ambipolar row (spectral angles).  At a prescribed ``E_r`` of -5 and -1 kV/m
#: (beta = 1.5%), ``<j.B>`` with ``Nx = 5`` on quasi-axisymmetric, quasi-helical and tokamak
#: fields is within 2.3% of finer grids at s = 0.6, 8% at s = 0.3 and 16% at s = 0.19; the
#: default ``Nx = 7`` brings all three within 4%.  For fields with a small bootstrap current,
#: such as quasi-isodynamic ones, pass a finer ``resolution`` until
#: :meth:`KineticBootstrapMismatch.check_grid` no longer warns.
DEFAULT_AMBIPOLAR_RESOLUTION: dict[str, int] = {"Ntheta": 9, "Nzeta": 9, "Nxi": 32, "NL": 4, "Nx": 7}

def batched_with_reverse_jvp(function: Any, stacked: Any) -> Any:
    """``jit(vmap(function))(stacked, a, b)`` over axis 0 of ``stacked`` and ``a``, ``b`` shared.

    ``function`` returns one scalar per row, so its exact Jacobian is one
    reverse pass per row.  The forward derivative applies that Jacobian to
    the tangent instead of pushing the tangent through ``function``: a caller
    that batches many tangents (VMEX's block Jacobian, one per boundary dof)
    then pays one adjoint solve per row, not one tangent solve per dof, and
    compiles the reverse pass once instead of a batched forward one.
    """
    return jax.jit(partial(_reverse_jvp_rows(function), stacked))


def _reverse_jvp_rows(function: Any) -> Any:
    """``rows(stacked, a, b)`` of :func:`batched_with_reverse_jvp`; a tangent on ``stacked`` is ignored."""
    batched = jax.vmap(function, (0, 0, None))
    gradients = jax.vmap(jax.value_and_grad(function, (1, 2)), (0, 0, None))

    @jax.custom_jvp
    def rows(stacked: Any, a: Any, b: Any) -> Any:
        return batched(stacked, a, b)

    @rows.defjvp
    def _(primals: tuple, tangents: tuple) -> tuple:
        value, derivative = gradients(*primals)
        dot = lambda d, t: jnp.sum((d * t).reshape(value.size, -1), axis=1)  # noqa: E731
        return value, sum(jax.tree_util.tree_leaves(jax.tree_util.tree_map(dot, derivative, tangents[1:])))

    return rows


# The compiled programs of the kinetic rows.  They belong to the module, not to an object:
# templates, spectra and fields are arguments, so every object and surface of the same sizes
# and options shares one program, and no program keeps an object alive.


class _RowOptions(NamedTuple):
    """What the row programs hold fixed; a change compiles again."""

    nfp: int
    signgs: int
    xm: tuple[int, ...]
    xn: tuple[int, ...]
    boozer: Any  # BoozerConfig
    tol: float
    environment: tuple[str | None, ...]  # settings the solver reads while it is compiled


@lru_cache(maxsize=8)
def _boozer_plan(nfp: int, xm: tuple[int, ...], xn: tuple[int, ...], config: Any) -> Any:
    from booz_xform_jax.jax_api import prepare_booz_xform_plan  # noqa: PLC0415

    m, n = np.asarray(xm), np.asarray(xn)
    with jax.ensure_compile_time_eval():  # host constants, even under an outer jit
        return prepare_booz_xform_plan(nfp=nfp, asym=False, xm=m, xn=n, xm_nyq=m, xn_nyq=n, config=config)


_TABLE_MODES: dict[Any, tuple[tuple[int, ...], tuple[int, ...]]] = {}


def _table_modes(state: Any, rt: Any) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Mode numbers of VMEX's field tables, which depend on the resolution only."""
    if rt.resolution not in _TABLE_MODES:
        from vmex.core.boozer_tables import boozer_input_tables  # noqa: PLC0415

        def note(st: Any, runtime: Any) -> None:
            tables = boozer_input_tables(st, runtime, 1)
            _TABLE_MODES[rt.resolution] = tuple(tuple(np.asarray(tables[k]).tolist()) for k in ("xm", "xn"))

        jax.eval_shape(note, state, rt)
    return _TABLE_MODES[rt.resolution]


@jax.jit
def _row_tables(state: Any, rt: Any, rows: Any) -> tuple[dict, Any]:
    """Field spectra of the half-mesh ``rows`` and ``|psi_a|``."""
    from vmex.core.boozer_tables import boozer_input_tables  # noqa: PLC0415

    # |psi_a| = |phi_edge|/(2 pi) in Wb/rad, as VMEX's bootstrap lane forms it.
    s_full = jnp.asarray(rt.setup.s_full)
    psi_a = jnp.abs((s_full[1] - s_full[0]) * jnp.sum(jnp.asarray(rt.setup.phipf)[1:]))
    tables = [boozer_input_tables(state, rt, row) for row in rows]
    names = ("rmnc", "zmns", "lmns", "bmnc", "bsubumnc", "bsubvmnc", "iota")
    return {k: jnp.stack([jnp.asarray(t[k]) for t in tables]) for k in names}, psi_a


@jax.jit
def _vmec_current(state: Any, rt: Any, s_rows: Any) -> Any:
    """The equilibrium's own ``<j.B>`` on the rows."""
    from vmex.core.bootstrap import vmec_j_dot_B  # noqa: PLC0415

    return vmec_j_dot_B(state, rt, surfaces=s_rows)


def _row_operator(options: _RowOptions, template: Any, spectrum: dict, psi: Any) -> Any:
    from booz_xform_jax.jax_api import booz_xform_jax_impl  # noqa: PLC0415

    from dkx.workflows.geometry_adapters import (  # noqa: PLC0415
        PSI_A_HAT_LEAVES,
        _on_boozer_surface,
    )

    plan = _boozer_plan(options.nfp, options.xm, options.xn, options.boozer)
    xm, xn = jnp.asarray(options.xm), jnp.asarray(options.xn)
    booz = booz_xform_jax_impl(
        **{k: v[None] for k, v in spectrum.items()},
        xm=xm, xn=xn, xm_nyq=xm, xn_nyq=xn, constants=plan.constants, grids=plan.grids, plan=plan,
    )  # fmt: skip
    g, i, iota = booz["bvco_b"][0], booz["buco_b"][0], booz["iota_b"][0]
    # The template holds d/ds gradients (psiAHat = 1); dividing by
    # |psi_a| and converting the handedness gives the signed psiAHat
    # of boozer_route_psi_a_hat, traced.
    # _setup checked the template's field periods; here it is traced.
    return _on_boozer_surface(
        replace(template, **{leaf: getattr(template, leaf) / psi for leaf in PSI_A_HAT_LEAVES}),
        bmnc_b=booz["bmnc_b"][0], ixm_b=np.asarray(plan.grids.xm_b),
        ixn_b=np.asarray(plan.grids.xn_b), nfp=options.nfp, iota=iota, g_hat=g, i_hat=i,
        signgs=options.signgs)  # fmt: skip


def _evaluate(tol: float, op: Any) -> tuple[Any, Any]:
    """Radial current and ``<j.B>`` of one solve."""
    from dkx.run import profile_moments_from_operator  # noqa: PLC0415
    from dkx.solve import solve  # noqa: PLC0415

    # tier1_keep_lowest = Nxi keeps every Legendre block, so the
    # solution satisfies the original equation, not a truncation.
    solved = solve(op, op.rhs(), method="auto", tol=tol,
                   differentiable=True, tier1_keep_lowest=op.n_xi, emit=None)  # fmt: skip
    moments = profile_moments_from_operator(op, solved.x.reshape(-1))
    radial = jnp.dot(jnp.asarray(op.z_s), moments["particleFlux_vm_psiHat"])
    return radial, moments["FSABjHat"].reshape(()) * PARALLEL_CURRENT


def _row_current(options: _RowOptions, inputs: tuple, spectrum: dict, psi: Any) -> Any:
    from dkx.er import operator_at_er  # noqa: PLC0415

    template, friction = inputs
    spectrum = dict(spectrum)
    root = spectrum.pop("root", None)
    operator = _row_operator(options, template, spectrum, psi)
    if friction is not None:
        from dkx.momentum_correction import momentum_corrected_solve  # noqa: PLC0415

        # One split: <j.B> moves by under 0.4% with more passes (E* <= 0.27).
        corrected = momentum_corrected_solve(operator, friction=friction, n_sonine=3,
                                             tol=options.tol, iterations=0)  # fmt: skip
        return corrected.fsab_j * PARALLEL_CURRENT
    if root is None:
        return _evaluate(options.tol, operator)[1]
    # Implicit-function theorem at the root E*, with the slopes of the
    # last Newton step: d<j.B>/dp = j_p - j_E J_p / J_E, one adjoint solve.
    e, d_r, d_b = root
    j_r, j_b = _evaluate(options.tol, operator_at_er(
        operator, e, dphi_per_er=jax.lax.stop_gradient(operator.dphi_hat_dpsi_hat_kinetic)))
    return j_b - d_b * j_r / d_r


@partial(jax.jit, static_argnums=0)
def _row_currents(options: _RowOptions, stacked: tuple, spectra: dict, psi: Any) -> Any:
    """``<j.B>`` per row.  The surfaces share their shapes, so they are one batch axis of one
    compiled program rather than an unrolled loop."""
    return _reverse_jvp_rows(partial(_row_current, options))(stacked, spectra, psi)


@partial(jax.jit, static_argnums=(0, 1))
def _row_roots(options: _RowOptions, search: tuple, stacked: tuple, spectra: dict, psi: Any, er0: Any) -> tuple:
    """Ambipolar roots per row.  A program of its own, run from the host: the one VMEX
    differentiates then holds no iteration, only one solve per surface."""

    def one(inputs: tuple, spectrum: dict, e0: Any) -> tuple:
        operator = _row_operator(options, inputs[0], spectrum, psi)
        return _newton(search, partial(_evaluate, options.tol), operator, e0)

    return jax.vmap(one)(stacked, spectra, er0)


def _newton(search: tuple, evaluate: Any, operator: Any, er0: Any) -> tuple:
    r"""Ambipolar ``E_r`` of one surface by damped Newton: ``(E_r, dJ_r/dE, d<j.B>/dE, converged)``.

    ``evaluate(op)`` returns the radial current :math:`J_r` and
    :math:`\langle j\cdot B\rangle` from one solve.  The electric field
    enters linearly (:func:`dkx.er.operator_at_er`), so each iteration is one
    forward-mode solve.  A step that raises :math:`|J_r|` is halved toward
    the last good point, which keeps the iteration on the root it started
    from (the previous one) instead of jumping to another branch.  The slopes
    are those of the last step, less than ``er_tol`` from the returned point.
    """
    from dkx.er import operator_at_er  # noqa: PLC0415

    er_tol, er_max_step, er_iterations = search
    dphi_per_er = operator.dphi_hat_dpsi_hat_kinetic  # built at the reference E_r = 1 kV/m

    def step(carry: tuple) -> tuple:
        e, e_good, j_good, i, _, _, _ = carry
        (j_r, _), (d_r, d_b) = jax.jvp(
            lambda x: evaluate(operator_at_er(operator, x, dphi_per_er=dphi_per_er)),
            (e,), (jnp.ones_like(e),))
        newton = jnp.where(jnp.isfinite(j_r / d_r), -j_r / d_r, 0.0)
        gap = jnp.where(jnp.isfinite(j_r / d_r), jnp.abs(newton), jnp.inf)  # distance to the root
        worse = (i > 0) & (jnp.abs(j_r) > jnp.abs(j_good))
        e_new = jnp.where(worse, 0.5 * (e + e_good),
                          e + jnp.clip(newton, -er_max_step, er_max_step))
        e_good, j_good = jnp.where(worse, e_good, e), jnp.where(worse, j_good, j_r)
        return e_new, e_good, j_good, i + 1, gap, d_r, d_b

    zero = jnp.zeros_like(er0)
    e, _, _, _, gap, d_r, d_b = jax.lax.while_loop(
        lambda c: (c[4] > er_tol) & (c[3] < er_iterations), step,
        (er0, er0, zero, 0, jnp.full_like(er0, jnp.inf), zero, zero))
    return e, d_r, d_b, gap <= er_tol


class KineticBootstrapMismatch:
    r"""DKX ``<j.B>`` as a traceable VMEX objective term, the kinetic ``RedlBootstrapMismatch``.

    The interface is that of ``vmex.core.bootstrap.RedlBootstrapMismatch``:
    ``residuals_state(state, runtime)`` returns the residual vector and
    ``total(state, runtime)`` its sum of squares, so an instance goes into a
    ``vmex.optimize`` objective tuple as ``(term, 0.0, weight)`` and VMEX's
    implicit Jacobian differentiates it.  On each surface the chain is traced
    end to end: VMEX state -> ``boozer_input_tables`` -> ``booz_xform_jax``
    -> :func:`~dkx.workflows.geometry_adapters.kinetic_operator_on_boozer_surface`
    -> exact structured drift-kinetic solve -> ``FSABjHat``.

    Residuals, with :math:`J_v` the equilibrium's own ``<j.B>``
    (``vmex.core.bootstrap.vmec_j_dot_B``) and :math:`J_k` the kinetic one:

    - ``mismatch=True`` (default): Redl's self-normalized form
      :math:`R_i = (J_{v,i} - J_{k,i}) / \sqrt{\sum_j (J_{v,j} + J_{k,j})^2}`,
      so ``total`` is bounded by 1 and weights compare with Redl's ``f_boot``;
    - ``mismatch=False``: :math:`R_i = J_{k,i} / 10^6`, the kinetic current in
      MA T/m\ :sup:`2`, for a tuple that targets ``<j.B>`` itself (``0.0`` for
      a current-free design).

    ``profiles`` carries ``ne_coeffs`` [m^-3], ``Te_coeffs`` and ``Ti_coeffs``
    [eV], polynomials in ``s`` lowest order first; ``KineticProfiles`` of VMEX
    is exactly that, so one object feeds this term and Redl's.  Ions are
    hydrogen with ``n_i = n_e``.

    Each requested surface is moved to the nearest half-mesh row of the
    equilibrium, where VMEX's field tables live; :meth:`current_profiles`
    reports the row values.  The per-row operator templates and the Boozer
    plan are built on the host the first time a radial grid and mode set are
    seen and cached, so a traced call is pure arithmetic.  The compiled programs
    belong to the module and take the surface data as arguments: an object with
    the same sizes and options runs them without compiling again.  All
    surfaces go through one program, whose forward derivative applies the reverse-mode
    Jacobian (one adjoint solve per surface) to every tangent.

    **Collision operator.**  The default, pitch-angle scattering
    (``collision_operator=1``), is solved by the exact structured route, so a
    residual and its derivative are cheap.  It has no momentum-restoring
    term, and ``<j.B>`` is a parallel-momentum moment: it overestimates Redl
    by 1.35-1.47x on the precise-QA ``beta = 2.5 %`` equilibrium at the host
    term's resolution (``DEFAULT_COLLISION_OPERATOR``) and by 1.5-1.6x on the
    optimized QA equilibrium at the coarse ``11 x 11 x 16 x 5`` traced grid of
    ``examples/advanced`` -- the same bias on a different equilibrium and grid.
    ``collision_model="pas+momentum_correction"`` keeps the structured PAS route
    and restores momentum by the Sugama-Nishimura moment method
    (:mod:`dkx.momentum_correction`, three Sonine flow moments per species, two
    more PAS right-hand sides per species and moment, one more solve);
    ``collision_operator=0`` (Fokker-Planck) conserves momentum exactly and
    costs a Krylov solve.  The momentum-corrected route runs at the fixed
    ``er_kV_per_m`` and refuses ``ambipolar=True``.

    **Handedness.**  The Boozer route converts VMEC's handedness through
    ``psiAHat = |psi_a| signgs sign(G + iota I)``
    (:func:`~dkx.workflows.geometry_adapters.boozer_route_psi_a_hat`),
    evaluated traced from the runtime's flux and the surface's Boozer
    ``G``, ``I`` and ``iota``.

    ``spectral_angles=False`` replaces the Fourier derivatives in both angles by fourth-order
    finite differences.

    ``er_kV_per_m`` is a prescribed radial electric field; ``minor_radius``
    [m] defines the radius it is a derivative with respect to and matters only
    when ``er_kV_per_m != 0``.  ``er_kV_per_m`` may be a callable of ``s``.

    **Ambipolar.**  ``ambipolar=True`` replaces the prescribed field by the root
    of the radial current on every surface (``er_initial`` first guess,
    ``er_tol``, ``er_max_step`` and ``er_iterations`` Newton controls).  A root counts as converged
    by the size of the last Newton step: a step below ``er_tol`` does not prove a root, so compare
    the field from a second start (``er_initial``) or on a finer grid.  The search moves at most
    ``er_iterations * er_max_step`` (32 kV/m by default) from its start; a search for a root
    farther away fails.
    The roots are found by a separate compiled program run
    from the host, warm-started at the previous roots, so a call is not
    reproducible bit for bit across histories when several roots exist;
    :meth:`electric_field` returns them.  A search that does not converge on every surface
    raises; ``unconverged`` then counts the failed surfaces, :meth:`electric_field` raises
    too, and the warm start keeps each surface's last converged root.
    The default grid is ``DEFAULT_AMBIPOLAR_RESOLUTION``.  Called as
    ``residuals_state(state, rt)`` on a traced ``state`` the roots are found inside the traced
    program from ``er_initial`` (no warm start); that search cannot write back to the object,
    so ``current_profiles(..., with_roots=True)`` returns its roots and convergence flags, and
    :meth:`electric_field` and ``unconverged`` raise until the next host search.  That search
    cannot raise either: the rows of a surface where it fails are not finite.  In reverse mode the
    gradient of the converged rows is then NaN as well, and with ``mismatch=True`` every row is NaN,
    since the rows share a norm.  On a concrete
    ``state`` the host search of :meth:`roots` runs first;
    :meth:`roots` / ``roots=`` or :meth:`cached_residuals` keep the warm start.
    """

    name = "j_boot_dkx"

    def __init__(
        self,
        profiles: Any,
        surfaces: Sequence[float] = (0.25, 0.5, 0.75),
        *,
        mismatch: bool = True,
        resolution: dict[str, int] | None = None,
        collision_operator: int = 1,
        collision_model: str | None = None,
        er_kV_per_m: Any = 0.0,
        ambipolar: bool = False,
        er_initial: float = -2.0,
        er_tol: float = 0.05,
        er_max_step: float = 2.0,
        er_iterations: int = 16,
        spectral_angles: bool = True,
        minor_radius: float = 1.0,
        mboz: int = 10,
        nboz: int = 10,
        tol: float = 1.0e-10,
    ) -> None:
        self.profiles = profiles
        self.surfaces = np.atleast_1d(np.asarray(surfaces, dtype=float))
        if np.any((self.surfaces <= 0.0) | (self.surfaces >= 1.0)):
            raise ValueError("surfaces must lie strictly inside (0, 1)")
        self.mismatch = bool(mismatch)
        self.resolution = dict((DEFAULT_AMBIPOLAR_RESOLUTION if ambipolar else DEFAULT_TRACED_RESOLUTION)
                               if resolution is None else resolution)
        if collision_model not in (None, "pas", "fokker_planck", "pas+momentum_correction"):
            raise ValueError(f"unknown collision_model {collision_model!r}")
        self.momentum_correction = collision_model == "pas+momentum_correction"
        if self.momentum_correction and ambipolar:
            raise ValueError(
                "collision_model='pas+momentum_correction' runs at er_kV_per_m; it cannot use ambipolar=True"
            )
        self.collision_operator = (int(collision_operator) if collision_model is None
                                   else int(collision_model != "fokker_planck"))  # fmt: skip
        self.er_kV_per_m = er_kV_per_m
        self.ambipolar = bool(ambipolar)
        self.er_tol, self.er_max_step, self.er_iterations = float(er_tol), float(er_max_step), int(er_iterations)
        self.spectral_angles = bool(spectral_angles)
        self.er_initial = float(er_initial)
        self._er = np.full(self.surfaces.size, self.er_initial)  # warm start of the root, per row
        self._converged = np.ones(self.surfaces.size, bool)  # per row, last host root search
        self._failures = 0  # host root searches that failed
        self._traced_search = False  # a root search ran inside a trace after the last host search
        self.minor_radius = float(minor_radius)
        self.mboz, self.nboz = int(mboz), int(nboz)
        self.tol = float(tol)
        self._templates: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, list[Any]]] = {}
        self._friction: dict[tuple[int, int], list[Any]] = {}
        self._stacked: dict[tuple[int, int], tuple] = {}

    def _er_at(self, s: float) -> float:
        """Prescribed ``E_r`` [kV/m] on the row at ``s``: a number or a callable of ``s``."""
        if self.ambipolar:
            return 1.0  # reference field: switches the E_r terms on; the root replaces it
        er = self.er_kV_per_m
        return float(er(s) if callable(er) else er)

    # -- host-side set-up, cached ---------------------------------------------

    def rows(self, ns: int) -> tuple[np.ndarray, np.ndarray]:
        """Half-mesh rows nearest to ``surfaces`` on an ``ns``-point grid, and their ``s``."""
        rows = np.clip(np.rint(self.surfaces * (ns - 1) + 0.5).astype(int), 1, ns - 1)
        rows = np.unique(rows)
        return rows, (rows - 0.5) / (ns - 1)

    def _template(self, s: float, collision_operator: int | None = None, nfp: int = 10) -> Any:
        """Operator at ``psiAHat = 1``: its gradient leaves hold ``d/ds`` values.

        ``nfp`` sets the field periods of the placeholder geometry (``geometryScheme = 1`` reads
        them from ``helicity_n``, default 10). The toroidal grid and ``ddzeta`` come from it and are
        not replaced by the Boozer surface, so it must be the equilibrium's own.
        """
        from dkx.drift_kinetic import kinetic_operator_from_namelist  # noqa: PLC0415
        from dkx.inputs import SfincsInput  # noqa: PLC0415
        from dkx.namelist import parse_sfincs_input_text  # noqa: PLC0415

        ne, dne = _polynomial(self.profiles.ne_coeffs, s)
        te, dte = _polynomial(self.profiles.Te_coeffs, s)
        ti, dti = _polynomial(self.profiles.Ti_coeffs, s)
        to_r_hat = 2.0 * float(np.sqrt(s)) / self.minor_radius  # d/drHat = (2 sqrt(s)/a) d/ds
        deck = SfincsInput.from_params(
            geometryScheme=1, psiAHat=1.0, aHat=self.minor_radius,  # geometry replaced per call
            inputRadialCoordinate=1, inputRadialCoordinateForGradients=4, psiN_wish=float(s),
            Zs=[1.0, -1.0], mHats=[1.0, 5.446170214e-4], nHats=[ne / 1e20] * 2,
            THats=[ti / 1e3, te / 1e3], dNHatdrHats=[dne / 1e20 * to_r_hat] * 2,
            dTHatdrHats=[dti / 1e3 * to_r_hat, dte / 1e3 * to_r_hat],
            collisionOperator=(self.collision_operator if collision_operator is None
                               else collision_operator), Delta=4.5694e-3, alpha=1.0,
            nu_n=8.330e-3, Er=self._er_at(s), helicity_n=int(nfp), epsilon_h=0.0,
            **({"thetaDerivativeScheme": 0, "zetaDerivativeScheme": 0} if self.spectral_angles else {}),
            **self.resolution,
        )  # fmt: skip
        return kinetic_operator_from_namelist(parse_sfincs_input_text(deck.to_namelist()))

    def _setup(self, ns: int, nfp: int) -> tuple[np.ndarray, np.ndarray, list[Any]]:
        """Host-side rows and operators for an ``ns``-point grid of an ``nfp``-period equilibrium."""
        if (ns, nfp) not in self._templates:
            from dkx.workflows.geometry_adapters import _require_field_periods  # noqa: PLC0415

            rows, s_rows = self.rows(ns)
            with jax.ensure_compile_time_eval():  # host constants, even when first seen under a trace
                templates = [self._template(float(s), nfp=nfp) for s in s_rows]
                for template in templates:
                    _require_field_periods(template, nfp)
                if self.momentum_correction:
                    from dkx.momentum_correction import friction_drives  # noqa: PLC0415

                    # Collisions are local: the friction needs species and speed
                    # grid only, so it is computed once per row on the template.
                    self._friction[ns, nfp] = [friction_drives(t, self._template(float(s), 0, nfp), 3)
                                          for t, s in zip(templates, s_rows)]  # fmt: skip
            self._templates[ns, nfp] = (rows, s_rows, templates)
        return self._templates[ns, nfp]

    # -- traced evaluation ----------------------------------------------------

    def _kinetic(self, state: Any, rt: Any, roots: Any = None) -> tuple[np.ndarray, Any, Any]:
        """``(s_rows, <j.B>_kinetic [A T/m^2], (E_r, converged))``, traced in ``state``.

        ``roots`` is the output of :meth:`roots`; without it an ambipolar row finds
        its roots from ``er_initial`` inside the traced program.  The last item is
        ``None`` without ``ambipolar``; supplied roots count as converged where finite.
        """
        s_full, found = np.asarray(rt.setup.s_full), None
        traced = any(isinstance(v, jax.core.Tracer) for v in jax.tree_util.tree_leaves(state))
        if self.ambipolar and roots is None and not traced:
            roots = self.roots(state, rt)  # the host search records E_r and `unconverged`
            found = (roots[0], self._converged.copy())
        s_rows = self._setup(int(s_full.size), int(rt.resolution.nfp))[1]
        options, stacked, spectra, psi_a = self._stage(state, rt)
        traced_ok = None
        if self.ambipolar:
            if roots is None:
                self._traced_search = True  # it cannot write back: electric_field() refuses
                sg = jax.lax.stop_gradient
                *roots, ok = _row_roots(options, self._search(), stacked, sg(spectra), sg(psi_a),
                                        jnp.full(s_rows.size, self.er_initial))
                traced_ok = ok & jnp.isfinite(roots[0]) & jnp.isfinite(roots[1]) & jnp.isfinite(roots[2])
                found = (roots[0], traced_ok)
            spectra = dict(spectra, root=tuple(jax.lax.stop_gradient(jnp.asarray(r)) for r in roots))
        kinetic = _row_currents(options, stacked, spectra, psi_a)
        if traced_ok is not None:  # a search inside the program cannot raise: no value from a failed one
            kinetic = kinetic * jnp.where(traced_ok, 1.0, jnp.nan)
        if self.ambipolar and found is None:
            found = (roots[0], jnp.isfinite(jnp.asarray(roots[0])) & jnp.isfinite(jnp.asarray(roots[1])) & jnp.isfinite(jnp.asarray(roots[2])))
        return s_rows, kinetic, found

    def _search(self) -> tuple[float, float, int]:
        return self.er_tol, self.er_max_step, self.er_iterations

    def _stage(self, state: Any, rt: Any) -> tuple[_RowOptions, tuple, dict, Any]:
        """``(options, stacked templates, field spectra, psi_a)``: the arguments of the row programs."""
        from booz_xform_jax.jax_api import BoozerConfig  # noqa: PLC0415

        from dkx.solve_common import _KRYLOV_BUDGET_ENV  # noqa: PLC0415
        from dkx.structured_direct import _TIER1_BUDGET_ENV  # noqa: PLC0415

        ns, nfp = int(np.asarray(rt.setup.s_full).size), int(rt.resolution.nfp)
        rows, _, templates = self._setup(ns, nfp)
        if (ns, nfp) not in self._stacked:
            frictions = self._friction.get((ns, nfp), [None] * len(rows))
            with jax.ensure_compile_time_eval():  # constants, even under an outer trace
                self._stacked[ns, nfp] = jax.tree_util.tree_map(
                    lambda *v: jnp.stack(v), *zip(templates, frictions))
        options = _RowOptions(
            nfp, int(np.sign(rt.setup.signgs)), *_table_modes(state, rt),
            BoozerConfig.from_env(mboz=self.mboz, nboz=self.nboz), self.tol,
            tuple(os.environ.get(name) for name in (_TIER1_BUDGET_ENV, _KRYLOV_BUDGET_ENV)))
        return options, self._stacked[ns, nfp], *_row_tables(state, rt, rows)

    def roots(self, state: Any, rt: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ambipolar roots of ``state`` on the host: ``(E_r, dJ_r/dE, d<j.B>/dE)`` per kinetic row.

        Run it before the traced program and pass the result as ``roots`` to
        :meth:`residuals_state` (or :meth:`current_profiles`, :meth:`total`): that program
        then runs no root search, and keeps the warm start.  Raises unless the search converges
        on every surface.
        """
        if not self.ambipolar:
            raise ValueError("roots() needs ambipolar=True")
        options, stacked, spectra, psi = self._stage(state, rt)
        return self._find_roots(partial(_row_roots, options, self._search()), stacked, spectra, psi, rt)

    def cached_residuals(self, rt: Any) -> Any:
        """``f(state)``: the residual vector, with the roots found on the host (warm-started) before the row programs.

        The programs take the roots as an argument, so JAX's persistent cache keeps them across
        processes; ``jax.jvp``, ``jax.jacfwd`` and ``jax.linearize`` of ``f`` run the same programs
        at the roots of the primal state.  ``f`` needs a concrete ``state``; inside a larger
        ``jit`` use :meth:`residuals_state` with ``roots`` as a traced argument.
        """
        find = (lambda st: self.roots(st, rt)) if self.ambipolar else (lambda st: None)

        @jax.custom_jvp
        def residuals(state: Any) -> Any:
            return self.residuals_state(state, rt, find(state))

        @residuals.defjvp
        def _(primals: tuple, tangents: tuple) -> tuple:
            roots = find(primals[0])
            return jax.jvp(lambda st: self.residuals_state(st, rt, roots), primals, tangents)

        return residuals

    def _find_roots(self, roots: Any, stacked: Any, spectra: dict, psi: Any, rt: Any) -> tuple:
        """Host side of the root finder: warm start in, ``(E_r, dJ_r/dE, d<j.B>/dE)`` out."""
        n = np.asarray(spectra["iota"]).shape[0]
        if self._er.size != n:
            self._er = np.full(n, self.er_initial)
        start = self._er.copy()
        e, d_r, d_b, converged = (np.asarray(v) for v in roots(stacked, spectra, psi, start.copy()))
        self._converged = converged & np.isfinite(e) & np.isfinite(d_r) & np.isfinite(d_b)
        self._er = np.where(self._converged, e, self._er)
        self._traced_search = False
        if not self._converged.all():
            failed = ~self._converged
            s = self.rows(len(rt.setup.s_full))[1]
            self._failures += 1  # in the text, so the default warning filter shows every failed search
            message = (f"no converged ambipolar root at s = {np.round(s[failed], 3)} "
                       f"(Newton started at E_r = {np.round(start[failed], 3)} kV/m): change er_initial, "
                       f"er_max_step or er_iterations (failed search {self._failures} of this term)")
            try:  # warn first: a caller may catch what is raised
                warnings.warn(message, RuntimeWarning, stacklevel=3)
            finally:  # under -W error the warning raises too, and must not replace this
                raise RuntimeError(message)
        return e, d_r, d_b

    def electric_field(self) -> np.ndarray:
        """Ambipolar ``E_r`` [kV/m] on the kinetic rows found by the last host root search.

        The host search is :meth:`roots`, also run by an eager (unjitted) call.  A search inside
        a traced program cannot write back here, so after one this raises until the next host
        search: ``current_profiles(..., with_roots=True)`` returns the roots of that call.  It also
        raises after a failed search, which used no converged ``E_r``.
        """
        if self.unconverged:
            raise RuntimeError(f"the last ambipolar root search failed on {self.unconverged} surfaces: no E_r")
        return self._er.copy()

    @property
    def unconverged(self) -> int:
        """Rows whose last host root search did not converge; raises after a search inside a traced program."""
        if self._traced_search:
            raise RuntimeError(
                "the last ambipolar root search ran inside a traced program and is not recorded on the "
                "object: read E_r and the convergence flags from current_profiles(..., with_roots=True), "
                "or run roots(state, rt) on the host")
        return int(np.sum(~self._converged))

    def current_profiles(self, state: Any, rt: Any, roots: Any = None, *, with_roots: bool = False) -> tuple:
        """``(s, <j.B>_VMEX, <j.B>_DKX)`` in A T/m^2 on the kinetic rows.

        ``with_roots=True`` (``ambipolar=True`` only) appends the ``E_r`` [kV/m] this call used
        and a per-row ``converged`` flag: under ``jit`` the only report of the root search.
        Roots passed as ``roots`` count as converged where finite.  The traced-search flag that makes
        ``electric_field()`` refuse is set while this method is traced without ``roots``, so it reflects
        the trace-time choice and not the run-time values.
        """
        if with_roots and not self.ambipolar:
            raise ValueError("with_roots needs ambipolar=True")
        s_rows, kinetic, found = self._kinetic(state, rt, roots)
        return (s_rows, _vmec_current(state, rt, s_rows), kinetic) + (found if with_roots else ())

    def check_grid(self, state: Any, rt: Any, *, limit: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
        """Solve on this grid and two finer ones and warn where ``<j.B>`` changes by more than ``limit``.

        Both angles, ``mboz`` and ``nboz`` get 4 and then 8 more and ``Nxi`` at least 64.  The angle grid
        drops the ``|B|`` harmonics it cannot hold, so a finer grid alone leaves the Boozer truncation in
        place.  All three solves prescribe the same ``E_r``; with ``ambipolar=True`` it is the root on this grid, without the first-order root
        correction that :meth:`current_profiles` adds.  Returns ``s`` and ``<j.B>`` in A T/m^2, one row per
        grid, coarsest first; each change is relative to the finer value.  An unconverged root or a
        non-finite current raises.  Host only, for a final design: about 100 times the cost of one
        prescribed-``E_r`` solve on the default grid (CPU).  No warning does not mean converged: ``Nx``,
        ``NL`` and the ambipolar root are not checked, and all three grids can be too coarse.
        """
        if not 0.0 <= limit < np.inf:
            raise ValueError(f"limit must be finite and not negative, got {limit}")
        _, s, (grid, *_) = self._setup(len(rt.setup.s_full), int(rt.resolution.nfp))
        er, current = self.er_kV_per_m, []
        if self.ambipolar:
            root = self.roots(state, rt)[0]
            er = lambda x: float(np.interp(x, s, root))  # noqa: E731
        for more in (0, 4, 8):
            size = (grid.n_theta + more, grid.n_zeta + more, max(grid.n_xi, 64) if more else grid.n_xi)
            term = KineticBootstrapMismatch(
                self.profiles, self.surfaces, er_kV_per_m=er, spectral_angles=self.spectral_angles,
                resolution=dict(self.resolution, **dict(zip(("Ntheta", "Nzeta", "Nxi"), size))),
                collision_operator=self.collision_operator,
                collision_model="pas+momentum_correction" if self.momentum_correction else None,
                minor_radius=self.minor_radius, mboz=self.mboz + more, nboz=self.nboz + more, tol=self.tol)  # fmt: skip
            current.append(np.asarray(term._kinetic(state, rt)[1]))
            if not np.isfinite(current[-1]).all():
                raise RuntimeError(f"the kinetic solve on the {size} grid failed at s = "
                                   f"{np.round(s[~np.isfinite(current[-1])], 3)}: <j.B> is not finite")
        j = np.array(current)
        settled = np.abs(np.diff(j, axis=0)) <= limit * np.abs(j[1:])
        rows = "; ".join(f"s = {x:.3f}: " + ", ".join(f"{v / 1e6:.3g}" for v in column)
                         for x, column, ok in zip(s, j.T, settled.all(axis=0)) if not ok)
        if rows:
            warnings.warn(f"this grid does not resolve the bootstrap current: <j.B> [MA T/m^2] changes by more than "
                          f"{limit:.0%} on finer grids ({rows}); refine Ntheta, Nzeta, Nxi, mboz and nboz until it stops "
                          "changing", stacklevel=2)
        return s, j

    def residuals_state(self, state: Any, rt: Any, roots: Any = None) -> Any:
        """Traceable residual vector; ``sum(r**2) = total``.  ``roots``: see :meth:`roots`."""
        if not self.mismatch:
            return self._kinetic(state, rt, roots)[1] / DEFAULT_REFERENCE_CURRENT
        _, jv, jk = self.current_profiles(state, rt, roots)
        denominator = jnp.sum((jv + jk) ** 2)
        return (jv - jk) / jnp.sqrt(jnp.maximum(denominator, jnp.finfo(denominator.dtype).tiny))

    def total(self, state: Any, rt: Any, roots: Any = None) -> Any:
        """Scalar objective ``sum(residuals**2)``, for ``EquilibriumReporter``."""
        r = self.residuals_state(state, rt, roots)
        return jnp.sum(r * r)

    __call__ = residuals_state


def plot_kinetic_bootstrap_current(
    path: str | Path,
    equilibrium: Any,
    kinetic: KineticBootstrapCurrent,
    *,
    redl: Any = None,
    dpi: int = 150,
) -> Path:
    """Overlay the kinetic, equilibrium and (optionally) Redl ``<J.B>`` profiles.

    The counterpart of ``vmex.plot_bootstrap_current`` for this term, in the
    same units (MA T/m^2) so the two figures can be read side by side.  ``redl``
    is a ``vmex.core.bootstrap.RedlBootstrapMismatch``; passing it draws the
    analytic profile the kinetic one is meant to replace, which is the
    comparison a reader of a DKX-driven optimization will want first.
    """
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt  # noqa: PLC0415

    surfaces, kinetic_current = kinetic.current_profile(equilibrium)
    kinetic_current = np.asarray(kinetic_current, dtype=float) / 1.0e6
    figure, axis = plt.subplots(figsize=(6.2, 4.0))
    axis.plot(surfaces, kinetic_current, "o-", label="DKX kinetic")
    if redl is not None:
        s_redl, equilibrium_current, redl_current = redl.current_profiles(equilibrium)
        axis.plot(np.asarray(s_redl, dtype=float),
                  np.asarray(equilibrium_current, dtype=float) / 1.0e6,
                  "^:", label="VMEC equilibrium")  # fmt: skip
        axis.plot(np.asarray(s_redl, dtype=float),
                  np.asarray(redl_current, dtype=float) / 1.0e6,
                  "s--", label="Redl bootstrap")  # fmt: skip
    axis.axhline(0.0, color="0.35", linewidth=0.8)
    axis.set(xlabel=r"$s=\psi/\psi_{\rm edge}$",
             ylabel=r"$\langle\mathbf{J}\!\cdot\!\mathbf{B}\rangle$ [MA T m$^{-2}$]")  # fmt: skip
    finite = kinetic_current[np.isfinite(kinetic_current)]
    if finite.size:
        axis.text(0.03, 0.95,
                  f"kinetic RMS = {float(np.sqrt(np.mean(finite**2))):.3g} MA T m$^{{-2}}$",
                  transform=axis.transAxes, fontsize=9, va="top",
                  bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.85})  # fmt: skip
    axis.legend(frameon=True, loc="best")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    path = Path(path)
    figure.savefig(path, dpi=int(dpi))
    plt.close(figure)
    return path.resolve()


class AmbipolarBootstrapSummary(NamedTuple):
    """Per-surface ambipolar root, slope, and bootstrap current comparison."""

    s: np.ndarray
    er: np.ndarray
    root_slope: np.ndarray
    j_zero: np.ndarray
    j_ambipolar: np.ndarray
    j_redl: np.ndarray
    roots: tuple[np.ndarray, np.ndarray, np.ndarray]


def edge_weighted_stability_profile(
    ns: int,
    *,
    min_s: float = 0.2,
    weight: float = 1.0e-6,
    edge_factor: float = 10.0,
) -> np.ndarray:
    """Interior Mercier/Glasser weight profile: zero below ``min_s``, rising toward the edge."""
    s = np.linspace(0.0, 1.0, int(ns))[2:-1]
    return np.where(s >= min_s, weight * (1.0 + (edge_factor - 1.0) * s**4), 0.0)


def calibrate_lbd_equilibrium(
    inp: Any,
    target_beta: float,
    *,
    elementary_charge: float | None = None,
    solve: Any = None,
    emit: Any = print,
) -> tuple[Any, float, float]:
    """Attach Landreman-Buller-Drevlak ``(1 - s)(1 - s^5)`` profiles and calibrate to ``target_beta``.

    Returns ``(calibrated_input, n0, T0)`` ready for ``KineticProfiles`` and
    ``self_consistent_bootstrap``.
    """
    if elementary_charge is None:
        from vmex.core.bootstrap import ELEMENTARY_CHARGE  # noqa: PLC0415

        elementary_charge = float(ELEMENTARY_CHARGE)
    if solve is None:
        from vmex import optimize as opt  # noqa: PLC0415

        solve = opt.solve_equilibrium

    n0 = 3.0e20 * (target_beta / 0.05) ** (1.0 / 3.0)
    t0 = 15.0e3 * (target_beta / 0.05) ** (2.0 / 3.0)
    am = np.zeros(21)
    am[[0, 1, 5, 6]] = [1.0, -1.0, -1.0, 1.0]
    ac = np.zeros(21)
    ac[0] = 1.0
    staged = replace(
        inp,
        delt=0.5,
        pmass_type="power_series",
        am=am,
        pres_scale=2.0 * elementary_charge * n0 * t0,
        ncurr=1,
        pcurr_type="power_series",
        ac=ac,
        curtor=0.0,
    )
    if emit is not None:
        emit(f"VMEX seed: compiling and solving on {jax.devices()[0]}")
    seed = solve(staged)
    if emit is not None:
        emit("VMEX seed: solve complete")
    scale = float(target_beta) / float(seed.wout.betatotal)
    n0 *= scale ** (1.0 / 3.0)
    t0 *= scale ** (2.0 / 3.0)
    return replace(staged, pres_scale=staged.pres_scale * scale), float(n0), float(t0)


def plot_bootstrap_optimization_summary(
    path: str | Path,
    seed_equilibrium: Any,
    final_equilibrium: Any,
    bootstrap: Any,
    kinetic: Any,
    *,
    monitor: Any,
    initial_cost: float,
    bootstrap_model: str,
    collision_operator: int = 0,
    kinetic_surfaces: Sequence[float] | None = None,
    dpi: int = 120,
    emit: Any = print,
) -> Path:
    """Plot seed vs final ``<j.B>`` (VMEX, Redl, DKX) and objective history, and print summary."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt  # noqa: PLC0415

    figure, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)
    dkx_label = "DKX (PAS)" if collision_operator == 1 else "DKX"
    surfaces_desc = list(kinetic_surfaces) if kinetic_surfaces is not None else list(kinetic.surfaces)
    for eq, style, label in ((seed_equilibrium, ":", "seed"), (final_equilibrium, "-", "final")):
        s, j_vmex, j_redl = (np.asarray(v) for v in bootstrap.current_profiles(eq))
        if emit is not None:
            emit(f"DKX {label} profile: implicit solve with auto routing at surfaces {surfaces_desc}")
        s_k, _, j_dkx = (np.asarray(v) for v in kinetic.current_profiles(eq.state, eq.runtime))
        j_vmex, j_redl, j_dkx = j_vmex / 1.0e6, j_redl / 1.0e6, j_dkx / 1.0e6
        left.plot(s, j_vmex, "k" + style, label=f"VMEX, {label}")
        left.plot(s, j_redl, "C0" + style, label=f"Redl, {label}")
        left.plot(s_k, j_dkx, "C3o" + style, label=f"{dkx_label}, {label}")
        if emit is not None:
            emit(
                f"<j.B> [MA T/m^2], {label}, at s = {np.round(s_k, 3).tolist()}: "
                f"DKX {np.round(j_dkx, 4).tolist()}, "
                f"Redl {np.round(np.interp(s_k, s, j_redl), 4).tolist()}, "
                f"VMEX {np.round(np.interp(s_k, s, j_vmex), 4).tolist()}"
            )
    left.set(
        xlabel=r"$s$",
        ylabel=r"$\langle j\cdot B\rangle$ [MA T/m$^2$]",
        title=f"bootstrap current, optimized against {bootstrap_model}",
    )
    left.legend(frameon=False, fontsize=8)
    right.semilogy([initial_cost] + [record.cost for record in monitor.records], "o-")
    right.set(xlabel="accepted iteration", ylabel=r"$\frac{1}{2}|r|^2$", title="objective")
    out = Path(path)
    figure.savefig(out, dpi=int(dpi))
    plt.close(figure)
    if emit is not None:
        emit(f"Wrote {out}")
    return out


def evaluate_ambipolar_bootstrap(
    equilibrium: Any,
    zero_er: Any,
    ambipolar: Any,
    profiles: Any,
    *,
    min_root_slope: float = 1.0e-7,
    redl_eval: Any = None,
    emit: Any = print,
) -> AmbipolarBootstrapSummary:
    """Find ambipolar roots, evaluate ``E_r = 0`` and ambipolar ``<j.B>``, and compare with Redl."""
    import time  # noqa: PLC0415

    surfaces = tuple(float(v) for v in ambipolar.surfaces)
    if emit is not None:
        emit(f"DKX: compiling and searching for ambipolar roots at s={surfaces} with auto routing")
    clock = time.perf_counter()
    roots = ambipolar.roots(equilibrium.state, equilibrium.runtime)
    er, root_slope = np.asarray(roots[0], dtype=float), np.asarray(roots[1], dtype=float)
    if emit is not None:
        emit(f"ambipolar roots: {time.perf_counter() - clock:.0f} s (compilation and execution)")
    if ambipolar.unconverged != 0:
        raise AssertionError("the root search did not converge on every surface")
    if er.ndim != 1 or root_slope.ndim != 1 or er.shape != root_slope.shape:
        raise ValueError(
            f"ambipolar roots must be matching 1-D arrays, got E_r {er.shape} and slope {root_slope.shape}"
        )
    if not (np.all(np.isfinite(er)) and np.all(np.isfinite(root_slope))):
        raise ValueError(
            f"non-finite ambipolar root output: E_r = {er} kV/m, dJ_r/dE_r = {root_slope}"
        )
    if not np.all(np.abs(root_slope) > min_root_slope):
        raise AssertionError(
            f"no reliable ambipolar root: E_r = {er} kV/m, dJ_r/dE_r = {root_slope}"
        )
    if emit is not None:
        for surface, field_val in zip(surfaces, er):
            emit(f"Ambipolar search at s={surface:g}: E_r = {field_val:+.2f} kV/m")
        emit("DKX E_r = 0 row: compiling and solving")
    clock = time.perf_counter()
    s_zero, _, j_zero = zero_er.current_profiles(equilibrium.state, equilibrium.runtime)
    jax.block_until_ready(j_zero)
    if emit is not None:
        emit(f"E_r = 0 row: {time.perf_counter() - clock:.0f} s (compilation and execution)")
        emit("DKX ambipolar row: compiling and solving")
    clock = time.perf_counter()
    s_amb, _, j_amb = ambipolar.current_profiles(equilibrium.state, equilibrium.runtime, roots)
    jax.block_until_ready(j_amb)
    if emit is not None:
        emit(f"ambipolar row: {time.perf_counter() - clock:.0f} s (compilation and execution)")
        emit("DKX ambipolar row: starting the warm solve")
    clock = time.perf_counter()
    jax.block_until_ready(ambipolar.current_profiles(equilibrium.state, equilibrium.runtime, roots))
    if emit is not None:
        emit(f"ambipolar row: {time.perf_counter() - clock:.1f} s (warm)")
    s_arr = np.asarray(s_zero, dtype=float)
    s_amb_arr = np.asarray(s_amb, dtype=float)
    if s_arr.ndim != 1 or s_amb_arr.ndim != 1 or s_arr.shape != s_amb_arr.shape:
        raise ValueError(
            f"radial grids must be matching 1-D arrays, got zero_er {s_arr.shape} and ambipolar {s_amb_arr.shape}"
        )
    if not (np.all(np.isfinite(s_arr)) and np.all(np.isfinite(s_amb_arr))):
        raise ValueError(
            f"non-finite radial grid values: zero_er s={s_arr.tolist()}, ambipolar s={s_amb_arr.tolist()}"
        )
    if not np.allclose(s_arr, s_amb_arr, rtol=1.0e-12, atol=1.0e-12):
        raise ValueError(
            f"zero_er and ambipolar radial grids do not match: {s_arr.tolist()} vs {s_amb_arr.tolist()}"
        )
    if redl_eval is None:
        from vmex.core.bootstrap import j_dot_B_redl, redl_geometry_from_state  # noqa: PLC0415

        geometry = redl_geometry_from_state(equilibrium.state, equilibrium.runtime, surfaces=s_arr)
        j_redl = j_dot_B_redl(profiles, geometry, 0)[0]
    else:
        j_redl = redl_eval(equilibrium, s_arr, profiles)
    j_zero_arr, j_amb_arr, j_redl_arr = (
        np.asarray(v, dtype=float) for v in (j_zero, j_amb, j_redl)
    )
    for name, arr in (
        ("er", er),
        ("root_slope", root_slope),
        ("j_zero", j_zero_arr),
        ("j_ambipolar", j_amb_arr),
        ("j_redl", j_redl_arr),
    ):
        if arr.ndim != 1 or arr.shape != s_arr.shape:
            raise ValueError(f"{name} shape {arr.shape} does not match radial grid shape {s_arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values: {arr.tolist()}")
    if emit is not None:
        for row in zip(
            s_arr, er, root_slope, j_zero_arr / 1.0e6, j_amb_arr / 1.0e6, j_redl_arr / 1.0e6
        ):
            emit(
                f"s = {row[0]:.3f}: ambipolar E_r = {row[1]:+.2f} kV/m "
                f"(dJ_r/dE_r = {row[2]:+.1e}); "
                f"<j.B> [MA T/m^2] E_r = 0: {row[3]:+.4f}, ambipolar: {row[4]:+.4f}, "
                f"Redl (tokamak formula, not valid at this shaping): {row[5]:+.4f}"
            )
    return AmbipolarBootstrapSummary(
        s=s_arr,
        er=er,
        root_slope=root_slope,
        j_zero=j_zero_arr,
        j_ambipolar=j_amb_arr,
        j_redl=j_redl_arr,
        roots=roots,
    )


def check_bootstrap_jacobian_fd(
    problem: Any,
    dofs: Sequence[str],
    *,
    step: float = 2.0e-5,
    tolerance: float = 0.05,
    emit: Any = print,
) -> dict[str, float]:
    """Compare ``problem.residual_jac`` columns against central finite differences."""
    import time  # noqa: PLC0415

    names = list(problem.dof_names)
    if emit is not None:
        emit("DKX implicit Jacobian: compiling and evaluating")
    clock = time.perf_counter()
    jacobian = np.asarray(problem.residual_jac(problem.x0))
    if emit is not None:
        emit(f"Jacobian row: {time.perf_counter() - clock:.0f} s (compilation and execution)")
    errors: dict[str, float] = {}
    for name in dofs:
        k = names.index(name)
        delta = np.zeros_like(problem.x0)
        delta[k] = step
        if emit is not None:
            emit(f"{name}: starting two finite-difference solves")
        central = (
            np.asarray(problem.residual(problem.x0 + delta))
            - np.asarray(problem.residual(problem.x0 - delta))
        ) / (2.0 * step)
        error = float(np.linalg.norm(jacobian[:, k] - central) / np.linalg.norm(central))
        errors[name] = error
        if emit is not None:
            emit(
                f"d<j.B>/d{name}: implicit {jacobian[:, k].tolist()}, "
                f"finite differences {central.tolist()} A T/m^2 per m, relative error {error:.1%}"
            )
        if not error < tolerance:
            raise AssertionError(f"{name}: the implicit Jacobian disagrees with differences")
    return errors


def plot_ambipolar_bootstrap_summary(
    figure_path: str | Path,
    csv_path: str | Path,
    summary: AmbipolarBootstrapSummary,
    *,
    dpi: int = 120,
    emit: Any = print,
) -> tuple[Path, Path]:
    """Write the two-panel ambipolar bootstrap figure and CSV table."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig_out, csv_out = Path(figure_path), Path(csv_path)
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    left.plot(summary.s, summary.j_zero / 1.0e6, "o:", label=r"DKX, $E_r = 0$")
    left.plot(summary.s, summary.j_ambipolar / 1.0e6, "o-", label=r"DKX, ambipolar $E_r$")
    left.plot(summary.s, summary.j_redl / 1.0e6, "k--", label="Redl (tokamak formula, not valid here)")
    left.set(
        xlabel=r"$s$",
        ylabel=r"$\langle j\cdot B\rangle$ [MA T/m$^2$]",
        title="bootstrap current",
    )
    left.legend(frameon=False, fontsize=8)
    right.plot(summary.s, summary.er, "o-")
    right.set(xlabel=r"$s$", ylabel=r"ambipolar $E_r$ [kV/m]", title="ion root")
    figure.savefig(fig_out, dpi=int(dpi))
    plt.close(figure)
    np.savetxt(
        csv_out,
        np.column_stack(
            [summary.s, summary.er, summary.j_zero, summary.j_ambipolar, summary.j_redl]
        ),
        delimiter=",",
        header="s,Er_kV_per_m,jB_Er0,jB_ambipolar,jB_redl",
        comments="",
    )
    if emit is not None:
        emit(f"Wrote {fig_out}\nWrote {csv_out}")
    return fig_out, csv_out
