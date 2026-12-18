"""End-to-end tests for the canonical RHSMode=2/3 driver and writer.

- ``dkx.run.run_transport_matrix`` transport matrices must match the
  recorded Fortran v3 ``sfincsOutput.h5`` goldens on the tiny monoenergetic
  scheme1/scheme11 and RHSMode=2 scheme2 fixtures;
- stdout must contain the exact golden Fortran banner/grid/Goodbye lines;
- importing ``dkx.run`` must never (re)introduce a legacy
  ``problems``/``operators``/``outputs`` package.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REF = Path(__file__).parent / "ref"

FIXTURES = (
    "monoenergetic_PAS_tiny_scheme1",
    "monoenergetic_PAS_tiny_scheme11",
    "transportMatrix_PAS_tiny_rhsMode2_scheme2",
)

def _read_h5(path: Path) -> dict[str, np.ndarray]:
    import h5py

    out: dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as f:
        f.visititems(lambda name, obj: out.__setitem__(name, obj[...]))
    return out


def _assert_scaled_close(a: np.ndarray, b: np.ndarray, *, tol: float, label: str) -> None:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape, f"{label}: shape {a.shape} != {b.shape}"
    if a.size == 0:
        return
    scale = max(1.0, float(np.max(np.abs(a))))
    err = float(np.max(np.abs(a - b)))
    assert err <= tol * scale, f"{label}: max|diff|={err:g} > {tol:g}*scale({scale:g})"


# ---------------------------------------------------------------------------
# Transport-matrix parity vs the recorded Fortran v3 outputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("base", FIXTURES)
def test_run_transport_matrix_matches_fortran_golden(base: str, tmp_path: Path) -> None:
    from dkx.run import run_transport_matrix

    run = run_transport_matrix(
        REF / f"{base}.input.namelist",
        out_path=tmp_path / f"{base}.canonical.h5",
        emit=None,
    )

    n = 3 if base.startswith("transportMatrix") else 2
    assert run.transport_matrix.shape == (n, n)
    assert run.state_vectors.shape == (n, run.operator.total_size)
    assert run.solve_result.converged

    # Direct Fortran referee: the canonical transport matrix must match the
    # recorded v3 sfincsOutput.h5.  This re-solves the systems, so the
    # comparison is limited by the finite PETSc KSP tolerance of the recorded
    # solutions; the ill-conditioned tiny scheme1/scheme2 fixtures sit at
    # ~1e-9 relative.  Fortran stores the matrix column-major, so the h5
    # dataset reads back transposed vs mathematical row/column order.
    import h5py

    with h5py.File(REF / f"{base}.sfincsOutput.h5", "r") as f:
        tm_fortran = np.asarray(f["transportMatrix"][...], dtype=np.float64)
    np.testing.assert_allclose(run.transport_matrix.T, tm_fortran, rtol=2e-8, atol=1e-13)

    # The written canonical file must carry the same matrix (Fortran layout).
    canonical = _read_h5(run.output_path)
    _assert_scaled_close(
        canonical["transportMatrix"], tm_fortran, tol=1e-7, label="written transportMatrix"
    )


def test_writer_netcdf_mirrors_h5(tmp_path: Path) -> None:
    from netCDF4 import Dataset

    from dkx.run import run_transport_matrix

    base = "monoenergetic_PAS_tiny_scheme1"
    run = run_transport_matrix(
        REF / f"{base}.input.namelist", out_path=tmp_path / f"{base}.nc", emit=None
    )
    h5 = _read_h5(
        run_transport_matrix(
            REF / f"{base}.input.namelist", out_path=tmp_path / f"{base}.h5", emit=None
        ).output_path
    )
    with Dataset(run.output_path) as f:
        assert f.getncattr("input_namelist").startswith("!")
        nc_tm = np.asarray(f["transportMatrix"][...], dtype=np.float64)
        assert np.array_equal(nc_tm, np.asarray(h5["transportMatrix"], dtype=np.float64))
        nc_bhat = np.asarray(f["BHat"][...], dtype=np.float64)
        assert np.array_equal(nc_bhat, np.asarray(h5["BHat"], dtype=np.float64))


# ---------------------------------------------------------------------------
# Console parity: exact golden Fortran lines in the run's stdout
# ---------------------------------------------------------------------------


def test_console_lines_for_scheme1_fixture(capsys: pytest.CaptureFixture[str]) -> None:
    from dkx import console
    from dkx.run import run_transport_matrix

    run = run_transport_matrix(REF / "monoenergetic_PAS_tiny_scheme1.input.namelist", emit=print)
    lines = [ln.rstrip() for ln in capsys.readouterr().out.splitlines()]

    for banner_line in console.banner_lines(n_procs=1):
        assert banner_line.rstrip() in lines
    for nml_line in console.namelist_read_lines(
        input_name="monoenergetic_PAS_tiny_scheme1.input.namelist"
    ):
        assert nml_line.rstrip() in lines

    # Grid-summary block, including the exact Fortran matrix-size line
    # (indices.F90:361) for the 487-unknown tiny system.
    assert " ---- Numerical parameters: ----" in lines
    assert " Ntheta             =            9" in lines
    assert " Nzeta              =            9" in lines
    assert " Nxi                =            6" in lines
    assert " Nx                 =            1" in lines
    assert " Nxi_for_x_option:           0" in lines
    assert " x:   1.0000000000000000" in lines
    assert (
        " min_x_for_L:           1           1           1           1           1           1"
        in lines
    )
    assert console.matrix_size_line(matrix_size=487).rstrip() in lines
    assert lines and lines[-1] == " Goodbye!"

    assert console.entering_solver_line().rstrip() in lines
    assert console.main_solve_begin_line().rstrip() in lines
    assert any(ln.startswith(" Done with the main solve.  Time to solve: ") for ln in lines)

    # Transport-matrix block (diagnostics.F90:950-953), with real run values.
    idx = lines.index(" Transport matrix:")
    rendered = console.transport_matrix_lines(run.transport_matrix)
    assert [ln.rstrip() for ln in rendered] == lines[idx : idx + 1 + run.transport_matrix.shape[0]]


def test_transport_matrix_lines_match_fortran_golden_format() -> None:
    """Byte-parity of the transport-matrix block vs the frozen Fortran log."""
    from dkx import console

    rendered = console.transport_matrix_lines(
        [[-4.2660661992651783e-002, 7.9331964106435927e-004],
         [7.4006536798435429e-004, 1.2804416024249012]]
    )  # fmt: skip
    golden = (
        " Transport matrix:",
        "      -4.2660661992651783E-002   7.9331964106435927E-004",
        "       7.4006536798435429E-004   1.2804416024249012     ",
    )
    assert tuple(ln.rstrip() for ln in rendered) == tuple(ln.rstrip() for ln in golden)


# ---------------------------------------------------------------------------
# Import hygiene: the canonical driver must not touch the legacy stack
# ---------------------------------------------------------------------------


def test_run_module_does_not_import_legacy_stack() -> None:
    code = (
        "import sys\n"
        "import dkx.run\n"
        "import dkx.writer\n"
        "bad = sorted(m for m in sys.modules if m.startswith(("
        "'dkx.problems', 'dkx.operators', 'dkx.outputs')))\n"
        "print('LEGACY_IMPORTS=' + '|'.join(bad))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=Path(__file__).parents[1],
    )
    marker = [ln for ln in proc.stdout.splitlines() if ln.startswith("LEGACY_IMPORTS=")]
    assert marker, proc.stdout
    offenders = [m for m in marker[-1].removeprefix("LEGACY_IMPORTS=").split("|") if m]
    assert offenders == []


def test_run_rejects_rhsmode1() -> None:
    from dkx.run import run_transport_matrix

    with pytest.raises(NotImplementedError, match="RHSMode"):
        run_transport_matrix(REF / "pas_1species_PAS_noEr_tiny_scheme1.input.namelist", emit=None)


def test_rounding_floor_accepts_rounding_and_rejects_real_error(monkeypatch):
    import numpy as np
    from types import SimpleNamespace

    import dkx.solve_common as sc

    monkeypatch.setattr(sc, "_pinned_matvecs", lambda _op: (lambda v: 2.0 * v, None))
    op = SimpleNamespace(total_size=4)
    x = np.ones((4, 1))
    rhs = 2.0 * np.ones((4, 1))
    assert sc._converged_flag(
        np.array([1e-15]), rhs, 1e-18, 0.0, op, x, correction=lambda: 2.5e-16 * x,
    )
    assert not sc._converged_flag(
        np.array([1e-3]), rhs, 1e-18, 0.0, op, x, correction=lambda: 2.5e-4 * x,
    )


def test_rounding_floor_is_capped_at_1e_6_of_b(monkeypatch):
    """A large ``||A|| ||x|| / ||b||`` raises the floor only up to ``1e-6 ||b||``."""
    import numpy as np
    from types import SimpleNamespace

    import dkx.solve_common as sc

    monkeypatch.setattr(sc, "_pinned_matvecs", lambda _op: (lambda v: 1e10 * v, None))
    op = SimpleNamespace(total_size=4)
    x, rhs = np.ones((4, 1)), np.ones((4, 1))  # ||A|| ||x|| / ||b|| = 1e10
    assert sc._converged_flag(
        np.array([3e-7]), rhs, 1e-10, 0.0, op, x, None, correction=lambda: 1.5e-17 * x,
    )
    assert not sc._converged_flag(
        np.array([3e-6]), rhs, 1e-10, 0.0, op, x, None, correction=lambda: 1.5e-16 * x,
    )


def test_a_profile_inside_its_rounding_floor_is_accepted_with_unchanged_moments() -> None:
    """A tolerance finer than the backward-error floor is unreachable, not a failure.

    The direct solve of this 111-unknown tokamak deck leaves a residual of about
    7e-18 against a requested 1e-18 relative; main raised on it.
    """
    from dkx.run import run_profile

    deck = REF / "output_scheme1_tokamak_1species_tiny.input.namelist"
    reference = run_profile(deck, tol=1e-10)
    tight = run_profile(deck, tol=1e-18)
    assert tight.solve_result.converged
    for key in ("particleFlux_vm_psiHat", "heatFlux_vm_psiHat", "FSABFlow"):
        np.testing.assert_allclose(tight.moments[key], reference.moments[key], rtol=1e-12, atol=0)


def test_rhsmode3_uses_one_unit_species(tmp_path: Path) -> None:
    """validateInput.F90 resets Zs, mHats, nHats and THats to 1 for monoenergetic runs."""
    from dkx.run import run_transport_matrix

    deck = (
        "&general\n  RHSMode = 3\n/\n&geometryParameters\n  geometryScheme = 1\n/\n"
        "&speciesParameters\n  Zs = {}\n  mHats = {}\n  nHats = {}\n  THats = {}\n/\n"
        "&physicsParameters\n  nuPrime = 0.1\n  EStar = 0.0\n/\n"
        "&resolutionParameters\n  Ntheta = 7\n  Nzeta = 7\n  Nxi = 10\n  Nx = 1\n/\n"
    )
    matrices = []
    indexed = deck.replace("Zs = {}\n  mHats = {}\n  nHats = {}\n  THats = {}",
                           "Zs(1) = 2\n  mHats(1) = 4\n  nHats(1) = 0.5\n  THats(1) = 3")  # fmt: skip
    texts = {"unit": deck.format(1, 1, 1, 1), "other": deck.format("2 1", "4 1", "0.5 1", "3 1"), "indexed": indexed}
    for name, text in texts.items():
        path = tmp_path / f"{name}.namelist"
        path.write_text(text)
        matrices.append(np.asarray(run_transport_matrix(path, emit=None).transport_matrix))
    np.testing.assert_array_equal(matrices[1], matrices[0])
    np.testing.assert_array_equal(matrices[2], matrices[0])
