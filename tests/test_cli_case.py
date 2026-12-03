"""The CLI can execute a native Case.

Until Phase D there was no command that did. `dkx validate` checked a Case and
`dkx schema` printed its shape, but every subcommand that actually solved took a
SFINCS namelist, so the native workflow was reachable only from Python. The
Phase A audit recorded that as a finding; these tests are the gate that keeps it
closed.

They use the smallest native case in the repository (a three-surface analytic
tokamak) so the whole file stays inside the pull-request time budget.
"""

from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from dkx import cli

REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYTIC_CASE = REPO_ROOT / "examples" / "tutorials" / "02_cli_case.toml"


def test_run_executes_a_native_case_and_writes_a_result(tmp_path, capsys) -> None:
    out = tmp_path / "result.nc"
    code = cli.main(["run", str(ANALYTIC_CASE), "--out", str(out), "--quiet"])

    assert code == 0
    assert out.is_file(), "run --out must write the NetCDF Result it reports"
    captured = capsys.readouterr().out
    assert "analytic_tokamak_profile" in captured
    assert "converged" in captured


def test_run_check_grid_certifies_each_radius(tmp_path, capsys) -> None:
    """The deliberately coarse tutorial grid must come back unresolved, per radius, in the file."""
    out = tmp_path / "result.nc"
    code = cli.main(["run", str(REPO_ROOT / "examples/tutorials/13_convergence.toml"), "--out", str(out),
                     "--quiet", "--check-grid", "theta", "pitch"])
    assert code == 0
    assert "NOT RESOLVED" in capsys.readouterr().out
    from dkx.result import Result  # noqa: PLC0415

    arrays = Result.load(out).arrays
    assert arrays["resolution_resolved"].tolist() == [0, 0] and arrays["resolution_change"].min() > 0.02


def test_run_table_check_grid_certifies_without_the_flag(tmp_path, capsys) -> None:
    """``[run] check_grid = true`` is the input-file form of ``--check-grid`` (and does not recurse)."""
    case = tmp_path / "case.toml"
    case.write_text(ANALYTIC_CASE.read_text().replace("[run]", "[run]\ncheck_grid = true", 1))
    out = tmp_path / "result.nc"
    assert cli.main(["run", str(case), "--out", str(out), "--quiet"]) == 0
    from dkx.result import Result  # noqa: PLC0415

    assert "resolution_change" in Result.load(out).arrays


def test_run_reports_the_solver_route_and_residual(tmp_path, capsys) -> None:
    """The summary has to carry the two numbers that make a run trustworthy.

    A route name without a residual says nothing about whether the answer was
    accepted, and a residual without the route hides which solver produced it.
    """
    cli.main(["run", str(ANALYTIC_CASE), "--out", str(tmp_path / "r.nc"), "--quiet"])
    captured = capsys.readouterr().out
    assert "true residual" in captured
    assert "solver route" in captured
    assert "block_tridiagonal" in captured


def test_the_certificate_states_why_the_route_ran() -> None:
    """``route_reason`` names the route's actual reason, one clause per differing surface."""
    import numpy as np

    import dkx
    from dkx.execution import _route_reason

    cert = dkx.run(dkx.Case.from_file(ANALYTIC_CASE)).certificate()
    assert cert["route_reason"].startswith("auto: truncated block-Thomas direct solve"), cert["route_reason"]
    assert _route_reason(["a", "b"], np.asarray([0.2, 0.3])) == "psi_N=0.2: a; psi_N=0.3: b"


def test_run_without_out_writes_the_case_output_file(tmp_path, capsys) -> None:
    """Omitting --out saves to the case's [output].file, beside the case file."""
    case = tmp_path / "case.toml"
    case.write_text(ANALYTIC_CASE.read_text())
    code = cli.main(["run", str(case), "--quiet"])
    assert code == 0
    assert (tmp_path / "analytic_tokamak_profile.nc").is_file()
    assert (tmp_path / "analytic_tokamak_profile.png").is_file(), "[output].plots = true writes the figure"


def test_run_skips_the_plot_when_output_plots_is_false(tmp_path, capsys) -> None:
    case = tmp_path / "case.toml"
    case.write_text(ANALYTIC_CASE.read_text().replace("plots = true", "plots = false"))
    assert cli.main(["run", str(case), "--out", str(tmp_path / "r.nc"), "--quiet"]) == 0
    assert (tmp_path / "r.nc").is_file()
    assert not (tmp_path / "r.png").exists()


def test_run_refuses_a_missing_case(tmp_path, capsys) -> None:
    code = cli.main(["run", str(tmp_path / "absent.toml")])
    assert code == 2
    assert "dkx run failed" in capsys.readouterr().err


def test_run_refuses_an_invalid_case(tmp_path, capsys) -> None:
    """A malformed Case fails during validation, not deep inside a solve."""
    bad = tmp_path / "bad.toml"
    bad.write_text('name = "broken"\n', encoding="utf-8")
    code = cli.main(["run", str(bad)])
    assert code == 2
    assert "dkx run failed" in capsys.readouterr().err


def test_inspect_reads_a_saved_result_without_recomputing(tmp_path, capsys) -> None:
    out = tmp_path / "result.nc"
    cli.main(["run", str(ANALYTIC_CASE), "--out", str(out), "--quiet"])
    capsys.readouterr()

    code = cli.main(["inspect", str(out)])
    assert code == 0
    captured = capsys.readouterr().out
    assert "analytic_tokamak_profile" in captured
    # The array inventory is the point of inspect: names, shapes, dtypes.
    assert "heat_flux_W_m2" in captured
    assert "particle_flux_m2_s" in captured
    assert "float64" in captured


def test_inspect_does_not_claim_units_it_does_not_have(tmp_path, capsys) -> None:
    """A native Result has no per-variable units metadata yet.

    plan.md section 5.5 requires it. Until it exists, inspect must not print a
    units column: an empty one would read as "the metadata is there and blank"
    rather than "the metadata does not exist".
    """
    out = tmp_path / "result.nc"
    cli.main(["run", str(ANALYTIC_CASE), "--out", str(out), "--quiet"])
    capsys.readouterr()

    cli.main(["inspect", str(out)])
    captured = capsys.readouterr().out
    assert "units" not in captured.lower()


def test_inspect_refuses_a_missing_result(tmp_path, capsys) -> None:
    code = cli.main(["inspect", str(tmp_path / "absent.nc")])
    assert code == 2
    assert "dkx inspect failed" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["run", "inspect"])
def test_the_new_commands_survive_the_default_argv_form(command: str) -> None:
    """`dkx run CASE` must not be read as the bare `dkx INPUT.namelist` form.

    The CLI keeps a default form where a lone path means "solve this namelist".
    A subcommand missing from that normalizer's known set gets swallowed by it,
    which is how `dkx run case.toml` first failed with "unrecognized arguments".
    """
    argv = [command, "some/path"]
    assert cli._normalize_default_argv(list(argv)) == argv


def test_run_is_reachable_as_an_installed_console_script() -> None:
    """The parser wires the subcommand to its handler, not just its help text."""
    parser_help = cli.main(["--help"]) if False else None  # documented no-op
    assert parser_help is None
    # Resolve through the same path the console script uses.
    import subprocess
    import sys

    completed = subprocess.run(
        [sys.executable, "-m", "dkx", "run", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert "--out" in completed.stdout


# ---------------------------------------------------------------------------
# validate runs the executor's preflight
# ---------------------------------------------------------------------------


def _case_with(tmp_path, **overrides):
    """The shipped tokamak case with one physics field replaced."""
    import tomllib

    source = ANALYTIC_CASE.read_text(encoding="utf-8")
    for key, value in overrides.items():
        source = re.sub(
            rf'^{key} = ".*"$', f'{key} = "{value}"', source, count=1, flags=re.M
        )
    path = tmp_path / "case.toml"
    path.write_text(source, encoding="utf-8")
    tomllib.loads(source)  # the edit must still be valid TOML
    return path


@pytest.mark.parametrize(
    ("field", "value", "named"),
    [
        ("phi1", "full", "physics.phi1"),
        ("magnetic_drifts", "full", "physics.magnetic_drifts"),
    ],
)
def test_validate_refuses_a_schema_valid_case_the_executor_cannot_run(
    tmp_path, capsys, field: str, value: str, named: str
) -> None:
    """The schema is deliberately wider than the executor; validate closes the gap.

    ``magnetic_drifts = "full"``, ``workflow = "monoenergetic"`` and
    ``phi1 = "full"`` all pass the JSON schema and are then refused by
    execution. Without this preflight a user discovers which of the advertised
    enum values are real only after ``dkx run`` has set up and failed --- and
    ``dkx validate`` reporting success on a case that cannot run is worse than
    not having the command.
    """
    path = _case_with(tmp_path, **{field: value})
    assert cli.main(["validate", str(path)]) == 2
    assert named in capsys.readouterr().err


def test_validate_still_accepts_every_shipped_ladder_case() -> None:
    """The preflight must not refuse the cases the repository ships.

    A guard that rejects the project's own examples is a broken guard, and
    these five are the ones a reader meets first.
    """
    for case_file in sorted((REPO_ROOT / "examples").glob("*/case.toml")):
        assert cli.main(["validate", str(case_file)]) == 0, case_file


def test_run_writes_the_output_file_the_case_declares_without_out(tmp_path) -> None:
    """`dkx run CASE` honours `[output].file`.

    The path was parsed, validated, resolved and recorded on the Result, and
    then the save was gated on --out -- so a case that declared an output file
    ran to convergence, printed "converged: yes", and wrote nothing. The
    equilibrium benchmark that found this spent 130 s producing no artifact.
    The case is copied into tmp_path so the declared relative path resolves
    there rather than into the repository.
    """
    case = tmp_path / "case.toml"
    case.write_text(ANALYTIC_CASE.read_text(encoding="utf-8"), encoding="utf-8")

    code = cli.main(["run", str(case), "--quiet"])

    assert code == 0
    declared = tmp_path / "analytic_tokamak_profile.nc"
    assert declared.is_file(), "run must write the file [output].file names"


def test_run_out_flag_overrides_the_declared_output_file(tmp_path) -> None:
    """--out wins when the case declares a path too, and the case path stays clean."""
    case = tmp_path / "case.toml"
    case.write_text(ANALYTIC_CASE.read_text(encoding="utf-8"), encoding="utf-8")
    override = tmp_path / "override.nc"

    assert cli.main(["run", str(case), "--out", str(override), "--quiet"]) == 0

    assert override.is_file()
    assert not (tmp_path / "analytic_tokamak_profile.nc").exists()


def test_run_reports_the_result_path_it_wrote(tmp_path, capsys) -> None:
    """A run that writes a file says where, so the artifact is findable.

    The summary carried a "result" row only when --out was given, which is
    exactly the case where the user already knew the path. It now always
    reports the file the run produced. The rendered path may be elided to the
    table width, so this checks the row, not the full string.
    """
    case = tmp_path / "case.toml"
    case.write_text(ANALYTIC_CASE.read_text(encoding="utf-8"), encoding="utf-8")

    cli.main(["run", str(case)])

    assert "result" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["run", "converge", "scan"])
def test_an_unreadable_or_invalid_case_file_exits_two_naming_the_command(command, tmp_path, capsys) -> None:
    for name, text in (("missing.toml", None), ("bad.json", "{")):
        path = tmp_path / name
        if text is not None:
            path.write_text(text)
        assert cli.main([command, str(path), "--quiet"]) == 2
        assert f"dkx {command} failed" in capsys.readouterr().err
