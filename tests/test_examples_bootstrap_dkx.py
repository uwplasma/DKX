"""The two VMEX-chain examples in ``examples/advanced``.

``QA_optimization_bootstrap_dkx.py`` is VMEX's QA bootstrap-current
optimization with the Redl row replaced by the kinetic one DKX computes on the
same equilibrium; ``KineticBootstrapMismatch`` is traced, so VMEX's implicit
Jacobian carries it.  ``ambipolar_bootstrap_dkx.py`` evaluates that row at the
ambipolar E_r and checks its derivative.  Running either at its committed
parameters takes tens of minutes, so the slow tests run a copy whose
parameters are overridden after the input block; the static tests pin the
parts that break silently.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EX_DIR = REPO_ROOT / "examples" / "advanced"
END_OF_INPUTS = "# End of input parameters."

# Parameter overrides that make each script a wiring check, not an optimization.
SMOKE = {
    "QA_optimization_bootstrap_dkx.py": """
SURFACES, KINETIC_SURFACES = np.linspace(0.2, 0.8, 4), [0.5]
KINETIC_RESOLUTION = dict(Ntheta=9, Nzeta=9, Nxi=12, NL=4, Nx=4)
MAX_MODES, MAX_NFEV, N_CURRENT_SPLINE = [1], [2], [4]
PICARD_ITERATIONS, REDL_N_LAMBDA = 2, 12
FINAL_NS, FINAL_FTOL = 31, 1e-10
""",
    "ambipolar_bootstrap_dkx.py": """
CHECK_DOFS, FD_TOLERANCE, NS, PICARD_ITERATIONS = CHECK_DOFS[:1], 0.2, 13, 2
""",
}


def _source(name: str) -> str:
    path = EX_DIR / name
    assert path.is_file(), path
    return path.read_text(encoding="utf-8")


def _run_smoke(name: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    source = _source(name)
    assert END_OF_INPUTS in source
    script = tmp_path / name
    seed = REPO_ROOT / "examples" / "data" / "input.minimal_seed_nfp2"  # the copy runs from tmp_path
    overrides = f"INPUT_FILE = Path({str(seed)!r})\n" + SMOKE[name]
    script.write_text(source.replace(END_OF_INPUTS, overrides + END_OF_INPUTS), encoding="utf-8")
    return subprocess.run([sys.executable, "-u", str(script)], cwd=tmp_path, capture_output=True,
                          text=True, timeout=5400, check=False)  # fmt: skip


@pytest.mark.parametrize("name", sorted(SMOKE))
def test_script_is_flat_and_has_no_switches(name: str) -> None:
    source = _source(name)
    tree = ast.parse(source)
    assert not [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"]
    for banned in ("argparse", "sys.argv", "os.environ", "__main__"):
        assert banned not in source, f"{name}: {banned}"
    docstring = ast.get_docstring(tree) or ""
    assert "Run:" in docstring and "Runtime:" in docstring


def test_the_qa_flagship_carries_the_traced_kinetic_row() -> None:
    """QA swaps the Redl row for the traced DKX row under VMEX's implicit Jacobian."""
    source = _source("QA_optimization_bootstrap_dkx.py")
    assert "from dkx.bootstrap import KineticBootstrapMismatch" in source
    assert "kinetic = KineticBootstrapMismatch(profiles" in source
    assert '"dkx": [(kinetic, 0.0, BOOTSTRAP_WEIGHT)]' in source
    assert '"redl": [(bootstrap, 0.0, BOOTSTRAP_WEIGHT)]' in source
    assert 'BOOTSTRAP_MODEL = "dkx"' in source
    # The traced row needs no finite-difference Jacobian, and both models are reported.
    assert "finite_difference" not in source
    assert '("f_boot Redl", bootstrap.total' in source and '("f_boot DKX", kinetic.total' in source
    # The seed deck ships with DKX, where VMEX's template looks for it.
    assert (REPO_ROOT / "examples" / "data" / "input.minimal_seed_nfp2").is_file()


def test_the_qa_script_stays_close_to_its_vmex_template() -> None:
    """"One term swapped" is the claim; a diverged script quietly breaks it."""
    source = " ".join(_source("QA_optimization_bootstrap_dkx.py").split())
    for marker in ("self_consistent_bootstrap", "KineticProfiles", "OptimizationMonitor",
                   "problem.residual, problem.x0, jac=problem.residual_jac",
                   "opt.VmecProblem.from_tuples", "monitor.save", "vj.write_wout"):  # fmt: skip
        assert marker in source, f"lost the vmex workflow marker {marker!r}"


@pytest.mark.slow  # a Picard seed, one implicit-Jacobian stage, and a final solve
def test_the_qa_flagship_runs_end_to_end(tmp_path) -> None:
    """Parsing is not running.  This is the only check that the chain closes."""
    pytest.importorskip("vmex")
    pytest.importorskip("booz_xform_jax.jax_api")
    done = _run_smoke("QA_optimization_bootstrap_dkx.py", tmp_path)
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-4000:]
    out = done.stdout
    assert "[self-consistent seed]" in out and "[final]" in out
    assert "f_boot DKX" in out and "f_boot Redl" in out
    assert "<j.B> [MA T/m^2], seed" in out and "<j.B> [MA T/m^2], final" in out
    for name in ("input.QA_bootstrap_dkx_optimized", "wout_QA_bootstrap_dkx_optimized.nc",
                 "QA_bootstrap_dkx_current.png"):  # fmt: skip
        assert (tmp_path / name).exists(), name


@pytest.mark.slow  # two equilibrium solves, the traced row and its Jacobian check
def test_the_ambipolar_example_runs_and_checks_its_own_derivative(tmp_path) -> None:
    pytest.importorskip("vmex")
    pytest.importorskip("booz_xform_jax.jax_api")
    done = _run_smoke("ambipolar_bootstrap_dkx.py", tmp_path)
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-4000:]
    assert "ambipolar E_r" in done.stdout and "relative" in done.stdout
    # The roots come from the root search, not the E_r = -2 kV/m first guess.
    roots = [float(v) for v in re.findall(r"ambipolar E_r = ([+-][0-9.]+) kV/m", done.stdout)]
    assert len(roots) == 2 and all(abs(r + 2.0) > 0.05 for r in roots), roots
    assert (tmp_path / "ambipolar_bootstrap_dkx.png").exists()
    assert (tmp_path / "ambipolar_bootstrap_dkx.csv").exists()


@pytest.mark.slow  # two equilibrium solves and the traced row at E_r = 0
def test_dkx_and_redl_agree_in_sign_in_the_near_axisymmetric_limit(tmp_path) -> None:
    """The shaped example's opposite-sign Redl column is the formula's range, not a DKX sign error.

    Measured at SEED_PERTURBATION 0.12: DKX +28.8/+26.6, Redl -6.3/-9.6 MA T/m^2.  At 0.01 the
    same code gives DKX +0.68/+0.84 and Redl +0.63/+0.52.
    """
    pytest.importorskip("vmex")
    pytest.importorskip("booz_xform_jax.jax_api")
    head = _source("ambipolar_bootstrap_dkx.py").split("### Evaluate the kinetic row")[0]
    seed = REPO_ROOT / "examples" / "data" / "input.minimal_seed_nfp2"
    head = head.replace("SEED_PERTURBATION = 0.12", "SEED_PERTURBATION = 0.01")
    head = head.replace("INPUT_FILE = Path(__file__).resolve().parents[1] / \"data\"",
                        f"INPUT_FILE = Path({str(seed.parent)!r})")
    head = head.replace("NS = 25", "NS = 15").replace("PICARD_ITERATIONS = 8", "PICARD_ITERATIONS = 3")
    tail = """
from vmex.core.bootstrap import j_dot_B_redl, redl_geometry_from_state
row = KineticBootstrapMismatch(profiles, KINETIC_SURFACES, mismatch=False, resolution=KINETIC_RESOLUTION,
                               spectral_angles=True, minor_radius=minor_radius)
s, _, j_dkx = row.current_profiles(equilibrium.state, equilibrium.runtime)
geometry = redl_geometry_from_state(equilibrium.state, equilibrium.runtime, surfaces=np.asarray(s))
j_redl = j_dot_B_redl(profiles, geometry, 0)[0]
print("SIGNS", *(float(v) / 1e6 for v in j_dkx), *(float(v) / 1e6 for v in j_redl))
"""
    script = tmp_path / "near_axisymmetric.py"
    script.write_text(head + tail, encoding="utf-8")
    done = subprocess.run([sys.executable, "-u", str(script)], cwd=tmp_path, capture_output=True,
                          text=True, timeout=5400, check=False)  # fmt: skip
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-4000:]
    values = [float(v) for v in done.stdout.split("SIGNS")[1].split()]
    dkx_rows, redl_rows = values[:2], values[2:]
    assert all(d > 0.0 and r > 0.0 for d, r in zip(dkx_rows, redl_rows)), (dkx_rows, redl_rows)
    assert all(0.3 < d / r < 3.0 for d, r in zip(dkx_rows, redl_rows)), (dkx_rows, redl_rows)


@pytest.mark.parametrize("include_redl", [False, True])
def test_bootstrap_plot_preserves_profile_units_and_finite_rms(tmp_path, monkeypatch, include_redl):
    from types import SimpleNamespace

    import matplotlib.pyplot as plt
    import numpy as np

    from dkx.bootstrap import plot_kinetic_bootstrap_current

    surfaces = np.array([0.25, 0.75])
    kinetic = SimpleNamespace(current_profile=lambda eq: (surfaces, np.array([2e6, np.nan])))
    redl = SimpleNamespace(current_profiles=lambda eq: (surfaces, [3e6, -3e6], [4e6, -4e6]))
    close = plt.close
    monkeypatch.setattr(plt, "close", lambda figure: None)
    try:
        out = plot_kinetic_bootstrap_current(
            tmp_path / "current.png", object(), kinetic, redl=redl if include_redl else None
        )
        axis = plt.gcf().axes[0]
        lines = {line.get_label(): line for line in axis.lines}
        np.testing.assert_array_equal(lines["DKX kinetic"].get_xdata(), surfaces)
        np.testing.assert_allclose(lines["DKX kinetic"].get_ydata(), [2.0, np.nan], equal_nan=True)
        assert "kinetic RMS = 2 " in axis.texts[0].get_text()
        assert "MA T" in axis.get_ylabel()
        if include_redl:
            np.testing.assert_allclose(lines["VMEC equilibrium"].get_ydata(), [3.0, -3.0])
            np.testing.assert_allclose(lines["Redl bootstrap"].get_ydata(), [4.0, -4.0])
        else:
            assert "VMEC equilibrium" not in lines and "Redl bootstrap" not in lines
        assert out.is_file()
    finally:
        close("all")


def test_bootstrap_workflow_helpers_cover_calibration_plotting_and_fd(tmp_path) -> None:
    from dataclasses import dataclass
    from types import SimpleNamespace

    import numpy as np

    from dkx.bootstrap import (
        AmbipolarBootstrapSummary,
        calibrate_lbd_equilibrium,
        check_bootstrap_jacobian_fd,
        edge_weighted_stability_profile,
        evaluate_ambipolar_bootstrap,
        plot_ambipolar_bootstrap_summary,
        plot_bootstrap_optimization_summary,
    )

    weights = edge_weighted_stability_profile(11, min_s=0.2, weight=1e-6, edge_factor=10.0)
    assert weights.shape == (8,)
    assert weights[0] == pytest.approx(1e-6 * (1.0 + 9.0 * 0.2**4))
    assert weights[-1] > weights[0]

    @dataclass(frozen=True)
    class FakeInput:
        delt: float = 0.0
        pmass_type: str = ""
        am: np.ndarray = None
        pres_scale: float = 0.0
        ncurr: int = 0
        pcurr_type: str = ""
        ac: np.ndarray = None
        curtor: float = 1.0

    def fake_solve(inp):
        return SimpleNamespace(wout=SimpleNamespace(betatotal=0.05))

    cal_inp, n0, t0 = calibrate_lbd_equilibrium(
        FakeInput(), 0.025, elementary_charge=1.602176634e-19, solve=fake_solve, emit=None
    )
    assert cal_inp.curtor == 0.0
    assert cal_inp.pres_scale == pytest.approx(2.0 * 1.602176634e-19 * n0 * t0)

    # evaluate_ambipolar_bootstrap + plot_ambipolar_bootstrap_summary
    eq = SimpleNamespace(state="st", runtime="rt")
    zero_er = SimpleNamespace(
        surfaces=np.array([0.3, 0.6]),
        current_profiles=lambda s, r: (np.array([0.3, 0.6]), np.zeros(2), np.array([1.0e6, 2.0e6])),
    )
    ambipolar = SimpleNamespace(
        surfaces=np.array([0.3, 0.6]),
        unconverged=0,
        roots=lambda s, r: (np.array([-1.5, -1.2]), np.array([-2.0e-5, -1.5e-5]), np.zeros(2)),
        current_profiles=lambda s, r, roots=None: (
            np.array([0.3, 0.6]),
            np.zeros(2),
            np.array([1.1e6, 2.1e6]),
        ),
    )
    logs: list[str] = []
    summary = evaluate_ambipolar_bootstrap(
        eq,
        zero_er,
        ambipolar,
        profiles=None,
        redl_eval=lambda _eq, s, _p: np.array([0.9e6, 1.8e6]),
        emit=logs.append,
    )
    assert isinstance(summary, AmbipolarBootstrapSummary)
    assert any("ambipolar E_r = -1.50 kV/m" in line for line in logs)
    fig_path, csv_path = plot_ambipolar_bootstrap_summary(
        tmp_path / "amb.png", tmp_path / "amb.csv", summary, emit=None
    )
    assert fig_path.stat().st_size > 0 and csv_path.stat().st_size > 0

    # check_bootstrap_jacobian_fd on a linear residual
    jac_matrix = np.array([[2.0, -3.0], [0.5, 4.0]])
    problem = SimpleNamespace(
        dof_names=("RBC(0,1)", "ZBS(-1,1)"),
        x0=np.array([0.1, -0.2]),
        residual=lambda x: jac_matrix @ x,
        residual_jac=lambda _x: jac_matrix,
    )
    fd_errors = check_bootstrap_jacobian_fd(
        problem, ("RBC(0,1)", "ZBS(-1,1)"), step=1e-5, tolerance=1e-6, emit=None
    )
    assert all(err < 1e-8 for err in fd_errors.values())

    # plot_bootstrap_optimization_summary
    bootstrap = SimpleNamespace(
        current_profiles=lambda _eq: (np.array([0.25, 0.75]), np.array([1e6, 2e6]), np.array([1.1e6, 1.9e6]))
    )
    kinetic = SimpleNamespace(
        surfaces=np.array([0.25, 0.75]),
        current_profiles=lambda s, r: (np.array([0.25, 0.75]), np.array([1e6, 2e6]), np.array([1.05e6, 1.95e6])),
    )
    monitor = SimpleNamespace(records=[SimpleNamespace(cost=0.5), SimpleNamespace(cost=0.1)])
    opt_logs: list[str] = []
    out_fig = plot_bootstrap_optimization_summary(
        tmp_path / "opt.png",
        eq,
        eq,
        bootstrap,
        kinetic,
        monitor=monitor,
        initial_cost=1.0,
        bootstrap_model="dkx",
        collision_operator=1,
        emit=opt_logs.append,
    )
    assert out_fig.stat().st_size > 0
    assert any("<j.B> [MA T/m^2], seed" in line for line in opt_logs)
    assert any("<j.B> [MA T/m^2], final" in line for line in opt_logs)


def test_cross_code_conversion_helpers_cover_artifact_and_estar(tmp_path) -> None:
    from dkx.monoenergetic import (
        CrossCodeRow,
        compare_cross_code_artifact,
        convert_e_star,
        dkes_to_beidler_dstar,
        format_cross_code_table,
    )

    converted, shift = dkes_to_beidler_dstar(
        {"D11": 1.0e-3, "D31": 2.0e-3, "D13": -2.0e-3, "D33": 0.5, "fsab_B2": 1.0},
        g_hat_T_m=2.0,
        iota=0.5,
        B0_T=1.0,
        local_r_m=0.2,
        nu_over_v_per_m=1.0,
        psi_p_reference=0.22,
    )
    assert set(converted) == {"D11*", "D31*", "D13*", "D33*"}
    assert shift == pytest.approx(abs((0.22 / 0.2) ** 2 - 1.0))

    artifact = REPO_ROOT / "validation" / "independent_cross_code_v1.json"
    rows, radial_effect = compare_cross_code_artifact(
        artifact, dshape_radial={"phi_edge": 1.0, "a_minor": 1.198365553577037}
    )
    assert rows and all(isinstance(r, CrossCodeRow) for r in rows)
    lines, errors = format_cross_code_table(rows, gate=0.02)
    assert len(lines) == len(rows)
    assert max(errors) <= 0.02
    assert "dshape" in radial_effect

    conv = convert_e_star(
        0.1,
        {
            "B0OverBBar": 1.0,
            "psiHat": 0.02,
            "GHat": 2.0,
            "iota": 0.5,
            "alpha": 1.0,
            "Delta": 4.5694e-3,
        },
    )
    assert conv["v_e"] > 0.0 and conv["e_r_kV_per_m"] > 0.0 and conv["dphi_hat_dpsi_hat"] > 0.0


def test_evaluate_ambipolar_bootstrap_rejects_grid_mismatch_and_non_finite() -> None:
    from types import SimpleNamespace

    import numpy as np

    from dkx.bootstrap import evaluate_ambipolar_bootstrap

    eq = SimpleNamespace(state="st", runtime="rt")

    # Same-length radial grid mismatch: [0.25] vs [0.75]
    zero_er = SimpleNamespace(
        surfaces=np.array([0.25]),
        current_profiles=lambda s, r: (np.array([0.25]), np.zeros(1), np.array([1.0e6])),
    )
    ambipolar = SimpleNamespace(
        surfaces=np.array([0.75]),
        unconverged=0,
        roots=lambda s, r: (np.array([-1.5]), np.array([-2.0e-5]), np.zeros(1)),
        current_profiles=lambda s, r, roots=None: (
            np.array([0.75]),
            np.zeros(1),
            np.array([1.1e6]),
        ),
    )
    with pytest.raises(ValueError, match="radial grids do not match"):
        evaluate_ambipolar_bootstrap(
            eq,
            zero_er,
            ambipolar,
            profiles=None,
            redl_eval=lambda _eq, s, _p: np.array([0.9e6]),
            emit=None,
        )

    # Non-finite current output must raise ValueError
    zero_er_nan = SimpleNamespace(
        surfaces=np.array([0.25]),
        current_profiles=lambda s, r: (np.array([0.25]), np.zeros(1), np.array([np.nan])),
    )
    ambipolar_ok = SimpleNamespace(
        surfaces=np.array([0.25]),
        unconverged=0,
        roots=lambda s, r: (np.array([-1.5]), np.array([-2.0e-5]), np.zeros(1)),
        current_profiles=lambda s, r, roots=None: (
            np.array([0.25]),
            np.zeros(1),
            np.array([1.1e6]),
        ),
    )
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_ambipolar_bootstrap(
            eq,
            zero_er_nan,
            ambipolar_ok,
            profiles=None,
            redl_eval=lambda _eq, s, _p: np.array([0.9e6]),
            emit=None,
        )


def test_cross_code_gate_fails_on_nan_and_zero_reference_denominator() -> None:
    import numpy as np

    from dkx.monoenergetic import (
        CrossCodeRow,
        cross_code_gate_passed,
        format_cross_code_table,
    )

    passed, max_err = cross_code_gate_passed([0.01, np.nan], gate=0.02)
    assert passed is False
    assert np.isnan(max_err)

    rows = [
        CrossCodeRow(case="caseA", coefficient="D11*", dkx=1.01, reference=1.0, converted=1.0),
        CrossCodeRow(case="caseB", coefficient="D31*", dkx=0.5, reference=0.0, converted=0.0),
    ]
    lines, errors = format_cross_code_table(rows, gate=0.02)
    assert lines[0].endswith("ok")
    assert lines[1].endswith("FAIL")
    assert np.isnan(errors[1])
    gate_ok, worst = cross_code_gate_passed(errors, gate=0.02)
    assert gate_ok is False
    assert np.isnan(worst)
