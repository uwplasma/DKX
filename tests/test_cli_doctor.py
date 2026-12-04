"""Tests for ``dkx doctor`` and the subcommand dispatch it exposed.

``doctor`` is pasted into support requests, so its contract is the sections a
resource problem is debugged from, a working self-test with zero GPUs, no
personal data, and an exit status that is non-zero only on a blocking problem:
float64 quietly off, a solvax below the floor, or a solve that does not
reproduce its own gradient.
"""

from __future__ import annotations

import copy
import getpass
import json
import os
import socket
from pathlib import Path

import pytest

from dkx import cli, doctor

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def report() -> dict:
    """One real report (the self-test solves); the CLI tests reuse it."""
    return doctor.collect()


@pytest.fixture
def cached(monkeypatch, report):
    monkeypatch.setattr(doctor, "collect", lambda deck=None: report)
    return report


def test_doctor_prints_every_section_and_exits_zero_without_a_gpu(cached, capsys) -> None:
    """The support contract: the sections a resource problem is debugged from are all there."""
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    for section in ("Python:", "CPU:", "RAM:", "Packages:", "JAX backend:", "JAX devices:",
                    "Compile cache:", "Environment:", "What auto chooses here:", "batched scans:",
                    "CPU threads:", "memory:", "Self-test", "Status: no blocking problem found."):
        assert section in out, section
    assert "cpu:0: ok, gradient matches a central difference" in out


def test_doctor_json_is_machine_readable(cached, capsys) -> None:
    assert cli.main(["doctor", "--format", "json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert {"checks", "machine", "devices", "compile_cache", "environment", "auto", "self_test",
            "warnings"} <= set(report)
    assert report["checks"]["float64"] == {"status": "ok", "detail": "active"}
    assert report["machine"]["cores_granted"] >= 1 and report["machine"]["ram_total_bytes"] > 0
    assert report["auto"]["scan_devices"] and report["auto"]["batch_budget_bytes"] > 0
    assert all(t["ok"] and t["gradient_vs_fd"] < 1e-5 for t in report["self_test"])


def test_doctor_output_names_no_home_user_or_host(monkeypatch, cached, capsys) -> None:
    """A pasted report must not carry the home path, the user name or the host name."""
    home, user, host = os.path.expanduser("~"), getpass.getuser(), socket.gethostname()
    cached["environment"]["variables"]["DKX_DATA_DIR"] = f"{home}/data/{user}@{host}"
    for fmt in ("text", "json"):
        assert cli.main(["doctor", "--format", fmt]) == 0
        out = capsys.readouterr().out
        assert "~/data/<user>@<host>" in out
        assert home not in out and user not in out and host.split(".")[0] not in out


def test_doctor_routes_a_named_deck() -> None:
    from dkx.batch import auto_chunk_size

    deck = doctor._deck_route(str(REPO / "examples/tutorials/03_sfincs_namelist.namelist"), auto_chunk_size)
    assert deck["unknowns"] == 22890 and deck["route"] == "block_tridiagonal_truncated"
    assert 1 <= deck["chunk_for_32_points"] <= 32 and deck["peak_estimate_bytes"] > 0
    assert "error" in doctor._deck_route(str(REPO / "missing.namelist"), auto_chunk_size)


def test_doctor_warns_about_the_known_traps(report) -> None:
    fake = copy.deepcopy(report)
    fake["devices"] = [{"id": "cuda:0", "kind": "A100", "bytes_limit": 1, "pool_bytes": None, "bytes_in_use": 0}]
    fake["environment"] = {"variables": {"DKX_DISTRIBUTED": "1"}, "slurm": {"SLURM_GPUS_ON_NODE": "4"}}
    fake["auto"]["xla_threads"] = 10 * fake["machine"]["cores_granted"]
    fake["machine"]["cgroup_cpus"] = None
    fake["packages"]["jax"] = "0.6.2"
    fake["compile_cache"] = {"path": "/x", "bytes": 0, "files": 0, "writable": False}
    text = "\n".join(doctor._warnings(fake))
    for phrase in ("sees 1 of the node's 4", "--gpu-bind=none", "oversubscribe", "jax-ml/jax#33479",
                   "XLA_PYTHON_CLIENT_PREALLOCATE=false", "not writable"):
        assert phrase in text, phrase


def test_a_gpu_hidden_on_purpose_gets_no_reinstall_advice(monkeypatch, report) -> None:
    """``CUDA_VISIBLE_DEVICES=`` or ``JAX_PLATFORMS=cpu`` on a GPU node is a choice, not a CPU-only jaxlib."""
    fake = copy.deepcopy(report)
    fake["backend"] = "cpu"
    monkeypatch.setattr(doctor.os.path, "exists", lambda path: path.startswith("/dev/nvidia"))
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    text = "\n".join(doctor._warnings(fake))
    assert "CUDA_VISIBLE_DEVICES=''" in text and "install" not in text
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert "jax[cuda12]" in "\n".join(doctor._warnings(fake))


def test_python_warnings_raised_while_checking_go_into_the_report(monkeypatch, report) -> None:
    """JAX prints compilation-cache read errors with full paths; they belong in the masked report."""
    import warnings

    def noisy(deck):
        warnings.warn("Error reading persistent compilation cache entry\nsecond line", UserWarning)
        warnings.warn("Error reading persistent compilation cache entry\nsecond line", UserWarning)
        return copy.deepcopy(report)

    monkeypatch.setattr(doctor, "_collect", noisy)
    assert doctor.collect()["warnings"][-1] == (
        "raised while checking: Error reading persistent compilation cache entry")


def test_every_check_reports_a_known_status() -> None:
    rows = doctor.checks()
    assert {status for status, _, _ in rows} <= {"ok", "warn", "fail"}
    names = [name for _, name, _ in rows]
    assert len(names) == len(set(names)), f"duplicate check names: {names}"


def test_doctor_observes_float64_rather_than_trusting_the_environment() -> None:
    """The float64 row comes from an allocated array, not from ``JAX_ENABLE_X64``."""
    import jax.numpy as jnp

    status, _, detail = next(row for row in doctor.checks() if row[1] == "float64")
    observed = str(jnp.zeros(1, dtype=jnp.float64).dtype)
    assert (status, detail) == (("ok", "active") if observed == "float64"
                                else ("fail", f"arrays materialize as {observed}; results will be wrong"))


def test_a_failing_check_or_self_test_makes_doctor_exit_non_zero(monkeypatch, report, capsys) -> None:
    """Exit status is the machine-readable half; a warning alone does not fail."""
    warned = copy.deepcopy(report)
    warned["checks"]["netCDF4"] = {"status": "warn", "detail": "not installed"}
    monkeypatch.setattr(doctor, "collect", lambda deck=None: warned)
    assert cli.main(["doctor"]) == 0
    failed = copy.deepcopy(report)
    failed["checks"]["self-test cpu:0"] = {"status": "fail", "detail": "boom"}
    monkeypatch.setattr(doctor, "collect", lambda deck=None: failed)
    assert cli.main(["doctor"]) == 1
    assert "self-test cpu:0" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("command", sorted(cli._KNOWN_COMMANDS))
def test_a_registered_command_is_never_swallowed_as_a_file_path(command: str) -> None:
    """Regression: a subcommand missing from the dispatch set became a filename.

    ``dkx`` lets the namelist path be given with no command, which it
    implements by inserting ``write-output`` when the first token is not a
    known command. When ``doctor`` was added and the hand-kept command set was
    not updated, ``dkx doctor`` was read as ``dkx write-output doctor`` and
    died with ``FileNotFoundError: .../doctor`` -- a file the user never named.
    """
    assert cli._normalize_default_argv([command]) == [command]


def test_an_unknown_first_token_is_still_treated_as_a_namelist() -> None:
    """The implicit path is the reason the dispatch set exists; keep it working."""
    assert cli._normalize_default_argv(["input.namelist"])[0] == "write-output"


def test_doctor_names_each_way_an_install_can_be_broken(monkeypatch) -> None:
    """Missing distributions, an unparsable solvax version, and a dead JAX backend are each their own row."""
    import importlib.metadata as metadata

    import jax
    import jax.numpy as jnp

    def version(name: str) -> str:
        if name == "solvax":
            return "weird"
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "version", version)
    monkeypatch.setattr(metadata, "distribution", version)
    monkeypatch.setattr(jnp, "zeros", lambda *a, **k: 1 / 0)
    monkeypatch.setattr(jax, "devices", lambda: 1 / 0)
    rows = {name: (status, detail) for status, name, detail in doctor.checks()}
    assert rows["dkx"][0] == "warn" and rows["solvax"][0] == "warn" and "compared" in rows["solvax"][1]
    assert rows["jax"] == ("fail", "missing") and rows["h5py"] == ("warn", "not installed")
    assert rows["float64"][0] == "fail" and rows["devices"][0] == "fail"
    monkeypatch.setattr(metadata, "version", lambda name: "0.1.0" if name == "solvax" else "1")
    assert next(r for r in doctor.checks() if r[1] == "solvax")[0] == "fail"  # below the floor
    monkeypatch.setattr(metadata, "version", lambda name: (_ for _ in ()).throw(metadata.PackageNotFoundError(name)))
    assert ("fail", "solvax", "missing; every canonical solve needs it") in doctor.checks()


def test_template_prints_the_commented_toml(capsys) -> None:
    assert cli.main(["template", "--format", "toml"]) == 0
    assert capsys.readouterr().out.startswith("#")
