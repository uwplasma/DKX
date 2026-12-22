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
import re
import socket
from pathlib import Path
from unittest.mock import Mock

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
                    "Compile cache:", "GPU stack:", "Environment set by you:",
                    "Environment set by DKX and JAX at startup:", "What auto chooses here:", "batched scans:",
                    "CPU threads:", "memory:", "Self-test", "Status: no blocking problem found."):
        assert section in out, section
    # Older jax (0.6.2) names the CPU device TFRT_CPU_0, current releases cpu:0.
    assert re.search(r"(cpu:0|TFRT_CPU_0): ok, gradient matches a central difference", out)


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
    assert deck["fokker_planck"] is False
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
                   "a second process on the same GPU", "XLA_PYTHON_CLIENT_PREALLOCATE=false", "not writable"):
        assert phrase in text, phrase


def test_doctor_and_every_install_command_exclude_the_jax_releases_that_can_hang(report) -> None:
    fake = copy.deepcopy(report)
    for version, warned in (("0.9.2", False), ("0.10.0", True), ("0.10.2", True), ("0.11.0", True), ("0.11.1", False)):
        fake["packages"]["jax"] = version
        assert ("can hang on the CPU" in "\n".join(doctor._warnings(fake))) is warned, version
    requirement = re.search(r'"jax(>=[^"]*)"', (REPO / "pyproject.toml").read_text(encoding="utf-8"))[1]
    excluded = [part for part in requirement.split(",") if part.startswith("!=")]
    files = [REPO / "README.md", *(REPO / "docs").rglob("*.md"), *(REPO / "src" / "dkx").rglob("*.py")]
    commands = [line for f in files for line in re.findall(r"pip install.*\bjax\b.*", f.read_text(encoding="utf-8"))]
    assert excluded and len(commands) >= 5
    for line in commands:
        assert all(part in line for part in excluded), line


def test_a_gpu_hidden_on_purpose_gets_no_reinstall_advice(monkeypatch, report) -> None:
    """``CUDA_VISIBLE_DEVICES=`` or ``JAX_PLATFORMS=cpu`` on a GPU node is a choice, not a CPU-only jaxlib."""
    fake = copy.deepcopy(report)
    fake["backend"] = "cpu"
    fake["gpu_stack"] = {**fake["gpu_stack"], "driver": None, "cuda_plugins": {}}
    monkeypatch.setattr(doctor.os.path, "exists", lambda path: path.startswith("/dev/nvidia"))
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    text = "\n".join(doctor._warnings(fake))
    assert "CUDA_VISIBLE_DEVICES=''" in text and "install" not in text
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert "jax[cuda12]" in "\n".join(doctor._warnings(fake))


def test_a_deck_larger_than_the_free_memory_is_warned_about(monkeypatch, report) -> None:
    """An HSX deck estimated at 78 GiB on a host with 10 GiB free printed nothing; unknown free memory stays silent."""
    import jax

    cpu = Mock(platform="cpu")
    monkeypatch.setattr(jax, "local_devices", lambda: [cpu])
    monkeypatch.setattr(doctor, "_deck_route", lambda path, chunk, *, device: {"peak_estimate_bytes": 78 * doctor._GIB})
    fake = copy.deepcopy(report)
    fake["machine"]["ram_available_bytes"] = 10 * doctor._GIB
    fake["auto"] = doctor._auto(fake["machine"], fake["devices"], "hsx.namelist")
    assert "78.00 GiB exceeds the 10.00 GiB free on the host" in "\n".join(doctor._warnings(fake))
    fake["machine"]["ram_available_bytes"] = None
    fake["auto"] = doctor._auto(fake["machine"], fake["devices"], "hsx.namelist")
    assert fake["auto"]["deck"]["free_bytes"] is None and "exceeds" not in "\n".join(doctor._warnings(fake))
    gpu = [{"id": "cuda:0", "kind": "A4000", "bytes_limit": 16 * doctor._GIB, "pool_bytes": None,
            "bytes_in_use": 6 * doctor._GIB}]
    gpu.append({**gpu[0], "id": "cuda:1", "bytes_in_use": 8 * doctor._GIB})
    assert doctor._free_memory("gpu", fake["machine"], gpu, "cuda:1") == ("cuda:1", 8 * doctor._GIB)


@pytest.mark.parametrize(
    ("flags", "level"),
    [
        ("", "default"),
        ('--xla_dump_to="/tmp/--xla_gpu_autotune_level=0 path"', "default"),
        ("--xla_gpu_autotune_level=0 --xla_gpu_autotune_level=2", 2),
        ('--xla_gpu_autotune_level=2 --xla_gpu_autotune_level="0"', 0),
        ("--xla_gpu_autotune_level 0", None),
        ('--xla_gpu_autotune_level="0', None),
        ("flags.txt", None),
    ],
)
def test_doctor_reads_inline_gpu_autotune_level(flags, level) -> None:
    assert doctor._gpu_autotune_level(flags) == level


@pytest.mark.parametrize(
    ("backend", "kind", "deck_changes", "level", "warns"),
    [
        ("gpu", "NVIDIA A100-SXM4-40GB", {}, "default", True),
        ("cpu", "NVIDIA A100-SXM4-40GB", {}, "default", False),
        ("gpu", "NVIDIA RTX A1000", {}, "default", False),
        ("gpu", None, {}, "default", False),
        ("gpu", "NVIDIA A100-SXM4-40GB", None, "default", False),
        ("gpu", "NVIDIA A100-SXM4-40GB", {"fokker_planck": False}, "default", False),
        ("gpu", "NVIDIA A100-SXM4-40GB", {"preconditioner": "coarse"}, "default", False),
        ("gpu", "NVIDIA A100-SXM4-40GB", {"route": "block_tridiagonal"}, "default", False),
        ("gpu", "NVIDIA A100-SXM4-40GB", {"requested_method": "direct"}, "default", False),
        ("gpu", "NVIDIA A100-SXM4-40GB", {}, 0, False),
        ("gpu", "NVIDIA A100-SXM4-40GB", {}, None, False),
    ],
)
def test_doctor_limits_autotune_advice_to_the_reported_route(backend, kind, deck_changes, level, warns) -> None:
    deck = None if deck_changes is None else {
        "fokker_planck": True, "route": "gmres", "preconditioner": "coupled",
        "requested_method": "auto", "runs_on": "cuda:1", **deck_changes,
    }
    report = {
        "backend": backend,
        "devices": [{"id": "cuda:0", "kind": "NVIDIA A100-SXM4-40GB"}, {"id": "cuda:1", "kind": kind}],
        "gpu_stack": {"driver": "550.54.14", "cuda_plugins": {}, "autotune_level": level},
        "environment": {"variables": {}, "slurm": {}},
        "machine": {"cgroup_cpus": None, "cores_granted": 1},
        "auto": {"scan_devices_refused": None, "xla_threads": None, "deck": deck},
        "packages": {},
        "compile_cache": {"path": None},
    }
    text = "\n".join(doctor._warnings(report))
    assert ("--xla_gpu_autotune_level=0" in text) is warns
    if warns:
        assert "If your solve fails during autotune profiling" in text


def test_doctor_reads_the_cuda_plugin_and_the_driver_or_says_unknown(monkeypatch) -> None:
    from importlib import metadata

    monkeypatch.setattr(doctor, "_run", lambda cmd: "550.54.14\n" if cmd[0] == "nvidia-smi" else "")
    monkeypatch.setattr(metadata, "version", lambda name: "0.6.2" if name == "jax-cuda12-plugin"
                        else (_ for _ in ()).throw(metadata.PackageNotFoundError(name)))
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")
    assert doctor._gpu_stack() == {"driver": "550.54.14", "cuda_plugins": {"jax-cuda12-plugin": "0.6.2"},
                                   "gpu_repeatable": True, "autotune_level": "default"}
    monkeypatch.setattr(doctor, "_run", lambda cmd: "NVIDIA-SMI has failed because it couldn't communicate")
    monkeypatch.setattr(doctor, "_read", lambda path: "NVRM version: NVIDIA UNIX x86_64 Kernel Module  535.183.01  Sun"
                        if path == "/proc/driver/nvidia/version" else "")
    assert doctor._gpu_stack()["driver"] == "535.183.01"
    monkeypatch.setattr(doctor, "_read", lambda path: "")
    assert doctor._gpu_stack()["driver"] is None


def test_doctor_formats_the_gpu_autotune_level(report) -> None:
    fake = {**report, "backend": "gpu"}
    for level in ("default", 0, None):
        fake["gpu_stack"] = {**report["gpu_stack"], "autotune_level": level}
        expected = "unknown" if level is None else level
        assert f"GPU autotune level (XLA_FLAGS): {expected}" in doctor.format_report(fake)


def test_a_cpu_only_jaxlib_next_to_an_nvidia_driver_is_named(monkeypatch, report) -> None:
    """Driver present, no GPU device, no CUDA plugin: the jaxlib is CPU-only; with a plugin it is a mismatch."""
    fake = copy.deepcopy(report)
    fake["backend"] = "cpu"
    fake["gpu_stack"] = {"driver": "550.54.14", "cuda_plugins": {}}
    monkeypatch.setattr(doctor.os.path, "exists", lambda path: False)
    for name in ("CUDA_VISIBLE_DEVICES", "JAX_PLATFORMS"):
        monkeypatch.delenv(name, raising=False)
    text = "\n".join(doctor._warnings(fake))
    assert "driver 550.54.14" in text and "CPU-only jaxlib" in text and "jax[cuda12]" in text
    fake["gpu_stack"]["cuda_plugins"] = {"jax-cuda12-plugin": "0.6.2"}
    text = "\n".join(doctor._warnings(fake))
    assert "jax-cuda12-plugin 0.6.2" in text and "CPU-only" not in text and "pip install" not in text


def test_doctor_names_dkx_devices_and_what_auto_takes(monkeypatch, report) -> None:
    """DKX_DEVICES caps the devices ``auto`` takes; a value the resolver refuses is reported, not raised."""
    monkeypatch.setenv("DKX_DEVICES", "1")
    auto = doctor._auto(report["machine"], report["devices"], None)
    assert "DKX_DEVICES=1" in auto["scan_devices_why"]
    import dkx.batch

    def refuse(devices, batch):
        raise ValueError("DKX_DEVICES='0': give a positive number of devices.")

    monkeypatch.setattr(dkx.batch, "_resolve_devices", refuse)
    fake = copy.deepcopy(report)
    fake["auto"] = doctor._auto(report["machine"], report["devices"], None)
    assert "give a positive number" in "\n".join(doctor._warnings(fake))


def test_doctor_separates_the_users_variables_from_the_ones_dkx_sets(monkeypatch, report) -> None:
    """A variable added or changed after ``configure()`` read the environment is not the user's."""
    from dkx import runtime

    monkeypatch.setattr(runtime, "_ENV_AT_START", {"DKX_CORES": "4", "NPROC": "16"})
    for name, value in {"DKX_CORES": "4", "NPROC": "4", "_DKX_NPROC_DEFAULTED": "1",
                        "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}.items():
        monkeypatch.setenv(name, value)
    env = doctor._environment()
    assert "DKX_CORES" not in env["set_at_startup"]
    assert {"NPROC", "_DKX_NPROC_DEFAULTED", "XLA_PYTHON_CLIENT_PREALLOCATE"} <= set(env["set_at_startup"])
    text = doctor.format_report({**report, "environment": env})
    users, ours = text.split("Environment set by you:")[1].split("Environment set by DKX and JAX at startup:")
    assert "DKX_CORES=4" in users and "NPROC" not in users and "_DKX_NPROC_DEFAULTED=1" in ours


def test_doctor_accepts_table_as_the_text_format(cached, capsys) -> None:
    """``--format table`` was the default before the report became labelled text; old scripts keep working."""
    assert cli.main(["doctor", "--format", "table"]) == 0
    assert "What auto chooses here:" in capsys.readouterr().out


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
    monkeypatch.setattr(metadata, "version", lambda name: "0.39.0" if name == "solvax" else "1")
    assert ("fail", "solvax", "0.39.0 is below the 0.40.0 floor") in doctor.checks()
    monkeypatch.setattr(metadata, "version", lambda name: "0.40.0" if name == "solvax" else "1")
    assert ("ok", "solvax", "0.40.0") in doctor.checks()
    monkeypatch.setattr(metadata, "version", lambda name: (_ for _ in ()).throw(metadata.PackageNotFoundError(name)))
    assert ("fail", "solvax", "missing; every canonical solve needs it") in doctor.checks()


def test_template_prints_the_commented_toml(capsys) -> None:
    assert cli.main(["template", "--format", "toml"]) == 0
    assert capsys.readouterr().out.startswith("#")
