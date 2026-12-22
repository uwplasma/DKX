from __future__ import annotations

import os
from pathlib import Path
import sys

try:
    import tomllib  # noqa: F401
except ModuleNotFoundError:  # Python 3.10: the tests read TOML through the backport
    import tomli

    sys.modules["tomllib"] = tomli

os.environ.setdefault("JAX_ENABLE_X64", "True")
from jax import config as jax_config

import pytest

jax_config.update("jax_enable_x64", True)
# VMEX's host solve runs JAX inside a callback and can deadlock with asynchronous dispatch.
# JAX reads this setting once, at its first operation, so it belongs here and not in a test.
jax_config.update("jax_cpu_enable_async_dispatch", False)


def _ensure_reference_goldens() -> None:
    """Materialise the lzma-compressed Fortran goldens before any test reads them.

    The heavy ``tests/ref`` binaries are committed only as ``*.xz`` (see
    ``tests/_golden_cache.py``); decompress them into place on session start so
    parity tests read byte-identical fixtures from a lightweight checkout.
    """

    import importlib.util

    helper = Path(__file__).resolve().parent / "_golden_cache.py"
    spec = importlib.util.spec_from_file_location("_sfincs_golden_cache", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ensure_decompressed()


def pytest_configure() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))
    os.environ.setdefault("DKX_FORTRAN_STDOUT", "0")
    _ensure_reference_goldens()


@pytest.fixture(autouse=True, scope="module")
def _release_compiled_programs():
    """Drop compiled programs after each module.

    On Linux every compiled CPU executable keeps its memory mappings, and a
    serial run of a few physics modules reaches the kernel's
    ``vm.max_map_count`` (65,530), after which LLVM aborts with "cannot
    allocate memory" at a few GB resident.
    """
    yield
    if sys.platform.startswith("linux"):
        import gc

        import jax

        jax.clear_caches()
        gc.collect()


@pytest.fixture(autouse=True)
def _restore_dkx_environment():
    """Prevent solver-policy environment overrides from leaking across tests."""

    prefix = "DKX_"
    before = {key: value for key, value in os.environ.items() if key.startswith(prefix)}
    yield
    for key in [key for key in os.environ if key.startswith(prefix) and key not in before]:
        os.environ.pop(key, None)
    for key, value in before.items():
        os.environ[key] = value


@pytest.fixture(autouse=True)
def _fixed_available_memory(monkeypatch):
    """Pin the memory the dense-route guard sees: it reads *available* memory, so on a loaded host the
    triangle and tier-2 tests were routed off the dense bands (6 failures at 0 GB free).
    Tests of the guard itself patch it again."""

    monkeypatch.setattr("dkx.coarse_precond._available_memory_bytes", lambda: 64e9)
