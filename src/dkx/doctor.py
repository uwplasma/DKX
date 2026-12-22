"""``dkx doctor``: the machine, what DKX chooses on it, and whether a solve works.

The report is written to be pasted into a support request. It states what the
process observes, not what was requested: float64 from an allocated array, the
devices JAX enumerates, device memory from the backend, the cores this process
may run on (affinity and cgroup quota, not the machine's count), and a tiny
solve with its gradient on the CPU and on every accelerator. The layout follows
``vmex --doctor``: labelled lines, a package table, then warnings and a status.

Nothing personal is printed: paths under the home directory read ``~``, and the
user and host names read ``<user>`` and ``<host>`` unless ``show_host`` is set.
Only a ``fail`` row (a missing required package, float64 off, no device, or a
self-test that does not reproduce its gradient) makes the command exit non-zero.
"""

from __future__ import annotations

import getpass
import json
import os
import platform
import re
import shlex
import socket
import subprocess
import sys
import time
import warnings
from importlib import metadata

_PYTHON_FLOOR = (3, 10)
#: pyproject's floor; older versions fail deep inside a solve, not at import.
_SOLVAX_FLOOR = (0, 40, 0)
_PACKAGES = (("jax", True), ("jaxlib", True), ("numpy", True), ("scipy", True), ("equinox", True),
             ("rich", True), ("h5py", False), ("netCDF4", False), ("matplotlib", False),
             ("booz_xform_jax", False))
_ENV_NAMES = ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "NPROC", "OMP_NUM_THREADS",
              "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
_SLURM_NAMES = ("SLURM_JOB_ID", "SLURM_JOB_NUM_NODES", "SLURM_NTASKS", "SLURM_NTASKS_PER_NODE",
                "SLURM_STEP_NUM_TASKS", "SLURM_PROCID", "SLURM_LOCALID", "SLURM_CPUS_PER_TASK",
                "SLURM_GPUS_ON_NODE", "SLURM_GPUS_PER_TASK", "SLURM_GPUS_PER_NODE")
_GIB = 2.0**30


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _read(path: str) -> str:
    try:
        with open(path, encoding="ascii", errors="replace") as handle:
            return handle.read()
    except OSError:
        return ""


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(".")[:3])


def _install_kind() -> tuple[str, str]:
    """``(version, kind)``: a wheel, an editable install, or a source checkout."""
    try:
        dist = metadata.distribution("dkx")
    except metadata.PackageNotFoundError:
        return "", "source checkout, not installed"
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    return dist.version, ("editable install" if direct.get("dir_info", {}).get("editable") else "installed")


def checks() -> list[tuple[str, str, str]]:
    """One ``(status, name, detail)`` row per install check; status ``ok``, ``warn`` or ``fail``.

    Every row is observed: ``JAX_ENABLE_X64`` in the environment is not evidence
    that float64 is active, because a backend initialised by an earlier import
    ignores it, so the float64 row allocates an array and reads its dtype.
    """
    rows: list[tuple[str, str, str]] = []
    py = ".".join(str(n) for n in sys.version_info[:3])
    floor = ".".join(map(str, _PYTHON_FLOOR))
    rows.append(("ok", "python", py) if sys.version_info >= _PYTHON_FLOOR
                else ("fail", "python", f"{py} is below the {floor} floor"))
    version, kind = _install_kind()
    rows.append(("ok", "dkx", f"{version} ({kind})") if version else ("warn", "dkx", kind))
    try:
        raw = metadata.version("solvax")
        rows.append(("ok", "solvax", raw) if _version_tuple(raw) >= _SOLVAX_FLOOR
                    else ("fail", "solvax", f"{raw} is below the {'.'.join(map(str, _SOLVAX_FLOOR))} floor"))
    except metadata.PackageNotFoundError:
        rows.append(("fail", "solvax", "missing; every canonical solve needs it"))
    except ValueError:
        rows.append(("warn", "solvax", f"{raw} could not be compared against the floor"))
    for name, required in _PACKAGES:
        try:
            rows.append(("ok", name, metadata.version(name)))
        except metadata.PackageNotFoundError:
            rows.append(("fail" if required else "warn", name, "missing" if required else "not installed"))
    try:
        import jax.numpy as jnp  # noqa: PLC0415

        with warnings.catch_warnings():  # the truncation warning is the finding itself
            warnings.simplefilter("ignore", UserWarning)
            dtype = str(jnp.zeros(1, dtype=jnp.float64).dtype)
        rows.append(("ok", "float64", "active") if dtype == "float64"
                    else ("fail", "float64", f"arrays materialize as {dtype}; results will be wrong"))
    except Exception as exc:  # noqa: BLE001 - any backend failure is the finding
        rows.append(("fail", "float64", f"could not allocate a JAX array: {exc}"))
    try:
        import jax  # noqa: PLC0415

        devices = jax.devices()
        rows.append(("ok", "devices", f"{len(devices)} x {','.join(sorted({d.platform for d in devices}))}"))
    except Exception as exc:  # noqa: BLE001
        rows.append(("fail", "devices", f"JAX enumerated no devices: {exc}"))
    return rows


def _machine() -> dict:
    """CPU model and cores (physical, logical, granted to this process), RAM, cgroup limits."""
    from .coarse_precond import _available_memory_bytes, _host_memory_bytes  # noqa: PLC0415

    logical = os.cpu_count() or 1
    try:
        granted = len(os.sched_getaffinity(0))
    except AttributeError:  # macOS has no affinity call
        granted = logical
    if sys.platform == "darwin":
        model = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        physical = int(_run(["sysctl", "-n", "hw.physicalcpu"]) or 0) or None
    else:
        info = _read("/proc/cpuinfo")
        model = next((ln.split(":", 1)[1].strip() for ln in info.splitlines() if ln.startswith("model name")), "")
        cores = {tuple(ln.split(":", 1)[1].strip() for ln in block.splitlines()
                       if ln.startswith(("physical id", "core id"))) for block in info.split("\n\n")}
        physical = len(cores - {()}) or None
    quota = _read("/sys/fs/cgroup/cpu.max").split()
    cgroup_cpus = float(quota[0]) / float(quota[1]) if len(quota) == 2 and quota[0] != "max" else None
    mem_max = _read("/sys/fs/cgroup/memory.max").strip()
    return {
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "cpu_model": model or platform.processor() or "unknown",
        "cores_physical": physical, "cores_logical": logical, "cores_granted": granted,
        "cgroup_cpus": cgroup_cpus,
        "ram_total_bytes": _host_memory_bytes(), "ram_available_bytes": _available_memory_bytes(),
        "cgroup_memory_bytes": int(mem_max) if mem_max.isdigit() else None,
    }


def _devices() -> list[dict]:
    import jax  # noqa: PLC0415

    rows = []
    for dev in jax.devices():
        try:
            stats = dev.memory_stats() or {}
        except Exception:  # noqa: BLE001 - backends without memory statistics
            stats = {}
        rows.append({"id": str(dev), "kind": getattr(dev, "device_kind", dev.platform),
                     **{key: stats.get(key) for key in ("bytes_limit", "pool_bytes", "bytes_in_use")}})
    return rows


_CUDA_PLUGINS = ("jax-cuda12-plugin", "jax-cuda12-pjrt", "jax-cuda13-plugin", "jax-cuda13-pjrt")


def _gpu_autotune_level(flags: str) -> int | str | None:
    """Read an inline setting, with None for flags whose level is unknown."""
    if flags.strip() and not flags.lstrip().startswith("--"):
        return None  # XLA_FLAGS can name a flag file.
    name = "--xla_gpu_autotune_level"
    try:
        for flag in reversed(shlex.split(flags)):
            option, _, value = flag.partition("=")
            if option == name:
                return int(value) if re.fullmatch(r"[+-]?[0-9]+", value) else None
    except ValueError:
        return None
    return "default"


def _gpu_stack() -> dict:
    """The NVIDIA driver version (``None`` when neither ``nvidia-smi`` nor the kernel module answers) and the
    installed JAX CUDA plugin distributions."""
    driver = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).split("\n")[0].strip()
    if not re.fullmatch(r"\d+(\.\d+)+", driver):
        found = re.search(r"Kernel Module\s+(\d+(?:\.\d+)+)", _read("/proc/driver/nvidia/version"))
        driver = found.group(1) if found else None
    plugins = {}
    for name in _CUDA_PLUGINS:
        try:
            plugins[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    flags = os.environ.get("XLA_FLAGS", "")
    # Fresh GPU compiles autotune their kernels, so repeated runs can differ at the solve tolerance.
    level = _gpu_autotune_level(flags)
    repeatable = level == 0 or "--xla_gpu_deterministic_ops=true" in flags
    return {"driver": driver, "cuda_plugins": plugins, "gpu_repeatable": repeatable, "autotune_level": level}


def _compile_cache() -> dict:
    import jax  # noqa: PLC0415

    path = jax.config.jax_compilation_cache_dir or os.environ.get("JAX_COMPILATION_CACHE_DIR", "")
    if not path:
        return {"path": None, "bytes": 0, "files": 0, "writable": False}
    size = files = 0
    for root, _, names in os.walk(path):
        for name in names:
            try:
                size += os.path.getsize(os.path.join(root, name))
                files += 1
            except OSError:
                pass
    return {"path": path, "bytes": size, "files": files, "writable": os.access(path, os.W_OK)}


def _environment() -> dict:
    """The relevant variables, and which were set at startup: added or changed since ``configure()`` first
    read the environment (by DKX, or by JAX on import), or a DKX marker a re-exec carries over (``_DKX_*``,
    ``DKX_CLI_BOOTSTRAPPED``)."""
    from .runtime import _ENV_AT_START  # noqa: PLC0415

    names = sorted(k for k in os.environ if k.startswith(("DKX_", "_DKX_", "XLA_", "JAX_", "TF_CPP_")))
    env = {k: os.environ[k] for k in (*names, *_ENV_NAMES) if k in os.environ}
    start = os.environ if _ENV_AT_START is None else _ENV_AT_START
    ours = [k for k in env if start.get(k) != env[k] or k.startswith("_DKX_") or k == "DKX_CLI_BOOTSTRAPPED"]
    slurm = {k: os.environ[k] for k in _SLURM_NAMES if k in os.environ}
    return {"variables": env, "set_at_startup": ours, "slurm": slurm}


def _auto(machine: dict, devices: list[dict], deck: str | None) -> dict:
    """What ``auto`` resolves to here: batched-scan devices, threads, memory budgets, and a deck's route."""
    import jax  # noqa: PLC0415

    from .batch import _resolve_devices, auto_chunk_size, resolve_memory_budget_bytes  # noqa: PLC0415
    from .structured_direct import _tier1_budget_bytes  # noqa: PLC0415

    local = jax.local_devices()
    limit = os.environ.get("DKX_DEVICES", "").strip()
    try:
        scan, refused = _resolve_devices("auto", len(local)), None
    except ValueError as exc:  # a DKX_DEVICES the resolver refuses
        scan, refused = None, str(exc)
    nproc = os.environ.get("NPROC")
    if os.environ.get("DKX_CORES", "").strip():
        why = f"DKX_CORES={os.environ['DKX_CORES']}"
    elif os.environ.get("_DKX_NPROC_DEFAULTED"):
        why = f"default min(8, {machine['cores_granted']} granted cores)"
    else:
        why = "NPROC set in the environment" if nproc else "XLA sizes its own pool"
    out = {
        "scan_devices": [str(d) for d in scan] if scan else [str(local[0])],
        "scan_devices_why": f"{len(scan) if scan else 1} of {len(local)} local {local[0].platform} device(s)"
                            + (f", DKX_DEVICES={limit}" if limit else ""),
        "scan_devices_refused": refused,
        "xla_threads": int(nproc) if nproc and nproc.isdigit() else None, "xla_threads_why": why,
        "blas_threads": os.environ.get("OMP_NUM_THREADS"),
        "batch_budget_bytes": resolve_memory_budget_bytes(),
        "direct_budget_bytes": _tier1_budget_bytes(None)[0],
        "preallocate": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "JAX default (true)"),
        "mem_fraction": os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION", "JAX default (0.75)"),
    }
    if deck:
        out["deck"] = _deck_route(deck, auto_chunk_size, device=local[0])
        out["deck"]["runs_on"], out["deck"]["free_bytes"] = _free_memory(
            local[0].platform, machine, devices, str(local[0]),
        )
    return out


def _free_memory(platform: str, machine: dict, devices: list[dict], device_id: str) -> tuple[str, float | None]:
    """Report available RAM for the CPU or the selected accelerator's available allocator bytes."""
    if platform == "cpu":
        return "the host", machine["ram_available_bytes"]
    device = next((row for row in devices if row["id"] == device_id), None)
    if device is None or device["bytes_limit"] is None:
        return device_id, None
    return device_id, device["bytes_limit"] - (device["bytes_in_use"] or 0)


def _deck_route(path: str, auto_chunk_size, *, device=None) -> dict:
    from .solve import _auto_route_structural, auto_solve_peak_memory_bytes  # noqa: PLC0415
    from .solve_krylov import _auto_preconditioner  # noqa: PLC0415

    try:
        method = "auto"
        if path.endswith((".toml", ".json")):
            from .api import prepare_er_scan  # noqa: PLC0415
            from .config import Case  # noqa: PLC0415

            problem = prepare_er_scan(Case.from_file(path))
            op, method = problem.operator, problem.solve_method
        else:
            from .namelist import read_sfincs_input  # noqa: PLC0415
            from .operator_build import kinetic_operator_from_namelist  # noqa: PLC0415

            op = kinetic_operator_from_namelist(read_sfincs_input(path))
        route = _auto_route_structural(op)
        return {
            "unknowns": int(op.total_size), "shape": list(op.f_shape), "route": route,
            "preconditioner": _auto_preconditioner(op, None, device=device) if route == "gmres" else None,
            "fokker_planck": op.fp is not None, "requested_method": method,
            "peak_estimate_bytes": float(auto_solve_peak_memory_bytes(op)),
            "chunk_for_32_points": auto_chunk_size(op, 32),
        }
    except Exception as exc:  # noqa: BLE001 - an unreadable deck is reported, not raised
        return {"error": f"{type(exc).__name__}: {exc}"}


def _self_test() -> list[dict]:
    """A 2-point tokamak E_r scan and its gradient on the CPU and on each accelerator.

    The gradient of the summed bootstrap current is checked against a central
    difference; a mismatch above 1e-5 relative, or any exception, is a failure.
    """
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    from .api import batched_er_scan, prepare_er_scan  # noqa: PLC0415
    from .config import Case  # noqa: PLC0415

    case = Case.from_mapping({
        "name": "doctor", "run": {"workflow": "profile", "progress": False},
        "geometry": {"format": "analytic", "file": "tokamak", "surfaces": [0.2, 0.3]},
        "species": [{"name": "deuterium", "charge": 1, "mass_amu": 2.014,
                     "density_m3": [8.0e19, 7.0e19], "temperature_keV": [1.0, 0.8]}],
        "physics": {"model": "full_local", "collisions": "pitch_angle_scattering",
                    "magnetic_drifts": "dkes", "phi1": "off"},
        "electric_field": {"mode": "prescribed", "value_kV_m": 0.0},
        "resolution": {"theta": 5, "zeta": 1, "pitch": 4, "speed": 3},
        "solver": {"method": "auto", "relative_tolerance": 1e-10},
    })
    try:
        cpu = jax.devices("cpu")[:1]
    except RuntimeError:  # JAX_PLATFORMS without the CPU
        cpu = []
    targets = cpu + [d for d in jax.devices() if d.platform != "cpu"]
    results = []
    for dev in targets:
        try:
            with jax.default_device(dev):
                problem = prepare_er_scan(case)

                def current(er, problem=problem):
                    return jnp.sum(batched_er_scan(problem, er, differentiable=True, devices=None)
                                   .moments["FSABjHat"])

                fn = jax.jit(jax.value_and_grad(current))
                er, step = jnp.array([0.1, 0.3]), jnp.array([1e-4, 0.0])
                start = time.perf_counter()
                _, grad = jax.block_until_ready(fn(er))
                first = time.perf_counter() - start
                start = time.perf_counter()
                plus, _ = jax.block_until_ready(fn(er + step))
                repeat = time.perf_counter() - start
                minus, _ = fn(er - step)
                fd = float(plus - minus) / 2e-4
                err = abs(float(grad[0]) - fd) / max(abs(fd), 1e-300)
            results.append({"device": str(dev), "ok": bool(err < 1e-5), "gradient_vs_fd": err,
                            "first_s": first, "repeat_s": repeat})
        except Exception as exc:  # noqa: BLE001 - the failure is the finding
            results.append({"device": str(dev), "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return results


def _warnings(report: dict) -> list[str]:
    """Plain-language warnings for the traps that cost users time."""
    out = []
    m, auto, env = report["machine"], report["auto"], report["environment"]["variables"]
    slurm = report["environment"]["slurm"]
    backend = report["backend"]
    stack = report["gpu_stack"]
    nvidia = stack["driver"] or any(map(os.path.exists, ("/dev/nvidia0", "/dev/nvidiactl", "/proc/driver/nvidia")))
    if backend == "cpu" and nvidia:
        gpu = f"An NVIDIA GPU is present (driver {stack['driver'] or 'version unknown'}) but JAX runs on the CPU"
        hidden = [f"{k}={os.environ[k]!r}" for k in ("CUDA_VISIBLE_DEVICES", "JAX_PLATFORMS") if k in os.environ]
        plugins = ", ".join(f"{k} {v}" for k, v in stack["cuda_plugins"].items())
        if hidden:  # the user chose the CPU; say how, do not advise a reinstall
            out.append(f"{gpu} because of {', '.join(hidden)}.")
        elif plugins:
            out.append(f"{gpu} although {plugins} is installed: check that it matches jaxlib "
                       f"{report['packages'].get('jaxlib', '?')} and the driver.")
        else:
            out.append(f"{gpu}: this is a CPU-only jaxlib with no CUDA plugin; install the CUDA build "
                       "(pip install -U dkx \"jax[cuda12]!=0.10.*,!=0.11.0.*\") in this environment.")
    gpus = sum(1 for d in report["devices"] if d["id"].split(":")[0] in ("cuda", "gpu", "rocm"))
    on_node = slurm.get("SLURM_GPUS_ON_NODE", "")
    if on_node.isdigit() and gpus and int(on_node) > gpus:
        if env.get("DKX_DISTRIBUTED", "").lower() in ("1", "true", "yes", "on"):
            out.append(f"This process sees {gpus} of the node's {on_node} GPUs: jax.distributed fails "
                       "under per-task GPU binding (--gpus-per-task=1); launch with --gpu-bind=none.")
        elif slurm.get("SLURM_NTASKS_PER_NODE", "1") == "1":
            out.append(f"This process sees {gpus} of the node's {on_node} GPUs and is the only task on "
                       "the node: a batched scan would use all of them without the binding "
                       "(--gpu-bind=none, or no CUDA_VISIBLE_DEVICES).")
    if auto["scan_devices_refused"]:
        out.append(f"Batched scans refuse to start: {auto['scan_devices_refused']}")
    deck = auto.get("deck") or {}
    if deck.get("free_bytes") is not None and deck.get("peak_estimate_bytes", 0) > deck["free_bytes"]:
        out.append(f"The deck's peak memory estimate of {_gib(deck['peak_estimate_bytes'])} exceeds the "
                   f"{_gib(deck['free_bytes'])} free on {deck['runs_on']}: the solve will swap or run out of "
                   "memory; free memory, use a larger machine or lower the resolution.")
    kind = next((d["kind"] or "" for d in report["devices"] if d["id"] == deck.get("runs_on")), "")
    if (backend in ("gpu", "cuda") and re.search(r"\bA100\b", kind)
            and deck.get("requested_method") in ("auto", "gmres")
            and deck.get("route") == "gmres" and deck.get("preconditioner") == "coupled"
            and deck.get("fokker_planck") and stack.get("autotune_level") not in (None, 0)):
        out.append("An HSX Fokker-Planck solve with the coupled preconditioner can fail during XLA autotune "
                   "profiling on A100. If your solve fails during autotune profiling, "
                   "set --xla_gpu_autotune_level=0 in XLA_FLAGS for that retry.")
    threads = auto["xla_threads"] or 0
    granted = m["cgroup_cpus"] or m["cores_granted"]
    if threads > granted:
        out.append(f"{threads} XLA threads on {granted:g} granted cores oversubscribe them; "
                   f"set DKX_CORES={int(granted)} or fewer.")
    jax_version = report["packages"].get("jax", "")
    try:
        if (0, 5, 0) <= _version_tuple(jax_version) < (0, 8, 2):
            out.append(f"jax {jax_version} constant-folds a gather of a jit-captured array to wrong values "
                       "on the CPU (jax-ml/jax#33479, fixed in 0.8.2); upgrade jax where possible.")
        if (0, 10, 0) <= _version_tuple(jax_version) < (0, 11, 1):
            out.append(f"jax {jax_version} can hang on the CPU in batched linear solves; install another "
                       "release (pip install -U \"jax!=0.10.*,!=0.11.0.*\", on an NVIDIA GPU "
                       "\"jax[cuda12]!=0.10.*,!=0.11.0.*\").")
    except ValueError:
        pass
    if gpus and env.get("XLA_PYTHON_CLIENT_PREALLOCATE", "true").lower() not in ("false", "0"):
        out.append("JAX preallocates 75% of each GPU at start, so a second process on the same GPU runs out "
                   "of memory: set XLA_PYTHON_CLIENT_PREALLOCATE=false (the dkx command does unless it is set).")
    cache = report["compile_cache"]
    if cache["path"] and not cache["writable"]:
        out.append("The compilation cache is not writable: every run compiles from scratch. "
                   "Set DKX_COMPILATION_CACHE_DIR to a writable directory.")
    return out


def collect(deck: str | None = None) -> dict:
    """The whole report as a JSON-ready dictionary (the input of :func:`format_report`).

    Python warnings raised meanwhile (a compilation-cache entry another process
    was writing, a deprecated option) are reported in it, not printed around it.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = _collect(deck)
    seen = {str(w.message).splitlines()[0] for w in caught}
    report["warnings"] += [f"raised while checking: {text}" for text in sorted(seen)]
    return report


def _collect(deck: str | None) -> dict:
    import jax  # noqa: PLC0415

    rows = checks()
    report = {
        "checks": {name: {"status": status, "detail": detail} for status, name, detail in rows},
        "python": sys.version.split()[0], "implementation": platform.python_implementation(),
        "packages": {name: detail.split(" (")[0] for _, name, detail in rows
                     if name not in ("python", "float64", "devices")},
        "machine": _machine(), "backend": jax.default_backend(), "devices": _devices(),
        "gpu_stack": _gpu_stack(), "compile_cache": _compile_cache(), "environment": _environment(),
    }
    report["auto"] = _auto(report["machine"], report["devices"], deck)
    report["self_test"] = _self_test()
    for item in report["self_test"]:
        if not item["ok"]:
            report["checks"][f"self-test {item['device']}"] = {
                "status": "fail", "detail": item.get("error", f"gradient off by {item.get('gradient_vs_fd')}")}
    report["warnings"] = _warnings(report)
    return report


def _gib(value) -> str:
    return "n/a" if value is None else f"{value / _GIB:.2f} GiB"


def format_report(r: dict) -> str:
    """Render :func:`collect`'s dictionary as the labelled text the command prints."""
    m, a, c = r["machine"], r["auto"], r["compile_cache"]
    cg = f", cgroup quota {m['cgroup_cpus']:g}" if m["cgroup_cpus"] else ""
    lines = [
        "dkx doctor", "----------------------------",
        f"DKX:         {r['checks']['dkx']['detail']}",
        f"Python:      {r['python']} ({r['implementation']})",
        f"Platform:    {m['platform']}",
        f"CPU:         {m['cpu_model']}; {m['cores_physical'] or '?'} physical, "
        f"{m['cores_logical']} logical, {m['cores_granted']} granted to this process{cg}",
        f"RAM:         {_gib(m['ram_total_bytes'])} total, {_gib(m['ram_available_bytes'])} available"
        + (f", cgroup limit {_gib(m['cgroup_memory_bytes'])}" if m["cgroup_memory_bytes"] else ""),
        "", "Packages:",
    ]
    width = max(len(name) for name in r["checks"])
    lines += [f"  {s:<4}  {name:<{width}}  {row['detail']}" for name, row in r["checks"].items()
              for s in [row["status"]]]
    lines += ["", f"JAX backend: {r['backend']}", "JAX devices:"]
    for d in r["devices"]:
        mem = ("" if d["bytes_limit"] is None else
               f"  limit {_gib(d['bytes_limit'])}, in use {_gib(d['bytes_in_use'])}"
               + (f", pool {_gib(d['pool_bytes'])}" if d["pool_bytes"] else ""))
        lines.append(f"  - {d['id']} ({d['kind']}){mem}")
    g = r["gpu_stack"]
    lines.append(f"GPU stack:   NVIDIA driver {g['driver'] or 'unknown'}; JAX CUDA plugin "
                 + (", ".join(f"{k} {v}" for k, v in g["cuda_plugins"].items()) or "not installed")
                 + ("; repeatability flag set (XLA_FLAGS)" if g["cuda_plugins"] and g.get("gpu_repeatable") else ""))
    if r["backend"] in ("gpu", "cuda"):
        level = g.get("autotune_level")
        lines.append(f"GPU autotune level (XLA_FLAGS): {level if level is not None else 'unknown'}")
    lines.append("Compile cache: " + (
        f"{_gib(c['bytes'])} in {c['files']} files, {'writable' if c['writable'] else 'NOT writable'}, {c['path']}"
        if c["path"] else "off"))
    env, slurm = r["environment"]["variables"], r["environment"]["slurm"]
    ours = set(r["environment"]["set_at_startup"])
    for title, group in (("Environment set by you:", [k for k in env if k not in ours]),
                         ("Environment set by DKX and JAX at startup:", [k for k in env if k in ours])):
        lines += ["", title] + ([f"  {k}={env[k]}" for k in group] or ["  (none)"])
    if slurm:
        lines.append("  Slurm: " + " ".join(f"{k.removeprefix('SLURM_').lower()}={v}" for k, v in slurm.items()))
    lines += [
        "", "What auto chooses here:",
        (f"  batched scans: {', '.join(a['scan_devices'])} ({a['scan_devices_why']}; devices= or DKX_DEVICES=N "
         "to change)"),
        f"  CPU threads:   XLA {a['xla_threads'] or 'all'} ({a['xla_threads_why']}), "
        f"BLAS {a['blas_threads'] or 'library default'} (DKX_CORES or --cores to change)",
        f"  memory:        batch budget {_gib(a['batch_budget_bytes'])} (memory_budget_gb= to change), "
        f"direct-route budget {_gib(a['direct_budget_bytes'])} (DKX_TIER1_MEMORY_BUDGET_GB)",
        f"  GPU memory:    preallocate {a['preallocate']}, fraction {a['mem_fraction']} "
        "(the dkx command sets false and 0.9 unless already set)",
    ]
    if "deck" in a:
        d = a["deck"]
        lines.append("  deck:          " + (d["error"] if "error" in d else
                     f"{d['unknowns']:,} unknowns {tuple(d['shape'])}, route {d['route']}"
                     + (f" with the {d['preconditioner']} preconditioner" if d["preconditioner"] else "")
                     + f", peak estimate {_gib(d['peak_estimate_bytes'])} with "
                     + (f"{_gib(d['free_bytes'])}" if d["free_bytes"] is not None else "an unknown amount")
                     + f" free on {d['runs_on']}, {d['chunk_for_32_points']} solves per chunk in a 32-point scan"))
    lines += ["", "Self-test (2-point E_r scan and its gradient):"]
    for t in r["self_test"]:
        lines.append(f"  - {t['device']}: " + (
            f"ok, gradient matches a central difference to {t['gradient_vs_fd']:.1e}, "
            f"{t['first_s']:.2f} s first call, {t['repeat_s']:.3f} s repeat" if t["ok"] else
            f"FAILED: {t.get('error', 'gradient off by %.1e' % t.get('gradient_vs_fd', float('nan')))}"))
    lines.append("")
    if r["warnings"]:
        lines += ["Warnings:"] + [f"  - {w}" for w in r["warnings"]]
    failures = [name for name, row in r["checks"].items() if row["status"] == "fail"]
    lines.append(f"Status: {len(failures)} blocking problem(s): {', '.join(failures)}" if failures
                 else "Status: no blocking problem found.")
    return "\n".join(lines)


def scrub(text: str, *, show_host: bool = False) -> str:
    """Replace the home directory, user name and (unless ``show_host``) host name."""
    home = os.path.expanduser("~")
    if len(home) > 1:
        text = text.replace(home, "~")
    try:
        user = getpass.getuser()
    except Exception:  # noqa: BLE001 - no user database entry
        user = ""
    names = [(user, "<user>")]
    if not show_host:
        names += [(host, "<host>") for host in sorted({socket.gethostname(), platform.node()}, key=len, reverse=True)]
        names.append((socket.gethostname().split(".")[0], "<host>"))
    for name, mask in names:
        if len(name) >= 3:
            text = re.sub(rf"(?<![\w-]){re.escape(name)}(?![\w-])", mask, text)
    return text
