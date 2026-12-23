"""Explicit runtime configuration for DKX.

Importing :mod:`dkx` used to do all of this: validate numpy, mutate seven
environment variables, bootstrap a JAX distributed runtime, size the XLA host
threadpool, create a compilation-cache directory, import JAX, and switch on
float64. That made ``import dkx`` an irreversible, order-dependent change to
any process that merely touched the package, and it happened whether or not the
caller ever solved anything.

The same work now lives here behind one idempotent call:

    import dkx
    dkx.runtime.configure()

The CLI calls it during bootstrap. The solve entry points call it too, so a
caller who only ever writes ``dkx.run(case)`` gets identical numerics to before
without knowing this module exists -- what changed is that *importing* the
package no longer does it. An embedded user who manages JAX themselves can pass
``jax_x64=False`` or simply never call this, and
:func:`dkx.require_float64` still refuses to let a solve run in single
precision rather than silently returning worse answers.

Every knob keeps the environment-variable name it had, because those names are
in user scripts, job files, and the CI workflows.

**Why the call sites look the way they do.** Every module that imports the JAX
backend calls ``configure()`` immediately above its ``import jax``. That is not
decoration: XLA reads ``NPROC``, ``XLA_FLAGS``, and the compilation-cache
directory once, when the CPU backend initialises, and ``jax_enable_x64`` has to
be set before the first array exists. Configuring after the import would be a
no-op that looked like it worked. ``configure()`` is idempotent, so the cost at
the twenty-third call site is one boolean check.
"""

from __future__ import annotations

import os
import tempfile

#: Set once ``configure()`` has run to completion. The call is idempotent; this
#: is what makes calling it from every solve entry point free.
_configured = False
#: The environment as ``configure()`` first found it; ``dkx doctor`` compares
#: against it to tell the user's variables from the ones DKX set.
_ENV_AT_START: dict[str, str] | None = None
_distributed_runtime_initialized = False


def _check_numpy() -> None:
    """Fail with the actual problem instead of a NameError from numpy internals.

    ``jax`` requires ``numpy>=2.1``.  Installing dkx into an environment that
    holds a conda-managed numpy 1.x -- the Anaconda base environment is the
    common case -- resolves without complaint and then dies on the first
    ``import jax`` with::

        File numpy/core/getlimits.py, line 606, in smallest_normal
        NameError: name 'isnan' is not defined

    raised while ``ml_dtypes`` probes ``bfloat16``'s ``finfo``.  That traceback
    names neither dkx, nor jax, nor numpy's version as the cause, so it costs a
    user real time.  Checking here is cheap: numpy is imported either way, and
    this runs before any jax import.
    """
    import numpy  # noqa: PLC0415

    major = int(numpy.__version__.split(".", 1)[0])
    if major < 2:
        raise ImportError(
            f"dkx needs numpy>=2.1 (jax's own requirement); found {numpy.__version__}. "
            "numpy 1.x crashes inside ml_dtypes at 'import jax'. Fix the "
            "environment with:\n"
            "    pip install -U 'numpy>=2.1' jax\n"
            "or, better, install into a clean environment rather than the "
            "Anaconda base one:\n"
            "    conda create -n dkx python=3.12 -y && conda activate dkx\n"
            "    pip install dkx"
        )


# Deliberately at import of *this* module, not inside configure().
#
# Everything else here is deferred because it changes process-global state.
# This is different: it only reads numpy's version and raises. Deferring it
# would mean `import dkx` succeeded on a numpy 1.x environment and then died
# later inside ml_dtypes with a traceback naming neither dkx nor numpy's
# version -- the exact user-facing bug the check was written for
# (uwplasma/DKX, Anaconda base environment). numpy is imported two lines later
# by dkx.result regardless, so the check costs nothing that was not already
# being paid, and it is not one of the seven things plan.md section 6.4
# forbids at import.
_check_numpy()


def initialize_distributed_runtime_from_env() -> bool:
    """Start multi-process JAX from the ``DKX_*`` variables when ``DKX_DISTRIBUTED=1``.

    It is opt-in and needs ``DKX_COORDINATOR_ADDRESS``: no DKX solve spans
    processes, so a Slurm step of N tasks runs N copies of the solve. Called at
    import for env-driven workflows and by the CLI after its multi-host flags;
    repeated calls are safe.
    """
    global _distributed_runtime_initialized
    if _distributed_runtime_initialized:
        return True
    if os.environ.get("DKX_DISTRIBUTED", "").strip().lower() not in {"1", "true", "yes", "on"}:
        return False
    coord_addr = os.environ.get("DKX_COORDINATOR_ADDRESS", "").strip()
    if not coord_addr:
        return False

    try:
        import jax.distributed as _jax_distributed  # noqa: PLC0415

        # jax.distributed.initialize takes one "host:port" string.
        port = os.environ.get("DKX_COORDINATOR_PORT", "").strip() or "1234"
        _jax_distributed.initialize(
            coordinator_address=coord_addr if ":" in coord_addr else f"{coord_addr}:{port}",
            num_processes=int(os.environ.get("DKX_PROCESS_COUNT", "").strip() or 1),
            process_id=int(os.environ.get("DKX_PROCESS_ID", "").strip() or 0),
        )
        _distributed_runtime_initialized = True
        return True
    except Exception as exc:  # the run continues on one process, and says so
        import warnings  # noqa: PLC0415

        warnings.warn(f"DKX_DISTRIBUTED=1 but distributed JAX did not start: {exc}", stacklevel=2)
        return False


def _is_writable_dir(path: str) -> bool:
    """Whether a file can be created in ``path``, by a probe no other process shares.

    A fixed probe name raced between the tasks of one Slurm step starting
    together: one task removed the file another had just written, that task read
    the cache as unwritable and fell back to a private node-local directory
    (7 of 16 tasks of a two-node Perlmutter job).
    """
    try:
        with tempfile.NamedTemporaryFile(dir=path, prefix=".dkx_write_test"):
            return True
    except OSError:
        return False


#: Host BLAS thread-count variables DKX defaults to one thread.
_BLAS_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _default_single_thread_blas(threads: int = 1) -> None:
    """Default the host BLAS pools to one thread; explicit settings win.

    JAX's CPU LAPACK kernels run a batch across XLA's intra-op threadpool, and a
    multithreaded BLAS inside each batch element oversubscribes it.  Measured on a
    36-thread Xeon W-2295: batched 777x777 ``lu_factor`` took 284-756 ms per
    matrix with eight BLAS threads and 3.4-6.2 ms with one, and the NCSX
    ``(21, 37, 61, 8)`` coarse factorization at ``DKX_CORES=4`` took 93 s with
    four BLAS threads and 33 s with one, at identical iterations and moments.
    The variables are read when a BLAS library loads, so this only affects
    libraries loaded after DKX configures its runtime.
    """
    for name in _BLAS_THREAD_ENV:
        os.environ.setdefault(name, str(threads))


def _default_thread_split() -> tuple[int, int]:
    """``(XLA threads, BLAS threads)`` for the cores this process may run on.

    XLA's LAPACK custom calls (``getrf``, ``trsm``) run on one XLA thread with the
    BLAS pool's threads, so a single-threaded BLAS leaves a sequential Legendre
    elimination on one core. Measured on four pinned Xeon cores against the old
    ``(8, 1)``: W7-X monoenergetic warm 2.51 -> 1.60 s, NCSX full FP 5.13 -> 4.57 s
    (21x37x61x8: 63.5 -> 61.8 s), the bounce-averaged surrogate unchanged. Forced
    host devices (``DKX_CPU_DEVICES``) keep one BLAS thread.
    """
    try:
        cores = len(os.sched_getaffinity(0))  # taskset/cgroup aware, unlike os.cpu_count()
    except AttributeError:
        cores = os.cpu_count() or 1
    blas = 1 if os.environ.get("DKX_CPU_DEVICES", "").strip() else min(4, cores)
    return min(8, cores), blas


def configure(*, jax_x64: bool | None = None) -> None:
    """Apply the DKX runtime environment. Safe to call repeatedly.

    ``jax_x64`` overrides the ``DKX_NO_X64_SETUP`` environment variable: pass
    ``False`` to leave JAX precision alone entirely.
    """
    global _configured, _ENV_AT_START
    if _configured:
        return
    _configured = True
    _ENV_AT_START = dict(os.environ)

    _check_numpy()

    # Optional JAX multi-host bootstrap (must run before any JAX device use).
    initialize_distributed_runtime_from_env()

    # High-level cores knob (DKX_CORES / CLI --cores): pin the XLA host CPU
    # threadpool.  XLA sizes its eigen threadpool from the NPROC environment
    # variable, read once when the CPU backend initializes, so this must run before
    # the first jax import (imports below).  Semantics:
    #
    #   DKX_CORES=N (N > 0)  pin the solver threadpool to N threads (NPROC);
    #   DKX_CORES=0          let XLA size the threadpool itself (full width);
    #   unset                unless NPROC is set, XLA gets min(8, cores) and BLAS
    #                        min(4, cores), counting the cores taskset allows
    #                        (_default_thread_split).  A full-width
    #                        threadpool on a many-core box is several times slower
    #                        than 8 threads (docs/benchmarks/performance.md).
    #
    # Otherwise the host BLAS pools default to one thread; see
    # _default_single_thread_blas.  Forcing multiple host *devices* is a separate,
    # test-oriented concern: it is available only through an explicit
    # DKX_CPU_DEVICES (below) and has no measured benefit for solves (all forced
    # host devices share one threadpool).
    _cores_env = os.environ.get("DKX_CORES", "").strip()
    _split = _default_thread_split() if not _cores_env and "NPROC" not in os.environ else None
    _default_single_thread_blas(_split[1] if _split else 1)
    if _cores_env:
        try:
            _cores_val = int(_cores_env)
        except ValueError:
            _cores_val = None  # invalid value: fail closed, change nothing
        if _cores_val is not None and _cores_val > 0:
            os.environ["NPROC"] = str(_cores_val)
            os.environ.pop("_DKX_NPROC_DEFAULTED", None)
        elif _cores_val == 0:
            # Explicit "let XLA size the threadpool": undo a default clamp
            # inherited from a parent dkx process (the sentinel marks our own
            # clamp, never a user-set NPROC).
            if os.environ.pop("_DKX_NPROC_DEFAULTED", None):
                os.environ.pop("NPROC", None)
    else:
        if _split:
            os.environ["NPROC"] = str(_split[0])
            os.environ["_DKX_NPROC_DEFAULTED"] = "1"

    # Explicit opt-in: force multiple host CPU devices (JAX SPMD / multi-device
    # tests).  Must be set before importing JAX.  This is never derived from
    # DKX_CORES - forced host devices share one threadpool, so device forcing does
    # not speed up solves; thread control is the DKX_CORES/NPROC path above.
    _cpu_devices_env = os.environ.get("DKX_CPU_DEVICES", "").strip()
    if _cpu_devices_env:
        try:
            _cpu_devices = int(_cpu_devices_env)
        except ValueError:
            _cpu_devices = 0
        if _cpu_devices > 0:
            _xla_flags = os.environ.get("XLA_FLAGS", "")
            if "--xla_force_host_platform_device_count" not in _xla_flags:
                flag = f"--xla_force_host_platform_device_count={_cpu_devices}"
                os.environ["XLA_FLAGS"] = f"{_xla_flags} {flag}".strip()

    _disable_cache = os.environ.get("DKX_DISABLE_COMPILATION_CACHE", "").strip().lower()
    if _disable_cache not in {"1", "true", "yes", "on"}:
        if not os.environ.get("JAX_COMPILATION_CACHE_DIR", "").strip():
            # The cache is not size-capped (see the note after the jax config
            # update below), so entries accumulate here until the directory is
            # deleted; deleting it loses only compile time.
            _CACHE_DIR_NAME = "jax_compilation_cache"

            cache_override = os.environ.get("DKX_COMPILATION_CACHE_DIR", "").strip()
            if cache_override:
                default_cache_dir = cache_override
            else:
                xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
                if xdg_cache:
                    default_cache_dir = os.path.join(xdg_cache, "dkx", _CACHE_DIR_NAME)
                else:
                    default_cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "dkx", _CACHE_DIR_NAME)
            try:
                os.makedirs(default_cache_dir, exist_ok=True)
            except OSError:
                default_cache_dir = os.path.join(tempfile.gettempdir(), "dkx", _CACHE_DIR_NAME)
                try:
                    os.makedirs(default_cache_dir, exist_ok=True)
                except OSError:
                    default_cache_dir = ""
            if default_cache_dir and (not _is_writable_dir(default_cache_dir)):
                # Some environments (CI sandboxes, read-only homes) can create the directory but
                # cannot write compilation entries. Fall back to a tempdir cache to avoid noisy
                # warnings and degraded cold-start performance.
                default_cache_dir = os.path.join(tempfile.gettempdir(), "dkx", _CACHE_DIR_NAME)
                try:
                    os.makedirs(default_cache_dir, exist_ok=True)
                except OSError:
                    default_cache_dir = ""
                if default_cache_dir and (not _is_writable_dir(default_cache_dir)):
                    default_cache_dir = ""
            if default_cache_dir:
                # JAX's cache key omits the XLA:CPU threadpool size (NPROC),
                # so an entry compiled under one thread count was reloaded
                # under another. One subdirectory per count keeps them apart.
                threads = os.environ.get("NPROC") or str(os.cpu_count() or 1)
                default_cache_dir = os.path.join(default_cache_dir, f"threads{threads}")
                os.environ["JAX_COMPILATION_CACHE_DIR"] = default_cache_dir
            os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
            os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "0")

    # float64 is a correctness requirement, not a preference: the block
    # eliminations and the parity fixtures both depend on it, and a solver that
    # quietly ran in single precision would be worse than one that refused to
    # start.  This is the *only* place in the package that sets it -- sixteen other
    # modules used to do it at module scope, which made a global, invisible,
    # import-order-dependent change to any process that merely touched dkx.
    #
    # ``DKX_NO_X64_SETUP=1`` opts out, for a caller who manages JAX precision
    # themselves.  Opting out does not opt into wrong answers:
    # :func:`require_float64` is called by the solve entry points and raises with
    # the fix in the message.
    try:
        from jax import config as _jax_config  # noqa: PLC0415

        if jax_x64 is None:
            enable_x64 = os.environ.get("DKX_NO_X64_SETUP", "").strip() not in {
                "1",
                "true",
                "yes",
            }
        else:
            enable_x64 = jax_x64
        if enable_x64:
            _jax_config.update("jax_enable_x64", True)
        from jax import monitoring as _jax_monitoring  # noqa: PLC0415

        _jax_monitoring.register_event_duration_secs_listener(_after_compile)
        # Before the first trace: solvax works around CPU hangs of jax before 0.12.
        import solvax  # noqa: F401, PLC0415

        # Enable the persistent compilation cache via the current jax config API.
        # The JAX_COMPILATION_CACHE_DIR env var set above only takes effect if jax
        # reads its config for the first time here; when the user imported jax
        # before dkx that ordering is already lost, so set the flags
        # explicitly (works regardless of import order).  The retired
        # jax.experimental.compilation_cache.set_cache_dir was removed in recent jax
        # (e.g. 0.10.x) and silently no-ops, so it must not be relied on.  Forcing
        # the min-compile-time / min-entry-size thresholds to zero makes even the
        # tiny fast-compiling kernels cacheable.
        _cache_dir = os.environ.get("JAX_COMPILATION_CACHE_DIR", "").strip()
        if _cache_dir:
            _jax_config.update("jax_compilation_cache_dir", _cache_dir)
            # Mirror the thresholds set above as env-var defaults (respecting any
            # explicit user override) via config so they also apply when jax was
            # imported before dkx and never read the env vars.
            try:
                _jax_config.update(
                    "jax_persistent_cache_min_compile_time_secs",
                    float(os.environ.get("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")),
                )
                _jax_config.update(
                    "jax_persistent_cache_min_entry_size_bytes",
                    int(os.environ.get("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "0")),
                )
            except ValueError:
                pass
            # The cache is deliberately NOT size-capped.  Setting
            # jax_compilation_cache_max_size turns on jax's LRU, which writes a
            # sidecar "-atime" file per entry and does size bookkeeping on every
            # write.  With the zero thresholds above -- which exist so even small
            # kernels are cached -- that is measurably expensive: on
            # tests/test_monoenergetic_database.py, 32 s and 1792 files capped
            # against 20 s and 896 uncapped, a 60% penalty on every run.  CI proved
            # it at scale, nine of ten coverage shards crossing a 10-minute timeout
            # they had been finishing in four to eight.
            #
            # So the cache grows without bound.  That is a disk-space cost -- it
            # reached 782 MB over 64k entries on a development machine -- and the
            # remedy is to delete the directory, which loses nothing but compile
            # time.  Paying 60% on every run to avoid it is the worse trade.
    except ImportError:
        # A caller can legitimately configure the environment on a machine with
        # no JAX -- packaging checks and documentation builds do. The env-var
        # half above has already been applied; only the config half is skipped,
        # and require_float64() is what stops a solve from running anyway.
        pass



_MAP_LIMIT_FILE = "/proc/sys/vm/max_map_count"
_MAPS_FILE = "/proc/self/maps"
_MAP_STATE = {"floor": 0, "checked": -1.0, "warned": False}


def _map_count() -> int | None:
    """Memory mappings of this process, or ``None`` where Linux ``/proc`` is absent."""
    try:
        with open(_MAPS_FILE, "rb") as fh:
            return fh.read().count(b"\n")
    except OSError:
        return None


def _relieve_map_pressure(jax_module) -> bool:
    """Drop compiled executables before the process runs out of memory mappings.

    Each XLA:CPU kernel keeps about three mappings until its executable dies, and
    JAX keeps every executable it compiles: a transport-matrix refinement reaches
    30,000 in one call. At ``vm.max_map_count`` (65530 on most clusters) the next
    compile fails ("Failed to materialize symbols") or aborts the process. Above
    half the limit, and again after another quarter of growth, clear JAX's caches;
    the kernels recompile when needed. Returns True when it released.
    """
    try:
        with open(_MAP_LIMIT_FILE, encoding="ascii") as fh:
            limit = int(fh.read().strip())
    except (OSError, ValueError):
        return False
    count = _map_count()
    if count is None or count < max(limit // 2, _MAP_STATE["floor"] + limit // 4):
        return False
    import gc  # noqa: PLC0415
    import warnings  # noqa: PLC0415

    jax_module.clear_caches()
    gc.collect()
    _MAP_STATE["floor"] = _map_count() or 0
    if not _MAP_STATE["warned"]:
        _MAP_STATE["warned"] = True
        warnings.warn(
            f"dkx: {count} memory mappings against vm.max_map_count={limit}; compiled "
            f"executables were released ({_MAP_STATE['floor']} left) and recompile when "
            "needed. A larger limit (vm.max_map_count=1048576) avoids the recompilation.",
            RuntimeWarning,
            stacklevel=2,
        )
    return True


def _after_compile(event: str, *_args, **_kwargs) -> None:
    """``jax.monitoring`` listener: the mapping check after a compile, at most once a second."""
    import time  # noqa: PLC0415

    now = time.monotonic()
    if event == "/jax/core/compile/backend_compile_duration" and now - _MAP_STATE["checked"] >= 1.0:
        _MAP_STATE["checked"] = now
        import jax  # noqa: PLC0415

        _relieve_map_pressure(jax)


def is_configured() -> bool:
    """Whether :func:`configure` has run in this process."""
    return _configured
