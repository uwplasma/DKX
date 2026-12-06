"""Tutorial 18 -- running on a GPU: pick the device, compare, and read the timing.

DKX runs wherever JAX does.  ``jax.devices()`` lists what this process can
use, and ``run.device`` in a case (or ``device=`` in the solver API) places
the solve: ``"auto"`` keeps JAX's default backend, ``"cpu"`` and ``"gpu"``
name a platform.  This script solves the same stellarator case on every
platform it finds, twice each: the first call pays the XLA compilation, the
second is the steady-state cost of one more case of the same shape.  It then
runs an E_r scan with ``dkx.batched_er_scan`` and reports completed points
between batches. Each batch uses the available devices on the platform, up
to the number of points in that batch. Use ``CUDA_VISIBLE_DEVICES`` to choose
GPUs on a shared machine. ``DKX_DEVICES`` applies to ``devices="auto"``.

Expect the GPU to lose on a case this small.  Compilation dominates short
runs, and the direct factorization behind ``method = "auto"`` is launch-bound
on a GPU; the GPU pays when many solves share one compilation (an E_r or
surface scan) or the operator is large.  Without a GPU only the CPU row
prints.  GPU memory is not preallocated by default in the CLI; in Python,
export ``XLA_PYTHON_CLIENT_PREALLOCATE=false`` before starting when several
processes share a card.

Run:              python examples/tutorials/18_gpu.py
Runtime:          about 35 s on a laptop CPU, compilation included; a GPU adds its own compile.
"""

# 1. Imports
import lzma
import shutil
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import jax
import numpy as np

import dkx

# 2. Input parameters
OUT = Path(__file__).resolve().parents[1] / "output" / Path(__file__).stem
CASE_FILE = Path(__file__).with_name("04_vmec_geometry.toml")  # the VMEC case of tutorial 04
RESOLUTION = {"theta": 9, "zeta": 9, "pitch": 8, "speed": 4}  # coarse grid for a quick comparison
REPEATS = 2  # solves per platform; the first includes compilation
ER_KV_M = np.linspace(-2.0, 2.0, 16)
SCAN_BATCH_SIZE = 4  # use at least one point per device when possible

# 3. Run
default_devices = jax.devices()
devices_by_platform = {default_devices[0].platform: default_devices}
for platform in ("cpu", "gpu"):
    if platform not in devices_by_platform:
        try:
            devices_by_platform[platform] = jax.devices(platform)
        except RuntimeError:
            pass  # this backend is unavailable in the current JAX configuration
platforms = sorted(devices_by_platform)
print(f"JAX {jax.__version__}, devices: {devices_by_platform}", flush=True)
emit = partial(print, flush=True)
case = dkx.Case.from_file(CASE_FILE)
wout = case.geometry_path
if not wout.exists():  # shipped as .nc.xz: decompress once, as in tutorial 04
    with lzma.open(wout.with_name(wout.name + ".xz")) as src, open(wout, "wb") as dst:
        shutil.copyfileobj(src, dst)
case = replace(case, resolution=replace(case.resolution, **RESOLUTION))
seconds, results = {}, {}
for platform in platforms:
    devices = devices_by_platform[platform]
    device = platform if platform in {"cpu", "gpu"} else "auto"
    on_device = replace(case, run=replace(case.run, device=device, progress=True))
    seconds[platform] = []
    for repeat in range(REPEATS):
        phase = "first solve (compilation and execution)" if repeat == 0 else f"repeat solve {repeat}"
        print(f"{platform}: {phase} started", flush=True)
        start = time.perf_counter()
        results[platform] = dkx.run(on_device, emit=emit)
        seconds[platform].append(time.perf_counter() - start)
        route = results[platform].certificate()["solver_route"]
        print(f"{platform}: {phase} complete in {seconds[platform][-1]:.1f} s, route={route}", flush=True)

    print(f"{platform}: preparing {len(ER_KV_M)} E_r points on {len(devices)} device(s)", flush=True)
    batch_size = max(SCAN_BATCH_SIZE, len(devices))
    accepted = []
    with jax.default_device(devices[0]):
        problem = dkx.prepare_er_scan(on_device, surface_index=1)
        start = time.perf_counter()
        for offset in range(0, len(ER_KV_M), batch_size):
            fields = ER_KV_M[offset:offset + batch_size]
            phase = " (compilation and execution)" if offset == 0 else ""
            print(f"{platform}: E_r points {offset + 1}-{offset + len(fields)}/{len(ER_KV_M)} "
                  f"started{phase}, method={problem.solve_method}", flush=True)
            scan = dkx.batched_er_scan(problem, fields, devices=devices, retain_full_state=True)
            converged = np.asarray(scan.algebraic_converged)
            if offset == 0:
                print(f"{platform}: first scan batch complete, route={scan.executed_method}", flush=True)
            for index, (field, ok) in enumerate(zip(fields, converged), start=offset + 1):
                print(f"{platform}: E_r point {index}/{len(ER_KV_M)} at {field:+.2f} kV/m. Converged: {ok}",
                      flush=True)
            accepted.extend(converged)
    print(f"{platform}: E_r scan of {len(accepted)} points in {time.perf_counter() - start:.1f} s, "
          f"compilation included. all converged: {all(accepted)}", flush=True)

# 4. Plot, save and print
OUT.mkdir(parents=True, exist_ok=True)
print("\n=== Summary ===")
reference = results[platforms[0]].arrays["particle_flux_m2_s"]
for platform in platforms:
    flux = results[platform].arrays["particle_flux_m2_s"]
    print(f"  {platform:4s} first {seconds[platform][0]:6.1f} s  repeat {seconds[platform][-1]:6.1f} s"
          f"  max |flux - {platforms[0]} flux| / |flux| = {abs(flux - reference).max() / abs(reference).max():.1e}")
results[platforms[0]].save(OUT / "result.nc")
print(f"  saved {OUT / 'result.nc'}")
