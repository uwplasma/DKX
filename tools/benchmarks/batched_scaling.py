"""Strong and weak scaling of a batched E_r scan over the devices of one node.

Set ``MODE`` below.  ``"measure"`` runs each (devices, points) pair in its own
process, prints each worker's progress as it happens, and records the wall time
of a second, compiled scan and the largest per-device peak memory in a JSON
file, with the commit, command and versions that produced them.  ``"plot"``
draws the README figure from that file.  The scan takes the default
memory-bounded route, which returns the moments, not full states.

Run:  python tools/benchmarks/batched_scaling.py
Use ``python -u`` to see progress as it happens when redirecting output.
"""

# 1. Imports
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# 2. Input parameters
MODE = "measure"  # "measure" or "plot"
DEVICE_COUNTS = [1, 2, 4]  # devices per run; the largest sets the strong-scaling batch
POINTS_PER_DEVICE = 16  # weak-scaling batch per device
RECORD = Path("batched_scaling.json")  # written by "measure", read by "plot"
FIGURE = Path("batched_scaling.webp")  # written by "plot"
ROOT = Path(__file__).resolve().parents[2]
DECK = ROOT / "examples/sfincs_examples/geometryScheme4_1species_PAS_withEr_DKESTrajectories/input.namelist"
GRID = {"Ntheta": 17, "Nzeta": 41, "Nxi": 80, "Nx": 6}
WORKER = os.environ.get("DKX_SCALING_WORKER")  # "devices,points", set for the child processes only

# 3. One run: a child process solves one (devices, points) pair and prints a RESULT line
if WORKER:
    import jax
    import jax.numpy as jnp

    import dkx
    from dkx import batch, er

    n_devices, points = (int(v) for v in WORKER.split(","))
    print(f"[worker {n_devices} devices, {points} points] preparing the deck")
    text = DECK.read_text()
    for key, value in GRID.items():
        text = re.sub(rf"(?im)^(\s*{key}\s*=\s*)\S+", rf"\g<1>{value}", text)
    deck = Path(tempfile.mkdtemp()) / "input.namelist"
    deck.write_text(text)
    problem = er.prepare(deck, er_bracket=(-5.0, 5.0))
    devices = jax.devices()[:n_devices]
    ers = jnp.linspace(-3.0, 3.0, points)
    seconds = []
    for repeat in ("first, includes compilation", "second, compiled"):
        print(f"[worker {n_devices} devices, {points} points] scan {repeat}")
        start = time.perf_counter()
        result = batch.batched_er_scan(problem, ers, devices=devices if n_devices > 1 else None)
        jax.block_until_ready(result.states)
        seconds.append(time.perf_counter() - start)
        print(f"[worker {n_devices} devices, {points} points] {seconds[-1]:.2f} s")
    stats = [d.memory_stats() or {} for d in devices]
    row = {
        "platform": devices[0].platform, "device_kind": devices[0].device_kind,
        "devices": n_devices, "points": points, "unknowns": int(problem.operator.total_size),
        "warm_s": round(seconds[1], 3),
        "peak_gib": round(max(s.get("peak_bytes_in_use", 0) for s in stats) / 2**30, 2),
        "dkx": dkx.__version__,
    }
    print("RESULT " + json.dumps(row))
    sys.exit(0)

# 4. Measure: one child process per (devices, points) pair
if MODE == "measure":
    import jax
    import solvax

    most = max(DEVICE_COUNTS)
    runs = sorted({(n, POINTS_PER_DEVICE * n) for n in DEVICE_COUNTS} | {(n, POINTS_PER_DEVICE * most) for n in DEVICE_COUNTS})
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    record = {
        "commit": commit or None, "command": " ".join(["python", *sys.argv]),
        "date": time.strftime("%Y-%m-%d"), "jax": jax.__version__, "solvax": solvax.__version__,
        "strong_points": POINTS_PER_DEVICE * most, "weak_points_per_device": POINTS_PER_DEVICE, "rows": [],
    }
    for index, (n, points) in enumerate(runs, start=1):
        print(f"run {index}/{len(runs)}: {n} devices, {points} points")
        env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "DKX_SCALING_WORKER": f"{n},{points}"}
        child = subprocess.Popen([sys.executable, "-u", __file__], stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
        row = None
        for line in child.stdout:
            if line.startswith("RESULT "):
                row = json.loads(line[len("RESULT "):])
            else:
                print(line.rstrip())
        if child.wait() != 0 or row is None:
            sys.exit(f"the worker for {n} devices and {points} points failed")
        record["rows"].append(row)
        print(row)
        RECORD.write_text(json.dumps(record, indent=1) + "\n")

# 5. Plot: the README figure from the recorded rows
else:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    record = json.loads(RECORD.read_text())
    rows, most, per = record["rows"], record["strong_points"], record["weak_points_per_device"]
    strong = sorted((r for r in rows if r["points"] == most), key=lambda r: r["devices"])
    weak = sorted((r for r in rows if r["points"] == per * r["devices"]), key=lambda r: r["devices"])
    fig, (ax_t, ax_m) = plt.subplots(1, 2, figsize=(8.0, 3.2))
    for series, label, marker in ((strong, f"strong: {most} points", "o"), (weak, f"weak: {per} points per device", "s")):
        n = [r["devices"] for r in series]
        ax_t.plot(n, [r["warm_s"] for r in series], marker=marker, label=label)
        ax_m.plot(n, [r["peak_gib"] for r in series], marker=marker, label=label)
    n = [r["devices"] for r in strong]
    ax_t.plot(n, [strong[0]["warm_s"] / k for k in n], "k:", lw=1, label="ideal strong")
    ax_t.set(xlabel="devices", ylabel="scan wall time, compiled (s)", xticks=n, ylim=(0, None))
    ax_m.set(xlabel="devices", ylabel="peak memory per device (GiB)", xticks=n, ylim=(0, None))
    ax_t.legend(frameon=False, fontsize=8)
    r = rows[0]
    fig.suptitle(f"Batched $E_r$ scan, {r['unknowns']:,} unknowns per point, {r['device_kind']}", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=150, pil_kwargs={"lossless": True, "method": 6})
    print(f"wrote {FIGURE}")
