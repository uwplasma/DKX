"""Strong and weak scaling of a batched E_r scan over the devices of one node.

``measure`` runs each (devices, points) pair in its own process and records the
wall time of a second, compiled scan and the largest per-device peak memory in
a JSON file, with the commit, command and versions that produced them. ``plot`` draws the README figure from that file. The scan takes the
default memory-bounded route, which returns the moments, not full states.

Usage::

    python tools/benchmarks/batched_scaling.py measure out.json --devices 1 2 4 --points-per-device 16
    python tools/benchmarks/batched_scaling.py plot out.json figure.png
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DECK = ROOT / "examples/sfincs_examples/geometryScheme4_1species_PAS_withEr_DKESTrajectories/input.namelist"
GRID = {"Ntheta": 17, "Nzeta": 41, "Nxi": 80, "Nx": 6}


def _one(n_devices: int, points: int) -> dict:
    import re

    import jax
    import jax.numpy as jnp

    import dkx
    from dkx import batch, er

    text = DECK.read_text()
    for key, value in GRID.items():
        text = re.sub(rf"(?im)^(\s*{key}\s*=\s*)\S+", rf"\g<1>{value}", text)
    deck = Path(tempfile.mkdtemp()) / "input.namelist"
    deck.write_text(text)
    problem = er.prepare(deck, er_bracket=(-5.0, 5.0))
    devices = jax.devices()[:n_devices]
    ers = jnp.linspace(-3.0, 3.0, points)
    seconds = []
    for _ in range(2):
        start = time.perf_counter()
        result = batch.batched_er_scan(problem, ers, devices=devices if n_devices > 1 else None)
        jax.block_until_ready(result.states)
        seconds.append(time.perf_counter() - start)
    stats = [d.memory_stats() or {} for d in devices]
    return {
        "platform": devices[0].platform, "device_kind": devices[0].device_kind,
        "devices": n_devices, "points": points, "unknowns": int(problem.operator.total_size),
        "warm_s": round(seconds[1], 3),
        "peak_gib": round(max(s.get("peak_bytes_in_use", 0) for s in stats) / 2**30, 2),
        "dkx": dkx.__version__,
    }


def measure(path: Path, device_counts: list[int], per_device: int) -> None:
    import jax
    import solvax

    most = max(device_counts)
    runs = sorted({(n, per_device * n) for n in device_counts} | {(n, per_device * most) for n in device_counts})
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    record = {
        "commit": commit or None, "command": " ".join(["python", *sys.argv]),
        "date": time.strftime("%Y-%m-%d"), "jax": jax.__version__, "solvax": solvax.__version__,
        "strong_points": per_device * most, "weak_points_per_device": per_device, "rows": [],
    }
    for n, points in runs:
        out = subprocess.run([sys.executable, __file__, "_one", str(n), str(points)], check=True,
                             capture_output=True, text=True, env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"})
        record["rows"].append(json.loads(out.stdout.strip().splitlines()[-1]))
        print(record["rows"][-1], flush=True)
        path.write_text(json.dumps(record, indent=1) + "\n")


def plot(path: Path, figure: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    record = json.loads(path.read_text())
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
    fig.savefig(figure, dpi=150)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_one"]:
        print(json.dumps(_one(int(sys.argv[2]), int(sys.argv[3]))))
        sys.exit()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("json", type=Path)
    m.add_argument("--devices", type=int, nargs="+", default=[1, 2, 4])
    m.add_argument("--points-per-device", type=int, default=16)
    p = sub.add_parser("plot")
    p.add_argument("json", type=Path)
    p.add_argument("figure", type=Path)
    args = parser.parse_args()
    if args.cmd == "measure":
        measure(args.json, args.devices, args.points_per_device)
    else:
        plot(args.json, args.figure)
