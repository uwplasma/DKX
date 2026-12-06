#!/usr/bin/env python

"""Run dkx and write a SFINCS-style sfincsOutput.h5.

This module is the shared execution backend for the utils scripts. It defaults
to reading ``input.namelist`` in the current directory and writing a local
``sfincsOutput.h5``. Edit the settings below to target other paths, or
import ``run_dkx`` from Python to embed it in custom workflows.
"""

from __future__ import annotations

from functools import partial
import time
from pathlib import Path
from typing import Optional

from dkx.api import write_output
from dkx.io import localize_equilibrium_file_in_place, _resolve_equilibrium_file_from_namelist
from dkx.input_compat import effective_equilibrium_file
from dkx.namelist import read_sfincs_input

INPUT = Path("input.namelist")
OUTPUT = Path("sfincsOutput.h5")
OVERWRITE = True
VERBOSE = True


def output_is_complete(path: Path) -> bool:
    """Execution/retry gate, not a residual or resolution certificate."""
    import h5py
    import numpy as np

    try:
        with h5py.File(path, "r") as f:
            mode = int(f["RHSMode"][()].item())
            true = int(f["integerToRepresentTrue"][()].item())
            if true == 0 or int(f["finished"][()].item()) != true:
                return False
            if "includePhi1" in f and int(f["includePhi1"][()].item()) == true:
                if "didNonlinearCalculationConverge" not in f:
                    return False
            if "didNonlinearCalculationConverge" in f:
                if np.asarray(f["didNonlinearCalculationConverge"]).ravel()[-1] != true:
                    return False
            keys = (("FSABFlow", "FSABjHat", "particleFlux_vm_psiHat", "heatFlux_vm_psiHat")
                    if mode == 1 else ("transportMatrix",) if mode in (2, 3) else ())
            if not keys:
                return False
            for key in keys:
                values = np.asarray(f[key])
                if not values.size or not np.isfinite(values).all():
                    return False
                if key == "transportMatrix" and values.shape != ((3, 3) if mode == 2 else (2, 2)):
                    return False
            return True
    except (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError):
        return False


_EQUILIBRIUM_DIGESTS = {}


def scan_input_fingerprint(text: str, source_path: Path) -> str:
    """Versioned canonical deck + equilibrium bytes, captured at execution time."""
    import hashlib
    import json
    from dkx.namelist import parse_sfincs_input_text

    nml = parse_sfincs_input_text(text, source_path=source_path)
    geom = nml.group("geometryParameters")
    if effective_equilibrium_file(geom_params=geom) is not None:
        equilibrium = _resolve_equilibrium_file_from_namelist(nml=nml).resolve()
        stat = equilibrium.stat()
        stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        cached = _EQUILIBRIUM_DIGESTS.get(equilibrium)
        if cached is None or cached[0] != stamp:
            with equilibrium.open("rb") as stream:
                digest = hashlib.sha256(stream.read()).hexdigest()
            after = equilibrium.stat()
            if stamp != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise ValueError(f"Equilibrium changed while hashing: {equilibrium}")
            _EQUILIBRIUM_DIGESTS[equilibrium] = (stamp, digest)
        digest = _EQUILIBRIUM_DIGESTS[equilibrium][1]
        for key in ("EQUILIBRIUMFILE", "FORT996BOOZER_FILE", "JGBOOZER_FILE", "JGBOOZER_FILE_NONSTELSYM"):
            if key in geom:
                geom[key] = digest

    def canonical(value):
        if isinstance(value, dict):
            return [[key, canonical(item)] for key, item in sorted(value.items())]
        return value

    payload = json.dumps([canonical(nml.groups), canonical(nml.indexed)], allow_nan=False)
    return "v1:" + hashlib.sha256(payload.encode()).hexdigest()


def output_matches_input(path: Path, requested_text: str, source_path: Path) -> bool:
    """Fail closed without an execution-time fingerprint; never rehash old inputs."""
    import h5py

    try:
        with h5py.File(path, "r") as f:
            recorded = f.attrs["dkx_scan_input_fingerprint"]
        return recorded == scan_input_fingerprint(requested_text, source_path)
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return False


def run_dkx(
    *,
    input_namelist: Path,
    output_path: Optional[Path] = None,
    compute_transport_matrix: Optional[bool] = None,
    compute_solution: Optional[bool] = None,
    overwrite: bool = True,
    verbose: bool = True,
    ensure_equilibrium: bool = True,
    differentiable: bool = False,
) -> Path:
    input_namelist = Path(input_namelist).resolve()
    if output_path is None:
        output_path = input_namelist.parent / "sfincsOutput.h5"

    nml = read_sfincs_input(input_namelist)
    rhs_mode = int(nml.group("general").get("RHSMODE", 1))

    if compute_transport_matrix is None:
        compute_transport_matrix = rhs_mode in {2, 3}
    if compute_solution is None:
        compute_solution = rhs_mode == 1

    if ensure_equilibrium:
        if effective_equilibrium_file(geom_params=nml.group("geometryParameters")) is not None:
            source = _resolve_equilibrium_file_from_namelist(nml=nml)
            local = input_namelist.parent / source.name
            if local.exists() and local.resolve() != source.resolve() and local.read_bytes() != source.read_bytes():
                raise RuntimeError(
                    f"Conflicting localized equilibrium {local}; preserve it and use a fresh run directory."
                )
        localize_equilibrium_file_in_place(input_namelist=input_namelist, overwrite=False)

    if verbose:
        print(
            "dkx_driver: start "
            f"input={input_namelist.name} output={Path(output_path).name} "
            f"rhs_mode={rhs_mode} compute_solution={bool(compute_solution)} "
            f"compute_transport_matrix={bool(compute_transport_matrix)} "
            f"differentiable={bool(differentiable)}",
            flush=True,
        )
    fingerprint = scan_input_fingerprint(input_namelist.read_text(), input_namelist)
    t0 = time.perf_counter()
    out = write_output(
        input_namelist,
        output_path,
        overwrite=overwrite,
        emit=partial(print, flush=True) if verbose else None,
    )
    if not output_is_complete(Path(out)):
        raise RuntimeError(f"Incomplete or unsuccessful scan output: {out}")
    import h5py

    with h5py.File(out, "r+") as f:
        if scan_input_fingerprint(f["input.namelist"].asstr()[()], input_namelist) != fingerprint:
            raise RuntimeError("Scan input or equilibrium changed during execution")
        f.attrs["dkx_scan_input_fingerprint"] = fingerprint
    if verbose:
        print(
            f"dkx_driver: done output={Path(out).name} elapsed_s={time.perf_counter() - t0:.3f}",
            flush=True,
        )
    return out


if __name__ == "__main__":
    run_dkx(input_namelist=INPUT, output_path=OUTPUT, overwrite=OVERWRITE, verbose=VERBOSE)
