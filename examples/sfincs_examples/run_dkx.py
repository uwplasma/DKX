"""Run the vendored SFINCS v3 example suite with DKX.

Edit the settings below, then run ``python examples/sfincs_examples/run_dkx.py``.
"""

from functools import partial
from pathlib import Path
import re
import shutil
import tempfile
import time

from dkx.api import write_output
from dkx.compare import compare_sfincs_outputs
from dkx.io import localize_equilibrium_file_in_place
from dkx.validation.fortran import run_sfincs_fortran

SUITE_ROOT = Path(__file__).resolve().parent
OUT_ROOT = Path(tempfile.gettempdir())
IN_PLACE = False  # write inside the suite instead of creating a fresh run directory
PATTERN = None  # case-insensitive regex on the suite-relative case directory
LIMIT = None
WRITE_OUTPUT = True
FORTRAN_EXE = None  # set to the v3 executable to run Fortran and compare DKX output
RTOL = 1e-10
ATOL = 1e-10
DRY_RUN = False

if not SUITE_ROOT.is_dir():
    raise SystemExit(f"Suite root does not exist: {SUITE_ROOT}")
if not WRITE_OUTPUT and FORTRAN_EXE is None and not DRY_RUN:
    raise SystemExit("Set WRITE_OUTPUT or FORTRAN_EXE to run a solver.")

inputs = sorted(
    path for path in SUITE_ROOT.rglob("input.namelist")
    if PATTERN is None or re.search(PATTERN, str(path.parent.relative_to(SUITE_ROOT)), re.IGNORECASE)
)[:LIMIT]
if not inputs:
    raise SystemExit("No cases matched the suite settings.")

emit = partial(print, flush=True)
out_root = SUITE_ROOT
if not IN_PLACE and not DRY_RUN:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_root = Path(tempfile.mkdtemp(prefix="dkx_v3_example_suite_", dir=OUT_ROOT))
    print(f"Suite output directory: {out_root}", flush=True)

failures = []
start = time.perf_counter()
for index, input_path in enumerate(inputs, start=1):
    case = input_path.parent.relative_to(SUITE_ROOT)
    print(f"Case {index}/{len(inputs)}: {case}", flush=True)
    if DRY_RUN:
        continue

    try:
        workdir = out_root / case
        if not IN_PLACE:
            shutil.copytree(input_path.parent, workdir)
        run_input = workdir / input_path.name
        localize_equilibrium_file_in_place(input_namelist=run_input, overwrite=False)

        jax_out = workdir / "sfincsOutput_jax.h5"
        if WRITE_OUTPUT:
            print("  DKX solve (first call at each shape includes compilation)", flush=True)
            write_output(run_input, jax_out, overwrite=True, emit=emit)

        if FORTRAN_EXE is not None:
            print("  Fortran SFINCS solve", flush=True)
            f_out = workdir / "sfincsOutput_fortran.h5"
            run_sfincs_fortran(input_namelist=run_input, exe=Path(FORTRAN_EXE).resolve(), workdir=workdir).replace(f_out)
            if WRITE_OUTPUT:
                comparison = compare_sfincs_outputs(a_path=jax_out, b_path=f_out, rtol=RTOL, atol=ATOL)
                mismatches = [result.key for result in comparison if not result.ok]
                if mismatches:
                    raise ValueError("Fortran comparison failed for " + ", ".join(mismatches))
    except Exception as error:  # noqa: BLE001 - continue with the remaining cases
        failures.append(case)
        print(f"  Failed: {error}", flush=True)

elapsed = time.perf_counter() - start
if DRY_RUN:
    print(f"Selected {len(inputs)} cases", flush=True)
else:
    print(f"cases_total={len(inputs)} ok={len(inputs) - len(failures)} "
          f"failed={len(failures)} elapsed_s={elapsed:.2f}", flush=True)
    if failures:
        print("Failed cases: " + ", ".join(map(str, failures)), flush=True)
        raise SystemExit(2)
