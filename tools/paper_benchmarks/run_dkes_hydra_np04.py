#!/usr/bin/env python3
"""Run DKX's monoenergetic route at the DKES points of the HELIAS hydra_Np04_20190108 reactor.

Neither the Boozer file (J. Geiger, IPP) nor the DKES results are in the repository:
the DKES data cannot be redistributed. Point ``DKX_HYDRA_BOOZER`` at the Boozer file and
``DKX_DKES_HYDRA_DIR`` at the directory with the raw DKES output ``hydra_Np04_20190108.dk``.
``run`` writes one JSON per (rho, efield) column (DKX D* at every DKES ``cmul``), on the Boozer
file's spectrum (``--spectrum file``) or on the 1e-4 B00 spectrum that DKES used, listed in the
``.dk`` header (``--spectrum dkes``, a geometryScheme 13 deck). ``record`` joins those with the
DKES points into ``validation/dkes_hydra_np04_v1.json``, which stores DKX values and agreement
statistics per regime, never the DKES values. ``audit_dkes_hydra_np04.py`` checks the gates on
the record, and recomputes the statistics when the DKES directory is set.

    python tools/paper_benchmarks/run_dkes_hydra_np04.py run raw.json --grid 41 61 96 \
        --spectrum dkes --rho 0.25 0.5 --efield 0.0 0.01 0.03
    python tools/paper_benchmarks/run_dkes_hydra_np04.py record raw_a.json raw_b.json --meta meta.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from tools.release.artifacts import dkes_to_beidler, e_star_for_er_over_v, nu_prime_for_nu_over_v  # noqa: E402

RECORD = ROOT / "validation" / "dkes_hydra_np04_v1.json"
DK_FILE = "hydra_Np04_20190108.dk"
A_MINOR = 2.01879  # m, Boozer file header; the .dk radius is r = rho a
FIRST_SURFACE_RN = 0.1224745  # sqrt(0.015): DKX needs a bracketing pair, so rho = 0.12247 is nudged up
DECK = """&general
  RHSMode = 3
/
&geometryParameters
  geometryScheme = 11
  equilibriumFile = "{boozer}"
  inputRadialCoordinate = 3
  rN_wish = {rho}
  VMECRadialOption = 0
/
&speciesParameters
/
&physicsParameters
  collisionOperator = 1
  includeXDotTerm = .false.
  includeElectricFieldTermInXiDot = .false.
  useDKESExBDrift = .true.
  includePhi1 = .false.
/
&resolutionParameters
  Ntheta = {nt}
  Nzeta = {nz}
  Nxi = {nxi}
  Nx = 1
  solverTolerance = 1d-8
/
"""


def dkes_dir(path: Path | str | None = None) -> Path | None:
    """Directory of the private DKES output (``DKX_DKES_HYDRA_DIR``), or None."""
    value = path or os.environ.get("DKX_DKES_HYDRA_DIR")
    return Path(value) if value and Path(value).is_dir() else None


def _fortran_float(token: str) -> float:
    return float(re.sub(r"(\d)([+-]\d\d)$", r"\1E\2", token))  # the .dk writes -2.43809+01 for -2.43809E+01


def read_dk(text: str) -> dict[str, dict]:
    """Parse the DKES ``.dk`` output: per radius the header, the |B| spectrum and the coefficient rows.

    Per radius: ``r R B iota xkn ft <b^2>``, then ``> g I B00``, the spectrum lines ``c m n b_mn/B00``
    ending at ``c-1``, then pairs of lines ``cmul efield D11 D13 D33`` and ``>3 modes legendre e11 e13 e33``.
    The same layout is written by MONKES (``for_neotransp/read_monkes_database.py``): column 3 is ``-L11``,
    4 ``L31``, 5 ``-<b^2> (L33_Spitzer - L33)``, all with B00 = 1; ``modes`` and ``legendre`` are the
    angular and pitch resolutions of the point, and ``e11, e13, e33`` its error estimates.
    """
    out: dict[str, dict] = {}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        match = re.search(r"at rho=([0-9.]+)", line)
        if not match:
            continue
        head = lines[i + 1].split()
        block = {"r": float(head[0]), "iota": float(head[3]), "b2": float(head[6]),
                 "g": abs(_fortran_float(lines[i + 2].split()[1])), "modes": [], "rows": []}
        j = i + 3
        while (m := re.match(r"^ c *(-?\d+) +(-?\d+) +(-?[0-9.]+)\s*$", lines[j])) and int(m.group(1)) >= 0:
            block["modes"].append((int(m.group(1)), int(m.group(2)), float(m.group(3))))
            j += 1
        for k in range(j, len(lines) - 1):
            if "at rho=" in lines[k]:
                break
            nums, nxt = lines[k].split(), lines[k + 1]
            if len(nums) == 5 and nxt.startswith(" >") and len(nxt[2:].split()) == 6:
                cmul, efield, d11, d13, d33 = (float(v) for v in nums)
                e = [float(v) for v in nxt[2:].split()[3:]]
                block["rows"].append({"cmul": cmul, "efield": efield, "d11": d11, "d13": d13, "d33": d33,
                                      "e11": e[0], "e13": e[1], "e33": e[2]})
        out[match.group(1)] = block
    return out


def reference_rows(directory: Path | str | None = None) -> list[dict[str, float | str]]:
    """The DKES points of the private ``.dk`` file, one row per (rho, cmul, efield)."""
    root = dkes_dir(directory)
    if root is None:
        raise FileNotFoundError(f"DKX_DKES_HYDRA_DIR (directory with {DK_FILE}) is not set")
    rows: list[dict[str, float | str]] = []
    for rho, block in read_dk((root / DK_FILE).read_text()).items():
        for row in block["rows"]:
            rows.append({"rho": rho, **row, **{k: block[k] for k in ("r", "iota", "b2", "g")}})
    return rows


REGIMES = (("collisional", 0.1, 10.0), ("plateau", 1e-3, 3e-2), ("low_nu", 0.0, 3e-4))


def agreement(columns: list[dict], reference: list[dict]) -> list[dict]:
    """Per (rho, E class, regime) statistics of DKX against DKES, rounded to 0.1% (D31*: 1e-3).

    ``columns`` are the record's columns (geometry and DKX ``D*`` per ``cmul``), ``reference`` the
    DKES points. Only these statistics are stored: they do not reveal a DKES value.
    """
    out: list[dict] = []
    for rho in dict.fromkeys(c["rho"] for c in columns):
        for e_class in ("zero", "finite"):
            for name, lo, hi in REGIMES:
                d11, d33, d31, inside = [], [], [], []
                for col in columns:
                    if col["rho"] != rho or (col["efield"] == 0.0) != (e_class == "zero"):
                        continue
                    for row in col["rows"]:
                        if not lo <= row["cmul"] <= hi:
                            continue
                        ref = next((r for r in reference if r["rho"] == rho and abs(r["cmul"] / row["cmul"] - 1) < 1e-3
                                    and abs(r["efield"] - col["efield"]) <= 1e-9 + 1e-3 * col["efield"]), None)
                        if ref is None:
                            continue
                        b = reference_beidler(ref, col["geometry"])
                        d11.append(abs(row["dkx"]["D11_star"] / b["D11_star"] - 1.0))
                        gap = abs(row["dkx"]["D11_star"] - b["D11_star"])
                        inside.append(gap <= b["D11_err"] + row.get("dkx_err", {}).get("D11_star", 0.0))
                        d33.append(abs(row["dkx"]["D33_star"] / b["D33_star"] - 1.0))
                        d31.append(abs(row["dkx"]["D31_star"] - b["D31_star"]))
                if not d11:
                    continue
                out.append({
                    "rho": rho, "efield": e_class, "regime": name, "points": len(d11),
                    "d11_median_pct": round(100 * float(np.median(d11)), 1), "d11_max_pct": round(100 * max(d11), 1),
                    "d33_max_pct": round(100 * max(d33), 1),
                    "d31_max_abs": None if e_class == "zero" else round(max(d31), 3),
                    "d11_inside": sum(inside),
                })
    return out


def deck_text(boozer: Path, rho: float, grid: tuple[int, int, int], spectrum: str = "file") -> str:
    """The Boozer-file deck, or (``spectrum="dkes"``) a geometryScheme 13 deck of the DKES spectrum.

    The DKES deck carries the ``|b_mn| > 1e-4 B00`` modes, ``iota`` and ``g`` of the ``.dk`` header with
    B00 = 1, and the ``psiAHat`` that gives the Boozer-file ``r_hat`` at this radius, so the D*
    normalization and the field mapping are those of the file and only the spectrum differs.
    """
    rn = max(float(rho), FIRST_SURFACE_RN + 1e-7)
    text = DECK.format(boozer=boozer, rho=rn, nt=grid[0], nz=grid[1], nxi=grid[2])
    if spectrum == "file":
        return text
    root = dkes_dir()
    if spectrum != "dkes" or root is None:
        raise ValueError(f"spectrum must be 'file' or 'dkes' (the latter needs DKX_DKES_HYDRA_DIR), got {spectrum!r}")
    block = read_dk((root / DK_FILE).read_text())[str(rho)]
    r_hat = surface_geometry(boozer, rho)["r"]
    modes = "".join(f"  boozer_bmnc({m},{n}) = {b:.7e}\n" for m, n, b in block["modes"])
    geometry = (f"  geometryScheme = 13\n  inputRadialCoordinate = 3\n  rN_wish = {float(rho):.16e}\n  Nperiods = 4\n"
                f"  iota = {block['iota']:.16e}\n  GHat = {block['g']:.16e}\n  IHat = 0.0\n"
                f"  psiAHat = {r_hat**2 / (2 * float(rho) ** 2):.16e}\n  aHat = {A_MINOR}\n{modes}")
    return re.sub(r"(?s)(&geometryParameters\n).*?(/\n)", lambda m: m.group(1) + geometry + m.group(2), text, count=1)


def surface_geometry(boozer: Path, rho: float, spectrum: str = "file") -> dict[str, float]:
    """DKX's flux-surface constants at ``rho`` from a minimal solve."""
    from dkx.monoenergetic import monoenergetic_database

    with tempfile.TemporaryDirectory() as tmp:
        deck = Path(tmp) / "probe.namelist"
        deck.write_text(deck_text(boozer, rho, (5, 5, 4), spectrum))
        db = monoenergetic_database(deck, [1.0], [0.0], tol=1e-6)
    return {
        "g": float(db.g_hat), "I": float(db.i_hat), "iota": float(db.iota), "b0": float(db.b0_over_bbar),
        "r": float(db.r_hat), "nud": float(db.nu_d_hat_x0), "x0": float(db.x0), "w0": float(db.w0),
        "delta": float(db.delta), "fsab2": float(np.ravel(db.fsab_hat2)[0]),
    }


def dkes_psi_p(geometry: dict[str, float], rho: float | str) -> float:
    """DKES's ``psip = d psi/d r`` with ``r = rho a``: ``2 psi/(rho a) = B0 r_hat^2/(rho a)``.

    DKES takes ``weov = efield/psip`` (``cescale.f``) and reports ``L11`` per ``(d/dr)^2``. Rerunning DKES
    on the ``.dk`` spectrum reproduces its finite-``efield`` rows with this ``psip`` (within 0.5-3% at
    ``cmul`` 10 and 1e-3), not with ``B0 r_hat`` or ``B0 rho a``.
    """
    return geometry["b0"] * geometry["r"] ** 2 / (float(rho) * A_MINOR)


def run(boozer: Path, out: Path, grid: tuple[int, int, int], rhos, efields, cmuls, spectrum: str = "file") -> None:
    """DKX D* at ``cmul x efield`` for each rho; ``efield = E_r/(v B00)``, ``cmul = nu_D/v`` [1/m]."""
    from dkx.monoenergetic import monoenergetic_database

    results = json.loads(out.read_text()) if out.exists() else {}
    for rho in rhos:
        geometry = surface_geometry(boozer, rho, spectrum)
        g = {k: geometry[k] for k in ("iota", "b0")} | {"g_hat": geometry["g"]}
        nu_prime_per_cmul = nu_prime_for_nu_over_v(1.0, i_hat=geometry["I"], nu_d_hat_x0=geometry["nud"],
                                                   g_hat=g["g_hat"], iota=g["iota"], b0_over_bbar=g["b0"])
        for efield in efields:
            key = f"{rho}|{efield}"
            if key in results:
                continue
            e_star = 0.0 if efield == 0.0 else e_star_for_er_over_v(
                efield * g["b0"], g_hat=g["g_hat"], iota=g["iota"], b0_over_bbar=g["b0"], psi_p=dkes_psi_p(geometry, rho))
            with tempfile.TemporaryDirectory() as tmp:
                deck = Path(tmp) / "case.namelist"
                deck.write_text(deck_text(boozer, rho, grid, spectrum))
                start = time.time()
                db = monoenergetic_database(deck, [c * nu_prime_per_cmul for c in cmuls], [e_star], tol=1e-8)
            results[key] = {
                "geometry": geometry, "grid": list(grid), "spectrum": spectrum, "efield": efield, "e_star": e_star,
                "cmul": list(cmuls),
                "seconds": time.time() - start,
                **{n: np.ravel(getattr(db, f"{n}_star")).tolist() for n in ("d11", "d13", "d31", "d33")},
            }
            out.write_text(json.dumps(results))
            print(key, f"{results[key]['seconds']:.0f} s", flush=True)


GATES = {"cmul_min": 1e-3, "d11_rel": 0.25, "d33_rel": 0.01, "d31_abs": 0.003}
EXCLUDED = [{"rho": "0.875", "efield": 0.0, "coefficient": "D11_star", "reason": "the .dk rows at efield = 0 are about 190x below DKES rerun on the listed spectrum (cmul 10: L11 = 681.2), which DKX reproduces (D11* 362.10 against DKES 362.09 at cmul 0.1); the near-resonant (13, 3) harmonic makes them large"}]
EXCLUSIONS = [
    "cmul below 1e-3 is reported, not gated: the .dk error columns are not DKES variational bounds and the IPP rows there are not reproduced by DKES rerun on the listed spectrum (docs/benchmarks/dkes_hydra.md)",
    "the .dk rows at efield = 0 carry a normalization 9-13% apart from the rows at efield > 0 of the same radius (DKES rerun); they are compared but not gated beyond the plateau gate",
    "D31* at efield = 0 is not compared: DKES returns noise of either sign at its roundoff floor",
    "the DKES values cannot be redistributed: the record stores agreement statistics per regime, and the audit recomputes them only when DKX_DKES_HYDRA_DIR is set",
    "NTX is compared in its own repository (uwplasma/NTX#40), not in this record",
]


def reference_beidler(row: dict, geometry: dict) -> dict[str, float]:
    """Beidler D* of a raw ``.dk`` row (B00 = 1, ``psip`` of :func:`dkes_psi_p`) and its error ``D11_err``."""
    unit = {"r": geometry["r"], "b0": 1.0}
    b = dkes_to_beidler(d11=-row["d11"], d31=row["d13"], d13=row["d13"], d33=-row["d33"], nu_over_v=row["cmul"],
                        g_hat=row["g"], iota=row["iota"], b0_over_bbar=1.0, r_hat=geometry["r"],
                        d33_spitzer=2.0 * row["b2"] / (3.0 * row["cmul"]), psi_p=dkes_psi_p(unit, row["rho"]))
    return {"D11_star": b["D11_star"], "D31_star": b["D31_star"], "D33_star": b["D33_star"],
            "D11_err": abs(b["D11_star"] / row["d11"]) * row["e11"] if row["d11"] else math.inf}


def build_record(raw_files: list[Path], *, environment: dict, source: dict, boozer: Path, convergence: dict) -> dict:
    """Join the DKX columns with the DKES reference; the audit recomputes everything stored here."""
    import hashlib

    raw: dict = {}
    for path in raw_files:
        raw.update(json.loads(path.read_text()))
    reference = reference_rows()
    columns = []  # DKX values and geometry only: the DKES points are not stored
    for key in sorted(raw, key=lambda k: (float(k.split("|")[0]), float(k.split("|")[1]))):
        rho, efield = key.split("|")
        col = raw[key]
        rows = []
        for ref in reference:
            if ref["rho"] != rho or abs(ref["efield"] - float(efield)) > 1e-9 + 1e-3 * float(efield):
                continue
            idx = [i for i, c in enumerate(col["cmul"]) if abs(c / ref["cmul"] - 1.0) < 1e-3]
            if not idx:
                continue
            i = idx[0]
            row = {"cmul": ref["cmul"], "dkx": {"D11_star": col["d11"][i], "D31_star": col["d31"][i], "D33_star": col["d33"][i]}}
            if (col.get("err") or [None] * len(col["cmul"]))[i]:  # |fine - coarse grid| per coefficient
                row["dkx_err"] = {f"D{k[1:]}_star": float(f"{v:.3g}") for k, v in col["err"][i].items()}
            rows.append(row)
        if rows:
            columns.append({"rho": rho, "efield": float(efield), "geometry": col.get("geometry") or col["geom"], "grid": col["grid"],
                            "spectrum": col.get("spectrum", "file"), "rows": sorted(rows, key=lambda r: -r["cmul"])})
    sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()  # noqa: E731
    return {
        "schema": "dkx.dkes_hydra_np04.v2",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "claim_scope": "hydra_np04_dkes_monoenergetic_pas_dkes_trajectories_seven_radii",
        "source": source,
        "environment": environment,
        "reference": {
            "provenance": "DKES, IPP, hydra_Np04_20190108: the raw output hydra_Np04_20190108.dk (|b_mn| > 1e-4 B00) with its per-point error columns, supplied by the repository owner, not redistributable: only agreement statistics are stored",
            "dkes_dir_env": "DKX_DKES_HYDRA_DIR", "boozer_env": "DKX_HYDRA_BOOZER",
            "boozer_file": boozer.name, "boozer_sha256": sha(boozer), "boozer_bytes": boozer.stat().st_size,
        },
        "normalization": {
            "nu_prime": "nuPrime = cmul |G + iota I| / (B0 nuD(x0)) (nu_prime_for_nu_over_v)",
            "e_star": "EStar = efield |G| (rho a)/(|iota| r_hat^2) = e_star_for_er_over_v with the DKES psip = d psi/d r = B0 r_hat^2/(rho a), r = rho a",
            "d11": "D11* = -D11_dk 8 |g| iota/pi (r_hat/(rho a))^2 (dkes_to_beidler, B00 = 1, the same psip); its error uses the .dk e11 column",
            "d33": "D33* = -D33_dk / (2 <b^2>/(3 cmul)): D33* = 1 at cmul = 10 at every radius",
        },
        "gates": GATES,
        "excluded": EXCLUDED,
        "columns": columns,
        "agreement": agreement(columns, reference),
        "convergence": convergence,
        "exclusions": EXCLUSIONS,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("out", type=Path)
    p_run.add_argument("--boozer", type=Path, default=os.environ.get("DKX_HYDRA_BOOZER"))
    p_run.add_argument("--grid", type=int, nargs=3, default=(17, 41, 96))
    p_run.add_argument("--rho", nargs="+", default=["0.12247", "0.25", "0.375", "0.5", "0.625", "0.75", "0.875"])
    p_run.add_argument("--efield", type=float, nargs="+", default=[0.0, 0.01, 0.03])
    p_run.add_argument("--cmul", type=float, nargs="+", default=[m * 10.0**k for k in range(-6, 1) for m in (1, 3)][:-1] + [10.0])
    p_run.add_argument("--spectrum", choices=("file", "dkes"), default="file")
    p_rec = sub.add_parser("record")
    p_rec.add_argument("raw", type=Path, nargs="+")
    p_rec.add_argument("--boozer", type=Path, default=os.environ.get("DKX_HYDRA_BOOZER"))
    p_rec.add_argument("--meta", type=Path, required=True, help="JSON with source, environment, convergence")
    args = parser.parse_args()
    if args.cmd == "record":
        meta = json.loads(args.meta.read_text())
        RECORD.write_text(json.dumps(build_record(args.raw, environment=meta["environment"], source=meta["source"],
                                                  boozer=Path(args.boozer), convergence=meta["convergence"]), indent=1) + "\n")
        return 0
    if args.cmd == "run":
        if args.boozer is None:
            parser.error("--boozer or DKX_HYDRA_BOOZER is required")
        run(Path(args.boozer), args.out, tuple(args.grid), [float(r) for r in args.rho], args.efield, sorted(set(args.cmul)),
            spectrum=args.spectrum)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
