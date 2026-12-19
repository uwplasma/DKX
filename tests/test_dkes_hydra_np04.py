"""DKX against DKES on the HELIAS reactor hydra_Np04_20190108 (IPP).

The DKES values cannot be redistributed, so the repository holds only DKX values and
agreement statistics (``validation/dkes_hydra_np04_v1.json``). The tests that need the DKES
values read them from ``DKX_DKES_HYDRA_DIR`` (the raw DKES output ``hydra_Np04_20190108.dk``),
the one that runs DKX from ``DKX_HYDRA_BOOZER`` (J. Geiger, IPP, 19 MB); both skip when unset.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from tools.paper_benchmarks.audit_dkes_hydra_np04 import audit
from tools.paper_benchmarks.run_dkes_hydra_np04 import dkes_dir, read_dk, reference_beidler, reference_rows
from tools.release.artifacts import dkes_transport_to_beidler

ROOT = Path(__file__).resolve().parents[1]
RECORD = json.loads((ROOT / "validation/dkes_hydra_np04_v1.json").read_text())
GEOMETRY = {c["rho"]: c["geometry"] for c in RECORD["columns"]}
BOOZER = os.environ.get("DKX_HYDRA_BOOZER")
needs_dkes = pytest.mark.skipif(dkes_dir() is None, reason="DKX_DKES_HYDRA_DIR (private .dk output) not set")
# A made-up block in the .dk layout (not DKES data): header, spectrum ending at c-1, then (row, > line) pairs.
DK_SAMPLE = """ c test  at rho=0.5  (|b_mn| > 1.e-4)
  1.0094 23.6180  1.0  0.9590 0.35755 0.37985 0.98000  r,R,B,io,xkn,ft,<b^2>
 >    -2.43809+01   0.0000E+00   1.0000E+00     cur_pol=g, cur_tor=I, B_00
 c 0   0  1.0000000
 c 1   1 -0.0500000
 c-1   0  0.0
  1.000E+01   0.000E+00  -2.00000E+00   1.00000E-09  -6.53333E-02
 >3           784   100   7.99361E-15   4.22430E-16   2.57521E-16
  1.000E-06   1.000E-02  -3.00000E+02   2.00000E+00  -4.00000E+04
 >3           784   100   3.00000E+01   1.00000E-01   2.00000E+02
"""


def test_record_stores_no_dkes_values() -> None:
    text = json.dumps([RECORD["columns"], RECORD["agreement"]])
    assert not (ROOT / "validation/dkes_hydra_np04.csv").exists()
    assert all(token not in text for token in ("D11_S", "D13_S", "D31_S", "D33_S", "Erstar", "nuprime", "e11", "d11\""))
    assert {k for col in RECORD["columns"] for row in col["rows"] for k in row} <= {"cmul", "dkx", "dkx_err"}


def test_dk_reader_and_reference_conversion() -> None:
    """The .dk layout, the Fortran exponent without ``E``, and the closed-form D* of a raw row."""
    import math

    block = read_dk(DK_SAMPLE)["0.5"]
    assert block["g"] == pytest.approx(24.3809) and block["iota"] == 0.959 and block["b2"] == 0.98
    assert block["modes"] == [(0, 0, 1.0), (1, 1, -0.05)]
    assert [r["cmul"] for r in block["rows"]] == [10.0, 1e-6] and block["rows"][1]["e11"] == 30.0
    row = {"rho": "0.5", **block["rows"][0], **{k: block[k] for k in ("r", "iota", "b2", "g")}}
    r_hat = 0.97
    b = reference_beidler(row, {"r": r_hat})
    psi_ratio = r_hat / (0.5 * 2.01879)  # psip/(B0 r_hat) with psip = r_hat^2/(rho a), B00 = 1
    assert b["D11_star"] == pytest.approx(2.0 * 8 * 24.3809 * 0.959 / math.pi * psi_ratio**2, rel=1e-12)
    assert b["D33_star"] == pytest.approx(6.53333e-2 / (2 * 0.98 / 30.0), rel=1e-12)  # collisional limit: 1.0000
    low = reference_beidler({"rho": "0.5", **block["rows"][1], **{k: block[k] for k in ("r", "iota", "b2", "g")}}, {"r": r_hat})
    assert low["D11_err"] == pytest.approx(low["D11_star"] * 30.0 / 300.0, rel=1e-12)


def test_runner_maps_efield_and_cmul_with_the_dkes_conventions(monkeypatch, tmp_path: Path) -> None:
    """E* from DKES's psip = d psi/d r with r = rho a, and nu' with |G + iota I| (fails with r_hat or |G|)."""
    from tools.paper_benchmarks import run_dkes_hydra_np04 as runner

    geometry = {"g": 125.0, "I": 3.0, "iota": -0.94, "b0": 5.1, "r": 1.46, "nud": 0.836, "x0": 1.0, "w0": 1.0,
                "delta": 1e-3, "fsab2": 26.0}
    calls = {}

    class Fake:
        d11_star = d13_star = d31_star = d33_star = np.ones((1, 1))

    def fake_database(deck, nu_primes, e_stars, tol):
        calls["nu"], calls["e"] = list(nu_primes), list(e_stars)
        return Fake()

    monkeypatch.setattr(runner, "surface_geometry", lambda *a, **k: geometry)
    monkeypatch.setattr("dkx.monoenergetic.monoenergetic_database", fake_database)
    runner.run(tmp_path / "boozer.bc", tmp_path / "out.json", (5, 5, 4), ["0.75"], [0.01], [1e-4])
    rho_a = 0.75 * 2.01879
    assert calls["e"][0] == pytest.approx(0.01 * (125.0 / 5.1) * rho_a / (0.94 * 1.46**2), rel=1e-12)
    assert calls["nu"][0] == pytest.approx(1e-4 * abs(125.0 - 0.94 * 3.0) / 5.1 / 0.836, rel=1e-12)


def test_run_command_accepts_the_documented_spectrum_option(monkeypatch, tmp_path: Path) -> None:
    """``run --spectrum dkes`` (the documented command) parses and reaches run(); the default is the file."""
    from tools.paper_benchmarks import run_dkes_hydra_np04 as runner

    seen = []
    monkeypatch.setattr(runner, "run", lambda *a, **k: seen.append((a, k)))
    for extra, expected in (([], "file"), (["--spectrum", "dkes"], "dkes")):
        monkeypatch.setattr("sys.argv", ["run_dkes_hydra_np04.py", "run", str(tmp_path / "o.json"), "--boozer", "b.bc", *extra])
        assert runner.main() == 0
        assert seen[-1][1].get("spectrum") == expected


@needs_dkes
def test_collisional_limit_of_the_reference_is_d33_star_one() -> None:
    """The raw D33 column with the Spitzer scale 2 <b^2>/(3 cmul) gives D33* = 1 at cmul = 10, every radius."""
    rows = [r for r in reference_rows() if r["cmul"] == 10.0 and r["efield"] == 0.0]
    assert {r["rho"] for r in rows} == set(GEOMETRY)
    for row in rows:
        assert reference_beidler(row, GEOMETRY[row["rho"]])["D33_star"] == pytest.approx(1.0, abs=1.5e-3)


def test_closed_form_conversion_is_the_dkx_function() -> None:
    from dkx.monoenergetic import monoenergetic_dstar_from_transport_matrix as dkx_dstar

    g = GEOMETRY["0.25"]
    tm = [[-2.0e-3, 1.0e-5], [3.0e-5, 2.9742e-3]]
    mine = dkes_transport_to_beidler(tm, cmul=10.0, geometry=g)
    theirs = dkx_dstar(
        tm, nu_prime=mine["nu_prime"], delta=g["delta"], g_hat=g["g"], i_hat=g["I"], iota=g["iota"],
        b0_over_bbar=g["b0"], fsab_hat2=g["fsab2"], r_hat=g["r"], x0=g["x0"], w0=g["w0"], nu_d_hat_x0=g["nud"],
    )
    for key, value in (("D11_star", theirs.d11_star), ("D13_star", theirs.d13_star),
                       ("D31_star", theirs.d31_star), ("D33_star", theirs.d33_star)):
        assert mine[key] == pytest.approx(float(value), rel=1e-12)


def test_sealed_comparison_passes_its_gates() -> None:
    report = audit(dkes_directory=None if dkes_dir() is None else dkes_dir())
    assert report["pass"], report["errors"][:3]


@needs_dkes
def test_stored_statistics_are_the_ones_of_the_private_dkes_data() -> None:
    assert audit()["recomputed_from_dkes"] is True


@pytest.mark.skipif(not (BOOZER and Path(BOOZER).is_file()), reason="DKX_HYDRA_BOOZER (hydra_Np04 Boozer file) not set")
def test_dkx_reproduces_dkes_on_the_boozer_file(tmp_path: Path) -> None:
    from tools.paper_benchmarks.run_dkes_hydra_np04 import run

    if dkes_dir() is None:
        pytest.skip("DKX_DKES_HYDRA_DIR not set")
    cmuls = [1.0, 0.03]
    out = tmp_path / "raw.json"
    run(Path(BOOZER), out, (13, 33, 48), ["0.25"], [0.01], cmuls)
    column = json.loads(out.read_text())["0.25|0.01"]
    for i, cmul in enumerate(cmuls):
        row = next(r for r in reference_rows() if r["rho"] == "0.25" and abs(r["cmul"] / cmul - 1) < 1e-9 and abs(r["efield"] - 0.01) < 1e-9)
        ref = reference_beidler(row, column["geometry"])
        assert column["d33"][i] == pytest.approx(ref["D33_star"], rel=5e-3)
        assert column["d11"][i] == pytest.approx(ref["D11_star"], rel=0.15)


def test_bc_header_accepts_trailing_text_of_the_ipp_files() -> None:
    from dkx.boozer_bc import _parse_bc_header_line

    ints, reals = _parse_bc_header_line(
        "   36   36   99    4 -6.120000E+01   2.01879  23.61794   2.02211  23.54054 1900.0072   original: a=1.84957 m"
    )
    assert ints == [36, 36, 99, 4]
    assert reals[:2] == [-61.2, 2.01879]
    with pytest.raises(ValueError):
        _parse_bc_header_line("1 2 3 4 5 text")
