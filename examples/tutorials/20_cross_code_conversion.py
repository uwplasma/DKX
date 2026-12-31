"""Tutorial 20 -- comparing with YANCC, SFINCS and MONKES: every normalization in one table.

Converts raw monoenergetic transport tables from YANCC (DSHAPE, NCSX), MONKES
(W7-X EIM), and a live RHSMode 3 SFINCS deck into DKX's Beidler ``D*``
convention using :mod:`dkx.monoenergetic`, checks each coefficient against a
2% gate, and shows the ``D11*`` shift caused by radial-coordinate differences
and the ``EStar``-to-``E_r`` conversion.

For a stellarator profile with pitch-angle scattering in Boozer coordinates,
see ``05_boozer_geometry.toml``. The monoenergetic comparison here needs the
SFINCS namelist below because the profile deck cannot express RHSMode 3.

Run:              python examples/tutorials/20_cross_code_conversion.py
Runtime:          about 5 s on a laptop CPU, compilation included.
"""

# 1. Imports
from pathlib import Path

import dkx
from dkx.monoenergetic import (
    compare_cross_code_artifact,
    compare_sfincs_oracle_dstar,
    convert_e_star,
    cross_code_gate_passed,
    format_cross_code_table,
)

# 2. Input parameters
ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "validation" / "independent_cross_code_v1.json"  # sealed YANCC/MONKES/DKX values
DECK = ROOT / "tests" / "ref" / "monoenergetic_PAS_tiny_scheme1.input.namelist"  # SFINCS deck
ORACLE = ROOT / "tests" / "ref" / "monoenergetic_PAS_tiny_scheme1.sfincsOutput.h5.xz"  # Fortran v3
OUT = ROOT / "examples" / "output" / Path(__file__).stem
GATE = 0.02  # relative-error gate per coefficient
E_STAR = 0.1  # DKX/SFINCS EStar converted to E_r and YANCC E* below
# YANCC's radial convention for DSHAPE: dpsi/dr = Phi_edge rho / (pi a_minor).
YANCC_DSHAPE = {"phi_edge": 1.0, "a_minor": 1.198365553577037}

# 3. Run
rows, radial_effect = compare_cross_code_artifact(ARTIFACT, dshape_radial=YANCC_DSHAPE)

print("DKX SFINCS transport matrix: preparing the first solve (includes compilation)")
run = dkx.run_transport_matrix(DECK, emit=print)
print("DKX SFINCS transport matrix: solve complete")
sfincs_rows, sfincs_constants = compare_sfincs_oracle_dstar(run, ORACLE, label="SFINCS tiny")
rows.extend(sfincs_rows)

# 4. Plot, save and print
OUT.mkdir(parents=True, exist_ok=True)
lines, errors = format_cross_code_table(rows, gate=GATE)
(OUT / "table.txt").write_text("\n".join(lines) + "\n")
print(f"saved {OUT / 'table.txt'}")
print("\n=== Summary ===")
print(f"  {'case':<14} {'coef':<5} {'DKX':>13} {'reference':>13} {'converted':>13} {'rel. err':>9}")
for line in lines:
    print("  " + line)
print("  reference is the raw table value (YANCC/MONKES: DKES-scaled D_ij; SFINCS: transportMatrix entry);")
print("  converted is the same value in DKX's Beidler D* convention")
e_conv = convert_e_star(E_STAR, sfincs_constants)
print(
    f"\n  EStar={E_STAR:g} on the SFINCS deck: E_r/(v B0)={e_conv['v_e']:.4e} (YANCC E*), "
    f"E_r={e_conv['e_r_kV_per_m']:.4f} kV/m, "
    f"dPhiHatdpsiHat={e_conv['dphi_hat_dpsi_hat']:.4f}"
)
passed, max_error = cross_code_gate_passed(errors, gate=GATE)
print(
    f"  largest relative error {max_error:.2e} against the {GATE:.0%} gate: "
    f"{'pass' if passed else 'FAIL'}"
)
print(
    "  D11* shift if the radial convention (psi_p / (B0 r_hat))^2 were left out: "
    + ", ".join(f"{name} {shift:.1%}" for name, shift in radial_effect.items())
)
