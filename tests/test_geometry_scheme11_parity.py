from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dkx.operator_build import _geometry_and_radial
from dkx.inputs import load_sfincs_input
from dkx.run import _grids_from_input


def test_geometry_scheme11_matches_fortran_fixture() -> None:
    """Parity-check `geometryScheme=11` Boozer geometry against a frozen Fortran fixture.

    The fixture arrays were extracted from SFINCS v3 for a small (Ntheta=5, Nzeta=5) case.
    """
    here = Path(__file__).parent
    input_path = here / "ref" / "magdrift_1species_tiny.input.namelist"
    fixture_path = here / "ref" / "magdrift_1species_tiny.geometry.npz"

    # CI only checks out the dkx repo; the upstream `sfincs/` folder is not available.
    # Force equilibriumFile resolution to use our vendored fixture directory.
    eq_dir = str(here / "ref")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DKX_EQUILIBRIA_DIRS", eq_dir)

        inp = load_sfincs_input(input_path)
        raw = inp.raw
        grids = _grids_from_input(inp, raw)
        geom, _radial = _geometry_and_radial(nml=raw, grids=grids)

    mapping = {
        "BHat": np.asarray(geom.b_hat),
        "dBHatdtheta": np.asarray(geom.db_hat_dtheta),
        "dBHatdzeta": np.asarray(geom.db_hat_dzeta),
        "dBHatdpsiHat": np.asarray(geom.db_hat_dpsi_hat),
        "DHat": np.asarray(geom.d_hat),
        "BHat_sub_psi": np.asarray(geom.b_hat_sub_psi),
        "dBHat_sub_psi_dtheta": np.asarray(geom.db_hat_sub_psi_dtheta),
        "dBHat_sub_psi_dzeta": np.asarray(geom.db_hat_sub_psi_dzeta),
        "BHat_sub_theta": np.asarray(geom.b_hat_sub_theta),
        "BHat_sub_zeta": np.asarray(geom.b_hat_sub_zeta),
        "dBHat_sub_theta_dpsiHat": np.asarray(geom.db_hat_sub_theta_dpsi_hat),
        "dBHat_sub_zeta_dpsiHat": np.asarray(geom.db_hat_sub_zeta_dpsi_hat),
    }

    with np.load(fixture_path) as z:
        for key, arr in mapping.items():
            ref = np.asarray(z[key], dtype=np.float64)
            if ref.ndim == 2:
                ref = ref.T
            got = np.asarray(arr, dtype=np.float64)
            assert got.shape == ref.shape
            # Geometric quantities include many transcendental evaluations and long reductions,
            # so we allow small platform-dependent differences.
            np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-8, err_msg=f"Mismatch for {key}")


def _geometry_from_deck(tmp_path: Path, equilibrium: Path, scheme: int, extra: str = ""):
    deck = tmp_path / f"deck_{equilibrium.stem}_{len(extra)}.namelist"
    deck.write_text(
        f'&general\n/\n&geometryParameters\n  geometryScheme = {scheme}\n  equilibriumFile = "{equilibrium}"\n'
        f"  rN_wish = 0.5\n  VMECRadialOption = 0\n{extra}/\n&speciesParameters\n/\n&physicsParameters\n/\n"
        "&resolutionParameters\n  Ntheta = 15\n  Nzeta = 15\n  Nxi = 4\n  Nx = 2\n/\n"
    )
    inp = load_sfincs_input(deck)
    geom, _radial = _geometry_and_radial(nml=inp.raw, grids=_grids_from_input(inp, inp.raw))
    return {k: np.asarray(getattr(geom, k)) for k in ("b_hat", "db_hat_dtheta", "db_hat_dzeta", "db_hat_dpsi_hat", "d_hat")}


@pytest.mark.parametrize(("scheme", "threshold"), [(11, 1e-3), (12, 0.06)])
def test_min_bmn_to_load_drops_the_boozer_harmonics_v3_skips(tmp_path: Path, scheme: int, threshold: float) -> None:
    """``min_Bmn_to_load`` on a ``.bc`` deck equals deleting the modes v3 ``geometry.F90`` does not load.

    v3 skips a harmonic of schemes 11 and 12 while reading when ``|B_mn|`` in the file (the cosine column for
    scheme 12) is not above ``min_Bmn_to_load``; the (0,0) line is always read. The reference is the same file
    with those lines deleted, read with no threshold. W7-X standard (scheme 11, 1e-3 T against B00 = 2.8 T)
    and the tiny non-stellarator-symmetric file (scheme 12, 0.06: drops the mode of the inner surface only).
    """
    from dkx.paths import resolve_existing_path

    source = (
        resolve_existing_path(Path("w7x_standardConfig.bc")).path
        if scheme == 11
        else Path(__file__).parent / "ref" / "nonStelSym_tiny_geometryScheme12.bc"
    )
    column = 5 if scheme == 11 else 8  # m, n, R, Z, Dz, B  /  m, n, Rc, Rs, Zc, Zs, Dc, Ds, Bc, Bs
    kept, dropped = [], 0
    for line in source.read_text().splitlines():
        tokens = line.split()
        is_mode = len(tokens) == (6 if scheme == 11 else 10) and all(t.lstrip("-").isdigit() for t in tokens[:2])
        if is_mode and tokens[:2] != ["0", "0"] and abs(float(tokens[column])) <= threshold:
            dropped += 1
            continue
        kept.append(line)
    assert dropped > 0
    filtered = tmp_path / f"filtered{source.suffix}"
    filtered.write_text("\n".join(kept) + "\n")
    got = _geometry_from_deck(tmp_path, source, scheme, f"  min_Bmn_to_load = {threshold}\n")
    reference = _geometry_from_deck(tmp_path, filtered, scheme)
    full = _geometry_from_deck(tmp_path, source, scheme)
    for key, value in reference.items():
        np.testing.assert_allclose(got[key], value, rtol=1e-12, atol=1e-14, err_msg=key)
    assert np.max(np.abs(full["b_hat"] - got["b_hat"])) > 1e-4
    # The output path (writer) also builds |grad psi|^2 from the R, Z and toroidal-shift harmonics of the kept modes.
    from dkx.magnetic_geometry import FluxSurfaceGeometry

    theta, zeta = np.linspace(0, 2 * np.pi, 15, endpoint=False), np.linspace(0, 2 * np.pi / 5, 15, endpoint=False)
    metric = lambda path, t: np.asarray(FluxSurfaceGeometry.from_boozer(  # noqa: E731
        path, theta=theta, zeta=zeta, r_n_wish=0.5, vmec_radial_option=0, geometry_scheme=scheme,
        min_bmn_to_load=t, compute_gpsipsi=True).gpsipsi)
    np.testing.assert_allclose(metric(source, threshold), metric(filtered, 0.0), rtol=1e-12, atol=1e-14)
