"""The `dkx --plot` panels and the representative run.

Two properties matter more than pixel layout. The panels must render from
*Fortran* SFINCS output as well as DKX's -- both are ``sfincsOutput.h5`` in the
same layout, so a reader that only works on one of them is a bug. And a panel
that cannot be drawn must say so rather than leave an empty axis, which a reader
would take for zero.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt  # noqa: E402

from dkx.representative import (  # noqa: E402
    DEFAULT_RESOLUTION,
    _panel_bootstrap,
    _panel_modB,
    _panel_monoenergetic,
    plot_representative,
)

REF = Path(__file__).parent / "ref"


def test_dkx_wout_decks_read_the_full_nyquist_tables(monkeypatch):
    """``dkx wout_XXX.nc`` writes its own decks; neither may fall back to the SFINCS cut."""
    import dkx.run
    from dkx import representative
    from dkx.inputs import parse_sfincs_input_text, sfincs_input_from_raw

    seen = []

    def capture(inp, **_kwargs):
        seen.append(inp.geometry.vmec_nyquist_option)
        raise RuntimeError("captured")

    monkeypatch.setattr(dkx.run, "run_transport_matrix", capture)
    monkeypatch.setattr(dkx.run, "run_profile", capture)
    wout = Path(__file__).parent / "ref/wout_up_down_asymmetric_tokamak.nc"
    deck = representative._MONOENERGETIC_TEMPLATE.format(equilibrium=str(wout))  # as run_representative does
    with pytest.raises(RuntimeError, match="captured"):
        representative.monoenergetic_scan(sfincs_input_from_raw(parse_sfincs_input_text(deck)))
    representative._profile_data(wout, quick=True)
    assert len(seen) >= 2 and set(seen) == {2}


def test_nxi_is_at_least_nzeta():
    """The pitch-angle grid must not be the coarsest axis.

    An earlier default of 25/41/20 came from a convergence scan run at a single
    mid collisionality, where Nxi appeared converged to 1e-07 at the lowest
    value tested.  That is exactly where the scan is blind: at LOW collisionality
    the pitch-angle resolution is what limits the answer, and the 1/nu branch is
    the part of a monoenergetic figure a reader cares about.  A one-collisionality
    scan cannot see that, so the constraint is pinned as a relation rather than a
    number.
    """
    assert DEFAULT_RESOLUTION["n_xi"] >= DEFAULT_RESOLUTION["n_zeta"]
    assert DEFAULT_RESOLUTION == {"n_theta": 25, "n_zeta": 25, "n_xi": 41}


def test_the_estar_grid_separates_the_regimes():
    """0, 0.1 and 0.3 put two curves in the same regime.

    Between zero field and E*=0.1 the D11 curves are nearly indistinguishable,
    so an intermediate point belongs near 1e-3 where the E x B suppression
    actually begins.
    """
    from dkx.representative import DEFAULT_E_STAR

    assert DEFAULT_E_STAR[0] == 0.0
    assert DEFAULT_E_STAR[1] < 1.0e-2, "intermediate EStar must resolve the onset"


def test_modB_labels_the_axis_that_actually_varies():
    """BHat is stored (zeta, theta); an axisymmetric run must not say zeta.

    The mismatch guard used to overwrite both coordinates with arange before the
    label was chosen, so every axisymmetric figure was labelled with the wrong
    angle -- correct-looking and wrong.
    """
    data = {"BHat": np.linspace(0.9, 1.1, 21).reshape(1, 21),
            "theta": np.linspace(0, 6.28, 21), "zeta": np.zeros(1)}  # fmt: skip
    fig, ax = plt.subplots()
    try:
        assert _panel_modB(ax, data)
        assert "theta" in ax.get_xlabel()
    finally:
        plt.close(fig)


def test_modB_handles_a_real_two_dimensional_surface():
    data = {"BHat": np.outer(np.linspace(0.9, 1.1, 8), np.linspace(1.0, 1.05, 6)),
            "theta": np.linspace(0, 6.28, 8), "zeta": np.linspace(0, 1.2, 6)}  # fmt: skip
    fig, ax = plt.subplots()
    try:
        assert _panel_modB(ax, data)
    finally:
        plt.close(fig)


def test_a_panel_with_no_data_reports_it_rather_than_drawing_nothing():
    fig, ax = plt.subplots()
    try:
        assert _panel_bootstrap(ax, {}) is False
    finally:
        plt.close(fig)


def test_the_monoenergetic_panel_needs_a_scan():
    fig, axes = plt.subplots(1, 3)
    try:
        assert _panel_monoenergetic(*axes, []) is False
        records = [{"nu_prime": 1e-2, "e_star": 0.0, "D11": -6.7e-4, "D31": -1e-4, "D33": 0.8},
                   {"nu_prime": 1e-1, "e_star": 0.0, "D11": -1.1e-3, "D31": -2e-4, "D33": 0.85}]  # fmt: skip
        assert _panel_monoenergetic(*axes, records) is True
    finally:
        plt.close(fig)


def test_the_figure_renders_with_nothing_at_all(tmp_path):
    """An empty input must still produce a figure that explains itself."""
    out = plot_representative(tmp_path / "empty.png")
    assert out.exists() and out.stat().st_size > 0


@pytest.mark.parametrize("deck", ["tokamak_1species_FPCollisions_noEr"])
def test_panels_render_from_a_real_output_file(tmp_path, deck):
    from dkx.representative import plot_output_file  # noqa: PLC0415
    from dkx.run import run_profile  # noqa: PLC0415

    src = Path(__file__).resolve().parents[1] / "examples" / "sfincs_examples" / deck
    if not (src / "input.namelist").exists():
        pytest.skip(f"{deck} not available")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_profile(src / "input.namelist", out_path=tmp_path / "out.h5", emit=None)
    out = plot_output_file(tmp_path / "out.h5", tmp_path / "panels.png")
    assert out.exists() and out.stat().st_size > 0


def test_ambipolar_roots_are_bracketed_not_solved():
    """The panel reports sign changes, so a reader sees how MANY roots there are.

    A Brent solve from one guess returns a single root and hides whether the
    device is in the ion-root regime or the ion/unstable/electron triplet --
    which is the physics the panel exists to show.
    """
    from dkx.representative import _ambipolar_roots

    single = [{"er": -4.0, "J_r": 2.4e-08}, {"er": -2.0, "J_r": -5.4e-08}]
    assert len(_ambipolar_roots(single)) == 1
    assert -4.0 < _ambipolar_roots(single)[0] < -2.0

    triplet = [{"er": -6.0, "J_r": 1.0}, {"er": -3.0, "J_r": -1.0},
               {"er": 0.0, "J_r": 1.0}, {"er": 3.0, "J_r": -1.0}]  # fmt: skip
    assert len(_ambipolar_roots(triplet)) == 3

    assert _ambipolar_roots([{"er": -1.0, "J_r": 1.0}, {"er": 1.0, "J_r": 2.0}]) == []


def test_a_nan_current_does_not_invent_a_root():
    from dkx.representative import _ambipolar_roots

    assert _ambipolar_roots([{"er": -1.0, "J_r": float("nan")},
                             {"er": 1.0, "J_r": -1.0}]) == []  # fmt: skip


def test_the_figure_grows_a_row_for_the_ambipolarity_panel(tmp_path):
    from dkx.representative import plot_representative

    recs = [{"er": -4.0, "J_r": 2.4e-08}, {"er": -2.0, "J_r": -5.4e-08}]
    out = plot_representative(tmp_path / "full.png", ambipolar=recs)
    assert out.exists() and out.stat().st_size > 0


# ---------------------------------------------------------------------------
# A binary file handed to the namelist reader must say what it is
# ---------------------------------------------------------------------------
def test_a_netcdf_handed_to_the_namelist_reader_is_named(tmp_path):
    """A wout is the other file a DKX user has in the directory.

    Without this, `read_text` dies with `UnicodeDecodeError: 'utf-8' codec can't
    decode byte 0xc8 in position 55` -- which says nothing about what was wrong
    or what to do, and sent a real user debugging their equilibrium instead of
    their command.
    """
    from dkx.namelist import read_sfincs_input

    fake = tmp_path / "wout_thing.nc"
    fake.write_bytes(b"CDF\x02" + b"\x00" * 64 + b"\xc8rubbish")
    with pytest.raises(ValueError) as excinfo:
        read_sfincs_input(fake)
    message = str(excinfo.value)
    assert "NetCDF" in message
    assert "not a SFINCS input namelist" in message
    assert "geometryScheme = 5" in message  # tells the user what to do instead


@pytest.mark.parametrize(
    ("signature", "expected"),
    [(b"\x89HDF\r\n\x1a\n", "HDF5"), (b"\x93NUMPY", "NumPy"), (b"PK\x03\x04", "zip")],
)
def test_other_binary_formats_are_named_too(tmp_path, signature, expected):
    from dkx.namelist import read_sfincs_input

    blob = tmp_path / "thing.bin"
    blob.write_bytes(signature + b"\x00" * 40 + b"\xff\xfe")
    with pytest.raises(ValueError, match=expected):
        read_sfincs_input(blob)


def test_an_unrecognised_binary_still_fails_clearly(tmp_path):
    """No signature match must not mean falling back to the opaque decode error."""
    from dkx.namelist import read_sfincs_input

    blob = tmp_path / "mystery.dat"
    blob.write_bytes(b"\xc8\xc9\xca\xcb" * 20)
    with pytest.raises(ValueError, match="not a text file"):
        read_sfincs_input(blob)


def test_a_real_namelist_still_parses(tmp_path):
    from dkx.namelist import read_sfincs_input

    deck = tmp_path / "input.namelist"
    deck.write_text("&physicsParameters\n  nu_n = 0.01\n/\n")
    assert read_sfincs_input(deck) is not None


# ---------------------------------------------------------------------------
# Radial profiles, named species, and the output file
# ---------------------------------------------------------------------------
def test_the_flux_panel_names_species_rather_than_numbering_them():
    """ "species 0" and "species 1" tell a reader nothing about which is which."""
    from dkx.representative import _species_labels

    assert _species_labels(2, [1.0, -1.0]) == ["ions", "electrons"]
    assert _species_labels(2, [-1.0, 1.0]) == ["electrons", "ions"]
    assert _species_labels(2) == ["ions", "electrons"]


def test_coincident_ambipolar_fluxes_are_drawn_once_and_explained():
    """At the root sum_s Z_s Gamma_s = 0, so a Z=+-1 pair has EQUAL fluxes.

    Two identical lines read as a rendering fault.  One labelled line says what
    is actually true.
    """
    from dkx.representative import _panel_radial_fluxes

    shared = [5.0e-9, 4.0e-9, 3.0e-9]
    profiles = [
        {"r": r, "particle_flux": [g, g], "heat_flux": [7.0e-8, 1.0e-8]}
        for r, g in zip((0.3, 0.5, 0.7), shared)
    ]
    fig, ax = plt.subplots()
    try:
        assert _panel_radial_fluxes(ax, profiles)
        labels = [line.get_label() for line in ax.get_lines()]
        assert any("ambipolar" in str(x) for x in labels), labels
        assert sum("Gamma" in str(x) or "\\Gamma" in str(x) for x in labels) == 1
    finally:
        plt.close(fig)


def test_distinct_fluxes_are_drawn_separately():
    """The collapse must not hide a genuine difference between species."""
    from dkx.representative import _panel_radial_fluxes

    profiles = [
        {"r": r, "particle_flux": [5.0e-9, 9.0e-9], "heat_flux": [7.0e-8, 1.0e-8]}
        for r in (0.3, 0.5)
    ]
    fig, ax = plt.subplots()
    try:
        assert _panel_radial_fluxes(ax, profiles)
        labels = [str(line.get_label()) for line in ax.get_lines()]
        assert sum("Gamma" in x for x in labels) == 2, labels
    finally:
        plt.close(fig)


def test_unbracketed_profile_keeps_closest_scan_observables(monkeypatch, tmp_path):
    """A missed root is explicit, but it no longer blanks Er and flux panels."""
    from types import SimpleNamespace

    from dkx import api
    from dkx import representative as rep

    moments = {
        "FSABjHat": np.asarray([-4.0, -3.0, -2.0]),
        "particleFlux_vm_psiHat": np.asarray([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]),
        "heatFlux_vm_psiHat": np.asarray([[10.0, 40.0], [20.0, 50.0], [30.0, 60.0]]),
    }
    monkeypatch.setattr(
        api,
        "batched_er_scan",
        lambda *_args, **_kwargs: SimpleNamespace(
            radial_current=np.asarray([3.0, 1.0, 2.0]), moments=moments
        ),
    )
    monkeypatch.setattr(
        rep, "resolve_plasma", lambda _path: (dict(rep.FALLBACK_PLASMA), "test")
    )
    monkeypatch.setattr(rep, "equilibrium_scalars", lambda _path: {})

    profiles = rep.radial_profiles(
        tmp_path / "wout.nc", surfaces=[0.5], er_values=[-2.0, 0.0, 2.0]
    )
    assert len(profiles) == 1
    profile = profiles[0]
    assert profile["evaluation_status"] == "no_bracketed_root"
    assert profile["evaluation_is_root"] is False
    assert profile["er_evaluated"] == pytest.approx(0.0)
    assert profile["radial_current_evaluated"] == pytest.approx(1.0)
    assert "er_ambipolar" not in profile
    assert profile["particle_flux"] == pytest.approx([2.0, 5.0])
    assert profile["heat_flux"] == pytest.approx([20.0, 50.0])

    fig, (boot_ax, flux_ax) = plt.subplots(1, 2)
    try:
        assert rep._panel_radial_bootstrap(boot_ax, profiles)
        assert rep._panel_radial_fluxes(flux_ax, profiles)
        assert "closest scanned" in boot_ax.get_title()
        assert "closest scanned" in flux_ax.get_title()
    finally:
        plt.close(fig)

    output = rep.write_representative_output(tmp_path / "closest.h5", profiles=profiles)
    import h5py

    with h5py.File(output, "r") as handle:
        assert handle["profiles/er_evaluated"][()] == pytest.approx([0.0])
        assert handle["profiles/radial_current_evaluated"][()] == pytest.approx([1.0])
        assert handle["profiles/evaluation_is_root"][()] == pytest.approx([0.0])
        assert handle["profiles/evaluation_status"].asstr()[()].tolist() == [
            "no_bracketed_root"
        ]


def test_radial_profile_solve_failures_are_retained(monkeypatch, tmp_path):
    """A failed surface is evidence, not a surface silently missing from the plot."""
    from dkx import api
    from dkx import representative as rep

    def fail(*_args, **_kwargs):
        raise RuntimeError("synthetic kinetic failure")

    monkeypatch.setattr(api, "batched_er_scan", fail)
    monkeypatch.setattr(
        rep, "resolve_plasma", lambda _path: (dict(rep.FALLBACK_PLASMA), "test")
    )
    monkeypatch.setattr(
        rep,
        "vmec_profile_status",
        lambda _path: {
            "status": "available",
            "pressure_representation": "sum_atan",
            "detail": "canonical test profile",
        },
    )
    monkeypatch.setattr(rep, "equilibrium_scalars", lambda _path: {})

    profiles = rep.radial_profiles(
        tmp_path / "wout.nc", surfaces=[0.25, 0.75], er_values=[-1.0, 1.0]
    )
    assert [p["r"] for p in profiles] == [0.25, 0.75]
    assert {p["evaluation_status"] for p in profiles} == {"solve_failure"}
    assert {p["failure_type"] for p in profiles} == {"RuntimeError"}
    assert all("synthetic kinetic failure" in p["failure_detail"] for p in profiles)
    assert {p["pressure_representation"] for p in profiles} == {"sum_atan"}


@pytest.mark.parametrize(
    "profile",
    [
        "power_series",
        "gauss_trunc",
        "two_power",
        "two_lorentz",
        "akima_spline",
        "cubic_spline",
        "pedestal",
        "rational",
        "sum_atan",
    ],
)
def test_wout_pressure_representations_share_the_canonical_presf_contract(
    tmp_path, profile
):
    """The wout reader consumes evaluated ``presf``, never input coefficients.

    This covers every pressure representation in the checked VMEC profile
    registry, plus ``sum_atan`` files encountered in the supported workflow.
    The same evaluated profile must yield the same physical closure for all of
    them; the representation is retained only as provenance.
    """
    netCDF4 = pytest.importorskip("netCDF4")
    from dkx.representative import plasma_parameters, vmec_profile_status

    path = tmp_path / f"wout_{profile}.nc"
    with netCDF4.Dataset(path, "w") as handle:
        handle.createDimension("radius", 9)
        handle.createDimension("profile_name", len(profile))
        handle.createVariable("presf", "f8", ("radius",))[:] = np.linspace(
            7.0e5, 0.0, 9
        )
        handle.createVariable("Aminor_p", "f8", ())[...] = 0.6
        handle.createVariable("pmass_type", "S1", ("profile_name",))[:] = np.asarray(
            list(profile), dtype="S1"
        )

    status = vmec_profile_status(path)
    assert status["status"] == "available"
    assert status["pressure_representation"] == profile
    plasma = plasma_parameters(path, 0.5)
    assert plasma["p_pa"] == pytest.approx(5.25e5)
    assert plasma["n_hat"] > 0.0 and plasma["t_hat"] > 0.0


def test_vmec_profile_status_separates_unavailable_physics_from_parser_failure(
    tmp_path,
):
    netCDF4 = pytest.importorskip("netCDF4")
    from dkx.representative import vmec_profile_status

    unavailable = tmp_path / "wout_without_pressure.nc"
    with netCDF4.Dataset(unavailable, "w") as handle:
        handle.createVariable("Aminor_p", "f8", ())[...] = 0.6
    assert vmec_profile_status(unavailable)["status"] == "physics_unavailable"

    corrupt = tmp_path / "wout_corrupt.nc"
    corrupt.write_text("this is not netcdf")
    status = vmec_profile_status(corrupt)
    assert status["status"] == "parser_failure"
    assert status["pressure_representation"] == "unreadable"


@pytest.mark.parametrize(
    ("profiles", "phrase"),
    [
        (
            [
                {
                    "r": 0.5,
                    "evaluation_status": "solve_failure",
                    "failure_type": "LinAlgError",
                }
            ],
            "solve failure",
        ),
        (
            [
                {
                    "r": 0.5,
                    "profile_input_status": "parser_failure",
                    "profile_input_detail": "bad presf",
                }
            ],
            "VMEC parser failure",
        ),
        (
            [
                {
                    "r": 0.5,
                    "profile_input_status": "physics_unavailable",
                    "profile_input_detail": "no pressure",
                }
            ],
            "physical profiles unavailable",
        ),
        (
            [
                {
                    "r": 0.5,
                    "profile_input_status": "available",
                    "evaluation_status": "no_bracketed_root",
                }
            ],
            "no bracket observed",
        ),
    ],
)
def test_missing_physical_panels_name_the_actual_failure_class(profiles, phrase):
    from dkx.representative import _profile_panel_absence

    assert phrase in _profile_panel_absence(profiles, "fluxes")


def test_the_bootstrap_panel_is_a_radial_profile_with_the_field_beside_it():
    from dkx.representative import _panel_radial_bootstrap

    profiles = [{"r": r, "bootstrap": -6e-3 + r * 1e-3, "er_ambipolar": -1.4 + r}
                for r in (0.25, 0.5, 0.75)]  # fmt: skip
    fig, ax = plt.subplots()
    try:
        assert _panel_radial_bootstrap(ax, profiles)
        assert "r/a" in ax.get_xlabel()
        assert len(ax.figure.axes) == 2, "ambipolar Er needs its own twin axis"
    finally:
        plt.close(fig)


@pytest.mark.parametrize("format", ["h5", "json"])
def test_a_run_always_leaves_the_numbers_behind(tmp_path, monkeypatch, format):
    """A PNG cannot be re-plotted, re-scaled, or checked against another code."""
    from dkx.representative import write_representative_output

    scan = [{"nu_prime": 1e-2, "e_star": 0.0, "D11": -1e-3, "D31": -1e-4, "D33": 0.9}]
    profiles = [{"r": 0.5, "er_ambipolar": -1.1, "er_evaluated": -1.1,
                 "evaluation_is_root": True, "bootstrap": -6e-3,
                 "particle_flux": [5e-9, 5e-9], "heat_flux": [7e-8, 1e-8]}]  # fmt: skip
    if format == "json":
        import sys

        monkeypatch.setitem(sys.modules, "h5py", None)
    out = write_representative_output(tmp_path / "run.h5", scan=scan, profiles=profiles)
    assert out.suffix == f".{format}"
    if format == "json":
        import json

        saved = json.loads(out.read_text())
        np.testing.assert_allclose(saved["monoenergetic/D11"], [-1e-3])
        np.testing.assert_allclose(saved["profiles/particle_flux"], [[5e-9, 5e-9]])
        assert saved["profiles/evaluation_is_root"] == [1.0]
    else:
        import h5py

        with h5py.File(out) as handle:
            np.testing.assert_allclose(handle["monoenergetic/D11"], [-1e-3])
            np.testing.assert_allclose(handle["profiles/particle_flux"], [[5e-9, 5e-9]])
            np.testing.assert_array_equal(handle["profiles/evaluation_is_root"], [1.0])


def test_the_bootstrap_panel_overlays_the_vmec_current_in_kA_per_m2():
    """The kinetic and equilibrium currents belong on one axis, in real units."""
    from dkx.representative import _panel_radial_bootstrap

    profiles = [
        {"r": r, "bootstrap": -6e-3 + r * 1e-3, "bootstrap_kA_m2": -42.0 + r * 7.0,
         "jdotb_vmec_kA_m2": -35.0 + r * 6.0, "er_ambipolar": -1.4 + r}
        for r in (0.25, 0.5, 0.75)
    ]  # fmt: skip
    fig, ax = plt.subplots()
    try:
        assert _panel_radial_bootstrap(ax, profiles)
        assert "kA/m" in ax.get_ylabel()
        labels = [str(line.get_label()) for line in ax.get_lines()]
        assert any("DKX" in x for x in labels), labels
        assert any("VMEC" in x for x in labels), labels
    finally:
        plt.close(fig)


def test_the_bootstrap_panel_says_so_when_it_has_no_dimensional_values():
    """Without the equilibrium scalars the panel must not imply kA/m^2."""
    from dkx.representative import _panel_radial_bootstrap

    profiles = [{"r": r, "bootstrap": -6e-3, "er_ambipolar": -1.4} for r in (0.3, 0.6)]
    fig, ax = plt.subplots()
    try:
        assert _panel_radial_bootstrap(ax, profiles)
        assert "kA/m" not in ax.get_ylabel()
        assert "SFINCS units" in ax.get_ylabel()
    finally:
        plt.close(fig)


def test_the_flux_panel_uses_si_units_when_every_surface_has_them():
    from dkx.representative import _panel_radial_fluxes

    profiles = [
        {"r": r, "particle_flux": [5e-9, 5e-9], "heat_flux": [7e-8, 1e-8],
         "particle_flux_si": [1.5e18, 1.5e18], "heat_flux_si": [22.0, 3.0]}
        for r in (0.3, 0.6)
    ]  # fmt: skip
    fig, ax = plt.subplots()
    try:
        assert _panel_radial_fluxes(ax, profiles)
        assert "m$^{-2}$s$^{-1}$" in ax.get_ylabel()
        assert "kW/m" in ax.figure.axes[1].get_ylabel()
    finally:
        plt.close(fig)


def test_the_flux_panel_falls_back_rather_than_mixing_unit_systems():
    """One surface without the conversion must not put two systems on one axis."""
    from dkx.representative import _panel_radial_fluxes

    profiles = [
        {"r": 0.3, "particle_flux": [5e-9, 5e-9], "heat_flux": [7e-8, 1e-8],
         "particle_flux_si": [1.5e18, 1.5e18], "heat_flux_si": [22.0, 3.0]},
        {"r": 0.6, "particle_flux": [4e-9, 4e-9], "heat_flux": [6e-8, 9e-9]},
    ]  # fmt: skip
    fig, ax = plt.subplots()
    try:
        assert _panel_radial_fluxes(ax, profiles)
        assert "SFINCS units" in ax.get_ylabel()
    finally:
        plt.close(fig)


def test_the_output_file_records_the_dimensional_values_and_their_factors(tmp_path):
    from dkx import units
    from dkx.representative import write_representative_output

    profiles = [{"r": 0.5, "er_ambipolar": -1.1, "bootstrap": -6e-3,
                 "bootstrap_kA_m2": -42.0, "jdotb_vmec_kA_m2": -35.0,
                 "root_fsab2": 2.7, "particle_flux": [5e-9, 5e-9],
                 "particle_flux_si": [1.5e18, 1.5e18]}]  # fmt: skip
    out = write_representative_output(tmp_path / "run.h5", profiles=profiles)
    if out.suffix == ".h5":
        import h5py

        with h5py.File(out, "r") as handle:
            assert handle["profiles/bootstrap_kA_m2"][()] == pytest.approx([-42.0])
            assert handle["profiles/jdotb_vmec_kA_m2"][()] == pytest.approx([-35.0])
            assert handle["profiles/er_evaluated"][()] == pytest.approx([-1.1])
            assert handle["profiles/evaluation_is_root"][()] == pytest.approx([1.0])
            assert handle.attrs["units/current_density_A_per_m2"] == pytest.approx(
                units.CURRENT_DENSITY
            )
    else:
        import json

        payload = json.loads(out.read_text())
        assert payload["profiles/bootstrap_kA_m2"] == pytest.approx([-42.0])
        assert payload["units"]["current_density_A_per_m2"] == pytest.approx(
            units.CURRENT_DENSITY
        )


def test_a_vacuum_equilibrium_does_not_become_a_1e9_density_plasma(tmp_path):
    """VMEC writes p ~ 1e-6 Pa for a vacuum run, not zero.

    Splitting that into n and T yields n ~ 1e9 m^-3: a collisionless deck that
    grinds for tens of minutes and reports transport for a plasma that is not
    there.  It cost 23 minutes on W7-X before this guard existed.
    """
    netCDF4 = pytest.importorskip("netCDF4")
    from dkx.representative import FALLBACK_PLASMA, plasma_parameters, resolve_plasma

    path = tmp_path / "wout_vacuum.nc"
    with netCDF4.Dataset(path, "w") as handle:
        handle.createDimension("radius", 5)
        pres = handle.createVariable("presf", "f8", ("radius",))
        pres[:] = np.linspace(1.0e-6, 0.0, 5)
        handle.createVariable("Aminor_p", "f8", ())[...] = 0.6

    assert plasma_parameters(path) == {}
    plasma, source = resolve_plasma(path)
    assert plasma == FALLBACK_PLASMA
    assert "vacuum" in source and "1e-06 Pa" in source


def test_a_real_pressure_profile_is_still_used(tmp_path):
    """The guard must not reject an actual finite-beta equilibrium."""
    netCDF4 = pytest.importorskip("netCDF4")
    from dkx.representative import resolve_plasma

    path = tmp_path / "wout_beta.nc"
    with netCDF4.Dataset(path, "w") as handle:
        handle.createDimension("radius", 5)
        pres = handle.createVariable("presf", "f8", ("radius",))
        pres[:] = np.linspace(5.0e5, 0.0, 5)  # 0.5 MPa on axis
        handle.createVariable("Aminor_p", "f8", ())[...] = 0.6

    plasma, source = resolve_plasma(path)
    # The phrase now also names the assumed axis temperature: only the pressure
    # comes from the equilibrium, and the bootstrap current moves by a factor
    # of 5 across a plausible range of that assumption.
    assert source.startswith("p(s) from the equilibrium")
    assert "T(0)=" in source and "--density-m3" in source
    assert plasma["n_hat"] > 0.1  # 1e20-scale, not 1e-11


def test_the_pressure_split_gives_the_temperature_a_gradient(tmp_path):
    """A constant T zeroes dT/ds, which is most of the bootstrap drive.

    With T fixed the kinetic current comes out an order of magnitude under the
    equilibrium's own, and the overlay reads as a physics discrepancy instead of
    an artifact of the assumed profile.
    """
    netCDF4 = pytest.importorskip("netCDF4")
    from dkx.representative import plasma_parameters

    path = tmp_path / "wout_beta.nc"
    with netCDF4.Dataset(path, "w") as handle:
        handle.createDimension("radius", 21)
        pres = handle.createVariable("presf", "f8", ("radius",))
        pres[:] = 7.0e5 * (1.0 - np.linspace(0.0, 1.0, 21) ** 2)
        handle.createVariable("Aminor_p", "f8", ())[...] = 0.6

    plasma = plasma_parameters(path, 0.5)
    # Both profiles fall wherever the pressure falls: the power-law split cannot
    # invent a hollow density the way a linear T against a flat-topped p does.
    from dkx.representative import axis_temperature_kev

    assert plasma["dt_drhat"] < 0.0 and plasma["dn_drhat"] < 0.0
    # The axis temperature is no longer a constant: it follows from p = 2nT
    # once the density is scaled from the equilibrium's own on-axis pressure.
    t_axis = axis_temperature_kev(7.0e5)
    assert 0.0 < plasma["t_hat"] < t_axis
    # T ~ p^(1/3) at s = r^2 = 0.25, where p/p(0) = 1 - 0.25^2.
    assert plasma["t_hat"] == pytest.approx(
        t_axis * (1.0 - 0.25**2) ** (1.0 / 3.0), rel=1e-3
    )


def test_the_profile_deck_asks_for_the_gradient_coordinate_it_supplies():
    """dNHatdrHats needs inputRadialCoordinateForGradients = 4 -- the v3 default.

    Two failure modes, neither of which raises.  A key that does not match the
    coordinate leaves the gradients at ZERO and every moment comes back at
    ~1e-20.  And a d/drHat key fed a d/drN number is off by aHat -- 0.17 on a
    compact device, so a six-fold error in the drive.

    Code 4 is also the only one that drives the potential with Er; the
    ambipolar scan is an Er scan, so no other code is available here.
    """
    from dkx.inputs import sfincs_input_from_raw
    from dkx.namelist import parse_sfincs_input_text
    from dkx.representative import (
        DEFAULT_RESOLUTION_PROFILE,
        FALLBACK_PLASMA,
        _PROFILE_TEMPLATE,
        _plasma_keys,
    )

    text = _PROFILE_TEMPLATE.format(
        equilibrium="/w.nc",
        **DEFAULT_RESOLUTION_PROFILE,
        **_plasma_keys(dict(FALLBACK_PLASMA)),
    )
    parsed = sfincs_input_from_raw(parse_sfincs_input_text(text))
    assert int(parsed.geometry.input_radial_coordinate_for_gradients) == 4
    assert len(parsed.species.d_n_hat_d_r_hats) == 2
    assert len(parsed.species.d_t_hat_d_r_hats) == 2
    assert all(v < 0.0 for v in parsed.species.d_t_hat_d_r_hats)
    # The bootstrap current is the parallel-momentum moment; PAS has no
    # momentum-restoring term and runs 35-47% high against Redl.
    assert int(parsed.physics.collision_operator) == 0


def test_the_gradients_carry_the_aHat_chain_rule(tmp_path):
    """d/drHat = (1/aHat) d/drN, and aHat comes from the wout, not from 1.0."""
    netCDF4 = pytest.importorskip("netCDF4")
    from dkx.representative import plasma_parameters

    def written(a_minor: float):
        path = tmp_path / f"wout_a{a_minor}.nc"
        with netCDF4.Dataset(path, "w") as handle:
            handle.createDimension("radius", 21)
            handle.createVariable("presf", "f8", ("radius",))[:] = 7.0e5 * (
                1.0 - np.linspace(0.0, 1.0, 21)
            )
            handle.createVariable("Aminor_p", "f8", ())[...] = a_minor
        return plasma_parameters(path, 0.5)

    wide, narrow = written(1.0), written(0.25)
    assert narrow["dn_drhat"] == pytest.approx(4.0 * wide["dn_drhat"])
    assert narrow["dt_drhat"] == pytest.approx(4.0 * wide["dt_drhat"])
    # The local values themselves do not depend on the minor radius.
    assert narrow["n_hat"] == pytest.approx(wide["n_hat"])


def test_equilibrium_scalars_reads_the_wout_constants_the_units_need(tmp_path):
    """psiAHat, aHat and jdotb: without these there is no dimensional overlay.

    Nothing else in this module imports the function, so a refactor can delete
    it and every other test still passes -- which is exactly what happened once.
    """
    netCDF4 = pytest.importorskip("netCDF4")
    from dkx.representative import equilibrium_scalars

    path = tmp_path / "wout_scalars.nc"
    with netCDF4.Dataset(path, "w") as handle:
        handle.createDimension("radius", 4)
        handle.createVariable("phi", "f8", ("radius",))[:] = [
            0.0,
            0.5,
            1.0,
            2.0 * np.pi,
        ]
        handle.createVariable("Aminor_p", "f8", ())[...] = 0.42
        handle.createVariable("jdotb", "f8", ("radius",))[:] = [-1.0, -2.0, -3.0, -4.0]

    scalars = equilibrium_scalars(path)
    assert scalars["psi_a_hat"] == pytest.approx(1.0)  # phi(ns) / 2 pi
    assert scalars["a_hat"] == pytest.approx(0.42)
    assert scalars["jdotb"].tolist() == [-1.0, -2.0, -3.0, -4.0]
    assert scalars["jdotb_s"][0] == 0.0 and scalars["jdotb_s"][-1] == 1.0
    assert equilibrium_scalars(tmp_path / "absent.nc") == {}


def test_the_plasma_summary_covers_every_key_the_deck_needs(tmp_path):
    """The log line, the caption and the namelist must agree on the key names.

    Two hand-written f-strings drifted from the template across a key rename and
    took down a 60-second run at its last line, twice.  One formatter, and a
    test that walks it with both the fallback and a real equilibrium.
    """
    netCDF4 = pytest.importorskip("netCDF4")
    from dkx.representative import (
        DEFAULT_RESOLUTION_PROFILE,
        FALLBACK_PLASMA,
        _PROFILE_TEMPLATE,
        _plasma_keys,
        plasma_parameters,
        plasma_summary,
        resolve_plasma,
    )

    path = tmp_path / "wout_real.nc"
    with netCDF4.Dataset(path, "w") as handle:
        handle.createDimension("radius", 21)
        handle.createVariable("presf", "f8", ("radius",))[:] = 7.0e5 * (
            1.0 - np.linspace(0.0, 1.0, 21)
        )
        handle.createVariable("Aminor_p", "f8", ())[...] = 0.6

    for plasma in (
        dict(FALLBACK_PLASMA),
        plasma_parameters(path, 0.5),
        resolve_plasma(path)[0],
    ):
        assert plasma, "every branch must yield a usable plasma"
        summary = plasma_summary(plasma, "source phrase")
        assert (
            "n=" in summary and "dT/drHat=" in summary and "(source phrase)" in summary
        )
        # The same dict must fill the namelist without a KeyError.
        _PROFILE_TEMPLATE.format(
            equilibrium="/w.nc", **DEFAULT_RESOLUTION_PROFILE, **_plasma_keys(plasma)
        )


def test_the_caption_warns_that_the_two_currents_need_not_coincide():
    """DKX runs an assumed n/T split, not the equilibrium's own profiles.

    On the precise-QA reference the same solver gives DKX/VMEC = 1.04-1.23 with
    that equilibrium's own T0 = 5 keV profiles and 0.42 with this figure's
    T0 = 2 keV closure: a factor of 2.7 from the temperature assumption alone.
    Without the caveat a reader reads that panel as a code disagreement.
    """
    from dkx.representative import figure_caption

    plasma = {"n_hat": 9.3, "t_hat": 1.8, "dn_drhat": -49.0, "dt_drhat": -4.8}
    caption = figure_caption(plasma, "p(s) from the equilibrium",
                             {"profiles": {"n_theta": 13, "n_zeta": 19}})  # fmt: skip
    assert "assumed split of p" in caption
    assert "need not coincide" in caption
    assert "p(s) from the equilibrium" in caption
    assert "profiles 13x19" in caption
    assert caption.count("\n") == 1, (
        "the footer is two lines; the band reserves for two"
    )
    # No plasma, no claim about one.
    assert "assumed split" not in figure_caption(None, "", {"mono": {"n_theta": 25}})


def test_every_preset_threads_its_grid_through_both_solve_stages(monkeypatch, tmp_path):
    """A preset must reach the profile solve and the radial scan, not just the scan.

    The monoenergetic grid is chosen in run_representative itself, so it is
    hard to get wrong; the two profile stages take their resolution from a
    module constant, and threading a flag to one but not the other would leave
    the preset quietly half-applied.
    """
    from dkx import representative as rep

    seen: dict[str, dict] = {}

    def fake_profile_data(equilibrium, *, full=False, quick=False, emit=None, **kwargs):
        seen["profile"] = rep._profile_resolution(full=full, quick=quick)
        return {}

    def fake_radial(equilibrium, *, full=False, quick=False, emit=None, **kwargs):
        seen["radial"] = rep._profile_resolution(full=full, quick=quick)
        return []

    monkeypatch.setattr(rep, "_profile_data", fake_profile_data)
    monkeypatch.setattr(rep, "radial_profiles", fake_radial)
    monkeypatch.setattr(rep, "monoenergetic_scan", lambda *a, **k: [])
    monkeypatch.setattr(rep, "resolve_plasma",
                        lambda eq: (dict(rep.FALLBACK_PLASMA), "generic reference"))  # fmt: skip

    wout = tmp_path / "wout_stub.nc"
    wout.write_text("")
    presets = (
        ({}, rep.DEFAULT_RESOLUTION_PROFILE),
        ({"full": True}, rep.FULL_RESOLUTION_PROFILE),
        ({"quick": True}, rep.QUICK_RESOLUTION_PROFILE),
    )
    for flags, expected in presets:
        label = "-".join(flags) or "default"
        rep.run_representative(
            wout, out_path=tmp_path / f"p{label}.png", emit=None, **flags
        )
        assert seen["profile"] == expected, f"profile stage ignored {flags}"
        assert seen["radial"] == expected, f"radial stage ignored {flags}"
    grids = [rep.DEFAULT_RESOLUTION_PROFILE, rep.FULL_RESOLUTION_PROFILE,
             rep.QUICK_RESOLUTION_PROFILE]  # fmt: skip
    assert len({tuple(sorted(g.items())) for g in grids}) == 3, (
        "two presets share a grid"
    )


def test_full_and_quick_together_are_refused():
    """They pull in opposite directions, so silently picking one is a trap."""
    from dkx import representative as rep

    with pytest.raises(ValueError, match="opposite presets"):
        rep._profile_resolution(full=True, quick=True)


def test_the_quick_preset_cuts_the_angular_and_pitch_axes():
    from dkx import representative as rep

    for axis in ("n_theta", "n_zeta", "n_xi"):
        assert rep.QUICK_RESOLUTION_PROFILE[axis] < rep.DEFAULT_RESOLUTION_PROFILE[axis], axis
        assert rep.DEFAULT_RESOLUTION_PROFILE[axis] <= rep.FULL_RESOLUTION_PROFILE[axis], axis


def test_quick_keeps_enough_points_for_every_panel_to_be_a_curve():
    """One point is a dot, and a one-point axis stops exercising the code path."""
    from dkx import representative as rep

    assert len(rep.QUICK_NU_PRIME) >= 3, "the D11/D31/D33 panels need a curve"
    assert len(rep.QUICK_E_STAR) >= 2, "the legend claims one curve per EStar"
    assert len(rep.QUICK_SURFACES) >= 2, "a radial profile needs two radii"
    # A bracket that does not span zero cannot contain a sign change.
    assert min(rep.QUICK_ER_BRACKET) < 0.0 < max(rep.QUICK_ER_BRACKET)


def test_quick_reports_the_grid_it_actually_ran(monkeypatch, tmp_path):
    """The figure caption and the HDF5 must not name the default grid.

    ``write_representative_output`` used to hard-code ``DEFAULT_RESOLUTION`` for
    the monoenergetic entry, which was true while the only presets shared that
    grid and became a false label the moment one did not.
    """
    from dkx import representative as rep

    captured: dict[str, dict] = {}

    def fake_plot(out, **kwargs):
        captured["resolutions"] = kwargs["resolutions"]
        Path(out).write_bytes(b"")
        return Path(out)

    monkeypatch.setattr(rep, "_profile_data", lambda *a, **k: {})
    monkeypatch.setattr(rep, "radial_profiles", lambda *a, **k: [])
    monkeypatch.setattr(rep, "monoenergetic_scan", lambda *a, **k: [])
    monkeypatch.setattr(rep, "plot_representative", fake_plot)
    monkeypatch.setattr(rep, "resolve_plasma",
                        lambda eq: (dict(rep.FALLBACK_PLASMA), "generic reference"))  # fmt: skip

    wout = tmp_path / "wout_stub.nc"
    wout.write_text("")
    rep.run_representative(wout, out_path=tmp_path / "q.png", quick=True, emit=None)
    assert captured["resolutions"]["monoenergetic"] == rep.QUICK_RESOLUTION
    assert captured["resolutions"]["profiles"] == rep.QUICK_RESOLUTION_PROFILE

    # The HDF5 is the half that was wrong: plot_representative was always given
    # the grid, write_representative_output substituted the default for it.
    import h5py

    with h5py.File(tmp_path / "q.h5", "r") as handle:
        written = {
            key.split("/", 1)[1]: int(value)
            for key, value in handle.attrs.items()
            if key.startswith("resolution_monoenergetic/")
        }
    assert written == rep.QUICK_RESOLUTION


def test_the_out_of_memory_retry_grid_never_grows_an_axis():
    """A "reduced" grid that increases an axis retries a bigger, slower solve.

    The floors keep the retry solvable; none may exceed the grid it starts from.
    """
    from dkx.representative import DEFAULT_RESOLUTION_PROFILE, FULL_RESOLUTION_PROFILE

    def reduced_of(resolution):
        return {k: min(v, max(int(v * 2 / 3), 5 if k == "n_x" else 9))
                for k, v in resolution.items()}  # fmt: skip

    for resolution in (DEFAULT_RESOLUTION_PROFILE, FULL_RESOLUTION_PROFILE):
        reduced = reduced_of(resolution)
        assert set(reduced) == set(resolution)
        for axis, value in reduced.items():
            assert value <= resolution[axis], (
                f"{axis} grew: {resolution[axis]} -> {value}"
            )
            assert value >= 3, f"{axis} collapsed to {value}"
        assert any(reduced[a] < resolution[a] for a in resolution), (
            "nothing was reduced"
        )


# ---------------------------------------------------------------------------
# The assumed on-axis temperature
# ---------------------------------------------------------------------------





# ---------------------------------------------------------------------------
# Extending the Er bracket toward a root just outside it
# ---------------------------------------------------------------------------


def test_the_scan_extends_when_the_current_is_heading_for_zero() -> None:
    """A root a volt past the edge should be found, not reported as absent.

    On the QA bootstrap equilibrium the ion root deepens with radius: r/a=0.25
    brackets its root at -9.9 kV/m while the outer surfaces sit at the -12 edge
    with J_r still approaching zero. Those were reported as "no bracketed root"
    and then quoted a bootstrap current at the edge -- a field the plasma does
    not occupy.
    """
    from dkx.representative import _wants_more_negative_er

    er = np.array([-12.0, -8.0, -6.0, -4.0, -2.0])
    # Positive everywhere and smallest at the negative edge: a root is out there.
    j_r = np.array([1.17e-8, 5.99e-8, 8.24e-8, 1.04e-7, 1.23e-7])
    assert _wants_more_negative_er(er, j_r) is True


def test_a_scan_that_already_brackets_a_root_is_not_extended() -> None:
    """Extending past a crossing would spend solves to find what is in hand."""
    from dkx.representative import _wants_more_negative_er

    er = np.array([-12.0, -8.0, -6.0, -4.0])
    j_r = np.array([-6.39e-8, 5.86e-8, 1.15e-7, 1.64e-7])  # sign change
    assert _wants_more_negative_er(er, j_r) is False


def test_a_current_growing_toward_the_edge_is_not_extended() -> None:
    """No root out there, so extending only costs solves."""
    from dkx.representative import _wants_more_negative_er

    er = np.array([-12.0, -8.0, -6.0, -4.0])
    j_r = np.array([2.0e-7, 1.5e-7, 1.0e-7, 5.0e-8])  # largest at the edge
    assert _wants_more_negative_er(er, j_r) is False


def test_a_non_finite_scan_is_not_extended() -> None:
    """The bracket's negative floor exists because a failed solve once
    manufactured a sign change and the root finder reported the fake crossing.
    A scan that cannot produce two finite points is not evidence of anything."""
    from dkx.representative import _wants_more_negative_er

    er = np.array([-12.0, -8.0, -6.0])
    assert _wants_more_negative_er(er, np.array([np.nan, np.nan, 1.0e-7])) is False


def test_the_extension_is_bounded() -> None:
    """Bounded two ways: a floor on how far out it may look, and a cap on how
    many probes it may spend getting there. Neither alone is enough -- a floor
    without a probe cap still permits a long walk, and a cap without a floor
    permits one enormous extrapolated jump."""
    from dkx.representative import (
        ER_EXTENSION_FLOOR_KV_M,
        ER_EXTENSION_MAX_PROBES,
        ER_EXTENSION_MIN_STEP_KV_M,
    )

    assert ER_EXTENSION_FLOOR_KV_M < -12.0
    assert 0 < ER_EXTENSION_MAX_PROBES <= 12
    assert ER_EXTENSION_MIN_STEP_KV_M > 0.0


# ---------------------------------------------------------------------------
# The on-axis plasma: derived from pressure, pinnable from the command line
# ---------------------------------------------------------------------------


def test_the_axis_density_is_anchored_to_published_reactor_profiles() -> None:
    """At the reference pressure the relation must reproduce the reference.

    The anchor is the mean of the QA and QH kinetic profiles of Landreman,
    Buller and Drevlak (arXiv:2205.02914) -- the study VMEX benchmarks its
    self-consistent bootstrap current against. Anchoring there rather than
    hardcoding a temperature is the point: the previous 2 keV constant was off
    by a factor of 4.7 on exactly that configuration family.
    """
    from dkx.representative import (
        REFERENCE_DENSITY_M3,
        REFERENCE_PRESSURE_PA,
        axis_density_m3,
    )

    assert axis_density_m3(REFERENCE_PRESSURE_PA) == pytest.approx(REFERENCE_DENSITY_M3)
    # 2.2-2.4e20 is the published band; the anchor must sit inside it.
    assert 2.0e20 < REFERENCE_DENSITY_M3 < 2.6e20


def test_the_temperature_follows_from_p_equals_2nT() -> None:
    """Derived, never assumed. Pinning the published density must give back the
    published temperature."""
    from dkx.representative import axis_temperature_kev

    # QA: n_e(0) = 2.38e20 m^-3 at p(0) = 7.207e5 Pa -> 9.45 keV in the paper.
    assert axis_temperature_kev(7.2069e5, 2.38e20) == pytest.approx(9.45, rel=2e-3)


def test_a_denser_plasma_is_colder_at_the_same_pressure() -> None:
    """The whole reason the bootstrap current moved: p = 2nT is a constraint,
    so pinning n fixes T, and collisionality n/T^2 follows."""
    from dkx.representative import axis_temperature_kev

    hot = axis_temperature_kev(7.2e5, 2.0e20)
    cold = axis_temperature_kev(7.2e5, 9.0e20)
    assert hot > cold


def test_the_density_override_round_trips(monkeypatch) -> None:
    from dkx.representative import set_axis_density_override, _n_axis_m3

    set_axis_density_override(3.0e20)
    try:
        assert _n_axis_m3(7.2e5) == 3.0e20
    finally:
        set_axis_density_override(None)
    assert _n_axis_m3(7.2e5) != 3.0e20  # back to the pressure-derived value


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_a_non_positive_density_override_is_refused(bad: float) -> None:
    from dkx.representative import set_axis_density_override

    with pytest.raises(ValueError, match="positive"):
        set_axis_density_override(bad)


def test_the_er_bracket_scales_with_the_plasma_temperature() -> None:
    """A bracket sized for 2 keV sits entirely inside the ion root of a 9 keV
    plasma, which is how every surface came to report "no bracketed root" and
    then quote a bootstrap current at the edge."""
    from dkx.representative import (
        DEFAULT_ER_BRACKET,
        ER_BRACKET_REFERENCE_T_KEV,
        _scaled_er_bracket,
    )

    base = np.asarray(DEFAULT_ER_BRACKET, dtype=float)
    assert np.allclose(_scaled_er_bracket(ER_BRACKET_REFERENCE_T_KEV), base)
    wider = _scaled_er_bracket(4.0 * ER_BRACKET_REFERENCE_T_KEV)
    assert wider.min() == pytest.approx(4.0 * base.min())


def test_the_cli_parses_a_density_flag() -> None:
    """A flag, not an environment variable: the plasma a run assumed belongs in
    the command that produced it."""
    from dkx.cli import _density_override

    assert _density_override(["wout.nc"]) is None
    assert _density_override(["wout.nc", "--density-m3", "2.38e20"]) == 2.38e20
    assert _density_override(["wout.nc", "--density-m3=1e20"]) == 1e20
    with pytest.raises(ValueError, match="not a number"):
        _density_override(["wout.nc", "--density-m3", "abc"])
    with pytest.raises(ValueError, match="needs a value"):
        _density_override(["wout.nc", "--density-m3"])


def test_explicit_profiles_set_per_species_temperatures_and_gradients():
    """VMEX-style polynomials in s become n, T_i, T_e and d/drHat = (2 rN/aHat) d/ds."""
    from dkx.representative import _PROFILE_TEMPLATE, _plasma_keys, profile_plasma

    prof = {"ne_coeffs": [2.0e20, 0.0, -2.0e20], "Te_coeffs": [8.0e3, -8.0e3],
            "Ti_coeffs": [4.0e3, -4.0e3]}  # fmt: skip
    p = profile_plasma(prof, 0.5, a_hat=2.0)  # s = 0.25, d/drHat = 0.5 d/ds
    assert p["n_hat"] == pytest.approx(2.0 * (1 - 0.0625))
    assert p["dn_drhat"] == pytest.approx(2.0 * -2 * 0.25 * 0.5)
    assert (p["te_hat"], p["ti_hat"]) == pytest.approx((6.0, 3.0))
    assert (p["dte_drhat"], p["dti_drhat"]) == pytest.approx((-4.0, -2.0))
    text = _PROFILE_TEMPLATE.format(equilibrium="w", n_theta=1, n_zeta=1, n_xi=1, n_x=1,
                                    **_plasma_keys(p, "pas+momentum_correction"))  # fmt: skip
    assert "THats = 3 6" in text and "dTHatdrHats = -2 -4" in text
    assert "collisionOperator = 1" in text


def test_root_types_follow_the_outward_current_slope():
    """S-curve: ion / unstable / electron; a reversed psiHat flips stability."""
    from dkx.representative import _root_types

    er = np.array([-10.0, -5.0, 0.0, 5.0, 10.0])
    j_r = np.array([-1.0, 1.0, -1.0, -1.0, 1.0])
    assert _root_types(er, j_r) == ["ion", "unstable", "electron"]
    assert _root_types(er, j_r, radial_factor=-1.0) == ["unstable", "ion", "unstable"]


class _FakeScan:
    def __init__(self, er, root):
        self.radial_current = (np.asarray(er) - root) * (np.asarray(er) - 1.0) * (np.asarray(er) - 6.0)
        self.moments = {"FSABjHat": 2.0 * np.ones_like(er), "FSABjHatOverRootFSAB2": np.ones_like(er)}


def _patch_radial(monkeypatch, decks):
    import dkx.api
    import dkx.representative as rep

    def fake(deck, er, **_kwargs):
        text = Path(deck).read_text()
        decks.append(text)
        root = -4.0 if "rN_wish = 0.4" in text else -8.0
        return _FakeScan(np.asarray(er, dtype=float), root)

    monkeypatch.setattr(dkx.api, "batched_er_scan", fake)
    monkeypatch.setattr(rep, "resolve_plasma", lambda eq: (dict(rep.FALLBACK_PLASMA), "x"))
    monkeypatch.setattr(rep, "equilibrium_scalars", lambda eq: {"a_hat": 1.0, "psi_a_hat": 0.1})
    monkeypatch.setattr(rep, "vmec_profile_status", lambda eq: {
        "status": "available", "pressure_representation": "x", "detail": "x"})
    monkeypatch.setattr(rep, "plasma_parameters",
                        lambda eq, radius=0.5: {**rep.FALLBACK_PLASMA, "t_hat": radius})


def test_radial_profiles_pick_the_stable_ion_root_with_local_plasma(monkeypatch):
    """Three roots per surface: the evaluated one is the stable ion root, and each
    surface carries its *own* plasma (the r/a=0.55 outlier on the QA beta=2.5%
    deck came from solving every surface with the r/a=0.5 n, T and gradients)."""
    from dkx.representative import radial_profiles

    decks: list[str] = []
    _patch_radial(monkeypatch, decks)
    er = (-12.0, -6.0, -2.0, 0.5, 3.0, 9.0)
    out = radial_profiles(Path("w.nc"), surfaces=(0.4, 0.7), er_values=er, emit=None)
    assert [p["root_types"] for p in out] == [["ion", "unstable", "electron"]] * 2
    assert -6.0 < out[0]["er_ambipolar"] < -2.0 and out[1]["er_ambipolar"] < -6.0
    assert "THats = 0.4 0.4" in decks[0] and "THats = 0.7 0.7" in decks[-1]


def test_radial_profiles_prescribed_er_and_explicit_profiles(monkeypatch):
    from dkx.representative import radial_profiles

    decks: list[str] = []
    _patch_radial(monkeypatch, decks)
    prof = {"ne_coeffs": [1e20], "Te_coeffs": [2e3], "Ti_coeffs": [1e3]}
    out = radial_profiles(Path("w.nc"), surfaces=(0.4,), er=-3.0, profiles=prof,
                          collision_operator="pas", emit=None)  # fmt: skip
    assert out[0]["evaluation_status"] == "prescribed_er"
    assert out[0]["er_evaluated"] == -3.0 and out[0]["root_fsab2"] == pytest.approx(2.0)
    assert "THats = 1 2" in decks[0] and "collisionOperator = 1" in decks[0]
    with pytest.raises(ValueError):
        radial_profiles(Path("w.nc"), surfaces=(0.4,), collision_operator="bgk")


def test_ambipolar_panel_labels_roots_and_bootstrap_panel_draws_redl(tmp_path):
    prof = [{"r": r, "er_scan": [-10.0, -5.0, 0.0, 5.0, 10.0], "J_r": [-1.0, 1.0, -1.0, -1.0, 1.0],
             "root_types": ["ion", "unstable", "electron"], "er_ambipolar": -7.5,
             "evaluation_is_root": True, "bootstrap_kA_m2": -4.0e3, "bootstrap": -1.0,
             "jdotb_vmec_kA_m2": -3.0e3, "jdotb_redl_kA_m2": -3.5e3} for r in (0.4, 0.7)]  # fmt: skip
    from dkx.representative import _panel_ambipolarity, _panel_radial_bootstrap

    fig, (a, b) = plt.subplots(1, 2)
    assert _panel_ambipolarity(a, prof) and _panel_radial_bootstrap(b, prof)
    labels = {t.get_text().split()[0] for t in a.texts}
    assert labels == {"ion", "unstable", "electron"}
    assert "Redl (same profiles)" in [line.get_label() for line in b.get_lines()]
    plt.close(fig)


def test_monoenergetic_scan_reports_the_fortran_matrix_and_solve_status(tmp_path):
    import h5py

    from dkx.representative import monoenergetic_scan, write_representative_output

    name = "monoenergetic_PAS_tiny_scheme1"
    with h5py.File(REF / f"{name}.sfincsOutput.h5") as handle:
        fortran = np.asarray(handle["transportMatrix"])
        geometry = {key: np.asarray(handle[key]) for key in ("BHat", "theta", "zeta")}
    messages = []
    (row,) = monoenergetic_scan(
        REF / f"{name}.input.namelist", nu_prime=[1.196132e-3], e_star=[0.],
        resolution={"n_theta": 9, "n_zeta": 9, "n_xi": 6}, emit=messages.append)
    # The archived Fortran transport table is column-major.
    np.testing.assert_allclose(np.asarray(row["transport_matrix"]).T, fortran, rtol=2e-8, atol=1e-13)
    np.testing.assert_allclose([row["D11"], row["D31"], row["D33"]],
                               [fortran[0, 0], fortran[1, 0], fortran[1, 1]], rtol=2e-8, atol=1e-13)
    assert row["nu_prime"] == 1.196132e-3 and row["e_star"] == 0.
    assert row["converged"] and np.isfinite(row["wall_s"]) and row["wall_s"] >= 0.
    assert len(messages) == 1 and "nuPrime=" in messages[0]
    out = write_representative_output(tmp_path / "scan.h5", scan=[row], data=geometry)
    with h5py.File(out) as handle:
        for key, expected in geometry.items():
            np.testing.assert_array_equal(handle[f"geometry/{key}"], expected)
        for key in ("D11", "D31", "D33", "nu_prime", "e_star"):
            np.testing.assert_array_equal(handle[f"monoenergetic/{key}"], [row[key]])


@pytest.mark.parametrize("collision_operator", ["pas", "pas+momentum_correction", "fp"])
def test_real_representative_profiles_keep_prescribed_field_and_physical_output(
    tmp_path, collision_operator
):
    import h5py

    from dkx import units
    from dkx.representative import run_representative

    messages = []
    output = run_representative(
        REF / "wout_vmex_seed_nfp2_ns13.nc", out_path=tmp_path / "profiles.png",
        quick=True, surfaces=(0.5,), er=0.0, collision_operator=collision_operator,
        profiles={"ne_coeffs": [1e20, -.5e20], "Te_coeffs": [2e3, -1e3], "Ti_coeffs": [1e3, -.5e3]},
        redl_jdotb=([0.0, 1.0], [0.0, 8000.0]), emit=messages.append,
    )
    with h5py.File(output.with_suffix(".h5")) as handle:
        assert handle["profiles/evaluation_status"].asstr()[0] == "prescribed_er"
        assert handle["profiles/pressure_representation"].asstr()[0] == "explicit"
        assert handle["profiles/er_evaluated"][0] == 0.0
        assert not handle["profiles/evaluation_is_root"][0]
        assert np.isnan(handle["profiles/er_ambipolar"][0])
        root_b2 = handle["profiles/root_fsab2"][0]
        assert root_b2 > 0.0
        np.testing.assert_allclose(handle["profiles/jdotb_redl_kA_m2"], [2.0 / root_b2])
        np.testing.assert_allclose(handle["profiles/bootstrap_kA_m2"],
                                   handle["profiles/bootstrap"][:] * units.CURRENT_DENSITY / 1e3)
        for key in ("particle_flux_si", "heat_flux_si", "bootstrap_kA_m2"):
            assert np.all(np.isfinite(handle[f"profiles/{key}"]))
        theta, zeta = handle["geometry/theta"][:], handle["geometry/zeta"][:]
        assert handle["geometry/BHat"].shape == (len(theta), len(zeta))
        np.testing.assert_allclose(np.diff(theta), 2 * np.pi / len(theta))
        np.testing.assert_allclose(np.diff(zeta), np.pi / len(zeta))  # NFP=2
    assert output.is_file()
    assert any("status=prescribed_er" in message for message in messages)
    assert any("NOT an ambipolar root" in message for message in messages)
    assert messages[-1].lstrip().startswith("total ")


@pytest.mark.parametrize("fields", [("particleFlux_vm_psiHat",), ("heatFlux_vm_psiHat",),
                                     ("particleFlux_vm_psiHat", "heatFlux_vm_psiHat")])
def test_representative_flux_bars_preserve_fortran_species_magnitudes(tmp_path, monkeypatch, fields):
    from dkx.io import read_sfincs_output_file

    source = read_sfincs_output_file(REF / "output_scheme4_2species_quick.sfincsOutput.h5")
    data = {key: source[key] for key in fields}
    close = plt.close
    monkeypatch.setattr(plt, "close", lambda figure: None)
    try:
        plot_representative(tmp_path / "flux.png", data=data)
        axis = next(axis for axis in plt.gcf().axes if axis.get_title() == "particle and heat flux")
        expected = np.concatenate([np.abs(np.asarray(source[key]).ravel()) for key in fields])
        np.testing.assert_allclose([bar.get_height() for bar in axis.patches], expected)
        assert axis.get_yscale() == "log"
        assert len(axis.get_legend().texts) == len(fields)
    finally:
        close("all")


@pytest.mark.parametrize("suffix", [".h5", ".nc"])
@pytest.mark.parametrize("explicit", [False, True])
def test_plot_cli_detects_real_solver_output_by_content_without_resolving_equilibrium(tmp_path, monkeypatch, capsys, suffix, explicit):
    import shutil

    from dkx import cli, representative

    source = tmp_path / f"output{suffix}"
    shutil.copyfile(REF / "output_scheme4_2species_quick.sfincsOutput.h5", source)
    monkeypatch.setattr(representative, "run_representative",
                        lambda *args, **kwargs: pytest.fail("solver output must not start an equilibrium workflow"))
    output = tmp_path / "panels.png"
    args = (["--plot"] if explicit else []) + [str(source), "--out", str(output)]
    assert cli.main(args) == 0
    assert "solver output" in capsys.readouterr().out
    assert output.is_file() and output.stat().st_size > 0


def test_plot_cli_reports_actionable_input_errors_before_starting_a_solve(tmp_path, monkeypatch, capsys):
    from dkx import cli, representative

    monkeypatch.setattr(representative, "run_representative",
                        lambda *args, **kwargs: pytest.fail("invalid plot input must not start a solve"))
    cases = [(["--plot"], "needs a path"),
             (["--plot", str(tmp_path / "missing.nc")], "no such file"),
             ([str(REF / "wout_vmex_seed_nfp2_ns13.nc"), "--density-m3", "invalid"], "not a number")]
    for args, message in cases:
        assert cli.main(args) == 2
        captured = capsys.readouterr()
        assert message in captured.out + captured.err


def test_monoenergetic_scan_refines_pitch_below_the_collisionality_threshold(monkeypatch):
    """The default grid is refined to Nxi = 81 below nu* = 1e-2; an explicit one is kept and warned."""
    from dkx import representative

    small = {"n_theta": 9, "n_zeta": 9, "n_xi": 6}
    monkeypatch.setattr(representative, "DEFAULT_RESOLUTION", small)
    deck = REF / "monoenergetic_PAS_tiny_scheme1.input.namelist"
    rows = representative.monoenergetic_scan(deck, nu_prime=[1.0e-3, 10.0], e_star=[0.0])
    assert [row["n_xi"] for row in rows] == [81, 6]
    with pytest.warns(UserWarning, match="Nxi >= 80"):
        rows = representative.monoenergetic_scan(deck, nu_prime=[1.0e-3], e_star=[0.0], resolution=small)
    assert rows[0]["n_xi"] == 6


# --- axisymmetric fields: no root to search ------------------------------------------------------

def _one_surface(monkeypatch, name, scale=1.0, line=(0.07, 0.1), current=None, **kwargs):
    """``radial_profiles`` on a shipped wout with the kinetic solve replaced; returns record, fields and text."""
    from types import SimpleNamespace

    from dkx import api
    from dkx import representative as rep

    fields, text = [], []

    def scan(_deck, er, **_kwargs):
        er = np.asarray(er, dtype=float)
        fields.append(er.tolist())
        j_r = line[0] + line[1] * er if current is None else np.interp(er, np.arange(1, len(current) + 1), current)
        flux = scale * np.stack([2.0 + 0.0 * er, 2.0 - j_r], axis=1)
        return SimpleNamespace(radial_current=flux[:, 0] - flux[:, 1], moments={
            "FSABjHat": -1.0 + 0.0 * er, "particleFlux_vm_psiHat": flux, "heatFlux_vm_psiHat": 10.0 * flux})

    monkeypatch.setattr(api, "batched_er_scan", scan)
    record, = rep.radial_profiles(REF / name, surfaces=[0.7], quick=True, emit=text.append, **kwargs)
    return record, fields, "\n".join(text)


_TOKAMAK, _SEED = "wout_up_down_asymmetric_tokamak.nc", "wout_vmex_seed_nfp2_ns13.nc"


def test_an_axisymmetric_field_is_evaluated_at_zero_field_without_a_root_search(monkeypatch, tmp_path):
    """Full trajectories and momentum-conserving collisions give ``J_r = 0`` for every ``E_r`` in
    axisymmetry (Landreman et al., Phys. Plasmas 21, 042503 (2014), eq. 35): a root is numerical error."""
    from dkx import representative as rep

    record, fields, text = _one_surface(monkeypatch, _TOKAMAK)
    assert fields == [[0.0]]
    assert record["evaluation_status"] == "axisymmetric_reference"
    assert record["evaluation_is_root"] is False
    assert record["er_evaluated"] == 0.0
    assert record["radial_current_evaluated"] == pytest.approx(0.07)  # signed and kept, not set to zero
    assert "er_ambipolar" not in record and "er_prescribed" not in record
    assert "axisymmetric field: no ambipolar root is searched; evaluated at Er = 0" in text
    assert "J_r / particle flux of species 1 = +3.5e-02" in text
    assert "NOT an ambipolar root" not in text

    fig, (boot_ax, flux_ax) = plt.subplots(1, 2)
    try:
        assert rep._panel_radial_bootstrap(boot_ax, [record]) and rep._panel_radial_fluxes(flux_ax, [record])
        for ax in (boot_ax, flux_ax):
            assert "axisymmetric" in ax.get_title() and "root" not in ax.get_title()
    finally:
        plt.close(fig)

    import h5py

    with h5py.File(rep.write_representative_output(tmp_path / "a.h5", profiles=[record]), "r") as handle:
        assert handle["profiles/evaluation_status"].asstr()[0] == "axisymmetric_reference"
        assert handle["profiles/small_current_status"].asstr()[0] == "no_search"
        assert np.isnan(handle["profiles/small_current_er_min"][0]) and handle["profiles/small_current_samples"][0] == 0
        assert handle["profiles/er_evaluated"][0] == 0.0 and handle["profiles/evaluation_is_root"][0] == 0.0
        assert np.isnan(handle["profiles/er_ambipolar"][0])
        assert handle["profiles/radial_current_evaluated"][0] == pytest.approx(0.07)


@pytest.mark.parametrize(("name", "kwargs"), [
    (_SEED, {}),  # not axisymmetric
    (_TOKAMAK, {"collision_operator": "pas"}),  # no momentum conservation: J_r need not vanish
    (_TOKAMAK, {"er_values": [-4.0, -1.0, 2.0]}),  # a requested scan keeps its data
])
def test_the_root_search_stays_where_a_root_can_exist_or_a_scan_is_requested(monkeypatch, name, kwargs):
    record, fields, _ = _one_surface(monkeypatch, name, **kwargs)
    assert record["evaluation_status"] == "bracketed_root" and len(fields[0]) > 1
    assert len(record["er_scan"]) >= len(fields[0])


def test_a_vanishing_particle_flux_does_not_stop_the_axisymmetric_run(monkeypatch):
    record, _, text = _one_surface(monkeypatch, _TOKAMAK, scale=0.0)
    assert record["evaluation_status"] == "axisymmetric_reference" and record["radial_current_evaluated"] == 0.0
    assert "J_r / particle flux of species 1 = nan" in text


def test_a_prescribed_field_is_not_replaced_in_axisymmetry(monkeypatch):
    record, fields, _ = _one_surface(monkeypatch, _TOKAMAK, er=-3.0)
    assert fields == [[-3.0]] and record["er_prescribed"] == record["er_evaluated"] == -3.0
    assert record["evaluation_status"] == "prescribed_er"
    assert record["small_current_status"] == "no_search"


def test_the_run_names_the_harmonics_its_angle_grid_cannot_hold(monkeypatch):
    """11 poloidal points hold m <= 5; the tokamak has |B| harmonics up to m = 8."""
    from dkx import representative as rep

    count, largest = rep._harmonics_beyond_grid(REF / _TOKAMAK, 0.7, 11, 15)
    assert count >= 1 and 1e-4 < largest < 1e-2
    assert rep._harmonics_beyond_grid(REF / _TOKAMAK, 0.7, 17, 1) == (0, 0.0)
    assert "do not fit" not in _one_surface(monkeypatch, _SEED)[2]
    monkeypatch.setattr(rep, "UNRESOLVED_HARMONIC", 1e-8)
    assert "|B| harmonics above 1e-08 of B00 do not fit the 11 x 15 angle grid" in _one_surface(monkeypatch, _SEED)[2]


@pytest.mark.parametrize("preset", [{}, {"quick": True}, {"full": True}])
def test_an_axisymmetric_field_takes_one_toroidal_plane(monkeypatch, preset):
    """``d/dzeta = 0`` exactly, so every point goes to the poloidal angle, for any preset and operator."""
    from dkx import representative as rep

    grid = rep._profile_resolution(**preset)
    axisymmetric = rep._profile_resolution(**preset, equilibrium=REF / _TOKAMAK)
    assert axisymmetric == {**grid, **rep.AXISYMMETRIC_ANGLES} and axisymmetric["n_zeta"] == 1
    assert axisymmetric["n_theta"] > grid["n_theta"]
    assert rep._profile_resolution(**preset, equilibrium=REF / _SEED) == grid
    if "quick" in preset:
        for kwargs in ({}, {"er": -3.0}, {"collision_operator": "pas"}):
            assert _one_surface(monkeypatch, _TOKAMAK, **kwargs)[0]["resolution"] == axisymmetric


@pytest.mark.parametrize("n_x", [4, 5, 6, 8])
def test_the_speed_derivative_keeps_the_momentum_moment_from_five_points(n_x):
    """``int x^3 (x df/dx) dx = -4 int x^3 f dx`` ties the ``E_r`` terms to the momentum balance.

    Checked for the centred derivative of the default speed grid (``xGridScheme = 5``, ``xGrid_k = 0``).
    """
    from dkx.phase_space import make_grids

    grids = make_grids(n_theta=5, n_zeta=1, n_xi=4, n_x=n_x, n_l=2, n_periods=1)
    x, w = np.asarray(grids.x), np.asarray(grids.x_weights) * np.asarray(grids.x) ** 3
    defect = np.abs((w * x) @ np.asarray(grids.ddx) + 4.0 * w).max() / (4.0 * w.max())
    assert (defect < 1e-9) if n_x >= 5 else (defect > 1e-2)


def test_every_profile_preset_has_five_speed_points_and_24_pitch_modes():
    from dkx import representative as rep

    for preset in (rep.QUICK_RESOLUTION_PROFILE, rep.DEFAULT_RESOLUTION_PROFILE, rep.FULL_RESOLUTION_PROFILE):
        assert preset["n_x"] >= 5 and preset["n_xi"] >= 24


# --- how flat the radial current is around the selected root -------------------------------------


@pytest.mark.parametrize(("er", "current", "gaps", "root", "expected"), [
    # |J_r| / flux is |current|; the limit is 0.05 and the run needs 4 samples over 3 kV/m.
    ([-8, -4, -2, -1, 1], [-0.20, -0.04, -0.01, 0.01, 0.03], [], -1.5, (-4, 1, 4)),
    ([1, -1, -8, -2, -4], [0.03, 0.01, -0.20, -0.01, -0.04], [], -1.5, (-4, 1, 4)),  # any order
    ([-8, -4, -2, -1, 1], [-0.20, -0.05, -0.01, 0.01, 0.03], [], -1.5, None),  # equality is not below
    ([-8, -4, -2, -1, 1], [-0.20, -0.04, -0.01, 0.01, 0.03], [-3], -1.5, None),  # an uncertified field ends it
    ([-8, -4, -2, -1, 1], [-0.04, -0.03, -0.01, 0.01, 0.03], [-1.5], -1.5, None),  # also inside the bracket
    ([-8, -4, -2, -1, 1], [-0.04, np.nan, -0.01, 0.01, 0.03], [], -1.5, None),
    ([-2, -1.5, -1, -0.5], [-0.02, -0.01, 0.01, 0.02], [], -1.2, None),  # too narrow to mention
    ([-12, -8, -6, -4, -2, -1], [0.01, 0.01, -0.01, -0.02, -0.03, 0.01], [], -7.0, (-12, -2, 5)),  # stops at crossing 2
    ([-8, -4, -2, -1, 1], [-0.03, -0.01, 0.0, 0.01, 0.03], [], -2.0, (-8, 1, 5)),  # a sampled zero
    ([-8, -4, -2, 1], [0.03, 0.02, 0.01, 0.02], [], None, (-8, 1, 4)),  # no root: only if every field is small
    ([-8, -4, -2, 1], [0.03, 0.02, 0.01, 0.06], [], None, None),
    ([-8, -4, -2, 1], [0.03, 0.02, 0.01, 0.02], [-6], None, None),
])
def test_the_samples_with_a_small_current_around_the_root(er, current, gaps, root, expected):
    from dkx import representative as rep

    flux = np.full(len(er), 2.0)
    assert rep._small_current_samples(er, 2.0 * np.array(current), flux, gaps, root) == expected
    assert rep._small_current_samples(er, 2.0 * np.array(current), 0.0 * flux, gaps, root) is None


@pytest.mark.parametrize(("offset", "slope", "rows"), [(0.07, 0.01, 1), (0.7, 1.0, 0)])
def test_a_flat_radial_current_is_reported_beside_the_root(monkeypatch, tmp_path, offset, slope, rows):
    import h5py

    from dkx import representative as rep

    record, _, text = _one_surface(monkeypatch, _SEED, line=(offset, slope))
    assert text.count("below 5% of the larger species particle flux") == rows
    with h5py.File(rep.write_representative_output(tmp_path / "a.h5", profiles=[record]), "r") as handle:
        ends = [handle[f"profiles/small_current_er_{end}"][0] for end in ("min", "max")]
    assert np.isfinite(ends).all() == bool(rows) and (not rows or ends[0] < record["er_ambipolar"] < ends[1])


_TOUCH = {"line": (-0.03125, 0.0078125)}  # J_r / flux of 2 is exactly zero at E_r = 4


@pytest.mark.parametrize("er", [[1, 2, 3, 4, 5, 6], [6, 4, 2, 5, 3, 1], [4, 5, 6], [1, 2, 4]])
def test_a_sampled_zero_of_the_radial_current_is_a_root(monkeypatch, er):
    record, fields, text = _one_surface(monkeypatch, _SEED, er_values=er, **_TOUCH)
    assert record["evaluation_status"] == "bracketed_root" and record["roots"] == [4.0] == [record["er_ambipolar"]]
    assert len(fields) == 1 and "J_r != 0" not in text


def test_a_plateau_of_zero_current_has_no_determined_root(monkeypatch):
    record, _, text = _one_surface(monkeypatch, _SEED, er_values=[-3, -1, 1, 3], line=(0.0, 0.0))
    assert record["roots"] == [] and record["evaluation_status"] == "no_bracketed_root"
    assert "J_r = 0 here; the scan does not isolate a root" in text and "J_r != 0" not in text


def test_a_repeated_field_is_solved_and_counted_once(monkeypatch):
    record, fields, _ = _one_surface(monkeypatch, _SEED, er_values=[1, 2, 2, 5], line=(-0.03, 0.01))
    assert fields[0] == [1.0, 2.0, 5.0] and record["small_current_status"] == "none"


@pytest.mark.parametrize("failure", ["uncertified", "raises"])
def test_a_failed_surface_is_not_reported_as_unsearched(monkeypatch, failure):
    from types import SimpleNamespace

    from dkx import api
    from dkx import representative as rep

    def scan(_deck, er, **_kwargs):
        if failure == "raises":
            raise RuntimeError("no solve")
        return SimpleNamespace(radial_current=np.ones(len(er)), moments={}, algebraic_converged=np.zeros(len(er), bool))

    monkeypatch.setattr(api, "batched_er_scan", scan)
    record, = rep.radial_profiles(REF / _SEED, surfaces=[0.7], quick=True)
    assert record["evaluation_status"] == record["small_current_status"] == "solve_failure"


def test_a_touching_zero_is_one_marginal_root():
    from dkx.representative import _ambipolar_roots, _root_types

    er, j_r = [1.0, 2.0, 3.0], [0.01, 0.0, 0.03]
    assert _ambipolar_roots([{"er": e, "J_r": j} for e, j in zip(er, j_r)]) == [2.0]
    assert _root_types(er, j_r) == ["marginal"]


@pytest.mark.parametrize(("current", "roots", "chosen"), [
    ([0.25, 0.0, 0.25, 0.0, 0.25], [2.0, 4.0], 2.0),  # two touching zeros, no sign change
    ([0.0, 0.25, 0.5, -0.25, 0.25], [1.0, 3.0 + 2.0 / 3.0, 4.5], 4.5),  # a zero at the end has one side only
])
def test_a_zero_without_two_sides_is_not_preferred(monkeypatch, current, roots, chosen):
    record, _, text = _one_surface(monkeypatch, _SEED, er_values=[1, 2, 3, 4, 5], current=current)
    assert record["roots"] == pytest.approx(roots) and record["er_ambipolar"] == pytest.approx(chosen)
    assert f"{len(roots)} roots found in the sampled scan" in text and "sign changes" not in text


def test_a_single_field_with_zero_current_does_not_claim_a_root(monkeypatch):
    record, _, text = _one_surface(monkeypatch, _SEED, er_values=[1], current=[0.0, 0.25])
    assert record["evaluation_is_root"] is False and "J_r = 0 here; the scan does not isolate a root" in text
