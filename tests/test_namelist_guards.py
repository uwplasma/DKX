"""Unsupported-model guards on the SFINCS v3 namelist surface.

plan.md operating rule 11: where dkx does not implement a v3 option, reading a
deck that asks for it must RAISE rather than silently solve the adjacent model.
Each guarded key gets two tests -- the unsupported value is refused with the key
named in the message, and the value dkx *does* implement still runs -- plus a
regression that a defaults-only deck (and every checked-in upstream deck) is
completely unaffected.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from dkx.config import CaseValidationError
from dkx.inputs import SfincsInput, parse_sfincs_input_text, sfincs_input_from_raw
from dkx.namelist import parse_sfincs_input_text as parse_raw_deck
from dkx.namelist import read_sfincs_input

# The guarded keys, with the group a v3 deck would spell them in.
GUARDED_KEYS = (
    ("geometryParameters", "force0RadialCurrentInEquilibrium"),
    ("physicsParameters", "includeTemperatureEquilibrationTerm"),
    ("speciesParameters", "withNBIspec"),
    ("otherNumericalParameters", "ExBDerivativeSchemeTheta"),
    ("otherNumericalParameters", "ExBDerivativeSchemeZeta"),
    ("geometryParameters", "EParallelHatSpec_bcdatFile"),
)

_BASE_DECK = """
&general
  RHSMode = 1
/
&geometryParameters
  geometryScheme = 1
  epsilon_h = 0
{geometryParameters}/
&speciesParameters
  Zs = 1
  mHats = 1
  nHats = 1
  THats = 1
{speciesParameters}/
&physicsParameters
  collisionOperator = 1
{physicsParameters}/
&resolutionParameters
  Ntheta = 5
  Nzeta = 1
  Nxi = 4
  Nx = 3
{resolutionParameters}/
&otherNumericalParameters
{otherNumericalParameters}/
&preconditionerOptions
/
&export_f
/
"""


def deck(**extra: str) -> str:
    """The minimal well-formed deck, with extra lines injected per group."""
    groups = {
        "geometryParameters": "",
        "speciesParameters": "",
        "physicsParameters": "",
        "resolutionParameters": "",
        "otherNumericalParameters": "",
    }
    for group, lines in extra.items():
        groups[group] = "".join(f"  {line}\n" for line in lines.splitlines() if line.strip())
    return _BASE_DECK.format(**groups)


def load_typed(text: str) -> SfincsInput:
    """The typed deck-read path (``load_sfincs_input`` without touching disk)."""
    return sfincs_input_from_raw(parse_sfincs_input_text(text))


# --------------------------------------------------------------------------
# Defaults are never touched
# --------------------------------------------------------------------------


def test_default_deck_is_unaffected_by_the_guards() -> None:
    """A deck that names none of the guarded keys reads exactly as before."""
    text = deck()
    raw = parse_raw_deck(text)
    assert raw.group("general")["RHSMODE"] == 1
    typed = load_typed(text)
    assert typed.physics.include_temperature_equilibration_term is False
    assert typed.species.with_nbi_spec is False
    assert typed.other.exb_derivative_scheme_theta == 0
    assert typed.other.exb_derivative_scheme_zeta == 0


def test_every_checked_in_deck_still_reads() -> None:
    """No deck shipped with dkx sets a guarded key to an unsupported value."""
    root = Path(__file__).resolve().parents[1]
    decks = sorted(
        p
        for p in root.rglob("*.namelist")
        if ".claude" not in p.parts and "node_modules" not in p.parts
    )
    assert len(decks) > 30, "expected the checked-in upstream deck corpus"
    for path in decks:
        read_sfincs_input(path)


# --------------------------------------------------------------------------
# force0RadialCurrentInEquilibrium
# --------------------------------------------------------------------------


def test_force0_radial_current_false_is_refused() -> None:
    text = deck(geometryParameters="force0RadialCurrentInEquilibrium = .false.")
    for read in (parse_raw_deck, load_typed):
        with pytest.raises(CaseValidationError) as excinfo:
            read(text)
        message = str(excinfo.value)
        assert "force0RadialCurrentInEquilibrium" in message
        assert ".true." in message
        assert "radial current" in message


def test_force0_radial_current_true_still_reads() -> None:
    text = deck(geometryParameters="force0RadialCurrentInEquilibrium = .true.")
    assert parse_raw_deck(text).group("geometryParameters")["GEOMETRYSCHEME"] == 1
    assert load_typed(text).geometry.geometry_scheme == 1


# --------------------------------------------------------------------------
# includeTemperatureEquilibrationTerm
# --------------------------------------------------------------------------


def test_include_temperature_equilibration_term_true_is_refused() -> None:
    text = deck(physicsParameters="includeTemperatureEquilibrationTerm = .true.")
    for read in (parse_raw_deck, load_typed):
        with pytest.raises(CaseValidationError) as excinfo:
            read(text)
        message = str(excinfo.value)
        assert "includeTemperatureEquilibrationTerm" in message
        assert ".false." in message
        assert "collision operator" in message


def test_include_temperature_equilibration_term_false_still_reads() -> None:
    text = deck(physicsParameters="includeTemperatureEquilibrationTerm = .false.")
    assert load_typed(text).physics.include_temperature_equilibration_term is False


def test_include_temperature_equilibration_term_is_allowed_for_rhsmode3() -> None:
    """validateInput.F90:166-176 silently disables the term for RHSMode=3."""
    text = deck(physicsParameters="includeTemperatureEquilibrationTerm = .true.").replace(
        "RHSMode = 1", "RHSMode = 3\n  ambipolarSolve = .false."
    ).replace("&physicsParameters\n", "&physicsParameters\n  nuPrime = 0.1\n")
    typed = load_typed(text)
    assert typed.general.rhs_mode == 3
    assert typed.physics.include_temperature_equilibration_term is False


# --------------------------------------------------------------------------
# withNBIspec
# --------------------------------------------------------------------------


def test_with_nbi_spec_with_solved_phi1_is_refused() -> None:
    text = deck(
        speciesParameters="withNBIspec = .true.\nNBIspecZ = 1.0\nNBIspecNHat = 0.1",
        physicsParameters="includePhi1 = .true.",
    )
    for read in (parse_raw_deck, load_typed):
        with pytest.raises(CaseValidationError) as excinfo:
            read(text)
        message = str(excinfo.value)
        assert "withNBIspec" in message
        assert ".false." in message
        assert "quasineutrality" in message


def test_with_nbi_spec_false_still_reads_with_phi1() -> None:
    text = deck(
        speciesParameters="withNBIspec = .false.",
        physicsParameters="includePhi1 = .true.",
    )
    typed = load_typed(text)
    assert typed.species.with_nbi_spec is False
    assert typed.physics.include_phi1 is True


def test_with_nbi_spec_without_phi1_is_accepted() -> None:
    """SFINCS itself reports the NBI species has no impact (validateInput.F90:583)."""
    text = deck(speciesParameters="withNBIspec = .true.\nNBIspecNHat = 0.1")
    assert load_typed(text).species.with_nbi_spec is True


# --------------------------------------------------------------------------
# ExBDerivativeSchemeTheta / ExBDerivativeSchemeZeta
# --------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["ExBDerivativeSchemeTheta", "ExBDerivativeSchemeZeta"])
def test_upwinded_exb_derivative_scheme_is_refused(key: str) -> None:
    text = deck(otherNumericalParameters=f"{key} = 2")
    for read in (parse_raw_deck, load_typed):
        with pytest.raises(CaseValidationError) as excinfo:
            read(text)
        message = str(excinfo.value)
        assert key in message
        assert "upwinded" in message


@pytest.mark.parametrize("key", ["ExBDerivativeSchemeTheta", "ExBDerivativeSchemeZeta"])
def test_centered_exb_derivative_scheme_still_reads(key: str) -> None:
    text = deck(otherNumericalParameters=f"{key} = 0")
    typed = load_typed(text)
    assert typed.other.exb_derivative_scheme_theta == 0
    assert typed.other.exb_derivative_scheme_zeta == 0


# --------------------------------------------------------------------------
# EParallelHatSpec_bcdatFile
# --------------------------------------------------------------------------


def test_eparallel_bcdat_file_is_refused() -> None:
    text = deck(geometryParameters='EParallelHatSpec_bcdatFile = "bcdata.dat"')
    for read in (parse_raw_deck, load_typed):
        with pytest.raises(CaseValidationError) as excinfo:
            read(text)
        message = str(excinfo.value)
        assert "EParallelHatSpec_bcdatFile" in message
        assert "bcdata" in message


def test_empty_eparallel_bcdat_file_still_reads() -> None:
    text = deck(geometryParameters='EParallelHatSpec_bcdatFile = ""')
    assert load_typed(text).geometry.geometry_scheme == 1


# --------------------------------------------------------------------------
# Options deliberately NOT guarded
# --------------------------------------------------------------------------


def test_inert_options_are_not_guarded() -> None:
    """Keys that leave dkx's converged answer alone must never be refused.

    ``include_fDivVE_term`` is commented out in populateMatrix.F90 (v3 ignores
    it too, and three checked-in decks name it); ``forceOddNthetaAndNzeta``
    picks a grid size, not a model term; the rest is Fortran-only I/O, PETSc
    plumbing, the preconditioner, and the Rosenbluth auxiliary grid that dkx
    replaces with direct quadrature.
    """
    text = deck(
        physicsParameters="include_fDivVE_term = .true.",
        resolutionParameters=(
            "forceOddNthetaAndNzeta = .false.\n"
            "NxPotentialsPerVth = 40.0\n"
            "solverTolerance = 1e-7"
        ),
        otherNumericalParameters=(
            "useIterativeLinearSolver = .false.\n"
            "PETSCPreallocationStrategy = 0\n"
            "whichParallelSolverToFactorPreconditioner = 2\n"
            "xPotentialsGridScheme = 2"
        ),
    )
    parse_raw_deck(text)
    typed = load_typed(text)
    assert typed.physics.include_f_div_ve_term is True
    assert typed.resolution.force_odd_ntheta_and_nzeta is False


def test_guarded_error_is_a_value_error() -> None:
    """The refusal reuses the codebase's CaseValidationError (a ValueError)."""
    assert issubclass(CaseValidationError, ValueError)
    with pytest.raises(ValueError):
        parse_raw_deck(deck(physicsParameters="includeTemperatureEquilibrationTerm = .true."))


def test_every_guarded_key_is_named_by_its_own_message() -> None:
    """No guard borrows another key's message."""
    values = {
        "force0RadialCurrentInEquilibrium": ".false.",
        "includeTemperatureEquilibrationTerm": ".true.",
        "withNBIspec": ".true.",
        "ExBDerivativeSchemeTheta": "3",
        "ExBDerivativeSchemeZeta": "3",
        "EParallelHatSpec_bcdatFile": '"bcdata.dat"',
    }
    for group, key in GUARDED_KEYS:
        extra = {group: f"{key} = {values[key]}"}
        if key == "withNBIspec":
            extra["physicsParameters"] = "includePhi1 = .true."
        with pytest.raises(CaseValidationError) as excinfo:
            parse_raw_deck(deck(**extra))
        assert excinfo.value.path == f"{group}.{key}"


# ---------------------------------------------------------------------------
# Defaults inherited by decks that omit a key
# ---------------------------------------------------------------------------


def test_omitted_trajectory_switches_inherit_the_fortran_defaults() -> None:
    """A deck may omit a key; DKX must then assume what SFINCS assumes.

    ``includeXDotTerm`` and ``includeElectricFieldTermInXiDot`` are both
    ``.true.`` in globalVariables.F90:144-145. DKX defaulted them to False, so
    a compact deck that omitted them and set a finite ``Er`` silently lost both
    E_r trajectory terms while SFINCS kept them -- a wrong answer, not a
    missing feature. ``useDKESExBDrift`` genuinely is ``.false.`` upstream, so
    it is pinned here too to stop a well-meant sweep "fixing" it to match the
    other two.
    """
    from dkx.namelist import parse_sfincs_input_text

    deck = """
&general
/
&geometryParameters
  geometryScheme = 1
/
&speciesParameters
  Zs = 1
  mHats = 1
  nHats = 1.0d+0
  THats = 1.0d+0
/
&physicsParameters
  Er = 1.0d+0
/
&resolutionParameters
  Ntheta = 5
  Nzeta = 1
  Nxi = 4
  Nx = 3
/
&otherNumericalParameters
/
&preconditionerOptions
/
&export_f
/
"""
    nml = parse_sfincs_input_text(deck)
    phys = nml.groups.get("physicsparameters", nml.groups.get("physicsParameters", {}))
    assert "includexdotterm" not in {k.lower() for k in phys}

    from dkx.input_compat import config_bool

    assert config_bool(nml, ("physicsParameters",), "includeXDotTerm", True) is True
    assert (
        config_bool(nml, ("physicsParameters",), "includeElectricFieldTermInXiDot", True)
        is True
    )
    assert config_bool(nml, ("physicsParameters",), "useDKESExBDrift", False) is False


# --------------------------------------------------------------------------
# Deck values reach the operator
# --------------------------------------------------------------------------


def _operator(text: str):
    from dkx.operator_build import kinetic_operator_build_from_namelist  # noqa: PLC0415

    return kinetic_operator_build_from_namelist(parse_sfincs_input_text(text)).operator


def test_dphihat_gradient_coordinates_drive_the_er_trajectory_terms(tmp_path: Path) -> None:
    """radialCoordinates.F90 turns every dPhiHatd* input into one dPhiHatdpsiHat for both sides."""
    from dkx.run import run_profile  # noqa: PLC0415

    species = "dNHatdrHats = -1\ndTHatdrHats = -0.5"
    by_er = deck(geometryParameters="inputRadialCoordinateForGradients = 4", speciesParameters=species,
                 physicsParameters="Er = -5", resolutionParameters="Nzeta = 5")  # fmt: skip
    by_drhat = deck(geometryParameters="inputRadialCoordinateForGradients = 2", speciesParameters=species,
                    physicsParameters="dPhiHatdrHat = 5", resolutionParameters="Nzeta = 5")  # fmt: skip
    op = _operator(by_drhat)
    assert float(op.dphi_hat_dpsi_hat_kinetic) == float(op.dphi_hat_dpsi_hat) != 0.0
    assert op.with_exb and op.with_er_xdot
    fluxes = []
    for name, text in (("er", by_er), ("drhat", by_drhat)):
        path = tmp_path / f"{name}.namelist"
        path.write_text(text)
        fluxes.append(np.asarray(run_profile(path, emit=None).moments["particleFlux_vm_psiHat"]))
    np.testing.assert_allclose(fluxes[1], fluxes[0], rtol=1e-10, atol=0.0)


def test_adiabatic_species_defaults_match_v3() -> None:
    """globalVariables.F90: adiabaticZ = -1, adiabaticNHat = 1 when the deck leaves them out."""
    op = _operator(deck(speciesParameters="withAdiabatic = .true.", physicsParameters="includePhi1 = .true."))
    assert op.with_adiabatic
    assert (float(op.adiabatic_z), float(op.adiabatic_n_hat)) == (-1.0, 1.0)


def test_rank1_indexed_species_assignments_reach_the_operator() -> None:
    """``Zs(1) = 2`` is the same Fortran input as ``Zs = 2``."""
    text = deck().replace("  Zs = 1\n  mHats = 1\n  nHats = 1\n  THats = 1\n",
                          "  Zs(1) = 2\n  mHats(1) = 4\n  nHats(1) = 0.5\n  THats(1) = 3\n")  # fmt: skip
    op = _operator(text)
    got = [float(np.asarray(v).ravel()[0]) for v in (op.z_s, op.m_hat, op.n_hat, op.t_hat)]
    assert got == [2.0, 4.0, 0.5, 3.0]
    group = parse_raw_deck(text).group("speciesParameters")  # the dkx.namelist reader
    assert [float(group[key]) for key in ("ZS", "MHATS", "NHATS", "THATS")] == got



@pytest.mark.parametrize(
    ("lines", "z_s"),
    [("Zs(1) = 2\n  Zs = 1", [1.0]), ("Zs = 1\n  Zs(1) = 2", [2.0]),
     ("Zs(1) = 2\n  Zs = 1, -1", [1.0, -1.0]), ("Zs = 1, -1\n  Zs(1) = 2", [2.0, -1.0]),
     ("Zs(2) = -1\n  Zs = 1", [1.0, -1.0]), ("Zs = 2, -1\n  Zs = 1", [1.0, -1.0]),
     ("Zs(3) = 5\n  Zs = 1, -1", [1.0, -1.0, 5.0])],
)  # fmt: skip
def test_species_assignments_apply_in_source_order(lines: str, z_s: list) -> None:
    """gfortran namelist reads: ``Zs = a, b`` writes the first two elements and keeps the rest."""
    text = deck().replace("  Zs = 1\n", f"  {lines}\n")
    for read in (parse_raw_deck, parse_sfincs_input_text):
        assert np.atleast_1d(read(text).group("speciesParameters")["ZS"]).tolist() == z_s
    if len(z_s) == 1:
        assert np.asarray(_operator(text).z_s).ravel().tolist() == z_s


@pytest.mark.parametrize("lines", ["Zs = 1\n  Zs(0) = 2", "Zs(0) = 2", "Zs(-1) = 2", "Zs(0) = 2\n  Zs = 1, -1"])
def test_species_index_below_one_raises(lines: str) -> None:
    """A rank-1 index below 1 is refused, also when a later whole assignment covers it."""
    text = deck().replace("  Zs = 1\n", f"  {lines}\n")
    for read in (parse_raw_deck, parse_sfincs_input_text):
        with pytest.raises(ValueError, match="ZS"):
            read(text).group("speciesParameters")
    with pytest.raises(ValueError, match="ZS"):
        _operator(text)


def test_whole_assignment_keeps_the_indexed_second_species() -> None:
    """``Zs(2) = -1`` then ``Zs = 1`` is a two-species deck in gfortran, so it builds as one."""
    second = "  Zs(2) = -1\n  mHats(2) = 0.000545509\n  nHats(2) = 1\n  THats(2) = 1\n"
    op = _operator(deck().replace("  Zs = 1\n", second + "  Zs = 1\n"))
    assert np.asarray(op.z_s).ravel().tolist() == [1.0, -1.0]
    assert np.asarray(op.m_hat).ravel().tolist() == [1.0, 0.000545509]


@pytest.mark.parametrize(
    "lines",
    ["Zs = 2*1", "Zs = 2*", "Zs = 1, , -1", "Zs = , -1", "Zs(1:2) = 1, -1", "Zs = 1, -1,\n  , 3",
     "Ntheta = 5, 7", "Ntheta = 5 7", "Zs = " + ", ".join(["1"] * 101), "Zs(101) = 1",
     "Zs(101) = ,", "Zs(0) = ,", "Zs(1:2) = ,,", "Zs = 1,,"],
)  # fmt: skip
def test_value_forms_dkx_does_not_read_raise_with_key_and_line(lines: str) -> None:
    """Repeat counts, nulls, array sections and surplus values never parse to a wrong deck."""
    text = deck().replace("  Ntheta = 5\n", "").replace("  Zs = 1\n", f"  {lines}\n")
    line = 1 + text.splitlines().index(f"  {lines.splitlines()[0]}")
    key = lines.split("=")[0].strip()
    for read in (parse_raw_deck, parse_sfincs_input_text):
        with pytest.raises(ValueError, match=rf"^Line {line}: '{re.escape(key)} = "):
            read(text)
    with pytest.raises(ValueError, match=rf"^Line {line}: "):
        _operator(text)


@pytest.mark.parametrize("parse", [parse_raw_deck, parse_sfincs_input_text])
def test_an_equals_sign_inside_quotes_is_part_of_the_value(parse) -> None:
    general = parse("&general\n  outputFilename = 'nu=1,Er=2.h5'  RHSMode = 3\n/\n").group("general")
    values = {key.lower(): value for key, value in general.items()}
    assert values == {"outputfilename": "nu=1,Er=2.h5", "rhsmode": 3}


@pytest.mark.parametrize("parse", [parse_raw_deck, parse_sfincs_input_text])
@pytest.mark.parametrize("text", ["&general RHSMode = 3\n/\n", "&general RHSMode = 3 /\n"])
def test_values_on_the_group_line_are_refused(parse, text: str) -> None:
    with pytest.raises(ValueError, match=r"^Line 2: '&general RHSMode = 3"):
        parse("\n" + text)


def test_one_toroidal_point_needs_an_axisymmetric_field() -> None:
    """With one ``zeta`` point the ``zeta`` derivatives of f vanish, so a helical |B| term is refused."""
    from dkx.drift_kinetic import kinetic_operator_from_namelist
    from dkx.magnetic_geometry import FluxSurfaceGeometry, require_zeta_resolution

    with pytest.raises(ValueError, match="Nzeta = 1 needs an axisymmetric field"):
        kinetic_operator_from_namelist(parse_raw_deck(deck(geometryParameters="epsilon_h = 0.05")))
    with pytest.raises(ValueError, match="Nzeta = 1 needs an axisymmetric field"):  # d|B|/dzeta = 0 at zeta = 0 for m = 0
        kinetic_operator_from_namelist(parse_raw_deck(deck(geometryParameters="epsilon_h = 0.05\n  helicity_l = 0")))
    zeta = np.zeros(1)  # a Boozer spectrum with the ripple (m, n) = (0, 1), and without it
    def boozer(ripple):
        return lambda z: FluxSurfaceGeometry.from_fourier(
            theta=np.arange(9) * 2 * np.pi / 9, zeta=z, bmnc=np.array([1.0, -0.1, ripple]), m=np.array([0, 1, 0]),
            n=np.array([0, 0, 1]), n_periods=5, iota=0.4, g_hat=1.0, i_hat=0.0)
    with pytest.raises(ValueError, match="Nzeta = 1 needs an axisymmetric field"):
        require_zeta_resolution(boozer(0.05)(zeta), boozer(0.05), zeta)
    require_zeta_resolution(boozer(0.0)(zeta), boozer(0.0), zeta)
    kinetic_operator_from_namelist(parse_raw_deck(deck(geometryParameters="epsilon_h = 0")))
    kinetic_operator_from_namelist(
        parse_raw_deck(deck(geometryParameters="epsilon_h = 0.05", resolutionParameters="Nzeta = 5")))
