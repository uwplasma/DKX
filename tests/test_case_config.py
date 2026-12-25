from __future__ import annotations

from dataclasses import FrozenInstanceError, is_dataclass, replace
import json
import re
from pathlib import Path

import pytest

import dkx
from dkx import cli
from dkx.config import (
    COMMENTED_TOML_EXAMPLE,
    Case,
    CaseValidationError,
    ScanConfig,
    GeometryConfig,
    SpeciesConfig,
    case_json_schema,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = REPO_ROOT / "examples" / "tutorials" / "08_ambipolar_er_w7x.toml"


def _mapping() -> dict:
    return {
        "name": "ordered-independent",
        "run": {"workflow": "profile"},
        "geometry": {"format": "vmec", "file": "wout.nc", "surfaces": [0.25, 0.75]},
        "species": [
            {
                "name": "ion",
                "charge": 1,
                "mass_amu": 2,
                "density_m3": [1e19, 8e18],
                "temperature_keV": [1.0, 0.8],
            },
            {
                "name": "electron",
                "charge": -1,
                "mass_amu": 5.485799e-4,
                "density_m3": [1e19, 8e18],
                "temperature_keV": [1.5, 1.0],
            },
        ],
        "physics": {},
        "electric_field": {"mode": "prescribed", "value_kV_m": 0},
        "resolution": {"theta": 15, "zeta": 17, "pitch": 8, "speed": 4},
        "solver": {},
    }


def test_representative_toml_is_a_frozen_typed_case() -> None:
    case = Case.from_file(EXAMPLE)

    assert is_dataclass(case)
    assert case.run.workflow == "ambipolar_profile"
    assert case.geometry.surfaces == (0.2, 0.35, 0.5, 0.65, 0.8)
    assert case.geometry_path == EXAMPLE.parent / "wout_w7x.nc"
    assert len(case.species) == 2
    assert len(case.case_id) == 64
    with pytest.raises(FrozenInstanceError):
        case.name = "changed"  # type: ignore[misc]


def test_json_and_reordered_mapping_have_same_semantic_id(tmp_path: Path) -> None:
    first = _mapping()
    second = dict(reversed(list(first.items())))
    json_path = tmp_path / "case.json"
    json_path.write_text(json.dumps(second, indent=2), encoding="utf-8")

    a = Case.from_mapping(first, source_path=tmp_path / "a.toml")
    b = Case.from_file(json_path)

    assert a.case_id == b.case_id
    assert a.to_dict() == b.to_dict()
    assert a.source_path != b.source_path


def test_default_angles_are_spectral_and_finite_differences_are_semantic() -> None:
    explicit = _mapping()
    explicit["resolution"]["angles"] = "spectral"
    fd = _mapping()
    fd["resolution"]["angles"] = "finite_difference"
    default_case = Case.from_mapping(_mapping())

    assert default_case.resolution.angles == "spectral"
    assert default_case.case_id == Case.from_mapping(explicit).case_id
    assert "angles" not in default_case.to_dict()["resolution"]
    assert Case.from_mapping(fd).to_dict()["resolution"]["angles"] == "finite_difference"
    assert Case.from_mapping(fd).case_id != default_case.case_id
    fd["resolution"]["angles"] = "upwind"
    with pytest.raises(CaseValidationError, match="resolution.angles"):
        Case.from_mapping(fd)


def _auto_case(n: float, t_i: float, t_e: float, geometry: dict, *, resolution: dict | None = None) -> Case:
    m = _mapping()
    m["resolution"] = {"auto": True, **(resolution or {})}
    m["species"][0].update(density_m3=[n, 0.9 * n], temperature_keV=[t_i, 0.9 * t_i])
    m["species"][1].update(density_m3=[n, 0.9 * n], temperature_keV=[t_e, 0.9 * t_e])
    m["geometry"] = {"surfaces": [0.5, 0.55], **geometry}
    return Case.from_mapping(m)


def _grid(*args, **kwargs) -> tuple:
    r = _auto_case(*args, **kwargs).resolution
    return r.theta, r.zeta, r.pitch, r.speed


W7X = {"format": "analytic", "file": "w7x_standard"}
TOKAMAK = {"format": "analytic", "file": "tokamak"}
QH = {"format": "vmec", "file": str(REPO_ROOT / "tests" / "ref" / "wout_LandremanPaul2021_QH_reactorScale_lowres.nc")}


def test_auto_resolution_follows_the_collisionality_of_the_hardest_species() -> None:
    # The measured references (docs/user_guide/convergence.md): W7-X needs 13 x 17 x 24 x 5 when collisional and
    # 19 x 41 x 64 x 8 at 1e20 m^-3 and 1 keV. The species with the longest mean free path sets the grid:
    # electrons at 3 keV against ions at 1 keV need the finer grid at the same density.
    assert _grid(1e21, 1.0, 1.0, W7X) == (13, 17, 24, 5)
    assert _grid(1e20, 1.0, 1.0, W7X) == (19, 41, 64, 8)
    assert _grid(1e21, 1.0, 3.0, W7X) == (19, 41, 64, 8)
    ladder = [_grid(n, 1.0, 1.0, W7X) for n in (1e21, 3e20, 1e20)]
    assert all(all(a <= b for a, b in zip(x, y)) for x, y in zip(ladder, ladder[1:]))


def test_auto_resolution_uses_the_connection_length_of_the_field() -> None:
    # Same plasma, different field: the quasi-helical reactor field has a connection length of a few metres,
    # W7-X one of about a metre, so the same plasma is far less collisional in the first.
    assert _grid(1e20, 1.0, 1.0, QH) == (15, 25, 32, 6)
    assert _grid(1e20, 1.0, 1.0, W7X) == (19, 41, 64, 8)


def test_auto_resolution_of_an_axisymmetric_field_is_a_tokamak_grid() -> None:
    assert _grid(1e20, 1.0, 1.0, TOKAMAK) == (65, 1, 160, 12)
    assert _grid(3e21, 1.0, 1.0, TOKAMAK)[1] == 1


def test_auto_resolution_beyond_the_ladder_is_the_finest_rung_with_a_warning() -> None:
    with pytest.warns(UserWarning, match="not resolved by the rule"):
        assert _grid(1e19, 1.0, 1.0, W7X) == (21, 49, 96, 8)
    with pytest.warns(UserWarning, match="could not be read"):
        assert _grid(1e21, 1.0, 1.0, {"format": "vmec", "file": "missing.nc"}) == (21, 49, 96, 8)


def test_auto_field_shape_reads_the_dominant_helicity() -> None:
    from dkx.auto_grid import field_shapes

    (tokamak,) = field_shapes("analytic", Path("tokamak"), [0.5], Path.cwd())
    assert tokamak.axisymmetric and tokamak.n_max == 0
    assert tokamak.rate == pytest.approx(tokamak.iota)  # (m, n) = (1, 0)
    (qh,) = field_shapes("vmec", Path(QH["file"]), [0.5], Path.cwd())
    assert not qh.axisymmetric and qh.nfp == 4
    assert qh.rate == pytest.approx(abs(qh.iota + 4))  # (1, 1): the effective transform of a quasi-helical field
    assert qh.eps > 0.05


@pytest.mark.parametrize("option", [1, 2])
def test_auto_resolution_reads_the_spectrum_the_solve_reads(monkeypatch, option) -> None:
    from dkx.magnetic_geometry import FluxSurfaceGeometry

    seen, original = [], FluxSurfaceGeometry.from_vmec
    monkeypatch.setattr(FluxSurfaceGeometry, "from_vmec",
                        lambda *a, **k: seen.append(k["vmec_nyquist_option"]) or original(*a, **k))
    _auto_case(1e20, 1.0, 1.0, {**QH, "vmec_nyquist_option": option})
    assert seen and set(seen) == {option}


@pytest.mark.parametrize("value", [1, 2])
@pytest.mark.parametrize("format_", ["analytic", "boozer"])
def test_the_nyquist_key_is_refused_outside_vmec(format_, value) -> None:
    raw = _mapping()
    raw["geometry"].update(format=format_, vmec_nyquist_option=value)
    with pytest.raises(CaseValidationError, match="geometry.vmec_nyquist_option"):
        Case.from_mapping(raw)


def test_auto_keeps_given_keys_and_fills_the_rest() -> None:
    r = _auto_case(1e20, 1.0, 1.0, W7X, resolution={"pitch": 99}).resolution
    assert r.pitch == 99
    assert (r.theta, r.zeta, r.speed) == (19, 41, 8)
    assert r.angles == "spectral"
    # Without `auto` every size is required, as before.
    m = _mapping()
    m["resolution"] = {"pitch": 99}
    with pytest.raises(CaseValidationError, match="resolution.theta"):
        Case.from_mapping(m)
    assert "auto" not in Case.from_mapping(_mapping()).to_dict()["resolution"]


def test_check_grid_is_a_run_option_omitted_from_the_id_when_false() -> None:
    base = Case.from_mapping(_mapping())
    off = _mapping()
    off["run"]["check_grid"] = False
    on = _mapping()
    on["run"]["check_grid"] = True

    assert base.run.check_grid is False
    assert Case.from_mapping(off).case_id == base.case_id
    assert "check_grid" not in base.to_dict()["run"]
    assert Case.from_mapping(on).run.check_grid is True
    assert Case.from_mapping(on).case_id != base.case_id
    on["run"]["check_grid"] = "yes"
    with pytest.raises(CaseValidationError, match="check_grid"):
        Case.from_mapping(on)


def test_default_pitch_speed_ramp_preserves_case_id_and_nondefault_is_semantic() -> (
    None
):
    implicit = _mapping()
    explicit = _mapping()
    explicit["resolution"]["pitch_speed_ramp"] = 1
    uniform = _mapping()
    uniform["resolution"]["pitch_speed_ramp"] = 0

    default_case = Case.from_mapping(implicit)
    explicit_case = Case.from_mapping(explicit)
    uniform_case = Case.from_mapping(uniform)

    assert default_case.resolution.pitch_speed_ramp == 1
    assert default_case.case_id == explicit_case.case_id
    assert "pitch_speed_ramp" not in default_case.to_dict()["resolution"]
    assert uniform_case.case_id != default_case.case_id
    assert uniform_case.to_dict()["resolution"]["pitch_speed_ramp"] == 0


def test_default_tail_retention_preserves_case_id_and_opt_in_is_semantic() -> None:
    implicit = Case.from_mapping(_mapping())
    explicit_false_mapping = _mapping()
    explicit_false_mapping["convergence"] = {"retain_legendre_tail": False}
    enabled_mapping = _mapping()
    enabled_mapping["convergence"] = {"retain_legendre_tail": True}

    explicit_false = Case.from_mapping(explicit_false_mapping)
    enabled = Case.from_mapping(enabled_mapping)

    assert implicit.case_id == explicit_false.case_id
    assert "retain_legendre_tail" not in implicit.to_dict()["convergence"]
    assert enabled.case_id != implicit.case_id
    assert enabled.to_dict()["convergence"]["retain_legendre_tail"] is True


def test_default_uniform_search_preserves_historical_canonical_content() -> None:
    case = Case.from_mapping(_mapping())

    assert "search_strategy" not in case.to_dict()["electric_field"]
    assert "seed_brackets_kV_m" not in case.to_dict()["electric_field"]


def test_explicit_pitch_modes_are_immutable_semantic_content() -> None:
    default_case = Case.from_mapping(_mapping())
    explicit = _mapping()
    explicit["resolution"]["pitch"] = 8
    explicit["resolution"]["speed"] = 4
    explicit["resolution"]["pitch_modes_by_speed"] = [4, 5, 7, 8]

    case = Case.from_mapping(explicit)

    assert case.resolution.pitch_modes_by_speed == (4, 5, 7, 8)
    assert case.to_dict()["resolution"]["pitch_modes_by_speed"] == [4, 5, 7, 8]
    assert case.case_id != default_case.case_id


def test_direct_construction_freezes_nested_sequences_and_normalizes_paths() -> None:
    surfaces = [0.25, 0.75]
    densities = [1e19, 8e18]
    geometry = GeometryConfig(
        format="vmec", file="geometry/../wout.nc", surfaces=surfaces
    )  # type: ignore[arg-type]
    species = SpeciesConfig(
        name="ion",
        charge=1,
        mass_amu=2,
        density_m3=densities,
        temperature_keV=[1.0, 0.8],  # type: ignore[arg-type]
    )
    surfaces.append(0.9)
    densities[0] = 0

    assert geometry.file == Path("wout.nc")
    assert geometry.surfaces == (0.25, 0.75)
    assert species.density_m3 == (1e19, 8e18)


@pytest.mark.parametrize(
    ("mutation", "path", "correction"),
    [
        (
            lambda data: data["geometry"].update(surfaces=[1.2]),
            "geometry.surfaces[0]",
            "normalized radial surface",
        ),
        (
            lambda data: data["species"][0].update(density_m3=[1e19]),
            "species[0].density_m3",
            "match geometry.surfaces",
        ),
        (
            lambda data: data["solver"].update(method="tier_1"),
            "solver.method",
            "structured_direct",
        ),
        (
            lambda data: data["electric_field"].update(search_points=2),
            "electric_field.search_points",
            "three coarse electric-field samples",
        ),
        (
            lambda data: data["electric_field"].update(root_tolerance_kV_m=0.0),
            "electric_field.root_tolerance_kV_m",
            "stated physical or numerical range",
        ),
        (
            lambda data: data["electric_field"].update(max_root_iterations=0),
            "electric_field.max_root_iterations",
            "one bracket-refinement iteration",
        ),
        (
            lambda data: data["resolution"].update(pitch_speed_ramp=3),
            "resolution.pitch_speed_ramp",
            "one of",
        ),
        (
            lambda data: data["resolution"].update(
                pitch=8, speed=4, pitch_modes_by_speed=[4, 6, 8]
            ),
            "resolution.pitch_modes_by_speed",
            "one active pitch-mode count",
        ),
        (
            lambda data: data["resolution"].update(
                pitch=8, speed=4, pitch_modes_by_speed=[4, 7, 6, 8]
            ),
            "resolution.pitch_modes_by_speed",
            "Increase or retain",
        ),
        (
            lambda data: data["resolution"].update(
                pitch=8, speed=4, pitch_modes_by_speed=[4, 5, 6, 7]
            ),
            "resolution.pitch_modes_by_speed[-1]",
            "Retain the declared maximum",
        ),
        (
            lambda data: data["resolution"].update(
                pitch=8,
                speed=4,
                pitch_speed_ramp=0,
                pitch_modes_by_speed=[4, 5, 7, 8],
            ),
            "resolution.pitch_speed_ramp",
            "Remove pitch_speed_ramp",
        ),
        (
            lambda data: data["run"].update(workflo="profile"),
            "run.workflo",
            "correct its spelling",
        ),
    ],
)
def test_validation_errors_name_path_value_expectation_and_correction(
    mutation, path, correction
) -> None:
    data = _mapping()
    mutation(data)
    with pytest.raises(CaseValidationError) as caught:
        Case.from_mapping(data)
    message = str(caught.value)
    assert path in message
    assert "supplied" in message
    assert "expected" in message
    assert correction in message


def test_scan_preflight_counts_cartesian_and_bounds_launch() -> None:
    data = _mapping()
    data["scan"] = {
        "combine": "cartesian",
        "max_cases": 6,
        "axis": [
            {"path": "electric_field.value_kV_m", "values": [-1, 0, 1]},
            {"path": "species[ion].density_scale", "values": [0.5, 1.0]},
        ],
    }
    case = Case.from_mapping(data)
    assert isinstance(case.scan, ScanConfig)
    assert case.scan.case_count == 6

    data["scan"]["max_cases"] = 5
    with pytest.raises(
        CaseValidationError, match=r"scan\.axis.*at most scan\.max_cases"
    ):
        Case.from_mapping(data)


def test_zipped_scan_requires_equal_axis_lengths() -> None:
    data = _mapping()
    data["scan"] = {
        "combine": "zipped",
        "axis": [
            {"path": "electric_field.value_kV_m", "values": [-1, 0, 1]},
            {"path": "species[ion].density_scale", "values": [0.5, 1.0]},
        ],
    }
    with pytest.raises(CaseValidationError, match="equal value counts"):
        Case.from_mapping(data)


def test_scan_rejects_unknown_paths_and_unknown_species() -> None:
    data = _mapping()
    data["scan"] = {"axis": [{"path": "electric_field.typo", "values": [0]}]}
    with pytest.raises(CaseValidationError, match="supported numeric Case path"):
        Case.from_mapping(data)

    data["scan"]["axis"][0]["path"] = "species[missing].density_scale"
    with pytest.raises(CaseValidationError, match="supported numeric Case path"):
        Case.from_mapping(data)


def test_schema_outputs_are_complete_and_machine_readable(capsys) -> None:
    schema = case_json_schema()
    assert "schema" not in schema["required"]
    assert "species" in schema["required"]
    assert schema["properties"]["scan"]["properties"]["axis"]["minItems"] == 1
    assert (
        schema["properties"]["electric_field"]["properties"]["search_points"]["minimum"]
        == 3
    )
    assert schema["properties"]["electric_field"]["properties"]["search_strategy"] == {
        "enum": ["uniform", "seeded_brackets"]
    }
    assert "[[species]]" in COMMENTED_TOML_EXAMPLE

    assert cli.main(["template", "--format", "json", "--quiet"]) == 0
    rendered = json.loads(capsys.readouterr().out)
    assert rendered["$id"].endswith("case-v1.json")


def test_validate_cli_reports_case_id_and_scan_preflight(
    tmp_path: Path, capsys
) -> None:
    data = _mapping()
    data["scan"] = {
        "axis": [{"path": "electric_field.value_kV_m", "values": [-1, 0, 1]}]
    }
    path = tmp_path / "case.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    assert cli.main(["validate", str(path), "--quiet"]) == 0
    output = capsys.readouterr().out
    assert "valid DKX case: ordered-independent" in output
    assert "case_id:" in output
    assert "scan: 3 cases" in output


def test_validate_cli_reports_bounded_ambipolar_work_without_loading_geometry(
    tmp_path: Path, capsys,
) -> None:
    # Keep the accounting fixture independent of the evolving teaching case.
    # The VMEC file does not exist: preflight must not load its geometry.
    data = _mapping()
    data["run"] = {"workflow": "ambipolar_profile"}
    data["species"] = data["species"][:1]
    data["physics"] = {"collisions": "pitch_angle_scattering"}
    data["electric_field"] = {
        "mode": "ambipolar", "search_kV_m": [-5., 5.],
        "find_all_roots": True, "search_points": 5,
        "max_root_iterations": 8,
    }
    data["resolution"] = {"theta": 9, "zeta": 1, "pitch": 8, "speed": 4}
    data["convergence"] = {"enabled": True, "max_refinements": 1}
    path = tmp_path / "preflight.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    assert cli.main(["validate", str(path), "--quiet"]) == 0
    output = capsys.readouterr().out
    assert "hierarchy_points=9" in output
    assert "max_evaluations_per_surface=153" in output
    assert "max_profile_evaluations=306" in output
    assert "190944 B profile (95472 B/surface)" in output
    assert "runtime not estimated" in output


def test_admitted_w7x_profile_preflight_retains_current_claim_boundary(
    capsys,
) -> None:
    path = (
        REPO_ROOT
        / "validation/inputs/w7x_standard_native_ambipolar_admitted_flux_preflight.toml"
    )

    case = Case.from_file(path)
    assert case.convergence.observables == (
        "particle_flux",
        "heat_flux",
        "electric_field",
    )
    assert cli.main(["validate", str(path), "--quiet"]) == 0
    output = capsys.readouterr().out
    assert "max_evaluations_per_surface=1023" in output
    assert "max_profile_evaluations=5115" in output
    assert "4746720 B profile (949344 B/surface)" in output


def test_seeded_bracket_case_is_immutable_bounded_and_interval_scoped(
    tmp_path: Path, capsys
) -> None:
    data = _mapping()
    data["run"] = {"workflow": "ambipolar_profile"}
    data["electric_field"] = {
        "mode": "ambipolar",
        "search_kV_m": [-5.0, 10.0],
        "search_strategy": "seeded_brackets",
        "seed_brackets_kV_m": [[[1.0, 2.0]], [[-1.0, 0.0], [0.0, 2.0], [6.0, 9.0]]],
        "max_root_iterations": 4,
    }
    path = tmp_path / "seeded.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    case = Case.from_file(path)
    assert case.electric_field.seed_brackets_kV_m == (
        ((1.0, 2.0),),
        ((-1.0, 0.0), (0.0, 2.0), (6.0, 9.0)),
    )
    assert case.case_id != Case.from_mapping(_mapping()).case_id
    assert cli.main(["validate", str(path), "--quiet"]) == 0
    output = capsys.readouterr().out
    assert "hierarchy_points=5" in output
    assert "max_evaluations_per_surface=17" in output
    assert "max_profile_evaluations=23" in output
    assert "endpoint_counts=[2, 5]" in output
    assert "explicit intervals only; unsampled crossings not excluded" in output


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda field: field.pop("seed_brackets_kV_m"), "seed_brackets_kV_m"),
        (
            lambda field: field.update(seed_brackets_kV_m=[[[1.0, 2.0]]]),
            "exactly 2",
        ),
        (
            lambda field: field.update(
                seed_brackets_kV_m=[[[1.0, 3.0], [2.0, 4.0]], [[1.0, 2.0]]]
            ),
            "non-overlapping",
        ),
        (
            lambda field: field.update(
                seed_brackets_kV_m=[[[-6.0, -4.0]], [[1.0, 2.0]]]
            ),
            "inside search_kV_m",
        ),
        (lambda field: field.update(find_all_roots=False), "find_all_roots"),
    ],
)
def test_seeded_bracket_validation_rejects_unsafe_contract(change, match) -> None:
    data = _mapping()
    data["run"] = {"workflow": "ambipolar_profile"}
    data["electric_field"] = {
        "mode": "ambipolar",
        "search_kV_m": [-5.0, 10.0],
        "search_strategy": "seeded_brackets",
        "seed_brackets_kV_m": [[[1.0, 2.0]], [[1.0, 2.0]]],
    }
    change(data["electric_field"])
    with pytest.raises(CaseValidationError, match=match):
        Case.from_mapping(data)


def test_validate_cli_rejects_unbounded_ambipolar_evidence(
    tmp_path: Path, capsys
) -> None:
    data = _mapping()
    data["run"] = {"workflow": "ambipolar_profile"}
    data["electric_field"] = {
        "mode": "ambipolar",
        "search_kV_m": [-5.0, 5.0],
        "search_points": 5,
        "max_root_iterations": 8,
    }
    data["convergence"] = {"enabled": True, "max_refinements": 16}
    path = tmp_path / "unbounded.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    assert cli.main(["validate", str(path), "--quiet"]) == 2
    assert "exceeds 100000 retained evaluations" in capsys.readouterr().err


def test_validate_cli_returns_two_for_precise_error(tmp_path: Path, capsys) -> None:
    data = _mapping()
    data["schema"] = 2
    path = tmp_path / "future.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    assert cli.main(["validate", str(path), "--quiet"]) == 2
    assert "schema: supplied 2" in capsys.readouterr().err


def test_native_case_is_reexported_from_top_level() -> None:
    assert dkx.Case is Case
    assert "Case" in dkx.__all__
    assert dkx.case_json_schema is case_json_schema


def test_legacy_schema_key_is_ignored_when_one() -> None:
    implicit = Case.from_mapping(_mapping())
    legacy = Case.from_mapping({"schema": 1, **_mapping()})
    assert legacy == implicit and legacy.case_id == implicit.case_id
    with pytest.raises(CaseValidationError, match="schema"):
        Case.from_mapping({"schema": 2, **_mapping()})


def test_recorded_example_case_ids_survive_the_implicit_version() -> None:
    # the two VMEC cases changed ID when they began to read the full Nyquist tables
    recorded = {
        "tutorials/02_cli_case.toml": "2ca9e2e8db568238b5230334709e5141b9ca13149f63d0caeae86632f3a86343",
        "tutorials/04_vmec_geometry.toml": "676a01967dd46cf38a0bcb3106d96218fed90c47f2f19c0f7b6365652cb1bfe9",
        "tutorials/08_ambipolar_er_w7x.toml": "af6b6d84c59ac023a82ff6e2386a1d414c5eca5d71df0928d088ec7308982296",
        "tutorials/13_convergence.toml": "2dd31e8e33222b4e7ed126ed9721986b0b099fdf2c2ab52d5f600cab0958ec2e",
    }
    for name, case_id in recorded.items():
        assert Case.from_file(REPO_ROOT / "examples" / name).case_id == case_id


@pytest.mark.parametrize("group,key,value", [
    ("run", "device", ""),
    ("run", "progress", 1),
    ("geometry", "file", ""),
    ("geometry", "surfaces", []),
    ("geometry", "surfaces", [0.25, 0.25]),
    ("electric_field", "value_kV_m", "1.0"),
    ("electric_field", "search_kV_m", [-1, 0, 1]),
    ("electric_field", "max_root_iterations", 0),
    ("resolution", "pitch", True),
    ("resolution", "pitch_modes_by_speed", [4, 4, 8]),
    ("resolution", "pitch_modes_by_speed", [4, 4, 4, 7]),
    ("parallel", "shard", ["surface", "surface"]),
    ("convergence", "observables", ["particle_flux_m2_s", "particle_flux_m2_s"]),
    ("convergence", "max_refinements", -1),
    ("solver", "relative_tolerance", 2),
    ("solver", "memory_fraction", 0),
])
def test_native_case_files_reject_ambiguous_types_and_bounds_with_field_context(tmp_path, group, key, value):
    raw = _mapping()
    raw.setdefault(group, {})[key] = value
    path = tmp_path / "case.json"
    path.write_text(json.dumps(raw))
    for load in (lambda: Case.from_mapping(raw), lambda: Case.from_file(path)):
        with pytest.raises(CaseValidationError) as caught:
            load()
        message = str(caught.value)
        assert f"{group}.{key}" in message and "expected" in message.lower()
    from dkx.input_compat import write_case_file

    accepted = Case.from_mapping(_mapping())
    write_case_file(accepted, path, overwrite=True)
    assert Case.from_file(path).case_id == accepted.case_id


@pytest.mark.parametrize("name,text,detail", [
    ("case.json", "{", "valid syntax"),
    ("case.toml", "name = [", "valid syntax"),
    ("case.json", "[]", "table/object"),
    ("case.yaml", "name: example", ".toml or .json"),
])
def test_case_file_format_errors_name_the_public_format_contract(tmp_path, name, text, detail):
    path = tmp_path / name
    path.write_text(text)
    with pytest.raises(CaseValidationError) as caught:
        Case.from_file(path)
    assert detail in str(caught.value)


def _ambipolar(data: dict, **field) -> dict:
    data["run"] = {"workflow": "ambipolar_profile"}
    data["electric_field"] = {"mode": "ambipolar", "search_kV_m": [-5.0, 10.0], **field}
    return data


@pytest.mark.parametrize(
    "mutation, correction",
    [
        (lambda d: d.update(species=[]), "at least one [[species]]"),
        (lambda d: d.update(run=5), "Use a TOML table"),
        (lambda d: d.pop("geometry"), "Add the [geometry] table."),
        (lambda d: d.pop("species"), "Add species."),
        (lambda d: d.update(species="x"), "Use square brackets"),
        (lambda d: d.pop("name"), "Add name."),
        (lambda d: d["species"][0].pop("charge"), "Add species[0].charge."),
        (lambda d: d["species"][0].update(density_m3=[1e19, "x"]), "finite numeric value"),
        (lambda d: d.update(parallel={"shard": ["surface", 5]}), "quoted descriptive value"),
        (lambda d: d["resolution"].update(pitch_modes_by_speed=[4, "x", 6, 8]), "whole numbers without quotes"),
        (lambda d: d["run"].update(progress="yes"), "unquoted TOML/JSON boolean"),
        (lambda d: d["resolution"].update(theta="9"), "whole number without quotes"),
        (lambda d: d["species"][1].update(name="ion"), "distinct physical species name"),
        (lambda d: d["species"][0].update(charge=0), "signed ion charge"),
        (lambda d: _ambipolar(d, search_kV_m=[3.0, 1.0]), "finite ambipolar search bracket"),
        (lambda d: _ambipolar(d, search_strategy="uniform", seed_brackets_kV_m=[[[1.0, 2.0]]] * 2), "select search_strategy = 'seeded_brackets'"),
        (lambda d: d["electric_field"].update(search_strategy="seeded_brackets", seed_brackets_kV_m=[[[1.0, 2.0]]] * 2), "workflow = 'ambipolar_profile'"),
        (lambda d: _ambipolar(d, search_strategy="seeded_brackets", seed_brackets_kV_m=[[], [[1.0, 2.0]]]), "previously discovered branch bracket"),
        (lambda d: _ambipolar(d, search_strategy="seeded_brackets", seed_brackets_kV_m=[3, [[1.0, 2.0]]]), "one bracket array per geometry surface"),
        (lambda d: _ambipolar(d, search_strategy="seeded_brackets", seed_brackets_kV_m=[[5], [[1.0, 2.0]]]), "two finite bracket endpoints"),
        (lambda d: _ambipolar(d, search_strategy="seeded_brackets", seed_brackets_kV_m=[[["a", 2.0]], [[1.0, 2.0]]]), "finite increasing bracket"),
        (lambda d: d["resolution"].update(theta=0), "positive phase-space resolution"),
        (lambda d: d["resolution"].update(pitch_modes_by_speed=[4, 5, "x", 8]), "without quotes"),
        (lambda d: d["resolution"].update(pitch_modes_by_speed=[3, 5, 6, 8]), "collision-coupling floor"),
        (lambda d: d.update(scan={"axis": []}), "at least one [[scan.axis]]"),
        (lambda d: d.update(scan={"axis": [{"path": "electric_field.value_kV_m", "values": []}]}), "explicit scan values"),
        (lambda d: d.update(scan={"max_cases": 0, "axis": [{"path": "electric_field.value_kV_m", "values": [0]}]}), "positive launch bound"),
    ],
)
def test_validation_rejects_the_remaining_degenerate_inputs(mutation, correction) -> None:
    data = _mapping()
    mutation(data)
    with pytest.raises(CaseValidationError, match=re.escape(correction)):
        Case.from_mapping(data)


@pytest.mark.parametrize(
    "change, correction",
    [
        (lambda c: replace(c, name=" "), "descriptive name"),
        (lambda c: replace(c, run=replace(c.run, progress=1)), "Use a boolean value."),
        (lambda c: replace(c, run=replace(c.run, device=" ")), "device = 'auto'"),
        (lambda c: replace(c, electric_field=replace(c.electric_field, mode="prescribed", value_kV_m=None)), "select mode = 'ambipolar'"),
        (lambda c: replace(c, electric_field=replace(c.electric_field, value_kV_m=float("nan"))), "finite electric field in kV/m"),
        (lambda c: replace(c, species=()), "at least one [[species]]"),
    ],
)
def test_directly_built_cases_are_validated_like_parsed_ones(change, correction) -> None:
    with pytest.raises(CaseValidationError, match=re.escape(correction)):
        change(Case.from_mapping(_mapping()))
