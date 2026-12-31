"""DKX reverse-mode sensitivities against DKX central differences (the RHSMode 4/5 replacement).

The committed record ``validation/adjoint_sensitivity_v1.json`` holds the tokamak-like and W7-X
cases; the tokamak-like one is recomputed here, since it needs no equilibrium file.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

import dkx
from dkx.inputs import parse_sfincs_input_text, sfincs_input_from_raw

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools" / "paper_benchmarks"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_committed_record_passes_its_audit_and_rejects_a_tampered_derivative(
    tmp_path: Path,
) -> None:
    audit = _load("audit_adjoint_sensitivity").audit
    record = ROOT / "validation" / "adjoint_sensitivity_v1.json"
    assert audit(record)["pass"]
    payload = json.loads(record.read_text())
    payload["cases"][0]["adjoint"][1][3] *= 1.01
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(payload))
    assert not audit(tampered)["pass"]


def test_tokamak_like_adjoint_matches_central_differences() -> None:
    case = _load("adjoint_sensitivity_verification").run_case("tokamak")
    adjoint = np.asarray(case["adjoint"])
    central = np.asarray(case["central_difference"]["0.0001"])
    assert adjoint.shape == (4, 5)
    assert np.all(
        np.abs(central - adjoint).max(axis=1) < 1e-5 * np.abs(adjoint).max(axis=1)
    )


DECK = ROOT / "examples" / "tutorials" / "24_geometry_sensitivity.namelist"
SFINCS = json.loads((ROOT / "tests" / "fixtures" / "sfincs_rhsmode45.json").read_text())


def _deck(**changes: str):
    # SFINCS drops matrix entries below 1e-12; the deck asks DKX to do the same.
    text = DECK.read_text().replace(
        "&otherNumericalParameters", "&otherNumericalParameters\n  SfincsMatrixThreshold = 1d-12"
    )
    for key, value in changes.items():
        text, count = re.subn(rf"(?m)^  {re.escape(key)} = .*$", f"  {key} = {value}", text)
        assert count == 1, key
    return sfincs_input_from_raw(parse_sfincs_input_text(text))


FIXED_FIELD = {"RHSMode": "4", "ambipolarSolve": ".false.", "adjointRadialCurrentOption": ".true."}


@pytest.mark.parametrize("mode", ["4", "5"])
def test_deck_reproduces_the_sfincs_adjoint_output(mode: str, tmp_path: Path) -> None:
    """Every ``d...dLambda`` of ``RHSMode`` 4 and 5, all species, modes, ``IHat``, ``GHat`` and ``iota``.

    The largest difference, 3.5e-6 in the ion flow, is in the SFINCS adjoint: fourth-order
    differences of SFINCS forward runs reproduce the DKX derivative to 5e-8.
    """
    deck = _deck(**(FIXED_FIELD if mode == "4" else {}))
    out = dkx.run(deck, out_path=tmp_path / "sfincsOutput.h5").output_path
    with h5py.File(out) as file:
        assert file["RHSMode"][()] == int(mode)
        if mode == "5":
            assert np.ravel(file["Er"][()]) == pytest.approx(SFINCS["ambipolar_Er"], rel=1e-6)
        for name, reference in SFINCS[mode].items():
            reference = np.asarray(reference)
            scale = np.abs(reference).max(axis=0, keepdims=True)  # per parameter kind and species
            assert file[name].shape == reference.shape
            assert np.all(np.abs(file[name][()] - reference) <= 5e-6 * scale), name


@pytest.mark.parametrize("ambipolar", [False, True])
def test_geometry_sensitivity_matches_central_differences_of_whole_runs(ambipolar: bool) -> None:
    """Each parameter is changed in the deck, and the ambipolar root is found again."""

    def run(**changes: str):
        deck = _deck(RHSMode="1", ambipolarSolve=".false.", **changes)
        if ambipolar:  # the root error, divided by the step, must stay below the tolerance checked
            root = dkx.find_ambipolar_er(deck, er_bracket=(-2.0, -1.0), current_tol=1e-11, max_iter=40, tol=1e-12, emit=None)
            assert root.converged
            deck = _deck(RHSMode="1", ambipolarSolve=".false.", Er=repr(root.er), **changes)
        return dkx.run(deck, tol=1e-12)

    table = dkx.geometry_sensitivity(run().input, [(1, 1)], ambipolar=ambipolar, tol=1e-12)
    keys = {"BHat": ("boozer_bmnc(1,1)", -0.0599), "IHat": ("IHat", -0.3), "GHat": ("GHat", -17.885), "iota": ("iota", 0.87)}
    for parameter, (key, value) in keys.items():
        step = 1e-4 * abs(value)
        high, low = (run(**{key: repr(value + s)}) for s in (step, -step))
        difference = {k: (high.moments[k] - low.moments[k]) / (2 * step) for k in ("FSABjHatOverRootFSAB2", "heatFlux_vm_psiHat")}
        assert table["bootstrapCurrent"][parameter].reshape(()) == pytest.approx(
            difference["FSABjHatOverRootFSAB2"].reshape(()), rel=1e-5)  # fmt: skip
        drn_dpsi = 1 / (2 * -0.384935 * 0.5)  # psiHat = psiAHat rN^2 at rN = 0.5
        np.testing.assert_allclose(table["heatFlux_vm_rN"][parameter].reshape(-1),
                                   difference["heatFlux_vm_psiHat"] * drn_dpsi, rtol=1e-5)  # fmt: skip
        if ambipolar:
            dphi = (high.operator.dphi_hat_dpsi_hat - low.operator.dphi_hat_dpsi_hat) / (2 * step)
            assert table["dPhiHatdpsiHat"][parameter].reshape(()) == pytest.approx(float(dphi), rel=1e-5)


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"adjointRadialCurrentOption": ".true."}, ValueError),
        ({"mMaxAdjoint": "-1"}, ValueError),
    ],
)
def test_requests_sfincs_refuses_are_refused(changes, error) -> None:
    with pytest.raises(error):
        dkx.run(_deck(**changes))


@pytest.mark.parametrize("term", ["includePhi1 = .true.", "magneticDriftScheme = 1"])
def test_physics_without_a_boozer_derivative_is_refused(term: str) -> None:
    with pytest.raises((NotImplementedError, ValueError)):
        dkx.geometry_sensitivity(_deck(RHSMode="1", Er=f"-1\n  {term}"))
