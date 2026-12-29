"""Bracketed J_r roots are refined, not left at a 10-20 kV/m linear interpolation."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def test_refine_root_converges_on_a_curved_fake_jr():
    from dkx.representative import ER_ROOT_MAX_SOLVES, _refine_root

    jr = lambda e: np.tanh((e + 33.0) / 10.0) + 0.02 * (e + 33.0)  # noqa: E731
    er = np.array([-60.0, -40.0, -20.0, 0.0])
    lin = -40.0 + 20.0 * jr(-40.0) / (jr(-40.0) - jr(-20.0))
    assert abs(lin + 33.0) > 0.5  # the linear bracket root is off by ~1 kV/m
    root, evals, width = _refine_root(lambda e: (float(jr(e)), None), er, jr(er), lin)
    assert width == 0.0
    assert root == pytest.approx(-33.0, abs=1e-3) and 0 < len(evals) <= ER_ROOT_MAX_SOLVES


#: J_r of a precise-QA surface: small but positive at -20.7 kV/m, its sign changes near -22.4.
FLAT_FIELD = np.array([-28.35, -24.901, -21.789, -21.452, -20.662, -18.9])
FLAT_CURRENT = np.array([-18.1, -15.8, 4.25, 1.71, 1.35, 4.14])


def test_refine_root_stays_at_the_sign_change_when_the_solves_run_out():
    from dkx.representative import ER_ROOT_MAX_SOLVES, _refine_root

    root, evals, width = _refine_root(lambda e: (float(np.interp(e, FLAT_FIELD, FLAT_CURRENT)), None),
                                      FLAT_FIELD[[0, -1]], FLAT_CURRENT[[0, -1]], -20.662)
    assert len(evals) == ER_ROOT_MAX_SOLVES
    assert -24.901 <= root <= -21.7 and 0.0 < width < 4.0


def test_refine_root_keeps_the_direction_of_the_first_bracket():
    """Of three crossings the narrowest falls; the returned one rises, as the bracket that named the type."""
    from dkx.representative import _refine_root

    values = iter([1.0, -1.0, 1.0, -0.5])
    seen = {-10.0: -1.0, 10.0: 1.0}

    def solve(e):
        seen[e] = next(values)
        return seen[e], None

    root, _, width = _refine_root(solve, np.array([-10.0, 10.0]), np.array([-1.0, 1.0]), 0.0)
    fields = sorted(seen)
    rising = [(a, b) for a, b in zip(fields, fields[1:]) if seen[a] < 0.0 < seen[b]]
    assert any(root in pair and width == pytest.approx(pair[1] - pair[0]) for pair in rising)


def test_an_unconverged_root_is_named_in_the_warning_the_line_and_the_record(monkeypatch):
    def scan(deck, er, **_kwargs):
        er = np.asarray(er, float)
        return SimpleNamespace(radial_current=np.interp(er, FLAT_FIELD, FLAT_CURRENT), moments={"FSABjHat": er})
    rep, lines = _patch(monkeypatch, scan), []
    with pytest.warns(UserWarning, match="not converged.*kV/m at r/a=0.50"):
        (p,) = rep.radial_profiles(Path("w.nc"), surfaces=(0.5,), er_values=(-28.35, -18.9), emit=lines.append)
    assert p["er_root_uncertainty_kv_m"] > 0.0 and any("root NOT converged" in line for line in lines)
    assert any("root on the 13 x 19 x 32 x 5 grid only" in line for line in lines)
    assert p["root_types"] == ["ion"] and p["er_evaluated"] == p["roots"][0] == p["bootstrap"]


def test_radial_profiles_read_moments_at_the_refined_root(monkeypatch):
    import dkx.api
    import dkx.representative as rep

    def fake(deck, er, **_kwargs):
        er = np.asarray(er, float)
        return SimpleNamespace(radial_current=np.tanh((er + 7.3) / 4.0),
                               moments={"FSABjHatOverRootFSAB2": er, "FSABjHat": er})

    monkeypatch.setattr(dkx.api, "batched_er_scan", fake)
    monkeypatch.setattr(rep, "resolve_plasma", lambda eq: (dict(rep.FALLBACK_PLASMA), "x"))
    monkeypatch.setattr(rep, "equilibrium_scalars", lambda eq: {"a_hat": 1.0, "psi_a_hat": 0.1})
    monkeypatch.setattr(rep, "plasma_parameters", lambda eq, radius=0.5: dict(rep.FALLBACK_PLASMA))
    (p,) = rep.radial_profiles(Path("w.nc"), surfaces=(0.5,), er_values=(-12.0, -4.0, 4.0), emit=None)
    assert p["er_ambipolar"] == pytest.approx(-7.3, abs=1e-2) == p["roots"][0]
    assert p["bootstrap"] == pytest.approx(p["er_ambipolar"])  # moment evaluated at the root
    assert 0 < p["er_root_refine_solves"] <= rep.ER_ROOT_MAX_SOLVES and len(p["er_scan"]) > 3


def _patch(monkeypatch, scan):
    import dkx.api
    import dkx.representative as rep
    monkeypatch.setattr(dkx.api, "batched_er_scan", scan)
    monkeypatch.setattr(rep, "resolve_plasma", lambda eq: (dict(rep.FALLBACK_PLASMA), "x"))
    monkeypatch.setattr(rep, "equilibrium_scalars", lambda eq: {"a_hat": 1.0, "psi_a_hat": 0.1})
    monkeypatch.setattr(rep, "plasma_parameters", lambda eq, radius=0.5: dict(rep.FALLBACK_PLASMA))
    return rep


def test_radial_profiles_never_bracket_an_uncertified_field(monkeypatch):
    def scan(deck, er, **_kwargs):
        er = np.asarray(er, float)
        bad = er == 4.0  # a failed solve whose garbage current would cross zero
        return SimpleNamespace(radial_current=np.where(bad, 1.0, er + 20.0), algebraic_converged=~bad,
                               moments={"FSABjHat": er})
    rep = _patch(monkeypatch, scan)
    (p,) = rep.radial_profiles(Path("w.nc"), surfaces=(0.5,), er_values=(-12.0, 0.0, 4.0, 8.0), emit=None)
    assert p["uncertified_er"] == [4.0] and 4.0 not in p["er_scan"]
    assert p["roots"] == [] or all(r < -12.0 for r in p["roots"])


def test_radial_profiles_are_fault_tolerant_and_continue_from_the_neighbour(monkeypatch):
    seen = []
    def scan(deck, er, **_kwargs):
        er = np.asarray(er, float)
        r = 0.4 if "rN_wish = 0.4" in Path(deck).read_text() else 0.7
        seen.append((r, er.tolist()))
        if r == 0.7 and er.size == 1:
            raise RuntimeError("refine solve failed")
        return SimpleNamespace(radial_current=np.tanh((er + 7.3) / 4.0), moments={"FSABjHat": er})
    rep = _patch(monkeypatch, scan)
    first, second = rep.radial_profiles(Path("w.nc"), surfaces=(0.4, 0.7), er_values=(-12.0, -4.0, 4.0), emit=None)
    assert first["evaluation_is_root"] and second["evaluation_status"] == "solve_failure"
    assert "refine solve failed" in second["failure_detail"] and second["er_seed"] == first["er_ambipolar"]
    assert first["er_ambipolar"] in [e for r, fields in seen if r == 0.7 for e in fields]
