"""``solve(outputs="moments")``: the route follows what the caller reads.

Pitch-angle-scattering decks whose full Legendre bands fit memory take the
full-band factorization by default, which returns the whole distribution. A
caller that reads only the written moments can take the truncated structured
route instead where its chains are half size: it returns the lowest Legendre
blocks exactly, at a fraction of the time and memory. These tests pin three
things: the moments are those of the full-band route, the route is not taken
where it is not valid, not cheaper or not asked for, and the gradient of a
moment is unchanged.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dkx import monoenergetic
from dkx import solve as solve_module
from dkx.drift_kinetic import KineticOperator
from dkx.namelist import parse_sfincs_input_text
from dkx.run import profile_moments_from_operator
from dkx.solve import _auto_route_structural, build_tier1_solver, solve

REF = Path(__file__).parent / "ref"
PAS = "pas_1species_PAS_noEr_small"
FULL, TRUNCATED = "block_tridiagonal", "block_tridiagonal_truncated"
#: Relative agreement of every moment with the full-band route (docs: solver_routes).
TOL = 1e-6
DKES_ER = {"Er": "1.0", "useDKESExBDrift": ".true."}


def _op(deck: str = PAS, **values: object) -> KineticOperator:
    lines = (REF / f"{deck}.input.namelist").read_text().splitlines()
    values = {"Ntheta": 9, "Nzeta": 11, "Nxi": 12, "Nx": 3, **values}
    for key, value in values.items():
        hits = [i for i, line in enumerate(lines) if line.split("=")[0].strip() == key]
        if hits:
            lines[hits[0]] = f"  {key} = {value}"
        else:  # not in the deck: add it to the physics group
            lines.insert(next(i for i, line in enumerate(lines) if "&physicsParameters" in line) + 1,
                         f"  {key} = {value}")
    return KineticOperator.from_namelist(parse_sfincs_input_text("\n".join(lines)))


def _worst(op: KineticOperator, x_ref, x_new) -> float:
    """Largest relative difference over the written moments, each on its own
    scale; entries that are zero to rounding in both are skipped, and the source
    unknowns are judged on the scale of the state they belong to."""
    ref = profile_moments_from_operator(op, jnp.reshape(x_ref, (-1,)))
    new = profile_moments_from_operator(op, jnp.reshape(x_new, (-1,)))
    state = float(np.max(np.abs(ref["densityPerturbation"])))
    worst = 0.0
    for key, value in ref.items():
        a, b = np.asarray(value), np.asarray(new[key])
        scale = max(float(np.max(np.abs(a), initial=0.0)), state if key == "sources" else 0.0)
        if scale > 1e-13:
            worst = max(worst, float(np.max(np.abs(a - b))) / scale)
    return worst


@pytest.mark.parametrize("values", [
    {},
    {"nu_n": "8.4774d-5"},
    {"nu_n": "8.4774d-1"},
    {"Zs": "1 6", "mHats": "1.0 6.0", "nHats": "1.0 0.01", "THats": "1.0 0.8",
     "dNHatdrHats": "-0.5 -0.005", "dTHatdrHats": "-2.0 -1.0"},
], ids=["base", "low_collisionality", "high_collisionality", "two_species"])
def test_moments_match_the_full_band_route(values):
    op = _op(**values)
    rhs = op.rhs()
    full = solve(op, rhs, emit=None)
    lean = solve(op, rhs, emit=None, outputs="moments")
    assert (full.method, lean.method) == (FULL, TRUNCATED)
    assert full.converged and lean.converged
    assert "moments" in lean.route_reason
    assert _worst(op, full.x, lean.x) <= TOL
    # The lean state is the head of the full one, zero above the retained blocks.
    head = np.asarray(lean.x)[: op.f_size].reshape(op.f_shape)
    assert np.all(head[:, :, 4:] == 0.0) and np.any(head[:, :, :4] != 0.0)


def test_real_geometry_deck_matches():
    op = _op("pas_1species_PAS_noEr_tiny_scheme11", Ntheta=7, Nzeta=9, Nxi=10)
    rhs = op.rhs()
    full, lean = solve(op, rhs, emit=None), solve(op, rhs, emit=None, outputs="moments")
    assert (full.method, lean.method) == (FULL, TRUNCATED)
    assert _worst(op, full.x, lean.x) <= TOL


def test_transport_matrix_drives_share_one_truncated_sweep():
    op = _op("monoenergetic_PAS_tiny_scheme1", Ntheta=7, Nzeta=9, Nxi=10, Nx=1)
    rhs = jnp.stack([op.rhs(1), op.rhs(2)], axis=1)
    full, lean = solve(op, rhs, emit=None), solve(op, rhs, emit=None, outputs="moments")
    assert (full.method, lean.method) == (FULL, TRUNCATED)
    low_full, low_lean = (np.asarray(r.x)[: op.f_size].reshape(*op.f_shape, 2)[:, :, :3] for r in (full, lean))
    np.testing.assert_allclose(low_lean, low_full, rtol=0, atol=TOL * np.max(np.abs(low_full)))


def test_default_is_the_present_route():
    op = _op()
    assert solve(op, op.rhs(), emit=None).method == FULL
    assert _auto_route_structural(op) == FULL
    with pytest.raises(ValueError, match="outputs"):
        solve(op, op.rhs(), emit=None, outputs="f")


def test_route_reason_names_the_actual_decision():
    """A truncated solve forced by memory or by the Legendre ramp says so, also
    when the caller asked for moments."""
    over_budget = _op(**DKES_ER)
    for op, kwargs in ((over_budget, {"tier1_memory_budget_gb": 1e-6}), (_op(Nxi_for_x_option=1), {})):
        for outputs in ("state", "moments"):
            result = solve(op, op.rhs(), emit=None, outputs=outputs, **kwargs)
            assert result.method == TRUNCATED
            assert "do not fit or Nxi_for_x is ramped" in result.route_reason
            assert "moments" not in result.route_reason
    op = _op()
    assert "only the moments are read" in solve(op, op.rhs(), emit=None, outputs="moments").route_reason


def _taken(op: KineticOperator, rhs=None, **kwargs) -> str:
    return solve(op, op.rhs() if rhs is None else rhs, emit=None, outputs="moments", **kwargs).method


def test_route_is_not_taken_where_it_must_not_be():
    op = _op()
    # The caller names a method, hands in factors, or asks for every Legendre block.
    assert _taken(op, method=FULL) == FULL
    assert _taken(op, factors=build_tier1_solver(op)) == FULL
    assert _taken(op, tier1_keep_lowest=op.n_xi) == FULL
    # A transposed or differentiable solve needs the full factors, also on concrete inputs.
    np.testing.assert_array_equal(*(solve(op, op.rhs(), emit=None, transpose=True, outputs=o).x
                                    for o in ("state", "moments")))
    assert _taken(op, differentiable=True) == FULL
    # Three blocks would drop L = 3 of the momentum flux.
    assert _taken(op, tier1_keep_lowest=3) == FULL
    assert _taken(op, method="gmres") == "gcrot"
    # A right-hand side that is not a transport drive: content above the retained
    # blocks (the l = 0 drive pattern copied to l = 6, same parity sector), or in
    # the even parity sector (a constant at l = 0, inside the retained blocks).
    drive = op.rhs()[: op.f_size].reshape(op.f_shape)
    tail = jnp.zeros(op.total_size).at[: op.f_size].set(drive.at[:, :, 6].set(drive[:, :, 0]).reshape(-1))
    assert _taken(op, rhs=tail) == FULL
    even = jnp.zeros(op.total_size).at[: op.f_size].set(drive.at[:, :, 0].add(1e-3).reshape(-1))
    assert _taken(op, rhs=even) == FULL
    # Fewer Legendre modes than the moments need: nothing to truncate.
    assert _taken(_op(Nxi=4)) == FULL
    # Fokker-Planck collisions couple the speeds: no per-(species, x) chains.
    fokker_planck = _op("quick_2species_FPCollisions_noEr", Nxi=8, Nx=4)
    assert _taken(fokker_planck) == solve(fokker_planck, fokker_planck.rhs(), emit=None).method != TRUNCATED
    # With E_r the chains are full size: the truncated sweep is valid but not cheaper.
    assert _taken(_op(**DKES_ER)) == FULL
    forced = solve(_op(**DKES_ER), _op(**DKES_ER).rhs(), emit=None, method=TRUNCATED)
    assert _worst(_op(**DKES_ER), solve(_op(**DKES_ER), _op(**DKES_ER).rhs(), emit=None).x, forced.x) <= TOL
    # A field that is not stellarator symmetric on the grid has no half-size chains either.
    assert _taken(replace(op, b_hat=op.b_hat.at[1, 2].mul(1.01))) == FULL
    # E_r with the xiDot term couples l to l +- 2: not block tridiagonal.
    er_xidot = _op(Er="1.0", includeElectricFieldTermInXiDot=".true.")
    assert _taken(er_xidot) == "gcrot"
    # A constraint border that couples the speed nodes.
    assert _taken(_op(constraintScheme=1)) == "gcrot"
    # A speed grid with a node at x = 0.
    assert _taken(replace(op, point_at_x0=True)) != TRUNCATED


def test_a_truncated_miss_takes_the_full_bands_before_krylov(monkeypatch):
    """The full bands fit when the moments rule truncates, so they come next; a
    deck whose bands exceed the budget still goes to Krylov."""
    truncated = solve_module._solve_tier1_truncated

    def spoiled(*args, **kwargs):  # half the solution: one defect correction cannot repair it
        result = truncated(*args, **kwargs)
        return replace(result, x=0.5 * result.x, converged=False)

    monkeypatch.setattr(solve_module, "_solve_tier1_truncated", spoiled)
    op = _op()
    result = solve(op, op.rhs(), emit=None, outputs="moments")
    assert result.method == FULL and result.converged
    assert "missed the tolerance" in result.route_reason
    np.testing.assert_array_equal(result.x, solve(op, op.rhs(), emit=None).x)
    assert _taken(op, tier1_memory_budget_gb=1e-6) == "gcrot"


def test_monoenergetic_scan_asks_for_moments(monkeypatch):
    deck = REF / "monoenergetic_PAS_tiny_scheme1.input.namelist"
    seen = []
    real = monoenergetic.solve

    def recording(*args, **kwargs):
        result = real(*args, **kwargs)
        seen.append((kwargs.get("outputs"), result.method))
        return result

    monkeypatch.setattr(monoenergetic, "solve", recording)
    lean = monoenergetic.monoenergetic_database(deck, [0.5, 1e-2], [0.0, 0.2])
    # (nuPrime, EStar) in scan order: half-size chains only at EStar = 0.
    assert seen == [("moments", TRUNCATED), ("moments", FULL)] * 2
    seen.clear()
    full = monoenergetic.monoenergetic_database(deck, [0.5, 1e-2], [0.0, 0.2], solve_method=FULL)
    assert all(method == FULL for _, method in seen)
    for key in ("d11_star", "d13_star", "d31_star", "d33_star"):
        np.testing.assert_allclose(getattr(lean, key), getattr(full, key), rtol=TOL, atol=1e-14)


def test_gradient_of_a_moment_matches_the_full_band_route():
    """A traced solve has no half-size chains and keeps the full bands, so the
    gradient is the full-band one; the centred difference runs on concrete
    inputs, through the truncated route."""
    base = _op(Nxi=8, Nx=2)
    routes = []

    def current(scale, **kwargs):
        op = replace(base, t_hat=base.t_hat * scale)
        result = solve(op, op.rhs(), emit=None, **kwargs)
        routes.append(result.method)
        return jnp.sum(profile_moments_from_operator(op, jnp.reshape(result.x, (-1,)))["FSABjHat"])

    full = float(jax.grad(lambda s: current(s, differentiable=True))(1.0))
    lean = float(jax.grad(lambda s: current(s, differentiable=True, outputs="moments"))(1.0))
    assert routes == [FULL, FULL]
    step = 1e-4
    centred = float(current(1.0 + step, outputs="moments") - current(1.0 - step, outputs="moments")) / (2 * step)
    assert routes[2:] == [TRUNCATED, TRUNCATED]
    assert lean == full
    assert abs(lean - centred) <= 1e-6 * abs(centred)
