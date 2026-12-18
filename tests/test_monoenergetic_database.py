"""Monoenergetic-database mode: scans, normalization, convolution, gradients.

Physics and consistency gates for :mod:`dkx.monoenergetic` (conventions
of C.D. Beidler et al., Nucl. Fusion 51, 076001 (2011); monoenergetic
formulation of S.P. Hirshman et al., Phys. Fluids 29, 2951 (1986)).

Measured reference values (recorded 2026-07-12, float64, structured direct
solves unless noted):

===========================================================  ===============
quantity                                                     measured
===========================================================  ===============
database point vs direct run_transport_matrix (2x2 grid)     <= ~1e-15 rel
D33* at nuPrime=10 (collisional limit -> 1)                  |1-D33*|=3.0e-4
Onsager |D13*+D31*|/|D31*| at nuPrime=1.2e-3                 7.9e-4
convolution vs full RHSMode=2 3x3, database at exact nodes   5.8e-14 max rel
convolution via 12-point log-nuPrime interpolated database   L11 3.0e-3,
                                                             L33 8.2e-4,
                                                             L31/L13 1.0e-1
jax.grad of convolved L11 w.r.t. Boozer amplitude vs FD      5.5e-10 rel
4x3 (nuPrime, EStar) scan wall time, tiny scheme-1 deck      1.8 s
===========================================================  ===============

The exact-node convolution agreement is a structural identity, not an
approximation check: for pitch-angle scattering with DKES trajectories the
kinetic equation is diagonal in speed, so the energy convolution of the
monoenergetic coefficients *is* the full-kinetic thermal transport matrix
evaluated with the same speed quadrature.  The interpolated-database numbers
measure the database grid resolution only (they tighten with the nuPrime
grid; D31/D13 carry the largest interpolation error because they change
sign across the scanned collisionality range).  With energy-scattering
(Fokker-Planck) collisions the convolution is the standard monoenergetic
approximation and exact agreement is not expected.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

REF_DIR = Path(__file__).parent / "ref"
MONO_DECK = REF_DIR / "monoenergetic_PAS_tiny_scheme1.input.namelist"
RHS2_DECK = REF_DIR / "transportMatrix_PAS_tiny_rhsMode2_scheme2.input.namelist"


def _write_mono_deck(tmp_path: Path, *, nu_prime: float, e_star: float, name: str) -> Path:
    text = MONO_DECK.read_text()

    def sub(key: str, value: str, source: str) -> str:
        out, count = re.subn(rf"(?mi)^\s*{key}\s*=.*$", f"  {key} = {value}", source)
        assert count == 1, key
        return out

    text = sub("saveMatricesAndVectorsInBinary", ".false.", text)
    text = sub("nuPrime", f"{nu_prime!r}", text)
    text = sub("EStar", f"{e_star!r}", text)
    # The database defaults to spectral angles; a direct solve takes them from the deck.
    text = text.replace("&otherNumericalParameters", "&otherNumericalParameters\n  thetaDerivativeScheme = 0\n  zetaDerivativeScheme = 0", 1)
    path = tmp_path / name
    path.write_text(text)
    return path


def test_database_points_match_direct_transport_matrix_solves(tmp_path: Path) -> None:
    """Every scan entry equals a direct namelist-level RHSMode=3 solve.

    The scan re-solves the deck with only the (nuPrime, EStar) coefficient
    fields replaced (`dataclasses.replace`); a fresh `run_transport_matrix`
    at the same point must give the same normalized coefficients to solver
    precision (~1e-12) -- a consistency check of the scan plumbing.
    """
    from dkx.monoenergetic import (
        monoenergetic_database,
        monoenergetic_dstar_from_transport_matrix,
    )
    from dkx.run import run_transport_matrix

    nu_values = [1.196132e-3, 0.3]
    er_values = [0.0, 2.0e-3]
    db = monoenergetic_database(MONO_DECK, nu_values, er_values)

    for i, nu_prime in enumerate(nu_values):
        for j, e_star in enumerate(er_values):
            deck = _write_mono_deck(
                tmp_path, nu_prime=nu_prime, e_star=e_star, name=f"point_{i}{j}.namelist"
            )
            run = run_transport_matrix(deck, emit=None)
            point = monoenergetic_dstar_from_transport_matrix(
                run.transport_matrix,
                nu_prime=nu_prime,
                delta=db.delta,
                g_hat=db.g_hat,
                i_hat=db.i_hat,
                iota=db.iota,
                b0_over_bbar=db.b0_over_bbar,
                fsab_hat2=db.fsab_hat2,
                r_hat=db.r_hat,
                x0=db.x0,
                w0=db.w0,
                nu_d_hat_x0=db.nu_d_hat_x0,
            )
            for key, direct in (
                ("d11_star", point.d11_star),
                ("d13_star", point.d13_star),
                ("d31_star", point.d31_star),
                ("d33_star", point.d33_star),
            ):
                scanned = float(np.asarray(getattr(db, key))[i, j])
                rel = abs(scanned - float(direct)) / max(abs(float(direct)), 1e-300)
                assert rel < 1e-12, f"{key} at ({nu_prime}, {e_star}): rel={rel:.3e}"


def test_database_defaults_to_spectral_angles(tmp_path: Path) -> None:
    """Undeclared angle schemes are spectral (0); a deck that names one keeps it."""
    from dkx.monoenergetic import monoenergetic_database

    def deck(scheme: int) -> Path:
        path = tmp_path / f"scheme{scheme}.namelist"
        path.write_text(MONO_DECK.read_text().replace(
            "&otherNumericalParameters", "&otherNumericalParameters\n  thetaDerivativeScheme = "
            f"{scheme}\n  zetaDerivativeScheme = {scheme}", 1))
        return path

    d11 = [float(np.asarray(monoenergetic_database(p, [0.3], [0.0], tol=1e-11).d11_star)[0, 0])
           for p in (MONO_DECK, deck(0), deck(2))]
    assert d11[0] == pytest.approx(d11[1], rel=1e-10)
    assert abs(d11[0] - d11[2]) > 1e-6 * abs(d11[2])


def test_low_collisionality_with_few_legendre_modes_warns(tmp_path: Path) -> None:
    """Both entry points flag nu* <= 1e-2 at Nxi < 80, and agree on nu*."""
    import warnings

    from dkx.monoenergetic import monoenergetic_database
    from dkx.run import run_transport_matrix

    with pytest.warns(UserWarning, match="Nxi >= 80") as caught:
        db = monoenergetic_database(MONO_DECK, [1.0e-3], [0.0])
    nu_star = float(np.asarray(db.nu_star)[0])
    assert nu_star <= 1e-2 and f"nu* = {nu_star:.2g}" in str(caught[0].message)
    deck = _write_mono_deck(tmp_path, nu_prime=1.0e-3, e_star=0.0, name="low.namelist")
    with pytest.warns(UserWarning, match=re.escape(f"nu* = {nu_star:.2g}")):
        run_transport_matrix(deck, emit=None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        monoenergetic_database(MONO_DECK, [10.0], [0.0])


def test_the_pitch_warning_reads_the_magnitude_of_a_signed_nu_star() -> None:
    """nu* carries the sign of iota (and of nu_n on RHSMode 3 decks such as W7-X, iota -0.87).

    The shipped W7-X monoenergetic deck at nuPrime = 1 has nu* = -0.96; it is not
    at low collisionality and must not warn, while nu* = -1e-3 must.
    """
    import warnings

    from dkx.monoenergetic import _warn_if_pitch_underresolved

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_if_pitch_underresolved(-0.96, 24)
    with pytest.warns(UserWarning, match="Nxi >= 80"):
        _warn_if_pitch_underresolved(-1.0e-3, 24)
    # W7-X EIM at nu/v = 1e-5: 140 modes leave D11* 1.9% low; 280 agree with MONKES to 5e-5.
    with pytest.warns(UserWarning, match="Nxi >= 245"):
        _warn_if_pitch_underresolved(-6.7e-5, 140)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_if_pitch_underresolved(-6.7e-5, 280)


def test_normalization_physics_gates() -> None:
    """The ICNTS normalization has exact anchors that pin the conversion.

    - ``D33* -> 1`` in the collisional limit (the Lorentz parallel
      conductivity equals ``(v^2/3nu) <B^2>/B0^2`` exactly, geometry free),
      which validates the ``D33`` conversion including the deflection
      frequency actually applied at the speed node.
    - Onsager symmetry ``D13* = -D31*`` at ``EStar = 0`` couples the two
      independently converted off-diagonal channels.
    - ``D11* > 0`` and ``nu_star`` reproduces the scan collisionality.
    """
    from dkx.monoenergetic import monoenergetic_database

    db = monoenergetic_database(MONO_DECK, [1.196132e-3, 10.0], [0.0])

    d33_hi = float(np.asarray(db.d33_star)[1, 0])
    assert abs(d33_hi - 1.0) < 5.0e-4  # measured 3.0e-4

    d13 = float(np.asarray(db.d13_star)[0, 0])
    d31 = float(np.asarray(db.d31_star)[0, 0])
    assert abs(d13 + d31) / abs(d31) < 5.0e-3  # measured 7.9e-4

    assert np.all(np.asarray(db.d11_star) > 0.0)
    assert np.all(np.asarray(db.nu_star) > 0.0)
    assert db.eps_t > 0.0
    assert np.all(np.asarray(db.v_e) == 0.0)


def _full_kinetic_lb_matrix():
    """The RHSMode=2 3x3 matrix of the PAS/DKES deck in Beidler L^B form.

    Applies the hat-unit ``transportMatrix -> L^B`` conversion factors of the
    :mod:`dkx.monoenergetic` docstring to the full-kinetic solve
    (rows/columns 1,2 share the radial factor; index 3 is the parallel
    channel).
    """
    from dkx.operator_build import _geometry_and_radial
    from dkx.inputs import load_sfincs_input
    from dkx.run import _grids_from_input, _raw_with_validated_overrides, run_transport_matrix

    run = run_transport_matrix(RHS2_DECK, emit=None)
    op = run.operator
    tm3 = np.asarray(run.transport_matrix)

    inp = load_sfincs_input(RHS2_DECK)
    raw = _raw_with_validated_overrides(inp)
    grids = _grids_from_input(inp, raw)
    geom, radial = _geometry_and_radial(nml=raw, grids=grids)

    delta = float(op.delta)
    g_hat, i_hat = float(geom.g_hat), float(geom.i_hat)
    iota, b0 = float(geom.iota), float(geom.b0_over_bbar)
    z = float(op.z_s[0])
    m_hat, t_hat = float(op.m_hat[0]), float(op.t_hat[0])
    r_hat = float(np.sqrt(2.0 * abs(float(radial.psi_hat)) / abs(b0)))
    dr_dpsi = 1.0 / (b0 * r_hat)
    g_plus = g_hat + iota * i_hat
    vth = np.sqrt(t_hat / m_hat)

    c11 = -(delta**2 / 4.0) * dr_dpsi**2 * t_hat**2 * g_hat**2 / (z**2 * b0 * vth * g_plus)
    c13 = +(delta / 2.0) * (t_hat * g_hat / (z * b0)) * dr_dpsi
    c31 = -(delta / 2.0) * (t_hat * g_hat / (z * b0)) * dr_dpsi
    c33 = vth * g_plus / b0
    lb_full = np.array(
        [
            [c11 * tm3[0, 0], c11 * tm3[0, 1], c13 * tm3[0, 2]],
            [c11 * tm3[1, 0], c11 * tm3[1, 1], c13 * tm3[1, 2]],
            [c31 * tm3[2, 0], c31 * tm3[2, 1], c33 * tm3[2, 2]],
        ]
    )
    return run, lb_full


def _mapped_nu_primes(op) -> np.ndarray:
    """Database nuPrime values equivalent to each deck speed node (module docstring)."""
    import jax.numpy as jnp

    from dkx.collisions import nu_d_hat_pitch_angle_scattering_v3
    from dkx.operator_build import _geometry_and_radial
    from dkx.inputs import load_sfincs_input
    from dkx.run import _grids_from_input, _raw_with_validated_overrides

    inp = load_sfincs_input(RHS2_DECK)
    raw = _raw_with_validated_overrides(inp)
    grids = _grids_from_input(inp, raw)
    geom, _radial = _geometry_and_radial(nml=raw, grids=grids)
    g_plus = float(geom.g_hat) + float(geom.iota) * float(geom.i_hat)
    b0 = float(geom.b0_over_bbar)

    x = np.asarray(op.x)
    vth = float(np.sqrt(op.t_hat[0] / op.m_hat[0]))
    nu_n = float(op.pas.nu_n)
    nud = np.asarray(
        nu_d_hat_pitch_angle_scattering_v3(
            x=op.x, z_s=op.z_s, m_hats=op.m_hat, n_hats=op.n_hat, t_hats=op.t_hat
        )
    )[0]
    nud_ref = float(
        np.asarray(
            nu_d_hat_pitch_angle_scattering_v3(
                x=jnp.asarray([1.0]), z_s=op.z_s, m_hats=op.m_hat, n_hats=op.n_hat, t_hats=op.t_hat
            )
        )[0, 0]
    )
    return (g_plus / b0) * (1.0 / nud_ref) * nu_n * nud / (x * vth)


def test_energy_convolution_reproduces_full_kinetic_transport_matrix(tmp_path: Path) -> None:
    """Convolved database == full RHSMode=2 3x3 matrix (PAS/DKES identity).

    With the database evaluated at the exact node-equivalent nuPrime values
    and the deck's own speed quadrature, all nine thermal matrix entries
    must match the full-kinetic solve to solver precision (measured max
    relative deviation 5.8e-14; asserted < 1e-10).
    """
    from dkx.monoenergetic import energy_convolution, monoenergetic_database

    run, lb_full = _full_kinetic_lb_matrix()
    op = run.operator
    nu_map = _mapped_nu_primes(op)

    fd_deck = tmp_path / "rhs2_fd.input.namelist"  # the full solve's own (deck default) angles
    fd_deck.write_text(RHS2_DECK.read_text().replace(
        "&otherNumericalParameters", "&otherNumericalParameters\n  thetaDerivativeScheme = 2\n  zetaDerivativeScheme = 2", 1))
    db = monoenergetic_database(fd_deck, sorted(float(v) for v in nu_map), [0.0])
    assert db.x0 == pytest.approx(1.0)

    thermal = energy_convolution(
        db,
        z_s=op.z_s,
        m_hats=op.m_hat,
        t_hats=op.t_hat,
        n_hats=op.n_hat,
        nu_n=float(op.pas.nu_n),
        x=op.x,
        x_weights=op.x_weights,
    )
    lb_conv = np.asarray(thermal.l_matrix[0])
    rel = np.abs(lb_conv - lb_full) / np.abs(lb_full)
    assert rel.max() < 1e-10, rel


def test_energy_convolution_interpolated_database_envelope() -> None:
    """A generic log-spaced database reproduces the thermal matrix within
    the measured database-resolution envelope.

    Twelve log-spaced nuPrime points spanning the node-equivalent range gave
    (measured 2026-07-12): L11 3.0e-3, L33 8.2e-4, L31/L13 1.0e-1 relative.
    D31/D13 dominate the interpolation error because they change sign inside
    the scanned collisionality decade; the envelope tightens with the grid
    (16 points: 4.0e-2).  Asserted with ~2x margins.
    """
    from dkx.monoenergetic import energy_convolution, monoenergetic_database

    run, lb_full = _full_kinetic_lb_matrix()
    op = run.operator
    nu_map = _mapped_nu_primes(op)

    grid = np.geomspace(nu_map.min() / 1.5, nu_map.max() * 1.5, 12)
    db = monoenergetic_database(RHS2_DECK, [float(v) for v in grid], [0.0])
    thermal = energy_convolution(
        db,
        z_s=op.z_s,
        m_hats=op.m_hat,
        t_hats=op.t_hat,
        n_hats=op.n_hat,
        nu_n=float(op.pas.nu_n),
        x=op.x,
        x_weights=op.x_weights,
    )
    lb_conv = np.asarray(thermal.l_matrix[0])
    rel = np.abs(lb_conv - lb_full) / np.abs(lb_full)
    assert rel[0, 0] < 7e-3, rel  # L11, measured 3.0e-3
    assert rel[2, 2] < 2e-3, rel  # L33, measured 8.2e-4
    assert rel[0, 2] < 2e-1, rel  # L13, measured 1.0e-1
    assert rel[2, 0] < 2e-1, rel  # L31, measured 1.0e-1


def test_gradient_of_convolved_l11_matches_finite_differences() -> None:
    """d(L11)/d(B_mn) through scan + conversion + convolution (headline AD).

    Builds the scan operator on a differentiable ``from_fourier`` geometry,
    runs a 2-point nuPrime database with implicit-differentiation solves,
    convolves to the thermal L11, and compares ``jax.grad`` against central
    finite differences (measured relative deviation 5.5e-10; asserted
    rtol <= 1e-5).
    """
    import jax
    import jax.numpy as jnp

    from dkx.operator_build import _geometry_and_radial
    from dkx.drift_kinetic import kinetic_operator_from_namelist
    from dkx.inputs import load_sfincs_input
    from dkx.magnetic_geometry import FluxSurfaceGeometry
    from dkx.monoenergetic import (
        energy_convolution,
        monoenergetic_database_from_operator,
    )
    from dkx.run import _grids_from_input, _raw_with_validated_overrides

    inp = load_sfincs_input(MONO_DECK)
    raw = _raw_with_validated_overrides(inp)
    grids = _grids_from_input(inp, raw)
    geom, radial = _geometry_and_radial(nml=raw, grids=grids)
    op0 = kinetic_operator_from_namelist(raw)

    g_hat, i_hat = float(geom.g_hat), float(geom.i_hat)
    iota, b0 = float(geom.iota), float(geom.b0_over_bbar)
    r_hat = float(np.sqrt(2.0 * abs(float(radial.psi_hat)) / abs(b0)))
    theta = jnp.asarray(grids.theta)
    zeta = jnp.asarray(grids.zeta)
    m_modes = jnp.asarray([0, 1, 2])
    n_modes = jnp.asarray([0, 0, 1])

    def l11_of(amp: jnp.ndarray) -> jnp.ndarray:
        bmnc = jnp.stack([jnp.asarray(1.0), amp, jnp.asarray(0.03)])
        fourier = FluxSurfaceGeometry.from_fourier(
            theta=theta, zeta=zeta, bmnc=bmnc, m=m_modes, n=n_modes,
            n_periods=10, iota=iota, g_hat=g_hat, i_hat=i_hat,
        )  # fmt: skip
        op_traced = replace(
            op0,
            b_hat=fourier.b_hat,
            db_hat_dtheta=fourier.db_hat_dtheta,
            db_hat_dzeta=fourier.db_hat_dzeta,
            d_hat=fourier.d_hat,
            b_hat_sup_theta=fourier.b_hat_sup_theta,
            b_hat_sup_zeta=fourier.b_hat_sup_zeta,
            b_hat_sub_theta=fourier.b_hat_sub_theta,
            b_hat_sub_zeta=fourier.b_hat_sub_zeta,
            fsab_hat2=fourier.fsab_hat2(
                theta_weights=op0.theta_weights, zeta_weights=op0.zeta_weights
            ),
        )
        db = monoenergetic_database_from_operator(
            op_traced, [0.2, 2.0], (0.0,),
            g_hat=g_hat, i_hat=i_hat, iota=iota, b0_over_bbar=b0, r_hat=r_hat,
            differentiable=True,
        )  # fmt: skip
        thermal = energy_convolution(
            db, z_s=[1.0], m_hats=[1.0], t_hats=[1.0], n_hats=[1.0],
            nu_n=3.0e-4, n_x=16, x_max=4.0,
        )  # fmt: skip
        return thermal.l11[0]

    amp0 = jnp.asarray(0.06)
    grad_ad = float(jax.grad(l11_of)(amp0))
    eps = 1.0e-5
    grad_fd = float((l11_of(amp0 + eps) - l11_of(amp0 - eps)) / (2.0 * eps))
    assert np.isfinite(grad_ad) and np.isfinite(grad_fd) and abs(grad_fd) > 0.0
    np.testing.assert_allclose(grad_ad, grad_fd, rtol=1e-5)


def test_scan_points_share_one_operator_structure() -> None:
    """E* = 0 and E* != 0 give the same operator pytree, so one compiled program serves a scan."""
    import jax

    from dkx.drift_kinetic import kinetic_operator_from_namelist
    from dkx.inputs import load_sfincs_input
    from dkx.monoenergetic import _operator_at
    from dkx.run import _raw_with_validated_overrides

    op = kinetic_operator_from_namelist(_raw_with_validated_overrides(load_sfincs_input(MONO_DECK)))
    kw = dict(g_hat=1.0, i_hat=0.0, iota=1.0, b0_over_bbar=1.0)
    trees = [
        jax.tree_util.tree_structure(_operator_at(op, nu_prime=0.2, e_star=e, **kw)) for e in (0.0, 1e-3)
    ]
    assert trees[0] == trees[1]


@pytest.mark.parametrize("facade", [False, True])
def test_database_save_load_roundtrip(tmp_path: Path, facade: bool) -> None:
    """The compact npz format round-trips grids, coefficients, and provenance."""
    from dkx.monoenergetic import load_database, monoenergetic_database, save_database

    path = tmp_path / "db.npz"
    if facade:
        from dkx.api import SolveInputs, run_monoenergetic_database

        request = SolveInputs(input_path=MONO_DECK, output_path=path)
        db = run_monoenergetic_database(request, [1.196132e-3, 0.5], [0.0, 1.0e-3])
    else:
        db = monoenergetic_database(MONO_DECK, [1.196132e-3, 0.5], [0.0, 1.0e-3])
        save_database(path, db)
    loaded = load_database(path)

    for key in ("nu_prime", "e_star", "d11_star", "d13_star", "d31_star", "d33_star"):
        np.testing.assert_array_equal(np.asarray(getattr(db, key)), np.asarray(getattr(loaded, key)))
    for key in (
        "x0", "w0", "nu_d_hat_x0", "delta", "alpha",
        "g_hat", "i_hat", "iota", "b0_over_bbar", "r_hat",
    ):  # fmt: skip
        assert float(getattr(db, key)) == float(getattr(loaded, key)), key
    assert float(np.asarray(db.fsab_hat2)) == float(np.asarray(loaded.fsab_hat2))
    assert "RHSMode" in loaded.deck_text
    np.testing.assert_allclose(np.asarray(loaded.nu_star), np.asarray(db.nu_star))

    with pytest.raises(FileExistsError):
        save_database(path, db, overwrite=False)


def test_cli_monoenergetic_database(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The thin CLI subcommand writes the npz database and prints the table."""
    from dkx import cli
    from dkx.monoenergetic import load_database

    out = tmp_path / "database.npz"
    rc = cli.main(
        [
            "monoenergetic-database",
            "--input", str(MONO_DECK),
            "--nu-prime", "1.196132e-3",
            "--e-star", "0.0",
            "--out", str(out),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert "D11*" in captured
    db = load_database(out)
    assert np.asarray(db.d11_star).shape == (1, 1)
    assert float(np.asarray(db.d11_star)[0, 0]) > 0.0


_SIGN_DECK = """&general
  RHSMode = 3
/
&geometryParameters
  geometryScheme = 1
  epsilon_t = -0.07053
  epsilon_h = 0
  epsilon_antisymm = 0
  iota = {iota}
  GHat = {g_hat}
  IHat = 0
  B0OverBBar = 1
  psiAHat = 0.05
  aHat = 0.5
  inputRadialCoordinate = 3
  rN_wish = 0.5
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
  Ntheta = 25
  Nzeta = 1
  Nxi = 48
  Nx = 1
  solverTolerance = 1d-9
/
"""


def test_cross_coefficient_sign_is_independent_of_the_iota_orientation(tmp_path) -> None:
    """Beidler's convention: D31* > 0 in the banana limit for either sign of iota and GHat."""
    from dkx.monoenergetic import monoenergetic_database

    got = {}
    for iota in (1.31, -1.31):
        for g_hat in (3.7, -3.7):
            deck = tmp_path / f"i{iota}_g{g_hat}.namelist"
            deck.write_text(_SIGN_DECK.format(iota=iota, g_hat=g_hat))
            db = monoenergetic_database(deck, [1e-3], [0.0], tol=1e-9)
            got[(iota, g_hat)] = [
                float(np.ravel(a)[0]) for a in (db.d11_star, db.d31_star, db.d13_star)
            ]
    ref = got[(1.31, 3.7)]
    assert ref[1] > 0.0
    for d11, d31, d13 in got.values():
        assert d31 > 0.0
        assert d13 == pytest.approx(-d31, rel=1e-6)
        assert [d11, d31, d13] == pytest.approx(ref, rel=1e-6)


def test_convolved_cross_coefficients_follow_the_iota_orientation(tmp_path) -> None:
    """The stored D31*/D13* carry sign(iota); the thermal L31/L13 flip with iota like the RHSMode=2 matrix."""
    from dkx.monoenergetic import energy_convolution, monoenergetic_database

    thermal = {}
    for iota in (1.31, -1.31):
        deck = tmp_path / f"i{iota}.namelist"
        deck.write_text(_SIGN_DECK.format(iota=iota, g_hat=3.7))
        db = monoenergetic_database(deck, [1e-3], [0.0], tol=1e-9)
        thermal[iota] = np.asarray(
            energy_convolution(db, z_s=[1.0], m_hats=[1.0], t_hats=[1.0], n_hats=[1.0], nu_n=1e-3, n_x=8).l_matrix[0]
        )
    plus, minus = thermal[1.31], thermal[-1.31]
    assert abs(plus[2, 0]) > 0.0
    np.testing.assert_allclose(minus[:2, 2], -plus[:2, 2], rtol=1e-6)
    np.testing.assert_allclose(minus[2, :2], -plus[2, :2], rtol=1e-6)
    np.testing.assert_allclose(minus[:2, :2], plus[:2, :2], rtol=1e-6)


def test_d33_extrapolates_to_the_circulating_fraction_as_nu_goes_to_zero(tmp_path) -> None:
    """``D33* -> f_c`` as ``nu* -> 0`` (Beidler et al., Nucl. Fusion 51, 076001 (2011), Sec. 2).

    On a circular tokamak surface, ``B = B0 (1 + 0.1 cos theta)``, the approach is
    ``D33* = f_c + c sqrt(nu*)``: at ``(Ntheta, Nxi) = (127, 400)`` the excess over
    ``f_c`` is 15.65%, 5.05% and 1.60% at ``nuPrime`` = 1e-3, 1e-4, 1e-5, a factor
    3.10 and 3.16 per decade (``sqrt(10)`` = 3.162).  Richardson extrapolation of the
    last two points in ``sqrt(nu)`` gives ``f_c`` to 4.8e-5; a three-point fit that
    also keeps an ``O(nu)`` term gives 2.2e-4, which bounds the extrapolation error.
    The 1e-3 tolerance sits above both.  ``Ntheta`` = 191 and ``Nxi`` = 800 move the
    ``nuPrime`` = 1e-5 value by 7e-6.  ``f_c`` is the independent quadrature of
    :func:`dkx.shaing_callen.trapped_fraction`.
    """
    from dkx.monoenergetic import monoenergetic_database
    from dkx.shaing_callen import trapped_fraction

    deck = tmp_path / "circular.namelist"
    deck.write_text(
        _SIGN_DECK.format(iota=0.4542, g_hat=3.7481)
        .replace("epsilon_t = -0.07053", "epsilon_t = -0.1")
        .replace("Ntheta = 25", "Ntheta = 127")
        .replace("Nxi = 48", "Nxi = 400")
    )
    db = monoenergetic_database(deck, [1e-4, 1e-5], [0.0], tol=1e-10)
    coarse, fine = (float(v) for v in np.ravel(db.d33_star))
    root10 = np.sqrt(10.0)
    extrapolated = (root10 * fine - coarse) / (root10 - 1.0)
    theta = np.linspace(0.0, 2.0 * np.pi, 512, endpoint=False)
    f_c = 1.0 - trapped_fraction(1.0 + 0.1 * np.cos(theta))
    assert fine / f_c - 1.0 == pytest.approx(0.0160, abs=5e-4)
    assert extrapolated == pytest.approx(f_c, rel=1e-3)


def test_w7x_eim_matches_monkes_at_the_same_coarse_grid(tmp_path) -> None:
    """W7-X EIM, ``s = 0.2``, ``nu/v = 0.016 1/m``, at ``(Ntheta, Nzeta, Nxi) = (15, 31, 40)``.

    The reference is MONKES ``add6c3f`` (Escoto et al., Nucl. Fusion 64, 076030
    (2024)) run on the YANCC ``boozmn_wout_w7x_eim.nc`` at this grid; its raw DKES
    coefficients are mapped to ``D*`` with the normalization of the W7-X row of
    ``validation/independent_cross_code_v1.json``.  Both codes keep the same 78
    Boozer modes and collocate the angles on the same grid, and they differ by
    7.4e-5, 8.8e-5 and 2.6e-6 in ``D11*``, ``D31*`` and ``D33*`` here and by
    8.0e-5, 8.7e-5 and 2.6e-6 at ``(27, 55, 140)``: the difference does not move
    with the grid, so it comes from the mode amplitudes (the two codes
    interpolate between surfaces differently, up to 1.7e-6 B00), not from the
    discretization.  The 3e-4 tolerance is three times the measured value.
    """
    import json

    from dkx.monoenergetic import monoenergetic_database
    from tools.release.artifacts import dkes_to_beidler

    root = Path(__file__).resolve().parents[1]
    case = next(c for c in json.loads(
        (root / "validation" / "independent_cross_code_v1.json").read_text()
    )["cases"] if c["id"] == "w7x_eim_monkes")
    norm = case["normalization"]
    deck = (root / case["inputs"]["dkx_deck"]).read_text()
    for key, value in (("Ntheta", 15), ("Nzeta", 31), ("Nxi", 40)):
        deck, count = re.subn(rf"(?m)^(\s*{key}\s*=).*$", rf"\g<1> {value}", deck)
        assert count == 1, key
    (tmp_path / "w7x.namelist").write_text(deck)
    db = monoenergetic_database(tmp_path / "w7x.namelist", [norm["nu_prime"]], [0.0])
    monkes = dkes_to_beidler(
        d11=4.022182099624791e-03, d31=-3.274454542874629e-02, d13=3.274452895482070e-02,
        d33=3.774441152032679e01, d33_spitzer=4.139193315317884e01,
        nu_over_v=case["equations"]["nu_over_v_per_m"], g_hat=norm["g_hat_T_m"],
        iota=norm["iota"], b0_over_bbar=norm["B0_T"], r_hat=norm["local_r_m"],
        raw_b0_over_bbar=norm["raw_B0_T"], cross_orientation=norm["cross_orientation"],
        psi_p=norm["psi_p_reference"],
    )
    for ij in ("11", "31", "13", "33"):
        got = float(np.ravel(getattr(db, f"d{ij}_star"))[0])
        assert got == pytest.approx(monkes[f"D{ij}_star"], rel=3e-4), ij


def test_w7x_eim_reproduces_the_monkes_example_database(tmp_path) -> None:
    """MONKES ``examples/W7X-EIM/dkes_input`` database (``add6c3f``), from a coarse grid.

    The database is MONKES's own run on a DKES ``ddkes2`` input at
    ``(Ntheta, Nzeta, Nxi) = (31, 61, 160)``. ``w7x_eim_dkes_mdke.input.namelist`` is
    that input as a ``geometryScheme = 13`` deck: ``boozer_bmnc(m, n) = borbi(n, m)``,
    ``iota = chip/psip``, ``GHat = -bzeta``, the mirror image ``(iota, n) -> (-iota, -n)``
    of ``w7x_eim_mdke``. At the database grid DKX reproduces every row from
    ``nu/v = 0.3`` to ``3e-4`` to 5e-11 (same Fourier-collocation and Legendre
    discretization, same 100 modes); below that the two codes separate (1.0e-5 at
    ``1e-4``, 2.4e-2 at ``1e-5``). At ``(15, 31, 40)`` DKX is within 1.6e-5 of the
    ``E_r = 0`` rows at ``nu/v = 0.1`` and ``0.01`` and of the ``E_r/v = 3e-4`` rows
    (7.3e-5 with the field taken per DKX's ``r_hat``; ``D11*`` at ``0.1`` is 0.25% below its ``E_r = 0`` row);
    the tolerance is 2e-4. ``E*`` is :func:`e_star_for_er_over_v` with MONKES's ``psip``.

    ``GHat = -bzeta`` is the toroidal-angle convention of the translation:
    ``(G, I) -> (-G, -I)`` describes the same field, so with ``IHat = 0`` both signs
    of ``GHat`` must give the same coefficients, and do, to round-off.
    """
    from dkx.monoenergetic import monoenergetic_database
    from tools.release.artifacts import dkes_to_beidler, e_star_for_er_over_v

    root = Path(__file__).resolve().parents[1]
    deck = (root / "validation/inputs/w7x_eim_dkes_mdke.input.namelist").read_text()
    for key, value in (("Ntheta", 15), ("Nzeta", 31), ("Nxi", 40)):
        deck, count = re.subn(rf"(?m)^(\s*{key}\s*=).*$", rf"\g<1> {value}", deck)
        assert count == 1, key
    g_hat, iota, b0, psi_p = 14.0876, 0.4512 / 0.5237, 2.4311, 0.5237  # bzeta, chip/psip, borbi(0,0), psip
    r_hat = (2 * 0.2 * 0.30319016659006065 / b0) ** 0.5  # sqrt(2 s psiAHat / B0), labels of the deck
    nu_prime_per_nu_over_v = g_hat / b0 / 0.8360276804879032  # |G + iota I|/B0 / nuDHat(x0) (normalization_contract)
    # (nu/v [1/m], E_r/v [V s/m^2]): MONKES D11, D31, D13, D33, D33_Spitzer (raw rows of the database)
    rows = {
        (0.1, 0.0): (8.203825856789445e-03, -6.314388928966534e-03, 6.314388928967790e-03,
                     6.540004603642041e00, 6.628557164949894e00),
        (0.01, 0.0): (3.404582820706755e-03, -3.962755023427194e-02, 3.962755023427266e-02,
                      5.800868190595923e01, 6.628557164949895e01),
        (0.1, 3e-4): (8.183057468135210e-03, -6.314454782073748e-03, 6.314454782074902e-03,
                      6.540004638617009e00, 6.628557164949894e00),
    }
    rows[0.01, 3e-4] = (3.404803761412895e-03, -3.962835731974645e-02, 3.962835731974804e-02,
                        5.800881358244631e01, 6.628557164949895e01)
    nus, ers = (0.1, 0.01), (0.0, 3e-4)
    e_star_per_er_over_v = e_star_for_er_over_v(1.0, g_hat=g_hat, iota=iota, b0_over_bbar=b0, psi_p=psi_p)

    def scan(sign, nu_values, er_values):
        path = tmp_path / f"w7x_{sign:+.0f}.namelist"
        path.write_text(deck.replace(f"GHat = {g_hat:.16e}", f"GHat = {sign * g_hat:.16e}"))
        assert sign > 0 or path.read_text() != deck
        db = monoenergetic_database(path, [nu_prime_per_nu_over_v * nu for nu in nu_values],
                                    [e_star_per_er_over_v * er for er in er_values])  # fmt: skip
        return np.stack([np.asarray(getattr(db, f"d{ij}_star")) for ij in ("11", "31", "13", "33")], -1)

    got = scan(1.0, nus, ers)
    np.testing.assert_allclose(scan(-1.0, nus[:1], ers[1:])[0, 0], got[0, 1], rtol=1e-10)
    for (nu, er), (d11, d31, d13, d33, d33_spitzer) in rows.items():
        monkes = dkes_to_beidler(
            d11=d11, d31=d31, d13=d13, d33=d33, d33_spitzer=d33_spitzer, nu_over_v=nu, g_hat=g_hat, iota=iota,
            b0_over_bbar=b0, r_hat=r_hat, raw_b0_over_bbar=b0, psi_p=psi_p,
        )
        reference = [monkes[f"D{ij}_star"] for ij in ("11", "31", "13", "33")]
        assert list(got[nus.index(nu), ers.index(er)]) == pytest.approx(reference, rel=2e-4), (nu, er)


def test_w7x_eim_field_effect_matches_monkes_at_low_collisionality(tmp_path) -> None:
    """The change of ``D11*`` caused by ``E_r/v = 3e-4`` at ``nu/v = 3e-4`` and ``1e-3`` matches MONKES.

    MONKES ``examples/W7X-EIM/dkes_input`` database (``add6c3f``, ``(31, 61, 160)``), raw ``D11``; DKX at
    ``(15, 31, 40)``. The ratio ``D11(E_r)/D11(0)`` cancels the grid error both rows share. Taking the field
    per DKX's ``r_hat`` instead of MONKES's ``psip`` multiplies ``E*`` by ``psip/(B0 r_hat)`` = 0.964 (3.6% weak),
    and the change comes out 7.1% and 6.0% too small; with :func:`e_star_for_er_over_v` it is within 1.6% and
    0.12%. Only ``|E*|`` is mapped; ``D11*`` is even in ``E_r``.
    """
    from dkx.monoenergetic import monoenergetic_database
    from tools.release.artifacts import e_star_for_er_over_v, nu_prime_for_nu_over_v

    deck = (Path(__file__).resolve().parents[1] / "validation/inputs/w7x_eim_dkes_mdke.input.namelist").read_text()
    for key, value in (("Ntheta", 15), ("Nzeta", 31), ("Nxi", 40)):
        deck, count = re.subn(rf"(?m)^(\s*{key}\s*=).*$", rf"\g<1> {value}", deck)
        assert count == 1, key
    (tmp_path / "w7x.namelist").write_text(deck)
    g_hat, iota, b0, psi_p = 14.0876, 0.4512 / 0.5237, 2.4311, 0.5237  # bzeta, chip/psip, borbi(0,0), psip
    monkes_d11 = {(3e-4, 0.0): 4.279607172778349e-03, (3e-4, 3e-4): 4.191516535237899e-03,
                  (1e-3, 0.0): 2.447678833565718e-03, (1e-3, 3e-4): 2.441053561136054e-03}
    nus = (3e-4, 1e-3)
    db = monoenergetic_database(
        tmp_path / "w7x.namelist",
        [nu_prime_for_nu_over_v(nu, g_hat=g_hat, i_hat=0.0, iota=iota, b0_over_bbar=b0, nu_d_hat_x0=0.8360276804879032) for nu in nus],
        [0.0, e_star_for_er_over_v(3e-4, g_hat=g_hat, iota=iota, b0_over_bbar=b0, psi_p=psi_p)],
    )
    d11 = np.asarray(db.d11_star)
    for i, (nu, tol) in enumerate(((3e-4, 0.03), (1e-3, 0.01))):
        reference = monkes_d11[nu, 3e-4] / monkes_d11[nu, 0.0] - 1.0
        assert d11[i, 1] / d11[i, 0] - 1.0 == pytest.approx(reference, rel=tol), nu


def test_e_star_for_er_over_v_is_a_magnitude_and_rejects_bad_inputs() -> None:
    from tools.release.artifacts import e_star_for_er_over_v

    kw = dict(g_hat=14.0876, iota=0.86156, b0_over_bbar=2.4311, psi_p=0.5237)
    value = e_star_for_er_over_v(3e-4, **kw)
    assert value == pytest.approx(3e-4 * 14.0876 / (2.4311 * 0.86156 * 0.5237), rel=1e-14)
    flipped = dict(g_hat=-14.0876, iota=-0.86156, b0_over_bbar=-2.4311, psi_p=-0.5237)
    assert e_star_for_er_over_v(-3e-4, **flipped) == value
    for key in kw:
        with pytest.raises(ValueError, match="nonzero"):
            e_star_for_er_over_v(3e-4, **{**kw, key: 0.0})
        for bad in (float("nan"), float("inf")):
            with pytest.raises(ValueError, match="finite"):
                e_star_for_er_over_v(3e-4, **{**kw, key: bad})
    for bad in (float("nan"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            e_star_for_er_over_v(bad, **kw)
    assert e_star_for_er_over_v(0.0, **kw) == 0.0
    # The same physical surface with R_bar = 2 m: G_hat and the field halve per unit, E* is unchanged.
    assert e_star_for_er_over_v(3e-4, **{**kw, "g_hat": 14.0876 / 2.0}, r_bar=2.0) == pytest.approx(value, rel=1e-14)
    with pytest.raises(ValueError, match="nonzero"):
        e_star_for_er_over_v(3e-4, **kw, r_bar=0.0)


def test_er_reversal_parity_holds_only_with_stellarator_symmetry(tmp_path) -> None:
    """``D*(E_r) = D*(-E_r)`` on a stellarator-symmetric field, and only there.

    Reversing ``theta``, ``zeta``, ``xi`` and ``E_r`` maps the DKES-trajectory monoenergetic equation onto
    itself when ``B(-theta, -zeta) = B(theta, zeta)`` (Landreman et al., Phys. Plasmas 21, 042503 (2014),
    section VI), so every coefficient is even in ``E_r``. A sine harmonic breaks it, and the same reflection
    then maps the field with ``+b_mns`` at ``E_r`` onto ``-b_mns`` at ``-E_r``. W7-X EIM deck (MONKES
    ``dkes_input``) at ``(9, 15, 16)``, ``nu' = 1e-2, 1e-3``, ``E* = +-0.05``. Measured: 5.6e-13 (``D11*``)
    on the symmetric field; with ``b_11^s = 0.02``, ``D31*`` changes by 122% and ``D11*`` by 0.22% on
    reversal. The reflected pair agrees to 1e-13 in ``D31*``, ``D33*``; in ``D11*`` and ``D13*`` it differs
    by a discretization error that falls with the grid (D11*: 4.2e-3 at ``(9, 15, 16)``, 4.5e-6 at ``(15, 31, 32)``;
    the same at ``E_r = 0``), so only ``D31*`` and ``D33*`` of the pair are checked here.
    """
    from dkx.monoenergetic import monoenergetic_database

    deck = (Path(__file__).resolve().parents[1] / "validation/inputs/w7x_eim_dkes_mdke.input.namelist").read_text()
    for key, value in (("Ntheta", 9), ("Nzeta", 15), ("Nxi", 16)):
        deck, count = re.subn(rf"(?m)^(\s*{key}\s*=).*$", rf"\g<1> {value}", deck)
        assert count == 1, key

    def coefficients(sine: float, e_star: float) -> np.ndarray:
        path = tmp_path / f"w7x_{sine:+.2f}_{e_star:+.2f}.namelist"
        extra = f"  boozer_bmns(1,1) = {sine:.6e}\n" if sine else ""
        path.write_text(deck.replace("  boozer_bmnc(0,0) =", extra + "  boozer_bmnc(0,0) ="))
        db = monoenergetic_database(path, [1e-2, 1e-3], [e_star], tol=1e-11)
        return np.stack([np.ravel(getattr(db, f"d{ij}_star")) for ij in ("11", "31", "13", "33")])

    symmetric = coefficients(0.0, 0.05)
    np.testing.assert_allclose(coefficients(0.0, -0.05), symmetric, rtol=1e-9, atol=1e-12)
    broken = coefficients(0.02, 0.05)
    reversed_field = coefficients(0.02, -0.05)
    assert np.max(np.abs(reversed_field[1] / broken[1] - 1.0)) > 0.5  # D31*
    assert np.max(np.abs(reversed_field[0] / broken[0] - 1.0)) > 1e-3  # D11*
    reflected = coefficients(-0.02, -0.05)
    np.testing.assert_allclose(reflected[[1, 3]], broken[[1, 3]], rtol=1e-9, atol=1e-12)


@pytest.mark.slow
def test_w7x_eim_finite_er_resolution_ladder_converges_onto_monkes(tmp_path) -> None:
    """In the sqrt(nu) regime with E_r, DKX converges onto the MONKES database as the grid is refined.

    W7-X EIM DKES deck, ``nu/v = 3e-5`` 1/m, ``E_r/v = 0`` and ``3e-4`` V s/m^2 (MONKES ``add6c3f``,
    ``examples/W7X-EIM/dkes_input``, ``31 x 61 x 160``, raw ``D11``; ``E*`` per the deck's ``psip``). Measured
    ``D11*`` against MONKES (Perlmutter CPU, JAX 0.12.1): ``15 x 31 x 64`` -6.6% / -4.4%, ``19 x 41 x 96``
    -2.1% / -1.1%, ``25 x 51 x 128`` -0.7% / -0.4%, ``31 x 61 x 160`` -0.3% / -0.2% (E_r = 0 / E_r). The test
    runs the first two rungs and asserts that the error falls by at least 2x and is within 2.5% and 1.5%
    on the second rung (4 min on a shared 4-core host).
    """
    from dkx.monoenergetic import monoenergetic_database
    from tools.release.artifacts import dkes_to_beidler, e_star_for_er_over_v, nu_prime_for_nu_over_v

    base = (Path(__file__).resolve().parents[1] / "validation/inputs/w7x_eim_dkes_mdke.input.namelist").read_text()
    g_hat, iota, b0, psi_p = 14.0876, 0.4512 / 0.5237, 2.4311, 0.5237
    r_hat = (2 * 0.2 * 0.30319016659006065 / b0) ** 0.5
    nu = 3e-5
    monkes = {0.0: 2.810661936903304e-02, 3e-4: 1.560611355971947e-02}
    reference = {er: dkes_to_beidler(d11=d11, d31=0.0, d13=0.0, d33=1.0, d33_spitzer=1.0, nu_over_v=nu, g_hat=g_hat, iota=iota,
                                     b0_over_bbar=b0, r_hat=r_hat, raw_b0_over_bbar=b0, psi_p=psi_p)["D11_star"]
                 for er, d11 in monkes.items()}
    errors = []
    for i, grid in enumerate(((15, 31, 64), (19, 41, 96))):
        deck = base
        for key, value in zip(("Ntheta", "Nzeta", "Nxi"), grid):
            deck, count = re.subn(rf"(?m)^(\s*{key}\s*=).*$", rf"\g<1> {value}", deck)
            assert count == 1, key
        path = tmp_path / f"w7x_{i}.namelist"
        path.write_text(deck)
        db = monoenergetic_database(
            path,
            [nu_prime_for_nu_over_v(nu, g_hat=g_hat, i_hat=0.0, iota=iota, b0_over_bbar=b0, nu_d_hat_x0=0.8360276804879032)],
            [e_star_for_er_over_v(er, g_hat=g_hat, iota=iota, b0_over_bbar=b0, psi_p=psi_p) if er else 0.0 for er in monkes],
            tol=1e-10,
        )
        d11 = np.ravel(db.d11_star)
        errors.append([abs(d11[j] / reference[er] - 1.0) for j, er in enumerate(monkes)])
    assert all(fine < coarse / 2.0 for coarse, fine in zip(*errors)), errors
    assert errors[1][0] < 0.025 and errors[1][1] < 0.015, errors
