"""Unit tests for VMEC Nyquist-drop and nuPrime clamp diagnostics."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dkx.magnetic_geometry import (
    VmecRadialInterpolation,
    _vmec_included_modes,
    vmec_nyquist_drop_diagnostics,
)
from dkx.monoenergetic import (
    MonoenergeticDatabase,
    _dstar_lookup,
    nu_prime_clamp_fraction,
    warn_if_nu_prime_clamped,
)


def _synthetic_vmec_wout(
    *,
    lasym: bool = False,
    bmnc: np.ndarray | None = None,
    bmns: np.ndarray | None = None,
) -> tuple[SimpleNamespace, VmecRadialInterpolation]:
    """Minimal VmecWout-like object with both core and Nyquist harmonics."""
    if bmnc is None:
        bmnc = np.array(
            [
                [1.0, 1.0],
                [0.10, 0.10],
                [0.02, 0.02],  # dropped by m >= mpol (3 >= 3)
                [0.05, 0.05],  # dropped by |n/nfp| > ntor (3 > 2)
            ],
            dtype=np.float64,
        )
    w = SimpleNamespace(
        nfp=3,
        mpol=3,
        ntor=2,
        lasym=lasym,
        xm_nyq=np.array([0.0, 1.0, 3.0, 2.0]),
        xn_nyq=np.array([0.0, 3.0, 0.0, 9.0]),  # n/nfp = [0, 1, 0, 3]
        bmnc=bmnc,
        bmns=bmns,
    )
    interp = VmecRadialInterpolation(
        index_full=(0, 1),
        weight_full=(0.5, 0.5),
        index_half=(0, 1),
        weight_half=(0.5, 0.5),
        psi_n=0.5,
        psi_n_full=np.array([0.0, 1.0]),
        psi_n_half=np.array([0.5]),
    )
    return w, interp


def _synthetic_monoenergetic_db() -> MonoenergeticDatabase:
    nu_grid = jnp.array([1e-3, 1e-2, 1e-1, 1.0], dtype=jnp.float64)
    er_grid = jnp.array([0.0, 1e-2], dtype=jnp.float64)
    ones = jnp.ones((nu_grid.size, er_grid.size), dtype=jnp.float64)
    return MonoenergeticDatabase(
        nu_prime=nu_grid,
        e_star=er_grid,
        d11_star=ones,
        d13_star=0.1 * ones,
        d31_star=0.1 * ones,
        d33_star=ones,
        iota=1.0,
        g_hat=1.0,
        i_hat=0.0,
        b0_over_bbar=1.0,
        fsab_hat2=1.0,
        r_hat=0.1,
        delta=1e-3,
        alpha=1.0,
        x0=1.0,
        w0=1.0,
        nu_d_hat_x0=1.0,
    )


def test_vmec_nyquist_drop_diagnostics_and_cosine_warning() -> None:
    w, interp = _synthetic_vmec_wout()
    n_dropped, max_b_rel = vmec_nyquist_drop_diagnostics(w=w, interp=interp)
    assert n_dropped == 2
    assert max_b_rel == pytest.approx(0.05)

    with pytest.warns(
        UserWarning,
        match=r"dropped 2 Nyquist harmonic\(s\) from bmnc \(cosine\).*5\.000e-02.*passing min_Bmn_to_load",
    ):
        idx1, _ = _vmec_included_modes(
            w=w,
            interp=interp,
            vmec_nyquist_option=1,
            min_bmn_to_load=0.0,
            ripple_scale=1.0,
            helicity_n=0,
            helicity_l=0,
        )
    assert list(idx1) == [0, 1]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        idx2, _ = _vmec_included_modes(
            w=w,
            interp=interp,
            vmec_nyquist_option=2,
            min_bmn_to_load=0.0,
            ripple_scale=1.0,
            helicity_n=0,
            helicity_l=0,
        )
    assert len(caught) == 0
    assert list(idx2) == [0, 1, 2, 3]


def test_vmec_nyquist_drop_sine_only_mode() -> None:
    """Asymmetric (lasym=True) sine-only Nyquist mode is diagnosed and labeled bmns (sine)."""
    bmnc = np.array(
        [
            [1.0, 1.0],
            [0.10, 0.10],
            [0.0, 0.0],  # zero in cosine table
            [0.0, 0.0],  # zero in cosine table
        ],
        dtype=np.float64,
    )
    bmns = np.array(
        [
            [0.0, 0.0],
            [0.08, 0.08],
            [0.0, 0.0],
            [0.03, 0.03],  # sine-only Nyquist mode (|n/nfp| = 3 > ntor = 2)
        ],
        dtype=np.float64,
    )
    w, interp = _synthetic_vmec_wout(lasym=True, bmnc=bmnc, bmns=bmns)

    # Cosine table has no dropped modes passing min_bmn_to_load=1e-6.
    n_cos, max_cos = vmec_nyquist_drop_diagnostics(w=w, interp=interp, min_bmn_to_load=1e-6)
    assert n_cos == 0
    assert max_cos == 0.0
    with warnings.catch_warnings(record=True) as caught_cos:
        warnings.simplefilter("always")
        idx_cos, _ = _vmec_included_modes(
            w=w,
            interp=interp,
            vmec_nyquist_option=1,
            min_bmn_to_load=1e-6,
            ripple_scale=1.0,
            helicity_n=0,
            helicity_l=0,
        )
    assert len(caught_cos) == 0
    assert list(idx_cos) == [0, 1]

    # Sine table has 1 dropped Nyquist mode with relative amplitude 0.03.
    n_sin, max_sin = vmec_nyquist_drop_diagnostics(
        w=w, interp=interp, min_bmn_to_load=1e-6, amplitude_table=w.bmns
    )
    assert n_sin == 1
    assert max_sin == pytest.approx(0.03)

    with pytest.warns(
        UserWarning,
        match=r"dropped 1 Nyquist harmonic\(s\) from bmns \(sine\).*3\.000e-02.*passing min_Bmn_to_load",
    ):
        idx_sin, _ = _vmec_included_modes(
            w=w,
            interp=interp,
            vmec_nyquist_option=1,
            min_bmn_to_load=1e-6,
            ripple_scale=1.0,
            helicity_n=0,
            helicity_l=0,
            amplitude_table=w.bmns,
        )
    assert list(idx_sin) == [1]


def test_nu_prime_clamp_diagnostics_and_ad_jit_safety() -> None:
    db = _synthetic_monoenergetic_db()

    # In-range query: zero clamping, no warning from explicit diagnostic boundary.
    in_range = jnp.array([2e-3, 1e-2, 5e-1], dtype=jnp.float64)
    e_zero = jnp.zeros_like(in_range)
    assert float(nu_prime_clamp_fraction(db, in_range)) == pytest.approx(0.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        frac_in = warn_if_nu_prime_clamped(db, in_range)
        _dstar_lookup(db, in_range, e_zero)
    assert frac_in == pytest.approx(0.0)
    assert len(caught) == 0

    # Out-of-range query (> 1% clamped): explicit diagnostic boundary warns;
    # _dstar_lookup stays pure JAX with no host-sync warning side effect.
    out_of_range = jnp.array([1e-5, 1e-2, 10.0], dtype=jnp.float64)
    assert float(nu_prime_clamp_fraction(db, out_of_range)) == pytest.approx(2.0 / 3.0)
    with pytest.warns(UserWarning, match=r"nuPrime lookup clamped 66\.7%"):
        frac_out = warn_if_nu_prime_clamped(db, out_of_range)
    assert frac_out == pytest.approx(2.0 / 3.0)

    with warnings.catch_warnings(record=True) as caught_lookup:
        warnings.simplefilter("always")
        _dstar_lookup(db, out_of_range, jnp.zeros_like(out_of_range))
    assert len(caught_lookup) == 0

    # Traced jit + grad path: no host-concretization error, finite values & grads.
    @jax.jit
    def loss(nu_q: jnp.ndarray) -> jnp.ndarray:
        d11, d13, d31, d33 = _dstar_lookup(db, nu_q, jnp.zeros_like(nu_q))
        return jnp.sum(d11 + d13 + d31 + d33)

    val = loss(out_of_range)
    grad_val = jax.grad(loss)(out_of_range)
    assert np.isfinite(float(val))
    assert np.all(np.isfinite(np.asarray(grad_val)))
