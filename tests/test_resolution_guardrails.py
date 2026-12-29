"""Unit tests for VMEC Nyquist-drop and nuPrime clamp diagnostics."""

from __future__ import annotations

import warnings
from dataclasses import replace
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
    nu_prime_outside_fraction,
    warn_if_nu_prime_outside,
)
from dkx.vmec_wout import _warn_once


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


def _included(w, interp, option=1, table=None, threshold=0.0):
    return _vmec_included_modes(w=w, interp=interp, vmec_nyquist_option=option, min_bmn_to_load=threshold, ripple_scale=1.0,
                                helicity_n=0, helicity_l=0, amplitude_table=table)  # fmt: skip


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

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _warn_once.cache_clear()
        for _ in range(2):
            idx1, _ = _included(w, interp)
    assert len(caught) == 1 and "cuts 2 of 4 |B| harmonics" in str(caught[0].message)
    assert list(idx1) == [0, 1]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _warn_once.cache_clear()
        idx2, _ = _included(w, interp, option=2)
    assert len(caught) == 0
    assert list(idx2) == [0, 1, 2, 3]


def test_vmec_nyquist_drop_sine_only_mode() -> None:
    """Asymmetric (lasym=True) sine-only Nyquist mode is counted, and warned about once."""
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

    # The zero cosine harmonics are not counted, the sine one is.
    for table, expected in ((None, (1, 0.03)), (w.bmns, (1, 0.03)), (w.bmnc, (0, 0.0))):
        assert vmec_nyquist_drop_diagnostics(w=w, interp=interp, amplitude_table=table) == pytest.approx(expected)
    w.bmnc[3] = 0.04  # the same harmonic in both tables counts once
    assert vmec_nyquist_drop_diagnostics(w=w, interp=interp) == pytest.approx((1, 0.05))
    w.bmnc[3] = 0.0

    # The loader selects from both tables; the one warning still fires, once.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _warn_once.cache_clear()
        for table in (None, w.bmns):
            assert list(_included(w, interp, table=table)[0]) == [0, 1]
    assert len(caught) == 1 and "the largest 3.0e-02 of B00" in str(caught[0].message)


@pytest.mark.parametrize("cosine, sine, threshold, expected", [
    ([0.04, -0.04], [0.0, 0.0], 0.0, (0, 0.0)),  # the two radial points cancel
    ([0.04, 0.04], [0.03, 0.03], 0.0, (1, 0.05)),
    ([0.04, 0.04], [0.03, 0.03], 0.035, (1, 0.04)),  # the sine part is filtered out
    ([0.04, 0.04], [0.03, 0.03], 0.045, (0, 0.0)),  # both parts are
])  # fmt: skip
def test_the_drop_diagnostics_interpolate_and_filter_each_table_as_the_loader_does(cosine, sine, threshold, expected) -> None:
    w, interp = _synthetic_vmec_wout(lasym=True, bmnc=np.zeros((4, 2)), bmns=np.zeros((4, 2)))
    w.bmnc[0] = w.bmns[1] = 1.0  # one harmonic of each table is always kept
    w.bmnc[2], w.bmns[2] = cosine, sine  # row 2 has m = mpol and is cut
    found = vmec_nyquist_drop_diagnostics(w=w, interp=interp, min_bmn_to_load=threshold)
    assert found == pytest.approx(expected)
    loaded = [set(_included(w, interp, option, table, threshold)[0])
              for option in (2, 1) for table in (w.bmnc, w.bmns)]  # fmt: skip
    if threshold:  # the harmonics that option 1 loses in the loader
        assert len((loaded[0] | loaded[1]) - (loaded[2] | loaded[3])) == expected[0]


def test_nu_prime_clamp_diagnostics_and_ad_jit_safety() -> None:
    db = _synthetic_monoenergetic_db()

    # In-range query: nothing outside, no warning.
    in_range = jnp.array([2e-3, 1e-2, 5e-1], dtype=jnp.float64)
    e_zero = jnp.zeros_like(in_range)
    assert float(nu_prime_outside_fraction(db, in_range)) == pytest.approx(0.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        frac_in = warn_if_nu_prime_outside(db, in_range)
        _dstar_lookup(db, in_range, e_zero)
    assert frac_in == pytest.approx(0.0)
    assert len(caught) == 0

    # Out-of-range query: the host function warns, the lookup itself never does.
    out_of_range = jnp.array([1e-5, 1e-2, 10.0], dtype=jnp.float64)
    assert float(nu_prime_outside_fraction(db, out_of_range)) == pytest.approx(2.0 / 3.0)
    with pytest.warns(UserWarning, match=r"66\.7% of the nuPrime nodes are outside the database grid, including 0 NaN"):
        frac_out = warn_if_nu_prime_outside(db, out_of_range)
    assert frac_out == pytest.approx(2.0 / 3.0)

    with warnings.catch_warnings(record=True) as caught_lookup:
        warnings.simplefilter("always")
        _dstar_lookup(db, out_of_range, jnp.zeros_like(out_of_range))
    assert len(caught_lookup) == 0

    # A NaN node is not in range.
    with_nan = jnp.array([jnp.nan, 1e-2], dtype=jnp.float64)
    assert float(nu_prime_outside_fraction(db, with_nan)) == pytest.approx(0.5)
    with pytest.warns(UserWarning, match=r"50\.0% .* including 1 NaN \(finite nodes span \[1\.000e-02"):
        assert warn_if_nu_prime_outside(db, with_nan) == pytest.approx(0.5)

    with pytest.warns(UserWarning, match=r"including 2 NaN \(no finite node"):
        assert warn_if_nu_prime_outside(db, jnp.full(2, jnp.nan)) == 1.0

    # No nodes: nothing is outside.  No grid: refused.  Both functions, and under jit.
    none = jnp.zeros(0)
    empty = replace(db, nu_prime=none)
    for function in (nu_prime_outside_fraction, warn_if_nu_prime_outside):
        assert float(function(db, none)) == 0.0
        with pytest.raises(ValueError, match="no nuPrime values"):
            function(empty, in_range)
    assert float(jax.jit(lambda q: nu_prime_outside_fraction(db, q))(none)) == 0.0

    # Traced jit + grad path: no host-concretization error, finite values & grads.
    @jax.jit
    def loss(nu_q: jnp.ndarray) -> jnp.ndarray:
        d11, d13, d31, d33 = _dstar_lookup(db, nu_q, jnp.zeros_like(nu_q))
        return jnp.sum(d11 + d13 + d31 + d33)

    val = loss(out_of_range)
    grad_val = jax.grad(loss)(out_of_range)
    assert np.isfinite(float(val))
    assert np.all(np.isfinite(np.asarray(grad_val)))
