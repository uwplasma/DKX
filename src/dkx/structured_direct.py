"""Structured direct route: when it applies, what it costs, and its speed-coupled form.

The applicability tests and memory model of the per-``(species, x)``
block-Thomas route live here, beside the speed-coupled elimination below; the
factorizations and solves of the per-``(species, x)`` route stay in
:mod:`dkx.solve` until they are moved too (plan section 11.2 ``solvers/structured``;
the old ``solvers/`` package name stays retired).

**Speed-coupled elimination.**
The per-``(species, x)`` structured route (:func:`dkx.solve.build_tier1_solver`)
needs every collision term diagonal in ``(species, x)``, which pitch-angle
scattering is and the linearized Fokker-Planck and improved Sugama operators
are not: they are dense in ``(species, x)`` at each Legendre index ``l``, and
diagonal in ``l`` and in the angles.  With DKES trajectories and no tangential
drifts every other term is block-tridiagonal in ``l`` and diagonal in
``(species, x)``, so the whole f-block is block-tridiagonal in ``l`` with
blocks of size ``n_l = (active species-speed pairs at l) * Ntheta * Nzeta``.

A sweep over speed with the upper speed triangle moved to the right-hand side
would be cheaper, but it is not exact: in DKX's spectral speed basis the strict
lower triangle of the self-species matrix is 1-3% of its diagonal at ``l = 0``
and the electron-ion field-particle block has a lower triangle as large as its
diagonal (2026-10-05 probe), which is why the ``coarse_triangle`` Krylov
preconditioner still takes tens to thousands of iterations.  This module
therefore factors the coupled blocks exactly, one dense LU of size ``n_l`` per
``l``, with the ``Nxi_for_x`` ramp shrinking ``n_l`` where speeds drop out.

The constraint border ``[[A, B], [C, 0]]`` (any ``constraintScheme``) is
eliminated with ``A~ = A + gamma B C``, which lifts the density and energy null
space of a Fokker-Planck ``A``::

    t = A~^-1 (r + gamma B g),  (C A~^-1 B) s = C t - g,  f = t - A~^-1 B s.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from jax.scipy.linalg import lu_factor, lu_solve

from dkx.drift_kinetic import KineticOperator
from dkx.memory_model import coupled_precond_peak_bytes as coupled_precond_peak_bytes


def coupled_available(op: KineticOperator) -> tuple[bool, str]:
    """Whether the speed-coupled structured direct route solves ``op`` exactly."""
    if op.fp is None and op.sugama is None:
        return False, "no dense collision operator (the per-(species, x) route applies)"
    if op.fp_phi1 is not None or op.include_phi1 or op.external_phi1_hat is not None:
        return False, "Phi1 couples the angles of every Legendre block"
    if op.point_at_x0:
        return False, "point_at_x0 x-grids give the x=0 rows a different form"
    try:
        _stripped(op)._check_block_extraction_supported()
    except NotImplementedError as exc:
        return False, str(exc)
    return True, ""


def _stripped(op: KineticOperator) -> KineticOperator:
    return replace(op, fp=None, sugama=None)


def _layout(op: KineticOperator) -> list[np.ndarray]:
    """Active flat ``(species, x)`` pair indices at every ``l`` that has any (static)."""
    n_s, n_x = op.n_species, op.n_x
    nxi = np.asarray(op.n_xi_for_x)
    return [
        np.array([s * n_x + x for s in range(n_s) for x in range(n_x) if nxi[x] > l], dtype=int)
        for l in range(min(op.n_xi, int(nxi.max())))
    ]


def coupled_peak_memory_bytes(op: KineticOperator) -> float:
    """Peak bytes of the speed-coupled factorization.

    The stored LU factors and off-diagonal blocks, times 2.8: the measured peak
    RSS above the JAX floor over that storage was 2.7-2.8 on three decks
    (0.22, 0.74 and 5.3 GB of storage; 2026-10-05), the dense elimination
    temporaries of the compiled program.
    """
    tz = op.n_theta * op.n_zeta
    pairs = np.array([len(a) for a in _layout(op)], dtype=float)
    stored = np.sum((pairs * tz) ** 2) + 2.0 * np.sum(pairs) * tz * tz
    return 8.0 * (2.8 * stored + 4.0 * op.f_size)


def coupled_flops(op: KineticOperator) -> float:
    """Elimination flop count: one LU and one ``n_l x n_(l+1)`` solve per ``l``."""
    tz = op.n_theta * op.n_zeta
    n = [len(a) * tz for a in _layout(op)]
    return float(sum((2.0 / 3.0) * a**3 + 2.0 * a * a * b for a, b in zip(n, n[1:] + [0])))


def _lus(f: tuple, y: jnp.ndarray, trans: int = 0) -> jnp.ndarray:
    """``S^-1 y`` for a dense LU or a per-pair batch of ``(TZ, TZ)`` LUs (the tail)."""
    if f[0].ndim == 2:
        return lu_solve(f, y.astype(f[0].dtype), trans=trans).astype(y.dtype)
    out = lu_solve(f, y.reshape(f[0].shape[0], -1, 1).astype(f[0].dtype), trans=trans)
    return out.reshape(-1).astype(y.dtype)


def _species_block(band: tuple) -> tuple:
    """``(B_s, scale)`` of a tail band, ``(B_s, scale)`` or ``(stream, mirror, ab, scale)``
    with ``B_s = a stream + b diag(mirror)``."""
    if len(band) == 2:
        return band
    st, mi, ab, sc = band
    return ab[0] * st + ab[1] * jax.vmap(jnp.diag)(mi), sc


def _bdense(band: Any) -> jnp.ndarray:
    """Per-pair ``(k, TZ, TZ)`` blocks of a band; a tail band is ``(B_s, x-scale)``."""
    if not isinstance(band, tuple):
        return band
    b, sc = _species_block(band)
    return (b[:, None] * sc[:, :, None, None].astype(b.dtype)).reshape(-1, *b.shape[1:])


def _bmul(band: Any, y: jnp.ndarray, transpose: bool = False) -> jnp.ndarray:
    """``band @ y`` per pair, ``y`` of shape ``(k, TZ)``."""
    if not isinstance(band, tuple):
        return jnp.einsum("kba,kb->ka" if transpose else "kab,kb->ka", band, y)
    sc = band[-1]
    yy = y.reshape(*sc.shape, -1)
    if len(band) == 4:  # a stream + b diag(mirror), never formed
        st, mi, ab, _ = band
        out = ab[0] * jnp.einsum("sba,sxb->sxa" if transpose else "sab,sxb->sxa", st, yy)
        out = out + ab[1] * mi[:, None, :] * yy
    else:
        out = jnp.einsum("sba,sxb->sxa" if transpose else "sab,sxb->sxa", band[0], yy)
    return (out * sc[:, :, None]).reshape(y.shape)


@partial(jax.jit, static_argnums=2)
def _solve_jit(solver: CoupledSolver, r: jnp.ndarray, transpose: bool) -> jnp.ndarray:
    # One compiled sweep per shape: an eager lax.scan over fresh closures would
    # compile (and keep an executable) on every application and every field.
    return solver.solve(r, transpose=transpose)


@jtu.register_pytree_node_class
@dataclass(frozen=True)
class CoupledSolver:
    """Block LU over ``l`` of the speed-coupled f-block, plus the border."""

    op: KineticOperator
    lu: tuple  # per l: (lu, piv) of the Schur complement S_l
    lower: tuple  # per l: (k_l, TZ, TZ) blocks coupling row l to l - 1
    upper: tuple  # per l: (k_(l+1), TZ, TZ) blocks coupling row l to l + 1
    bc: tuple  # (B, C, gamma, Z, M_lu, Zt, Mt_lu)
    mom: tuple = ()  # (Q, gamma1, Zq, K_lu, Zqt, Kt_lu): the l = 1 momentum lift
    # Scanned tail l >= len(lu): stacked (LU, piv, Lo ab, U ab, Lo scale, U scale),
    # then the float32 per-species streaming blocks and mirror diagonals.
    tail: tuple = ()
    # Rows lo <= l < hi of a run of equal pairs, stacked: ((LU, piv) of S_l, Lo_(l+1), U_l);
    # their entries in lu, lower and upper are None. ``bounds`` holds the (lo, hi).
    runs: tuple = ()
    bounds: tuple = ()

    def tree_flatten(self):
        return (self.op, self.lu, self.lower, self.upper, self.bc, self.mom, self.tail, self.runs), self.bounds

    def _run(self, l: int, shift: int) -> tuple | None:
        """``(i, run)`` when row ``l`` is entry ``i`` of a run's stacks shifted by ``shift``."""
        for (lo, hi), run in zip(self.bounds, self.runs):
            if lo + shift <= l < hi + shift:
                return l - lo - shift, run
        return None

    def _lu(self, l: int) -> tuple:
        if (hit := self._run(l, 0)) is not None:
            return tuple(a[hit[0]] for a in hit[1][0])
        n = len(self.lu)
        return self.lu[l] if l < n else (self.tail[0][l - n], self.tail[1][l - n])

    def _lo(self, l: int) -> Any:
        if (hit := self._run(l, 1)) is not None:
            return hit[1][1][hit[0]]
        n = len(self.lower)
        return self.lower[l] if l < n else (*self.tail[6:], self.tail[2][l - n], self.tail[4][l - n])

    def _up(self, l: int) -> Any:
        if (hit := self._run(l, 0)) is not None:
            return hit[1][2][hit[0]]
        n = len(self.upper)
        return self.upper[l] if l < n else (*self.tail[6:], self.tail[3][l - n], self.tail[5][l - n])

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children, bounds=aux)

    # -- f-block with the gamma B C lift --------------------------------------
    def _a_solve(self, r: jnp.ndarray, transpose: bool) -> jnp.ndarray:
        """``A~^-1 r``: the lifted elimination, with its momentum lift undone.

        Woodbury, ``(M - g Q Q^T)^-1 = M^-1 + Z (I/g - Q^T Z)^-1 Z'^T``.
        """
        y = self._lifted_solve(r, transpose)
        if not self.mom:
            return y
        q, _g, zq, k_lu, zqt, kt_lu = self.mom
        z, kk = (zqt, kt_lu) if transpose else (zq, k_lu)
        return y + z @ lu_solve(kk, q.T @ y)

    def _lifted_solve(self, r: jnp.ndarray, transpose: bool) -> jnp.ndarray:
        if not isinstance(self.lu[0], tuple):
            return self._stacked_solve(r, transpose)
        op = self.op
        n_s, n_x, n_xi, n_t, n_z = op.f_shape
        tz = n_t * n_z
        layout = _layout(op)
        if self.tail:  # the scanned tail is padded to the pairs of its first l
            k = len(self.lu)
            layout = layout[:k] + [layout[k]] * (len(layout) - k)
        g = r.reshape(n_s * n_x, n_xi, tz)
        n_l = len(layout)
        # A run's rows lo <= l < hi share their pairs, so they are gathered and swept
        # as one stack: one lax.scan per run, not one program copy per row.
        inside = {l for lo_l, hi_l in self.bounds for l in range(lo_l + 1, hi_l)}
        rows = [None if l in inside else g[layout[l], l].reshape(-1) for l in range(n_l)]
        stack = {
            (lo_l, hi_l): jnp.moveaxis(g[layout[lo_l], lo_l:hi_l], 1, 0).reshape(hi_l - lo_l, -1)
            for lo_l, hi_l in self.bounds
        }
        sel = [np.searchsorted(layout[l - 1], layout[l]) for l in range(1, n_l)]
        mul = lambda b, v, t=False: _bmul(b, v.reshape(-1, tz), t).reshape(-1)  # noqa: E731
        top = {hi_l - 1: (lo_l, hi_l, run) for (lo_l, hi_l), run in zip(self.bounds, self.runs)}
        bottom = {lo_l: (lo_l, hi_l, run) for (lo_l, hi_l), run in zip(self.bounds, self.runs)}
        swept: dict = {}  # per run, the stacked rows of the first sweep

        def lo(l: int, y: jnp.ndarray) -> jnp.ndarray:  # Lo_l y_(l-1)
            yk = y.reshape(-1, tz)[sel[l - 1]]
            return _bmul(self._lo(l), yk).reshape(-1)

        def lo_t(l: int, x: jnp.ndarray) -> jnp.ndarray:  # Lo_l^T x_l -> l - 1
            out = jnp.zeros((len(layout[l - 1]), tz), dtype=x.dtype)
            return out.at[sel[l - 1]].set(
                _bmul(self._lo(l), x.reshape(-1, tz), True)
            ).reshape(-1)

        def up(l: int, x: jnp.ndarray) -> jnp.ndarray:  # U_l x_(l+1)
            out = jnp.zeros((len(layout[l]), tz), dtype=x.dtype)
            return out.at[sel[l]].set(
                _bmul(self._up(l), x.reshape(-1, tz))
            ).reshape(-1)

        def up_t(l: int, y: jnp.ndarray) -> jnp.ndarray:  # U_l^T y_l -> l + 1
            yk = y.reshape(-1, tz)[sel[l]]
            return _bmul(self._up(l), yk, True).reshape(-1)

        # A = U~ L~: U~ unit upper with U_l S_(l+1)^-1 above the diagonal, L~
        # lower with S_l on it and Lo_l below; elimination runs from l = Nxi - 1
        # down, so the singular l = 0 collision block is reached last.  A
        # scanned tail (l > k) is swept by lax.scan over its stacked factors.
        k = len(self.lu) if self.tail else n_l - 1
        sol: list = [None] * (k + 1)
        if self.tail:
            lu_s, piv_s, lo_b, up_b, lo_s, up_s, st, mi = self.tail
            rows_t = jnp.stack(rows[k:])  # (L_t, P*TZ)
            at = lambda i: (lu_s[i], piv_s[i])  # noqa: E731
            band = lambda ab, sc, i: (st, mi, ab[i], sc[i])  # noqa: E731
            pr = lambda v: v.reshape(-1, tz)  # noqa: E731
        if not transpose:
            y = rows[: k + 1]
            if self.tail:  # y_i = r_i - U_i S_(i+1)^-1 y_(i+1), from the top down

                def back(yn, i):
                    yi = rows_t[i] - _bmul(band(up_b, up_s, i), pr(_lus(at(i + 1), yn))).reshape(-1)
                    return yi, yi

                ys = jax.lax.scan(back, rows_t[-1], jnp.arange(len(rows_t) - 1), reverse=True)[1]
                ys_all = jnp.concatenate([ys, rows_t[-1:]])
                y[k] = ys_all[0]
            l = k - 1
            while l >= 0:
                if l in top:  # y_l = r_l - U_l S_(l+1)^-1 y_(l+1), rows hi - 1 down to lo
                    lo_l, hi_l, ((lu_r, piv_r), _lo_r, up_r) = top[l]

                    def back_run(t, xs):
                        yl = xs[0] - mul(xs[1], t)
                        return _lus(xs[2:], yl), yl

                    xs = (stack[(lo_l, hi_l)], up_r, lu_r, piv_r)
                    swept[lo_l] = jax.lax.scan(back_run, _lus(self._lu(hi_l), y[hi_l]), xs, reverse=True)[1]
                    y[lo_l], l = swept[lo_l][0], lo_l - 1
                    continue
                y[l] = rows[l] - up(l, _lus(self._lu(l + 1), y[l + 1]))
                l -= 1
            sol[0] = _lus(self._lu(0), y[0])
            l = 1
            while l <= k:
                if l - 1 in bottom and l < bottom[l - 1][1]:  # rows lo + 1 to hi - 1
                    lo_l, hi_l, ((lu_r, piv_r), lo_r, _up_r) = bottom[l - 1]

                    def fwd_run(sp, xs):
                        si = _lus(xs[2:], xs[0] - mul(xs[1], sp))
                        return si, si

                    xs = (swept[lo_l][1:], lo_r[:-1], lu_r[1:], piv_r[1:])
                    swept[lo_l] = jax.lax.scan(fwd_run, sol[lo_l], xs)[1]
                    sol[hi_l - 1], l = swept[lo_l][-1], hi_l
                    continue
                sol[l] = _lus(self._lu(l), y[l] - lo(l, sol[l - 1]))
                l += 1
            if self.tail:

                def fwd(sp, i):
                    si = _lus(at(i), ys_all[i] - _bmul(band(lo_b, lo_s, i), pr(sp)).reshape(-1))
                    return si, si

                sol_t = jax.lax.scan(fwd, sol[k], jnp.arange(1, len(rows_t)))[1]
        else:
            if self.tail:  # w_i = S_i^-T (r_i - Lo_(i+1)^T w_(i+1))

                def back_t(wn, i):
                    v = rows_t[i] - _bmul(band(lo_b, lo_s, i + 1), pr(wn), True).reshape(-1)
                    wi = _lus(at(i), v, trans=1)
                    return wi, wi

                w_top = _lus(at(len(rows_t) - 1), rows_t[-1], trans=1)
                ws = jax.lax.scan(back_t, w_top, jnp.arange(len(rows_t) - 1), reverse=True)[1]
                ws_all = jnp.concatenate([ws, w_top[None]])
            w = rows[: k + 1]
            w[k] = ws_all[0] if self.tail else _lus(self._lu(k), rows[k], trans=1)
            l = k - 1
            while l >= 0:
                if l in top:  # w_l = S_l^-T (r_l - Lo_(l+1)^T w_(l+1)), rows hi - 1 down to lo
                    lo_l, hi_l, ((lu_r, piv_r), lo_r, _up_r) = top[l]

                    def back_run_t(wn, xs):
                        wl = _lus(xs[2:], xs[0] - mul(xs[1], wn, True), 1)
                        return wl, wl

                    xs = (stack[(lo_l, hi_l)], lo_r, lu_r, piv_r)
                    swept[lo_l] = jax.lax.scan(back_run_t, w[hi_l], xs, reverse=True)[1]
                    w[lo_l], l = swept[lo_l][0], lo_l - 1
                    continue
                w[l] = _lus(self._lu(l), rows[l] - lo_t(l + 1, w[l + 1]), trans=1)
                l -= 1
            sol[0] = w[0]
            l = 0
            while l < k:
                if l in bottom and l + 1 < bottom[l][1]:  # rows lo + 1 to hi - 1
                    lo_l, hi_l, ((lu_r, piv_r), _lo_r, up_r) = bottom[l]

                    def fwd_run_t(sp, xs):
                        si = xs[0] - _lus(xs[2:], mul(xs[1], sp, True), 1)
                        return si, si

                    xs = (swept[lo_l][1:], up_r[:-1], lu_r[1:], piv_r[1:])
                    swept[lo_l] = jax.lax.scan(fwd_run_t, sol[lo_l], xs)[1]
                    sol[hi_l - 1], l = swept[lo_l][-1], hi_l - 1
                    continue
                sol[l + 1] = w[l + 1] - _lus(self._lu(l + 1), up_t(l, sol[l]), trans=1)
                l += 1
            if self.tail:

                def fwd_t(sp, i):
                    v = _bmul(band(up_b, up_s, i - 1), pr(sp), True).reshape(-1)
                    si = ws_all[i] - _lus(at(i), v, trans=1)
                    return si, si

                sol_t = jax.lax.scan(fwd_t, sol[k], jnp.arange(1, len(rows_t)))[1]
        # The truncated (x, l >= Nxi_for_x) DOFs carry identity rows: this is the
        # inverse of the pinned operator of dkx.solve._pinned_matvecs.
        out = g
        for l in range(k + 1):
            if l not in inside:
                out = out.at[layout[l], l].set(sol[l].reshape(-1, tz))
        for lo_l, hi_l in self.bounds:  # the swept rows lo + 1 to hi - 1 of each run
            if hi_l - lo_l > 1:
                blocks = jnp.moveaxis(swept[lo_l].reshape(hi_l - lo_l - 1, -1, tz), 0, 1)
                out = out.at[layout[lo_l][:, None], np.arange(lo_l + 1, hi_l)[None, :]].set(blocks)
        if self.tail and len(rows_t) > 1:
            blocks = jnp.moveaxis(sol_t.reshape(len(rows_t) - 1, -1, tz), 0, 1)
            out = out.at[layout[k][:, None], np.arange(k + 1, n_l)[None, :]].set(blocks)
        return out.reshape(-1)

    def _stacked_solve(self, r: jnp.ndarray, transpose: bool) -> jnp.ndarray:
        """:meth:`_lifted_solve` of a uniform dense chain: its sweeps as scans over stacked factors,
        so the program does not grow with ``Nxi``. ``lower[i - 1]`` is ``Lo_i`` and ``upper[i]`` is ``U_i``."""
        n_s, n_x, n_xi, n_t, n_z = self.op.f_shape
        tz = n_t * n_z
        act, (lu, piv), n_l = _layout(self.op)[0], self.lu, self.lu[0].shape[0]
        g = r.reshape(n_s * n_x, n_xi, tz)
        rows = jnp.moveaxis(g[act, :n_l], 1, 0).reshape(n_l, -1)
        inv = lambda i, v, trans=0: _lus((lu[i], piv[i]), v, trans)  # noqa: E731
        mul = lambda b, v, t=False: _bmul(b, v.reshape(-1, tz), t).reshape(-1)  # noqa: E731
        scan = lambda f, init, lo, hi, rev=False: jax.lax.scan(f, init, jnp.arange(lo, hi), reverse=rev)[1]  # noqa: E731
        if not transpose:

            def back(yn, i):  # y_i = r_i - U_i S_(i+1)^-1 y_(i+1)
                yi = rows[i] - mul(self.upper[i], inv(i + 1, yn))
                return yi, yi

            y = jnp.concatenate([scan(back, rows[-1], 0, n_l - 1, True), rows[-1:]])

            def fwd(sp, i):  # S_i^-1 (y_i - Lo_i sol_(i-1))
                si = inv(i, y[i] - mul(self.lower[i - 1], sp))
                return si, si

            s0 = inv(0, y[0])
        else:

            def back_t(wn, i):  # w_i = S_i^-T (r_i - Lo_(i+1)^T w_(i+1))
                wi = inv(i, rows[i] - mul(self.lower[i], wn, True), 1)
                return wi, wi

            w_top = inv(n_l - 1, rows[-1], 1)
            w = jnp.concatenate([scan(back_t, w_top, 0, n_l - 1, True), w_top[None]])

            def fwd(sp, i):  # w_i - S_i^-T U_(i-1)^T sol_(i-1)
                si = w[i] - inv(i, mul(self.upper[i - 1], sp, True), 1)
                return si, si

            s0 = w[0]
        sol = jnp.concatenate([s0[None], scan(fwd, s0, 1, n_l)])
        return g.at[act, :n_l].set(jnp.moveaxis(sol.reshape(n_l, -1, tz), 0, 1)).reshape(-1)

    def _solve1(self, r: jnp.ndarray, transpose: bool) -> jnp.ndarray:
        b, c, gamma, z, m_lu, zt, mt_lu = self.bc
        f_size = self.op.f_size
        if b.shape[1] == 0:
            return self._a_solve(r, transpose)
        rf, g = r[:f_size], r[f_size:]
        lift, test, zz, mm = (c.T, b.T, zt, mt_lu) if transpose else (b, c, z, m_lu)
        t = self._a_solve(rf + gamma * (lift @ g), transpose)
        s = lu_solve(mm, test @ t - g)
        return jnp.concatenate([t - zz @ s, s])

    def solve(self, r: jnp.ndarray, transpose: bool = False) -> jnp.ndarray:
        if r.ndim == 1:
            return self._solve1(r, transpose)
        return jax.vmap(lambda v: self._solve1(v, transpose), in_axes=1, out_axes=1)(r)


def _border(op: KineticOperator) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Dense ``B`` (f_size, E) and ``C`` (E, f_size) of the constraint border."""
    n_e = op.extra_size
    zero_f = jnp.zeros(op.f_shape, dtype=jnp.float64)

    def inject(extra):
        return op._source_and_constraint_rows(zero_f, zero_f, extra)[0].reshape(-1)

    def rows(f):
        return op._source_and_constraint_rows(zero_f, f.reshape(op.f_shape), jnp.zeros(n_e))[1]

    eye = jnp.eye(n_e, dtype=jnp.float64)
    b = jax.vmap(inject, out_axes=1)(eye) if n_e else jnp.zeros((op.f_size, 0))
    c = jax.jacrev(rows)(jnp.zeros(op.f_size)) if n_e else jnp.zeros((0, op.f_size))
    return b, c


def _schur_update(d, lu_next, lo, up, sel) -> jnp.ndarray:
    """``D_l - U_l S_(l+1)^-1 Lo_(l+1)``, one column pair at a time.

    ``Lo`` and ``U`` are pair-diagonal, so column pair ``sel[j]`` needs only
    ``S^-1`` applied to ``Lo_j`` placed at row block ``j``: the dense ``Lo`` and
    ``W`` (each a full ``n_l x n_l`` matrix) are never formed.
    """
    k_n, tz = lo.shape[0], lo.shape[1]
    sel = jnp.asarray(sel)

    def body(j, d):
        rhs = jnp.zeros((k_n, tz, tz), lo.dtype).at[j].set(lo[j]).reshape(k_n * tz, tz)
        w = lu_solve(lu_next, rhs.astype(lu_next[0].dtype)).astype(d.dtype).reshape(k_n, tz, tz)
        return d.at[sel, :, sel[j], :].add(-jnp.einsum("kab,kbc->kac", up, w))

    return jax.lax.fori_loop(0, k_n, body, d)


def _tail_lu(d: jnp.ndarray) -> tuple:
    """Per-pair tail LUs, stored in float32: they only precondition (SOLVAX #133)."""
    return lu_factor(d.astype(jnp.float32))


def _factor(op: KineticOperator, keep: int | None = None, drifts: Any = None) -> CoupledSolver:
    n_s, n_x, n_xi, n_t, n_z = op.f_shape
    tz = n_t * n_z
    layout = _layout(op)
    stripped = _stripped(op)

    def blk(l: int, part: str) -> jnp.ndarray:  # one Legendre row, so its bands die early
        return getattr(stripped.legendre_blocks(l), part).reshape(n_s * n_x, tz, tz)

    coll = op.fp if op.fp is not None else op.sugama
    cmat = jnp.transpose(coll.mat, (2, 0, 3, 1, 4)).reshape(n_xi, n_s * n_x, n_s * n_x)
    b, c = _border(op)
    b0 = b.reshape(n_s * n_x, n_xi, tz, -1)[:, 0].reshape(n_s * n_x * tz, -1)
    c0 = c.reshape(-1, n_s * n_x, n_xi, tz)[:, :, 0].reshape(-1, n_s * n_x * tz)
    eye_tz = jnp.eye(tz, dtype=jnp.float64)

    keep = len(layout) if keep is None else max(2, min(int(keep), len(layout)))

    def dense_lu(d: jnp.ndarray) -> tuple:
        return lu_factor(d)

    def pair_diag(l: int, act: np.ndarray) -> jnp.ndarray:
        """Per-pair angular diagonal blocks, plus the L-diagonal magnetic drifts
        at ``l <= 2`` that the coarse route and Fortran's preconditioner keep."""
        return blk(l, "diag")[act] + drift_diag(l, act)

    def drift_diag(l: Any, act: np.ndarray) -> Any:
        if drifts is None or (isinstance(l, int) and l > 2):
            return 0.0
        dc = KineticOperator.magnetic_drift_diagonal_coefficients(l)
        m = sum(dc[f"c{i}"] * (drifts[f"mt{i}"] + drifts[f"mz{i}"]) for i in (1, 2, 3))
        m = m + dc["xi"] * jax.vmap(jnp.diag)(drifts["xi"])  # (S, TZ, TZ)
        x2 = jnp.tile(op.x * op.x, n_s)[act]
        return jnp.where(l <= 2, 1.0, 0.0) * x2[:, None, None] * m[act // n_x]

    def diag_block(l: Any, act: np.ndarray | None = None) -> jnp.ndarray:
        act = layout[l if isinstance(l, int) else 0] if act is None else act
        k = len(act)
        if isinstance(l, int) and l >= keep:  # tail: the (species, x)-diagonal collision part only, per pair
            cd = jnp.diagonal(cmat[l][np.ix_(act, act)])
            return pair_diag(l, act) + cd[:, None, None] * eye_tz
        d = jnp.einsum("kab,kj->kajb", pair_diag(l, act), jnp.eye(k))
        d = d + cmat[l][np.ix_(act, act)][:, None, :, None] * eye_tz[None, :, None, :]
        return d.reshape(k * tz, k * tz)

    d0 = diag_block(0)
    if b.shape[1]:
        bc0 = b0 @ c0
        gamma = jnp.mean(jnp.abs(jnp.diagonal(d0))) / jnp.max(jnp.abs(bc0))
        d0 = d0 + gamma * bc0
    else:
        gamma = jnp.asarray(1.0)
    # Momentum conservation leaves the l = 1 collision block singular at every
    # angle; the Schur complement from l >= 2 lifts all of that but a parallel
    # flow per species, which g Q Q^T lifts and _a_solve restores (Woodbury).
    q = None
    if len(layout) > 1:
        ang = (op._fs_average_factor() * op.b_hat).reshape(-1)
        prof = op.x**3 * op.x_weights
        q_all = jnp.einsum("st,x,a->sxat", jnp.eye(n_s), prof, ang).reshape(n_s * n_x, tz, n_s)
        q = q_all[layout[1]].reshape(-1, n_s)  # the speeds that carry l = 1
        qq = q @ q.T
        gamma1 = jnp.mean(jnp.abs(jnp.diagonal(diag_block(1)))) / jnp.max(jnp.abs(qq))
    # Tail bands are stored in float32 with the tail LUs (preconditioner only),
    # as one (TZ, TZ) block per species times the speed scale x of each pair
    # (how legendre_blocks builds streaming and mirror), so Nx times smaller.
    def band(l: int, part: str, rows: np.ndarray, tail: bool) -> Any:
        if not tail:
            return blk(l, part)[rows]
        xs = (rows % n_x).reshape(n_s, -1)  # active speeds, the same for every species
        full = blk(l, part).reshape(n_s, n_x, tz, tz)
        return (full[:, xs[0, 0]] / op.x[xs[0, 0]]).astype(jnp.float32), op.x[xs]

    n_l = len(layout)
    # A tail with the same pairs at every l is eliminated in one lax.scan, so its
    # per-l temporaries are freed (the unrolled chain kept tens of GB alive).
    # A ramped tail (Nxi_for_x) is padded to the pairs of l = keep: truncated
    # DOFs get identity blocks, the inverse of the pinned operator there.
    scanned = keep < n_l and all(np.isin(layout[l], layout[keep]).all() for l in range(keep, n_l))
    # An exact chain with one layout at every l is eliminated in one scan too.
    dense = not scanned and n_l > 1 and len(layout[-1]) == len(layout[0])
    n_chain = keep if scanned else 1 if dense else n_l
    # Rows 2 <= l < n_chain - 1 of an exact chain whose pairs equal those of row
    # l + 1 are eliminated by one lax.scan per run of such rows, so the program
    # grows with the number of distinct Nxi_for_x, not with Nxi.
    runs: list[tuple[int, int]] = []
    if not dense:
        for l in range(min(n_chain, keep) - 2, 1, -1):
            if not np.array_equal(layout[l], layout[l + 1]):
                continue
            if runs and runs[-1][0] == l + 1:
                runs[-1] = (l, runs[-1][1])
            else:
                runs.append((l, l + 1))
    in_run = {l for lo_l, hi_l in runs for l in range(lo_l, hi_l)}
    lowers = [jnp.zeros((0, tz, tz))] + [
        None if l - 1 in in_run else band(l, "lower", layout[l], l >= keep) for l in range(1, n_chain)
    ]
    uppers = [None if l in in_run else band(l, "upper", layout[l + 1], l + 1 >= keep) for l in range(n_chain - 1)]
    uppers.append(jnp.zeros((0, tz, tz)) if not scanned else band(keep - 1, "upper", layout[keep], True))
    lus: list = [None] * n_l
    tail: tuple = ()
    if scanned:
        act = layout[keep]
        x0 = (act % n_x).reshape(n_s, -1)
        cd_all = jnp.diagonal(cmat[:, act][:, :, act], axis1=1, axis2=2)  # (L, P)

        mask = op._mask()

        def fac(l: Any, step: int) -> tuple:
            """``(a, b)`` of ``a stream + b mirror`` and the per-pair scale ``x`` times masks."""
            inside = jnp.where((l + step >= 0) & (l + step < n_xi), 1.0, 0.0)
            col = mask[x0, jnp.clip(l + step, 0, n_xi - 1)] * inside
            if step < 0:
                a = op.xi_coupling_lower[l]
                ab = jnp.stack([a, -a * (l - 1.0)])
            else:
                a = op.xi_coupling_upper[l] * inside
                ab = jnp.stack([a, a * (l + 2.0)])
            return ab, op.x[x0] * mask[x0, l] * col

        def body(carry, l):
            lu1, piv1, lo1 = carry
            bl = stripped.legendre_blocks(l)
            up, lo = (getattr(bl, k).reshape(-1, tz, tz) for k in ("upper", "lower"))
            w = jax.vmap(lambda f0, f1, r: lu_solve((f0, f1), r))(lu1, piv1, lo1)
            m = op._mask()[act % n_x, l][:, None, None]  # 0 on truncated (x, l)
            d = bl.diag.reshape(-1, tz, tz)[act] + (m * cd_all[l][:, None, None] + 1.0 - m) * eye_tz
            d = d + m * drift_diag(l, act) - jnp.einsum("kab,kbc->kac", up[act], w.astype(jnp.float64))
            lu, piv = _tail_lu(d)
            (lo_b, lo_s), (up_b, up_s) = fac(l, -1), fac(l, 1)
            return (lu, piv, lo[act].astype(jnp.float32)), (lu, piv, lo_b, up_b, lo_s, up_s)

        k_p = len(act)
        init = (
            jnp.broadcast_to(jnp.eye(tz, dtype=jnp.float32), (k_p, tz, tz)),
            jnp.broadcast_to(jnp.arange(tz, dtype=jnp.int32), (k_p, tz)),
            jnp.zeros((k_p, tz, tz), jnp.float32),
        )
        (lu_k, piv_k, lo_k), stacked = jax.lax.scan(body, init, jnp.arange(keep, n_l), reverse=True)
        lus[keep] = (lu_k, piv_k)
        lowers.append(lo_k)
        st, mi = stripped.streaming_mirror_blocks()
        tail = stacked + (st.astype(jnp.float32), mi.astype(jnp.float32))
    else:
        last = d0 if n_l == 1 else diag_block(n_l - 1)
        lus[-1] = _tail_lu(last) if last.ndim == 3 else lu_factor(last)
    run_at = {hi_l - 1: (lo_l, hi_l) for lo_l, hi_l in runs}  # keyed by the run's top row
    run_store: dict = {}
    for l in range(n_chain - 2 if not scanned else keep - 1, -1, -1):
        if l in in_run:
            if l in run_at:
                lo_l, hi_l = run_at[l]
                act = layout[l]
                k_l = len(act)

                def row(lu_next, ell, act=act, k_l=k_l):
                    lo, up = blk(ell + 1, "lower")[act], blk(ell, "upper")[act]
                    d = diag_block(ell, act).reshape(k_l, tz, k_l, tz)
                    lu = dense_lu(_schur_update(d, lu_next, lo, up, np.arange(k_l)).reshape(k_l * tz, -1))
                    return lu, (lu, lo, up)

                (lu_r, piv_r), lo_r, up_r = jax.lax.scan(
                    row, lus[hi_l], jnp.arange(lo_l, hi_l), reverse=True
                )[1]
                run_store[(lo_l, hi_l)] = ((lu_r, piv_r), lo_r, up_r)
                lus[lo_l] = (lu_r[0], piv_r[0])  # the row below the run eliminates against it
            continue
        sel = np.searchsorted(layout[l], layout[l + 1])
        k_l = len(layout[l])
        if l + 1 >= keep:  # S_(l+1) per pair: so is U_l S_(l+1)^-1 Lo_(l+1)
            w = jax.vmap(lambda f0, f1, b: lu_solve((f0, f1), b.astype(f0.dtype)))(
                *lus[l + 1], _bdense(lowers[l + 1])
            ).astype(jnp.float64)
            uw = jnp.einsum("kab,kbc->kac", _bdense(uppers[l]), w)
            d = diag_block(l)
            if l >= keep:
                lus[l] = _tail_lu(d.at[sel].add(-uw))
                continue
            d = d0 if l == 0 else d
            if l == 1 and q is not None:
                d = d + gamma1 * qq
            d = d.reshape(k_l, tz, k_l, tz).at[sel, :, sel, :].add(-uw)
            lus[l] = dense_lu(d.reshape(k_l * tz, k_l * tz))
            continue
        d = d0 if l == 0 else diag_block(l)
        if l == 1 and q is not None:
            d = d + gamma1 * qq
        d = _schur_update(d.reshape(k_l, tz, k_l, tz), lus[l + 1], lowers[l + 1], uppers[l], sel)
        lus[l] = dense_lu(d.reshape(k_l * tz, k_l * tz))
    if dense:
        k_p = len(layout[0])
        sel = np.arange(k_p)

        def step(lu, l):  # S_l from S_(l+1); the bands of rows l and l + 1 are built here
            lo, up = blk(l + 1, "lower"), blk(l, "upper")
            d = diag_block(l)
            if b.shape[1]:
                d = d + jnp.where(l == 0, gamma, 0.0) * bc0
            if q is not None:
                d = d + jnp.where(l == 1, gamma1, 0.0) * qq
            lu = dense_lu(_schur_update(d.reshape(k_p, tz, k_p, tz), lu, lo, up, sel).reshape(k_p * tz, -1))
            return lu, (lu, lo, up)

        last = dense_lu(last)
        ((lu_s, piv_s), lowers, uppers) = jax.lax.scan(step, last, jnp.arange(n_l - 1), reverse=True)[1]
        lus = (jnp.concatenate([lu_s, last[0][None]]), jnp.concatenate([piv_s, last[1][None]]))
    else:
        for lo_l, hi_l in runs:  # stored stacked, so the sweeps scan them too
            lus[lo_l:hi_l] = [None] * (hi_l - lo_l)
            lowers[lo_l + 1 : hi_l + 1] = [None] * (hi_l - lo_l)
            uppers[lo_l:hi_l] = [None] * (hi_l - lo_l)
        lus, lowers, uppers = tuple(lus[:n_chain]), tuple(lowers[:n_chain]), tuple(uppers)
    bounds = tuple(sorted(run_store))
    solver = CoupledSolver(
        op, lus, lowers, uppers, (b, c, gamma) + (None,) * 4, tail=tail,
        runs=tuple(run_store[r] for r in bounds), bounds=bounds,
    )
    if q is not None:
        qf = jnp.zeros((n_s * n_x, n_xi, tz, n_s)).at[layout[1], 1].set(q.reshape(-1, tz, n_s))
        qf = qf.reshape(-1, n_s)
        zq, zqt = (
            jax.vmap(lambda v, t=t: solver._lifted_solve(v, t), in_axes=1, out_axes=1)(qf)
            for t in (False, True)
        )
        eye = jnp.eye(n_s) / gamma1
        mom = (qf, gamma1, zq, lu_factor(eye - qf.T @ zq), zqt, lu_factor(eye - qf.T @ zqt))
        solver = replace(solver, mom=mom)
    if not b.shape[1]:
        return replace(solver, bc=(b, c, gamma, b, None, b, None))
    z = jax.vmap(lambda v: solver._a_solve(v, False), in_axes=1, out_axes=1)(b)
    zt = jax.vmap(lambda v: solver._a_solve(v, True), in_axes=1, out_axes=1)(c.T)
    bc = (b, c, gamma, z, lu_factor(c @ z), zt, lu_factor(b.T @ zt))
    return replace(solver, bc=bc)


_factor_compiled = jax.jit(_factor, static_argnames=("keep",))


def _drift_parts(op: KineticOperator) -> Any:
    return op.magnetic_drift_diagonal_parts() if op.with_magnetic_drifts else None


def build_coupled_solver(
    op: KineticOperator, keep: int | None = None, drifts: Any = None
) -> CoupledSolver:
    """Factor the speed-coupled structured direct solver for ``op``.

    ``keep``: factor Legendre blocks ``l < keep`` exactly and the tail with the
    ``(species, x)``-diagonal of the collision operator only, per pair (a Krylov
    preconditioner, see :func:`coupled_preconditioner`); ``None`` is exact.
    """
    ok, reason = coupled_available(op)
    if not ok:
        raise NotImplementedError(f"speed-coupled structured direct route unavailable: {reason}")
    return _factor_compiled(op, keep=keep, drifts=drifts)


def coupled_preconditioner(op: KineticOperator, keep: int) -> tuple:
    """``(precond, precond_t)`` from the truncated coupled factorization.

    The bootstrap- and flux-carrying low ``l`` keep the full speed coupling; the
    tail keeps its PAS-like ``(species, x)`` diagonal. ``E_r`` xiDot/xDot terms
    and tangential magnetic drifts (``l +- 2``) are dropped from the factored
    operator, so those decks precondition with their DKES part.
    """
    base = replace(op, with_er_xidot=False, with_er_xdot=False, with_magnetic_drifts=False)
    solver = build_coupled_solver(base, keep, _drift_parts(op))
    return (lambda r: _solve_jit(solver, r, False)), (lambda r: _solve_jit(solver, r, True))


# Default memory budget above which ``solve(method="auto")`` prefers the
# memory-lean truncated structured direct kernel over the full-band
# factorization.  Chosen to match the validated HSX head-to-head benchmark
# (tools/benchmarks/tier1_hsx_head_to_head.py).  Overridable per call via the
# ``tier1_memory_budget_gb`` argument or the environment variable below.
_TIER1_BUDGET_GB_DEFAULT = 8.0
_TIER1_BUDGET_ENV = "DKX_TIER1_MEMORY_BUDGET_GB"

# ``None``: the truncated kernel keeps as many Legendre blocks as the written
# outputs need (:func:`_keep_lowest`).
_TIER1_KEEP_LOWEST_DEFAULT = None


def _keep_lowest(op: KineticOperator, keep: int | None) -> int:
    """Legendre blocks the truncated structured direct kernel keeps, at most ``Nxi``.

    The RHSMode 1/2/3 drives (radial gradients on L=0,2; inductive E_parallel on
    L=1) live on L <= 2, and so does every written output moment except the
    RHSMode 1 vm momentum flux, which contracts L=1 and L=3
    (``moments.rhsmode1_moments``).  The default keeps four blocks for RHSMode 1
    and three otherwise.
    """
    if keep is None:
        keep = 4 if int(op.rhs_mode) == 1 else 3
    return min(int(keep), int(op.n_xi))


def _is_traced(*arrays: Any) -> bool:
    return any(isinstance(a, jax.core.Tracer) for a in arrays)


#: Relative tolerance of the stellarator-symmetry tests below.
_PARITY_RTOL = 1e-12


def _reflection_pairs(n_theta: int, n_zeta: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flat angular indices under ``(theta, zeta) -> (-theta, -zeta)``: the fixed
    points and the swapped pairs ``(a, b)`` with ``a < b``."""
    image = ((-np.arange(n_theta)) % n_theta)[:, None] * n_zeta + (-np.arange(n_zeta)) % n_zeta
    image, i = image.ravel(), np.arange(n_theta * n_zeta)
    return i[image == i], i[image > i], image[image > i]


def _parity_reducible(op: KineticOperator) -> bool:
    """Whether ``op`` commutes with ``S``: the angular reflection times the pitch
    reflection ``xi -> -xi``, which maps Legendre mode ``l`` to ``(-1)^l`` times
    itself.

    Holds for a stellarator-symmetric field with centred or spectral angular
    derivatives and no ExB, Er, magnetic-drift or Phi1 terms. Decided from the
    operator's own arrays, so it needs concrete values (``False`` under a trace).
    """
    if (op.with_er_xidot or op.with_er_xdot or op.with_magnetic_drifts or op.include_phi1
            or op.phi1_hat_base is not None or op.external_phi1_hat is not None
            or op.phi1_lin_state is not None or _is_traced(*jtu.tree_leaves(op))):
        return False
    if op.with_exb and float(op.dphi_hat_dpsi_hat_kinetic) != 0.0:
        return False
    rt, rz = (-np.arange(op.n_theta)) % op.n_theta, (-np.arange(op.n_zeta)) % op.n_zeta

    def has_parity(a: Any, reflected: Any, sign: float) -> bool:
        a = np.asarray(a)
        return bool(np.max(np.abs(reflected(a) - sign * a), initial=0.0)
                    <= _PARITY_RTOL * np.max(np.abs(a), initial=0.0))

    on_grid = lambda a: a[rt][:, rz]  # noqa: E731
    return (all(has_parity(a, on_grid, 1.0) for a in (
                op.b_hat, op.d_hat, op.b_hat_sup_theta, op.b_hat_sup_zeta))
            and all(has_parity(a, on_grid, -1.0) for a in (op.db_hat_dtheta, op.db_hat_dzeta))
            and has_parity(op.theta_weights, lambda a: a[rt], 1.0)
            and has_parity(op.zeta_weights, lambda a: a[rz], 1.0)
            and has_parity(op.ddtheta, lambda a: a[rt][:, rt], -1.0)
            and has_parity(op.ddzeta, lambda a: a[rz][:, rz], -1.0))




# =============================================================================
# Structured direct (block Thomas over Legendre modes)
# =============================================================================


def tier1_available(op: KineticOperator) -> tuple[bool, str]:
    """Check whether the structured direct family applies to ``op``.

    The decision is driven by the operator's own block extraction: if
    :meth:`KineticOperator.legendre_blocks` refuses (Er L±2 terms,
    Fokker-Planck collisions), the structured direct route is off.  On top of
    that the bordered constraint machinery must be diagonal over (species, x)
    (``constraintScheme`` 0 or 2 without ``point_at_x0``).  Non-uniform
    ``Nxi_for_x`` (the production speed-dependent Legendre ramp) is accepted:
    every (species, x) subsystem is closed, so the truncated structured direct
    kernel solves it with its own ``n_blocks = Nxi_for_x[ix]``, as in the
    packed Fortran system. The full-band factorization
    (:func:`build_tier1_solver`) requires uniform ``Nxi_for_x`` across speeds, so
    ramped decks always route through the truncated kernel.
    """
    try:
        op._check_block_extraction_supported()
    except NotImplementedError as exc:
        return False, str(exc)
    if op.constraint_scheme not in (0, 2):
        return False, (
            f"constraintScheme={op.constraint_scheme} borders couple speed nodes; "
            "only 0 and 2 keep the (species, x) block split exact"
        )
    if op.constraint_scheme == 2 and op.point_at_x0:
        return False, "point_at_x0 x-grids give the x=0 constraint row a different form"
    return True, ""


# Elimination work per right-hand side above which the speed-coupled route
# yields to recycled Krylov. Measured on eight cores of the benchmark host
# (2026-10-05): the direct route wins at 0.1-60 GFlop (quick 2-species FP
# 0.18 s against 0.50 s, transportMatrix_geometryScheme2 2.8 s against 33 s at
# 1,181 GCROT iterations) and at 279 GFlop over two right-hand sides
# (geometryScheme11 9.9 s against 48 s), and loses at 560 GFlop with one
# (geometryScheme4_2species_noEr 19.8 s against 7.1 s at 26 iterations).
_COUPLED_GFLOP_PER_RHS = 150.0


def _coupled_route_fits(op: KineticOperator, budget_gb: float | None, n_rhs: int | None = None) -> bool:
    """Whether ``method="auto"`` takes the speed-coupled structured direct route."""
    if not coupled_available(op)[0]:
        return False
    if n_rhs is None:
        n_rhs = {2: 3, 3: 2}.get(int(op.rhs_mode), 1)
    budget_bytes, _ = _tier1_budget_bytes(budget_gb)
    return (
        coupled_peak_memory_bytes(op) <= budget_bytes
        and coupled_flops(op) <= _COUPLED_GFLOP_PER_RHS * 1e9 * max(1, n_rhs)
    )


def _uniform_nxi_for_x(op: KineticOperator) -> bool:
    """Whether every speed node retains the full Legendre resolution."""
    return int(np.min(np.asarray(op.n_xi_for_x))) >= op.n_xi


# =============================================================================
# Structured direct memory model and the full-vs-truncated route decision
# =============================================================================


def tier1_full_band_bytes(op: KineticOperator) -> float:
    """Bytes of the structured direct Legendre bands (``lower``/``diag``/``upper``).

    :func:`build_tier1_solver` materializes the three block-tridiagonal bands
    of :meth:`KineticOperator.to_block_tridiagonal`, each of shape
    ``(n_xi, n_species, n_x, m, m)`` with block dimension ``m = n_theta *
    n_zeta`` (the dense theta*zeta angular block per Legendre mode, per
    (species, x) subsystem), in float64::

        bytes = 3 * sum_x(Nxi_for_x) * n_species * (n_theta * n_zeta)**2 * 8

    The leading ``3`` counts ``lower``, ``diag`` and ``upper``; a subsystem at
    speed node ``ix`` carries only its own ``Nxi_for_x[ix]`` Legendre blocks
    (``sum_x(Nxi_for_x) = n_xi * n_x`` for uniform ``Nxi_for_x``).  This is
    the ~39 GB figure for the 744k-unknown uniform HSX case (n_theta=25,
    n_zeta=51, n_xi=100, n_x=5, n_species=2).
    """
    m = float(op.n_theta * op.n_zeta)
    n_blocks_total = float(np.sum(np.asarray(op.n_xi_for_x)))
    return 3.0 * n_blocks_total * float(op.n_species) * m * m * 8.0


def tier1_peak_memory_bytes(op: KineticOperator) -> float:
    """Peak-memory estimate of the full structured direct factorization.

    Adds the block-Thomas LU factors and elimination temporaries on top of the
    three input bands (:func:`tier1_full_band_bytes`).  The
    ``BlockTridiagFactors`` store the per-block LU factors plus the two
    off-diagonal bands (~2x the band storage), and the vmapped sweep holds a
    few block temporaries live, so the peak is estimated at ``2.5x`` the band
    storage - the multiplier used by the validated HSX benchmark.
    """
    return 2.5 * tier1_full_band_bytes(op)


def tier1_truncated_peak_memory_bytes(
    op: KineticOperator,
    keep_lowest: int | None = _TIER1_KEEP_LOWEST_DEFAULT,
    subsystem_batch: int | str = "auto",
    sectors: tuple[int, ...] = (),
) -> float:
    """Working-set estimate of :func:`_solve_tier1_truncated` (structured direct).

    The truncated route never materializes the full Legendre bands, so the
    ~``tier1_peak_memory_bytes`` full-band peak wildly overestimates it (46x on
    the 1.27M-DOF production deck).  Its live buffers, with block dimension
    ``m = n_theta * n_zeta``, subsystem batch ``B = n_species * n_x``, and
    concurrent elimination width ``w = subsystem_batch`` (float64, 8 bytes
    each):

    * the compact coefficient set (:func:`_truncated_coefficients`): the two
      angular derivative matrices, the ExB matrix, the kron assembly
      temporaries, and the per-species streaming matrices
      (``(5 + n_species) * m^2`` entries);
    * the per-subsystem broadcast of the streaming matrix
      (``jnp.repeat`` to the ``B`` axis) - ``B * m^2`` entries;
    * ``w`` concurrent ``solvax.direct.block_thomas_truncated_fn`` sweeps
      (the batched ``jax.lax.map(..., batch_size=w)`` elimination in
      :func:`_solve_tier1_truncated`): per subsystem the LU carry, the
      assembled ``(L, D, U)`` block triple, elimination temporaries, and the
      stacked ``keep`` head factors - ``w * (2 * keep + 8) * m^2`` entries
      (``jax.lax.map`` with ``batch_size=w`` scans over vmapped chunks, so one
      chunk of ``w`` sweeps is live at a time; ``w = 1`` is the fully serial
      sweep);
    * the state buffers (zero-padded full-shape solution, its RHS reshape,
      and the assembly/concat copies) - ``4 * total_size`` entries.

    ``sectors`` are the parity sectors the solve eliminates
    (:func:`dkx.solve_structured._parity_sectors`, the decision the sweep itself
    uses): each is a chain of ``(m + 1)/2``-wide blocks. The default ``()``
    charges full-size chains, which is what runs whenever the solve cannot
    reduce (a traced operator, as in a batched scan, or a borderless
    right-hand side with sector +1 content), so a caller without the
    right-hand side never under-charges.

    ``subsystem_batch="auto"`` models the width the solve itself resolves
    (:func:`_resolve_subsystem_batch`: width 1 on the CPU backend, the
    memory-budgeted :func:`tier1_truncated_subsystem_width` on accelerators);
    an integer models that fixed width (clamped to ``[1, B]``).  The sum is
    doubled as a safety margin for allocator slack and XLA fusion
    temporaries.  On the 1.27M-DOF production shape (``m = 1275``,
    ``B = 10``) the estimate is 0.83 GB at ``w = 1`` against a 0.45 GB A100
    device peak and a 0.64 GB CPU resident-set increase, and 3.9 GB at
    ``w = 10`` against a 1.7 GB A100 device peak.
    """
    m = float(op.n_theta * op.n_zeta)
    mm_bytes = m * m * 8.0
    n_s = float(op.n_species)
    batch = n_s * float(op.n_x)
    keep = float(_keep_lowest(op, keep_lowest))
    if isinstance(subsystem_batch, str):
        width = float(_resolve_subsystem_batch(op, subsystem_batch, int(keep), sectors))
    else:
        width = float(max(1, min(int(subsystem_batch), int(batch))))
    coeff_bytes = (5.0 + n_s) * mm_bytes
    stream_broadcast_bytes = batch * mm_bytes
    if sectors:  # one (m + 1)/2-wide chain per sector the solve eliminates
        mm_bytes = len(sectors) * (m + 1.0) ** 2 * 2.0
    sweep_bytes = width * (2.0 * keep + 8.0) * mm_bytes
    state_bytes = 4.0 * float(op.total_size) * 8.0
    return 2.0 * (coeff_bytes + stream_broadcast_bytes + sweep_bytes + state_bytes)


def tier1_truncated_subsystem_width(
    op: KineticOperator,
    keep_lowest: int | None = _TIER1_KEEP_LOWEST_DEFAULT,
    memory_budget_gb: float | None = None,
    sectors: tuple[int, ...] = (),
) -> int:
    """Largest subsystem batch width whose modeled footprint fits the budget.

    The memory-aware chooser behind ``subsystem_batch="auto"`` on accelerator
    backends: the widest ``w in [1, B]`` (``B = n_species * n_x``) such that
    :func:`tier1_truncated_peak_memory_bytes` with ``subsystem_batch=w`` stays
    within :func:`dkx.batch.resolve_memory_budget_bytes` - an explicit
    ``memory_budget_gb``, else a fraction of the device/host memory.  Width 1
    reproduces the fully serial per-subsystem elimination, so a tight budget
    degrades gracefully to the minimum-memory behavior.
    """
    from dkx.batch import resolve_memory_budget_bytes  # local import: batch imports solve

    budget = resolve_memory_budget_bytes(memory_budget_gb)
    b = max(1, int(op.n_species) * int(op.n_x))
    for width in range(b, 1, -1):
        if (
            tier1_truncated_peak_memory_bytes(op, keep_lowest, subsystem_batch=width, sectors=sectors)
            <= budget
        ):
            return width
    return 1


def _resolve_subsystem_batch(
    op: KineticOperator, subsystem_batch: int | str, keep: int, sectors: tuple[int, ...] = ()
) -> int:
    """Map the ``solve(subsystem_batch=...)`` knob to a concrete width.

    ``"auto"`` is backend-aware:

    * CPU backend - width 1, the fully serial sweep.  Measured on the
      10-core M4 profiling host (336,610-DOF hsx_pas_dkes_mid warm solves,
      8 threads): every width > 1 is neutral-to-slower than width 1 (ramped
      deck 10.3 s at width 1 vs 11.4 s grouped width 2; uniform-Nxi variant
      16.6 s at width 1 vs 20.5 s at width 10), because XLA:CPU executes the
      batch axis of the LAPACK factor/solve custom calls serially per
      element with extra cache pressure - the batched sweep adds memory,
      not CPU parallelism.
    * accelerator backends - the widest width whose modeled footprint fits
      the memory budget (:func:`tier1_truncated_subsystem_width`); batched
      scans raise device occupancy there, and the budget clamp bounds the
      working set.
    """
    if isinstance(subsystem_batch, str):
        if subsystem_batch.strip().lower() != "auto":
            raise ValueError(
                f"unknown subsystem_batch {subsystem_batch!r}; expected 'auto' "
                "or a positive integer width"
            )
        if jax.default_backend() == "cpu":
            return 1
        return tier1_truncated_subsystem_width(op, keep_lowest=keep, sectors=sectors)
    width = int(subsystem_batch)
    if width < 1:
        raise ValueError(f"subsystem_batch must be >= 1, got {width}")
    return min(width, max(1, int(op.n_species) * int(op.n_x)))


def _tier1_budget_bytes(budget_gb: float | None) -> tuple[float, float]:
    """Resolve the truncation budget (bytes, GB) from arg / env / default."""
    if budget_gb is None:
        env = os.environ.get(_TIER1_BUDGET_ENV)
        budget_gb = float(env) if env not in (None, "") else _TIER1_BUDGET_GB_DEFAULT
    return float(budget_gb) * 2.0**30, float(budget_gb)


def _truncation_supported(op: KineticOperator, keep: int) -> tuple[bool, str]:
    """Structural check that the truncated structured direct kernel applies.

    Assumes :func:`tier1_available` already passed (PAS/DKES family,
    constraintScheme in {0, 2}, no point_at_x0).  Each closed (species, x)
    subsystem retains ``min(keep, Nxi_for_x[ix])`` Legendre blocks, so a chain
    with fewer than ``keep`` active blocks is solved in full.
    """
    if op.constraint_scheme not in (0, 2):
        return (
            False,
            f"constraintScheme={op.constraint_scheme} border couples Legendre modes",
        )
    if op.point_at_x0:
        return False, "point_at_x0 x-grids are not handled by the truncated kernel"
    if keep > op.n_xi:
        return False, f"keep_lowest={keep} exceeds Nxi={op.n_xi}"
    return True, ""


def _rhs_confined_to_lowest_blocks(
    op: KineticOperator, rhs2d: jnp.ndarray, keep: int
) -> bool | None:
    """Whether the RHS has Legendre support only on modes ``l < keep``.

    Returns ``None`` when ``rhs2d`` is a tracer (support cannot be read under
    jit/grad); callers then fall back to the structural ``rhs_mode`` guarantee.
    The truncated kernel computes exactly the lowest ``keep`` Legendre blocks
    and zero-pads the rest, so it is exact iff both the drive and the requested
    output moments live on ``l < keep`` - true for the RHSMode 1/2/3 transport
    drives (``l <= 2``) and their output moments (``l <= 3``).
    """
    if _is_traced(rhs2d):
        return None
    n_s, n_x, n_xi, n_t, n_z = op.f_shape
    if keep >= n_xi:
        return True
    f = np.asarray(rhs2d)[: op.f_size].reshape(n_s, n_x, n_xi, n_t * n_z, -1)
    return bool(np.max(np.abs(f[:, :, keep:])) == 0.0)
