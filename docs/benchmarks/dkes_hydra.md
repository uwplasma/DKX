# DKX against DKES on the HELIAS reactor hydra_Np04

The Institute for Plasma Physics (IPP) DKES coefficients of the 4-period HELIAS
reactor `hydra_Np04_20190108` (R = 23.6 m, a = 2.0 m, <beta> = 5.4%) at seven
radii, rho = 0.12247 to 0.875, against DKX's monoenergetic route
(spectral angles, `Nx = 1`). Sealed record: `validation/dkes_hydra_np04_v1.json`
(registry `dkes_hydra_np04`, audit `tools/paper_benchmarks/audit_dkes_hydra_np04.py`).

The DKES output (`hydra_Np04_20190108.dk`, IPP) and the Boozer file (J. Geiger, IPP)
cannot be redistributed. The repository holds DKX values and agreement statistics, never
an IPP DKES value. The tests and the audit read the private data from
`DKX_DKES_HYDRA_DIR` and `DKX_HYDRA_BOOZER` and skip when they are unset. The DKES values
quoted below were computed here with the public DKES source (STELLOPT `ec914d80`)
on the same spectrum. They are not the IPP values.

## What is compared

| item | choice | why |
|---|---|---|
| field | the 33-145 harmonics with \|b_mn\| > 1e-4 B00 listed in the `.dk` header, as a `geometryScheme = 13` deck (`run --spectrum dkes`) | DKES's own field. On the Boozer file with every harmonic below the grid Nyquist, D11* at rho = 0.75, cmul = 1e-6 is 5.5% higher. `min_Bmn_to_load = 1e-4 B00` on the `.bc` file reproduces the DKES-spectrum value to 4 digits |
| `efield` → `EStar` | `EStar = efield |G| (rho a)/(|iota| r_hat^2)`: `e_star_for_er_over_v` with DKES's `psip = d psi/d r = B0 r_hat^2/(rho a)`, r = rho a, a = 2.01879 m | DKES takes `weov = efield/psip` (`cescale.f`). Rerunning DKES on the listed spectrum reproduces the IPP finite-`efield` rows within 0.5-3% at cmul 10 with this psip, against 2.9e-2 and 4.7e-2 rms for `r_hat` and `rho a` |
| `cmul` → `nuPrime` | `nu_prime_for_nu_over_v` (\|G + iota I\|) | \|iota I/G\| ≤ 3e-7 here |
| reference | the raw `.dk` rows. Column 3 is −L11, 4 is L31, 5 is −<b²>(2/(3 cmul) − L33_DKES), all with B00 = 1 | the same layout is written by MONKES (`for_neotransp/read_monkes_database.py`). Column 5 gives D33* = 1 at cmul = 10 at every radius |
| D11* of a raw row | −D11_dk · 8\|g\| iota/π · (r_hat/(rho a))² (`dkes_to_beidler`, the same psip) | |
| grid | 41 x 61 x 96, error estimate \|D(41x61x96) − D(33x41x96)\| per point | see below |

The three numbers at the end of each `>3` line of the `.dk` file are not DKES variational bounds. At matched resolution they are 4-6 orders of magnitude below the half-width of DKES's L11± and grow as cmul falls. They are reported here, not used as error bars.

## Convergence at the worst cell

rho = 0.75, `efield` = 0.01 (E* = 0.184), D11* at cmul = 1e-6 / 3e-6 / 1e-5, DKES spectrum:

| grid | 1e-6 | 3e-6 | 1e-5 |
|---|---|---|---|
| 17 x 41 x 96 (Boozer file) | 0.0243 | 0.0295 | 0.0353 |
| 33 x 41 x 96 | 0.01460 | 0.02231 | 0.03435 |
| 41 x 41 x 96 / 61 x 41 x 96 | 0.01435 / 0.01443 | 0.02208 / 0.02208 | 0.03420 / 0.03421 |
| 41 x 41 x 160 | 0.01415 | 0.02197 | 0.03416 |
| 41 x 61 x 96 (this record) | 0.01459 | 0.02227 | 0.03435 |
| 41 x 81 x 96 / 41 x 101 x 96 | 0.01481 / 0.01479 | 0.02239 / 0.02239 | 0.03460 / - |
| 49 x 61 x 128 | 0.01467 | 0.02214 | 0.03389 |

The record grid is within 2.5% (1e-6) and 1.5% (3e-6, 1e-5) of every finer grid. At 17 x 41
the poloidal grid drops the m ≥ 9 harmonics (m = 13-16 are close to resonance with iota = 0.94).

D11* at this cell is not a smooth function of E*. At cmul = 1e-6 it is 0.0110, 0.0130,
0.0143, 0.0166, 0.0146, 0.0158 and 0.0196 at E* = 0.150, 0.170, 0.175, 0.178, 0.184, 0.190
and 0.210. A 3% difference in the `efield` convention therefore moves D11* by 10-25%.
DKES on the same spectrum shows the same structure: the peak at 0.178 and the rise to 0.21.

## Result: DKX against DKES rerun

DKES rerun: 1508 Fourier modes, 150 Legendre polynomials, the same spectrum, psip, cmul and
`efield`. D11* is the semisum of L11+ and L11−, and the bounds are the two. Summary over the
80 finite-`efield` cells (7 radii, `efield` = 0.01 and 0.03, cmul = 1e-3 to 1e-6):

| cmul | DKX / DKES, median (range) | DKES half-width | DKX inside DKES bounds |
|---|---|---|---|
| 1e-3 | 1.000 (1.000-1.000) | < 1e-4 | 10/10 (4 digits) |
| 1e-4 | 1.000 (0.999-1.000) | 0.1-0.4% | 14/14 |
| 3e-5 | 0.999 (0.993-1.003) | 0.5-7.5% | 14/14 |
| 1e-5 | 0.991 (0.940-1.023) | 1.3-24% | 14/14 |
| 3e-6 | 0.948 (0.795-1.017) | 3.8-45% | 14/14 |
| 1e-6 | 0.802 (0.577-0.930) | 12-61% | 14/14 |

At rho = 0.75 and 0.875 (DKX ± |41x61x96 − 33x41x96|; DKES semisum [bounds]):

| rho | efield | cmul | E* | DKX D11* | DKES D11* |
|---|---|---|---|---|---|
| 0.75 | 0.01 | 1e-4 | 0.184 | 0.06343 | 0.06342 [0.06326, 0.06359] |
| 0.75 | 0.01 | 1e-5 | 0.184 | 0.03435 | 0.03515 [0.03046, 0.03984] |
| 0.75 | 0.01 | 1e-6 | 0.184 | 0.01459 | 0.01833 [0.00982, 0.02685] |
| 0.75 | 0.03 | 1e-4 | 0.552 | 0.2140 | 0.2140 [0.2136, 0.2145] |
| 0.75 | 0.03 | 1e-5 | 0.552 | 0.04658 | 0.04707 [0.04428, 0.04986] |
| 0.75 | 0.03 | 1e-6 | 0.552 | 0.00806 ± 0.0004 | 0.01045 [0.00609, 0.01482] |
| 0.875 | 0.01 | 1e-4 | 0.162 | 0.0771 ± 0.002 | 0.0772 [0.0769, 0.0775] |
| 0.875 | 0.01 | 1e-5 | 0.162 | 0.0500 ± 0.001 | 0.0516 [0.0445, 0.0586] |
| 0.875 | 0.01 | 1e-6 | 0.162 | 0.030 ± 0.02 | 0.044 [0.019, 0.069] |
| 0.875 | 0.03 | 1e-5 | 0.487 | 0.0453 ± 0.0005 | 0.0457 [0.0422, 0.0492] |

Where DKES has converged (cmul ≥ 1e-4) the two codes agree to 0.1%. Below that, DKES's
bounds open at this resolution, and DKX lies inside them in every cell. DKES at the IPP's own
resolution (about 2900 modes, 300 Legendre polynomials) needs more than 30 minutes on 4 cores
per point and was not completed.

## Result: DKX against the IPP `.dk` rows

Relative difference of D* against the IPP row (median / maximum over the points of the regime, rounded to 0.1%), per radius and regime. `E=0` is `efield = 0`; `E>0` pools `efield = 0.01` and `0.03`. "in" counts the low-collisionality points where |DKX − IPP| is within the IPP error column plus the DKX error.

| rho | regime | D11* E=0 | D11* E>0 | D33* max | D31* max abs (E>0) | in (E>0, low nu) |
|---|---|---|---|---|---|---|
| 0.12247 | collisional, cmul >= 0.1 | 8.9 / 8.9% | 2.6 / 6.8% | 0.0% | 0.000 | |
| 0.12247 | plateau, 1e-3 to 3e-2 | 8.9 / 8.9% | 3.7 / 9.3% | 0.0% | 0.000 | |
| 0.12247 | low nu, cmul <= 3e-4 | 9.6 / 13.9% | 12.7 / 29.8% | 5.5% | 0.011 | 0/12 |
| 0.25 | collisional | 8.7 / 8.7% | 3.3 / 7.4% | 0.0% | 0.000 | |
| 0.25 | plateau | 8.7 / 8.7% | 10.7 / 22.0% | 0.1% | 0.000 | |
| 0.25 | low nu | 9.4 / 14.2% | 16.4 / 24.1% | 6.8% | 0.029 | 0/12 |
| 0.375 | collisional | 8.3 / 8.3% | 3.5 / 6.5% | 0.0% | 0.000 | |
| 0.375 | plateau | 8.3 / 8.3% | 7.9 / 13.6% | 0.1% | 0.001 | |
| 0.375 | low nu | 9.0 / 14.4% | 12.5 / 25.5% | 3.5% | 0.065 | 3/12 |
| 0.5 | collisional | 7.6 / 7.6% | 3.3 / 6.3% | 0.0% | 0.000 | |
| 0.5 | plateau | 7.6 / 7.6% | 6.6 / 9.5% | 0.1% | 0.001 | |
| 0.5 | low nu | 8.4 / 14.6% | 17.4 / 35.3% | 2.9% | 0.020 | 0/12 |
| 0.625 | collisional | 6.2 / 6.2% | 2.7 / 5.1% | 0.0% | 0.000 | |
| 0.625 | plateau | 6.2 / 6.2% | 7.3 / 13.1% | 0.0% | 0.001 | |
| 0.625 | low nu | 6.9 / 13.1% | 10.9 / 32.8% | 2.9% | 0.022 | 1/12 |
| 0.75 | collisional | 10.9 / 10.9% | 1.7 / 3.0% | 0.0% | 0.000 | |
| 0.75 | plateau | 8.0 / 10.1% | 3.9 / 7.5% | 0.0% | 0.000 | |
| 0.75 | low nu | 5.6 / 8.0% | 6.3 / 8.8% | 3.1% | 0.008 | 4/12 |
| 0.875 | collisional | excluded | 0.1 / 1.3% | 0.0% | 0.000 | |
| 0.875 | plateau | excluded | 1.6 / 9.4% | 0.0% | 0.000 | |
| 0.875 | low nu | excluded | 13.2 / 84.8% | 6.3% | 0.106 | 6/12 |

Gates (cmul >= 1e-3, all three `efield`, rho = 0.875 at `efield` = 0 excluded): $D_{33}^*$ 1%, $D_{11}^*$ 25%,
$D_{31}^*$ 0.003 absolute at `efield > 0`. Measured: 0.1%, 22.0% and 0.001.

The IPP rows are not reproduced by DKES on the spectrum they list. In the cells where both
codes agree to 4 digits (cmul 1e-4 to 1e-3), DKX/IPP spans 0.78-1.27.
At lower cmul it spans 0.65-1.85. Two properties of the file are known:

- Its `efield = 0` rows sit 9-13% apart from its `efield > 0` rows of the same radius against the same DKES.
- A free fit of its `efield` dependence at cmul = 10 gives a psip 2% below `B0 r_hat^2/(rho a)`.

Near the resonances above, a 2% shift in E* moves D11* by tens of percent. That may account for much of the cell-to-cell scatter. It is not shown.

Excluded: rho = 0.875 at `efield = 0`. There the IPP rows are about 190 times smaller than
DKES rerun on the same spectrum at cmul = 10. DKES gives L11 = 681.2, 68.13 and 6.861 at
cmul 10, 1 and 0.1, which is D11* = 362.09 at 0.1; DKX gives 362.10. The 145-harmonic
spectrum has the near-resonant (13, 3) harmonic (13 iota − 12 = 0.02), which makes these
values large. Both codes include it.

## Which choices matter

Each of the choices in the first table changes the worst cell (rho = 0.75, `efield` = 0.01,
cmul = 1e-6) by more than DKES's own spread at cmul ≥ 1e-4:

1. **Grid.** At 17 x 41 x 96 the poloidal grid drops the m ≥ 9 harmonics. D11* is 0.0243 there, against 0.0146 at 41 x 61 x 96.
2. **Field.** The full Boozer-file spectrum gives D11* 5% above the DKES spectrum.
3. **`efield` mapping.** Taking `r_hat` instead of DKES's psip lowers E* by 3.4% at rho = 0.75. That moves this cell by up to 20% (see the E* scan above).
4. **Reference.** The `DKES_rho_<rho>.h5` files of the same run differ from the `.dk` rows by a median 17% at finite `efield` and cmul ≤ 3e-4. The `.dk` rows are themselves not reproduced by DKES rerun.

With 17 x 41 x 96, the Boozer-file spectrum, `r_hat` and the `.h5` reference, the difference at this cell is 61.7%. The independent DKES comparison above is the check of DKX at finite `efield`.

## Running it

```bash
export DKX_HYDRA_BOOZER=/path/to/boozer.hydra_Np04_20190108.fix001.03.890_12x12.data
export DKX_DKES_HYDRA_DIR=/path/to/dir/with/hydra_Np04_20190108.dk
python tools/paper_benchmarks/run_dkes_hydra_np04.py run raw.json --grid 41 61 96 --spectrum dkes --rho 0.75
python tools/paper_benchmarks/audit_dkes_hydra_np04.py
```
