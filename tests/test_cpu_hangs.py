"""DKX programs that stop for ever on some JAX releases before 0.12.

SOLVAX works around the hangs for programs traced after its import, so
:func:`dkx.runtime.configure` imports it. Each program runs in its own process
with a time limit and two XLA threads.
"""

import os
import subprocess
import sys
from pathlib import Path

import jax
import pytest

JAX = jax.__version_info__[:3]
TESTS = Path(__file__).parent

# Eight threads differentiate four structured solves each.
SOLVES = """
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import dkx, jax
from dkx.solve import solve
op = dkx.run(
    geometryScheme=1, inputRadialCoordinate=3, rN_wish=0.3, B0OverBBar=1.0, epsilon_t=-0.07,
    epsilon_h=0.05, iota=0.4542, GHat=3.7481, IHat=0.0, psiAHat=0.15596, aHat=0.5585,
    Zs=[1.0], mHats=[1.0], nHats=[1.0], THats=[1.0], dNHatdrHats=[-0.5], dTHatdrHats=[-1.0],
    collisionOperator=1, Delta=4.5694e-3, alpha=1.0, nu_n=8.330e-3,
    Ntheta=9, Nzeta=7, Nxi=8, NL=4, Nx=4, Nxi_for_x_option=0, emit=None).operator
def f(t):
    ops = [replace(op, dt_hat_dpsi_hat=op.dt_hat_dpsi_hat * t * i) for i in (1, 2, 3, 4)]
    return sum((solve(o, o.rhs(), method="block_tridiagonal", differentiable=True,
                      emit=None).x ** 2).sum() for o in ops)
f = jax.jit(jax.grad(f))
with ThreadPoolExecutor(8) as pool:
    list(pool.map(lambda i: f(1 + i / 100).block_until_ready(), range(24)))
"""
# VMEX equilibria, solved in a host callback, with other JAX work unfinished.
CALLBACK = """
from pathlib import Path
import jax, jax.numpy as jnp
from test_vmex_d11_gradient import TOKAMAK
one = jnp.ones((500, 500))
step = jax.jit(lambda x: jnp.tanh(x @ x / 500))
step(one)
from vmex.core import implicit
from vmex.core.input import VmecInput
Path("input.tokamak").write_text(TOKAMAK)
inp = VmecInput.from_file("input.tokamak")
params = implicit.params_from_input(inp)
for _ in range(3):
    y = one
    for _ in range(100): y = step(y)
    implicit.run(inp, params, ns=13, ftol=1e-14, max_iterations=20000)
"""


@pytest.mark.parametrize(
    "program",
    [
        pytest.param(SOLVES, id="solves", marks=pytest.mark.skipif(
            not (0, 10) <= JAX < (0, 11, 1), reason="batched solves finish on this JAX")),
        pytest.param(CALLBACK, id="callback", marks=[pytest.mark.slow, pytest.mark.skipif(
            JAX >= (0, 12), reason="callbacks finish on this JAX")]),
    ],
)  # fmt: skip
def test_program_finishes_on_two_threads(program: str, tmp_path: Path) -> None:
    if program is CALLBACK:
        pytest.importorskip("vmex")
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "DKX_CORES": "2",
           "PYTHONPATH": os.pathsep.join((str(TESTS.parent / "src"), str(TESTS)))}  # fmt: skip
    subprocess.run([sys.executable, "-c", program], cwd=tmp_path, env=env, check=True, timeout=120)


def test_configure_imports_solvax_before_the_first_trace() -> None:
    code = "import sys, dkx.sensitivity; assert 'solvax' in sys.modules"
    env = {**os.environ, "PYTHONPATH": str(TESTS.parent / "src")}
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=120)
