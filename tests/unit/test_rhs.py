from __future__ import annotations

import numpy as np
import pytest

from ode.rhs import compile_rhs
from ode.solve import SolverConfig, solve
from ode.spec import ModelSpec


def test_rhs_values(toy: ModelSpec) -> None:
    rhs = compile_rhs(toy)
    out = rhs.fn(0.0, np.array([2.0, 1.0]), rhs.param_vector({"k1": 0.5, "k2": 3.0}))
    np.testing.assert_allclose(out, [-1.0, 1.0 - 3.0])


def test_missing_param(toy: ModelSpec) -> None:
    with pytest.raises(KeyError, match="k2"):
        compile_rhs(toy).param_vector({"k1": 1.0})


@pytest.mark.parametrize("method", ["BDF", "Radau", "LSODA"])
def test_solve_matches_analytic(toy: ModelSpec, method: str) -> None:
    k1, k2 = 0.7, 0.2
    t = np.linspace(0.0, 10.0, 21)
    traj = solve(
        compile_rhs(toy),
        {"x": 1.0, "y": 0.0},
        {"k1": k1, "k2": k2},
        (0.0, 10.0),
        t_eval=t,
        config=SolverConfig(method=method),  # type: ignore[arg-type]
    )
    assert traj.success
    x = np.exp(-k1 * t)
    y = k1 / (k2 - k1) * (np.exp(-k1 * t) - np.exp(-k2 * t))
    np.testing.assert_allclose(traj.y[0], x, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(traj.y[1], y, rtol=1e-5, atol=1e-8)
