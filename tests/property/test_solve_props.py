"""Property tests on the solver wrapper using the toy model.

TODO(phase 2): non-negativity and conservation properties on the real model.
"""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from ode.rhs import compile_rhs
from ode.solve import solve
from tests.conftest import toy_spec

RHS = compile_rhs(toy_spec())
rate = st.floats(min_value=1e-3, max_value=10.0)
amount = st.floats(min_value=0.0, max_value=1e3)


@settings(max_examples=50, deadline=None)
@given(k1=rate, k2=rate, x0=amount, y0=amount)
def test_nonnegative_and_mass_decreasing(k1: float, k2: float, x0: float, y0: float):
    traj = solve(RHS, {"x": x0, "y": y0}, {"k1": k1, "k2": k2}, (0.0, 20.0))
    assert traj.success
    tol = 1e-6 * max(1.0, x0 + y0)
    assert (traj.y >= -tol).all()
    total = traj.y.sum(axis=0)
    assert (np.diff(total) <= tol).all()
