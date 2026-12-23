"""The transcribed model against a literal port of upstream fn_immune_ode_system.m."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ode import params, repro
from ode.rhs import compile_rhs
from ode.spec import BASE_STATES, base_model

PSET = params.load(Path(__file__).resolve().parents[2] / "data/params/base.toml")
V = repro.values_for(PSET)


def matlab_port(t: float, Y: list[float], p: dict[str, float], const_mu_e: bool):
    """Line-by-line copy of the matlab, 1-based Y(i) -> Y[i-1]. Do not tidy."""
    g = p
    muE = (
        g["muE"]
        if const_mu_e
        else (2 * 10**4) * (math.sin(math.pi * (t + 12) / 28)) ** 160
    )
    M = Y[0] + Y[1] + Y[2]
    dM0 = (
        g["muM"]
        + g["etaM"] * (1 - M / g["MC"]) * M
        - g["beta1"] * (Y[6] + Y[7]) * Y[0]
        - g["thetaM"] * (Y[4] / (g["CKA"] + Y[4])) * Y[0]
        - g["beta2"] * Y[0]
        - g["deltaM"] * Y[0]
    )
    dM1 = (
        g["beta1"] * (Y[6] + Y[7]) * Y[0]
        + g["thetaM"] * (Y[4] / (g["CKA"] + Y[4])) * Y[0]
        + g["beta21"] * Y[2]
        - g["beta12"] * Y[1]
        - g["deltaM"] * Y[1]
    )
    dM2 = (
        g["beta2"] * Y[0] + g["beta12"] * Y[1] - g["beta21"] * Y[2] - g["deltaM"] * Y[2]
    )
    dK0 = (
        g["muK"] - g["thetaK"] * Y[3] * (Y[1] / (g["CM1"] + Y[1])) - g["deltaK"] * Y[3]
    )
    dKA = (
        g["thetaK"] * Y[3] * (Y[1] / (g["CM1"] + Y[1]))
        + g["etaK"] * (1 - (Y[4] + Y[3]) / g["KC"]) * Y[4]
        - g["sigma"] * (Y[6] + Y[7]) * Y[4]
        - g["deltaK"] * Y[4]
    )
    dE0 = muE - g["deltaE0"] * (g["rho0"] * Y[5] + (1 - g["rho0"]) * Y[5])
    kill = g["omega"] * (g["gamma"] * Y[4] + (1 - g["gamma"]) * Y[1])
    dEF = (
        g["deltaE0"] * g["rho0"] * Y[5]
        - kill * Y[6]
        - g["rhoF"] * Y[6]
        - g["deltaE"] * Y[6]
    )
    dEA = (
        g["rhoF"] * Y[6]
        + g["etaE"] * (1 - Y[7] / g["EC"]) * (Y[2] / (g["CM2"] + Y[2])) * Y[7]
        - kill * Y[7]
        - g["deltaE"] * Y[7]
    )
    return [dM0, dM1, dM2, dK0, dKA, dE0, dEF, dEA]


state = st.lists(st.floats(0.0, 1e9), min_size=8, max_size=8)


@pytest.mark.parametrize("cyclic", [False, True])
@settings(max_examples=200, deadline=None)
@given(y=state, t=st.floats(0.0, 400.0))
def test_rhs_matches_matlab(cyclic: bool, y: list[float], t: float) -> None:
    rhs = compile_rhs(base_model(cyclic=cyclic))
    got = rhs.fn(t, np.array(y), rhs.param_vector(V))
    want = matlab_port(t, y, V, const_mu_e=not cyclic)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-6)


def test_params_complete() -> None:
    assert PSET.todos() == ()
    assert len(base_model(cyclic=True).parameters) == 39


def test_e0_steady_state() -> None:
    """dE0/dt = muE - deltaE0*E0, so constant influx settles at muE/deltaE0."""
    r = repro.run_point(V)
    assert r.const_median[BASE_STATES.index("E0")] == pytest.approx(
        V["muE"] / V["deltaE0"], rel=1e-4
    )


@pytest.mark.parametrize(
    ("label", "low_ea"),
    [
        ("no attachment", True),
        ("transient attachment", True),
        ("sustained attachment", False),
    ],
)
def test_attachment_examples(label: str, low_ea: bool) -> None:
    """Upstream example names imply these criterion outcomes."""
    ov = repro.ATTACHMENT_EXAMPLES[label]
    assert repro.run_point(repro.values_for(PSET, ov)).criterion.low_ea is low_ea


def test_chunked_sweep_matches_local(tmp_path: Path) -> None:
    """slurm path (chunk files + collect) gives the same arrays as the local path."""
    grid = repro.upstream_grid(n=2, rho0=(0.1, 0.2))
    n_chunks = repro.n_sweep_chunks(grid, chunk_size=3)
    assert n_chunks == 3
    for i in reversed(range(n_chunks)):  # order must not matter
        repro.run_sweep_chunk(PSET, grid, i, 3, tmp_path, workers=2 if i else 1)
    key = repro.sweep_key(PSET, grid, 3)
    assert repro.missing_sweep_chunks(tmp_path, key, n_chunks) == []
    assert repro.sweep_key(PSET, grid, 3, {"CKA": 1e6}) != key
    merged = repro.collect_sweep(PSET, grid, 3, tmp_path)
    local = repro.run_sweep(PSET, grid, workers=2)
    for k in ("low_ea", "const_median", "cyc_mean", "success"):
        np.testing.assert_array_equal(merged[k], local[k])


def test_batch_chunks_keyed_by_design(tmp_path: Path) -> None:
    from ode import batch

    d = tmp_path / "design.npz"
    batch.write_design(d, ["omega"], np.array([[1e-5]]), V)
    first = batch.chunk_path(d, 0)
    batch.write_design(d, ["omega"], np.array([[2e-5]]), V)
    assert batch.chunk_path(d, 0) != first


def _toy_values(a: float) -> dict[str, float]:
    return {**V, "a_omega": a, "est_peak": 15.0}


@settings(max_examples=100, deadline=None)
@given(y=state, t=st.floats(0.0, 400.0))
def test_toy_extension_off_is_base(y: list[float], t: float) -> None:
    """ARCH: switching the extension off must recover the base model exactly."""
    ext = repro.model_variant("toy_omega_cycle", True)
    base = repro.model_variant("base", True)
    got = ext.fn(t, np.array(y), ext.param_vector(_toy_values(0.0)))
    want = base.fn(t, np.array(y), base.param_vector(V))
    np.testing.assert_array_equal(got, want)


def test_toy_extension_only_touches_clearance() -> None:
    """With a_omega > 0 only dEF/dt and dEA/dt change, by the modulated kill term."""
    ext = repro.model_variant("toy_omega_cycle", True)
    base = repro.model_variant("base", True)
    y = np.array([9e5, 3e3, 4.5e4, 9e4, 2.4e5, 1e3, 50.0, 5.0])
    t = 15.0  # signal peak: s(t) = 1
    d = ext.fn(t, y, ext.param_vector(_toy_values(0.5))) - base.fn(
        t, y, base.param_vector(V)
    )
    kill = V["omega"] * 0.5 * (V["gamma"] * y[4] + (1 - V["gamma"]) * y[1])
    np.testing.assert_allclose(d[:6], 0.0, atol=1e-9)
    np.testing.assert_allclose(d[6:], [-kill * y[6], -kill * y[7]], rtol=1e-12)
