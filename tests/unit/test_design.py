from __future__ import annotations

import math

import numpy as np
import pytest

from ode import design

TRUTH = {"omega": 1e-5, "gamma": 0.8, "deltaE": 0.14}
BOUNDS = {"omega": (-6.0, -4.0), "gamma": (-1.1, 0.0), "deltaE": (-1.85, 0.15)}


def test_readout_specific_lysis_ignores_delta_e() -> None:
    a = design.ARMS["nk"]
    y1 = design.log_readout(a, 1e-5, 0.8, 0.14)
    y2 = design.log_readout(a, 1e-5, 0.8, 1.4)
    assert y1 == y2
    rate = 1e-5 * 0.8 * a.K
    assert math.exp(y1) == pytest.approx(1 - math.exp(-rate * a.tau))


def test_equal_density_mixed_arm_is_gamma_free() -> None:
    """gamma*K + (1-gamma)*M = K when K = M, so the 'both' arm measures omega*K."""
    a = design.ARMS["both"]
    assert a.K == a.M
    assert design.log_readout(a, 1e-5, 0.1, 0.14) == pytest.approx(
        design.log_readout(a, 1e-5, 0.9, 0.14)
    )


def test_designs_enumerates_subsets() -> None:
    ds = design.designs()
    assert len(ds) == 15
    assert ds[0] == ("nk",)
    assert ds[-1] == ("nk", "mac", "both", "neither")


def test_assay_profile_minimum_at_truth() -> None:
    ap = design.assay_only_profile([design.ARMS["both"]], TRUTH, BOUNDS, 0.2)
    assert ap.x[int(np.argmin(ap.nll))] == pytest.approx(-5.0, abs=0.02)


def test_rank_test_flags_collinear_columns() -> None:
    S = np.array([[1.0, 2.0, 0.0], [2.0, 4.0, 1.0], [3.0, 6.0, 0.5]])
    r = design.sensitivity_rank(S, ["a", "b", "c"])
    assert r.rank == 2
    assert r.identifiable == {"a": False, "b": False, "c": True}


def test_every_arm_has_feasibility_note() -> None:
    assert set(design.FEASIBILITY) == set(design.ARMS)


def test_kappa_scales_dish_killing_per_effector() -> None:
    a = design.ARMS["both"]
    v = {"omega": 1e-5, "gamma": 0.8, "deltaE": 0.14}
    y = design.readouts([a], v, {"nk": 2.0, "mac": 3.0})[0]
    rate = 1e-5 * (0.8 * a.K / 2.0 + 0.2 * a.M / 3.0)
    assert math.exp(y) == pytest.approx(1 - math.exp(-rate * a.tau))
    assert (
        design.readouts([a], v, {"nk": 1.0, "mac": 1.0})[0]
        == design.readouts([a], v)[0]
    )


def test_lysis_rate_ratio() -> None:
    assert design.lysis_rate_ratio(0.5, 0.0) == pytest.approx(1.0)
    # 50% -> 25% lysis: ln 0.5 / ln 0.75
    assert design.lysis_rate_ratio(0.5, -25.0) == pytest.approx(
        math.log(0.5) / math.log(0.75)
    )
    assert design.lysis_rate_ratio(0.4, -10.0) > design.lysis_rate_ratio(0.4, -5.0)
