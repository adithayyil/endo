from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from ode import ratio


def test_lower_bound_is_below_point_estimate() -> None:
    one = np.array([1.0])
    lb = ratio.lower_bound(one, one, one, 0.2, 1)
    assert lb[0] < np.log(2.0)
    se = 0.2 * np.sqrt(0.25 + 0.25 + 1)
    assert lb[0] == pytest.approx(np.log(2.0) - ratio.Z95 * se)


def test_rule_has_nominal_size_at_the_boundary() -> None:
    """At R = 1 the rule rejects ~5% of the time (one-sided 95%)."""
    r = ratio.Rates(r_nk=0.5, r_mac=0.5, g=1.0)
    p = ratio.reject_power(r, 0.4, 3, sims=40_000, seed=1)
    assert p == pytest.approx(0.05, abs=0.01)


def test_more_replicates_raise_power() -> None:
    r = ratio.Rates(r_nk=1.5, r_mac=0.1, g=1.0)
    assert ratio.reject_power(r, 0.4, 1) < ratio.reject_power(r, 0.4, 4)
    n = ratio.replicates_needed(r, 0.4)
    assert n is not None
    assert ratio.reject_power(r, 0.4, n) >= 0.8
    assert n == 1 or ratio.reject_power(r, 0.4, n - 1) < 0.8


def test_group_power_grows_with_donors() -> None:
    lw = np.log(10.0) * np.linspace(-7, -4, 31)
    c = ratio.Curve(lw, np.exp(lw) * 1e5, np.exp(lw) * 1e4, np.ones_like(lw))
    a, b = np.log(1e-5), np.log(2e-6)
    p5 = ratio.group_power(c, a, b, 1.0, 0.2, 1, 5)
    p30 = ratio.group_power(c, a, b, 1.0, 0.2, 1, 30)
    assert p5 < p30
    d = ratio.donors_needed(c, a, b, 1.0, 0.2, 1)
    assert d is not None
    assert ratio.group_power(c, a, b, 1.0, 0.2, 1, d) >= 0.8


def test_confirm_has_nominal_size_and_nk_only_bias() -> None:
    edge = ratio.Rates(r_nk=0.5, r_mac=0.5, g=1.0)
    p = ratio.rule_power(edge, 0.4, 3, "confirm", sims=40_000, seed=2)
    assert p == pytest.approx(0.05, abs=0.01)
    # dropping the mac arm lowers R: harder to reject, easier to confirm
    hi = ratio.Rates(r_nk=1.2, r_mac=0.6, g=1.0)
    assert ratio.rule_power(hi, 0.2, 2, "reject", nk_only=True) < ratio.rule_power(
        hi, 0.2, 2, "reject"
    )
    assert ratio.rule_power(edge, 0.2, 2, "confirm", nk_only=True) > p


def test_kappa_lowers_observed_ratio() -> None:
    r = ratio.Rates(r_nk=0.0, r_mac=0.8, g=1.0)
    assert ratio.rule_power(r, 0.2, 2, "confirm", kappa_mac=3.0) > ratio.rule_power(
        r, 0.2, 2, "confirm"
    )


def test_spread_beyond_omega_costs_power_and_drops_no_growth_donors() -> None:
    lw = np.log(10.0) * np.linspace(-7, -4, 31)
    c = ratio.Curve(
        lw, np.exp(lw) * 1e5, np.exp(lw) * 1e4, np.full_like(lw, 0.86), 0.14
    )
    a, b = np.log(1e-5), np.log(2e-6)
    only = ratio.group_power(c, a, b, 0.5, 0.2, 1, 8)
    full = ratio.group_power(c, a, b, ratio.Spread.uniform(0.5), 0.2, 1, 8)
    assert full < only
    assert ratio.nonpositive_growth(c, a, ratio.Spread()) == 0.0
    assert ratio.nonpositive_growth(c, a, ratio.Spread.uniform(1.0)) > 0.0


def test_rank_test_keeps_no_growth_donors_as_infinite_ratio() -> None:
    lw = np.log(10.0) * np.linspace(-7, -4, 31)
    c = ratio.Curve(
        lw, np.exp(lw) * 1e5, np.exp(lw) * 1e4, np.full_like(lw, 0.86), 0.14
    )
    a, b = np.log(1e-5), np.log(2e-6)
    sp = ratio.Spread.uniform(1.0)
    p = ratio.group_power(c, a, b, sp, 0.2, 1, 30, test="mannwhitney")
    assert 0.0 < p <= 1.0
    null = ratio.group_power(c, a, a, sp, 0.2, 1, 30, test="mannwhitney", seed=3)
    assert null == pytest.approx(0.05, abs=0.02)


def test_mann_whitney_matches_scipy() -> None:
    from scipy import stats

    rng = np.random.default_rng(4)
    a = rng.normal(size=(3, 9))
    b = rng.normal(0.8, size=(3, 11))
    a[0, 0] = np.inf
    b[1, :3] = 0.5  # ties
    ours = ratio.mann_whitney_p(a, b)
    res: Any = [
        stats.mannwhitneyu(a[i], b[i], use_continuity=False, method="asymptotic")
        for i in range(3)
    ]
    ref = [float(r.pvalue) for r in res]
    np.testing.assert_allclose(ours, ref, rtol=1e-10)


def test_min_detectable_fold_shrinks_with_donors() -> None:
    lw = np.log(10.0) * np.linspace(-7, -4, 31)
    c = ratio.Curve(lw, np.exp(lw) * 1e5, np.exp(lw) * 1e4, np.full_like(lw, 0.86))
    a = np.log(1e-5)
    f10 = ratio.min_detectable_fold(c, a, 0.5, 0.2, 1, 10)
    f40 = ratio.min_detectable_fold(c, a, 0.5, 0.2, 1, 40)
    assert f10 is not None
    assert f40 is not None
    assert 1.0 < f40 < f10
    assert ratio.group_power(c, a, a, 0.5, 0.2, 1, 10, kappa_b=f10) >= 0.8


def test_donors_needed_falls_with_contrast() -> None:
    lw = np.log(10.0) * np.linspace(-7, -4, 31)
    c = ratio.Curve(lw, np.exp(lw) * 1e5, np.exp(lw) * 1e4, np.full_like(lw, 0.86))
    a = np.log(1e-5)
    n2 = ratio.donors_needed(c, a, a, 0.5, 0.2, 1, kappa_b=2.0)
    n5 = ratio.donors_needed(c, a, a, 0.5, 0.2, 1, kappa_b=5.0)
    assert n2 is not None
    assert n5 is not None
    assert n5 < n2
