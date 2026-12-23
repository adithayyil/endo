from __future__ import annotations

import numpy as np
import pytest

from ode import identifiability as idf


def pts(xs: list[float], nll: list[float]) -> list[idf.ProfilePoint]:
    return [
        idf.ProfilePoint(x, v, np.zeros(1), 1) for x, v in zip(xs, nll, strict=True)
    ]


XS = [-2.0, -1.0, 0.0, 1.0, 2.0]


@pytest.mark.parametrize(
    ("nll", "cls"),
    [
        ([9.0, 3.0, 0.0, 3.0, 9.0], "identifiable"),
        ([9.0, 3.0, 0.0, 0.1, 0.2], "weakly identifiable"),
        ([0.2, 8.0, 0.0, 0.1, 0.2], "non-identifiable"),  # interior spike only
        ([0.2, 0.1, 0.0, 0.1, 0.2], "non-identifiable"),
    ],
)
def test_classify(nll: list[float], cls: str) -> None:
    assert idf.classify(pts(XS, nll), 0.0) == cls


def test_ci_interpolates_crossing() -> None:
    ci = idf.confidence_interval(pts(XS, [9.0, 1.0, 0.0, 1.0, 9.0]))
    assert ci[0] == pytest.approx(-1.0 - (1.92 - 1.0) / 8.0)
    assert ci[1] == pytest.approx(1.0 + (1.92 - 1.0) / 8.0)


def test_ci_skips_spike_and_hits_bounds() -> None:
    p = pts(XS, [0.2, 8.0, 0.0, 0.1, 0.2])
    assert idf.spikes(p) == [-1.0]
    assert idf.confidence_interval(p) == (-2.0, 2.0)
    assert idf.fold_width((-2.0, 2.0)) == pytest.approx(1e4)


def test_ci_uses_minimum_not_truth() -> None:
    """Offsets are relative to the best fit, not to the value at the truth."""
    ci = idf.confidence_interval(pts(XS, [14.0, 11.0, 10.0, 11.0, 14.0]))
    assert ci[0] == pytest.approx(-1.0 - (1.92 - 1.0) / 3.0)


def test_rescale_sigma() -> None:
    p = idf.rescale(pts(XS, [8.0, 2.0, 0.0, 2.0, 8.0]), 0.2, 0.4)
    assert [q.nll for q in p] == [2.0, 0.5, 0.0, 0.5, 2.0]
    assert idf.classify(p, 0.0) == "identifiable"
    assert idf.classify(idf.rescale(p, 0.4, 0.8), 0.0) == "non-identifiable"
