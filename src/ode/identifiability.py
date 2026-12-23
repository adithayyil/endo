"""Practical identifiability by profile likelihood on synthetic data (phase 3).

The paper fits no parameters to data (only the shedding curve to menstrual volume),
so, as ARCH.md plans, this is a synthetic-data recovery study: generate observations
from the model at known parameters, then ask how well they pin each parameter down.

Observation model (assumptions, recorded in every manifest):
- observed states at given times of the cyclic run (cycle days of one cycle)
- log-normal measurement error with sd ``sigma`` on the natural-log scale, applied to
  noise-free data (the "expected" profile, standard for practical identifiability)
- 95% pointwise threshold: delta negative log-likelihood = chi2(0.95, 1) / 2 = 1.92

A parameter is identifiable if its profile crosses the threshold on both sides within
its bounds, weakly identifiable if on one side only, non-identifiable if neither.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any, cast

import numpy as np
from scipy.optimize import least_squares  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]

from ode.design import Arm, readouts
from ode.repro import SWEEP, as_state, initial_state, model_variant
from ode.rhs import FloatArray
from ode.solve import SolverConfig, solve
from ode.spec import BASE_STATES

log = logging.getLogger(__name__)

THRESHOLD = 1.92  # chi2(0.95, df=1) / 2
_FLOOR = 1e-6
# Tighter than the sweep protocol: finite-difference gradients need smooth outputs.
FIT_SOLVER = SolverConfig(method="LSODA", rtol=1e-9, atol=1e-8)


@dataclass(frozen=True, slots=True)
class Observation:
    states: tuple[str, ...]
    times: tuple[float, ...]  # in the cyclic run (days)
    sigma: float  # sd of log measurement error


def simulate(
    values: Mapping[str, float],
    obs: Observation,
    variant: str = "base",
    solver: SolverConfig = FIT_SOLVER,
) -> FloatArray:
    """log of observed states, shape (len(times), len(states)); NaN if a solve fails."""
    p = replace(SWEEP, solver=solver)
    const = solve(
        model_variant(variant, False),
        initial_state(values),
        values,
        (0.0, p.t_end_const),
        t_eval=np.arange(0.0, p.t_end_const + p.dt / 2, p.dt),
        config=p.solver,
    )
    seed = np.median(const.y[:, const.t >= p.t_const_min_eval], axis=1)
    t_end = max(obs.times) + 1.0
    cyc = solve(
        model_variant(variant, True),
        as_state(seed),
        values,
        (0.0, t_end),
        t_eval=np.array(obs.times),
        config=p.solver,
    )
    if not (const.success and cyc.success) or cyc.y.shape[1] != len(obs.times):
        return np.full((len(obs.times), len(obs.states)), np.nan)
    idx = [BASE_STATES.index(s) for s in obs.states]
    return np.log(np.maximum(cyc.y[idx].T, _FLOOR))


@dataclass(frozen=True, slots=True)
class Problem:
    names: tuple[str, ...]  # estimated parameters (log10 scale)
    lo: FloatArray  # log10 bounds
    hi: FloatArray
    base: Mapping[str, float]
    obs: Observation
    data: FloatArray  # log observations
    variant: str = "base"  # model variant, see ode.repro.VARIANTS
    assays: tuple[Arm, ...] = ()  # in vitro arms, see ode.design
    assay_data: FloatArray = field(default_factory=lambda: np.zeros(0))

    def values(self, theta: FloatArray, fixed: Mapping[str, float]) -> dict[str, float]:
        v = dict(self.base)
        v.update({n: 10.0 ** float(x) for n, x in zip(self.names, theta, strict=True)})
        v.update(fixed)
        return v


def residuals(
    free: FloatArray,
    prob: Problem,
    free_idx: Sequence[int],
    fixed_theta: FloatArray,
) -> FloatArray:
    theta = fixed_theta.copy()
    theta[list(free_idx)] = free
    values = prob.values(theta, {})
    sim = simulate(values, prob.obs, prob.variant)
    r = ((sim - prob.data) / prob.obs.sigma).ravel()
    if prob.assays:
        ra = (readouts(prob.assays, values) - prob.assay_data) / prob.obs.sigma
        r = np.concatenate([r, ra])
    return np.nan_to_num(r, nan=1e3)


def nll(r: FloatArray) -> float:
    return 0.5 * float(np.sum(r**2))


@dataclass(frozen=True, slots=True)
class ProfilePoint:
    x: float  # log10 value of the profiled parameter
    nll: float
    theta: FloatArray  # full log10 parameter vector at the optimum
    nfev: int


def _fit_point(args: tuple[Problem, int, float, FloatArray]) -> ProfilePoint:
    prob, j, x, start = args
    free_idx = [i for i in range(len(prob.names)) if i != j]
    theta0 = start.copy()
    theta0[j] = x
    if not free_idx:
        r = residuals(np.array([]), prob, [], theta0)
        return ProfilePoint(x, nll(r), theta0, 1)
    res = cast(
        Any,
        least_squares(
            residuals,
            theta0[free_idx],
            args=(prob, free_idx, theta0),
            bounds=(prob.lo[free_idx], prob.hi[free_idx]),
            diff_step=1e-3,
            x_scale=1.0,
            max_nfev=60 * (len(free_idx) + 1),
        ),
    )
    theta = theta0.copy()
    theta[free_idx] = np.asarray(res.x, dtype=np.float64)
    fun = np.asarray(res.fun, dtype=np.float64)
    return ProfilePoint(x, nll(fun), theta, int(res.nfev))


def profile(
    prob: Problem, j: int, truth: FloatArray, n_points: int, workers: int = 1
) -> list[ProfilePoint]:
    """Profile parameter ``j`` over its bounds and its true value, refitting the rest.

    Every point starts from the truth for the other parameters; with noise-free data
    that is the best available start and keeps points independent (parallelisable).
    """
    grid = np.linspace(float(prob.lo[j]), float(prob.hi[j]), n_points)
    xs = np.unique(np.concatenate([grid, np.array([float(truth[j])])]))
    args = [(prob, j, float(x), truth) for x in xs]
    if workers <= 1:
        return [_fit_point(a) for a in args]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_fit_point, args))


def _profile_arrays(points: Sequence[ProfilePoint]) -> tuple[FloatArray, FloatArray]:
    ordered = sorted(points, key=lambda p: p.x)
    xs = np.array([p.x for p in ordered], dtype=np.float64)
    d = np.array([p.nll for p in ordered], dtype=np.float64)
    return xs, d - d.min()


def classify(points: Sequence[ProfilePoint], truth_x: float) -> str:
    """A side counts as constrained only if the profile is above the threshold at
    that bound. Isolated interior spikes (e.g. a fit that lands on the other branch
    of a bistable region) do not count; see :func:`spikes`."""
    xs, d = _profile_arrays(points)
    left = bool(xs[0] < truth_x and d[0] > THRESHOLD)
    right = bool(xs[-1] > truth_x and d[-1] > THRESHOLD)
    if left and right:
        return "identifiable"
    if left or right:
        return "weakly identifiable"
    return "non-identifiable"


def spikes(points: Sequence[ProfilePoint]) -> list[float]:
    """Interior points above the threshold whose neighbours on both sides are below."""
    xs, d = _profile_arrays(points)
    return [
        float(xs[i])
        for i in range(1, len(xs) - 1)
        if d[i] > THRESHOLD and d[i - 1] <= THRESHOLD and d[i + 1] <= THRESHOLD
    ]


def confidence_interval(points: Sequence[ProfilePoint]) -> tuple[float, float]:
    """log10 interval around the best fit where delta nll <= threshold.

    Walks outward from the minimum, skipping isolated spikes, and interpolates
    linearly where the profile crosses the threshold; the grid bound if it never does.
    """
    xs, d = _profile_arrays(points)
    spike = set(spikes(points))
    k = int(np.argmin(d))

    def walk(step: int) -> float:
        i = k
        while 0 <= i + step < len(xs):
            j = i + step
            if d[j] > THRESHOLD and float(xs[j]) not in spike:
                f = (THRESHOLD - d[i]) / (d[j] - d[i])
                return float(xs[i] + f * (xs[j] - xs[i]))
            i = j
        return float(xs[i])

    return walk(-1), walk(+1)


def rescale(
    points: Sequence[ProfilePoint], sigma_from: float, sigma_to: float
) -> list[ProfilePoint]:
    """Profiles at another error level, without refitting.

    With noise-free data the least-squares optimum at every profile point does not
    depend on sigma (it only scales the objective), so nll scales exactly as
    (sigma_from / sigma_to) ** 2.
    """
    k = (sigma_from / sigma_to) ** 2
    return [replace(p, nll=p.nll * k) for p in points]


def fold_width(ci: tuple[float, float]) -> float:
    """Width of the confidence interval as a multiplicative factor."""
    return math.pow(10.0, ci[1] - ci[0])


def random_starts(
    prob: Problem, j: int, x: float, truth: FloatArray, n: int, seed: int
) -> list[FloatArray]:
    """``n`` start vectors with parameter ``j`` fixed at ``x`` and every other
    parameter drawn log-uniformly within its bounds (seeded, reproducible)."""
    rng = np.random.default_rng(seed)
    out: list[FloatArray] = []
    for _ in range(n):
        th = prob.lo + (prob.hi - prob.lo) * rng.random(len(truth))
        th[j] = x
        out.append(th)
    return out


def multistart_point(
    prob: Problem,
    j: int,
    x: float,
    truth: FloatArray,
    n_starts: int,
    seed: int,
    workers: int = 1,
) -> list[ProfilePoint]:
    """All local optima at one profile point, from ``n_starts`` random starts."""
    args = [(prob, j, x, s) for s in random_starts(prob, j, x, truth, n_starts, seed)]
    if workers <= 1:
        return [_fit_point(a) for a in args]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_fit_point, args))


# Much tighter than FIT_SOLVER: finite-difference sensitivities for rank tests.
STRUCT_SOLVER = SolverConfig(method="LSODA", rtol=1e-12, atol=1e-12)


def sensitivity_matrix(prob: Problem, theta: FloatArray, h: float = 1e-3) -> FloatArray:
    """d log(observation) / d log10(parameter) at ``theta``, noise-free, central
    differences, in vivo observations followed by assay readouts."""

    def obs(th: FloatArray) -> FloatArray:
        v = prob.values(th, {})
        y = simulate(v, prob.obs, prob.variant, STRUCT_SOLVER).ravel()
        if prob.assays:
            y = np.concatenate([y, readouts(prob.assays, v)])
        return y

    cols: list[FloatArray] = []
    for j in range(len(theta)):
        up, dn = theta.copy(), theta.copy()
        up[j] += h
        dn[j] -= h
        cols.append((obs(up) - obs(dn)) / (2 * h))
    return np.column_stack(cols)
