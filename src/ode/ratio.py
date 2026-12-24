"""Per-donor ratio rule for rejecting reduced clearance, and donor-level power.

The model's onset criterion is ``growth < omega*(gamma*KA + (1-gamma)*M1) + deltaE``
(``repro.low_ea_criterion``). Rearranged, low EA holds iff

    R = (r_nk + r_mac) / g > 1,   r_nk = omega*gamma*KA,  r_mac = omega*(1-gamma)*M1,
                                  g = growth - deltaE  (net expansion without killers)

Three separate in vitro arms estimate the three rates for one donor:

- ``nk``  per-target killing rate by NK cells, scaled to the donor's peritoneal KA
- ``mac`` per-target killing rate by M1 macrophages, scaled to the donor's M1
- ``neither`` net expansion of targets with no killers. In the model, growth needs M2
  (``etaE*M2/(CM2+M2)``), so this arm must carry M2 support at the donor's level
  (co-culture or conditioned medium). A bare target-only culture has zero model
  growth. This is an assumption of the rule, flagged in the write-up.

Summing the two killing arms needs no gamma and no NK+M1 co-culture.

Error model (assumption, not sourced): each replicate estimates its arm's rate with
log-normal error of sd ``sigma``. A donor's rate is the geometric mean of ``n``
replicates. The ratio's lower bound uses the delta method:
``se(ln R) = sigma/sqrt(n) * sqrt(w_nk^2 + w_mac^2 + 1)``, ``w = r / (r_nk + r_mac)``.
Reduced clearance (Miller et al. hypothesis B2) is rejected for that donor when the
one-sided 95% lower bound of ``R`` is above 1.

Directions. *Reject* reduced clearance: one-sided 95% lower bound of R above 1.
*Confirm* it: one-sided 95% upper bound below 1. In the disease regime the numerator
is almost all M1 killing, so confirmation rests on the flagged ``mac`` arm. Dropping
the ``mac`` arm (nk-only) can only lower R: conservative for rejecting,
anti-conservative for confirming.

Calibration. ``kappa = omega_vivo / omega_dish`` per effector type; the dish reports
``r / kappa``. Group-differential kappa scales both killing arms of one group.

Donor layer. ``ln omega`` varies between donors with sd ``Spread.omega`` around the
group's value, and each donor's rates come from the model steady state at that omega
(``curve``), so densities move with omega. Optional independent log-normal donor
factors act on the NK density (r_nk), M1 density (r_mac), growth and natural death
(g = growth - deltaE). Donors whose net growth is <= 0 shrink without killers: they
enter the rank test (Mann-Whitney) with R = +inf; the t-test drops them. Their share
is ``nonpositive_growth``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats  # pyright: ignore[reportMissingTypeStubs]

from ode import repro
from ode.rhs import FloatArray

Z95 = 1.6448536269514722  # one-sided 95%


@dataclass(frozen=True, slots=True)
class Rates:
    r_nk: float
    r_mac: float
    g: float  # net growth, growth - deltaE

    @property
    def ratio(self) -> float:
        return (self.r_nk + self.r_mac) / self.g


def rates(values: Mapping[str, float]) -> Rates:
    """The three arm rates at the model's constant-influx state (the verdict state)."""
    pt = repro.run_point(values)
    s = dict(zip(repro.BASE_STATES, pt.const_median.tolist(), strict=True))
    w, gm = values["omega"], values["gamma"]
    c = pt.criterion
    return Rates(w * gm * s["KA"], w * (1 - gm) * s["M1"], c.growth - values["deltaE"])


def se_log_ratio(
    r_nk: FloatArray, r_mac: FloatArray, sigma: float, n: int, nk_only: bool = False
) -> FloatArray:
    if nk_only:
        return np.full_like(r_nk, sigma / math.sqrt(n) * math.sqrt(2.0))
    tot = r_nk + r_mac
    return sigma / math.sqrt(n) * np.sqrt((r_nk / tot) ** 2 + (r_mac / tot) ** 2 + 1)


def log_ratio(
    r_nk: FloatArray, r_mac: FloatArray, g: FloatArray, nk_only: bool = False
) -> FloatArray:
    return np.log(r_nk if nk_only else r_nk + r_mac) - np.log(g)


def lower_bound(
    r_nk: FloatArray,
    r_mac: FloatArray,
    g: FloatArray,
    sigma: float,
    n: int,
    nk_only: bool = False,
) -> FloatArray:
    """One-sided 95% lower bound of ln R from estimated rates (all > 0)."""
    se = se_log_ratio(r_nk, r_mac, sigma, n, nk_only)
    return log_ratio(r_nk, r_mac, g, nk_only) - Z95 * se


def upper_bound(
    r_nk: FloatArray,
    r_mac: FloatArray,
    g: FloatArray,
    sigma: float,
    n: int,
    nk_only: bool = False,
) -> FloatArray:
    """One-sided 95% upper bound of ln R."""
    se = se_log_ratio(r_nk, r_mac, sigma, n, nk_only)
    return log_ratio(r_nk, r_mac, g, nk_only) + Z95 * se


def _noisy(x: FloatArray, sd: float, rng: np.random.Generator) -> FloatArray:
    return x * np.exp(rng.normal(0.0, sd, size=x.shape))


def _estimate(
    true: tuple[FloatArray, FloatArray, FloatArray],
    sigma: float,
    n: int,
    rng: np.random.Generator,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Geometric means of n log-normal replicates per arm (exact: one normal draw)."""
    sd = sigma / math.sqrt(n)
    return (
        _noisy(true[0], sd, rng),
        _noisy(true[1], sd, rng),
        _noisy(true[2], sd, rng),
    )


def rule_power(
    r: Rates,
    sigma: float,
    n: int,
    direction: str = "reject",
    kappa_nk: float = 1.0,
    kappa_mac: float = 1.0,
    nk_only: bool = False,
    sims: int = 20_000,
    seed: int = 0,
) -> float:
    """P(the rule fires) for one donor: ``reject`` (LB > 1) or ``confirm`` (UB < 1).

    The dish reports killing rates divided by ``kappa_*``.
    """
    rng = np.random.default_rng(seed)
    true = (
        np.full(sims, r.r_nk / kappa_nk),
        np.full(sims, r.r_mac / kappa_mac),
        np.full(sims, r.g),
    )
    est = _estimate(true, sigma, n, rng)
    if direction == "reject":
        return float(np.mean(lower_bound(*est, sigma, n, nk_only) > 0))
    if direction == "confirm":
        return float(np.mean(upper_bound(*est, sigma, n, nk_only) < 0))
    raise ValueError("direction must be reject or confirm")


def reject_power(
    r: Rates, sigma: float, n: int, sims: int = 20_000, seed: int = 0
) -> float:
    """P(lower bound of R > 1) for one donor with true rates ``r``."""
    return rule_power(r, sigma, n, "reject", sims=sims, seed=seed)


def replicates_needed(
    r: Rates,
    sigma: float,
    power: float = 0.8,
    n_max: int = 200,
    seed: int = 0,
    direction: str = "reject",
    kappa_nk: float = 1.0,
    kappa_mac: float = 1.0,
    nk_only: bool = False,
) -> int | None:
    """Smallest replicates per arm giving ``power`` for the rule in ``direction``."""
    for n in range(1, n_max + 1):
        p = rule_power(r, sigma, n, direction, kappa_nk, kappa_mac, nk_only, seed=seed)
        if p >= power:
            return n
    return None


# ------------------------------------------------------------------- donor layer


@dataclass(frozen=True, slots=True)
class Curve:
    log_omega: FloatArray  # ln omega grid
    r_nk: FloatArray
    r_mac: FloatArray
    g: FloatArray  # net growth
    delta_e: float = 0.0  # natural death, so growth = g + delta_e

    def at(self, ln_omega: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Rates at each donor's omega (log-linear interpolation, clipped to grid)."""
        x = np.clip(ln_omega, self.log_omega[0], self.log_omega[-1])

        def f(v: FloatArray) -> FloatArray:
            return np.exp(np.interp(x, self.log_omega, np.log(v)))

        return f(self.r_nk), f(self.r_mac), f(self.g)


def curve(base: Mapping[str, float], log10_omegas: Sequence[float]) -> Curve:
    rs = [rates({**base, "omega": 10.0**lw}) for lw in log10_omegas]
    if any(r.g <= 0 for r in rs):
        raise ValueError("net growth <= 0 on the grid; the ratio is undefined there")
    return Curve(
        np.log(10.0) * np.asarray(log10_omegas, dtype=np.float64),
        np.array([r.r_nk for r in rs]),
        np.array([r.r_mac for r in rs]),
        np.array([r.g for r in rs]),
        float(base["deltaE"]),
    )


@dataclass(frozen=True, slots=True)
class Spread:
    """Between-donor sd (natural log) of each factor. Scenario values, not sourced."""

    omega: float = 0.0
    nk: float = 0.0  # NK (KA) density
    mac: float = 0.0  # M1 density
    growth: float = 0.0
    death: float = 0.0  # deltaE

    @classmethod
    def uniform(cls, sd: float) -> Spread:
        return cls(sd, sd, sd, sd, sd)


def _donors(
    c: Curve,
    mu: float,
    spread: Spread,
    shape: tuple[int, int],
    rng: np.random.Generator,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """True per-donor (r_nk, r_mac, g); g may be <= 0 when growth and death vary."""
    lw = mu + spread.omega * rng.normal(size=shape)
    r_nk, r_mac, g = c.at(lw)
    r_nk = _noisy(r_nk, spread.nk, rng)
    r_mac = _noisy(r_mac, spread.mac, rng)
    if spread.growth or spread.death:
        growth = _noisy(g + c.delta_e, spread.growth, rng)
        g = growth - _noisy(np.full(shape, c.delta_e), spread.death, rng)
    return r_nk, r_mac, g


def nonpositive_growth(
    c: Curve, mu: float, spread: Spread, sims: int = 200_000, seed: int = 0
) -> float:
    """Fraction of donors with net growth <= 0 (no ratio; dropped from the test)."""
    rng = np.random.default_rng(seed)
    return float(np.mean(_donors(c, mu, spread, (sims, 1), rng)[2] <= 0))


def mann_whitney_p(a: FloatArray, b: FloatArray) -> FloatArray:
    """Two-sided Mann-Whitney p-values row by row (normal approximation with tie
    correction, no continuity correction). Handles +inf as the largest value."""
    na, nb = a.shape[1], b.shape[1]
    n = na + nb
    x = np.concatenate([a, b], axis=1)
    ranks: FloatArray = np.asarray(
        stats.rankdata(x, axis=1),  # pyright: ignore[reportUnknownMemberType]
        dtype=np.float64,
    )
    u = ranks[:, :na].sum(axis=1) - na * (na + 1) / 2
    xs = np.sort(x, axis=1)
    # tie correction: sum over tie groups of (t^3 - t)
    tie = np.zeros(x.shape[0])
    for row in range(x.shape[0]):
        _, counts = np.unique(xs[row], return_counts=True)
        tie[row] = float(np.sum(counts.astype(np.float64) ** 3 - counts))
    var = na * nb / 12.0 * ((n + 1) - tie / (n * (n - 1)))
    z = (u - na * nb / 2.0) / np.sqrt(np.maximum(var, 1e-300))
    out: FloatArray = 2.0 * np.asarray(
        stats.norm.sf(np.abs(z)),  # pyright: ignore[reportUnknownMemberType]
        dtype=np.float64,
    )
    return out


def group_power(
    c: Curve,
    ln_omega_a: float,
    ln_omega_b: float,
    tau: float | Spread,
    sigma: float,
    n_rep: int,
    donors: int,
    sims: int = 4000,
    seed: int = 0,
    alpha: float = 0.05,
    kappa_a: float = 1.0,
    kappa_b: float = 1.0,
    test: str = "welch",
) -> float:
    """Power of a two-sided test on per-donor ln R between two groups.

    ``tau`` is the omega sd alone, or a full ``Spread``. ``kappa_*`` miscalibrates
    both killing arms of one group (group-differential calibration).
    ``test``: ``welch`` (t-test; donors with net growth <= 0 dropped) or
    ``mannwhitney`` (rank test; those donors kept with R = +inf).
    """
    spread = tau if isinstance(tau, Spread) else Spread(omega=tau)
    rng = np.random.default_rng(seed)

    def group(mu: float, kappa: float) -> FloatArray:
        r_nk, r_mac, g = _donors(c, mu, spread, (sims, donors), rng)
        ok = g > 0
        g = np.where(ok, g, 1.0)
        est = _estimate((r_nk / kappa, r_mac / kappa, g), sigma, n_rep, rng)
        no_ratio = np.inf if test == "mannwhitney" else np.nan
        return np.where(ok, np.log(est[0] + est[1]) - np.log(est[2]), no_ratio)

    a, b = group(ln_omega_a, kappa_a), group(ln_omega_b, kappa_b)
    p: FloatArray
    if test == "welch":
        res: Any = stats.ttest_ind(  # pyright: ignore[reportUnknownMemberType]
            a, b, axis=1, equal_var=False, nan_policy="omit"
        )
        p = np.asarray(res.pvalue, dtype=np.float64)
    elif test == "mannwhitney":
        p = mann_whitney_p(a, b)
    else:
        raise ValueError("test must be welch or mannwhitney")
    return float(np.mean(np.nan_to_num(p, nan=1.0) < alpha))


def donors_needed(
    c: Curve,
    ln_omega_a: float,
    ln_omega_b: float,
    tau: float | Spread,
    sigma: float,
    n_rep: int,
    power: float = 0.8,
    d_max: int = 1000,
    seed: int = 0,
    test: str = "welch",
    kappa_b: float = 1.0,
) -> int | None:
    """Smallest donors per group reaching ``power`` (bisection; power ~ monotone).

    ``kappa_b`` divides group b's killing, so ``ln_omega_a == ln_omega_b`` with
    ``kappa_b = f`` powers for an f-fold contrast in R.
    """

    def pw(d: int) -> float:
        return group_power(
            c, ln_omega_a, ln_omega_b, tau, sigma, n_rep, d,
            seed=seed, test=test, kappa_b=kappa_b,
        )  # fmt: skip

    lo, hi = 2, 2
    while pw(hi) < power:
        lo, hi = hi, hi * 2
        if hi > d_max:
            return None
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if pw(mid) >= power else (mid + 1, hi)
    return hi


def min_detectable_fold(
    c: Curve,
    ln_omega: float,
    tau: float | Spread,
    sigma: float,
    n_rep: int,
    donors: int,
    power: float = 0.8,
    test: str = "welch",
    f_max: float = 100.0,
    seed: int = 0,
) -> float | None:
    """Smallest fold f (patients' R = controls' R / f) the two-sided test detects
    with ``power`` at ``donors`` per group; controls drawn around ``ln_omega``.

    The contrast is applied to both killing arms, so it is a pure shift of ln R.
    Bisection in log f with common random numbers (fixed seed).
    """

    def pw(f: float) -> float:
        return group_power(
            c, ln_omega, ln_omega, tau, sigma, n_rep, donors,
            seed=seed, kappa_b=f, test=test,
        )  # fmt: skip

    if pw(f_max) < power:
        return None
    lo, hi = 1.0, f_max
    for _ in range(18):
        mid = math.sqrt(lo * hi)
        lo, hi = (lo, mid) if pw(mid) >= power else (mid, hi)
    return hi
