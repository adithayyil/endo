# pyright: basic
# SALib ships no type information; strict mode would only add noise in this module.
"""Global sensitivity analysis via SALib (phase 3): Morris screen, then Sobol.

Bounds: a parameter with a sourced range (``lo < hi`` in the parameter file) uses it.
Every other varied parameter gets ``[value / f, value * f]``, log-uniform, with the
fold factor ``f`` chosen by its basis (data / derived / model / guess) in the sens
config. That rule is an analysis convention, not a sourced fact, and is recorded in
every manifest. Proportions listed under ``unit_interval`` are clipped to ``(0, 1]``.

All outputs are hypotheses about the model, not about patients.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ode.params import ParamSet
from ode.rhs import FloatArray
from ode.spec import BASE_PARAMETERS


@dataclass(frozen=True, slots=True)
class Factor:
    name: str
    lo: float
    hi: float
    log: bool
    rule: str  # "sourced range" or "fold <f> (<basis>)"

    def unit_bounds(self) -> tuple[float, float]:
        if self.log:
            return math.log10(self.lo), math.log10(self.hi)
        return self.lo, self.hi

    def from_unit(self, u: FloatArray) -> FloatArray:
        return np.power(10.0, u) if self.log else u


@dataclass(frozen=True, slots=True)
class SensConfig:
    seed: int
    outputs: tuple[str, ...]
    exclude: frozenset[str]
    fold: Mapping[str, float]
    unit_interval: frozenset[str]
    morris_trajectories: int
    morris_levels: int
    sobol_n: int
    sobol_top: int
    sobol_always: tuple[str, ...]
    raw: Mapping[str, Any]


def load_config(path: Path) -> SensConfig:
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    s, m, so = raw["sens"], raw["morris"], raw["sobol"]
    return SensConfig(
        seed=int(s["seed"]),
        outputs=tuple(s["outputs"]),
        exclude=frozenset(s["exclude"]),
        fold={str(k): float(v) for k, v in s["fold"].items()},
        unit_interval=frozenset(s.get("unit_interval", [])),
        morris_trajectories=int(m["trajectories"]),
        morris_levels=int(m["levels"]),
        sobol_n=int(so["n"]),
        sobol_top=int(so["top"]),
        sobol_always=tuple(so["always"]),
        raw=raw,
    )


def factors(
    pset: ParamSet, cfg: SensConfig, names: Sequence[str] | None = None
) -> list[Factor]:
    """Factors for ``names`` (default: every base-model parameter not excluded)."""
    wanted = (
        list(names)
        if names is not None
        else [n for n in BASE_PARAMETERS if n not in cfg.exclude]
    )
    out: list[Factor] = []
    for n in wanted:
        p = pset[n]
        if p.lo < p.hi:
            out.append(
                Factor(n, p.lo, p.hi, log=p.lo > 0 and p.hi / p.lo >= 10,
                       rule="sourced range")
            )  # fmt: skip
            continue
        if p.basis not in cfg.fold:
            raise ValueError(f"{n}: no fold factor for basis {p.basis!r}")
        f = cfg.fold[p.basis]
        lo, hi = p.value / f, p.value * f
        if n in cfg.unit_interval:
            hi = min(hi, 1.0)
        out.append(Factor(n, lo, hi, log=True, rule=f"fold {f:g} ({p.basis})"))
    return out


def problem(fs: Sequence[Factor]) -> dict[str, Any]:
    return {
        "num_vars": len(fs),
        "names": [f.name for f in fs],
        "bounds": [list(f.unit_bounds()) for f in fs],
    }


def to_values(fs: Sequence[Factor], U: FloatArray) -> FloatArray:
    """Map SALib samples (log10 space for log factors) to parameter values."""
    return np.column_stack([f.from_unit(U[:, j]) for j, f in enumerate(fs)])


def morris_design(fs: Sequence[Factor], cfg: SensConfig) -> FloatArray:
    from SALib.sample import morris as morris_sample

    return morris_sample.sample(
        problem(fs),
        cfg.morris_trajectories,
        num_levels=cfg.morris_levels,
        seed=cfg.seed,
    )


def morris_analyze(
    fs: Sequence[Factor], cfg: SensConfig, U: FloatArray, y: FloatArray
) -> dict[str, FloatArray]:
    from SALib.analyze import morris

    res = morris.analyze(problem(fs), U, y, num_levels=cfg.morris_levels, seed=cfg.seed)
    return {
        k: np.asarray(res[k], dtype=np.float64)
        for k in ("mu", "mu_star", "sigma", "mu_star_conf")
    }


def sobol_design(fs: Sequence[Factor], cfg: SensConfig) -> FloatArray:
    from SALib.sample import sobol as sobol_sample

    return sobol_sample.sample(
        problem(fs), cfg.sobol_n, calc_second_order=False, seed=cfg.seed
    )


def sobol_analyze(
    fs: Sequence[Factor], cfg: SensConfig, y: FloatArray
) -> dict[str, FloatArray]:
    from SALib.analyze import sobol

    res = sobol.analyze(problem(fs), y, calc_second_order=False, seed=cfg.seed)
    return {
        k: np.asarray(res[k], dtype=np.float64)
        for k in ("S1", "S1_conf", "ST", "ST_conf")
    }


def screen(
    fs: Sequence[Factor], mu_star: Mapping[str, FloatArray], cfg: SensConfig
) -> list[str]:
    """Top factors by normalised mu* (max over outputs), plus ``sobol_always``."""
    names = [f.name for f in fs]
    score = np.zeros(len(names))
    for v in mu_star.values():
        m = float(np.nanmax(v))
        if m > 0:
            score = np.maximum(score, v / m)
    order = [names[i] for i in np.argsort(-score)]
    keep = list(dict.fromkeys([*order[: cfg.sobol_top], *cfg.sobol_always]))
    return [n for n in names if n in keep]
