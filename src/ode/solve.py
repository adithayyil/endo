"""Thin wrapper around :func:`scipy.integrate.solve_ivp` with a stiff default."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal, cast

import numpy as np
from scipy.integrate import solve_ivp  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]

from ode.rhs import CompiledRhs, FloatArray

log = logging.getLogger(__name__)

Method = Literal["BDF", "Radau", "LSODA"]


@dataclass(frozen=True, slots=True)
class SolverConfig:
    """Solver settings. Recorded in every manifest.

    These are numerical settings, not model parameters. Experiments should set them
    explicitly in their config toml; the defaults only exist for quick local runs.
    """

    method: Method = "BDF"
    rtol: float = 1e-8
    atol: float = 1e-10
    max_step: float = math.inf

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Trajectory:
    t: FloatArray
    y: FloatArray  # shape (n_states, n_times)
    states: tuple[str, ...]
    success: bool
    message: str
    nfev: int

    def final(self) -> dict[str, float]:
        return {s: float(self.y[i, -1]) for i, s in enumerate(self.states)}


def solve(
    rhs: CompiledRhs,
    y0: Mapping[str, float],
    params: Mapping[str, float],
    t_span: tuple[float, float],
    *,
    t_eval: FloatArray | None = None,
    config: SolverConfig | None = None,
) -> Trajectory:
    cfg = config or SolverConfig()
    states = rhs.spec.states
    missing = [s for s in states if s not in y0]
    if missing:
        raise KeyError(f"missing initial conditions: {', '.join(missing)}")
    y0_vec = np.array([y0[s] for s in states], dtype=np.float64)
    p_vec = rhs.param_vector(params)

    def f(t: float, y: FloatArray) -> FloatArray:
        return rhs.fn(t, y, p_vec)

    res = cast(
        Any,
        solve_ivp(
            f,
            t_span,
            y0_vec,
            method=cfg.method,
            t_eval=t_eval,
            rtol=cfg.rtol,
            atol=cfg.atol,
            max_step=cfg.max_step,
        ),
    )
    if not res.success:
        log.warning("solve_ivp failed for %s: %s", rhs.spec.name, res.message)
    return Trajectory(
        t=np.asarray(res.t, dtype=np.float64),
        y=np.asarray(res.y, dtype=np.float64),
        states=states,
        success=bool(res.success),
        message=str(res.message),
        nfev=int(res.nfev),
    )
