"""Reproduce the Miller et al. 2025 results with the upstream simulation protocol.

Protocol constants come from upstream ``matlab_code/script_parameter_sweep.m`` and
``script_example_systems.m`` (zenodo 15353771, v1.0):

- constant-influx run from ``y0`` to t = 5000 on a 0.5-day grid
- sweep: median of the constant run over t >= 2000 seeds the cyclic run
  (examples: median over the whole constant run)
- cyclic run for 14 cycles (sweep) or 39 cycles (examples); sweep metrics over
  cycles 10 to 13, i.e. 280 <= t < 364
- "low EA" (disease-free) criterion from ``fn_determine_condition_satisfied.m``

Upstream uses matlab ``ode15s`` with RelTol = AbsTol = 1e-6. Here the default is
scipy LSODA at the same tolerances; BDF and Radau agree to 3 significant figures on
the default point and are about 5x slower.

All outputs are hypotheses, not clinical predictions.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
from blake3 import blake3

from ode.params import ParamSet
from ode.rhs import CompiledRhs, FloatArray, compile_rhs
from ode.solve import SolverConfig, solve
from ode.spec import BASE_STATES, INITIAL_CONDITION_PARAMS, base_model

log = logging.getLogger(__name__)

CYCLE = 28.0


def _default_solver() -> SolverConfig:
    return SolverConfig(method="LSODA", rtol=1e-6, atol=1e-6)


@dataclass(frozen=True, slots=True)
class Protocol:
    t_end_const: float = 5e3
    dt: float = 0.5
    t_const_min_eval: float = 2e3  # sweep only; examples use the whole run
    t_end_cyclic: float = 14 * CYCLE
    window: tuple[float, float] = (10 * CYCLE, 13 * CYCLE)
    solver: SolverConfig = field(default_factory=_default_solver)


SWEEP = Protocol()
EXAMPLES = Protocol(t_const_min_eval=0.0, t_end_cyclic=3 * 13 * CYCLE)


@cache
def _model(cyclic: bool) -> CompiledRhs:
    return compile_rhs(base_model(cyclic=cyclic))


def values_for(
    pset: ParamSet, overrides: Mapping[str, float] | None = None
) -> dict[str, float]:
    """All parameter values needed by the cyclic model (a superset of constant)."""
    vals = pset.values(_model(True).spec.parameters)
    vals.update(overrides or {})
    return vals


def initial_state(values: Mapping[str, float]) -> dict[str, float]:
    return {s: values[p] for s, p in INITIAL_CONDITION_PARAMS.items()}


@dataclass(frozen=True, slots=True)
class Criterion:
    low_ea: bool
    growth: float
    clearance: float


def low_ea_criterion(
    state: Mapping[str, float], values: Mapping[str, float]
) -> Criterion:
    """``fn_determine_condition_satisfied.m``: low EA iff growth < clearance."""
    growth = values["etaE"] * state["M2"] / (values["CM2"] + state["M2"])
    clearance = (
        values["omega"]
        * (values["gamma"] * state["KA"] + (1 - values["gamma"]) * state["M1"])
        + values["deltaE"]
    )
    return Criterion(low_ea=growth < clearance, growth=growth, clearance=clearance)


def _grid(t_end: float, dt: float) -> FloatArray:
    return np.arange(0.0, t_end + dt / 2, dt)


def _as_state(vec: FloatArray) -> dict[str, float]:
    return {s: float(v) for s, v in zip(BASE_STATES, vec.tolist(), strict=True)}


@dataclass(frozen=True, slots=True)
class PointResult:
    const_median: FloatArray  # (8,)
    criterion: Criterion
    cyc_mean: FloatArray  # (8,) over the window
    cyc_median: FloatArray
    cyc_final: FloatArray
    success: bool


def run_point(values: Mapping[str, float], protocol: Protocol = SWEEP) -> PointResult:
    """One sweep point: constant run, median, criterion, then cyclic run and metrics."""
    p = protocol
    const = solve(
        _model(False),
        initial_state(values),
        values,
        (0.0, p.t_end_const),
        t_eval=_grid(p.t_end_const, p.dt),
        config=p.solver,
    )
    med = np.median(const.y[:, const.t >= p.t_const_min_eval], axis=1)
    crit = low_ea_criterion(_as_state(med), values)
    cyc = solve(
        _model(True),
        _as_state(med),
        values,
        (0.0, p.t_end_cyclic),
        t_eval=_grid(p.t_end_cyclic, p.dt),
        config=p.solver,
    )
    lo, hi = p.window
    win = cyc.y[:, (cyc.t >= lo) & (cyc.t < hi)]
    nan = np.full(len(BASE_STATES), np.nan)
    ok = const.success and cyc.success and win.shape[1] > 0
    return PointResult(
        const_median=med,
        criterion=crit,
        cyc_mean=win.mean(axis=1) if ok else nan,
        cyc_median=np.median(win, axis=1) if ok else nan,
        cyc_final=win[:, -1] if ok else nan,
        success=ok,
    )


@dataclass(frozen=True, slots=True)
class Timeseries:
    label: str
    overrides: Mapping[str, float]
    t: FloatArray
    y: FloatArray  # (8, n)
    seed_state: FloatArray


def run_timeseries(
    pset: ParamSet,
    overrides: Mapping[str, float],
    label: str,
    protocol: Protocol = EXAMPLES,
) -> Timeseries:
    """``solve_system`` in script_example_systems.m: cyclic trajectory after warm-up."""
    values = values_for(pset, overrides)
    p = protocol
    const = solve(
        _model(False),
        initial_state(values),
        values,
        (0.0, p.t_end_const),
        t_eval=_grid(p.t_end_const, p.dt),
        config=p.solver,
    )
    seed = np.median(const.y[:, const.t >= p.t_const_min_eval], axis=1)
    cyc = solve(
        _model(True),
        _as_state(seed),
        values,
        (0.0, p.t_end_cyclic),
        t_eval=_grid(p.t_end_cyclic, p.dt),
        config=p.solver,
    )
    return Timeseries(
        label=label, overrides=dict(overrides), t=cyc.t, y=cyc.y, seed_state=seed
    )


# Example parameter sets from script_example_systems.m.
ATTACHMENT_EXAMPLES: dict[str, dict[str, float]] = {
    "no attachment": {"rho0": 0.1, "omega": 1e-4, "beta1": 1e-5},
    "transient attachment": {"rho0": 0.1, "omega": 1e-5, "beta1": 1e-6},
    "sustained attachment": {"rho0": 0.1, "omega": 10**-5.7, "beta1": 1e-6},
}
RHO0_SWEEP: tuple[float, ...] = (0.0, 0.005, 0.01, 0.05, 0.1, 0.2)


# ---------------------------------------------------------------------------- sweep


@dataclass(frozen=True, slots=True)
class SweepGrid:
    log10_omega: FloatArray  # (n_omega,)
    log10_beta1: FloatArray  # (n_beta1,)
    rho0: tuple[float, ...]


def upstream_grid(n: int = 101, rho0: Sequence[float] = (0.01, 0.1, 0.2)) -> SweepGrid:
    """script_parameter_sweep.m: log10 omega in [-6, -4], log10 beta1 in [-7, -5]."""
    return SweepGrid(
        log10_omega=np.linspace(-6.0, -4.0, n),
        log10_beta1=np.linspace(-7.0, -5.0, n),
        rho0=tuple(rho0),
    )


def _sweep_task(
    args: tuple[dict[str, float], list[tuple[float, float, float]], Protocol],
) -> list[Row]:
    base, points, protocol = args
    out: list[tuple[FloatArray, bool, float, float, FloatArray, bool]] = []
    for rho0, lw, lb in points:
        vals = {**base, "rho0": rho0, "omega": 10.0**lw, "beta1": 10.0**lb}
        r = run_point(vals, protocol)
        c = r.criterion
        out.append(
            (r.const_median, c.low_ea, c.growth, c.clearance, r.cyc_mean, r.success)
        )
    return out


def _chunks[T](items: Sequence[T], size: int) -> Iterable[list[T]]:
    for i in range(0, len(items), size):
        yield list(items[i : i + size])


Row = tuple[FloatArray, bool, float, float, FloatArray, bool]
_ROW_FIELDS = ("const_median", "low_ea", "growth", "clearance", "cyc_mean", "success")


def sweep_points(grid: SweepGrid) -> list[tuple[float, float, float]]:
    """(rho0, log10 omega, log10 beta1) in row-major order of the result arrays."""
    return [
        (r, float(w), float(b))
        for r in grid.rho0
        for w in grid.log10_omega
        for b in grid.log10_beta1
    ]


def _assemble(grid: SweepGrid, rows: Sequence[Row]) -> dict[str, np.ndarray[Any, Any]]:
    shape = (len(grid.rho0), len(grid.log10_omega), len(grid.log10_beta1))
    if len(rows) != math.prod(shape):
        raise ValueError(f"expected {math.prod(shape)} rows, got {len(rows)}")
    n_s = len(BASE_STATES)
    return {
        "log10_omega": grid.log10_omega,
        "log10_beta1": grid.log10_beta1,
        "rho0": np.array(grid.rho0),
        "const_median": np.array([r[0] for r in rows]).reshape(*shape, n_s),
        "low_ea": np.array([r[1] for r in rows]).reshape(shape),
        "growth": np.array([r[2] for r in rows]).reshape(shape),
        "clearance": np.array([r[3] for r in rows]).reshape(shape),
        "cyc_mean": np.array([r[4] for r in rows]).reshape(*shape, n_s),
        "success": np.array([r[5] for r in rows]).reshape(shape),
        "states": np.array(BASE_STATES),
    }


def run_sweep(
    pset: ParamSet,
    grid: SweepGrid,
    protocol: Protocol = SWEEP,
    workers: int | None = None,
    chunk: int = 64,
    overrides: Mapping[str, float] | None = None,
) -> dict[str, np.ndarray[Any, Any]]:
    """Run the grid locally. Arrays: (n_rho0, n_omega, n_beta1, ...)."""
    base = values_for(pset, overrides)
    pts = sweep_points(grid)
    tasks = [(base, c, protocol) for c in _chunks(pts, chunk)]
    rows: list[Row] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, res in enumerate(pool.map(_sweep_task, tasks)):
            rows.extend(res)
            if (i + 1) % max(1, len(tasks) // 10) == 0:
                log.info("sweep %d/%d points", len(rows), len(pts))
    return _assemble(grid, rows)


# Chunked form for slurm array tasks: one chunk per task, merged by collect_sweep.


def n_sweep_chunks(grid: SweepGrid, chunk_size: int) -> int:
    return math.ceil(len(sweep_points(grid)) / chunk_size)


def sweep_key(
    pset: ParamSet,
    grid: SweepGrid,
    chunk_size: int,
    overrides: Mapping[str, float] | None = None,
) -> str:
    """Hash of everything that determines a chunk's numbers, so stale chunks of a
    different grid, chunking, parameter file or override set are never reused."""
    payload = {
        "omega": grid.log10_omega.tolist(),
        "beta1": grid.log10_beta1.tolist(),
        "rho0": list(grid.rho0),
        "chunk_size": chunk_size,
        "values": dict(sorted(values_for(pset, overrides).items())),
        "protocol": repr(SWEEP),
    }
    return blake3(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def sweep_chunk_path(out_dir: Path, key: str, idx: int) -> Path:
    return out_dir / "chunks" / key / f"chunk-{idx:05d}.npz"


def run_sweep_chunk(
    pset: ParamSet,
    grid: SweepGrid,
    idx: int,
    chunk_size: int,
    out_dir: Path,
    protocol: Protocol = SWEEP,
    workers: int = 1,
    overrides: Mapping[str, float] | None = None,
) -> Path:
    """Compute chunk ``idx`` of the grid and write it atomically. Idempotent.

    Chunks live under a :func:`sweep_key` subdirectory.

    ``workers > 1`` spreads the chunk over a local process pool (one slurm task
    with several cpus).
    """
    target = sweep_chunk_path(
        out_dir, sweep_key(pset, grid, chunk_size, overrides), idx
    )
    if target.exists():
        log.info("chunk %d already done: %s", idx, target)
        return target
    pts = sweep_points(grid)[idx * chunk_size : (idx + 1) * chunk_size]
    if not pts:
        raise IndexError(f"chunk {idx} is past the end of the grid")
    base = values_for(pset, overrides)
    if workers <= 1:
        rows = _sweep_task((base, pts, protocol))
    else:
        sub = max(1, math.ceil(len(pts) / (4 * workers)))
        tasks = [(base, c, protocol) for c in _chunks(pts, sub)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = [r for res in pool.map(_sweep_task, tasks) for r in res]
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp.npz")
    payload: dict[str, Any] = {
        f: np.array([r[k] for r in rows]) for k, f in enumerate(_ROW_FIELDS)
    }
    np.savez(tmp, **payload)
    tmp.replace(target)
    return target


def missing_sweep_chunks(out_dir: Path, key: str, n_chunks: int) -> list[int]:
    return [
        i for i in range(n_chunks) if not sweep_chunk_path(out_dir, key, i).exists()
    ]


def collect_sweep(
    pset: ParamSet,
    grid: SweepGrid,
    chunk_size: int,
    out_dir: Path,
    overrides: Mapping[str, float] | None = None,
) -> dict[str, np.ndarray[Any, Any]]:
    n = n_sweep_chunks(grid, chunk_size)
    key = sweep_key(pset, grid, chunk_size, overrides)
    missing = missing_sweep_chunks(out_dir, key, n)
    if missing:
        raise FileNotFoundError(f"{len(missing)} chunks missing, first: {missing[:10]}")
    rows: list[Row] = []
    for i in range(n):
        with np.load(sweep_chunk_path(out_dir, key, i)) as d:
            cols = [d[f] for f in _ROW_FIELDS]
            for k in range(len(cols[0])):
                rows.append(
                    (cols[0][k], bool(cols[1][k]), float(cols[2][k]),
                     float(cols[3][k]), cols[4][k], bool(cols[5][k]))
                )  # fmt: skip
    return _assemble(grid, rows)


# ----------------------------------------------------------------------- hysteresis


@dataclass(frozen=True, slots=True)
class Branch:
    direction: str  # "up" or "down"
    log10_param: FloatArray
    state: FloatArray  # (n, 8) steady state reached at each step
    residual: FloatArray  # max |dy/dt| / max(|y|, 1) at the end of each step
    low_ea: np.ndarray[Any, np.dtype[np.bool_]]


def steady_state_sweep(
    pset: ParamSet,
    param: str,
    log10_values: Sequence[float],
    overrides: Mapping[str, float] | None = None,
    t_settle: float = 5e3,
    solver: SolverConfig | None = None,
) -> tuple[Branch, Branch]:
    """Natural-parameter continuation by warm starts in the constant-influx system.

    Sweep ``param`` up, then back down, starting each step from the previous step's
    end state. A gap between the two branches over the same parameter range is
    hysteresis. This is a numerical check, not a bifurcation analysis: it finds stable
    states only, and a branch can jump before the true fold.
    """
    cfg = solver or _default_solver()
    rhs = _model(False)
    vals = values_for(pset, overrides)
    p_vec_names = rhs.spec.parameters

    def branch(direction: str, xs: Sequence[float], start: dict[str, float]) -> Branch:
        state = start
        states: list[FloatArray] = []
        resid: list[float] = []
        lows: list[bool] = []
        for x in xs:
            v = {**vals, param: 10.0**x}
            traj = solve(rhs, state, v, (0.0, t_settle), config=cfg)
            end = traj.y[:, -1]
            pv = np.array([v[n] for n in p_vec_names])
            dy = rhs.fn(t_settle, end, pv)
            resid.append(float(np.max(np.abs(dy) / np.maximum(np.abs(end), 1.0))))
            state = _as_state(end)
            lows.append(low_ea_criterion(state, v).low_ea)
            states.append(end)
        return Branch(
            direction=direction,
            log10_param=np.array(xs, dtype=np.float64),
            state=np.array(states),
            residual=np.array(resid),
            low_ea=np.array(lows, dtype=np.bool_),
        )

    xs = list(log10_values)
    up = branch("up", xs, initial_state(vals))
    down = branch("down", xs[::-1], _as_state(up.state[-1]))
    return up, down


def hysteresis_width(
    up: Branch, down: Branch, state: str = "EA", rtol: float = 0.1
) -> float:
    """Width (log10 units) of the range where the branches disagree on ``state``."""
    i = BASE_STATES.index(state)
    d_rev = down.state[::-1, i]
    u = up.state[:, i]
    differ = np.abs(u - d_rev) > rtol * np.maximum(
        np.maximum(np.abs(u), np.abs(d_rev)), 1e-12
    )
    if not differ.any():
        return 0.0
    xs = up.log10_param[differ]
    step = float(np.median(np.diff(up.log10_param))) if len(up.log10_param) > 1 else 0.0
    return float(xs.max() - xs.min()) + abs(step)


def with_solver(protocol: Protocol, solver: SolverConfig) -> Protocol:
    return replace(protocol, solver=solver)


def model(cyclic: bool) -> CompiledRhs:
    """The compiled constant (``False``) or cyclic (``True``) influx model, cached."""
    return _model(cyclic)


VARIANTS = ("base", "toy_omega_cycle")


@cache
def model_variant(variant: str, cyclic: bool) -> CompiledRhs:
    """Base model or a phase 4 extension of it.

    Extensions here only modulate the cyclic system; their cycle average is zero, so
    the constant-influx surrogate stays the base model.
    """
    if variant == "base" or not cyclic:
        if variant not in VARIANTS:
            raise ValueError(f"unknown model variant {variant!r}")
        return _model(cyclic)
    if variant == "toy_omega_cycle":
        from ode.extensions.hormone import ToyOmegaCycle
        from ode.spec import extend

        return compile_rhs(extend(base_model(cyclic=True), ToyOmegaCycle()))
    raise ValueError(f"unknown model variant {variant!r}")


def as_state(vec: FloatArray) -> dict[str, float]:
    return _as_state(vec)
