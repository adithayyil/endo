"""Evaluate the paper protocol over an arbitrary design matrix, locally or in chunks.

A design is an npz file holding ``names`` (k parameter names), ``X`` (n x k values)
and the base parameter values every row starts from. Each row is one
:func:`ode.repro.run_point`. Chunks are written next to the design under a hash of
its contents, so a slurm array task, a requeue or a local rerun of the same design
land in the same place, a changed design never reuses stale chunks, and
:func:`collect` merges them.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from blake3 import blake3

from ode.repro import SWEEP, run_point
from ode.rhs import FloatArray
from ode.spec import BASE_STATES

log = logging.getLogger(__name__)

# Per-row outputs. margin = log10(growth / clearance): > 0 means the criterion
# predicts disease. EA values are clipped at 1e-6 (the solver's absolute tolerance).
OUTPUTS: tuple[str, ...] = ("disease", "margin", "log10_ea_cyc", "log10_ea_const")
_EA = BASE_STATES.index("EA")
_FLOOR = 1e-6


def write_design(
    path: Path, names: Sequence[str], X: FloatArray, base: Mapping[str, float]
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    base_names = sorted(base)
    np.savez(
        path,
        names=np.array(list(names)),
        X=np.asarray(X, dtype=np.float64),
        base_names=np.array(base_names),
        base_values=np.array([base[n] for n in base_names], dtype=np.float64),
    )
    return path


def read_design(path: Path) -> tuple[list[str], FloatArray, dict[str, float]]:
    with np.load(path) as d:
        names = [str(n) for n in d["names"]]
        X = np.asarray(d["X"], dtype=np.float64)
        base = {
            str(n): float(v)
            for n, v in zip(d["base_names"], d["base_values"], strict=True)
        }
    return names, X, base


def evaluate_rows(
    names: Sequence[str], rows: FloatArray, base: Mapping[str, float]
) -> FloatArray:
    """(n, len(OUTPUTS)) outputs; failed solves give NaN."""
    out = np.full((rows.shape[0], len(OUTPUTS)), np.nan)
    for i, row in enumerate(rows):
        vals = {**base, **dict(zip(names, row.tolist(), strict=True))}
        r = run_point(vals, SWEEP)
        if not r.success:
            continue
        c = r.criterion
        out[i] = (
            0.0 if c.low_ea else 1.0,
            math.log10(c.growth / c.clearance) if c.growth > 0 else -np.inf,
            math.log10(max(float(r.cyc_mean[_EA]), _FLOOR)),
            math.log10(max(float(r.const_median[_EA]), _FLOOR)),
        )
    return out


def _task(args: tuple[list[str], FloatArray, dict[str, float]]) -> FloatArray:
    return evaluate_rows(*args)


def evaluate(
    names: Sequence[str],
    X: FloatArray,
    base: Mapping[str, float],
    workers: int | None = None,
) -> FloatArray:
    """All rows of ``X`` with a local process pool."""
    n_workers = workers or 1
    size = max(1, math.ceil(X.shape[0] / (4 * n_workers)))
    parts = [X[i : i + size] for i in range(0, X.shape[0], size)]
    args = [(list(names), p, dict(base)) for p in parts]
    if n_workers <= 1:
        return np.vstack([_task(a) for a in args])
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        return np.vstack(list(pool.map(_task, args)))


def n_chunks(n_rows: int, chunk_size: int) -> int:
    return math.ceil(n_rows / chunk_size)


def design_key(design: Path) -> str:
    """Content hash of the design file, so chunks of a changed design never mix in."""
    return blake3(design.read_bytes()).hexdigest()[:16]


def chunk_path(design: Path, idx: int) -> Path:
    return design.parent / "chunks" / design_key(design) / f"chunk-{idx:05d}.npz"


def run_chunk(design: Path, idx: int, chunk_size: int, workers: int = 1) -> Path:
    """Evaluate rows ``[idx * chunk_size, (idx + 1) * chunk_size)``. Idempotent."""
    target = chunk_path(design, idx)
    if target.exists():
        return target
    names, X, base = read_design(design)
    rows = X[idx * chunk_size : (idx + 1) * chunk_size]
    if rows.shape[0] == 0:
        raise IndexError(f"chunk {idx} is past the end of the design")
    Y = evaluate(names, rows, base, workers)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp.npz")
    np.savez(tmp, Y=Y)
    tmp.replace(target)
    return target


def collect(design: Path, chunk_size: int) -> FloatArray:
    _, X, _ = read_design(design)
    n = n_chunks(X.shape[0], chunk_size)
    missing = [i for i in range(n) if not chunk_path(design, i).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} chunks missing, first: {missing[:10]}")
    parts: list[np.ndarray[Any, Any]] = []
    for i in range(n):
        with np.load(chunk_path(design, i)) as d:
            parts.append(d["Y"])
    Y = np.vstack(parts)
    np.save(design.parent / "Y.npy", Y)
    return Y
