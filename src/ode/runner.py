"""Config-driven experiment runner with a content-addressed result cache.

One experiment = one toml in ``configs/``. The sample matrix is split into chunks;
each chunk is written to ``results/<key>/chunk-NNNNN.npz``. A failed or requeued chunk
is just rerun, and :func:`collect` merges whatever chunks exist.

The cache key covers what determines the numbers: the config (minus backend and
resource sections), the model fingerprint and the parameter file bytes. It does not
include the git rev, so commits that don't change the model keep their cache. The git
rev, ``flake.lock`` hash and tolerances still go into every manifest for auditing.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import tempfile
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import numpy as np
from blake3 import blake3

from ode import params as params_mod
from ode.rhs import CompiledRhs, FloatArray
from ode.solve import Method, SolverConfig, solve

log = logging.getLogger(__name__)

# sections that change where/how a run happens, not what it computes
_NON_RESULT_SECTIONS = frozenset({"slurm", "local"})
_METHODS: tuple[Method, ...] = ("BDF", "Radau", "LSODA")


class ConfigError(ValueError):
    """The experiment config is malformed."""


@dataclass(frozen=True, slots=True)
class SlurmConfig:
    host: str
    partition: str
    time: str
    mem: str
    launcher: str  # command that runs the `endo` cli on a compute node
    cpus_per_task: int = 1
    max_array_size: int | None = None  # cluster's MaxArraySize, if known
    max_submit: int | None = None  # qos MaxSubmitJobsPerUser; array tasks count
    extra: tuple[str, ...] = ()  # verbatim extra #SBATCH lines


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    name: str
    seed: int
    n_samples: int
    chunk_size: int
    params_file: Path
    extensions: tuple[str, ...]
    sample_params: tuple[str, ...]
    solver: SolverConfig
    t_end: float
    raw: Mapping[str, Any]
    path: Path
    slurm: SlurmConfig | None = None

    @property
    def n_chunks(self) -> int:
        return len(chunk_bounds(self.n_samples, self.chunk_size))


def _section(raw: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    sec = raw.get(name)
    if not isinstance(sec, Mapping):
        raise ConfigError(f"missing [{name}] section")
    return cast(Mapping[str, Any], sec)


def _get[T](sec: Mapping[str, Any], key: str, typ: type[T], where: str) -> T:
    if key not in sec:
        raise ConfigError(f"[{where}] missing {key!r}")
    val = sec[key]
    if typ is float and isinstance(val, int) and not isinstance(val, bool):
        val = float(val)
    if not isinstance(val, typ) or (typ is not bool and isinstance(val, bool)):
        raise ConfigError(f"[{where}].{key} must be {typ.__name__}")
    return cast(T, val)


def _str_list(sec: Mapping[str, Any], key: str, where: str) -> tuple[str, ...]:
    val = sec.get(key, [])
    if not isinstance(val, list):
        raise ConfigError(f"[{where}].{key} must be a list of strings")
    items = cast(list[object], val)
    if not all(isinstance(v, str) for v in items):
        raise ConfigError(f"[{where}].{key} must be a list of strings")
    return tuple(cast(list[str], items))


def parse_slurm(raw: Mapping[str, Any]) -> SlurmConfig | None:
    if "slurm" not in raw:
        return None
    sec = _section(raw, "slurm")
    cfg = SlurmConfig(
        host=_get(sec, "host", str, "slurm"),
        partition=_get(sec, "partition", str, "slurm"),
        time=_get(sec, "time", str, "slurm"),
        mem=_get(sec, "mem", str, "slurm"),
        launcher=_get(sec, "launcher", str, "slurm"),
        cpus_per_task=int(sec.get("cpus_per_task", 1)),
        max_array_size=int(sec["max_array_size"]) if "max_array_size" in sec else None,
        max_submit=int(sec["max_submit"]) if "max_submit" in sec else None,
        extra=_str_list(sec, "extra", "slurm"),
    )
    return cfg


def parse_config(raw: Mapping[str, Any], path: Path) -> ExperimentConfig:
    exp = _section(raw, "experiment")
    model = _section(raw, "model")
    solver = _section(raw, "solver")
    sample = _section(raw, "sample")
    method = _get(solver, "method", str, "solver")
    if method not in _METHODS:
        raise ConfigError(f"[solver].method must be one of {_METHODS}")
    cfg = ExperimentConfig(
        name=_get(exp, "name", str, "experiment"),
        seed=_get(exp, "seed", int, "experiment"),
        n_samples=_get(exp, "n_samples", int, "experiment"),
        chunk_size=_get(exp, "chunk_size", int, "experiment"),
        params_file=Path(_get(model, "params", str, "model")),
        extensions=_str_list(model, "extensions", "model"),
        sample_params=_str_list(sample, "params", "sample"),
        solver=SolverConfig(
            method=method,
            rtol=_get(solver, "rtol", float, "solver"),
            atol=_get(solver, "atol", float, "solver"),
        ),
        t_end=_get(solver, "t_end", float, "solver"),
        raw=raw,
        path=path,
        slurm=parse_slurm(raw),
    )
    if cfg.n_samples <= 0 or cfg.chunk_size <= 0:
        raise ConfigError("n_samples and chunk_size must be positive")
    if not cfg.sample_params:
        raise ConfigError("[sample].params must list at least one parameter")
    return cfg


def load_config(path: Path) -> ExperimentConfig:
    with path.open("rb") as fh:
        return parse_config(tomllib.load(fh), path)


def cache_key(
    cfg: ExperimentConfig, model_fingerprint: str, params_bytes: bytes
) -> str:
    result_raw = {k: v for k, v in cfg.raw.items() if k not in _NON_RESULT_SECTIONS}
    h = blake3()
    h.update(json.dumps(result_raw, sort_keys=True, default=str).encode())
    h.update(b"\0model\0" + model_fingerprint.encode())
    h.update(b"\0params\0" + params_bytes)
    return h.hexdigest()


def chunk_bounds(n_samples: int, chunk_size: int) -> list[tuple[int, int]]:
    return [
        (start, min(start + chunk_size, n_samples))
        for start in range(0, n_samples, chunk_size)
    ]


def sample_matrix(
    bounds: Sequence[tuple[float, float]], n_samples: int, seed: int
) -> FloatArray:
    """Uniform samples within ``bounds``, shape (n_samples, n_params).

    The full matrix is always drawn from ``seed`` and then sliced per chunk, so a chunk
    does not depend on how many workers ran or in what order. Sobol/Saltelli designs
    replace this in phase 3 (:mod:`ode.sensitivity`).
    """
    rng = np.random.default_rng(seed)
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    if np.any(hi < lo):
        raise ConfigError("sample bounds must satisfy lo <= hi")
    return lo + (hi - lo) * rng.random((n_samples, len(bounds)))


def sample_bounds(
    pset: params_mod.ParamSet, names: Sequence[str]
) -> list[tuple[float, float]]:
    pset.require_ready(names)
    return [(pset[n].lo, pset[n].hi) for n in names]


def evaluate_rows(
    rhs: CompiledRhs,
    y0: Mapping[str, float],
    fixed: Mapping[str, float],
    names: Sequence[str],
    rows: FloatArray,
    solver: SolverConfig,
    t_end: float,
) -> tuple[FloatArray, np.ndarray[Any, np.dtype[np.bool_]]]:
    """Final state for each sample row. Returns (finals[n, n_states], success[n])."""
    finals = np.full((rows.shape[0], len(rhs.spec.states)), np.nan)
    ok = np.zeros(rows.shape[0], dtype=np.bool_)
    for i, row in enumerate(rows):
        values = {**fixed, **dict(zip(names, row.tolist(), strict=True))}
        traj = solve(rhs, y0, values, (0.0, t_end), config=solver)
        ok[i] = traj.success
        finals[i] = traj.y[:, -1]
    return finals, ok


def chunk_path(cache_dir: Path, idx: int) -> Path:
    return cache_dir / f"chunk-{idx:05d}.npz"


def write_chunk(cache_dir: Path, idx: int, **arrays: np.ndarray[Any, Any]) -> Path:
    """Atomically write one chunk (temp file + rename); partial writes never count."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = chunk_path(cache_dir, idx)
    fd, tmp = tempfile.mkstemp(dir=cache_dir, suffix=".npz.tmp")
    os.close(fd)
    tmp_path = Path(tmp)
    with tmp_path.open("wb") as fh:
        payload: dict[str, Any] = dict(arrays)
        np.savez(fh, **payload)
    tmp_path.replace(target)
    return target


def missing_chunks(cache_dir: Path, n_chunks: int) -> list[int]:
    return [i for i in range(n_chunks) if not chunk_path(cache_dir, i).exists()]


def collect(cache_dir: Path, n_chunks: int) -> dict[str, np.ndarray[Any, Any]]:
    """Concatenate all chunks in order. Raises if any chunk is missing."""
    missing = missing_chunks(cache_dir, n_chunks)
    if missing:
        raise FileNotFoundError(f"missing chunks in {cache_dir}: {missing}")
    parts: dict[str, list[np.ndarray[Any, Any]]] = {}
    for i in range(n_chunks):
        with np.load(chunk_path(cache_dir, i)) as data:
            for key in data.files:
                parts.setdefault(key, []).append(data[key])
    return {k: np.concatenate(v) for k, v in parts.items()}


@dataclass(frozen=True, slots=True)
class GitState:
    """Git provenance. ``modified``: tracked paths with changes (staged or not);
    ``untracked``: untracked, non-ignored paths. ``None`` when git is unavailable."""

    rev: str | None
    modified: tuple[str, ...] | None
    untracked: tuple[str, ...] | None

    @property
    def dirty(self) -> bool | None:
        return None if self.modified is None else bool(self.modified)


def _git(repo: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout


def git_state(repo: Path) -> GitState:
    rev = _git(repo, "rev-parse", "HEAD")
    # porcelain v1 -z: "XY path\0", renames add the old path as a second field
    status = _git(
        repo,
        "-c",
        "status.showUntrackedFiles=all",
        "status",
        "--porcelain=v1",
        "-z",
    )
    if status is None:
        return GitState(rev.strip() if rev else None, None, None)
    modified: list[str] = []
    untracked: list[str] = []
    fields = status.split("\0")
    i = 0
    while i < len(fields):
        entry = fields[i]
        i += 1
        if len(entry) < 4:
            continue
        code, path = entry[:2], entry[3:]
        if code == "??":
            untracked.append(path)
        else:
            modified.append(path)
            if "R" in code or "C" in code:
                i += 1  # skip the rename/copy source
    return GitState(
        rev.strip() if rev else None, tuple(sorted(modified)), tuple(sorted(untracked))
    )


_SNAPSHOTS: dict[Path, GitState] = {}


def snapshot_git(repo: Path) -> GitState:
    """Record the git state once per process, before a command writes anything;
    ``env_info`` reports this snapshot rather than the state at manifest time."""
    key = repo.resolve()
    if key not in _SNAPSHOTS:
        _SNAPSHOTS[key] = git_state(repo)
    return _SNAPSHOTS[key]


def provenance_json(repo: Path) -> str:
    """This process's git snapshot, for jobs that run where git is unavailable."""
    st = snapshot_git(repo)
    return json.dumps(
        {"rev": st.rev, "modified": st.modified, "untracked": st.untracked},
        separators=(",", ":"),
    )


def _inherited() -> GitState | None:
    raw = os.environ.get("ODE_PROVENANCE")
    if not raw:
        return None
    d = json.loads(raw)

    def tup(x: Any) -> tuple[str, ...] | None:
        return None if x is None else tuple(str(v) for v in x)

    return GitState(d.get("rev"), tup(d.get("modified")), tup(d.get("untracked")))


def env_info(repo: Path) -> dict[str, Any]:
    """Provenance of the code and environment, for any manifest.

    ``git_dirty`` is true iff tracked files had changes when the process started
    (``snapshot_git``); untracked files are listed but do not make a tree dirty.
    Slurm jobs inherit the submitting process's snapshot via ``ODE_PROVENANCE``.
    """
    st = _inherited() or _SNAPSHOTS.get(repo.resolve()) or git_state(repo)
    lock = repo / "flake.lock"
    return {
        "git_rev": st.rev,
        "git_dirty": st.dirty,
        "git_modified": None if st.modified is None else list(st.modified),
        "git_untracked": None if st.untracked is None else list(st.untracked),
        "flake_lock_blake3": blake3(lock.read_bytes()).hexdigest()
        if lock.exists()
        else None,
        "versions": {
            "ode": version("ode"),
            "numpy": version("numpy"),
            "scipy": version("scipy"),
            "python": platform.python_version(),
        },
        "env_path": os.environ.get("ODE_ENV_PATH", "unknown"),  # nix / venv / apptainer
    }


def build_manifest(
    cfg: ExperimentConfig, key: str, repo: Path, backend: str
) -> dict[str, Any]:
    return {
        "key": key,
        "experiment": cfg.name,
        "config_path": str(cfg.path),
        "config": dict(cfg.raw),
        "backend": backend,
        "solver": cfg.solver.as_dict() | {"t_end": cfg.t_end},
        **env_info(repo),
    }


def write_manifest(cache_dir: Path, manifest: Mapping[str, Any]) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n")
    return path


def resolve_model(cfg: ExperimentConfig) -> CompiledRhs:
    """Build the model named by ``cfg``.

    TODO(phase 1/4): wire the base spec and extension registry once ``spec.base_model``
    is transcribed.
    """
    from ode.rhs import compile_rhs
    from ode.spec import base_model

    if cfg.extensions:
        raise NotImplementedError("extensions are not wired yet (phase 4)")
    return compile_rhs(base_model())


def run_chunk(config_path: Path, idx: int, results_root: Path) -> Path:
    """Compute one chunk of an experiment and write it to the cache. Idempotent."""
    cfg = load_config(config_path)
    pset = params_mod.load(cfg.params_file)
    rhs = resolve_model(cfg)
    key = cache_key(cfg, rhs.spec.fingerprint(), cfg.params_file.read_bytes())
    cache_dir = results_root / key
    target = chunk_path(cache_dir, idx)
    if target.exists():
        log.info("chunk %d already cached at %s", idx, target)
        return target
    start, stop = chunk_bounds(cfg.n_samples, cfg.chunk_size)[idx]
    names = cfg.sample_params
    rows = sample_matrix(sample_bounds(pset, names), cfg.n_samples, cfg.seed)[
        start:stop
    ]
    fixed_names = [p for p in rhs.spec.parameters if p not in names]
    fixed = pset.values(fixed_names)
    # TODO(phase 1): initial conditions from the spec/supplement
    raise NotImplementedError(
        f"initial conditions not defined yet; would evaluate {rows.shape[0]} rows "
        f"({start}:{stop}) "
        f"with {len(fixed)} fixed params"
    )
