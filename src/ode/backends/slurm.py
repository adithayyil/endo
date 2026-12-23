"""Generate and submit slurm job arrays (one array task per chunk) over ssh.

Resources come from a ``[slurm]`` table (an experiment config, or ``configs/vel.toml``).
Cluster facts (partitions, limits, no nix on ``vel``) are recorded in ARCH.md.

Workflow: :func:`sync_up` rsyncs the repo (including ``.git``, so manifests carry the
exact rev), :func:`prepare_env` runs ``uv sync --frozen`` on the login node, then
array jobs are rendered with :func:`render_array` and submitted with :func:`submit`.
"""

from __future__ import annotations

import shlex
import subprocess
import time
import tomllib
from collections.abc import Callable, Sequence
from pathlib import Path

from ode.runner import ExperimentConfig, SlurmConfig, parse_slurm, provenance_json

# No prompts; a dead connection (e.g. a long srun) fails after ~2 min, not hangs.
SSH_OPTS: tuple[str, ...] = (
    "-o",
    "BatchMode=yes",
    "-o",
    "ServerAliveInterval=30",
    "-o",
    "ServerAliveCountMax=4",
)

# Never ship local caches, results or the nix-store symlink to the cluster.
SYNC_EXCLUDES: tuple[str, ...] = (
    ".venv/",
    ".direnv/",
    "result",
    "result-*",
    "results/",
    "data/upstream",
    "__pycache__/",
    ".hypothesis/",
    ".pytest_cache/",
    ".ruff_cache/",
)


class SlurmConfigError(ValueError):
    """The ``[slurm]`` section is missing or incomplete."""


def check_slurm(s: SlurmConfig | None, where: str) -> SlurmConfig:
    if s is None:
        raise SlurmConfigError(f"{where} has no [slurm] section")
    empty = [
        k
        for k, v in {
            "host": s.host,
            "partition": s.partition,
            "time": s.time,
            "mem": s.mem,
            "launcher": s.launcher,
        }.items()
        if not v.strip()
    ]
    if empty:
        raise SlurmConfigError(f"[slurm] fields not filled in: {', '.join(empty)}")
    return s


def require_slurm(cfg: ExperimentConfig) -> SlurmConfig:
    return check_slurm(cfg.slurm, str(cfg.path))


def load_slurm(path: Path) -> SlurmConfig:
    """Read just the ``[slurm]`` table of a toml file."""
    with path.open("rb") as fh:
        return check_slurm(parse_slurm(tomllib.load(fh)), str(path))


def render_array(
    s: SlurmConfig,
    *,
    job_name: str,
    indices: Sequence[int],
    workdir: str,
    log_dir: str,
    command: str,
    dependency: str | None = None,
) -> str:
    """Render an sbatch array script. ``command`` may use ``$SLURM_ARRAY_TASK_ID``.

    ``workdir`` must be an absolute path on the cluster.
    """
    if not indices:
        raise ValueError("no chunks to submit")
    if s.max_array_size is not None and max(indices) >= s.max_array_size:
        raise SlurmConfigError(
            f"array index {max(indices)} exceeds MaxArraySize={s.max_array_size}; "
            "raise the chunk size so there are fewer chunks"
        )
    if s.max_submit is not None and len(indices) > s.max_submit:
        raise SlurmConfigError(
            f"{len(indices)} array tasks exceed the qos submit limit ({s.max_submit}); "
            "use fewer, larger tasks"
        )
    array = ",".join(str(i) for i in indices)
    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --array={array}",
        f"#SBATCH --partition={s.partition}",
        f"#SBATCH --time={s.time}",
        f"#SBATCH --mem={s.mem}",
        f"#SBATCH --cpus-per-task={s.cpus_per_task}",
        f"#SBATCH --output={log_dir}/slurm-%A_%a.out",
        *([f"#SBATCH --dependency={dependency}"] if dependency else []),
        *(f"#SBATCH {x}" for x in s.extra),
        "set -euo pipefail",
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
        f"export ODE_ENV_PATH={shlex.quote('slurm:' + s.launcher)}",
        # the cluster copy has no usable git; manifests there report the submitter's
        f"export ODE_PROVENANCE={shlex.quote(provenance_json(Path.cwd()))}",
        f"cd {shlex.quote(workdir)}",
        f"{s.launcher} {command}",
    ]
    return "\n".join(lines) + "\n"


def emit_sbatch(
    cfg: ExperimentConfig,
    key: str,
    remote_workdir: str,
    chunks: list[int] | None = None,
) -> str:
    """Render the sbatch script for a config-driven sweep (``endo sweep``).

    ``chunks`` limits the array to specific indices (e.g. to rerun failed tasks).
    """
    s = require_slurm(cfg)
    indices = chunks if chunks is not None else list(range(cfg.n_chunks))
    results = f"results/{key}"
    return render_array(
        s,
        job_name=f"endo-{cfg.name}-{key[:8]}",
        indices=indices,
        workdir=remote_workdir,
        log_dir=results,
        command=f"sweep-chunk {shlex.quote(str(cfg.path))}"
        ' --chunk "$SLURM_ARRAY_TASK_ID"',
    )


def remote(host: str, command: str, *, input_text: str | None = None) -> str:
    """Run ``command`` on ``host`` over ssh (no prompts) and return stdout."""
    out = subprocess.run(
        ["ssh", *SSH_OPTS, host, command],
        input=input_text,
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        raise RuntimeError(
            f"ssh {host} failed ({out.returncode}): {command}\n{out.stderr.strip()}"
        )
    return out.stdout


def sync_up(host: str, repo: Path, remote_dir: str) -> str:
    """rsync the repo to ``host:remote_dir`` and return its absolute path there."""
    remote(host, f"mkdir -p {shlex.quote(remote_dir)}")
    excludes = [f"--exclude={x}" for x in SYNC_EXCLUDES]
    subprocess.run(
        ["rsync", "-a", "--delete", *excludes, f"{repo}/", f"{host}:{remote_dir}/"],
        check=True,
    )
    return remote(host, f"cd {shlex.quote(remote_dir)} && pwd").strip()


def prepare_env(
    s: SlurmConfig, workdir: str, extras: Sequence[str] = ("plot",)
) -> None:
    """Build the locked venv with ``uv sync --frozen`` inside a short slurm job.

    On ``vel`` the login node mounts home ``noexec``, so uv (and any venv with
    compiled extensions) only runs on compute nodes, which also have PyPI access.
    """
    flags = " ".join(f"--extra {shlex.quote(e)}" for e in extras)
    inner = (
        f"cd {shlex.quote(workdir)} && "
        f"UV_PYTHON_DOWNLOADS=never ~/.local/bin/uv sync --frozen --no-dev {flags} -q"
    )
    remote(
        s.host,
        f"srun -p {shlex.quote(s.partition)} -n 1 -c 4 --mem=4G -t 00:15:00 "
        f"-J endo-uv-sync bash -c {shlex.quote(inner)}",
    )


def submit(script: str, host: str, remote_workdir: str) -> str:
    """Submit ``script`` via ``ssh host sbatch --parsable``. Returns the job id."""
    cmd = f"cd {shlex.quote(remote_workdir)} && sbatch --parsable"
    return remote(host, cmd, input_text=script).strip().split(";")[0]


def job_state(host: str, job_id: str) -> dict[str, int]:
    """Count array tasks by state via sacct, e.g. {"COMPLETED": 120, "RUNNING": 8}."""
    out = remote(host, f"sacct -X -n -P -j {shlex.quote(job_id)} --format=State")
    counts: dict[str, int] = {}
    for line in out.splitlines():
        state = line.strip().split(" ")[0]
        if state:
            counts[state] = counts.get(state, 0) + 1
    return counts


def sync_back(host: str, remote_path: str, local_dir: Path) -> None:
    """rsync ``host:remote_path/`` into ``local_dir`` (contents, not the folder)."""
    local_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rsync", "-a", f"{host}:{remote_path.rstrip('/')}/", f"{local_dir}/"],
        check=True,
    )


FAILED_STATES = frozenset(
    {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL"}
)


def push(host: str, local_dir: Path, remote_dir: str) -> None:
    """rsync a local directory (e.g. a design under results/) to the cluster."""
    remote(host, f"mkdir -p {shlex.quote(remote_dir)}")
    subprocess.run(
        ["rsync", "-a", f"{local_dir}/", f"{host}:{remote_dir}/"], check=True
    )


def run_array(
    s: SlurmConfig,
    workdir: str,
    *,
    name: str,
    n_tasks: int,
    chunk_command: str,
    collect_command: str,
    log_dir: str,
    wait: bool = True,
    poll: float = 15.0,
    report: Callable[[str], None] = print,
) -> tuple[str, str]:
    """Submit an array of ``n_tasks`` plus a dependent collect job; optionally wait.

    ``chunk_command`` should use ``$SLURM_ARRAY_TASK_ID``. Raises on any failed task.
    Returns (array job id, collect job id).
    """
    remote(s.host, f"mkdir -p {shlex.quote(workdir)}/{shlex.quote(log_dir)}")
    job = submit(
        render_array(
            s,
            job_name=f"endo-{name}",
            indices=list(range(n_tasks)),
            workdir=workdir,
            log_dir=log_dir,
            command=chunk_command,
        ),
        s.host,
        workdir,
    )
    collect_job = submit(
        render_array(
            s,
            job_name=f"endo-{name}-collect",
            indices=[0],
            workdir=workdir,
            log_dir=log_dir,
            command=collect_command,
            dependency=f"afterok:{job}",
        ),
        s.host,
        workdir,
    )
    report(f"submitted array {job} ({n_tasks} tasks) and collect {collect_job}")
    if not wait:
        return job, collect_job
    t0 = time.monotonic()
    while True:
        states = job_state(s.host, job)
        final = job_state(s.host, collect_job)
        bad = {k: v for k, v in (states | final).items() if k in FAILED_STATES}
        report(f"[{time.monotonic() - t0:5.0f}s] tasks {states} collect {final}")
        if bad:
            raise RuntimeError(f"slurm job {job} failed: {bad}; logs in {log_dir}")
        if final.get("COMPLETED") and states.get("COMPLETED", 0) == n_tasks:
            return job, collect_job
        time.sleep(poll)
