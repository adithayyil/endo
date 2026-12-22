"""Generate and submit slurm job arrays (one array task per chunk) over ssh.

Resources come from the ``[slurm]`` section of the experiment config. Nothing about the
cluster is assumed here: partition, time, memory and the launcher command (nix run /
venv / apptainer) must all be set in the config. See ARCH.md open questions 7 and 8.
"""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

from ode.runner import ExperimentConfig, SlurmConfig


class SlurmConfigError(ValueError):
    """The ``[slurm]`` section is missing or incomplete."""


def require_slurm(cfg: ExperimentConfig) -> SlurmConfig:
    s = cfg.slurm
    if s is None:
        raise SlurmConfigError(f"{cfg.path} has no [slurm] section")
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


def emit_sbatch(
    cfg: ExperimentConfig,
    key: str,
    remote_workdir: str,
    chunks: list[int] | None = None,
) -> str:
    """Render the sbatch script for ``cfg``. ``remote_workdir`` is on the cluster.

    ``chunks`` limits the array to specific indices (e.g. to rerun failed tasks).
    """
    s = require_slurm(cfg)
    indices = chunks if chunks is not None else list(range(cfg.n_chunks))
    if not indices:
        raise ValueError("no chunks to submit")
    if s.max_array_size is not None and max(indices) >= s.max_array_size:
        raise SlurmConfigError(
            f"array index {max(indices)} exceeds MaxArraySize={s.max_array_size}; "
            "raise chunk_size so there are fewer chunks"
        )
    array = ",".join(str(i) for i in indices)
    results = f"results/{key}"
    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name=endo-{cfg.name}-{key[:8]}",
        f"#SBATCH --array={array}",
        f"#SBATCH --partition={s.partition}",
        f"#SBATCH --time={s.time}",
        f"#SBATCH --mem={s.mem}",
        f"#SBATCH --cpus-per-task={s.cpus_per_task}",
        f"#SBATCH --output={results}/slurm-%A_%a.out",
        *(f"#SBATCH {x}" for x in s.extra),
        "set -euo pipefail",
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
        f"export ODE_ENV_PATH={shlex.quote('slurm:' + s.launcher)}",
        f"cd {shlex.quote(remote_workdir)}",
        f"mkdir -p {results}",
        f"{s.launcher} sweep-chunk {shlex.quote(str(cfg.path))}"
        ' --chunk "$SLURM_ARRAY_TASK_ID"',
    ]
    return "\n".join(lines) + "\n"


def submit(script: str, host: str, remote_workdir: str) -> str:
    """Submit ``script`` via ``ssh host sbatch --parsable``. Returns the job id.

    Untested against the real cluster so far.
    """
    cmd = f"cd {shlex.quote(remote_workdir)} && sbatch --parsable"
    out = subprocess.run(
        ["ssh", host, cmd],
        input=script,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip().split(";")[0]


def sync_back(host: str, remote_workdir: str, key: str, local_root: Path) -> None:
    """rsync ``results/<key>`` from the cluster's shared storage."""
    local_root.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "rsync",
            "-a",
            f"{host}:{remote_workdir}/results/{key}",
            f"{local_root}/",
        ],
        check=True,
    )
