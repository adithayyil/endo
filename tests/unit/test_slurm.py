from __future__ import annotations

import copy
from pathlib import Path

import pytest

from ode.backends import slurm
from tests.unit.test_runner import RAW, cfg


def test_emit() -> None:
    script = slurm.emit_sbatch(cfg(), "deadbeef" * 8, "/shared/endo")
    assert "#SBATCH --array=0,1,2" in script
    assert "#SBATCH --partition=p" in script
    assert "OMP_NUM_THREADS=1" in script
    assert 'sweep-chunk configs/t.toml --chunk "$SLURM_ARRAY_TASK_ID"' in script
    assert "results/" + "deadbeef" * 8 in script


def test_emit_subset() -> None:
    assert "--array=2" in slurm.emit_sbatch(cfg(), "k" * 64, "/w", chunks=[2])


def test_array_size_cap() -> None:
    raw = copy.deepcopy(RAW)
    raw["slurm"]["max_array_size"] = 2
    with pytest.raises(slurm.SlurmConfigError, match="MaxArraySize"):
        slurm.emit_sbatch(cfg(raw), "k" * 64, "/w")
    assert "--array=0,1" in slurm.emit_sbatch(cfg(raw), "k" * 64, "/w", chunks=[0, 1])


def test_submit_cap() -> None:
    raw = copy.deepcopy(RAW)
    raw["slurm"]["max_submit"] = 2
    with pytest.raises(slurm.SlurmConfigError, match="submit limit"):
        slurm.emit_sbatch(cfg(raw), "k" * 64, "/w")


def test_unfilled_fields_rejected() -> None:
    raw = copy.deepcopy(RAW)
    raw["slurm"]["partition"] = ""
    with pytest.raises(slurm.SlurmConfigError, match="partition"):
        slurm.emit_sbatch(cfg(raw), "k" * 64, "/w")


def test_no_section() -> None:
    raw = copy.deepcopy(RAW)
    del raw["slurm"]
    with pytest.raises(slurm.SlurmConfigError):
        slurm.emit_sbatch(cfg(raw), "k" * 64, "/w")


def test_render_array_dependency() -> None:
    s = cfg().slurm
    assert s is not None
    script = slurm.render_array(
        s,
        job_name="j",
        indices=[0],
        workdir="/w",
        log_dir="logs",
        command="repro collect",
        dependency="afterok:123",
    )
    assert "#SBATCH --dependency=afterok:123" in script
    assert script.rstrip().endswith("endo repro collect")
    assert "export ODE_PROVENANCE=" in script  # cluster copy has no usable git


def test_vel_config_loads(repo_root: Path) -> None:
    s = slurm.load_slurm(repo_root / "configs/vel.toml")
    assert s.max_array_size == 1001
