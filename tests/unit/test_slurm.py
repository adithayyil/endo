from __future__ import annotations

import copy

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
