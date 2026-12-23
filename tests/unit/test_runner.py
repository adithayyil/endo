from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ode import runner
from ode.rhs import compile_rhs
from ode.solve import SolverConfig
from ode.spec import ModelSpec

RAW: dict[str, Any] = {
    "experiment": {"name": "t", "seed": 1, "n_samples": 10, "chunk_size": 4},
    "model": {"params": "data/params/base.toml", "extensions": []},
    "solver": {"method": "BDF", "rtol": 1e-8, "atol": 1e-10, "t_end": 5},
    "sample": {"params": ["k1"]},
    "slurm": {
        "host": "h",
        "partition": "p",
        "time": "1:00:00",
        "mem": "1G",
        "launcher": "endo",
    },
}


def cfg(raw: dict[str, Any] | None = None) -> runner.ExperimentConfig:
    return runner.parse_config(raw or RAW, Path("configs/t.toml"))


def test_parse() -> None:
    c = cfg()
    assert c.n_chunks == 3
    assert c.t_end == 5.0
    assert c.slurm is not None


def test_bad_method() -> None:
    raw = copy.deepcopy(RAW)
    raw["solver"]["method"] = "RK45"
    with pytest.raises(runner.ConfigError, match="method"):
        cfg(raw)


def test_cache_key_ignores_backend_sections() -> None:
    raw = copy.deepcopy(RAW)
    raw["slurm"]["partition"] = "other"
    assert runner.cache_key(cfg(), "m", b"p") == runner.cache_key(cfg(raw), "m", b"p")


def test_cache_key_sensitive() -> None:
    raw = copy.deepcopy(RAW)
    raw["solver"]["rtol"] = 1e-6
    base = runner.cache_key(cfg(), "m", b"p")
    assert base != runner.cache_key(cfg(raw), "m", b"p")
    assert base != runner.cache_key(cfg(), "m2", b"p")
    assert base != runner.cache_key(cfg(), "m", b"q")


def test_chunks() -> None:
    assert runner.chunk_bounds(10, 4) == [(0, 4), (4, 8), (8, 10)]


def test_sample_matrix_deterministic() -> None:
    a = runner.sample_matrix([(0.0, 1.0), (5.0, 6.0)], 50, seed=3)
    b = runner.sample_matrix([(0.0, 1.0), (5.0, 6.0)], 50, seed=3)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (50, 2)
    assert (a[:, 1] >= 5.0).all()
    assert (a[:, 1] <= 6.0).all()


def test_chunk_roundtrip(tmp_path: Path, toy: ModelSpec) -> None:
    rhs = compile_rhs(toy)
    rows = runner.sample_matrix([(0.1, 1.0)], 6, seed=0)
    for i, (a, b) in enumerate(runner.chunk_bounds(6, 4)):
        finals, ok = runner.evaluate_rows(
            rhs,
            {"x": 1.0, "y": 0.0},
            {"k2": 0.5},
            ["k1"],
            rows[a:b],
            SolverConfig(),
            2.0,
        )
        assert ok.all()
        runner.write_chunk(tmp_path, i, finals=finals, ok=ok, rows=rows[a:b])
    assert runner.missing_chunks(tmp_path, 2) == []
    merged = runner.collect(tmp_path, 2)
    np.testing.assert_allclose(merged["rows"], rows)
    np.testing.assert_allclose(
        merged["finals"][:, 0], np.exp(-rows[:, 0] * 2.0), rtol=1e-6
    )


def test_collect_missing(tmp_path: Path) -> None:
    runner.write_chunk(tmp_path, 0, a=np.zeros(1))
    with pytest.raises(FileNotFoundError, match=r"\[1\]"):
        runner.collect(tmp_path, 2)


def test_manifest(tmp_path: Path, repo_root: Path) -> None:
    m = runner.build_manifest(cfg(), "abc", repo_root, "local")
    assert m["solver"]["rtol"] == 1e-8
    assert m["versions"]["ode"]
    assert runner.write_manifest(tmp_path, m).exists()


def _repo(tmp_path: Path) -> Path:
    import subprocess

    def git(*a: str) -> None:
        subprocess.run(
            ["git", "-C", str(tmp_path), *a], check=True, capture_output=True
        )

    git("init", "-q")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")
    git("config", "commit.gpgsign", "false")
    (tmp_path / "a.txt").write_text("a\n")
    (tmp_path / ".gitignore").write_text("ignored/\n")
    git("add", "-A")
    git("commit", "-q", "-m", "init")
    return tmp_path


def test_git_state_separates_modified_and_untracked(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    assert runner.git_state(repo).dirty is False
    (repo / "new.json").write_text("{}")
    (repo / "ignored").mkdir()
    (repo / "ignored" / "x").write_text("x")
    st = runner.git_state(repo)
    assert st.dirty is False
    assert st.untracked == ("new.json",)
    (repo / "a.txt").write_text("changed\n")
    st = runner.git_state(repo)
    assert st.dirty is True
    assert st.modified == ("a.txt",)


def test_env_info_reports_the_startup_snapshot(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    runner.snapshot_git(repo)
    (repo / "a.txt").write_text("written by the command\n")  # an output, after start
    info = runner.env_info(repo)
    assert info["git_dirty"] is False
    assert info["git_modified"] == []
    assert runner.git_state(repo).dirty is True


def test_env_info_prefers_inherited_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _repo(tmp_path)
    (repo / "a.txt").write_text("dirty here\n")
    monkeypatch.setenv(
        "ODE_PROVENANCE", '{"rev":"abc","modified":[],"untracked":["x.json"]}'
    )
    info = runner.env_info(repo)
    assert info["git_rev"] == "abc"
    assert info["git_dirty"] is False
    assert info["git_untracked"] == ["x.json"]
