"""Regression against MATLAB-model reference output.

data/reference holds trajectories from the upstream matlab_code run unchanged under
GNU Octave's ode15s (``nix build .#reference``, driver in octave/make_reference.m),
pinned with SHA256SUMS. The port solves with LSODA, so agreement is to solver
tolerance, not bitwise: observed max relative difference ~8e-5 (floor 1 cell/mL).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from ode import params, repro

pytestmark = pytest.mark.regression

REPO = Path(__file__).resolve().parents[2]
REFERENCE = REPO / "data/reference"
RTOL = 1e-3  # relative to max(|y|, 1); 12x the observed difference


def test_upstream_archive_present() -> None:
    upstream = os.environ.get("ODE_UPSTREAM_DIR")
    if not upstream:
        pytest.skip("ODE_UPSTREAM_DIR not set (use the devshell or .#slow-tests)")
    assert (Path(upstream) / "matlab_code/fn_immune_ode_system.m").is_file()


def test_reference_checksums() -> None:
    lines = (REFERENCE / "SHA256SUMS").read_text().splitlines()
    assert len(lines) == 2 * len(repro.ATTACHMENT_EXAMPLES)
    for line in lines:
        digest, name = line.split()
        assert hashlib.sha256((REFERENCE / name).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("label", list(repro.ATTACHMENT_EXAMPLES))
def test_matches_matlab_reference(label: str) -> None:
    name = label.replace(" ", "_")
    pset = params.load(REPO / "data/params/base.toml")
    overrides = repro.ATTACHMENT_EXAMPLES[label]
    ts = repro.run_timeseries(pset, overrides, label)

    seed = np.loadtxt(REFERENCE / f"{name}_const_median.csv", delimiter=",")
    cyc = np.loadtxt(REFERENCE / f"{name}_cyclic.csv", delimiter=",")
    np.testing.assert_allclose(cyc[:, 0], ts.t)

    def rel(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1.0)))

    assert rel(ts.seed_state, seed) < RTOL
    assert rel(ts.y.T, cyc[:, 1:]) < RTOL
    values = repro.values_for(pset, overrides)
    ours = repro.low_ea_criterion(repro.as_state(ts.seed_state), values)
    theirs = repro.low_ea_criterion(repro.as_state(seed), values)
    assert ours.low_ea == theirs.low_ea
