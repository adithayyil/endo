"""Regression against MATLAB reference output (phase 2).

The zenodo archive contains code only, no outputs, so reference trajectories must be
generated first (by running upstream matlab_code/, e.g. under GNU Octave) and pinned
under data/reference with checksums.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.regression


def test_upstream_archive_present() -> None:
    upstream = os.environ.get("ODE_UPSTREAM_DIR")
    if not upstream:
        pytest.skip("ODE_UPSTREAM_DIR not set (use the devshell or .#slow-tests)")
    assert (Path(upstream) / "matlab_code/fn_immune_ode_system.m").is_file()


@pytest.mark.skip(reason="reference outputs not generated yet (phase 1/2)")
def test_matches_matlab_reference() -> None:
    raise NotImplementedError
