"""Shared fixtures. The toy model is a test fixture, not part of the paper model."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import pytest

from ode.spec import ModelSpec

REPO_ROOT = Path(__file__).resolve().parent.parent


def toy_spec() -> ModelSpec:
    """Two-compartment linear decay: x -> y -> (gone)."""
    return ModelSpec(
        name="toy",
        states=("x", "y"),
        parameters=("k1", "k2"),
        equations=MappingProxyType({"x": "-k1 * x", "y": "k1 * x - k2 * y"}),
    )


@pytest.fixture
def toy() -> ModelSpec:
    return toy_spec()


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT
