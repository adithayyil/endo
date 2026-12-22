"""Continuation and hysteresis sweeps (phase 1, step 4).

Plan: a forward/backward parameter sweep with warm-started steady states shows the
hysteresis loop first; hand-rolled pseudo-arclength continuation comes next. AUTO-07p
(upstream ``auto_code/``) is the reference to compare against.
"""

from __future__ import annotations


def hysteresis_sweep() -> None:
    """TODO(phase 1): sweep omega up then down, warm-starting each steady state."""
    raise NotImplementedError("phase 1")


def continuation() -> None:
    """TODO(phase 1): pseudo-arclength continuation of steady states."""
    raise NotImplementedError("phase 1")
