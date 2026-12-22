"""Global sensitivity analysis via SALib (phase 3): Morris screen, then Sobol.

Needs the ``analysis`` extra. Bounds come from ``lo``/``hi`` in the parameter file.
"""

from __future__ import annotations


def morris() -> None:
    """TODO(phase 3): Morris elementary-effects screen over provenance bounds."""
    raise NotImplementedError("phase 3")


def sobol() -> None:
    """TODO(phase 3): Sobol indices on the parameters that survive the Morris screen."""
    raise NotImplementedError("phase 3")
