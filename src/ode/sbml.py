"""SBML export from the model spec (optional ``sbml`` extra, phase 2).

Formulas in :mod:`ode.spec` use a restricted infix syntax; ``**`` becomes ``pow()``
for libsbml's L3 parser. Import of libsbml is deferred so the core never needs it.
"""

from __future__ import annotations

from ode.spec import ModelSpec


def sbml_available() -> bool:
    try:
        import libsbml  # pyright: ignore[reportMissingImports, reportUnusedImport] # noqa: F401
    except ImportError:
        return False
    return True


def to_sbml(spec: ModelSpec) -> str:
    """TODO(phase 2): build an SBML L3 document from ``spec``."""
    raise NotImplementedError(f"SBML export not implemented yet ({spec.name})")
