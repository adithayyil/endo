"""Generate a numpy right-hand side from a :class:`~ode.spec.ModelSpec`.

The spec's formulas are already restricted to arithmetic and a few whitelisted
functions (see :func:`ode.spec.parse_formula`), so compiling them is safe.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from ode.spec import TIME, ModelSpec, parse_formula

FloatArray = NDArray[np.float64]
RhsFn = Callable[[float, FloatArray, FloatArray], FloatArray]

_NAMESPACE: Mapping[str, object] = {
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "sin": np.sin,
    "cos": np.cos,
    "pi": np.pi,
    "min": np.minimum,
    "max": np.maximum,
    "_np": np,
}


@dataclass(frozen=True, slots=True)
class CompiledRhs:
    spec: ModelSpec
    fn: RhsFn  # fn(t, y, p) with y in spec.states order, p in spec.parameters order
    source: str

    def param_vector(self, values: Mapping[str, float]) -> FloatArray:
        missing = [n for n in self.spec.parameters if n not in values]
        if missing:
            raise KeyError(f"missing parameter values: {', '.join(missing)}")
        return np.array([values[n] for n in self.spec.parameters], dtype=np.float64)


def generate_source(spec: ModelSpec, func_name: str = "rhs") -> str:
    lines = [f"def {func_name}({TIME}, _y, _p):"]
    lines += [f"    {s} = _y[{i}]" for i, s in enumerate(spec.states)]
    lines += [f"    {p} = _p[{i}]" for i, p in enumerate(spec.parameters)]
    lines.append("    _out = _np.empty_like(_y, dtype=_np.float64)")
    for i, s in enumerate(spec.states):
        parse_formula(spec.equations[s])  # re-validate right before compiling
        lines.append(f"    _out[{i}] = {spec.equations[s]}")
    lines.append("    return _out")
    return "\n".join(lines) + "\n"


def compile_rhs(spec: ModelSpec) -> CompiledRhs:
    source = generate_source(spec)
    namespace: dict[str, object] = dict(_NAMESPACE)
    exec(compile(source, f"<rhs:{spec.name}>", "exec"), namespace)
    return CompiledRhs(spec=spec, fn=cast(RhsFn, namespace["rhs"]), source=source)
