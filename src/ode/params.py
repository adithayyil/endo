"""Load and validate parameters with provenance.

Every entry in a parameter file carries value, sweep bounds and where it came from.
A parameter marked ``todo = true`` has not been pulled from its source yet, and any
attempt to use it in a run raises :class:`TodoParameterError`.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

REQUIRED_KEYS = ("value", "lo", "hi", "source", "borrowed", "todo")
OPTIONAL_KEYS = ("units", "description", "note", "basis")
# Where a value comes from, per the "Source and type" column of SI Table S1:
#   data     measured (human, in vitro or animal data)
#   derived  computed from other values via steady-state equations (SI S2)
#   model    taken from another mathematical model (cancer/viral); borrowed = true
#   guess    the authors' guess
#   protocol simulation protocol constant (initial conditions, shedding shape)
#   toy      a placeholder for a method test (e.g. the phase 4 gate); never a claim
BASES = frozenset({"data", "derived", "model", "guess", "protocol", "toy"})


class ParameterFileError(ValueError):
    """The parameter file is malformed."""


class TodoParameterError(RuntimeError):
    """A run tried to use a parameter that is still marked ``todo``."""


@dataclass(frozen=True, slots=True)
class Param:
    name: str
    value: float
    lo: float
    hi: float
    source: str
    borrowed: bool
    todo: bool
    units: str = ""
    description: str = ""
    note: str = ""
    basis: str = ""


@dataclass(frozen=True, slots=True)
class ParamSet:
    params: Mapping[str, Param]
    path: Path | None = None

    def __getitem__(self, name: str) -> Param:
        return self.params[name]

    def __contains__(self, name: object) -> bool:
        return name in self.params

    def names(self) -> tuple[str, ...]:
        return tuple(self.params)

    def todos(self) -> tuple[str, ...]:
        return tuple(n for n, p in self.params.items() if p.todo)

    def require_ready(self, names: Iterable[str]) -> None:
        """Raise if any of ``names`` is missing or still ``todo``."""
        wanted = tuple(names)
        missing = [n for n in wanted if n not in self.params]
        if missing:
            raise ParameterFileError(f"parameters not defined: {', '.join(missing)}")
        pending = [n for n in wanted if self.params[n].todo]
        if pending:
            raise TodoParameterError(
                f"parameters still marked todo: {', '.join(pending)}"
            )

    def values(self, names: Iterable[str]) -> dict[str, float]:
        """Values for ``names``, after checking none are ``todo``."""
        wanted = tuple(names)
        self.require_ready(wanted)
        return {n: self.params[n].value for n in wanted}


def _as_float(name: str, key: str, raw: object) -> float:
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ParameterFileError(f"[{name}].{key} must be a number, got {raw!r}")
    out = float(raw)
    if not math.isfinite(out):
        raise ParameterFileError(f"[{name}].{key} must be finite")
    return out


def _parse_entry(name: str, raw: Mapping[str, Any]) -> Param:
    missing = [k for k in REQUIRED_KEYS if k not in raw]
    if missing:
        raise ParameterFileError(f"[{name}] missing keys: {', '.join(missing)}")
    unknown = sorted(set(raw) - set(REQUIRED_KEYS) - set(OPTIONAL_KEYS))
    if unknown:
        raise ParameterFileError(f"[{name}] unknown keys: {', '.join(unknown)}")
    for key in ("borrowed", "todo"):
        if not isinstance(raw[key], bool):
            raise ParameterFileError(f"[{name}].{key} must be a boolean")
    for key in ("source", *OPTIONAL_KEYS):
        if key in raw and not isinstance(raw[key], str):
            raise ParameterFileError(f"[{name}].{key} must be a string")
    if "basis" in raw and raw["basis"] not in BASES:
        raise ParameterFileError(f"[{name}].basis must be one of {sorted(BASES)}")
    return Param(
        name=name,
        value=_as_float(name, "value", raw["value"]),
        lo=_as_float(name, "lo", raw["lo"]),
        hi=_as_float(name, "hi", raw["hi"]),
        source=raw["source"],
        borrowed=raw["borrowed"],
        todo=raw["todo"],
        units=raw.get("units", ""),
        description=raw.get("description", ""),
        note=raw.get("note", ""),
        basis=raw.get("basis", ""),
    )


def parse(data: Mapping[str, Any], path: Path | None = None) -> ParamSet:
    params: dict[str, Param] = {}
    for name, raw in data.items():
        if not isinstance(raw, Mapping):
            raise ParameterFileError(f"top-level key {name!r} must be a table")
        params[name] = _parse_entry(name, raw)  # pyright: ignore[reportUnknownArgumentType]
    return ParamSet(params=MappingProxyType(params), path=path)


def load(path: Path) -> ParamSet:
    with path.open("rb") as fh:
        return parse(tomllib.load(fh), path=path)


def merge(*psets: ParamSet) -> ParamSet:
    """Combine parameter sets (e.g. base + an extension). Duplicate names raise."""
    out: dict[str, Param] = {}
    for ps in psets:
        dup = set(out) & set(ps.params)
        if dup:
            raise ParameterFileError(f"parameters defined twice: {sorted(dup)}")
        out.update(ps.params)
    return ParamSet(params=MappingProxyType(out), path=None)


def lint(pset: ParamSet, *, release: bool = False) -> list[str]:
    """Return a list of problems. Empty means the file passes.

    Non-todo entries must have ``lo <= value <= hi`` and a non-empty source.
    With ``release=True`` any ``todo`` entry is itself a problem.
    """
    problems: list[str] = []
    for p in pset.params.values():
        if p.todo:
            if release:
                problems.append(f"[{p.name}] still marked todo")
            continue
        if not p.source.strip():
            problems.append(f"[{p.name}] has no source")
        if not p.lo <= p.value <= p.hi:
            problems.append(f"[{p.name}] value {p.value} outside [{p.lo}, {p.hi}]")
    return problems
