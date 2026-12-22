from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import pytest

from ode.spec import BASE_STATES, ModelSpec, SpecError, extend, names_in, parse_formula


def test_base_states() -> None:
    assert BASE_STATES == ("M0", "M1", "M2", "K0", "KA", "E0", "EF", "EA")


def test_names_in() -> None:
    assert names_in("a * exp(-b * t) + max(c, 0)") == {"a", "b", "c", "t"}
    assert names_in("sin(pi * t / p) ** 2") == {"t", "p"}


@pytest.mark.parametrize(
    "formula",
    [
        "__import__('os')",
        "a.b",
        "a[0]",
        "lambda: 1",
        "a if b else c",
        "open(1)",
        "'s'",
        "True",
        "a < b",
        "exp(x=1)",
    ],
)
def test_disallowed_syntax(formula: str) -> None:
    with pytest.raises(SpecError):
        parse_formula(formula)


def _spec(**kw: object) -> ModelSpec:
    base: dict[str, object] = {
        "name": "s",
        "states": ("x",),
        "parameters": ("k",),
        "equations": MappingProxyType({"x": "-k * x"}),
    }
    base.update(kw)
    return ModelSpec(**base)  # type: ignore[arg-type]


def test_valid(toy: ModelSpec) -> None:
    assert toy.states == ("x", "y")
    assert len(toy.fingerprint()) == 64


@pytest.mark.parametrize(
    "kw",
    [
        {"equations": MappingProxyType({"x": "-q * x"})},  # undeclared name
        {"equations": MappingProxyType({})},  # missing equation
        {"parameters": ("x",)},  # clash
        {"states": ("t",), "equations": MappingProxyType({"t": "0"})},  # reserved
        {"initial_conditions": MappingProxyType({"x": "x"})},  # IC uses a state
    ],
)
def test_invalid(kw: dict[str, object]) -> None:
    with pytest.raises(SpecError):
        _spec(**kw)


@dataclass
class Leak:
    name: str = "leak"
    terms: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({"x": "-g * x", "z": "g * x"})
    )

    def extra_states(self) -> tuple[str, ...]:
        return ("z",)

    def extra_parameters(self) -> tuple[str, ...]:
        return ("g",)

    def extra_terms(self) -> Mapping[str, str]:
        return self.terms

    def extra_initial_conditions(self) -> Mapping[str, str]:
        return MappingProxyType({})


def test_extend_leaves_base_untouched(toy: ModelSpec) -> None:
    before = toy.fingerprint()
    ext = extend(toy, Leak())
    assert toy.fingerprint() == before
    assert ext.states == ("x", "y", "z")
    assert ext.equations["z"] == "(0) + (g * x)"


def test_fingerprint_changes(toy: ModelSpec) -> None:
    assert extend(toy, Leak()).fingerprint() != toy.fingerprint()
