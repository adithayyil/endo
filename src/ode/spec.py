"""Model definition: the single source of truth for states, parameters and equations.

Equations are infix formula strings over state names, parameter names and time ``t``,
e.g. ``"beta1 * M0 * EF - mu * M1"``. They are parsed and validated with :mod:`ast`, so
the same text compiles to a numpy right-hand side (:mod:`ode.rhs`) and translates to
SBML (:mod:`ode.sbml`) without the two drifting apart.

Allowed syntax: numbers, names, ``+ - * / **``, unary minus, parentheses, and calls to
the functions in :data:`ALLOWED_FUNCTIONS`; ``pi`` is the only named constant.
"""

from __future__ import annotations

import ast
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Protocol

ALLOWED_FUNCTIONS = frozenset({"exp", "log", "sqrt", "sin", "cos", "min", "max"})
CONSTANTS = frozenset({"pi"})
TIME = "t"
_RESERVED = ALLOWED_FUNCTIONS | CONSTANTS | {TIME}
_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
_ALLOWED_UNARY = (ast.USub, ast.UAdd)
_OPERATOR_NODES = (*_ALLOWED_BINOPS, *_ALLOWED_UNARY, ast.Load)

# The eight states of the Miller et al. 2025 model, in solver order.
BASE_STATES: tuple[str, ...] = (
    "M0",  # resting macrophages
    "M1",  # pro-inflammatory macrophages
    "M2",  # pro-repair macrophages
    "K0",  # resting NK cells
    "KA",  # activated NK cells
    "E0",  # eutopic endometrial cells
    "EF",  # endometrial cells in peritoneal fluid
    "EA",  # attached endometrial cells (early lesion)
)


class SpecError(ValueError):
    """The model spec is inconsistent."""


def _empty() -> Mapping[str, str]:
    return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class ModelSpec:
    name: str
    states: tuple[str, ...]
    parameters: tuple[str, ...]
    equations: Mapping[str, str]  # state -> d(state)/dt
    # state -> formula over parameters; empty until filled from the source
    initial_conditions: Mapping[str, str] = field(default_factory=_empty)

    def __post_init__(self) -> None:
        validate(self)

    def fingerprint(self) -> str:
        """Stable hash of the model content, used in result cache keys."""
        payload = {
            "states": self.states,
            "parameters": self.parameters,
            "equations": dict(sorted(self.equations.items())),
            "initial_conditions": dict(sorted(self.initial_conditions.items())),
        }
        blob = json.dumps(payload, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()


class Extension(Protocol):
    """Hook for model extensions: add states, parameters and terms, never remove."""

    @property
    def name(self) -> str: ...
    def extra_states(self) -> tuple[str, ...]: ...
    def extra_parameters(self) -> tuple[str, ...]: ...
    def extra_terms(self) -> Mapping[str, str]: ...  # state -> term added to its RHS
    def extra_initial_conditions(self) -> Mapping[str, str]: ...


def parse_formula(formula: str) -> ast.Expression:
    """Parse ``formula`` and reject anything outside the allowed syntax."""
    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as exc:
        raise SpecError(f"cannot parse formula {formula!r}: {exc.msg}") from exc
    for node in ast.walk(tree):
        if isinstance(node, (ast.Expression, ast.Name, *_OPERATOR_NODES)):
            continue
        if isinstance(node, ast.Constant):
            v: object = node.value
            if isinstance(v, int | float) and not isinstance(v, bool):
                continue
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, _ALLOWED_BINOPS):
                continue
        elif isinstance(node, ast.UnaryOp):
            if isinstance(node.op, _ALLOWED_UNARY):
                continue
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ALLOWED_FUNCTIONS
            and not node.keywords
        ):
            continue
        raise SpecError(f"disallowed syntax {type(node).__name__} in {formula!r}")
    return tree


def names_in(formula: str) -> frozenset[str]:
    """Free names in ``formula``, excluding functions and constants (``t`` included)."""
    return frozenset(
        n.id
        for n in ast.walk(parse_formula(formula))
        if isinstance(n, ast.Name)
        and n.id not in ALLOWED_FUNCTIONS
        and n.id not in CONSTANTS
    )


def _check_names(kind: str, names: tuple[str, ...]) -> None:
    if len(set(names)) != len(names):
        raise SpecError(f"duplicate {kind} names")
    for n in names:
        if not n.isidentifier() or n.startswith("_") or n in _RESERVED:
            raise SpecError(f"invalid {kind} name {n!r}")


def validate(spec: ModelSpec) -> None:
    _check_names("state", spec.states)
    _check_names("parameter", spec.parameters)
    clash = set(spec.states) & set(spec.parameters)
    if clash:
        raise SpecError(f"names used as both state and parameter: {sorted(clash)}")
    if set(spec.equations) != set(spec.states):
        raise SpecError("equations must be given for exactly the declared states")
    known = set(spec.states) | set(spec.parameters) | {TIME}
    for state, formula in spec.equations.items():
        unknown = names_in(formula) - known
        if unknown:
            raise SpecError(f"d{state}/dt uses undeclared names {sorted(unknown)}")
    params = set(spec.parameters)
    for state, formula in spec.initial_conditions.items():
        if state not in spec.states:
            raise SpecError(f"initial condition for undeclared state {state!r}")
        unknown = names_in(formula) - params
        if unknown:
            raise SpecError(f"{state}(0) uses non-parameter names {sorted(unknown)}")


def extend(spec: ModelSpec, ext: Extension) -> ModelSpec:
    """Return a new spec with ``ext`` applied. ``spec`` itself is not modified."""
    equations = dict(spec.equations)
    for state in ext.extra_states():
        if state in equations:
            raise SpecError(f"extension {ext.name!r} redeclares state {state!r}")
        equations[state] = "0"
    for state, term in ext.extra_terms().items():
        if state not in equations:
            raise SpecError(f"extension {ext.name!r} adds a term to unknown {state!r}")
        equations[state] = f"({equations[state]}) + ({term})"
    return ModelSpec(
        name=f"{spec.name}+{ext.name}",
        states=spec.states + ext.extra_states(),
        parameters=spec.parameters + ext.extra_parameters(),
        equations=MappingProxyType(equations),
        initial_conditions=MappingProxyType(
            {**spec.initial_conditions, **ext.extra_initial_conditions()}
        ),
    )


# Parameters of the base model, in the order of upstream default_parameters.m.
BASE_PARAMETERS: tuple[str, ...] = (
    "muM", "muK", "etaE", "etaK", "etaM", "deltaM", "deltaK", "deltaE0", "deltaE",
    "sigma", "MC", "KC", "EC", "CM1", "CM2", "CKA", "beta2", "beta12", "beta21",
    "thetaM", "thetaK", "gamma", "rhoF", "muE", "omega", "beta1", "rho0",
)  # fmt: skip

# Hard-coded constants of the cyclic influx in fn_immune_ode_system.m, made explicit.
CYCLIC_PARAMETERS: tuple[str, ...] = ("muE_amp", "muE_phase", "muE_period", "muE_power")

# muE(t) for cyclic influx: (2*10^4) .* (sin(pi*(t+12)/28)).^160 upstream.
CYCLIC_INFLUX = "muE_amp * sin(pi * (t + muE_phase) / muE_period) ** muE_power"

# Shared sub-expressions, written out the same way as the matlab source.
_MTOT = "(M0 + M1 + M2)"
_ETOT = "(EF + EA)"
_KILL = "omega * (gamma * KA + (1 - gamma) * M1)"

# Transcribed from upstream matlab_code/fn_immune_ode_system.m (zenodo 15353771, v1.0).
# Y order there: [M0, M1, M2, K0, KA, E0, EF, EA], same as BASE_STATES.
_BASE_EQUATIONS: dict[str, str] = {
    "M0": (
        f"muM + etaM * (1 - {_MTOT} / MC) * {_MTOT} - beta1 * {_ETOT} * M0"
        " - thetaM * (KA / (CKA + KA)) * M0 - beta2 * M0 - deltaM * M0"
    ),
    "M1": (
        f"beta1 * {_ETOT} * M0 + thetaM * (KA / (CKA + KA)) * M0"
        " + beta21 * M2 - beta12 * M1 - deltaM * M1"
    ),
    "M2": "beta2 * M0 + beta12 * M1 - beta21 * M2 - deltaM * M2",
    "K0": "muK - thetaK * K0 * (M1 / (CM1 + M1)) - deltaK * K0",
    "KA": (
        "thetaK * K0 * (M1 / (CM1 + M1)) + etaK * (1 - (KA + K0) / KC) * KA"
        f" - sigma * {_ETOT} * KA - deltaK * KA"
    ),
    "E0": "{muE} - deltaE0 * (rho0 * E0 + (1 - rho0) * E0)",
    "EF": f"deltaE0 * rho0 * E0 - {_KILL} * EF - rhoF * EF - deltaE * EF",
    "EA": (
        "rhoF * EF + etaE * (1 - EA / EC) * (M2 / (CM2 + M2)) * EA"
        f" - {_KILL} * EA - deltaE * EA"
    ),
}

# Initial conditions from the upstream run scripts (y0 in script_parameter_sweep.m).
INITIAL_CONDITION_PARAMS: dict[str, str] = {s: f"ic_{s}" for s in BASE_STATES}


def base_model(*, cyclic: bool = False) -> ModelSpec:
    """The Miller et al. 2025 model.

    ``cyclic=False`` is the constant-influx system (``muE`` is a parameter);
    ``cyclic=True`` replaces ``muE`` with the menstrual-cycle pulse train, matching
    ``constMuE = false`` upstream.
    """
    mu_e = f"({CYCLIC_INFLUX})" if cyclic else "muE"
    equations = {k: v.replace("{muE}", mu_e) for k, v in _BASE_EQUATIONS.items()}
    params = BASE_PARAMETERS + (CYCLIC_PARAMETERS if cyclic else ())
    params += tuple(INITIAL_CONDITION_PARAMS.values())
    return ModelSpec(
        name="miller2025" + ("-cyclic" if cyclic else "-constant"),
        states=BASE_STATES,
        parameters=params,
        equations=MappingProxyType(equations),
        initial_conditions=MappingProxyType(INITIAL_CONDITION_PARAMS),
    )
