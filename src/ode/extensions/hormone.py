"""Option a: estrogen driver (phase 4).

Step 1 is a gate, not the real coupling: :class:`ToyOmegaCycle` makes the clearance
rate follow a fixed cycle signal, omega(t) = omega * (1 + a_omega * s(t)), to test
whether cycle-phase-resolved data can separate omega from gamma and deltaE at all.
s(t) is a zero-mean cosine with period muE_period peaking at t = est_peak, so the
cycle-averaged clearance equals omega and the constant-influx surrogate is unchanged.

The real coupling (GynCycle, Arbelaez-Gomez et al. 2022) comes after the gate.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

# Same structure as the base kill term in spec.py, scaled by a_omega * s(t).
_SIGNAL = "cos(2 * pi * (t - est_peak) / muE_period)"
_EXTRA_KILL = f"omega * a_omega * {_SIGNAL} * (gamma * KA + (1 - gamma) * M1)"


@dataclass(frozen=True, slots=True)
class ToyOmegaCycle:
    """Gate extension: periodic modulation of immune clearance only (not deltaE)."""

    name: str = "toy_omega_cycle"

    def extra_states(self) -> tuple[str, ...]:
        return ()

    def extra_parameters(self) -> tuple[str, ...]:
        return ("a_omega", "est_peak")

    def extra_terms(self) -> Mapping[str, str]:
        return MappingProxyType(
            {"EF": f"-{_EXTRA_KILL} * EF", "EA": f"-{_EXTRA_KILL} * EA"}
        )

    def extra_initial_conditions(self) -> Mapping[str, str]:
        return MappingProxyType({})
