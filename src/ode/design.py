"""Phase 4b: experiment design for separating omega from gamma and deltaE.

Perturbation designs are in vitro killing assays of endometrial target cells:

- ``nk``      NK cells only (activated, concentration K)
- ``mac``     M1 macrophages only (concentration M)
- ``both``    NK cells and M1 macrophages together
- ``neither`` targets alone: spontaneous death over a longer culture

Readout model. Effector arms report *specific* lysis after time ``tau``, i.e. killing
above spontaneous death, as chromium-release and flow killing assays do:
``f = 1 - exp(-omega * (gamma * K + (1 - gamma) * M) * tau)``. The ``neither`` arm
reports the spontaneously dead fraction ``1 - exp(-deltaE * tau)``. Each readout is
log-normal with the same sd as the in vivo data.

Key assumption (flagged in every manifest): per-cell killing in the dish equals
omega in the peritoneum, and spontaneous death in culture equals deltaE. Neither is
established; both are needed to read an assay as a measurement of model parameters.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ode.rhs import FloatArray

# Effector concentrations (cells/mL) chosen at the model's default peritoneal KA
# steady state (~2.4e5), so assay and in vivo operate at comparable densities.
# These are design choices, not sourced values.
DEFAULT_K = 2.4e5
DEFAULT_M = 2.4e5
LYSIS_TAU = 4.0 / 24.0  # 4-hour killing assay, in days
CULTURE_TAU = 1.0  # 24-hour culture for spontaneous death, in days


@dataclass(frozen=True, slots=True)
class Arm:
    name: str
    K: float  # activated NK concentration in the well
    M: float  # M1 macrophage concentration in the well
    tau: float  # readout time (days)
    spontaneous: bool = False  # True: reports deltaE death, not specific lysis


ARMS: dict[str, Arm] = {
    "nk": Arm("nk", DEFAULT_K, 0.0, LYSIS_TAU),
    "mac": Arm("mac", 0.0, DEFAULT_M, LYSIS_TAU),
    "both": Arm("both", DEFAULT_K, DEFAULT_M, LYSIS_TAU),
    "neither": Arm("neither", 0.0, 0.0, CULTURE_TAU, spontaneous=True),
}

# Literature support for each arm (checked 2026-12-22). "flag" = no direct source.
# Oosterlynck 1991 (PMID 2065804): full text paywalled; abstract read via NCBI, numbers
# only from a secondary summary (rrmacademy.org).
FEASIBILITY: dict[str, str] = {
    "nk": (
        "partly supported: Oosterlynck et al. 1991, Fertil Steril 56:45-51, measured "
        "lymphocyte-mediated (not purified-NK) 51Cr lysis of autologous endometrium; "
        "NK dependence shown by anti-Leu-11b depletion (18.4% -> 3.1% in 5 women, "
        "secondary summary). Effector source, target cell type, E:T and donor spread "
        "not confirmed (paywalled)"
    ),
    "both": (
        "flag: no assay of NK cells plus M1 macrophages together at known densities "
        "found; Oosterlynck 1991 used lymphocytes, not macrophages"
    ),
    "mac": (
        "flag: no primary data on M1 killing of endometrial cells (phagocytosis "
        "assays only, e.g. PMC4097255, PMC6593754). Macrophage references from the "
        "user's review, to add, verify against primary: Beste 2014 Sci Transl Med; "
        "Bacci 2009 Am J Pathol; Capobianco 2013 Front Immunol (details garbled). "
        "None is a killing assay; they support macrophage-driven growth and "
        "cytokines, which the model already has via M2"
    ),
    "neither": (
        "flag: spontaneous apoptosis is measured in endometrial cell suspensions "
        "(Gebel et al. 1998, Fertil Steril 69:1042-1047, ELISA units), not as a rate"
    ),
}


@dataclass(frozen=True, slots=True)
class PooledEffect:
    """Pooled mean difference, patients minus controls, with 95% CI."""

    md: float
    lo: float
    hi: float
    i2: float
    n: int


# Azeze et al. 2024, F&S Reviews 5(2):100072, doi 10.1016/j.xfnr.2024.100072
# (PROSPERO CRD42022384060; 29 case-control and 2 cross-sectional studies, 13
# countries; mostly K562 targets). Verified by the user against the publisher
# abstract (ScienceDirect S2666571924000057), 2026-12-24.
META_CITE = "F&S Reviews 2024;5(2):100072, doi 10.1016/j.xfnr.2024.100072"
# NK cytotoxicity, % specific lysis
NK_LYSIS_META: dict[str, PooledEffect] = {
    "peritoneal fluid": PooledEffect(-9.94, -13.53, -6.34, 0.0, 110),
    "blood": PooledEffect(-8.01, -13.0, -3.02, 40.27, 187),
    "uterine": PooledEffect(-12.1, -17.95, -6.27, 16.75, 104),
}
PRIMARY_ANCHOR = "peritoneal fluid"  # the model's compartment, I2 0%
# blood NK cytotoxicity in lytic units: not % lysis, does not convert below
NK_LYTIC_UNITS_META = PooledEffect(-2.77, -3.91, -1.63, 0.0, 74)
# NK cell percentages
NK_PERCENT_META: dict[str, PooledEffect] = {
    "blood": PooledEffect(1.94, -0.52, 4.39, 94.52, 915),
    "peritoneal fluid": PooledEffect(2.12, -5.26, 9.5, 96.59, 397),
    "uterine": PooledEffect(3.91, 1.63, 6.19, 0.0, 149),
}

# Oosterlynck 1991 (one study): lysis of autologous endometrium, controls vs
# patients, roughly AUTOLOGOUS_FOLD in rate (user's reading); and lysis of patients'
# endometrial cells by heterologous male-donor effectors, %, by stage. The abstract
# (PMID 2065804) says the decrease persisted, less pronounced, with heterologous
# effectors, and attributes part of the defect to endometrial resistance; the numbers
# are from a secondary summary, NOT verified.
AUTOLOGOUS_FOLD = 4.0
HETEROLOGOUS_LYSIS = (18.7, 22.3, 11.2, 11.7)


def lysis_rate_ratio(control: float, diff_pct: float) -> float:
    """Control / patient killing-rate ratio implied by a lysis difference.

    Uses the brief's rule rate = -ln(1 - f) / duration at equal duration and
    density. Crude: ignores E:T, target cell type and assay saturation.
    """
    return math.log1p(-control) / math.log1p(-(control + diff_pct / 100.0))


# Assay conditions that modify an arm rather than add kinetics. Same readout model.
CONDITIONS: dict[str, str] = {
    "washed": (
        "nk and mac arms with washed effector cells in standard medium: the dish "
        "killing rate that kappa refers to"
    ),
    "own_pf": (
        "nk and mac arms with the same effectors in the donor's own cell-free "
        "peritoneal fluid. Run per donor beside 'washed'; the within-donor "
        "difference between the two conditions is the empirical handle on "
        "group-differential kappa. flag: feasibility unsourced beyond Oosterlynck "
        "et al. 1993, Obstet Gynecol 82:206-212 (PMID 8336865; endometriosis "
        "peritoneal fluid suppressed NK killing, K562 targets only) and Oosterlynck "
        "et al. 1994, Acta Obstet Gynecol Scand 73:333-337 (PMID 8160542; NK "
        "activity stayed low 3-4 months after lesion excision, n = 15)"
    ),
}


def log_readout(
    arm: Arm,
    omega: float,
    gamma: float,
    delta_e: float,
    kappa_nk: float = 1.0,
    kappa_mac: float = 1.0,
) -> float:
    """``kappa_*`` = omega_vivo / omega_dish per effector type (1: dish = vivo)."""
    if arm.spontaneous:
        rate = delta_e
    else:
        rate = omega * (gamma * arm.K / kappa_nk + (1 - gamma) * arm.M / kappa_mac)
    return math.log(max(-math.expm1(-rate * arm.tau), 1e-300))


def readouts(
    arms: Sequence[Arm],
    values: Mapping[str, float],
    kappa: Mapping[str, float] | None = None,
) -> FloatArray:
    """Log readouts. ``kappa`` ({"nk": .., "mac": ..}) miscalibrates the dish."""
    k = kappa or {}
    return np.array(
        [
            log_readout(
                a,
                values["omega"],
                values["gamma"],
                values["deltaE"],
                float(k.get("nk", 1.0)),
                float(k.get("mac", 1.0)),
            )
            for a in arms
        ]
    )


def designs(names: Iterable[str] = ARMS) -> list[tuple[str, ...]]:
    """Every non-empty subset of assay arms, smallest first."""
    ns = list(names)
    return [c for k in range(1, len(ns) + 1) for c in itertools.combinations(ns, k)]


# ------------------------------------------------- assay-only profile (exact, cheap)


@dataclass(frozen=True, slots=True)
class AssayProfile:
    x: FloatArray  # log10 omega grid
    nll: FloatArray  # profiled over gamma and deltaE (grid search)


def assay_only_profile(
    arms: Sequence[Arm],
    truth: Mapping[str, float],
    bounds: Mapping[str, tuple[float, float]],  # log10 bounds per parameter
    sigma: float,
    n_omega: int = 201,
    n_other: int = 241,
) -> AssayProfile:
    """Profile log10 omega using only the assays, minimising over gamma and deltaE by
    dense grid search (3 parameters, closed-form model: no local-minimum risk)."""
    data = readouts(arms, truth)
    xs = np.linspace(*bounds["omega"], n_omega)
    g = 10.0 ** np.linspace(*bounds["gamma"], n_other)
    d = 10.0 ** np.linspace(*bounds["deltaE"], n_other)
    G, D = np.meshgrid(g, d, indexing="ij")
    out = np.empty(n_omega)
    for i, lw in enumerate(xs):
        w = 10.0**lw
        r = np.zeros_like(G)
        for a, y in zip(arms, data, strict=True):
            rate = D if a.spontaneous else w * (G * a.K + (1 - G) * a.M)
            r += (
                (np.log(np.maximum(-np.expm1(-rate * a.tau), 1e-300)) - y) / sigma
            ) ** 2
        out[i] = 0.5 * float(r.min())
    return AssayProfile(x=xs, nll=out)


# -------------------------------------------------- structural (local, numerical)


@dataclass(frozen=True, slots=True)
class RankResult:
    names: tuple[str, ...]
    singular_values: FloatArray  # of the column-normalised sensitivity matrix
    rank: int
    identifiable: dict[str, bool]  # rank drops when the column is removed
    null_vector: FloatArray  # right singular vector of the smallest singular value


def sensitivity_rank(
    S: FloatArray, names: Sequence[str], rtol: float = 1e-7
) -> RankResult:
    """Local structural identifiability from a noise-free sensitivity matrix.

    S[i, j] = d log(observation i) / d log10(parameter j). Columns are normalised so
    the test is scale-free. A parameter is locally identifiable iff removing its
    column lowers the numerical rank. This is a numerical test at one point, not a
    symbolic proof.
    """
    norms = np.linalg.norm(S, axis=0)
    norms[norms == 0] = 1.0
    Sn = S / norms
    sv = np.linalg.svd(Sn, compute_uv=False)
    tol = rtol * (sv[0] if sv.size else 1.0)
    rank = int(np.sum(sv > tol))
    ident: dict[str, bool] = {}
    for j, n in enumerate(names):
        sub = np.delete(Sn, j, axis=1)
        sv_sub = np.linalg.svd(sub, compute_uv=False)
        ident[n] = rank > int(np.sum(sv_sub > tol))
    _, _, vt = np.linalg.svd(Sn)
    return RankResult(tuple(names), sv, rank, ident, vt[-1])


def assay_jacobian(
    arms: Sequence[Arm],
    truth: Mapping[str, float],
    names: Sequence[str],
    h: float = 1e-6,
) -> FloatArray:
    """d log readout / d log10 parameter, central differences (closed-form model)."""
    J = np.zeros((len(arms), len(names)))
    for j, n in enumerate(names):
        if n not in ("omega", "gamma", "deltaE"):
            continue
        up, dn = dict(truth), dict(truth)
        up[n] = truth[n] * 10.0**h
        dn[n] = truth[n] * 10.0 ** (-h)
        J[:, j] = (readouts(arms, up) - readouts(arms, dn)) / (2 * h)
    return J
