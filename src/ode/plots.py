# pyright: basic
# matplotlib stubs are partial; strict mode only adds noise in this module.
"""Figures for the reproduction (needs the ``plot`` extra). Hypotheses, not clinical."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from ode.repro import Branch, Timeseries
from ode.spec import BASE_STATES

_EA = BASE_STATES.index("EA")
_COLORS = ("#2a6fdb", "#e0832b", "#3a9e5c", "#b8457a", "#6b5fc7", "#8c8c8c")


def _save(fig: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def timeseries_panel(series: Sequence[Timeseries], path: Path, title: str) -> Path:
    """Attached endometrial cells EA(t) in the cyclic system, log scale."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharex=True)
    groups = (("M0", "M1", "M2"), ("K0", "KA"), ("EF", "EA"))
    for ax, names in zip(axes, groups, strict=True):
        for k, ts in enumerate(series):
            for j, name in enumerate(names):
                i = BASE_STATES.index(name)
                style = ("-", "--", ":")[j]
                ax.plot(
                    ts.t,
                    np.maximum(ts.y[i], 1e-6),
                    style,
                    color=_COLORS[k % len(_COLORS)],
                    lw=1.1,
                    label=f"{name}, {ts.label}" if len(series) > 1 else name,
                )
        ax.set_yscale("log")
        ax.set_xlabel("time (days)")
        ax.set_title(" / ".join(names))
    axes[0].set_ylabel("cells/mL")
    axes[-1].legend(fontsize=7, loc="best")
    fig.suptitle(title)
    return _save(fig, path)


def ea_traces(series: Sequence[Timeseries], path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for k, ts in enumerate(series):
        ax.plot(
            ts.t,
            np.maximum(ts.y[_EA], 1e-6),
            color=_COLORS[k % len(_COLORS)],
            lw=1.2,
            label=ts.label,
        )
    ax.set_yscale("log")
    ax.set_xlabel("time in cyclic system (days)")
    ax.set_ylabel("EA, attached endometrial cells/mL")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return _save(fig, path)


def sweep_heatmaps(data: Mapping[str, np.ndarray[Any, Any]], path: Path) -> Path:
    """Disease-free region (criterion) and log10 mean EA, one column per rho0."""
    lw = data["log10_omega"]
    lb = data["log10_beta1"]
    rho0 = data["rho0"]
    ea = np.log10(np.maximum(data["cyc_mean"][..., _EA], 1e-6))
    n = len(rho0)
    fig, axes = plt.subplots(
        2, n, figsize=(4.6 * n, 8.0), squeeze=False, layout="constrained"
    )
    extent = (float(lb[0]), float(lb[-1]), float(lw[0]), float(lw[-1]))
    vmin, vmax = float(np.nanmin(ea)), float(np.nanmax(ea))
    cmap = ListedColormap(["#c44e52", "#dbe9f6"])
    im = None
    for j in range(n):
        top, bot = axes[0, j], axes[1, j]
        top.imshow(
            data["low_ea"][j].astype(float),
            origin="lower",
            extent=extent,
            aspect="auto",
            cmap=cmap,
            vmin=0,
            vmax=1,
        )
        top.set_title(f"rho0 = {rho0[j]:g}: criterion")
        im = bot.imshow(
            ea[j], origin="lower", extent=extent, aspect="auto", vmin=vmin, vmax=vmax
        )
        bot.contour(
            lb,
            lw,
            data["low_ea"][j].astype(float),
            levels=[0.5],
            colors="white",
            linewidths=1.0,
        )
        bot.set_title(f"rho0 = {rho0[j]:g}: cycles 10-13 mean EA")
        for ax in (top, bot):
            ax.set_xlabel("log10 beta1 (detection)")
        top.set_ylabel("log10 omega (clearance)")
        bot.set_ylabel("log10 omega (clearance)")
    if im is not None:
        fig.colorbar(
            im, ax=axes[1, :].tolist(), shrink=0.8, label="log10 EA (cells/mL)"
        )
    fig.suptitle(
        "red = disease (growth >= clearance), blue = low EA; "
        "white line = criterion boundary",
        fontsize=10,
    )
    return _save(fig, path)


def rho0_effect(data: Mapping[str, np.ndarray[Any, Any]], path: Path) -> Path:
    """Fraction of the (omega, beta1) grid in the disease state, per rho0."""
    rho0 = data["rho0"]
    frac = 1.0 - data["low_ea"].reshape(len(rho0), -1).mean(axis=1)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.bar([f"{r:g}" for r in rho0], frac, color=_COLORS[0])
    ax.set_xlabel("rho0 (retrograde shed proportion)")
    ax.set_ylabel("fraction of grid with disease")
    ax.set_ylim(0, 1)
    for k, f in enumerate(frac):
        ax.text(k, f + 0.02, f"{f:.3f}", ha="center", fontsize=9)
    return _save(fig, path)


def hysteresis(
    branches: Mapping[str, tuple[Branch, Branch]], path: Path, param: str
) -> Path:
    fig, axes = plt.subplots(1, len(branches), figsize=(5.5 * len(branches), 3.8))
    axes_list = np.atleast_1d(axes).tolist()
    for ax, (label, (up, down)) in zip(axes_list, branches.items(), strict=True):
        ax.plot(
            up.log10_param,
            np.maximum(up.state[:, _EA], 1e-6),
            "-o",
            ms=2.5,
            color=_COLORS[0],
            label=f"{param} increasing",
        )
        ax.plot(
            down.log10_param,
            np.maximum(down.state[:, _EA], 1e-6),
            "-s",
            ms=2.5,
            color=_COLORS[1],
            label=f"{param} decreasing",
        )
        ax.set_yscale("log")
        ax.set_xlabel(f"log10 {param}")
        ax.set_ylabel("steady-state EA (cells/mL)")
        ax.set_title(label)
        ax.legend(fontsize=8)
    return _save(fig, path)


def morris(fs: Sequence[Any], res: Mapping[str, Mapping[str, Any]], path: Path) -> Path:
    """mu* (overall influence) vs sigma (nonlinearity), one panel per output."""
    names = [f.name for f in fs]
    fig, axes = plt.subplots(
        1, len(res), figsize=(5.2 * len(res), 4.4), squeeze=False, layout="constrained"
    )
    for ax, (out, r) in zip(axes[0], res.items(), strict=True):
        mu, sg = r["mu_star"], r["sigma"]
        ax.scatter(mu, sg, s=14, color=_COLORS[0])
        top = set(np.argsort(-mu)[:8].tolist())
        for i, n in enumerate(names):
            if i in top:
                ax.annotate(n, (mu[i], sg[i]), fontsize=8, xytext=(3, 3),
                            textcoords="offset points")  # fmt: skip
        ax.set_xlabel("mu* (mean |elementary effect|)")
        ax.set_ylabel("sigma")
        ax.set_title(out)
    fig.suptitle("Morris screen (inputs in log10 units where log-uniform)")
    return _save(fig, path)


def sobol(fs: Sequence[Any], res: Mapping[str, Mapping[str, Any]], path: Path) -> Path:
    names = [f.name for f in fs]
    x = np.arange(len(names))
    fig, axes = plt.subplots(
        1, len(res), figsize=(5.2 * len(res), 4.0), squeeze=False, layout="constrained"
    )
    for ax, (out, r) in zip(axes[0], res.items(), strict=True):
        w = 0.4
        ax.bar(x - w / 2, r["S1"], w, yerr=r["S1_conf"], color=_COLORS[0], label="S1")
        ax.bar(x + w / 2, r["ST"], w, yerr=r["ST_conf"], color=_COLORS[1], label="ST")
        ax.set_xticks(x, names, rotation=60, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title(out)
        ax.legend(fontsize=8)
    fig.suptitle("Sobol indices: S1 = alone, ST = including interactions")
    return _save(fig, path)


def marginal_disease(
    fs: Sequence[Any], U: Any, disease: Any, path: Path, bins: int = 10
) -> Path:
    """P(disease) across each factor's range, averaging over all other factors."""
    fig, ax = plt.subplots(figsize=(6.4, 4.0), layout="constrained")
    for j, f in enumerate(fs):
        u = U[:, j]
        edges = np.quantile(u, np.linspace(0, 1, bins + 1))
        idx = np.clip(np.searchsorted(edges, u, side="right") - 1, 0, bins - 1)
        p = np.array([disease[idx == b].mean() for b in range(bins)])
        lw = 2.4 if f.name in ("omega", "beta1", "rho0") else 0.9
        ax.plot((np.arange(bins) + 0.5) / bins, p, lw=lw, label=f.name)
    ax.set_xlabel("position within the factor's range (quantile)")
    ax.set_ylabel("P(disease)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("disease probability, other factors marginalised")
    return _save(fig, path)


def profiles(
    profs: Mapping[str, Sequence[Any]], truth: Any, prob: Any, path: Path, title: str
) -> Path:
    """Profile likelihoods: delta nll vs log10 value, with the 95% threshold."""
    from ode.identifiability import THRESHOLD

    n = len(profs)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(4.0 * cols, 3.0 * rows),
        squeeze=False,
        layout="constrained",
    )
    for k, (name, pts) in enumerate(profs.items()):
        ax = axes[k // cols, k % cols]
        xs = np.array([p.x for p in pts])
        d = np.array([p.nll for p in pts])
        d = d - d.min()
        ax.plot(xs, np.minimum(d, 50), "-o", ms=3, color=_COLORS[0])
        ax.axhline(THRESHOLD, color=_COLORS[1], ls="--", lw=1)
        j = list(prob.names).index(name)
        ax.axvline(truth[j], color="#555555", ls=":", lw=1)
        ax.set_xlim(prob.lo[j], prob.hi[j])
        ax.set_ylim(0, max(5.0, min(float(d.max()), 50.0)) * 1.05)
        ax.set_title(name)
        ax.set_xlabel(f"log10 {name}")
    for k in range(n, rows * cols):
        axes[k // cols, k % cols].axis("off")
    for r in range(rows):
        axes[r, 0].set_ylabel("delta nll")
    fig.suptitle(
        f"profile likelihood ({title}); dashed = 95% threshold, dotted = truth"
    )
    return _save(fig, path)
