"""``endo`` command line: run, sweep, collect, sens, ident, export, params."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from ode import __version__, runner
from ode import params as params_mod
from ode.rhs import CompiledRhs

app = typer.Typer(
    help="Miller et al. 2025 endometriosis immune-onset ODE model. "
    "Outputs are hypotheses, not medical advice.",
    no_args_is_help=True,
)
params_app = typer.Typer(help="Inspect and lint parameter files.", no_args_is_help=True)
app.add_typer(params_app, name="params")
repro_app = typer.Typer(
    help="Reproduce Miller et al. 2025 figures (needs the plot extra).",
    no_args_is_help=True,
)
app.add_typer(repro_app, name="repro")

console = Console()
err = Console(stderr=True)

DEFAULT_PARAMS = Path("data/params/base.toml")
DEFAULT_RESULTS = Path("results")

ConfigArg = Annotated[Path, typer.Argument(exists=True, dir_okay=False)]


def _version(value: bool) -> None:
    if value:
        console.print(__version__)
        raise typer.Exit


@app.callback()
def main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True)
    ] = False,
) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


def _todo(what: str, phase: str) -> None:
    err.print(f"[yellow]{what} is not implemented yet ({phase}, see ARCH.md)[/]")
    raise typer.Exit(code=2)


def _model(cfg: runner.ExperimentConfig) -> CompiledRhs:
    try:
        return runner.resolve_model(cfg)
    except NotImplementedError as exc:
        err.print(f"[yellow]{escape(str(exc))}[/]")
        raise typer.Exit(code=2) from exc


@app.command()
def run(config: ConfigArg) -> None:
    """Solve the model once for a config."""
    _ = runner.load_config(config)
    _todo("run", "phase 1")


@app.command()
def sweep(
    config: ConfigArg,
    backend: Annotated[str, typer.Option(help="local or slurm")] = "local",
    workers: Annotated[int | None, typer.Option(help="local worker count")] = None,
    emit_sbatch: Annotated[
        bool, typer.Option(help="print the sbatch script and exit")
    ] = False,
    remote_workdir: Annotated[str, typer.Option(help="repo path on the cluster")] = "",
    results: Annotated[Path, typer.Option()] = DEFAULT_RESULTS,
) -> None:
    """Run a parameter sweep, locally or as a slurm job array."""
    if backend not in ("local", "slurm"):
        raise typer.BadParameter("backend must be local or slurm")
    cfg = runner.load_config(config)
    rhs = _model(cfg)
    key = runner.cache_key(cfg, rhs.spec.fingerprint(), cfg.params_file.read_bytes())
    cache_dir = results / key
    todo = runner.missing_chunks(cache_dir, cfg.n_chunks)
    if backend == "local":
        from ode.backends import local

        runner.write_manifest(
            cache_dir, runner.build_manifest(cfg, key, Path.cwd(), "local")
        )
        local.run(config, todo, results, workers)
        return
    from ode.backends import slurm

    if not remote_workdir:
        raise typer.BadParameter("--remote-workdir is required for slurm")
    script = slurm.emit_sbatch(cfg, key, remote_workdir, todo)
    if emit_sbatch:
        console.print(script, markup=False, highlight=False, end="")
        return
    s = slurm.require_slurm(cfg)
    job = slurm.submit(script, s.host, remote_workdir)
    console.print(f"submitted job {job} ({len(todo)} chunks) -> results/{key}")


@app.command("sweep-chunk", hidden=True)
def sweep_chunk(
    config: ConfigArg,
    chunk: Annotated[int, typer.Option()],
    results: Annotated[Path, typer.Option()] = DEFAULT_RESULTS,
) -> None:
    """Compute one chunk (used by slurm array tasks)."""
    runner.run_chunk(config, chunk, results)


@app.command()
def collect(
    config: ConfigArg, results: Annotated[Path, typer.Option()] = DEFAULT_RESULTS
) -> None:
    """Merge the chunks of a finished sweep into one file."""
    cfg = runner.load_config(config)
    rhs = _model(cfg)
    key = runner.cache_key(cfg, rhs.spec.fingerprint(), cfg.params_file.read_bytes())
    merged = runner.collect(results / key, cfg.n_chunks)
    import numpy as np

    out = results / key / "merged.npz"
    payload: dict[str, Any] = dict(merged)
    np.savez(out, **payload)
    console.print(f"wrote {out}")


@app.command()
def sens(config: ConfigArg) -> None:
    """Global sensitivity (Morris, then Sobol)."""
    _ = config
    _todo("sens", "phase 3")


@app.command()
def ident(config: ConfigArg) -> None:
    """Identifiability: profile likelihood and Bayesian fit."""
    _ = config
    _todo("ident", "phase 3")


@app.command()
def export(
    fmt: Annotated[Literal["sbml"], typer.Option("--format")] = "sbml",
) -> None:
    """Export the model spec (SBML)."""
    _ = fmt
    _todo("export", "phase 2")


@params_app.command("lint")
def params_lint(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)] = DEFAULT_PARAMS,
    release: Annotated[bool, typer.Option(help="treat todo entries as errors")] = False,
) -> None:
    """Validate a parameter file. Exits non-zero on problems."""
    try:
        pset = params_mod.load(path)
    except params_mod.ParameterFileError as exc:
        err.print(f"[red]{escape(f'{path}: {exc}')}[/]")
        raise typer.Exit(code=1) from exc
    problems = params_mod.lint(pset, release=release)
    for p in problems:
        err.print(f"[red]{escape(f'{path}: {p}')}[/]")
    todos = pset.todos()
    console.print(
        f"{path}: {len(pset.params)} params, {len(todos)} todo, "
        f"{len(problems)} problems"
    )
    if problems:
        raise typer.Exit(code=1)


@params_app.command("show")
def params_show(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)] = DEFAULT_PARAMS,
) -> None:
    """Print a parameter file as a table."""
    pset = params_mod.load(path)
    table = Table("name", "value", "lo", "hi", "borrowed", "todo", "source")
    for p in pset.params.values():
        table.add_row(
            p.name,
            f"{p.value:g}",
            f"{p.lo:g}",
            f"{p.hi:g}",
            "yes" if p.borrowed else "",
            "TODO" if p.todo else "",
            p.source,
        )
    console.print(table)


# ------------------------------------------------------------------------- repro

DEFAULT_REPRO = Path("results/repro")
OutOpt = Annotated[Path, typer.Option("--out", help="output directory")]
ParamsOpt = Annotated[Path, typer.Option("--params", exists=True, dir_okay=False)]


def _repro_manifest(out: Path, name: str, extra: dict[str, Any]) -> None:
    import json

    from ode.repro import SWEEP

    manifest = {
        "result": name,
        "protocol": {
            "t_end_const": SWEEP.t_end_const,
            "dt": SWEEP.dt,
            "t_const_min_eval": SWEEP.t_const_min_eval,
            "t_end_cyclic": SWEEP.t_end_cyclic,
            "window": list(SWEEP.window),
        },
        "solver": SWEEP.solver.as_dict(),
        **extra,
        **runner.env_info(Path.cwd()),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n"
    )


@repro_app.command("timeseries")
def repro_timeseries(
    out: OutOpt = DEFAULT_REPRO, params: ParamsOpt = DEFAULT_PARAMS
) -> None:
    """Example trajectories: attachment outcomes and the rho0 sweep."""
    from ode import plots, repro

    pset = params_mod.load(params)
    att = [
        repro.run_timeseries(pset, ov, label)
        for label, ov in repro.ATTACHMENT_EXAMPLES.items()
    ]
    plots.ea_traces(att, out / "attachment_examples.png", "EA under cyclic influx")
    rho = [
        repro.run_timeseries(
            pset, {"omega": 1e-5, "beta1": 1e-6, "rho0": r}, f"rho0 = {r:g}"
        )
        for r in repro.RHO0_SWEEP
    ]
    plots.ea_traces(
        rho,
        out / "rho0_sweep.png",
        "EA vs retrograde proportion (omega=1e-5, beta1=1e-6)",
    )
    plots.timeseries_panel(att[1:2], out / "default_system.png", "default parameters")
    import numpy as np

    np.savez(
        out / "timeseries.npz",
        **{
            f"{prefix}{k}_{f}": getattr(ts, f)
            for prefix, group in (("att", att), ("rho", rho))
            for k, ts in enumerate(group)
            for f in ("t", "y")
        },
    )
    _repro_manifest(
        out,
        "timeseries",
        {
            "attachment": {ts.label: dict(ts.overrides) for ts in att},
            "rho0_sweep": list(repro.RHO0_SWEEP),
        },
    )
    console.print(f"wrote timeseries figures to {out}")


@repro_app.command("sweep")
def repro_sweep(
    n: Annotated[int, typer.Option(help="grid points per axis (upstream: 101)")] = 101,
    workers: Annotated[int | None, typer.Option()] = None,
    out: OutOpt = DEFAULT_REPRO,
    params: ParamsOpt = DEFAULT_PARAMS,
) -> None:
    """omega x beta1 heatmaps for rho0 in {0.01, 0.1, 0.2}."""
    import time

    import numpy as np

    from ode import plots, repro

    pset = params_mod.load(params)
    grid = repro.upstream_grid(n=n)
    t0 = time.perf_counter()
    data = repro.run_sweep(pset, grid, workers=workers)
    elapsed = time.perf_counter() - t0
    out.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = dict(data)
    np.savez_compressed(out / f"sweep_n{n}.npz", **payload)
    plots.sweep_heatmaps(data, out / f"sweep_n{n}.png")
    plots.rho0_effect(data, out / f"sweep_n{n}_rho0.png")
    frac = 1.0 - data["low_ea"].reshape(len(grid.rho0), -1).mean(axis=1)
    _repro_manifest(
        out,
        f"sweep_n{n}",
        {
            "grid": {"n": n, "rho0": list(grid.rho0)},
            "n_points": int(data["low_ea"].size),
            "all_success": bool(data["success"].all()),
            "disease_fraction": dict(
                zip(map(str, grid.rho0), frac.tolist(), strict=True)
            ),
            "seconds": round(elapsed, 1),
        },
    )
    for r, f in zip(grid.rho0, frac, strict=True):
        console.print(f"rho0={r:g}: disease in {f:.1%} of grid")
    console.print(f"{data['low_ea'].size} points in {elapsed:.0f}s -> {out}")


@repro_app.command("hysteresis")
def repro_hysteresis(
    steps: Annotated[int, typer.Option(help="points per sweep direction")] = 161,
    out: OutOpt = DEFAULT_REPRO,
    params: ParamsOpt = DEFAULT_PARAMS,
) -> None:
    """Warm-started up/down sweeps of omega and beta1 (constant influx)."""
    import numpy as np

    from ode import plots, repro

    pset = params_mod.load(params)
    cases = {
        "omega (beta1=1e-6, rho0=0.1)": (
            "omega",
            np.linspace(-7.0, -3.0, steps),
            {"beta1": 1e-6, "rho0": 0.1},
        ),
        "beta1 (omega=10^-5.3, rho0=0.1)": (
            "beta1",
            np.linspace(-8.0, -4.0, steps),
            {"omega": 10**-5.3, "rho0": 0.1},
        ),
    }
    summary: dict[str, Any] = {}
    for label, (param, xs, fixed) in cases.items():
        up, down = repro.steady_state_sweep(pset, param, xs.tolist(), fixed)
        plots.hysteresis({label: (up, down)}, out / f"hysteresis_{param}.png", param)
        width = repro.hysteresis_width(up, down)
        np.savez(
            out / f"hysteresis_{param}.npz",
            x_up=up.log10_param,
            y_up=up.state,
            x_down=down.log10_param,
            y_down=down.state,
            res_up=up.residual,
            res_down=down.residual,
        )
        summary[label] = {
            "hysteresis_width_log10": width,
            "max_residual": float(max(up.residual.max(), down.residual.max())),
        }
        console.print(f"{label}: branches differ over {width:.2f} log10 units")
    _repro_manifest(out, "hysteresis", {"cases": summary, "steps": steps})
