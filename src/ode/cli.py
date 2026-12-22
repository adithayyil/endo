"""``endo`` command line: run, sweep, collect, sens, ident, export, params."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from ode import __version__, runner
from ode import params as params_mod
from ode.rhs import CompiledRhs, FloatArray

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
sens_app = typer.Typer(
    help="Global sensitivity: Morris screen, then Sobol.", no_args_is_help=True
)
app.add_typer(sens_app, name="sens")
batch_app = typer.Typer(
    help="Evaluate design matrices (used by slurm tasks).", hidden=True
)
app.add_typer(batch_app, name="batch")
ident_app = typer.Typer(
    help="Identifiability: profile likelihood on synthetic data.", no_args_is_help=True
)
app.add_typer(ident_app, name="ident")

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


def _finish_sweep(
    data: dict[str, Any], n: int, out: Path, extra: dict[str, Any]
) -> None:
    import numpy as np

    from ode import plots

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"sweep_n{n}.npz", **data)
    plots.sweep_heatmaps(data, out / f"sweep_n{n}.png")
    plots.rho0_effect(data, out / f"sweep_n{n}_rho0.png")
    rho0 = [float(r) for r in data["rho0"]]
    frac = 1.0 - data["low_ea"].reshape(len(rho0), -1).mean(axis=1)
    _repro_manifest(
        out,
        f"sweep_n{n}",
        {
            "grid": {"n": n, "rho0": rho0},
            "n_points": int(data["low_ea"].size),
            "all_success": bool(data["success"].all()),
            "disease_fraction": dict(zip(map(str, rho0), frac.tolist(), strict=True)),
            **extra,
        },
    )
    for r, f in zip(rho0, frac, strict=True):
        console.print(f"rho0={r:g}: disease in {f:.1%} of grid")
    console.print(f"{data['low_ea'].size} points -> {out}")


NOpt = Annotated[int, typer.Option(help="grid points per axis (upstream: 101)")]
SetOpt = Annotated[
    list[str] | None,
    typer.Option("--set", help="override a parameter, NAME=VALUE (repeatable)"),
]


def _parse_sets(sets: list[str] | None, pset: params_mod.ParamSet) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in sets or []:
        name, sep, raw = item.partition("=")
        if not sep or name not in pset:
            raise typer.BadParameter(
                f"--set expects NAME=VALUE with a known NAME: {item}"
            )
        out[name] = float(raw)
    return out


def _set_flags(sets: list[str] | None) -> str:
    return " ".join(f"--set {s}" for s in sets or [])


ChunkOpt = Annotated[int, typer.Option(help="grid points per slurm array task")]


@repro_app.command("sweep")
def repro_sweep(
    n: NOpt = 101,
    backend: Annotated[str, typer.Option(help="local or slurm")] = "local",
    workers: Annotated[int | None, typer.Option(help="local workers")] = None,
    tasks: Annotated[
        int, typer.Option(help="slurm array tasks (each uses cpus_per_task cpus)")
    ] = 24,
    slurm_config: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="toml with [slurm]")
    ] = Path("configs/vel.toml"),
    remote_dir: Annotated[
        str, typer.Option(help="repo dir on the cluster, relative to home")
    ] = "endo",
    wait: Annotated[bool, typer.Option(help="wait, then rsync results back")] = True,
    out: OutOpt = DEFAULT_REPRO,
    params: ParamsOpt = DEFAULT_PARAMS,
    sets: SetOpt = None,
) -> None:
    """omega x beta1 heatmaps for rho0 in {0.01, 0.1, 0.2}."""
    import time

    from ode import repro

    grid = repro.upstream_grid(n=n)
    if backend == "local":
        t0 = time.perf_counter()
        pset = params_mod.load(params)
        ov = _parse_sets(sets, pset)
        data = repro.run_sweep(pset, grid, workers=workers, overrides=ov)
        elapsed = round(time.perf_counter() - t0, 1)
        _finish_sweep(
            dict(data),
            n,
            out,
            {"backend": "local", "seconds": elapsed, "overrides": ov},
        )
        return
    if backend != "slurm":
        raise typer.BadParameter("backend must be local or slurm")
    if out.is_absolute():
        raise typer.BadParameter("--out must be relative to the repo for slurm")
    import math

    s, workdir = _slurm_prepare(slurm_config, remote_dir)
    chunk_size = math.ceil(len(repro.sweep_points(grid)) / tasks)
    n_chunks = repro.n_sweep_chunks(grid, chunk_size)
    _parse_sets(sets, params_mod.load(params))  # validate before submitting
    common = (
        f"--n {n} --chunk-size {chunk_size} --out {out} --params {params} "
        f"{_set_flags(sets)}"
    )
    _slurm_run(
        s,
        workdir,
        name=f"sweep-n{n}",
        n_tasks=n_chunks,
        chunk_command=f'repro sweep-chunk {common} --index "$SLURM_ARRAY_TASK_ID"',
        collect_command=f"repro collect {common}",
        log_dir=f"{out}/sweep_n{n}/logs",
        wait=wait,
    )
    if wait:
        from ode.backends import slurm

        slurm.sync_back(s.host, f"{workdir}/{out}", out)
        console.print(f"results synced to {out}")


@repro_app.command("sweep-chunk", hidden=True)
def repro_sweep_chunk(
    index: Annotated[int, typer.Option()],
    n: NOpt = 101,
    chunk_size: ChunkOpt = 200,
    out: OutOpt = DEFAULT_REPRO,
    params: ParamsOpt = DEFAULT_PARAMS,
    sets: SetOpt = None,
) -> None:
    """Compute one chunk of the sweep (run by slurm array tasks)."""
    import os

    from ode import repro

    grid = repro.upstream_grid(n=n)
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    pset = params_mod.load(params)
    path = repro.run_sweep_chunk(
        pset,
        grid,
        index,
        chunk_size,
        out / f"sweep_n{n}",
        workers=workers,
        overrides=_parse_sets(sets, pset),
    )
    console.print(f"wrote {path}")


@repro_app.command("collect")
def repro_collect(
    n: NOpt = 101,
    chunk_size: ChunkOpt = 200,
    out: OutOpt = DEFAULT_REPRO,
    params: ParamsOpt = DEFAULT_PARAMS,
    sets: SetOpt = None,
) -> None:
    """Merge sweep chunks, then write the npz, figures and manifest."""
    from ode import repro

    pset = params_mod.load(params)
    ov = _parse_sets(sets, pset)
    grid = repro.upstream_grid(n=n)
    data = repro.collect_sweep(pset, grid, chunk_size, out / f"sweep_n{n}", ov)
    _finish_sweep(
        dict(data),
        n,
        out,
        {
            "backend": os.environ.get("ODE_ENV_PATH", "unknown"),
            "chunk_size": chunk_size,
            "n_chunks": repro.n_sweep_chunks(grid, chunk_size),
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "overrides": ov,
        },
    )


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


# ------------------------------------------------------------------ slurm helpers

SlurmCfgOpt = Annotated[
    Path, typer.Option(exists=True, dir_okay=False, help="toml with [slurm]")
]
RemoteOpt = Annotated[str, typer.Option(help="repo dir on the cluster, under home")]
BackendOpt = Annotated[str, typer.Option(help="local or slurm")]
TasksOpt = Annotated[int, typer.Option(help="slurm array tasks")]


def _slurm_prepare(slurm_config: Path, remote_dir: str) -> tuple[Any, str]:
    from ode.backends import slurm

    s = slurm.load_slurm(slurm_config)
    console.print(f"syncing repo to {s.host}:~/{remote_dir}")
    workdir = slurm.sync_up(s.host, Path.cwd(), remote_dir)
    console.print("building locked venv on a compute node (uv sync --frozen)")
    slurm.prepare_env(s, workdir)
    return s, workdir


def _slurm_run(s: Any, workdir: str, **kw: Any) -> None:
    from ode.backends import slurm

    try:
        slurm.run_array(s, workdir, report=console.print, **kw)
    except RuntimeError as exc:
        err.print(f"[red]{escape(str(exc))}[/]")
        raise typer.Exit(code=1) from exc


def _evaluate_design(
    design: Path,
    backend: str,
    *,
    workers: int | None,
    tasks: int,
    slurm_config: Path,
    remote_dir: str,
) -> FloatArray:
    """Evaluate every row of ``design`` locally or on slurm; returns Y (n x outputs)."""
    import math
    import time

    import numpy as np

    from ode import batch

    names, X, base = batch.read_design(design)
    t0 = time.perf_counter()
    if backend == "local":
        np.save(
            design.parent / "Y.npy",
            batch.evaluate(names, X, base, workers or os.cpu_count()),
        )
    elif backend == "slurm":
        from ode.backends import slurm

        if design.is_absolute():
            raise typer.BadParameter("design must be relative to the repo for slurm")
        s, workdir = _slurm_prepare(slurm_config, remote_dir)
        run_dir = str(design.parent)
        slurm.push(s.host, design.parent, f"{workdir}/{run_dir}")
        cs = math.ceil(X.shape[0] / tasks)
        common = f"--design {design} --chunk-size {cs}"
        _slurm_run(
            s,
            workdir,
            name=design.parent.name,
            n_tasks=batch.n_chunks(X.shape[0], cs),
            chunk_command=f'batch chunk {common} --index "$SLURM_ARRAY_TASK_ID"',
            collect_command=f"batch collect {common}",
            log_dir=f"{run_dir}/logs",
        )
        slurm.sync_back(s.host, f"{workdir}/{run_dir}", design.parent)
    else:
        raise typer.BadParameter("backend must be local or slurm")
    console.print(f"{X.shape[0]} rows evaluated in {time.perf_counter() - t0:.0f}s")
    return np.asarray(np.load(design.parent / "Y.npy"), dtype=np.float64)


@batch_app.command("chunk")
def batch_chunk(
    design: Annotated[Path, typer.Option()],
    index: Annotated[int, typer.Option()],
    chunk_size: Annotated[int, typer.Option()],
) -> None:
    from ode import batch

    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    console.print(f"wrote {batch.run_chunk(design, index, chunk_size, workers)}")


@batch_app.command("collect")
def batch_collect(
    design: Annotated[Path, typer.Option()],
    chunk_size: Annotated[int, typer.Option()],
) -> None:
    from ode import batch

    Y = batch.collect(design, chunk_size)
    console.print(f"merged {Y.shape[0]} rows into {design.parent / 'Y.npy'}")


# --------------------------------------------------------------------------- sens

SensCfgOpt = Annotated[Path, typer.Option(exists=True, dir_okay=False)]
DEFAULT_SENS = Path("results/sens")


def _sens_manifest(out: Path, name: str, extra: dict[str, Any]) -> None:
    import json

    from ode.repro import SWEEP

    out.mkdir(parents=True, exist_ok=True)
    m = {
        "result": name,
        "solver": SWEEP.solver.as_dict(),
        **extra,
        **runner.env_info(Path.cwd()),
    }
    (out / f"{name}.manifest.json").write_text(
        json.dumps(m, indent=2, sort_keys=True, default=str) + "\n"
    )


def _factor_table(fs: Any) -> list[dict[str, Any]]:
    return [
        {"name": f.name, "lo": f.lo, "hi": f.hi, "log": f.log, "rule": f.rule}
        for f in fs
    ]


@sens_app.command("morris")
def sens_morris(
    config: SensCfgOpt = Path("configs/sens.toml"),
    backend: BackendOpt = "slurm",
    tasks: TasksOpt = 24,
    workers: Annotated[int | None, typer.Option()] = None,
    slurm_config: SlurmCfgOpt = Path("configs/vel.toml"),
    remote_dir: RemoteOpt = "endo",
    out: OutOpt = DEFAULT_SENS,
    params: ParamsOpt = DEFAULT_PARAMS,
) -> None:
    """Morris screen over all varied parameters; picks the Sobol factors."""
    import json

    import numpy as np

    from ode import batch, plots, repro
    from ode import sensitivity as sa

    cfg = sa.load_config(config)
    pset = params_mod.load(params)
    fs = sa.factors(pset, cfg)
    U = sa.morris_design(fs, cfg)
    run = out / "morris"
    design = batch.write_design(
        run / "design.npz",
        [f.name for f in fs],
        sa.to_values(fs, U),
        repro.values_for(pset),
    )
    console.print(f"morris: {len(fs)} factors, {U.shape[0]} rows")
    Y = _evaluate_design(
        design, backend, workers=workers, tasks=tasks,
        slurm_config=slurm_config, remote_dir=remote_dir,
    )  # fmt: skip
    ok = np.all(np.isfinite(Y), axis=1)
    if not ok.all():
        err.print(f"[yellow]{(~ok).sum()} rows failed; morris needs complete data[/]")
        raise typer.Exit(code=1)
    res = {
        o: sa.morris_analyze(fs, cfg, U, Y[:, batch.OUTPUTS.index(o)])
        for o in cfg.outputs
    }
    selected = sa.screen(fs, {o: r["mu_star"] for o, r in res.items()}, cfg)
    plots.morris(fs, res, run / "morris.png")
    summary = {
        "factors": _factor_table(fs),
        "selected_for_sobol": selected,
        "results": {
            o: {
                k: dict(zip([f.name for f in fs], v.tolist(), strict=True))
                for k, v in r.items()
            }
            for o, r in res.items()
        },
    }
    (run / "morris.json").write_text(json.dumps(summary, indent=2) + "\n")
    _sens_manifest(
        run, "morris", {"config": cfg.raw, "rows": int(U.shape[0]), "backend": backend}
    )
    for o, r in res.items():
        top = sorted(
            zip([f.name for f in fs], r["mu_star"], strict=True), key=lambda t: -t[1]
        )[:6]
        console.print(f"{o}: " + ", ".join(f"{n} {v:.3g}" for n, v in top))
    console.print(f"selected for sobol: {', '.join(selected)}")


@sens_app.command("sobol")
def sens_sobol(
    config: SensCfgOpt = Path("configs/sens.toml"),
    backend: BackendOpt = "slurm",
    tasks: TasksOpt = 24,
    workers: Annotated[int | None, typer.Option()] = None,
    slurm_config: SlurmCfgOpt = Path("configs/vel.toml"),
    remote_dir: RemoteOpt = "endo",
    out: OutOpt = DEFAULT_SENS,
    params: ParamsOpt = DEFAULT_PARAMS,
) -> None:
    """Sobol indices on the factors selected by the Morris screen."""
    import json

    import numpy as np

    from ode import batch, plots, repro
    from ode import sensitivity as sa

    cfg = sa.load_config(config)
    pset = params_mod.load(params)
    morris_json = out / "morris" / "morris.json"
    if not morris_json.exists():
        raise typer.BadParameter(f"run `endo sens morris` first ({morris_json})")
    selected = json.loads(morris_json.read_text())["selected_for_sobol"]
    fs = sa.factors(pset, cfg, selected)
    U = sa.sobol_design(fs, cfg)
    run = out / "sobol"
    design = batch.write_design(
        run / "design.npz",
        [f.name for f in fs],
        sa.to_values(fs, U),
        repro.values_for(pset),
    )
    console.print(f"sobol: {len(fs)} factors, {U.shape[0]} rows")
    Y = _evaluate_design(
        design, backend, workers=workers, tasks=tasks,
        slurm_config=slurm_config, remote_dir=remote_dir,
    )  # fmt: skip
    n_bad = int((~np.all(np.isfinite(Y), axis=1)).sum())
    if n_bad:
        err.print(f"[yellow]{n_bad} rows failed; sobol needs complete data[/]")
        raise typer.Exit(code=1)
    res = {
        o: sa.sobol_analyze(fs, cfg, Y[:, batch.OUTPUTS.index(o)]) for o in cfg.outputs
    }
    plots.sobol(fs, res, run / "sobol.png")
    plots.marginal_disease(
        fs, U, Y[:, batch.OUTPUTS.index("disease")], run / "marginal.png"
    )
    summary = {
        "factors": _factor_table(fs),
        "disease_rate": float(np.mean(Y[:, batch.OUTPUTS.index("disease")])),
        "results": {
            o: {
                k: dict(zip([f.name for f in fs], v.tolist(), strict=True))
                for k, v in r.items()
            }
            for o, r in res.items()
        },
    }
    (run / "sobol.json").write_text(json.dumps(summary, indent=2) + "\n")
    _sens_manifest(
        run, "sobol", {"config": cfg.raw, "rows": int(U.shape[0]), "backend": backend}
    )
    for o, r in res.items():
        top = sorted(
            zip([f.name for f in fs], r["ST"], r["S1"], strict=True),
            key=lambda t: -t[1],
        )
        console.print(
            f"{o}: "
            + ", ".join(f"{n} ST={st:.2f} S1={s1:.2f}" for n, st, s1 in top[:6])
        )


# -------------------------------------------------------------------------- ident

IdentCfgOpt = Annotated[Path, typer.Option(exists=True, dir_okay=False)]
ScenarioOpt = Annotated[str, typer.Option(help="scenario name in the ident config")]
DEFAULT_IDENT = Path("results/ident")


def _ident_problem(config: Path, scenario: str, params: Path) -> tuple[Any, Any, Any]:
    import tomllib

    import numpy as np

    from ode import identifiability as idf
    from ode import repro
    from ode import sensitivity as sa

    raw = tomllib.loads(config.read_text())
    c = raw["ident"]
    sc = c["scenarios"][scenario]
    pset = params_mod.load(params)
    fs = sa.factors(pset, sa.load_config(Path(c["sens_config"])), c["params"])
    obs = idf.Observation(
        states=tuple(sc["states"]), times=tuple(sc["times"]), sigma=float(c["sigma"])
    )
    base = repro.values_for(pset)
    truth = np.array([math.log10(base[f.name]) for f in fs])
    data = idf.simulate(base, obs)
    prob = idf.Problem(
        names=tuple(f.name for f in fs),
        lo=np.array([math.log10(f.lo) for f in fs]),
        hi=np.array([math.log10(f.hi) for f in fs]),
        base=base,
        obs=obs,
        data=data,
    )
    return prob, truth, raw


@ident_app.command("profile")
def ident_profile(
    scenario: ScenarioOpt = "immune",
    config: IdentCfgOpt = Path("configs/ident.toml"),
    backend: BackendOpt = "slurm",
    workers: Annotated[int | None, typer.Option()] = None,
    slurm_config: SlurmCfgOpt = Path("configs/vel.toml"),
    remote_dir: RemoteOpt = "endo",
    out: OutOpt = DEFAULT_IDENT,
    params: ParamsOpt = DEFAULT_PARAMS,
) -> None:
    """Profile every parameter (one slurm task each), then classify and plot."""
    prob, _, _ = _ident_problem(config, scenario, params)
    run = out / scenario
    common = f"--scenario {scenario} --config {config} --out {out} --params {params}"
    if backend == "local":
        for j in range(len(prob.names)):
            ident_profile_one(
                j, scenario, config, out, params, workers or os.cpu_count()
            )
        ident_collect(scenario, config, out, params)
        return
    if backend != "slurm":
        raise typer.BadParameter("backend must be local or slurm")
    from ode.backends import slurm

    s, workdir = _slurm_prepare(slurm_config, remote_dir)
    _slurm_run(
        s,
        workdir,
        name=f"ident-{scenario}",
        n_tasks=len(prob.names),
        chunk_command=f'ident profile-one {common} --index "$SLURM_ARRAY_TASK_ID"',
        collect_command=f"ident collect {common}",
        log_dir=f"{run}/logs",
    )
    slurm.sync_back(s.host, f"{workdir}/{run}", run)
    summary = (run / "ident.json").read_text()
    import json

    for name, r in json.loads(summary)["parameters"].items():
        console.print(
            f"{name:7s} {r['class']:20s} 95% CI x{r['ci_fold']:.3g} "
            f"(log10 {r['ci'][0]:.2f}..{r['ci'][1]:.2f}, truth {r['truth']:.2f})"
        )


@ident_app.command("profile-one", hidden=True)
def ident_profile_one(
    index: Annotated[int, typer.Option()],
    scenario: ScenarioOpt = "immune",
    config: IdentCfgOpt = Path("configs/ident.toml"),
    out: OutOpt = DEFAULT_IDENT,
    params: ParamsOpt = DEFAULT_PARAMS,
    workers: Annotated[int | None, typer.Option()] = None,
) -> None:
    """Profile parameter ``index`` (run by slurm array tasks)."""
    import numpy as np

    from ode import identifiability as idf

    prob, truth, raw = _ident_problem(config, scenario, params)
    n_workers = workers or int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    pts = idf.profile(prob, index, truth, int(raw["ident"]["n_points"]), n_workers)
    run = out / scenario
    run.mkdir(parents=True, exist_ok=True)
    np.savez(
        run / f"profile-{prob.names[index]}.npz",
        x=np.array([p.x for p in pts]),
        nll=np.array([p.nll for p in pts]),
        theta=np.array([p.theta for p in pts]),
        nfev=np.array([p.nfev for p in pts]),
        names=np.array(prob.names),
    )
    console.print(f"profiled {prob.names[index]}: {len(pts)} points")


@ident_app.command("collect", hidden=True)
def ident_collect(
    scenario: ScenarioOpt = "immune",
    config: IdentCfgOpt = Path("configs/ident.toml"),
    out: OutOpt = DEFAULT_IDENT,
    params: ParamsOpt = DEFAULT_PARAMS,
) -> None:
    """Classify each profile, write ident.json, the figure and the manifest."""
    import json

    import numpy as np

    from ode import identifiability as idf
    from ode import plots

    prob, truth, raw = _ident_problem(config, scenario, params)
    run = out / scenario
    profiles: dict[str, list[Any]] = {}
    table: dict[str, Any] = {}
    for j, name in enumerate(prob.names):
        with np.load(run / f"profile-{name}.npz") as d:
            pts = [
                idf.ProfilePoint(float(x), float(v), t, int(n))
                for x, v, t, n in zip(
                    d["x"], d["nll"], d["theta"], d["nfev"], strict=True
                )
            ]
        profiles[name] = pts
        ci = idf.confidence_interval(pts)
        table[name] = {
            "class": idf.classify(pts, float(truth[j])),
            "truth": float(truth[j]),
            "ci": list(ci),
            "ci_fold": idf.fold_width(ci),
            "bounds": [float(prob.lo[j]), float(prob.hi[j])],
            "max_nfev": int(max(p.nfev for p in pts)),
            "spikes": idf.spikes(pts),
        }
    plots.profiles(profiles, truth, prob, run / "profiles.png", scenario)
    (run / "ident.json").write_text(
        json.dumps({"scenario": scenario, "parameters": table}, indent=2) + "\n"
    )
    _sens_manifest(
        run,
        "ident",
        {
            "config": raw,
            "scenario": scenario,
            "threshold": idf.THRESHOLD,
            "fit_solver": idf.FIT_SOLVER.as_dict(),
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
        },
    )
