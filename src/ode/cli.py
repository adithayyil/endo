"""``endo`` command line: run, sweep, collect, sens, ident, export, params."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Annotated, Any, Literal, cast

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
    # provenance is the tree as it was before this command wrote anything
    runner.snapshot_git(Path.cwd())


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
        # paper fig. 6a fixes omega = 1e-5 for the beta1 panel
        "beta1 (omega=1e-5, rho0=0.1)": (
            "beta1",
            np.linspace(-10.0, -4.0, (steps - 1) * 3 // 2 + 1),
            {"omega": 1e-5, "rho0": 0.1},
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
StudyOpt = Annotated[str, typer.Option(help="study name in the ident config")]
DEFAULT_IDENT = Path("results/ident")
Run = tuple[str, str, str]  # (variant, truth, scenario)


def _ident_raw(config: Path) -> dict[str, Any]:
    import tomllib

    return tomllib.loads(config.read_text())


def _study_runs(raw: dict[str, Any], study: str) -> list[Run]:
    try:
        runs = raw["ident"]["studies"][study]["runs"]
    except KeyError as exc:
        raise typer.BadParameter(f"no study {study!r} in the ident config") from exc
    return [(str(v), str(t), str(sc)) for v, t, sc in runs]


def _run_dir(out: Path, run: Run) -> Path:
    return out.joinpath(*run)


def _ident_problem(raw: dict[str, Any], run: Run, params: Path) -> tuple[Any, Any]:
    """Problem and log10 truth vector for one (variant, truth, scenario) run."""
    import numpy as np

    from ode import identifiability as idf
    from ode import repro
    from ode import sensitivity as sa

    variant, truth_name, scenario = run
    c = raw["ident"]
    v = c["variants"][variant]
    sc = c["scenarios"][scenario]
    base_pset = params_mod.load(params)
    pset = base_pset
    values = repro.values_for(base_pset)
    if "params_file" in v:
        ext = params_mod.load(Path(v["params_file"]))
        pset = params_mod.merge(base_pset, ext)
        values.update({n: p.value for n, p in ext.params.items()})
    values.update({k: float(x) for k, x in c["truths"][truth_name].items()})
    names = [*c["params"], *v.get("estimate", [])]
    fs = sa.factors(pset, sa.load_config(Path(c["sens_config"])), names)
    obs = idf.Observation(
        states=tuple(sc["states"]), times=tuple(sc["times"]), sigma=float(c["sigma"])
    )
    truth = np.array([math.log10(values[f.name]) for f in fs])
    lo = np.array([math.log10(f.lo) for f in fs])
    hi = np.array([math.log10(f.hi) for f in fs])
    if np.any(truth < lo) or np.any(truth > hi):
        raise typer.BadParameter(f"truth outside profile bounds for run {run}")
    from ode import design

    arms = tuple(design.ARMS[a] for a in sc.get("assays", []))
    prob = idf.Problem(
        names=tuple(f.name for f in fs),
        lo=lo,
        hi=hi,
        base=values,
        obs=obs,
        data=idf.simulate(values, obs, variant),
        variant=variant,
        assays=arms,
        # Data from a possibly miscalibrated dish (scenario `kappa`); the fit assumes
        # kappa = 1, as an analyst without a calibration would.
        assay_data=design.readouts(arms, values, sc.get("kappa")),
    )
    return prob, truth


def _study_profiled(raw: dict[str, Any], study: str) -> list[str] | None:
    """Parameters a study profiles (``profile = [...]``); None means all."""
    only = raw["ident"]["studies"][study].get("profile")
    return None if only is None else [str(x) for x in only]


TimeOpt = Annotated[
    str | None, typer.Option(help="override the slurm time limit, e.g. 03:00:00")
]


def _study_pairs(
    raw: dict[str, Any], runs: list[Run], params: Path, only: list[str] | None = None
) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for r, run in enumerate(runs):
        prob, _ = _ident_problem(raw, run, params)
        out.extend(
            (r, j) for j, n in enumerate(prob.names) if only is None or n in only
        )
    return out


@ident_app.command("study")
def ident_study(
    study: StudyOpt = "round2",
    config: IdentCfgOpt = Path("configs/ident.toml"),
    backend: BackendOpt = "slurm",
    workers: Annotated[int | None, typer.Option()] = None,
    slurm_config: SlurmCfgOpt = Path("configs/vel.toml"),
    remote_dir: RemoteOpt = "endo",
    out: OutOpt = DEFAULT_IDENT,
    params: ParamsOpt = DEFAULT_PARAMS,
    max_tasks: Annotated[
        int | None, typer.Option(help="cap array size (e.g. other jobs queued)")
    ] = None,
    time: TimeOpt = None,
) -> None:
    """Profile every parameter of every run in a study, then classify and plot."""
    import dataclasses

    raw = _ident_raw(config)
    runs = _study_runs(raw, study)
    pairs = _study_pairs(raw, runs, params, _study_profiled(raw, study))
    common = f"--study {study} --config {config} --out {out} --params {params}"
    if backend == "local":
        ident_task(0, 1, study, config, out, params, workers or os.cpu_count())
        ident_collect(study, config, out, params)
        return
    if backend != "slurm":
        raise typer.BadParameter("backend must be local or slurm")
    from ode.backends import slurm

    s, workdir = _slurm_prepare(slurm_config, remote_dir)
    if time is not None:
        s = dataclasses.replace(s, time=time)
    cap = (s.max_submit - 1) if s.max_submit else len(pairs)
    if max_tasks is not None:
        cap = min(cap, max_tasks)
    per = math.ceil(len(pairs) / max(1, cap))
    n_tasks = math.ceil(len(pairs) / per)
    console.print(f"{len(runs)} runs, {len(pairs)} profiles -> {n_tasks} tasks")
    _slurm_run(
        s,
        workdir,
        name=f"ident-{study}",
        n_tasks=n_tasks,
        chunk_command=(
            f'ident task {common} --task "$SLURM_ARRAY_TASK_ID" --n-tasks {n_tasks}'
        ),
        collect_command=f"ident collect {common}",
        log_dir=f"{out}/logs-{study}",
    )
    for run in runs:
        slurm.sync_back(s.host, f"{workdir}/{_run_dir(out, run)}", _run_dir(out, run))
    ident_table(study, config, out)


@ident_app.command("task", hidden=True)
def ident_task(
    task: Annotated[int, typer.Option()],
    n_tasks: Annotated[int, typer.Option()],
    study: StudyOpt = "round2",
    config: IdentCfgOpt = Path("configs/ident.toml"),
    out: OutOpt = DEFAULT_IDENT,
    params: ParamsOpt = DEFAULT_PARAMS,
    workers: Annotated[int | None, typer.Option()] = None,
) -> None:
    """Profile the (run, parameter) pairs assigned to one slurm task."""
    import numpy as np

    from ode import identifiability as idf

    raw = _ident_raw(config)
    runs = _study_runs(raw, study)
    pairs = _study_pairs(raw, runs, params, _study_profiled(raw, study))[task::n_tasks]
    n_workers = workers or int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    n_points = int(raw["ident"]["n_points"])
    for r, j in pairs:
        prob, truth = _ident_problem(raw, runs[r], params)
        pts = idf.profile(prob, j, truth, n_points, n_workers)
        d = _run_dir(out, runs[r])
        d.mkdir(parents=True, exist_ok=True)
        np.savez(
            d / f"profile-{prob.names[j]}.npz",
            x=np.array([p.x for p in pts]),
            nll=np.array([p.nll for p in pts]),
            theta=np.array([p.theta for p in pts]),
            nfev=np.array([p.nfev for p in pts]),
            names=np.array(prob.names),
            sigma=np.array(prob.obs.sigma),
        )
        console.print(f"{'/'.join(runs[r])}: profiled {prob.names[j]}")


@ident_app.command("collect", hidden=True)
def ident_collect(
    study: StudyOpt = "round2",
    config: IdentCfgOpt = Path("configs/ident.toml"),
    out: OutOpt = DEFAULT_IDENT,
    params: ParamsOpt = DEFAULT_PARAMS,
) -> None:
    """Classify each run's profiles at every sigma; write ident.json and figures."""
    import json

    import numpy as np

    from ode import identifiability as idf
    from ode import plots, repro

    raw = _ident_raw(config)
    c = raw["ident"]
    sigmas = [float(x) for x in c.get("sigmas", [c["sigma"]])]
    for run in _study_runs(raw, study):
        prob, truth = _ident_problem(raw, run, params)
        d = _run_dir(out, run)
        profs: dict[str, list[Any]] = {}
        fitted_sigma = float(c["sigma"])
        only = _study_profiled(raw, study)
        names = [n for n in prob.names if only is None or n in only]
        for name in names:
            with np.load(d / f"profile-{name}.npz") as z:
                if "sigma" in z.files:
                    fitted_sigma = float(z["sigma"])
                profs[name] = [
                    idf.ProfilePoint(float(x), float(v), t, int(n))
                    for x, v, t, n in zip(
                        z["x"], z["nll"], z["theta"], z["nfev"], strict=True
                    )
                ]
        crit = repro.low_ea_criterion(
            repro.as_state(repro.run_point(prob.base).const_median), prob.base
        )
        table: dict[str, Any] = {}
        for sg in sigmas:
            rows: dict[str, Any] = {}
            for name in names:
                j = prob.names.index(name)
                pts = idf.rescale(profs[name], fitted_sigma, sg)
                ci = idf.confidence_interval(pts)
                rows[name] = {
                    "class": idf.classify(pts, float(truth[j])),
                    "truth": float(truth[j]),
                    "ci": list(ci),
                    "ci_fold": idf.fold_width(ci),
                    "bounds": [float(prob.lo[j]), float(prob.hi[j])],
                    "spikes": idf.spikes(pts),
                }
            table[f"{sg:g}"] = rows
        plots.profiles(profs, truth, prob, d / "profiles.png", "/".join(run))
        (d / "ident.json").write_text(
            json.dumps(
                {
                    "run": list(run),
                    "fitted_sigma": fitted_sigma,
                    "truth_low_ea": crit.low_ea,
                    "truth_growth": crit.growth,
                    "truth_clearance": crit.clearance,
                    "by_sigma": table,
                },
                indent=2,
            )
            + "\n"
        )
        _sens_manifest(
            d,
            "ident",
            {
                "config": raw,
                "run": list(run),
                "threshold": idf.THRESHOLD,
                "fit_solver": idf.FIT_SOLVER.as_dict(),
                "slurm_job": os.environ.get("SLURM_JOB_ID"),
            },
        )
        console.print(f"collected {'/'.join(run)}")


_SHORT = {
    "identifiable": "ID",
    "weakly identifiable": "weak",
    "non-identifiable": "NON",
}


@ident_app.command("table")
def ident_table(
    study: StudyOpt = "round2",
    config: IdentCfgOpt = Path("configs/ident.toml"),
    out: OutOpt = DEFAULT_IDENT,
) -> None:
    """Print class and 95% CI width (x fold) per parameter, run and sigma."""
    import json

    raw = _ident_raw(config)
    for run in _study_runs(raw, study):
        r = json.loads((_run_dir(out, run) / "ident.json").read_text())
        state = "low EA" if r["truth_low_ea"] else "disease"
        console.print(f"[bold]{'/'.join(run)}[/] (truth: {state})")
        sig = list(r["by_sigma"])
        console.print("  param    " + "".join(f"sigma={s:<14s}" for s in sig))
        for name in r["by_sigma"][sig[0]]:
            cells: list[str] = []
            for s in sig:
                e = r["by_sigma"][s][name]
                mark = "*" if e["spikes"] else " "
                cells.append(f"{_SHORT[e['class']]:4s} x{e['ci_fold']:<7.3g}{mark}  ")
            console.print(f"  {name:8s} " + "".join(cells), highlight=False)


# ---------------------------------------------------------------- ident multistart

ParamNameOpt = Annotated[str, typer.Option("--param", help="profiled parameter")]
StartsOpt = Annotated[int, typer.Option(help="random starts per profile point")]


def _ms_pairs(
    raw: dict[str, Any], runs: list[Run], out: Path, param: str
) -> list[tuple[int, int]]:
    """(run index, profile point index) for every point of the existing profiles."""
    import numpy as np

    pairs: list[tuple[int, int]] = []
    for r, run in enumerate(runs):
        with np.load(_run_dir(out, run) / f"profile-{param}.npz") as z:
            pairs.extend((r, k) for k in range(len(z["x"])))
    return pairs


def _ms_dir(out: Path, run: Run, param: str) -> Path:
    return _run_dir(out, run) / f"multistart-{param}"


def _ms_todo(out: Path, study: str, param: str) -> Path:
    """Fixed list of (run, point) pairs to fit, written at submit time so that every
    array task splits the same list, however late it starts."""
    return out / f"ms-todo-{study}-{param}.json"


def _ms_missing(
    raw: dict[str, Any], runs: list[Run], out: Path, param: str
) -> list[tuple[int, int]]:
    return [
        (r, k)
        for r, k in _ms_pairs(raw, runs, out, param)
        if not (_ms_dir(out, runs[r], param) / f"point-{k:02d}.npz").exists()
    ]


@ident_app.command("multistart")
def ident_multistart(
    study: StudyOpt = "multistart",
    param: ParamNameOpt = "omega",
    starts: StartsOpt = 4,
    config: IdentCfgOpt = Path("configs/ident.toml"),
    backend: BackendOpt = "slurm",
    workers: Annotated[int | None, typer.Option()] = None,
    slurm_config: SlurmCfgOpt = Path("configs/vel.toml"),
    remote_dir: RemoteOpt = "endo",
    out: OutOpt = DEFAULT_IDENT,
    params: ParamsOpt = DEFAULT_PARAMS,
    time: TimeOpt = None,
) -> None:
    """Re-fit every profile point of ``param`` from random starts; check verdicts.

    Resumable: points already fitted (here or, for slurm, on the cluster) are kept and
    only the missing ones are submitted.
    """
    import dataclasses
    import json

    raw = _ident_raw(config)
    runs = _study_runs(raw, study)
    common = (
        f"--study {study} --param {param} --starts {starts} --config {config} "
        f"--out {out} --params {params}"
    )
    if backend == "local":
        _ms_todo(out, study, param).write_text(
            json.dumps(_ms_missing(raw, runs, out, param)) + "\n"
        )
        ident_ms_task(0, 1, study, param, starts, config, out, params,
                      workers or os.cpu_count())  # fmt: skip
        ident_ms_collect(study, param, config, out, params)
        return
    if backend != "slurm":
        raise typer.BadParameter("backend must be local or slurm")
    from ode.backends import slurm

    s, workdir = _slurm_prepare(slurm_config, remote_dir)
    if time is not None:
        s = dataclasses.replace(s, time=time)
    for run in runs:  # pick up points a previous (e.g. timed-out) array finished
        remote_ms = f"{workdir}/{_ms_dir(out, run, param)}"
        slurm.remote(s.host, f"mkdir -p {remote_ms}")
        slurm.sync_back(s.host, remote_ms, _ms_dir(out, run, param))
    pairs = _ms_missing(raw, runs, out, param)
    todo = _ms_todo(out, study, param)
    todo.parent.mkdir(parents=True, exist_ok=True)
    todo.write_text(json.dumps(pairs) + "\n")
    slurm.push(s.host, out, f"{workdir}/{out}")  # profiles and the todo list
    if not pairs:
        console.print("every point already fitted")
        ident_ms_collect(study, param, config, out, params)
        ident_ms_report(study, param, config, out)
        return
    cap = (s.max_submit - 1) if s.max_submit else len(pairs)
    per = math.ceil(len(pairs) / max(1, cap))
    n_tasks = math.ceil(len(pairs) / per)
    console.print(
        f"{len(runs)} runs, {len(pairs)} points x {starts} starts -> {n_tasks} tasks"
    )
    _slurm_run(
        s,
        workdir,
        name=f"ms-{study}",
        n_tasks=n_tasks,
        chunk_command=(
            f'ident ms-task {common} --task "$SLURM_ARRAY_TASK_ID" --n-tasks {n_tasks}'
        ),
        collect_command=f"ident ms-collect {common}",
        log_dir=f"{out}/logs-ms-{study}",
    )
    for run in runs:
        slurm.sync_back(s.host, f"{workdir}/{_run_dir(out, run)}", _run_dir(out, run))
    ident_ms_report(study, param, config, out)


@ident_app.command("ms-task", hidden=True)
def ident_ms_task(
    task: Annotated[int, typer.Option()],
    n_tasks: Annotated[int, typer.Option()],
    study: StudyOpt = "multistart",
    param: ParamNameOpt = "omega",
    starts: StartsOpt = 4,
    config: IdentCfgOpt = Path("configs/ident.toml"),
    out: OutOpt = DEFAULT_IDENT,
    params: ParamsOpt = DEFAULT_PARAMS,
    workers: Annotated[int | None, typer.Option()] = None,
) -> None:
    import json

    import numpy as np

    from ode import identifiability as idf

    raw = _ident_raw(config)
    runs = _study_runs(raw, study)
    n_workers = workers or int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    todo = [
        (int(r), int(k)) for r, k in json.loads(_ms_todo(out, study, param).read_text())
    ]
    for r, k in todo[task::n_tasks]:
        prob, truth = _ident_problem(raw, runs[r], params)
        j = prob.names.index(param)
        with np.load(_run_dir(out, runs[r]) / f"profile-{param}.npz") as z:
            x = float(z["x"][k])
        seed = 1_000_003 * (r + 1) + k  # reproducible, distinct per run and point
        pts = idf.multistart_point(prob, j, x, truth, starts, seed, n_workers)
        d = _ms_dir(out, runs[r], param)
        d.mkdir(parents=True, exist_ok=True)
        np.savez(
            d / f"point-{k:02d}.npz",
            x=np.array(x),
            nll=np.array([p.nll for p in pts]),
            theta=np.array([p.theta for p in pts]),
            nfev=np.array([p.nfev for p in pts]),
            seed=np.array(seed),
        )
        console.print(
            f"{'/'.join(runs[r])} point {k}: best {min(p.nll for p in pts):.3g}"
        )


@ident_app.command("ms-collect", hidden=True)
def ident_ms_collect(
    study: StudyOpt = "multistart",
    param: ParamNameOpt = "omega",
    config: IdentCfgOpt = Path("configs/ident.toml"),
    out: OutOpt = DEFAULT_IDENT,
    params: ParamsOpt = DEFAULT_PARAMS,
    starts: StartsOpt = 4,
) -> None:
    """Merge truth-start and random-start optima; classify; check every verdict."""
    import json

    import numpy as np

    from ode import identifiability as idf
    from ode import repro

    _ = starts
    raw = _ident_raw(config)
    sigmas = [float(x) for x in raw["ident"].get("sigmas", [raw["ident"]["sigma"]])]
    for run in _study_runs(raw, study):
        prob, truth = _ident_problem(raw, run, params)
        j = prob.names.index(param)
        d = _run_dir(out, run)
        optima: list[tuple[int, Any]] = []  # (point index, ProfilePoint)
        with np.load(d / f"profile-{param}.npz") as z:
            xs = [float(x) for x in z["x"]]
            fitted_sigma = float(z["sigma"]) if "sigma" in z.files else 0.2
            for k in range(len(xs)):
                optima.append(
                    (k, idf.ProfilePoint(xs[k], float(z["nll"][k]), z["theta"][k], 0))
                )
        for k in range(len(xs)):
            f = _ms_dir(out, run, param) / f"point-{k:02d}.npz"
            with np.load(f) as z:
                for v, th in zip(z["nll"], z["theta"], strict=True):
                    optima.append((k, idf.ProfilePoint(xs[k], float(v), th, 0)))
        best = [min((p for kk, p in optima if kk == k), key=lambda p: p.nll)
                for k in range(len(xs))]  # fmt: skip
        nll_min = min(p.nll for p in best)
        old_best = [p for _, p in optima[: len(xs)]]
        improved = sum(
            1 for b, o in zip(best, old_best, strict=True) if b.nll < o.nll - 1e-3
        )
        result: dict[str, Any] = {
            "run": list(run),
            "param": param,
            "points": len(xs),
            "optima": len(optima),
            "improved_points": improved,
            "by_sigma": {},
        }
        for sg in sigmas:
            k2 = (fitted_sigma / sg) ** 2
            verdicts: dict[str, int] = {}
            accepted = 0
            for _, p in optima:
                if (p.nll - nll_min) * k2 > idf.THRESHOLD:
                    continue
                accepted += 1
                v = prob.values(np.asarray(p.theta, dtype=np.float64), {})
                low = repro.run_point(v).criterion.low_ea
                key = "low EA" if low else "disease"
                verdicts[key] = verdicts.get(key, 0) + 1
            pts = idf.rescale(best, fitted_sigma, sg)
            ci = idf.confidence_interval(pts)
            result["by_sigma"][f"{sg:g}"] = {
                "class": idf.classify(pts, float(truth[j])),
                "ci": list(ci),
                "ci_fold": idf.fold_width(ci),
                "spikes": idf.spikes(pts),
                "accepted_optima": accepted,
                "verdicts": verdicts,
            }
        (d / f"multistart-{param}.json").write_text(json.dumps(result, indent=2) + "\n")
        console.print(f"collected multistart {'/'.join(run)}")


@ident_app.command("ms-report")
def ident_ms_report(
    study: StudyOpt = "multistart",
    param: ParamNameOpt = "omega",
    config: IdentCfgOpt = Path("configs/ident.toml"),
    out: OutOpt = DEFAULT_IDENT,
) -> None:
    """Print, per run and sigma: class, CI fold and the verdicts of all fits."""
    import json

    raw = _ident_raw(config)
    for run in _study_runs(raw, study):
        r = json.loads((_run_dir(out, run) / f"multistart-{param}.json").read_text())
        console.print(
            f"[bold]{'/'.join(run)}[/]: {r['optima']} optima, "
            f"{r['improved_points']}/{r['points']} points improved by multistart"
        )
        for sg, e in r["by_sigma"].items():
            console.print(
                f"  sigma={sg:<4s} {_SHORT[e['class']]:4s} x{e['ci_fold']:<7.3g} "
                f"accepted {e['accepted_optima']:3d}  verdicts {e['verdicts']}",
                highlight=False,
            )


# ------------------------------------------------------------------------- design

design_app = typer.Typer(
    help="Experiment design: which data could separate omega.", no_args_is_help=True
)
app.add_typer(design_app, name="design")
DEFAULT_DESIGN = Path("results/design")
TruthsOpt = Annotated[str, typer.Option(help="comma-separated truth names")]


def _design_base(raw: dict[str, Any], truth: str, params: Path) -> tuple[Any, Any]:
    """immune_ef problem at ``truth`` (base model) and its log10 truth vector."""
    return _ident_problem(raw, ("base", truth, "immune_ef"), params)


@design_app.command("structural")
def design_structural(
    truths: TruthsOpt = "default,disease",
    config: IdentCfgOpt = Path("configs/ident.toml"),
    out: OutOpt = DEFAULT_DESIGN,
    params: ParamsOpt = DEFAULT_PARAMS,
) -> None:
    """Noise-free local structural identifiability (sensitivity rank) per design."""
    import dataclasses
    import json

    import numpy as np

    from ode import design
    from ode import identifiability as idf

    raw = _ident_raw(config)
    report: dict[str, Any] = {}
    for truth_name in truths.split(","):
        prob, truth = _design_base(raw, truth_name, params)
        names = list(prob.names)
        vivo: dict[str, Any] = {}
        for label, states, times in (
            ("immune (4 days)", ("M0", "M1", "M2", "K0", "KA"), prob.obs.times),
            ("immune+EF (4 days)", prob.obs.states, prob.obs.times),
            (
                "immune+EF (28 daily)",
                prob.obs.states,
                tuple(308.0 + d for d in range(28)),
            ),
        ):
            pr = dataclasses.replace(
                prob, obs=dataclasses.replace(prob.obs, states=states, times=times)
            )
            vivo[label] = idf.sensitivity_matrix(pr, truth)
        rows: dict[str, Any] = {}
        designs: list[tuple[str, Any]] = [(k, v) for k, v in vivo.items()]
        for arms in design.designs():
            A = design.assay_jacobian([design.ARMS[a] for a in arms], prob.base, names)
            designs.append(
                (f"immune+EF (4 days) + {'+'.join(arms)}",
                 np.vstack([vivo["immune+EF (4 days)"], A]))
            )  # fmt: skip
        for label, S in designs:
            res = design.sensitivity_rank(S, names)
            top = np.argsort(-np.abs(res.null_vector))[:3]
            rows[label] = {
                "rank": res.rank,
                "n_params": len(names),
                "identifiable": res.identifiable,
                "sv_min_over_max": float(
                    res.singular_values[-1] / res.singular_values[0]
                ),
                "weakest_direction": {
                    names[i]: round(float(res.null_vector[i]), 3) for i in top
                },
            }
            console.print(
                f"{truth_name:8s} {label:36s} rank {res.rank}/{len(names)}  "
                f"omega {'yes' if res.identifiable['omega'] else 'NO '}  "
                f"deltaE {'yes' if res.identifiable['deltaE'] else 'NO '}  "
                f"gamma {'yes' if res.identifiable['gamma'] else 'NO '}  "
                f"svmin/svmax {rows[label]['sv_min_over_max']:.1e}",
                highlight=False,
            )
        report[truth_name] = rows
    out.mkdir(parents=True, exist_ok=True)
    (out / "structural.json").write_text(json.dumps(report, indent=2) + "\n")
    _sens_manifest(
        out,
        "structural",
        {
            "method": "numerical sensitivity rank at the truth, noise-free",
            "solver": idf.STRUCT_SOLVER.as_dict(),
            "fd_step_log10": 1e-3,
            "rank_rtol": 1e-7,
            "assumption": "in vitro killing = in vivo omega; culture death = deltaE",
        },
    )


@design_app.command("assays")
def design_assays(
    truths: TruthsOpt = "default,disease",
    config: IdentCfgOpt = Path("configs/ident.toml"),
    out: OutOpt = DEFAULT_DESIGN,
    params: ParamsOpt = DEFAULT_PARAMS,
) -> None:
    """Exact assay-only profiles of omega for every arm subset and sigma."""
    import json

    from ode import design
    from ode import identifiability as idf

    raw = _ident_raw(config)
    sigmas = [float(x) for x in raw["ident"]["sigmas"]]
    report: dict[str, Any] = {}
    for truth_name in truths.split(","):
        prob, truth = _design_base(raw, truth_name, params)
        bounds = {
            n: (float(prob.lo[i]), float(prob.hi[i])) for i, n in enumerate(prob.names)
        }
        j = prob.names.index("omega")
        rows: dict[str, Any] = {}
        for arms in design.designs():
            label = "+".join(arms)
            rows[label] = {}
            ap = design.assay_only_profile(
                [design.ARMS[a] for a in arms], prob.base, bounds, sigmas[0]
            )
            pts = [
                idf.ProfilePoint(float(x), float(v), truth, 0)
                for x, v in zip(ap.x, ap.nll, strict=True)
            ]
            cells: list[str] = []
            for sg in sigmas:
                q = idf.rescale(pts, sigmas[0], sg)
                ci = idf.confidence_interval(q)
                cls = idf.classify(q, float(truth[j]))
                rows[label][f"{sg:g}"] = {
                    "class": cls,
                    "ci": list(ci),
                    "ci_fold": idf.fold_width(ci),
                }
                cells.append(f"{_SHORT[cls]:4s} x{idf.fold_width(ci):<7.3g}")
            console.print(
                f"{truth_name:8s} {label:24s} " + "  ".join(cells), highlight=False
            )
        report[truth_name] = rows
    out.mkdir(parents=True, exist_ok=True)
    (out / "assays.json").write_text(
        json.dumps(
            {"sigmas": sigmas, "feasibility": design.FEASIBILITY, "results": report},
            indent=2,
        )
        + "\n"
    )


@design_app.command("ratio")
def design_ratio(
    config: IdentCfgOpt = Path("configs/ident.toml"),
    out: OutOpt = DEFAULT_DESIGN,
    params: ParamsOpt = DEFAULT_PARAMS,
    taus: Annotated[str, typer.Option(help="between-donor sd of ln omega")] = (
        "0.2,0.5,1.0"
    ),
    power: Annotated[float, typer.Option()] = 0.8,
    d_kappa: Annotated[
        str, typer.Option(help="group-differential kappa factors d")
    ] = "1,1.05,1.1,1.2,1.3,1.5,2,3,5",
    donors: Annotated[
        str, typer.Option(help="donors per group for the differential-kappa grid")
    ] = "9,20,28,40",
    kappa_sigma: Annotated[
        float, typer.Option(help="assay error for the differential-kappa grid")
    ] = 0.2,
    contrasts: Annotated[
        str, typer.Option(help="assumed patient/control folds in R to power for")
    ] = "1.3,2,3,5",
    contrast_sds: Annotated[
        str, typer.Option(help="between-donor sds for the contrast grid")
    ] = "0.5,1.0",
) -> None:
    """Per-donor ratio rule (nk + mac killing over net growth) and donor power."""
    import json

    import numpy as np

    from ode import design, ratio, repro

    raw = _ident_raw(config)
    sigmas = [float(x) for x in raw["ident"]["sigmas"]]
    base = repro.values_for(params_mod.load(params))
    groups = {
        t: math.log(float(raw["ident"]["truths"][t].get("omega", base["omega"])))
        for t in ("default", "disease")
    }
    sg_keys = [f"{sg:g}" for sg in sigmas]
    report: dict[str, Any] = {"sigmas": sigmas, "power": power, "truths": {}}
    rs: dict[str, Any] = {}
    for t, lw in groups.items():
        r = ratio.rates({**base, "omega": math.exp(lw)})
        rs[t] = r
        report["truths"][t] = {
            "log10_omega": lw / math.log(10),
            "r_nk": r.r_nk,
            "r_mac": r.r_mac,
            "net_growth": r.g,
            "R": r.ratio,
            "R_nk_only": r.r_nk / r.g,
        }
        console.print(
            f"{t:8s} r_nk {r.r_nk:.3g}  r_mac {r.r_mac:.3g}  g {r.g:.3g}  "
            f"R {r.ratio:.3f}  (nk-only R {r.r_nk / r.g:.3g})",
            highlight=False,
        )

    def reps(r: Any, direction: str, **kw: Any) -> dict[str, Any]:
        return {
            k: {
                "replicates": ratio.replicates_needed(
                    r, sg, power, direction=direction, **kw
                ),
                "one_replicate_power": ratio.rule_power(r, sg, 1, direction, **kw),
            }
            for k, sg in zip(sg_keys, sigmas, strict=True)
        }

    def show(label: str, cells: dict[str, Any]) -> None:
        console.print(
            f"  {label:44s} replicates "
            + " / ".join(str(v["replicates"]) for v in cells.values())
            + "   1-rep power "
            + " / ".join(f"{v['one_replicate_power']:.2f}" for v in cells.values()),
            highlight=False,
        )

    console.print(f"[bold]per-donor rule, replicates per arm for {power:.0%}[/]")
    rules: dict[str, Any] = {
        "reject_default": reps(rs["default"], "reject"),
        "reject_default_nk_only": reps(rs["default"], "reject", nk_only=True),
        "confirm_disease_kappa_mac_1": reps(rs["disease"], "confirm"),
        "confirm_disease_kappa_mac_3": reps(rs["disease"], "confirm", kappa_mac=3.0),
        "confirm_disease_nk_only": reps(rs["disease"], "confirm", nk_only=True),
    }
    for k, v in rules.items():
        show(k, v)
    report["rules"] = rules
    n_rep = {k: rules["reject_default"][k]["replicates"] or 1 for k in sg_keys}

    grid = np.round(np.arange(-7.2, -3.6 + 1e-9, 0.05), 3)
    c = ratio.curve(base, grid.tolist())
    # threshold donor (R = 1 at the verdict threshold) for size checks
    i_c = int(np.argmin(np.abs(np.log((c.r_nk + c.r_mac) / c.g))))
    at_edge = ratio.Rates(float(c.r_nk[i_c]), float(c.r_mac[i_c]), float(c.g[i_c]))
    fc_full = {
        k: ratio.rule_power(at_edge, sg, n_rep[k], "confirm")
        for k, sg in zip(sg_keys, sigmas, strict=True)
    }
    fc_nk = {
        k: ratio.rule_power(at_edge, sg, n_rep[k], "confirm", nk_only=True)
        for k, sg in zip(sg_keys, sigmas, strict=True)
    }
    report["false_confirm_at_threshold"] = {
        "log10_omega": float(grid[i_c]),
        "R": at_edge.ratio,
        "full": fc_full,
        "nk_only": fc_nk,
    }
    console.print(
        f"  false confirmation at R={at_edge.ratio:.2f}: full "
        + " / ".join(f"{v:.2f}" for v in fc_full.values())
        + "   nk-only "
        + " / ".join(f"{v:.2f}" for v in fc_nk.values()),
        highlight=False,
    )

    a, b = groups["default"], groups["disease"]
    report["donors_omega_only_floor"] = {}
    report["donors_full_spread"] = {}
    report["nonpositive_growth"] = {}
    console.print("[bold]donors per group (default vs disease), 80% power[/]")
    for tau in (float(x) for x in taus.split(",")):
        floor = {
            k: ratio.donors_needed(c, a, b, tau, sg, n_rep[k], power)
            for k, sg in zip(sg_keys, sigmas, strict=True)
        }
        sp = ratio.Spread.uniform(tau)
        # all five factors vary: rank test, donors with net growth <= 0 kept (R = inf)
        full = {
            k: ratio.donors_needed(c, a, b, sp, sg, n_rep[k], power, test="mannwhitney")
            for k, sg in zip(sg_keys, sigmas, strict=True)
        }
        drop = {t: ratio.nonpositive_growth(c, groups[t], sp) for t in groups}
        report["donors_omega_only_floor"][f"{tau:g}"] = floor
        report["donors_full_spread"][f"{tau:g}"] = full
        report["nonpositive_growth"][f"{tau:g}"] = drop
        console.print(
            f"  sd {tau:g}: omega only, Welch (floor) "
            + " / ".join(str(v) for v in floor.values())
            + "   all five factors, Mann-Whitney "
            + " / ".join(str(v) for v in full.values())
            + f"   net growth <= 0 (R = inf): {drop['default']:.1%} / "
            f"{drop['disease']:.1%}",
            highlight=False,
        )

    # smallest patient/control contrast in R each tabulated donor count detects
    report["min_detectable_fold"] = {}
    console.print("[bold]smallest detectable fold in R at the tabulated donors[/]")
    for tau in (float(x) for x in taus.split(",")):
        row_mdf: dict[str, Any] = {}
        for k, sg in zip(sg_keys, sigmas, strict=True):
            nf = cast("int | None", report["donors_full_spread"][f"{tau:g}"][k])
            nfl = cast("int | None", report["donors_omega_only_floor"][f"{tau:g}"][k])
            row_mdf[k] = {
                "five_factors": {
                    "donors": nf,
                    "fold": ratio.min_detectable_fold(
                        c,
                        a,
                        ratio.Spread.uniform(tau),
                        sg,
                        n_rep[k],
                        nf,
                        power,
                        test="mannwhitney",
                    )
                    if nf
                    else None,
                },
                "omega_only": {
                    "donors": nfl,
                    "fold": ratio.min_detectable_fold(
                        c, a, tau, sg, n_rep[k], nfl, power
                    )
                    if nfl
                    else None,
                },
            }
        report["min_detectable_fold"][f"{tau:g}"] = row_mdf
        console.print(
            f"  sd {tau:g}: five factors "
            + " / ".join(
                f"{v['five_factors']['fold']:.2f}x@{v['five_factors']['donors']}"
                for v in row_mdf.values()
            )
            + "   omega only "
            + " / ".join(
                f"{v['omega_only']['fold']:.2f}x@{v['omega_only']['donors']}"
                for v in row_mdf.values()
            ),
            highlight=False,
        )

    # group-differential calibration, kappa_patient = d * kappa_control (control 1),
    # with kappa = omega_vivo / omega_dish: d > 1 means the patients' dish
    # under-reads (contrast inflated), 1/d that it over-reads (contrast eroded).
    tau_max = max(float(x) for x in taus.split(","))
    ds = [float(x) for x in d_kappa.split(",")]
    ns = [int(x) for x in donors.split(",")]
    kk = f"{kappa_sigma:g}"
    nr = n_rep.get(kk, 1)
    models: dict[str, tuple[Any, str]] = {
        "omega_only_welch": (tau_max, "welch"),
        "five_factors_mannwhitney": (ratio.Spread.uniform(tau_max), "mannwhitney"),
    }
    diff: dict[str, Any] = {
        "sd": tau_max,
        "sigma": kappa_sigma,
        "replicates": nr,
        "models": {},
    }
    for mname, (spread, test) in models.items():
        console.print(
            f"[bold]differential kappa, {mname}, sd {tau_max:g}, "
            f"sigma {kappa_sigma:g}[/]"
        )
        rows: dict[str, Any] = {}
        for nd in ns:
            cells: dict[str, Any] = {}
            for d in ds:
                cells[f"{d:g}"] = {
                    "power_over_read": ratio.group_power(
                        c, a, b, spread, kappa_sigma, nr, nd, kappa_b=1 / d, test=test
                    ),
                    "power_under_read": ratio.group_power(
                        c, a, b, spread, kappa_sigma, nr, nd, kappa_b=d, test=test
                    ),
                    "false_positive": ratio.group_power(
                        c, a, a, spread, kappa_sigma, nr, nd, kappa_b=d, test=test
                    ),
                }
            ok_over = [d for d in ds if cells[f"{d:g}"]["power_over_read"] >= power]
            ok_fp = [d for d in ds if cells[f"{d:g}"]["false_positive"] <= 0.10]
            rows[str(nd)] = {
                "by_d": cells,
                "largest_d_over_read_at_power": max(ok_over) if ok_over else None,
                "largest_d_under_read_false_positive_le_0.10": max(ok_fp)
                if ok_fp
                else None,
            }
            console.print(
                f"  n {nd:>3}: over-read power "
                + " ".join(f"{v['power_over_read']:.2f}" for v in cells.values())
                + f"  | largest d {rows[str(nd)]['largest_d_over_read_at_power']}"
                + "   under-read false positive "
                + " ".join(f"{v['false_positive']:.2f}" for v in cells.values()),
                highlight=False,
            )
        diff["models"][mname] = rows
    diff["d"] = ds
    report["differential_kappa"] = diff

    # donors per group for an assumed contrast f: patients' killing = controls' / f,
    # both groups around the default truth; five factors vary, rank test
    by_f: dict[str, Any] = {
        "sigma": kappa_sigma,
        "replicates": nr,
        "test": "mannwhitney",
        "d_max": 4000,
        "donors": {},
    }
    console.print(f"[bold]donors per group by assumed contrast, sigma {kk}[/]")
    for f in (float(x) for x in contrasts.split(",")):
        row_f = {
            f"{sd:g}": ratio.donors_needed(
                c,
                a,
                a,
                ratio.Spread.uniform(sd),
                kappa_sigma,
                nr,
                power,
                d_max=by_f["d_max"],
                test="mannwhitney",
                kappa_b=f,
            )
            for sd in (float(x) for x in contrast_sds.split(","))
        }
        by_f["donors"][f"{f:g}"] = row_f
        console.print(
            f"  {f:g}x: " + "  ".join(f"sd {k} -> {v}" for k, v in row_f.items()),
            highlight=False,
        )
    report["donors_by_contrast"] = by_f
    report["replicates_used_for_donors"] = n_rep
    report["conditions"] = design.CONDITIONS
    report["curve"] = {
        "log10_omega": grid.tolist(),
        "R": ((c.r_nk + c.r_mac) / c.g).tolist(),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "ratio.json").write_text(json.dumps(report, indent=2) + "\n")
    _sens_manifest(
        out,
        "ratio",
        {
            "rule": "reject reduced clearance if one-sided 95% LB of "
            "(r_nk + r_mac)/(growth - deltaE) > 1; confirm if UB < 1 (delta method)",
            "error_model": "log-normal sd sigma per replicate rate, geometric mean",
            "donor_model": "ln omega ~ N(group, sd^2) through the model steady "
            "state; optional independent log-normal factors on NK and M1 density, "
            "growth and deltaE (same sd)",
            "group_test": "two-sided, alpha 0.05. donors_omega_only_floor: Welch t "
            "on per-donor ln R. donors_full_spread and the five-factor "
            "differential-kappa grid: Mann-Whitney on R, donors with net growth "
            "<= 0 kept as R = inf",
            "donors_by_contrast": "both groups around the default truth, patients' "
            "killing divided by the assumed fold; five factors, Mann-Whitney; "
            "null = more than d_max donors",
            "assumption": "dish killing = in vivo omega / kappa; neither arm "
            "carries M2 support at the donor's level; donor densities known; "
            "confirmation in the disease regime rests on the flagged mac arm",
        },
    )


@design_app.command("two-condition")
def design_two_condition(
    config: IdentCfgOpt = Path("configs/ident.toml"),
    out: OutOpt = DEFAULT_DESIGN,
    params: ParamsOpt = DEFAULT_PARAMS,
    d_other: Annotated[
        str, typer.Option(help="residual group-differential kappa factors")
    ] = "1,1.2,1.5,2",
    d_pf: Annotated[
        float, typer.Option(help="fluid component of group kappa (illustrative)")
    ] = 2.0,
    donors: Annotated[str, typer.Option(help="donors per group")] = "20,40",
    sd: Annotated[float, typer.Option(help="between-donor sd")] = 1.0,
    sigma: Annotated[float, typer.Option(help="assay error")] = 0.2,
) -> None:
    """washed vs own-PF primary readout under group-differential kappa.

    Patients' dish killing is off by a factor f relative to controls. In washed
    cells f = d_pf * d_other; with the donor's own peritoneal fluid in the dish the
    fluid component is carried and f = d_other. d_pf acts in the direction of fluid
    suppression (dish over-reads patients); d_other may act either way.
    """
    import json

    import numpy as np

    from ode import ratio, repro

    raw = _ident_raw(config)
    base = repro.values_for(params_mod.load(params))
    lw = {
        t: math.log(float(raw["ident"]["truths"][t].get("omega", base["omega"])))
        for t in ("default", "disease")
    }
    grid = np.round(np.arange(-7.2, -3.6 + 1e-9, 0.05), 3)
    c = ratio.curve(base, grid.tolist())
    models: dict[str, tuple[Any, str]] = {
        "omega_only_welch": (sd, "welch"),
        "five_factors_mannwhitney": (ratio.Spread.uniform(sd), "mannwhitney"),
    }
    ds = [float(x) for x in d_other.split(",")]
    ns = [int(x) for x in donors.split(",")]
    report: dict[str, Any] = {
        "d_pf": d_pf,
        "sd": sd,
        "sigma": sigma,
        "replicates": 1,
        "models": {},
    }

    def run(spread: Any, test: str, n: int, f: float, true_contrast: bool) -> float:
        b = lw["disease"] if true_contrast else lw["default"]
        # dish over-reads patients by f: kappa_patient = omega_vivo/omega_dish = 1/f
        return ratio.group_power(
            c, lw["default"], b, spread, sigma, 1, n, kappa_b=1 / f, test=test
        )

    for mname, (spread, test) in models.items():
        console.print(f"[bold]{mname}, sd {sd:g}, sigma {sigma:g}, d_pf {d_pf:g}[/]")
        console.print(
            "  n   d_other | own_pf: power same/opp  FP same/opp "
            "| washed: power same/opp  FP same/opp",
            highlight=False,
        )
        rows: dict[str, Any] = {}
        for n in ns:
            for d in ds:
                cell: dict[str, Any] = {}
                for primary, fpf in (("own_pf", 1.0), ("washed", d_pf)):
                    for direction, f_other in (("same", d), ("opposite", 1 / d)):
                        f = fpf * f_other
                        cell[f"{primary}_{direction}"] = {
                            "power": run(spread, test, n, f, True),
                            "false_positive": run(spread, test, n, f, False),
                        }
                rows[f"n{n}_d{d:g}"] = {"n": n, "d_other": d, **cell}
                q = cell
                console.print(
                    f"  {n:<3} {d:<7g} | "
                    f"{q['own_pf_same']['power']:.2f}/{q['own_pf_opposite']['power']:.2f}"
                    f"   {q['own_pf_same']['false_positive']:.2f}/"
                    f"{q['own_pf_opposite']['false_positive']:.2f}       | "
                    f"{q['washed_same']['power']:.2f}/{q['washed_opposite']['power']:.2f}"
                    f"   {q['washed_same']['false_positive']:.2f}/"
                    f"{q['washed_opposite']['false_positive']:.2f}",
                    highlight=False,
                )
        report["models"][mname] = rows
    out.mkdir(parents=True, exist_ok=True)
    (out / "two_condition.json").write_text(json.dumps(report, indent=2) + "\n")
    _sens_manifest(
        out,
        "two_condition",
        {
            "model": "patients' dish killing off by f relative to controls; washed "
            "f = d_pf * d_other, own_pf f = d_other (fluid component carried)",
            "d_pf_basis": "illustrative; no sourced magnitude for the fluid effect",
            "group_test": "two-sided; welch on ln R (omega only) or Mann-Whitney on "
            "R with R = inf for net growth <= 0 (five factors)",
            "false_positive": "both groups in the default regime",
            "assumption": "own_pf removes the fluid component exactly and adds no "
            "noise; residual d_other (isolation, 3D structure, E:T, assay time) is "
            "not measurable in a dish",
        },
    )


@design_app.command("brief")
def design_brief(
    results: OutOpt = DEFAULT_DESIGN,
    dest: Annotated[Path, typer.Option(help="markdown file to write")] = Path(
        "docs/lab-brief.md"
    ),
    pilot: Annotated[str, typer.Option(help="pilot donor range, lo-hi")] = "6-10",
    contrast: Annotated[
        float | None,
        typer.Option(help="mark one fold in R from ratio.json as chosen (no default)"),
    ] = None,
    centre_max: Annotated[
        int, typer.Option(help="donors per group one centre can supply (assumed)")
    ] = 40,
    control_lysis: Annotated[
        str, typer.Option(help="control specific lysis for the literature conversion")
    ] = "0.4,0.5,0.6",
) -> None:
    """Render the one-page lab brief from results/design/{ratio,two_condition}.json.

    Every number comes from those files (or is computed here from them); rerun
    `endo design ratio` and `endo design two-condition` first, then `nix fmt`.
    """
    import hashlib
    import json

    from scipy import stats  # pyright: ignore[reportMissingTypeStubs]

    from ode import design

    files = [results / "ratio.json", results / "two_condition.json"]
    sha = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    r = json.loads(files[0].read_text())
    tc = json.loads(files[1].read_text())
    sg = [f"{x:g}" for x in r["sigmas"]]
    pct = " / ".join(f"{float(x):.0%}" for x in sg)
    rules = r["rules"]

    def reps(key: str) -> str:
        return " / ".join(str(rules[key][k]["replicates"]) for k in sg)

    full = r["donors_full_spread"]
    floor = r["donors_omega_only_floor"]
    sds = list(full)
    t = r["truths"]
    r_free, r_dis = float(t["default"]["R"]), float(t["disease"]["R"])
    m = tc["models"]["five_factors_mannwhitney"]
    mo = tc["models"]["omega_only_welch"]
    n0 = max(v["n"] for v in m.values())  # closest to the rank-test donor count
    p_lo, p_hi = (int(x) for x in pilot.split("-"))

    def sd_ci_fold(n: int) -> float:
        """Width (hi/lo) of the 95% interval for a standard deviation from n donors."""
        df = n - 1
        hi = float(stats.chi2.ppf(0.975, df))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
        lo = float(stats.chi2.ppf(0.025, df))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
        return math.sqrt(hi / lo)

    def fold(s: str, model: str) -> str:
        v = r["min_detectable_fold"][s][sg[1]][model]["fold"]
        return "none" if v is None else f"{v:.1f}x"

    def cell(model: dict[str, Any], n: int, d: float, key: str, stat: str) -> str:
        return f"{model[f'n{n}_d{d:g}'][key][stat]:.2f}"

    d_others = sorted({v["d_other"] for v in m.values()})
    bc = r["donors_by_contrast"]
    bsd = list(next(iter(bc["donors"].values())))
    if contrast is not None and f"{contrast:g}" not in bc["donors"]:
        raise typer.BadParameter(f"{contrast:g}x not in ratio.json donors_by_contrast")

    def nd(f: str, s: str) -> str:
        v = bc["donors"][f][s]
        return f"> {bc['d_max']}" if v is None else str(v)

    cl = [float(x) for x in control_lysis.split(",")]

    def conv(p: design.PooledEffect) -> list[tuple[float, float, float]]:
        return [
            (
                design.lysis_rate_ratio(x, p.md),
                design.lysis_rate_ratio(x, p.hi),
                design.lysis_rate_ratio(x, p.lo),
            )
            for x in cl
        ]

    def ci(p: design.PooledEffect) -> str:
        return f"{p.md:g} ({p.lo:g} to {p.hi:g}; I2 {p.i2:g}%; n {p.n})"

    def conv_row(site: str, p: design.PooledEffect) -> str:
        cells = " | ".join(f"{a:.2f}x ({b:.2f} to {c:.2f})" for a, b, c in conv(p))
        return f"| {site} | {ci(p)} | {cells} |"

    conv_head = [
        "| NK source | mean difference (95% CI; I2; n) | "
        + " | ".join(f"rate ratio at {x:.0%} control lysis" for x in cl)
        + " |",
        "| --- | --- | " + " | ".join("---" for _ in cl) + " |",
    ]
    anchor = design.PRIMARY_ANCHOR
    pf = conv(design.NK_LYSIS_META[anchor])
    pf_lo, pf_hi = min(v[0] for v in pf), max(v[0] for v in pf)
    others = {k: v for k, v in design.NK_LYSIS_META.items() if k != anchor}
    lu = design.NK_LYTIC_UNITS_META
    pc = design.NK_PERCENT_META
    auto = design.AUTOLOGOUS_FOLD

    def tag(f: str) -> str:
        notes: list[str] = []
        if contrast is not None and float(f) == contrast:
            notes.append("chosen")
        if round(float(f), 1) == round(pf_lo, 1):
            notes.append("pooled K562 anchor")
        if round(float(f)) == round(r_free / r_dis):
            notes.append(f"model's own is {r_free / r_dis:.1f}x")
        return f"{f}x" + (f" ({'; '.join(notes)})" if notes else "")

    over = {
        s: [
            f
            for f in bc["donors"]
            if (v := bc["donors"][f][s]) is None or v > centre_max
        ]
        for s in bsd
    }
    centre = " and ".join(
        f"at sd {s} for {', '.join(f'{f}x' for f in fs)}"
        for s, fs in over.items()
        if fs
    )
    if centre:
        centre = (
            f"More than the {centre_max} donors per group one centre is assumed "
            "to supply (an assumption, not sourced) are needed "
            f"{centre}; those cases need several centres."
        )
    s0 = bsd[0]
    sd0 = [v for v in (bc["donors"][f][s0] for f in bc["donors"]) if v is not None]
    sd_x = [
        bc["donors"][f][bsd[-1]] / bc["donors"][f][s0]
        for f in bc["donors"]
        if bc["donors"][f][bsd[-1]] and bc["donors"][f][s0]
    ]
    # model's own disease-free vs sustained-lesion contrast, per cell vs density:
    # r_nk = omega gamma KA and r_mac = omega (1 - gamma) M1, so density ~ r / omega
    w_def, w_dis = (10.0 ** float(t[k]["log10_omega"]) for k in ("default", "disease"))
    w_fold = w_def / w_dis
    ka_fold = (t["default"]["r_nk"] / w_def) / (t["disease"]["r_nk"] / w_dis)
    m1_fold = (t["disease"]["r_mac"] / w_dis) / (t["default"]["r_mac"] / w_def)
    stages = " / ".join(f"{x:g}" for x in design.HETEROLOGOUS_LYSIS)
    lines = [
        "# Lab brief: an in vitro test of reduced clearance",
        "",
        "Generated by `endo design brief` from `results/design/ratio.json` "
        f"(sha256 `{sha['ratio.json']}`) and `results/design/two_condition.json` "
        f"(sha256 `{sha['two_condition.json']}`). Model-based design, synthetic "
        "data only; a hypothesis to test, not medical advice.",
        "",
        "**Question.** In the Miller et al. 2025 model, onset occurs when total "
        "clearance falls below growth. Per donor that is "
        "R = (NK killing + M1 killing) / net growth of endometrial cells, with "
        "R < 1 meaning reduced clearance. The primary readout is the contrast in "
        "ln R between patients and surgically confirmed controls; the per-donor "
        "R > 1 rule is secondary.",
        "",
        "**Effect size.** No single contrast is assumed. The pooled cytotoxicity "
        "estimates come mostly from K562 targets and convert to about "
        f"{pf_lo:.1f}x ({pf_lo:.2f}x to {pf_hi:.2f}x in peritoneal fluid, below). "
        "The only autologous-endometrium "
        f"evidence (Oosterlynck 1991, one study) suggests about {auto:g}x "
        "(secondary summary, not verified). The proposed assay uses endometrial "
        "targets, which is what the model's omega means, so the true contrast for "
        f"this assay is unknown between roughly {pf_lo:.1f}x and {auto:g}x, and "
        "the donor table spans that. The model's own contrast is "
        f"{r_free / r_dis:.1f}x (R = {r_free:.2f} disease-free against "
        f"{r_dis:.2f} sustained-lesion), from the model, not from observation.",
        "",
        "**Population.** The model describes the onset of early, superficial "
        "peritoneal lesions. A difference found in women with established disease "
        "is an association, not evidence that reduced clearance causes onset. The "
        "meta-analysis below found no significant difference in NK cytotoxicity "
        "between early and advanced stage, which does not match the model's "
        "split between a disease-free and a sustained-lesion state.",
        "",
        "## Literature anchor (crude conversion)",
        "",
        "Azeze et al., Changes in the number and activity of natural killer cells "
        "and its clinical association with endometriosis: systematic review and "
        f"meta-analysis, {design.META_CITE}; 29 case-control and 2 "
        "cross-sectional studies from 13 countries, mostly K562 targets. Pooled "
        "NK cytotoxicity, patients minus controls, in % specific lysis, converted "
        "to a control/patient killing-rate ratio by the rule under Arms, "
        "-ln(1 - f), at the stated control lysis; intervals from the 95% CI of "
        "the difference.",
        "",
        f"Primary anchor, {anchor} (the compartment the model describes, and the "
        "most homogeneous):",
        "",
        *conv_head,
        conv_row(anchor, design.NK_LYSIS_META[anchor]),
        "",
        "Other compartments:",
        "",
        *conv_head,
        *[conv_row(k, v) for k, v in others.items()],
        "",
        "This is a crude conversion: it ignores E:T ratio, target type and "
        "saturation, and covers NK killing only (an unchanged M1 term makes the "
        f"contrast in R smaller). Blood lytic units, {ci(lu)}, do not convert "
        "under this rule.",
        "",
        "| contrast in R | "
        + " | ".join(f"donors per group, sd {s}" for s in bsd)
        + " |",
        "| --- | " + " | ".join("---" for _ in bsd) + " |",
        *[
            f"| {tag(f)} | " + " | ".join(nd(f, s) for s in bsd) + " |"
            for f in bc["donors"]
        ],
        "",
        f"All five factors vary, rank test, 80% power, {bc['sigma']:.0%} error, "
        f"{bc['replicates']} replicate(s) per arm. {centre}".rstrip(),
        "",
        "## NK numbers vs per-cell killing",
        "",
        "The same meta-analysis found NK cell percentages not reduced: blood "
        f"{ci(pc['blood'])} and peritoneal fluid {ci(pc['peritoneal fluid'])}, "
        f"both non-significant and heterogeneous; uterine {ci(pc['uterine'])}, "
        "higher. The deficit is in per-cell killing.",
        "",
        "- In the model, per-cell killing is omega and density is a separate "
        "factor (NK killing = omega x gamma x KA). A per-cell defect at "
        "unchanged density maps onto omega, and the contrast table above is "
        "computed that way (killing divided by the fold, densities fixed).",
        "- The model's own disease-free vs sustained-lesion contrast does not "
        f"have that form. Omega falls {w_fold:.1f}x, but activated NK density "
        f"falls about {ka_fold / 10 ** math.floor(math.log10(ka_fold)):.0f} x "
        f"10^{math.floor(math.log10(ka_fold))}-fold and M1 density "
        f"rises {m1_fold:.0f}-fold, so its "
        f"{r_free / r_dis:.1f}x contrast in R comes mostly from densities, "
        "which the meta-analysis does not support.",
        "- The model uses one omega for NK and M1 cells, so a per-cell defect in "
        "NK cells alone has no separate parameter.",
        "- Percentages of lymphocytes are not densities per mL, and the model's "
        "KA counts activated NK cells only, so the comparison is indirect.",
        "",
        "## Arms (separate wells, no co-culture, no gamma needed)",
        "",
        "| arm | well | readout | literature |",
        "| --- | --- | --- | --- |",
        f"| nk | NK cells + endometrial targets | specific lysis -> NK killing rate "
        f"| {design.FEASIBILITY['nk'].split(':')[0]} (Oosterlynck 1991) |",
        f"| mac | M1 macrophages + targets | specific lysis -> M1 killing rate "
        f"| {design.FEASIBILITY['mac'].split(':')[0]}: no primary killing data |",
        "| neither | targets, no killers, M2 support at the donor's level | net "
        "expansion -> net growth | flag: no sourced net-growth assay |",
        "",
        "Killing rates are scaled to the donor's peritoneal NK and M1 densities.",
        "R is a ratio of rates. The model reads specific lysis f after an assay "
        f"of {design.LYSIS_TAU * 24:g} h at {design.DEFAULT_K / 1e5:g} x 10^5 "
        "effectors/mL "
        "as a per-target killing rate -ln(1 - f) / duration, and scales it by "
        "the donor's peritoneal density / the well density. Net growth is "
        "ln(final / initial target count) / culture time, over "
        f"{design.CULTURE_TAU * 24:g} h.",
        "Each killing arm runs in two conditions: **washed** effectors, and "
        "effectors in the donor's **own cell-free peritoneal fluid**. The gap "
        "measures the fluid's effect, one source of group-differential "
        "calibration; it is not the full calibration (see assumptions).",
        "",
        "## Replicates and donors",
        "",
        f"At the model's own contrast ({r_free / r_dis:.1f}x). Replicates per arm "
        f"for 80% power at {pct} assay error: "
        f"reject reduced clearance {reps('reject_default')}; confirm it "
        f"{reps('confirm_disease_kappa_mac_1')}.",
        "",
        "| between-donor sd | donors per group, all five factors vary (rank "
        "test) | smallest contrast in R detected (80%) | omega only (floor, "
        "t-test) | smallest contrast, floor |",
        "| --- | --- | --- | --- | --- |",
        *[
            f"| {s} | {full[s][sg[1]]} | {fold(s, 'five_factors')} "
            f"| {floor[s][sg[1]]} | {fold(s, 'omega_only')} |"
            for s in sds
        ],
        "",
        f"At {float(sg[1]):.0%} error; the five factors are omega, NK and M1 "
        "density, growth and natural death. Donors with net growth <= 0 count as "
        "R = infinity.",
        "",
        "## Decision rule (primary readout)",
        "",
        "- Supports reduced clearance: patients' ln R lower than controls' "
        "(two-sided rank test, alpha 0.05).",
        "- Against it: no difference at the donor count powered for a stated "
        "contrast (table under Literature anchor). A null result rules out only "
        "contrasts at least that large; the smallest-contrast column gives the "
        "bound at each tabulated count.",
        "",
        "## Per-donor rule (secondary) and calibration",
        "",
        "1. Reject reduced clearance in a donor: one-sided 95% lower bound of R "
        f"above 1. A disease-free donor in the model has R = {r_free:.2f}, so "
        f"the rule fails once dish killing under-reads NK killing by "
        f"{r_free:.2f}x.",
        "1. Confirm it: one-sided 95% upper bound below 1. A donor in the "
        f"model's sustained-lesion state has R = {r_dis:.2f} and almost all "
        "killing is by M1 macrophages, so confirmation rests on the flagged mac "
        "arm. NK-only readouts are conservative for rejecting and "
        "anti-conservative for confirming.",
        "1. Between groups: a calibration that differs between patients and "
        "controls biases the contrast. With own fluid as the primary readout "
        f"and an illustrative fluid effect of {tc['d_pf']:g}x, at {n0} donors "
        "per group the false-positive rate with all five factors varying is "
        + ", ".join(
            f"{cell(m, n0, d, 'own_pf_same', 'false_positive')} "
            f"(washed {cell(m, n0, d, 'washed_same', 'false_positive')})"
            f" at residual {d:g}x"
            for d in d_others
        )
        + "; with omega varying alone it is "
        + ", ".join(
            f"{cell(mo, n0, d, 'own_pf_same', 'false_positive')}" for d in d_others
        )
        + ". More donors do not remove a bias.",
        "",
        "## Assumptions",
        "",
        "- killing per cell in the dish equals in vivo killing up to a factor "
        "kappa; the residual group difference in kappa (cell isolation, 3D "
        "structure, effector:target ratio, assay time) cannot be measured in a "
        "dish",
        "- the neither arm carries M2 support at the donor's level; a bare "
        "target-only culture has no growth in the model",
        "- donors' peritoneal NK and M1 densities are measured",
        "- log-normal assay error, equal across arms; scenario values for "
        "between-donor spread, not sourced",
        "- all numbers come from the model fitted to its own synthetic data",
        "- all clearance is attributed to effectors. Oosterlynck 1991 found the "
        "defect persisted, less pronounced, with heterologous effectors, and "
        "attributed part of it to endometrial resistance; patients' endometrial "
        f"cells were lysed {stages}% by stage by male-donor effectors (secondary "
        "summary, not verified). Part of a real deficit may therefore be target "
        "resistance, which the model has no term for. An assay with each donor's "
        "own cells on both sides cannot separate the two",
        "",
        "## Design option (flag): crossed effectors x targets",
        "",
        "Patient and control effectors, each against patient and control "
        "endometrial targets (2 x 2). The effector contrast at fixed targets "
        "measures the killing defect; the target contrast at fixed effectors "
        "measures target resistance. Flagged: it needs heterologous pairing "
        "(HLA mismatch may add allo-killing), the model has no resistance term to "
        "map the target contrast onto, and it is not powered here.",
        "",
        f"## First ask: a pilot of {pilot} donors",
        "",
        "The pilot has two purposes. First, assay feasibility (including the "
        "washed vs own-fluid gap) and a rough between-donor spread: at a given "
        f"contrast, sd {bsd[-1]} needs {min(sd_x):.1f}x to {max(sd_x):.1f}x the "
        f"donors of sd {s0}, and the 95% interval for the spread runs from x to "
        f"{sd_ci_fold(p_lo):.1f}x ({p_lo} donors) or {sd_ci_fold(p_hi):.1f}x "
        f"({p_hi} donors). Second, an estimate of the contrast against "
        "autologous endometrial targets, which no well-powered study has made. "
        f"That single unknown moves the donor count from {min(sd0)} to "
        f"{max(sd0)} per group at sd {s0}. A sizing step follows. Controls "
        "need surgically confirmed absence of disease and peritoneal fluid, so "
        "a clinical collaborator is required.",
        "",
    ]
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines))
    console.print(f"wrote {dest}")
