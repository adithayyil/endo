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
