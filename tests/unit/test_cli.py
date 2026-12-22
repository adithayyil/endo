from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from ode.cli import app

cli = CliRunner()


def test_help() -> None:
    res = cli.invoke(app, ["--help"])
    assert res.exit_code == 0
    for cmd in ("run", "sweep", "collect", "sens", "ident", "export", "params"):
        assert cmd in res.output


def test_params_lint(repo_root: Path) -> None:
    path = str(repo_root / "data/params/base.toml")
    assert cli.invoke(app, ["params", "lint", path]).exit_code == 0
    assert cli.invoke(app, ["params", "lint", path, "--release"]).exit_code == 1


def test_template_config_parses(repo_root: Path) -> None:
    from ode.runner import load_config

    assert load_config(repo_root / "configs/template.toml").name == "template"


def test_lint_output_keeps_param_names(repo_root: Path) -> None:
    path = str(repo_root / "data/params/base.toml")
    res = cli.invoke(app, ["params", "lint", path, "--release"])
    assert "[omega] still marked todo" in res.output
