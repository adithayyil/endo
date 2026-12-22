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


TODO_ENTRY = """
[x]
value = 0.0
lo = 0.0
hi = 0.0
source = "TODO"
borrowed = false
todo = true
"""


def test_params_lint(repo_root: Path, tmp_path: Path) -> None:
    base = str(repo_root / "data/params/base.toml")
    assert cli.invoke(app, ["params", "lint", base]).exit_code == 0
    assert cli.invoke(app, ["params", "lint", base, "--release"]).exit_code == 0
    todo = tmp_path / "todo.toml"
    todo.write_text(TODO_ENTRY)
    assert cli.invoke(app, ["params", "lint", str(todo)]).exit_code == 0
    assert cli.invoke(app, ["params", "lint", str(todo), "--release"]).exit_code == 1


def test_template_config_parses(repo_root: Path) -> None:
    from ode.runner import load_config

    assert load_config(repo_root / "configs/template.toml").name == "template"


def test_lint_output_keeps_param_names(tmp_path: Path) -> None:
    todo = tmp_path / "todo.toml"
    todo.write_text(TODO_ENTRY)
    res = cli.invoke(app, ["params", "lint", str(todo), "--release"])
    flat = " ".join(res.output.split())
    assert "[x] still marked todo" in flat
