from __future__ import annotations

from pathlib import Path

import pytest

from ode import params

GOOD = {
    "a": {
        "value": 1.0,
        "lo": 0.5,
        "hi": 2,
        "source": "table 1",
        "borrowed": False,
        "todo": False,
    },
    "b": {
        "value": 0.0,
        "lo": 0.0,
        "hi": 0.0,
        "source": "TODO",
        "borrowed": True,
        "todo": True,
    },
}


def test_parse_good() -> None:
    pset = params.parse(GOOD)
    assert pset["a"].hi == 2.0
    assert pset.todos() == ("b",)
    assert params.lint(pset) == []


def test_todo_blocks_use() -> None:
    pset = params.parse(GOOD)
    assert pset.values(["a"]) == {"a": 1.0}
    with pytest.raises(params.TodoParameterError, match="b"):
        pset.values(["a", "b"])


def test_undefined_param() -> None:
    with pytest.raises(params.ParameterFileError, match="zzz"):
        params.parse(GOOD).require_ready(["zzz"])


def test_release_lint_rejects_todo() -> None:
    assert params.lint(params.parse(GOOD), release=True) == ["[b] still marked todo"]


def test_lint_bounds() -> None:
    bad = {"a": {**GOOD["a"], "value": 5.0}}
    assert "outside" in params.lint(params.parse(bad))[0]


@pytest.mark.parametrize(
    ("patch", "msg"),
    [
        ({"value": None}, "number"),
        ({"todo": "no"}, "boolean"),
        ({"extra": 1}, "unknown keys"),
        ({"value": True}, "number"),
        ({"value": float("inf")}, "finite"),
    ],
)
def test_malformed(patch: dict[str, object], msg: str) -> None:
    entry = {**GOOD["a"], **patch}
    if patch.get("value", 0) is None:
        del entry["value"]
        msg = "missing keys"
    with pytest.raises(params.ParameterFileError, match=msg):
        params.parse({"a": entry})


def test_base_file_loads(repo_root: Path) -> None:
    pset = params.load(repo_root / "data/params/base.toml")
    assert {"rho0", "beta1", "omega"} <= set(pset.names())
    assert params.lint(pset) == []
