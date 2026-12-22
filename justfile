# thin aliases over nix/uv commands

default:
    @just --list

check:
    nix flake check

test *args:
    pytest -m "not slow and not regression" {{args}}

slow *args:
    nix run .#slow-tests -- {{args}}

fmt:
    nix fmt

lint:
    ruff check .
    pyright

params:
    endo params lint data/params/base.toml

build:
    nix build .#release

# add a python dependency (then re-enter the shell so nix picks up uv.lock)
add *pkgs:
    uv add {{pkgs}}
