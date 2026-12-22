# endo

Python port and extension of the Miller et al. 2025 immune-onset ODE model of
endometriosis lesion onset (J. R. Soc. Interface 22(229):20250076).

> All outputs are hypotheses and method demos. Not medical advice, not diagnostic.

Status: scaffold (phase 0). The model equations and parameter values are not
transcribed yet. See [ARCH.md](ARCH.md) for the plan.

## usage

```
nix develop             # or `direnv allow` (uses .envrc)
nix flake check         # pytest fast tier, ruff, pyright, treefmt, params lint
nix run . -- --help     # the `endo` cli
nix run .#slow-tests    # slow + regression tier
nix build .#release     # wheel + sdist + api docs
nix fmt
```

Day to day, `uv add <pkg>` edits `pyproject.toml` and `uv.lock`; nix consumes the lock
through uv2nix.

## layout

- `src/ode/`: model spec, codegen, solver, runner, backends (local, slurm)
- `data/params/base.toml`: parameters with provenance (`todo = true` until sourced)
- `data/upstream`: symlink to the hash-pinned upstream MATLAB/AUTO code (devshell)
- `configs/`: one toml per experiment
- `results/`: content-addressed cache; only manifests are tracked

## upstream

Miller, Germano, Chenoweth, Holdsworth-Carson (2025). Code: zenodo
10.5281/zenodo.15353770 (CC-BY-4.0). This port is a derivative of that work and
credits it as required; see `CITATION.cff`.

## license

MIT, see [LICENSE](LICENSE). The upstream model code is CC-BY-4.0.
