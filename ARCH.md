# ARCH.md: endo

reproduce and extend the miller et al. 2025 immune-onset ODE model of endometriosis lesion onset (J. R. Soc. Interface 22(229):20250076). python port, identifiability analysis, one mechanistic extension. nix flake for the environment, uv for python deps.

all outputs are hypotheses and method demos. not medical advice, not diagnostic.

## references

- paper: PMC12343144, bioRxiv 2025.01.20.633967
- code: github.com/clairemiller/math_modelling_immune_endo, zenodo 10.5281/zenodo.15353770 (matlab ode15s, AUTO-07p)
- parameters: figshare supplement 10.6084/m9.figshare.c.7881997
- hormone backbone (for extension a): GynCycle (github.com/SoFiwork/GynCycle), Arbeláez-Gómez et al. 2022 (J. Theor. Biol. 532:110922)

## model summary

8 ODEs, 3 cell types:

- macrophages: M0 (resting), M1 (pro-inflammatory), M2 (pro-repair)
- NK cells: K0 (resting), KA (activated)
- endometrial cells: E0 (eutopic), EF (peritoneal fluid), EA (attached, early lesion)

varied parameters: rho0 (retrograde shed proportion), beta1 (macrophage detection rate), omega (immune clearance rate).

target result: reduced clearance omega, not higher retrograde flux, drives onset. system shows hysteresis/bistability.

## constraints

- solo, one thinkpad (nixos) for dev. heavy runs go to the slurm cluster `vel` (see compute)
- about 10 to 12 weeks part time
- no invented parameters. anything not in the paper or supplement is a TODO, not a guess
- everything reproducible from `nix build` / `nix flake check` on a clean checkout

## environment (nix)

flake-parts based. python deps locked by uv (`uv.lock`), consumed by nix via uv2nix, so `uv add` stays the day-to-day workflow and nix stays the source of truth for builds and CI.

```
nix develop            # or direnv: `use flake` in .envrc
nix flake check        # ruff, pyright, pytest, treefmt, all as checks
nix run . -- ...       # the `endo` cli
nix build              # the package; `nix build .#release` for wheel + sdist + docs
nix fmt                # treefmt: ruff, nixfmt, taplo, mdformat
```

flake outputs:

| output              | what                                                                  |
| ------------------- | --------------------------------------------------------------------- |
| `packages.default`  | the `ode` package, built via uv2nix                                   |
| `apps.default`      | `endo` cli entry point                                                |
| `devShells.default` | python, uv, ruff, pyright, just, graphviz, git-hooks installed        |
| `checks.*`          | pytest (fast tier), ruff, pyright, treefmt, parameter-provenance lint |
| `formatter`         | treefmt-nix wrapper                                                   |

pieces to use: flake-parts, uv2nix + pyproject-nix + pyproject-build-systems, treefmt-nix, git-hooks.nix, nix-direnv. use `inputs.nixpkgs.follows` to avoid duplicate nixpkgs.

risk: libroadrunner / tellurium ship manylinux wheels, which need patching on nixos (autoPatchelf via a uv2nix override, or nix-ld in the devshell). this is the most likely friction in the whole env. isolate it behind an optional dependency group `sbml` so the core model never depends on it.

## compute (slurm, `ssh vel`)

access: `ssh vel`, jobs go through slurm.

| resource | spec                                   |
| -------- | -------------------------------------- |
| cpu      | 2x intel xeon platinum 8580 (60c/120t) |
| ram      | 2 tib                                  |
| storage  | 32 tb, shared                          |
| gpu      | 4x nvidia l40s (48gb vram each)        |
| network  | 10 gbps                                |

what actually needs it: the ode core is tiny and runs fine on the laptop. the cluster matters for sobol sweeps (tens of thousands of solves, embarrassingly parallel), mcmc chains, and later the scvi/scanpy side track and spatial agent-based runs.

design:

- the runner is slurm-aware but not slurm-dependent. `endo sweep --backend local|slurm`. local uses `concurrent.futures`, slurm submits a job array via `sbatch` over ssh
- one task = one chunk of the sample matrix, keyed by config hash plus chunk index. chunks write to the same content-addressed cache, so a requeued or failed array task is just a rerun, and `endo collect` merges chunks
- cpu jobs: ode sweeps are single-threaded per solve, so pack many solves per node with an array of cpu-only tasks. pin `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` to avoid oversubscription on 120 threads
- gpu jobs: only the single-cell side track (scvi-tools). request one l40s, not four
- sbatch scripts are generated from the config (`endo sweep --emit-sbatch`), not hand-written, so resources live in the toml next to the experiment
- results sync back with `rsync` from the shared storage. manifests carry git rev, flake.lock hash and solver tolerances so a cluster run is auditable against a laptop run

nix on the cluster (resolved 2026-12-22: `vel` has no nix or apptainer, so the uv venv path is used; the sbatch script records the launcher in the manifest via `ODE_ENV_PATH`): if nix is installed on `vel`, run the same flake with `nix run` inside the job. if not, fall back to building a locked venv from `uv.lock` (`uv sync --frozen`) on shared storage, or an apptainer image built from the flake (`dockerTools` or `nix2container`, then converted). either way the lockfile is the source of truth and the manifest records which path was used.

slurm specifics, checked on 2026-12-22 (login node `max-velocity`, read-only queries):

- one compute node, `max-compute-11`: slurm reports 216 cpus, ~1.6 tb allocatable memory, `gpu:l40s:4`
- partitions: `short` (4h), `normal` (default, 1 day, default time 2h), `long` (7 days)
- account `general`, qos `normal` and `short` only, so `long` is probably not usable without asking
- per-user qos limits: normal 40 submitted jobs (no running cap), short 10 submitted / 2 running, long 3 / 1. array tasks count as jobs, so sweeps use ~24 tasks x 8 cpus on `normal`
- gpu limits per qos: normal 4, short 2, long 1. gres syntax `--gres=gpu:l40s:1`
- `DefMemPerCPU = 6144` mb, `SelectTypeParameters = CR_CORE_MEMORY`, `MaxArraySize = 1001`
- no nix, no apptainer/singularity, no environment modules. `uv` is in `~/.local/bin`, system python 3.12.3
- home is nfs (`/home/<user>`, 1 tb), mounted `noexec` on the login node but exec on the compute node. so uv and venvs only run inside jobs: `endo repro sweep --backend slurm` builds `.venv` with `uv sync --frozen` via `srun`
- the compute node has outbound network (pypi reachable, checked 2026-12-22). it has an empty root-owned `/scratch` and a 1.9 tb local `/tmp`

## python idioms

- `src/` layout, `pyproject.toml` only (hatchling backend), no setup.py or requirements.txt
- python 3.12, fully typed, `pyright --strict` on `src/`
- ruff for lint and format (rule sets: E, F, I, B, UP, SIM, NPY, PT, RUF)
- frozen dataclasses (or pydantic v2 where validation matters) for params and configs. no dict-of-floats passing around
- `tomllib` for parameters and experiment configs, not yaml. `taplo` formats them
- `typer` for the cli, `rich` for output only at the edges
- numpy arrays and `scipy.integrate.solve_ivp` in the core. no classes where a pure function works
- `pathlib` everywhere, no string paths
- logging via stdlib `logging`, no print in library code
- `hypothesis` for property tests, `pytest` markers `slow` and `regression` split by tier
- semantic versioning, `CITATION.cff` and `.zenodo.json` in repo root
- gpg-signed commits, repo at github.com/adithayyil/endo (zenodo release hook from github). MIT license

## repo layout

```
endo/
  flake.nix
  flake.lock
  pyproject.toml
  uv.lock
  justfile                  # thin aliases over nix/uv commands
  .envrc                    # use flake
  .gitignore
  ARCH.md
  README.md
  CITATION.cff
  .zenodo.json
  data/
    upstream                # symlink (devshell) to the hash-pinned zenodo archive: matlab + AUTO code, no outputs
    reference/              # matlab outputs we generate from upstream code, checksum-pinned
    params/
      base.toml             # parameters + provenance
  src/ode/
    __init__.py
    py.typed
    cli.py                  # typer app: run, sweep, sens, ident, export
    spec.py                 # model definition (single source of truth)
    params.py               # load/validate parameters + provenance
    rhs.py                  # ODE right-hand side, generated from spec
    solve.py                # solve_ivp wrapper, stiff solver, events
    bifurcation.py          # continuation / hysteresis sweeps
    sensitivity.py          # SALib wrappers (Sobol, Morris)
    identifiability.py      # profile likelihood, MCMC fit
    sbml.py                 # optional: SBML export (extra: sbml)
    runner.py               # config-driven experiment runner, content-addressed cache
    backends/
      local.py              # concurrent.futures
      slurm.py              # sbatch job arrays over `ssh vel`, chunked, resumable
    extensions/
      hormone.py            # option a
      adaptive.py           # option b
      spatial/              # option c: PhysiCell / CompuCell3D configs
  configs/                  # one toml per experiment
  tests/
    unit/
    regression/             # compares against data/reference
    property/
  results/                  # cache + manifests, gitignored except manifests
  docs/
  paper/
  nix/                      # flake parts split out: devshell.nix, checks.nix, packages.nix
```

## core design decisions

1. **one model spec.** equations and states live in `spec.py` only. `rhs.py` (scipy) and `sbml.py` (export) are both generated from it, so they cannot drift.
2. **parameter provenance in the data file.** every entry in `base.toml` carries:
   - `value`, `lo`, `hi` (plausible sweep bounds)
   - `source` (paper table / figshare / other)
   - `borrowed` (true if taken from cancer or viral literature)
   - `todo` (true if value not yet pulled from the source)
   ```toml
   [omega]
   value = 0.0        # TODO: replace from supplement table
   lo = 0.0
   hi = 0.0
   source = "figshare c.7881997, table S?"
   borrowed = false
   todo = true
   ```
   loading raises on any `todo = true` param used in a run. a flake check lints the file so a todo can never silently ship in a release.
3. **config-driven runs.** each experiment is a toml in `configs/`: seed, param ranges, sample count, solver tolerances. results are cached under `results/<blake3 of config + model fingerprint + params file>/` so reruns are free and resumable. the git rev is left out of the key on purpose (commits that don't change the numbers keep the cache) but recorded in every manifest, along with the flake.lock hash and a dirty flag. `[slurm]`/`[local]` sections are excluded too, so local and cluster runs share a key.
4. **deterministic.** fixed seeds via `numpy.random.Generator`, locked env from the flake, solver tolerances recorded in every manifest.
5. **extensions plug in, not fork.** each extension is a module that adds states and terms through a defined hook on the spec. base model stays untouched and testable on its own.
6. **reference data hash-pinned.** the zenodo archive (record 15353771, v1.0) is fetched by a nix fixed-output derivation (`packages.upstream-code`, `fetchzip` with sha256) and linked at `data/upstream`. it contains code only, no outputs, so matlab reference trajectories have to be generated from it (matlab, or GNU Octave from nixpkgs if `ode15s` behaves the same) and pinned under `data/reference` with checksums. never edited by hand.

## stack

- core: numpy, scipy (`solve_ivp`, BDF or Radau)
- analysis: SALib, PyMC or emcee, optional profile likelihood via scipy.optimize
- bifurcations: PyDSTool or hand-rolled pseudo-arclength continuation. AUTO-07p only if python route fails (it is fortran, packaged separately in nix)
- sbml (optional extra): tellurium / libroadrunner
- spatial (option c only): PhysiCell (C++, BSD) or CompuCell3D, as separate nix packages, not python deps
- dev: pytest, hypothesis, ruff, pyright, typer, just
- env: nix flakes, flake-parts, uv2nix, treefmt-nix, git-hooks.nix, nix-direnv

## steps

### phase 0: scaffold (days 1 to 3)

1. `nix flake init -t github:pyproject-nix/uv2nix#hello-world` (or the template of your choice), rename, `git init`, signed first commit
2. `uv init --lib --package`, fix `pyproject.toml`: name, python 3.12, hatchling, ruff and pyright config, optional group `sbml`
3. wire flake outputs: devshell, package, app, checks, formatter. add `.envrc`, `direnv allow`
4. add treefmt-nix and git-hooks.nix. confirm `nix flake check` passes on an empty package
5. write a fixed-output derivation for the zenodo archive (done: `packages.upstream-code`, linked at `data/upstream`)
6. done when: clean clone, `nix flake check` and `nix run . -- --help` both pass

### phase 1: reproduce (weeks 1 to 2)

1. read the paper's methods and supplement end to end. write the 8 equations by hand in `spec.py`
2. fill `base.toml` from the supplement. mark anything missing `todo = true`
3. implement `params.py`, `rhs.py`, `solve.py`. use a stiff solver
4. reproduce: disease state vs retrograde flux rho0, disease state vs clearance omega, hysteresis loop
5. done when: all three figures match the paper qualitatively and the matlab reference numerically within documented tolerance

### phase 2: verify and harden (weeks 3 to 4)

1. regression tests against matlab reference output (set rtol, e.g. 1e-4, and document why)
2. property tests: states stay non-negative, cell-count conservation where the model implies it
3. cross-solve one run in libroadrunner via the SBML export to catch spec/rhs drift (skip gracefully if `sbml` extra absent)
4. `nix flake check` runs the fast tier. slow tier via `nix run .#slow-tests` or `just slow`
5. done when: clean checkout builds, checks pass, and the repo is usable by someone else. this alone is a useful artifact (python port of a matlab-only model)

### phase 3: sensitivity and identifiability (weeks 5 to 7)

1. define output metrics (steady-state EA burden, time to onset, bistability flag)
2. global sensitivity: Morris screen first, then Sobol on the survivors, over `lo`/`hi` bounds from the provenance file
3. identifiability: profile likelihood per parameter against whatever data the paper fit to. if no fit data exists, say so plainly and do a synthetic-data recovery study instead
4. Bayesian fit with priors from provenance (wide priors for `borrowed` params). compare posterior to prior to see what the data actually constrains
5. test robustness of the headline claim: does reduced clearance still dominate when borrowed params vary across their ranges?
6. heavy sampling runs go to `vel` as slurm job arrays (`endo sweep --backend slurm`), same config, same result hashes as local
7. done when: a table of parameters labeled identifiable / weakly / non-identifiable, plus a clear answer on how robust the omega conclusion is

### phase 4: extension (weeks 8 to 10)

pick one after phase 3 results. decision rule: choose the extension that touches the parameters phase 3 flagged as most influential.

- **a. estrogen driver:** couple GynCycle or Arbeláez-Gómez hormone output into proliferation/clearance terms. check cycle-period behavior, rerun sensitivity
- **b. adaptive immunity / ferroptosis:** add T cell or iron terms. each new parameter gets a provenance entry, and most will be `borrowed`
- **c. spatial:** port onset hypotheses to PhysiCell or CompuCell3D, packaged as a nix derivation. exploratory only, since human lesion parameters are sparse
- for any choice: rerun bifurcation and sensitivity on the extended model, and confirm the base model is recovered exactly when the extension is switched off (this is a regression test)

### phase 5: write-up and release (weeks 11 to 12)

1. preprint-style report in `paper/`: reproduction, identifiability findings, extension, limitations
2. label every prediction as a hypothesis
3. tag a signed release, `nix build` the sdist and wheel, fill `CITATION.cff`, archive on zenodo for a doi
4. post to bioRxiv

## validation plan

| check                | method                                        | pass criterion                         |
| -------------------- | --------------------------------------------- | -------------------------------------- |
| port matches matlab  | compare trajectories to hash-pinned reference | within documented rtol                 |
| spec matches rhs     | cross-solve in roadrunner via SBML            | agree within solver tol                |
| model sanity         | property tests                                | non-negative, conserved where expected |
| repro                | `nix flake check` on clean clone              | passes, identical manifests            |
| extension off = base | switch extension off                          | recovers base output exactly           |
| no stray todos       | flake check lints `base.toml`                 | zero `todo = true` in a release        |

## risks

| risk                                      | early signal                           | response                                                                           |
| ----------------------------------------- | -------------------------------------- | ---------------------------------------------------------------------------------- |
| libroadrunner wheel will not run on nixos | import error, missing libstdc++        | uv2nix override with autoPatchelf, or nix-ld in devshell. keep behind `sbml` extra |
| uv2nix friction with scientific wheels    | build fails on numpy/scipy             | fall back to nixpkgs `python3Packages` for the core, uv only for the rest          |
| supplement missing parameters             | `todo` params block a run              | email authors, or report as unreproducible and say so                              |
| stiffness / solver mismatch vs matlab     | trajectories diverge near bifurcation  | tighten tolerances, try Radau, compare to ode15s settings                          |
| bifurcation behavior differs              | hysteresis loop shifts or vanishes     | check python continuation vs AUTO-07p before blaming the model                     |
| most params non-identifiable              | posteriors equal priors                | that is a result, report it, do not hide it                                        |
| fit data not public                       | no dataset to fit                      | synthetic-data recovery study instead                                              |
| extension adds unconstrained params       | sensitivity dominated by new params    | prune extension, keep it minimal                                                   |
| overclaiming                              | any sentence implying clinical meaning | rewrite as hypothesis                                                              |

## open questions

1. what data did the authors fit to, if any, and is it public? (answered: none. only the shedding curve is fitted, to menstrual volume data; the paper defers parameter estimation to future work. phase 3 identifiability is therefore a synthetic-data recovery study, `endo ident profile`)
2. does the figshare supplement contain every parameter, including initial conditions? (answered: yes, Tables S1 and S2, but no ranges. Table S1 is stale for muK and thetaK versus its own section S2.3 and the code; CKA is unresolved and does not change any result)
3. which output metric defines "disease onset" exactly, and what threshold?
4. are bifurcation diagrams reproducible without AUTO-07p?
5. which extension do I actually care about: hormones, immunity, or space?
6. uv2nix for everything, or nixpkgs python for the core and uv only for extras? (scaffold: uv2nix for everything works for numpy/scipy/SALib/emcee wheels; libroadrunner not tried yet)
7. is nix available on `vel`? if not, venv from `uv.lock` or an apptainer image? (answered: no nix and no apptainer, so `uv sync --frozen` into `.venv` on nfs home)
8. slurm partitions, gres names, time/memory limits, and compute-node network access on `vel`? (answered, see compute)
9. can GNU Octave run the upstream matlab code to produce reference outputs, or is a matlab licence needed?

## data-driven side track (optional, parallel)

once phase 2 is done, start option B in a separate flake: reanalyze GSE179640 and GSE213216 with scanpy and scVI against the HECA reference (CC-BY-NC-ND, no redistribution of derivatives). donor-aware integration is mandatory. scvi-tools wants cuda for speed, so run it on `vel` with one l40s (48gb is plenty for these atlases). out of scope for this file.

## unverified

the flake template names, uv2nix override details, and the exact libroadrunner packaging path are from memory and not tested here. check them against current uv2nix docs before relying on them.
