{
  perSystem =
    {
      config,
      pkgs,
      py,
      ...
    }:
    let
      venv = py.editablePythonSet.mkVirtualEnv "ode-dev-env" py.deps.dev;
    in
    {
      devShells.default = pkgs.mkShell {
        packages = [
          venv
          pkgs.uv
          pkgs.ruff
          pkgs.pyright
          pkgs.just
          pkgs.graphviz
          config.treefmt.build.wrapper
        ];
        env = {
          UV_NO_SYNC = "1";
          UV_PYTHON = py.editablePythonSet.python.interpreter;
          UV_PYTHON_DOWNLOADS = "never";
          ODE_UPSTREAM_DIR = "${py.upstreamCode}";
        };
        shellHook = ''
          unset PYTHONPATH
          export REPO_ROOT=$(git rev-parse --show-toplevel)
          # read-only view of the hash-pinned upstream code (gitignored)
          ln -sfn "$ODE_UPSTREAM_DIR" "$REPO_ROOT/data/upstream"
          ${config.pre-commit.installationScript}
        '';
      };
    };
}
