# `nix flake check`: fast pytest tier, ruff, pyright, parameter-provenance lint.
# treefmt adds `checks.treefmt` itself (see formatter.nix).
{
  perSystem =
    {
      pkgs,
      lib,
      py,
      ...
    }:
    let
      src = lib.fileset.toSource {
        root = ../.;
        fileset = lib.fileset.unions [
          ../pyproject.toml
          ../src
          ../tests
          ../data/params
          ../configs
        ];
      };
      run =
        name: script:
        pkgs.runCommand "check-${name}" { } ''
          cp -r ${src} src-root && chmod -R u+w src-root && cd src-root
          export HOME=$TMPDIR OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
          ${script}
          touch $out
        '';
    in
    {
      checks = {
        pytest = run "pytest" ''
          export PATH=${pkgs.git}/bin:$PATH  # provenance tests build a throwaway repo
          ${py.testEnv}/bin/pytest -m "not slow and not regression" -p no:cacheprovider
        '';
        ruff = run "ruff" ''
          ${pkgs.ruff}/bin/ruff check --no-cache .
        '';
        pyright = run "pyright" ''
          ${pkgs.pyright}/bin/pyright --pythonpath ${py.testEnv}/bin/python
        '';
        # todos are allowed on .dev versions and rejected on releases
        params = run "params" ''
          ${py.runtimeEnv}/bin/endo params lint data/params/base.toml ${lib.optionalString py.isRelease "--release"}
        '';
      };

      pre-commit = {
        check.enable = false; # treefmt is already a check
        settings.hooks.treefmt.enable = true;
      };
    };
}
