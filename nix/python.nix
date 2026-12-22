# uv2nix wiring. Exposes `py` as a perSystem module argument for the other parts.
{ inputs, ... }:
{
  perSystem =
    { pkgs, lib, ... }:
    let
      inherit (inputs) pyproject-nix uv2nix pyproject-build-systems;

      workspace = uv2nix.lib.workspace.loadWorkspace { workspaceRoot = ../.; };

      overlay = workspace.mkPyprojectOverlay { sourcePreference = "wheel"; };

      # Manylinux wheels that need patching on nixos go here (see ARCH.md risks).
      # The `sbml` extra (libroadrunner) is deliberately not in any nix venv yet.
      wheelFixups = _final: _prev: { };

      python = pkgs.python312;

      pythonSet = (pkgs.callPackage pyproject-nix.build.packages { inherit python; }).overrideScope (
        lib.composeManyExtensions [
          pyproject-build-systems.overlays.wheel
          overlay
          wheelFixups
        ]
      );

      # Editable install for the devshell. hatchling needs `editables` for that,
      # and the source is narrowed so unrelated edits don't trigger rebuilds.
      editablePythonSet = pythonSet.overrideScope (
        lib.composeManyExtensions [
          (workspace.mkEditablePyprojectOverlay { root = "$REPO_ROOT"; })
          (final: prev: {
            ode = prev.ode.overrideAttrs (old: {
              src = lib.fileset.toSource {
                root = old.src;
                fileset = lib.fileset.unions [
                  (old.src + "/pyproject.toml")
                  (old.src + "/README.md")
                  (old.src + "/src/ode/__init__.py")
                ];
              };
              nativeBuildInputs = old.nativeBuildInputs ++ final.resolveBuildSystem { editables = [ ]; };
            });
          })
        ]
      );

      # `analysis` and `plot` are on in dev/test; `sbml` stays off until libroadrunner is patched.
      deps = {
        runtime = workspace.deps.default;
        dev = {
          ode = [
            "dev"
            "analysis"
            "plot"
          ];
        };
      };

      pyproject = lib.importTOML ../pyproject.toml;
      version = pyproject.project.version;

      # Upstream MATLAB + AUTO-07p code (zenodo 10.5281/zenodo.15353770, record 15353771, v1.0).
      # Code only: the archive contains no stored outputs.
      upstreamCode = pkgs.fetchzip {
        name = "math_modelling_immune_endo-v1.0";
        url = "https://zenodo.org/records/15353771/files/clairemiller/math_modelling_immune_endo-v1.0.zip";
        hash = "sha256-5kOvIt7jL3UHDn8vixY45z14p9wmY8k1MA2YHSXaXUs=";
      };
    in
    {
      _module.args.py = {
        inherit
          workspace
          pythonSet
          editablePythonSet
          deps
          version
          upstreamCode
          ;
        isRelease = !(lib.hasInfix "dev" version);
        runtimeEnv = pythonSet.mkVirtualEnv "ode-env" deps.runtime;
        testEnv = pythonSet.mkVirtualEnv "ode-test-env" deps.dev;
      };
    };
}
