{
  perSystem =
    { pkgs, py, ... }:
    let
      inherit (py) pythonSet;
      distOf =
        kind:
        (pythonSet.ode.override { pyprojectHook = pythonSet.pyprojectDistHook; }).overrideAttrs (_: {
          env.uvBuildType = kind;
        });
      wheel = distOf "wheel";
      sdist = distOf "sdist";

      docs = pkgs.runCommand "docs-${py.version}" { } ''
        ${py.testEnv}/bin/pdoc ode -o $out
      '';
    in
    {
      packages = {
        # installed package plus the `endo` cli
        default = py.runtimeEnv;
        inherit wheel sdist docs;
        upstream-code = py.upstreamCode;
        # wheel + sdist + api docs in one tree, for releases
        release = pkgs.symlinkJoin {
          name = "release-${py.version}";
          paths = [
            wheel
            sdist
            docs
          ];
        };
      };

      apps = {
        default = {
          type = "app";
          program = "${py.runtimeEnv}/bin/endo";
          meta.description = "endo cli";
        };
        slow-tests = {
          type = "app";
          program = toString (
            pkgs.writeShellScript "slow-tests" ''
              export ODE_UPSTREAM_DIR=${py.upstreamCode}
              exec ${py.testEnv}/bin/pytest -m "slow or regression" "$@"
            ''
          );
          meta.description = "slow and regression test tier";
        };
      };
    };
}
