{
  perSystem = {
    treefmt = {
      projectRootFile = "flake.nix";
      programs = {
        ruff-format.enable = true;
        ruff-check.enable = true;
        nixfmt.enable = true;
        taplo.enable = true;
        mdformat = {
          enable = true;
          plugins = ps: [
            ps.mdformat-gfm
          ];
          settings.number = true; # keep 1. 2. 3., not 1. 1. 1.
        };
      };
      settings.global.excludes = [
        "uv.lock"
        "data/upstream"
        "data/reference/**"
        "results/**"
        ".envrc"
      ];
    };
  };
}
