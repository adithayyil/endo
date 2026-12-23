% Generate MATLAB-model reference trajectories with GNU Octave's ode15s.
% Usage: octave --no-gui --quiet make_reference.m <upstream_dir> <out_dir>
% Mirrors solve_system() in upstream matlab_code/script_example_systems.m
% (same initial state, time grid, solver and tolerances), calling the upstream
% fn_immune_ode_system.m unchanged. Writes plain CSV (no tables in Octave).
args = argv();
upstream = args{1};
out = args{2};
addpath(fullfile(upstream, 'matlab_code'));
if ~exist(out, 'dir'); mkdir(out); end

cases = {'no_attachment', 1e-4, 1e-5; ...
         'transient_attachment', 1e-5, 1e-6; ...
         'sustained_attachment', 10^-5.7, 1e-6};
y0 = [9e5; 1e2; 4.5e4; 5e5; 2e4; 0; 0; 0];
dt = 0.5; tEndConst = 5e3; tEndCyclic = 3*13*28;
opts = odeset('RelTol', 1e-6, 'AbsTol', 1e-6);
for i = 1:rows(cases)
  p = struct('rho0', 0.1, 'omega', cases{i, 2}, 'beta1', cases{i, 3});
  [tc, y1] = ode15s(@(t, y) fn_immune_ode_system(t, y, p, true), ...
                    0:dt:tEndConst, y0', opts);
  y0c = median(y1);
  [ty, y2] = ode15s(@(t, y) fn_immune_ode_system(t, y, p, false), ...
                    0:dt:tEndCyclic, y0c, opts);
  name = cases{i, 1};
  dlmwrite(fullfile(out, [name '_const_median.csv']), y0c, 'precision', '%.10e');
  dlmwrite(fullfile(out, [name '_cyclic.csv']), [ty(:), y2], 'precision', '%.10e');
  printf('%s: %d cyclic rows\n', name, rows(y2));
end
