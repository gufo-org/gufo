# The candidate's checked package (assertions on) with the test executables
# of the given comma-separated CTest labels bundled for Devlab. With
# `--arg buildTests true`, the same build compiles every test target instead:
# the GPU test compile check, which shares the checked compiler cache.
{ labels ? "", buildTests ? false }:
let
  candidate = builtins.getFlake "git+file://${toString ../..}";
  package = candidate.packages.${builtins.currentSystem}.checked;
  selected = builtins.filter (label: label != "") (
    builtins.filter builtins.isString (builtins.split "," labels));
in
# Devlab's GPU runners are gfx1151, so the checked build carries only that
# target's code; the release package carries both RDNA 3.5 parts.
package.override {
  ctestLabels = selected;
  inherit buildTests;
  gpuTargets = [ "gfx1151" ];
}
