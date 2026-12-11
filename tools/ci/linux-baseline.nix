# Build baseline source with the candidate's package definition and toolchain.
{ source, revision }:
let
  candidate = builtins.getFlake "git+file://${toString ../..}";
  package = candidate.packages.${builtins.currentSystem}.default;
in
assert builtins.match "[0-9a-f]{40}" revision != null;
package.override {
  # Both arms carry the same GPU targets. A baseline that predates
  # multi-target builds accepts only gfx1151, the part Devlab times on.
  gpuTargets =
    if builtins.length (builtins.split "gufo_hip_architectures_ok"
        (builtins.readFile (source + "/CMakeLists.txt"))) > 1
    then package.gpuTargets
    else [ "gfx1151" ];
  sourceRoot = builtins.toPath source;
  revision = builtins.substring 0 7 revision;
}
