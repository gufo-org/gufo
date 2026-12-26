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
  # The baseline brings its own scratch limits, measured with its own compiler.
  # A candidate that updates the compiler cannot correct them, so skip the
  # check then. With an equal lock the derivation stays main's own.
  kernelResourceCheck =
    builtins.readFile (source + "/flake.lock") == builtins.readFile ../../flake.lock;
  # A path, not a string: package.nix then copies the files it names (the
  # Cargo lock) into the store, exactly as main's own package build does.
  # The baseline is then that same derivation whenever the candidate leaves
  # the package definition alone, and comes from Cachix once main pushed it.
  sourceRoot = /. + source;
  revision = builtins.substring 0 7 revision;
}
