# The release package's build under another derivation, installing nothing.
# linux-build.yml builds it on main when the compiler cache is not complete, as
# Cachix may already serve the package: the compile commands are the package's
# own, so the objects it caches are the ones pull requests look up.
let
  candidate = builtins.getFlake "git+file://${toString ../..}";
  package = candidate.packages.${builtins.currentSystem}.default;
in
package.overrideAttrs {
  pname = "gufo-cache-seed";
  installPhase = ''
    for output in $outputs; do mkdir -p "''${!output}"; done
  '';
  dontFixup = true;
  doInstallCheck = false;
}
