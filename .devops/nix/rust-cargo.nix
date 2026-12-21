# Offline Cargo setup for the Rust components. The vendored crates follow the
# lockfile of the source being built, so a baseline built from another revision
# (tools/ci/linux-baseline.nix) gets its own pinned crates, or none before the
# Rust components existed.
#
# `setup` is the shell snippet that points Cargo at the vendored crates;
# `vendor` is their store path (null without a lockfile). Panic locations name
# the source file of the crate they come from, so without the remap every
# binary keeps the whole vendor directory (about 150 MB of crate sources) alive
# in its runtime closure.
{
  lib,
  rustPlatform,
  lockFile ? ../../Cargo.lock,
}:

let
  hasLock = builtins.pathExists lockFile;
  vendor = if hasLock then rustPlatform.importCargoLock { inherit lockFile; } else null;
in
{
  inherit vendor;
  setup = lib.optionalString hasLock ''
    export CARGO_HOME="$TMPDIR/cargo-home"
    mkdir -p "$CARGO_HOME"
    cat > "$CARGO_HOME/config.toml" <<CARGO_CONFIG
    [source.crates-io]
    replace-with = "vendored-sources"
    [source.vendored-sources]
    directory = "${vendor}"
    [net]
    offline = true
    [build]
    rustflags = ["--remap-path-prefix=${vendor}=/cargo-vendor"]
    CARGO_CONFIG
  '';
}
