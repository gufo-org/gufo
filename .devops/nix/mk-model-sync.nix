{
  lib,
  writeShellApplication,
  python3,
  util-linux,
  coreutils,
  gufo,
}:
{
  models,
  directory ? "/var/lib/gufo/models",
  clean ? false,
}:
let
  # Only models the package itself ships can be synchronized: the service never
  # installs extensions, so a registry-only model would fail on every run.
  known = map (model: model.id) (
    gufo.extensionMetadata.models
      or (throw "gufo model sync: the Gufo package exposes no extensionMetadata; build it with extensions instead of wrapping it")
  );
  # A LoRA adapter's link needs no extension; the CLI checks what it names.
  isLink = model: builtins.match "https://(huggingface|hf)\\.co/[^/]+/[^/]+/(blob|resolve|tree)/.+" model != null;
  unknown = lib.filter (model: !isLink model) (lib.subtractLists known models);
  specification = builtins.toJSON (lib.unique models);
in
assert lib.assertMsg (lib.all builtins.isString models) "gufo model sync: models must be strings";
assert lib.assertMsg (
  lib.filter (model: !(lib.hasPrefix "loom-fun/" model)) unknown == [ ]
) "gufo model sync: the Gufo package offers no models ${lib.concatStringsSep ", " unknown}; give a LoRA adapter as its https://huggingface.co/<OWNER>/<NAME>/blob/<REVISION>/<FILE> link; it offers ${lib.concatStringsSep ", " known}";
assert lib.assertMsg (lib.hasPrefix "/" directory) "gufo model sync: directory must be absolute";
assert lib.assertMsg (builtins.isBool clean) "gufo model sync: clean must be a boolean";
# Without a model to keep, clean would keep every installed one.
assert lib.assertMsg (
  !clean || models != [ ]
) "gufo model sync: clean needs at least one model to keep";
writeShellApplication {
  name = "gufo-model-sync";
  runtimeInputs = [
    python3
    util-linux
    coreutils
  ];
  text = ''
    export GUFO_MODELS_DIR=${lib.escapeShellArg directory}
    mkdir -p "$GUFO_MODELS_DIR"
    exec 9>"$GUFO_MODELS_DIR/.sync.lock"
    flock 9
    python3 ${./model-sync.py} ${lib.escapeShellArg "${gufo}/bin/gufo"} ${lib.escapeShellArg specification}${lib.optionalString clean " clean"}
  '';
}
