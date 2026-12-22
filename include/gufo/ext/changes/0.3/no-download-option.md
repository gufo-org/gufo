# `--no-download` is a core option

Core reserves `--no-download` (`include/gufo/ext/core_options.def`), with which
`gufo serve` refuses a model that is not installed instead of downloading it. A
provider can no longer declare an option of that name.

`gufo serve <kind> --model <id>` installs a model an extension declares, or one
its registered model source resolves, before the provider's probe runs. The
provider named by `models[].provider`, or another of the extension that lists
the ID in `model_ids`, must serve that kind, and a `--speculative` mode must be
in the provider's `speculative` list when it has one; otherwise the command
fails before it downloads anything.

A model with `"automatic_download": false` in `models[]` is never downloaded by
`gufo serve`, which fails as with `--no-download`; `gufo model install` still
installs it. The field is optional and defaults to `true`.

For an installed model given by its ID, every command also passes the model's
other installed components to the options they fill, where it has them. An option the extension declares in `options` is passed only to the
commands it lists there; `chat` follows `prompt`.

Additive: existing extensions keep compiling, and a model given by its path
behaves as before. An extension whose drafter works only in `gufo serve`
declares the option with `"commands": ["serve"]`.
