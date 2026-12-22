# `--no-download` is a core option

Core reserves `--no-download` (`include/gufo/ext/core_options.def`), with which
`gufo serve` refuses a model that is not installed instead of downloading it. A
provider can no longer declare an option of that name.

`gufo serve <kind> --model <id>` installs a model an extension declares, or one
its registered model source resolves, before the provider's probe runs. The
provider named by `models[].provider` must serve that kind; otherwise the
command fails before it downloads anything.

Existing extensions keep compiling and behave as before.
