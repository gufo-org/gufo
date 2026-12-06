# DeepSeek V4 Flash built-ins removed

DeepSeek V4 Flash is no longer part of Gufo, so core keeps no grammar, tool
dialect or sampling preset for it. No extension uses these declarations, so
they are removed within this series.

Removed from `JsonConstraint::ToolFormat` (`gufo/ext/sampling.hpp`, forwarding
`src/runtime/constraint/json_constraint.hpp`): `kDeepSeek`.
`JsonConstraint::Syntax` now describes only `kQwen`, and `BuiltinToolDialectId`
returns only `json` or `qwen`. A provider whose calls use DeepSeek's DSML
syntax registers a `ToolDialect` with its own `id` and `syntax`
(`JsonConstraint::ToolSyntax` with `TaggedArguments`), as the
`deepseek41flash` extension does.

Removed from `TextModelPreset` (`gufo/ext/text.hpp`, through
`src/runtime/sampling/text_sampling_defaults.hpp`): `kDeepSeekV4Flash`.
`TextPreset` no longer maps the `deepseek4` architecture. Providers supply
`TextSamplingDefaults` instead.
