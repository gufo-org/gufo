# Default context of a decision provider

`DecisionProvider::default_context_tokens` (`src/ext/decision.hpp`, 8192 by
default) is the `DecisionRunnerOptions::maximum_context_tokens` that
`gufo decide` and `gufo serve decision` pass to the runner when the command
line has no `--context`. A model whose reference accepts longer prompts sets
its own value.

The change is additive. Providers that leave the field alone get 8192 as
before, and an explicit `--context` still overrides both. Rebuild providers
against the new header.
