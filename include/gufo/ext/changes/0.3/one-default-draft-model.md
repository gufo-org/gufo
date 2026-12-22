# One default draft model per model

A model in extension metadata marks at most one draft model for installation by
default. Its `models[].components` may hold several components that fill
`--dflash-model`, `--mtp-model` or `--dspark-model`, but only one of them can be
`required` or `default`; the others are `optional`.

- `gufo model` and `gufo serve` reject a model that marks more than one, naming
  the components.
- Serving a model by its ID runs its installed `default` draft model unless
  the command line chooses another.

Migration: keep `default` on the draft model that should run by default and
set `"install": "optional"` on the others. No C++ declarations change.
