# One default draft model per model

A model in extension metadata marks at most one draft model for installation by
default. Its `models[].components` may hold several components that fill
`--dflash-model`, `--mtp-model` or `--dspark-model`, but only one of them can be
`required` or `default`; the others are `optional`.

- An extension with a model that marks more than one offers no models until it
  is fixed; `gufo model list` and `install` name the model and the components.
- Serving a model by its ID runs its installed `default` draft model unless
  the command line chooses another.

Additive in practice: no released extension of the registry marks more than one.

Migration: keep `default` on the draft model that should run by default and
set `"install": "optional"` on the others. No C++ declarations change.
