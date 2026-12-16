# Constraint runtime error

`<gufo/ext/sampling.hpp>` now also provides
`sampling::ConstraintRuntimeError` (`src/runtime/constraint/constraint_error.hpp`),
the error a sampler throws when a request's constraint cannot go on while it
decodes. An extension can catch it to tell such a failure from others, and
throw it to fail one request the same way the sampler does, for example on a
TP=2 rank that adopts the other rank's verification.

Existing extensions keep compiling and behave as before. They must be rebuilt
against the new header.
