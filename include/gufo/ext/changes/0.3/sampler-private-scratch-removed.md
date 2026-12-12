# Sampler private scratch removed

Sampling (`sampling.hpp`): the internal `LogitRowScratch` struct is removed,
as are `SamplerState`'s private `candidate_scratch_` and `row_scratch_`
members and its private `AdjustedLogit`, `PrepareSelected`, `FilterSelected`
and `SelectedDistribution` member functions. `SamplerState`'s copy
constructor and copy assignment are now defaulted; they copy the same
members. Source compatible; extensions that embed `SamplerState` rebuild.
