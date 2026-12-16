# Qwen4-35B-A3B traits and operator table

Additive. The experimental header
`<gufo/ext/families/qwen/models/qwen4_35b_a3b/traits.hpp>` exposes
`gufo::models::qwen4_35b_a3b::Traits()` and
`gufo::models::qwen4_35b_a3b::rocm::Ops()`. Extensions that depend on
`qwen4_35b_a3b` can set both fields of `qwen4exp::ModelOptions` using the
host's declarations. The existing model targets supply the definitions.

Migration: none required.
