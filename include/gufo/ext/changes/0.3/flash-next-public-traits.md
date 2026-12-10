# Flash-Next traits and operator table header

Additive: the experimental header
`<gufo/ext/families/qwen/models/flash_next/traits.hpp>` forwards
`gufo::models::qwen38_flash_next::Traits()` and
`gufo::models::qwen38_flash_next::rocm::Ops()`, the `ModelTraits` and
operator table `qwen4exp::ModelOptions::traits` and `::ops` require. An
extension that loads `qwen4exp::Model` directly (a test, a tool) sets both
from this header instead of including private sources.

Migration: none required.
