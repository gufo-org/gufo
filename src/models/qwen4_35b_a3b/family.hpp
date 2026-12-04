#ifndef GUFO_MODELS_QWEN4_35B_A3B_FAMILY_HPP_
#define GUFO_MODELS_QWEN4_35B_A3B_FAMILY_HPP_

// The qwen4exp family layer this model is built on
// (src/families/qwen/qwen4exp_model/). The model's code names the family's
// Config, weights, n-gram table, RoPE scaling and ModelTraits unqualified in
// its own namespace; the per-model engine moves into the family next, after
// which this import goes away.

#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"

namespace gufo::models::qwen4_35b_a3b {
using namespace ::gufo::models::
    qwen4exp;  // NOLINT(google-build-using-namespace)
}  // namespace gufo::models::qwen4_35b_a3b

#endif  // GUFO_MODELS_QWEN4_35B_A3B_FAMILY_HPP_
