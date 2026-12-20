#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_TRAITS_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_TRAITS_HPP_

#include "src/families/qwen/qwen4exp_model/model_traits.hpp"

namespace gufo::models::qwen38_flash_next {

/// Qwen3.8-Flash-Next's ModelTraits: what this model changes from the qwen4exp
/// family defaults.
[[nodiscard]] const qwen4exp::ModelTraits& Traits() noexcept;

/// The built-in DFlash2 cycle costs (qwen38_flash_next_machine_costs.cpp).
[[nodiscard]] const qwen4exp::Dflash2CostTable& Dflash2DefaultCosts() noexcept;

}  // namespace gufo::models::qwen38_flash_next

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_TRAITS_HPP_
