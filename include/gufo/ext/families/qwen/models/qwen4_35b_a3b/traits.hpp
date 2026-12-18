#pragma once

// CPU tools can validate the model configuration without the HIP headers.
#include "src/models/qwen4_35b_a3b/traits.hpp"

#ifdef ENGINE_ENABLE_HIP
#include "src/models/qwen4_35b_a3b/kernels/rocm/model_ops.hpp"
#endif
