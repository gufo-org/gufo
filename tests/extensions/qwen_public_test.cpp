#include <gufo/ext/families/qwen/models/qwen/executor.hpp>

// Links the exports the way a dependent extension does, without a device.
int main() {
#ifdef ENGINE_ENABLE_HIP
  gufo::core::ModelConfig config;
  const auto usage = gufo::hip::QwenGpuExecutor::EstimateMemoryUsage(
      config, /*max_context=*/1024);
  return usage.temporary_scratch_bytes == 0;
#endif
}
