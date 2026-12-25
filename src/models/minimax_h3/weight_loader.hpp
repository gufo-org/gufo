#ifndef GUFO_MODELS_MINIMAX_H3_WEIGHT_LOADER_HPP_
#define GUFO_MODELS_MINIMAX_H3_WEIGHT_LOADER_HPP_

#include <cstdint>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <memory>
#include <string>

#include "src/models/minimax_h3/runtime.hpp"

namespace gufo::minimax_h3 {

// Reads model tensors from the checkpoint shards into device memory through
// the shared pipeline of parallel unbuffered readers.
class WeightLoader {
public:
  [[nodiscard]] static std::unique_ptr<WeightLoader> Create(
      const ModelInventory& inventory, std::string* error);

  // Queues one tensor. `device` holds payload_bytes and stays allocated until
  // Finish returns or the loader is destroyed.
  [[nodiscard]] bool Load(const TensorDescriptor& descriptor, void* device,
                          const CancellationToken* cancellation,
                          std::string* error);
  // Queues `bytes` at `offset` of every `row_bytes` row of one tensor; `device`
  // holds them packed.
  [[nodiscard]] bool LoadColumns(const TensorDescriptor& descriptor,
                                 std::size_t row_bytes, std::size_t offset,
                                 std::size_t bytes, void* device,
                                 const CancellationToken* cancellation,
                                 std::string* error);
  // Waits for every queued tensor, including after a failure.
  [[nodiscard]] bool Finish(std::string* error);
  // The end of the tensors queued so far, for Wait.
  [[nodiscard]] std::uint64_t Position() const;
  // Waits for the tensors queued before `position`.
  [[nodiscard]] bool Wait(std::uint64_t position, std::string* error);

  // Declared after the buffers it protects, so that an early return waits for
  // the tensors queued into them before they are freed.
  class Drain {
  public:
    explicit Drain(WeightLoader& loader) : loader_(loader) {}
    ~Drain() { (void)loader_.Finish(nullptr); }
    Drain(const Drain&) = delete;
    Drain& operator=(const Drain&) = delete;

  private:
    WeightLoader& loader_;
  };

private:
  WeightLoader() = default;

  // Runs `copy(shard, error)` for the shard of one tensor.
  template<typename Copy>
  bool Queue(const TensorDescriptor& descriptor,
             const CancellationToken* cancellation, const Copy& copy,
             std::string* error);

  const ModelInventory* inventory_{nullptr};
  std::unique_ptr<hip::WeightUpload> upload_;
};

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_WEIGHT_LOADER_HPP_
