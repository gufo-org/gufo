#ifndef GUFO_MODELS_MINIMAX_H3_H3_LORA_FOLD_HPP_
#define GUFO_MODELS_MINIMAX_H3_H3_LORA_FOLD_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace gufo::minimax_h3 {

class LoraSet;

// Adds LoRA updates to transformer weights on the device while they load, so
// that a denoising step costs the same with and without LoRAs.
class LoraFold {
public:
  ~LoraFold();

  LoraFold(const LoraFold&) = delete;
  LoraFold& operator=(const LoraFold&) = delete;

  // `loras` stays alive as long as the result.
  [[nodiscard]] static std::unique_ptr<LoraFold> Create(
      const LoraSet& loras, std::string* error = nullptr);

  // Changes the loaded BF16 values of `tensor` in place and waits for the
  // result. A tensor without updates keeps its bits.
  [[nodiscard]] bool Apply(std::string_view tensor, std::uint16_t* weight,
                           std::string* error = nullptr);

private:
  struct Impl;
  explicit LoraFold(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_H3_LORA_FOLD_HPP_
