// Host-only (no GPU) probing of a model directory.
#pragma once

#include <string>
#include <string_view>

namespace gufo::models::qwen3_reranker {

// True when `model_root` is an official Qwen3-Reranker checkpoint this model
// runs: config.json names Qwen3ForCausalLM, the reranker chat template
// (chat_template.jinja) or README is present, model.safetensors and
// tokenizer.json exist, and the shape is supported. A plain Qwen3 language
// model is not claimed.
bool ProbeQwen3Reranker(std::string_view model_root);

// Checks the artifacts the runner needs; fills *error with the first missing or
// unsupported item.
bool ResolveQwen3Reranker(std::string_view model_root, std::string* error);

}  // namespace gufo::models::qwen3_reranker
