// Host-only (no GPU) probing of a model directory.
#pragma once

#include <map>
#include <string>
#include <string_view>

namespace gufo::models::qwen3_embedding {

// True when `model_root` is the official Qwen3-Embedding-0.6B checkpoint this
// model runs: config.json names Qwen3ForCausalLM with the 0.6B shape,
// tokenizer.json exists, weights exist as model.safetensors (BF16 default)
// or one .gguf file (official Q8_0/F16 opt-in), and the directory carries
// structural embedding evidence (1_Pooling/config.json,
// config_sentence_transformers.json, modules.json pooling entry, README
// marker, or a Qwen embedding architecture). The directory name is never
// evidence. A plain Qwen3 language model and the matching Qwen3-Reranker
// checkpoint are not claimed.
bool ProbeQwen3Embedding(std::string_view model_root);

// Checks the artifacts the runner needs and resolves the prompt map from
// config_sentence_transformers.json; fills *error with the first missing or
// unsupported item.
bool ResolveQwen3Embedding(std::string_view model_root,
                           std::map<std::string, std::string>* prompts,
                           std::string* error);

}  // namespace gufo::models::qwen3_embedding
