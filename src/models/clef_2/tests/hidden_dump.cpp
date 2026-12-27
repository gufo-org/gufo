// Writes the backbone's final hidden states for given tokens, to compare them
// with the official implementation's row by row:
//
//   clef_2_hidden_dump MODEL.gguf TOKENS.json OUT.f32 [TOKENS OUT]...
//
// TOKENS.json is an object with `input_ids`. OUT.f32 receives 2048 floats per
// token. All prompts run in one session, one after another.
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <fstream>
#include <gufo/ext/families/qwen/models/flash_next/model.hpp>
#include <gufo/ext/families/qwen/models/flash_next/stages.hpp>
#include <gufo/ext/families/qwen/models/flash_next/weight_source.hpp>
#include <gufo/ext/families/qwen/models/qwen4_35b_a3b/traits.hpp>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  using namespace gufo::models;
  if (argc < 4 || argc % 2 != 0) {
    std::cerr << "usage: clef_2_hidden_dump MODEL.gguf TOKENS.json OUT.f32 "
                 "[TOKENS.json OUT.f32]...\n";
    return 2;
  }
  std::vector<std::vector<std::int32_t>> prompts;
  std::size_t longest = 0;
  for (int i = 2; i < argc; i += 2) {
    std::ifstream input(argv[i]);
    const auto document = gufo::json::parse(
        std::string(std::istreambuf_iterator<char>(input), {}));
    auto& tokens = prompts.emplace_back();
    for (const auto& id : document.find("input_ids")->items())
      tokens.push_back(static_cast<std::int32_t>(id.as_size()));
    longest = std::max(longest, tokens.size());
  }
  std::string error;
  const auto context = static_cast<std::uint32_t>(longest + 1);
  const auto model = qwen4exp::Model::Load(
      argv[1],
      qwen4exp::ModelOptions{.max_context = context,
                             .traits = &qwen4_35b_a3b::Traits(),
                             .ops = &qwen4_35b_a3b::rocm::Ops()},
      nullptr,
      gufo::ext::qwen::qwen4exp::CreateGgufWeightSource("Clef-2", "clef2"),
      &error);
  const auto session =
      model ? model->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                   context, &error)
            : nullptr;
  bool done = session != nullptr;
  for (std::size_t i = 0; done && i < prompts.size(); ++i) {
    std::ofstream output(argv[2 * i + 3], std::ios::binary);
    done = session->Encode(
        prompts[i],
        [&](const qwen4exp::HiddenRows& rows, std::string*) {
          std::vector<float> host(std::size_t{rows.rows} * rows.width);
          auto* stream = static_cast<hipStream_t>(rows.stream);
          if (hipMemcpyAsync(host.data(), rows.data,
                             host.size() * sizeof(float), hipMemcpyDeviceToHost,
                             stream) != hipSuccess ||
              hipStreamSynchronize(stream) != hipSuccess)
            return false;
          output.write(
              reinterpret_cast<const char*>(host.data()),
              static_cast<std::streamsize>(host.size() * sizeof(float)));
          return output.good();
        },
        &error);
  }
  if (!done)
    std::cerr << "failed: " << error << '\n';
  return done ? 0 : 1;
}
