// Text hidden-state encoding contract, as an external consumer sees it.
//
// Links only `gufo_ext_runtime` and includes only <gufo/ext/...>, like an
// image extension that uses a registered text model as its frozen encoder.
// Numerical evidence for the Qwen adapter lives in
// src/models/qwen/tests/hip/text_hidden_states_test.cpp.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <gufo/ext/text.hpp>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using gufo::ext::TextHiddenStateEncoding;
using gufo::ext::TextHiddenStateRequest;
using gufo::ext::TextHiddenStates;
using gufo::ext::TextHiddenStateStatus;
using gufo::ext::TextRunnerToken;

int failures = 0;

void Expect(bool condition, const char* what) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAILED: %s\n", what);
  }
}

// The smallest complete text runner: every required operation and nothing
// else, so the hidden-state methods keep their defaults.
class PlainRunner : public gufo::ext::TextModelRunner {
public:
  [[nodiscard]] gufo::ext::TextRunnerDescriptor Descriptor() const override {
    gufo::ext::TextRunnerDescriptor descriptor;
    descriptor.model_id = "plain";
    descriptor.state_abi = "plain";
    descriptor.max_context = 8;
    return descriptor;
  }
  [[nodiscard]] gufo::ext::TextRunnerResourceClaim ResourceClaim()
      const override {
    return {};
  }
  [[nodiscard]] std::vector<gufo::ext::TextExecutionPlan> SupportedPlans()
      const override {
    return {{}};
  }
  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return std::vector<TextRunnerToken>(text.size(), 1);
  }
  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const gufo::ext::ChatRequest&) const override {
    return std::nullopt;
  }
  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken>) const override {
    return {};
  }
  [[nodiscard]] std::unique_ptr<gufo::ext::ComponentCacheResources>
  CreateComponentCacheResources(gufo::cache::ResourceLedger&,
                                std::size_t) const override {
    throw std::logic_error("not used");
  }
  [[nodiscard]] std::unique_ptr<gufo::ext::TextRunnerState> BindComponentState(
      gufo::cache::Adapter&, gufo::cache::Slot&) const override {
    throw std::logic_error("not used");
  }
  void ReconcileComponentState(gufo::ext::TextRunnerState&,
                               std::size_t) const override {
    throw std::logic_error("not used");
  }
  [[nodiscard]] gufo::ext::TextPrefillStep Prefill(
      gufo::ext::TextRunnerState&, std::span<const TextRunnerToken>,
      std::size_t, std::size_t) const override {
    throw std::logic_error("not used");
  }
  [[nodiscard]] gufo::ext::TextDecodeSelection SelectNext(
      gufo::ext::TextRunnerState&,
      gufo::sampling::SamplerState&) const override {
    throw std::logic_error("not used");
  }
  void Advance(gufo::ext::TextRunnerState&, TextRunnerToken) const override {
    throw std::logic_error("not used");
  }
  [[nodiscard]] std::size_t CheckpointPosition(
      const gufo::ext::TextRunnerState&) const override {
    return 0;
  }
};

// A conforming encoder with a known answer: layer l of token t holds
// t * 100 + (kLayers - 1 - l) * 10 + c in column c, so the last layer, the
// default, holds t * 100 + c, and order and layout are observable.
class EncoderRunner final : public PlainRunner {
public:
  static constexpr std::size_t kWidth = 3;
  static constexpr std::size_t kMaxTokens = 4;
  static constexpr std::size_t kLayers = 3;
  static constexpr TextRunnerToken kVocabulary = 50;

  [[nodiscard]] static float Value(TextRunnerToken token, std::uint32_t layer,
                                   std::size_t column) {
    return static_cast<float>((token * 100) + ((kLayers - 1 - layer) * 10) +
                              column);
  }

  [[nodiscard]] std::optional<TextHiddenStateEncoding> HiddenStateEncoding()
      const override {
    return TextHiddenStateEncoding{
        .width = kWidth, .max_tokens = kMaxTokens, .layer_count = kLayers};
  }
  [[nodiscard]] TextHiddenStateStatus EncodeHiddenStates(
      const TextHiddenStateRequest& request, TextHiddenStates* states,
      std::string* error) const override {
    *states = {};
    const auto reject = [&](TextHiddenStateStatus status, const char* why) {
      if (error != nullptr)
        *error = why;
      return status;
    };
    if (request.tokens.empty() || request.tokens.size() > kMaxTokens)
      return reject(TextHiddenStateStatus::kInvalidInput, "token count");
    for (const auto token : request.tokens) {
      if (token >= kVocabulary)
        return reject(TextHiddenStateStatus::kInvalidInput, "vocabulary");
    }
    for (std::size_t i = 0; i < request.layers.size(); ++i) {
      if (request.layers[i] >= kLayers ||
          (i > 0 && request.layers[i] <= request.layers[i - 1]))
        return reject(TextHiddenStateStatus::kInvalidInput, "layers");
    }
    if (request.is_cancelled && request.is_cancelled())
      return reject(TextHiddenStateStatus::kCancelled, "cancelled");
    const std::vector<std::uint32_t> last{kLayers - 1};
    const auto selected = request.layers.empty()
                              ? std::span<const std::uint32_t>(last)
                              : request.layers;
    states->rows = request.tokens.size();
    states->width = kWidth;
    states->layers.assign(request.layers.begin(), request.layers.end());
    for (const auto token : request.tokens) {
      for (const auto layer : selected) {
        for (std::size_t column = 0; column < kWidth; ++column)
          states->values.push_back(Value(token, layer, column));
      }
    }
    return TextHiddenStateStatus::kOk;
  }
};

std::shared_ptr<gufo::ext::TextModelRunner> CreateEncoder(
    const gufo::ext::TextRunnerOptions&, std::string*) {
  return std::make_shared<EncoderRunner>();
}

void CheckUnsupportedIsNotAFailure() {
  const PlainRunner runner;
  Expect(!runner.HiddenStateEncoding().has_value(),
         "runners do not offer hidden-state encoding by default");
  const std::vector<TextRunnerToken> tokens{1, 2};
  TextHiddenStates states;
  bool unsupported = false;
  try {
    (void)runner.EncodeHiddenStates({.tokens = tokens, .is_cancelled = {}},
                                    &states, nullptr);
  } catch (const std::logic_error&) {
    unsupported = true;
  }
  Expect(unsupported,
         "encoding on an unsupported runner throws instead of returning a "
         "failure status");
}

void CheckLayoutOrderAndOwnership() {
  gufo::ext::RegisterTextProvider(
      {.id = "test-hidden-encoder", .create = &CreateEncoder});
  const auto* provider = gufo::ext::FindTextProvider("test-hidden-encoder");
  Expect(provider != nullptr && provider->create != nullptr,
         "an encoder is created through the public provider factory");
  if (provider == nullptr || provider->create == nullptr)
    return;
  std::string error;
  auto runner = provider->create({}, &error);
  const auto encoding = runner->HiddenStateEncoding();
  Expect(encoding.has_value() && encoding->width == EncoderRunner::kWidth &&
             encoding->max_tokens == EncoderRunner::kMaxTokens &&
             encoding->layer_count == EncoderRunner::kLayers,
         "the capability reports width, prompt limit and layer count before "
         "encoding");

  const std::vector<TextRunnerToken> tokens{7, 3, 9};
  TextHiddenStates states;
  Expect(
      runner->EncodeHiddenStates({.tokens = tokens, .is_cancelled = {}},
                                 &states, &error) == TextHiddenStateStatus::kOk,
      "a valid prompt encodes");
  // The result must stay usable after its producer is gone.
  runner.reset();
  Expect(states.rows == tokens.size() &&
             states.width == EncoderRunner::kWidth &&
             states.values.size() == states.rows * states.width &&
             states.layers.empty(),
         "states are rows x width without a layer selection");
  bool ordered = true;
  for (std::size_t row = 0; row < states.rows; ++row) {
    for (std::size_t column = 0; column < states.width; ++column) {
      ordered = ordered && states.values[row * states.width + column] ==
                               static_cast<float>(tokens[row] * 100 + column);
    }
  }
  Expect(ordered, "row i is token i, stored row-major");
  const TextHiddenStates copy = states;
  Expect(copy.values == states.values && copy.values.data() != nullptr &&
             copy.values.data() != states.values.data(),
         "states are an owned value");
}

void CheckLayerSelection() {
  const TextHiddenStateEncoding unlayered{.width = 1, .max_tokens = 1};
  Expect(TextHiddenStateRequest{}.layers.empty() &&
             unlayered.layer_count == 0 && TextHiddenStates{}.layers.empty(),
         "layer selection is off unless requested or offered");

  const EncoderRunner runner;
  const std::vector<TextRunnerToken> tokens{7, 3};
  TextHiddenStates all;
  Expect(runner.EncodeHiddenStates({.tokens = tokens, .is_cancelled = {}}, &all,
                                   nullptr) == TextHiddenStateStatus::kOk,
         "the default request encodes");

  const std::vector<std::uint32_t> pair{0, EncoderRunner::kLayers - 1};
  TextHiddenStates states;
  Expect(runner.EncodeHiddenStates(
             {.tokens = tokens, .is_cancelled = {}, .layers = pair}, &states,
             nullptr) == TextHiddenStateStatus::kOk,
         "an ascending selection encodes");
  Expect(states.rows == tokens.size() &&
             states.width == EncoderRunner::kWidth && states.layers == pair &&
             states.values.size() == states.rows * pair.size() * states.width,
         "states are rows x layers x width and echo the selection");
  bool ordered = true;
  for (std::size_t row = 0; row < states.rows; ++row) {
    for (std::size_t block = 0; block < pair.size(); ++block) {
      for (std::size_t column = 0; column < states.width; ++column) {
        ordered = ordered &&
                  states.values[(((row * pair.size()) + block) * states.width) +
                                column] ==
                      EncoderRunner::Value(tokens[row], pair[block], column);
      }
    }
  }
  Expect(ordered, "values are ordered [token][layer][width]");

  const std::vector<std::uint32_t> last{EncoderRunner::kLayers - 1};
  Expect(runner.EncodeHiddenStates(
             {.tokens = tokens, .is_cancelled = {}, .layers = last}, &states,
             nullptr) == TextHiddenStateStatus::kOk &&
             states.values == all.values && states.layers == last,
         "selecting only the last layer returns the default values");

  const std::vector<std::vector<std::uint32_t>> invalid{
      {1, 0}, {1, 1}, {0, EncoderRunner::kLayers}};
  for (const auto& layers : invalid) {
    std::string error;
    states = all;
    Expect(runner.EncodeHiddenStates(
               {.tokens = tokens, .is_cancelled = {}, .layers = layers},
               &states, &error) == TextHiddenStateStatus::kInvalidInput &&
               states.values.empty() && states.layers.empty() && !error.empty(),
           "an unordered, repeated or out-of-range selection is invalid "
           "input and leaves no states");
  }
}

void CheckInvalidInputAndCancellation() {
  const EncoderRunner runner;
  TextHiddenStates states{.rows = 1, .width = 1, .values = {1.0F}};
  std::string error;
  Expect(runner.EncodeHiddenStates({}, &states, &error) ==
                 TextHiddenStateStatus::kInvalidInput &&
             states.values.empty() && !error.empty(),
         "an empty prompt is invalid input and leaves no states");
  const std::vector<TextRunnerToken> too_long(EncoderRunner::kMaxTokens + 1, 1);
  Expect(runner.EncodeHiddenStates({.tokens = too_long, .is_cancelled = {}},
                                   &states, nullptr) ==
             TextHiddenStateStatus::kInvalidInput,
         "a prompt above max_tokens is invalid input");
  const std::vector<TextRunnerToken> outside{EncoderRunner::kVocabulary};
  Expect(runner.EncodeHiddenStates({.tokens = outside, .is_cancelled = {}},
                                   &states, nullptr) ==
             TextHiddenStateStatus::kInvalidInput,
         "a token outside the vocabulary is invalid input");
  const std::vector<TextRunnerToken> tokens{1};
  Expect(runner.EncodeHiddenStates(
             {.tokens = tokens, .is_cancelled = [] { return true; }}, &states,
             nullptr) == TextHiddenStateStatus::kCancelled &&
             states.values.empty(),
         "cancellation is its own status and leaves no states");
}

}  // namespace

int main() {
  CheckUnsupportedIsNotAFailure();
  CheckLayoutOrderAndOwnership();
  CheckLayerSelection();
  CheckInvalidInputAndCancellation();
  return failures == 0 ? 0 : 1;
}
