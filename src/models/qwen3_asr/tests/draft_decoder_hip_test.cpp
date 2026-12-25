// Drafts with random weights, no model needed. A launch whose workgroups wait
// too long stops and the next one continues; whatever part of the workgroups
// runs, the guesses and the caches must have the same bits.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "src/families/qwen/eager/packed_rows.hpp"
#include "src/models/qwen3_asr/hip/draft_decoder.hpp"

namespace {

namespace asr = gufo::models::qwen3_asr::hip;
namespace eager = gufo::qwen::eager;

constexpr std::size_t kHidden = 2048;
constexpr std::size_t kWide = 6144;
constexpr std::size_t kVocabulary = 4096;
constexpr std::size_t kLayers = 2;
constexpr std::size_t kKeyHeads = 8;
constexpr std::size_t kHeadDim = 128;
constexpr std::uint32_t kCapacity = 64;
constexpr std::uint32_t kPosition = 20;
constexpr std::size_t kCount = 6;
constexpr std::size_t kCacheValues = kLayers * kKeyHeads * kCapacity * kHeadDim;

void Check(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << "\n";
    std::exit(1);
  }
}

template<typename Value>
class DeviceArray {
public:
  explicit DeviceArray(const std::vector<Value>& values) {
    Check(hipMalloc(&data_, values.size() * sizeof(Value)) == hipSuccess &&
              hipMemcpy(data_, values.data(), values.size() * sizeof(Value),
                        hipMemcpyHostToDevice) == hipSuccess,
          "upload");
  }
  ~DeviceArray() { (void)hipFree(data_); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;
  [[nodiscard]] Value* get() const { return data_; }

private:
  Value* data_{nullptr};
};

std::vector<std::uint16_t> RandomWeights(std::size_t count, unsigned seed) {
  std::minstd_rand random(seed);
  std::vector<std::uint16_t> weights(count);
  for (std::uint16_t& weight : weights) {
    const float value =
        (static_cast<float>(random() % 2001U) - 1000.0F) * 3.0e-5F;
    weight =
        static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16U);
  }
  return weights;
}

std::vector<float> RandomCache(unsigned seed) {
  std::minstd_rand random(seed);
  std::vector<float> values(kCacheValues);
  for (float& value : values)
    value = (static_cast<float>(random() % 2001U) - 1000.0F) * 1.0e-3F;
  return values;
}

struct Result {
  std::vector<std::uint32_t> tokens;
  std::vector<std::size_t> lengths;
  /// The cache rows of the tokens before each sequence's end.
  std::vector<float> rows;
  bool operator==(const Result& other) const {
    return tokens == other.tokens && lengths == other.lengths &&
           rows.size() == other.rows.size() &&
           std::memcmp(rows.data(), other.rows.data(),
                       rows.size() * sizeof(float)) == 0;
  }
};

Result Draft(asr::DraftDecoder& decoder, std::size_t width,
             const asr::DraftDispatch& dispatch) {
  std::vector<asr::DraftSequence> sequences(width);
  std::vector<float*> caches;
  for (std::size_t s = 0; s < width; ++s) {
    for (unsigned part = 0; part < 2; ++part) {
      const auto values = RandomCache(static_cast<unsigned>(10 + 2 * s) + part);
      float* cache = nullptr;
      Check(hipMalloc(&cache, kCacheValues * sizeof(float)) == hipSuccess &&
                hipMemcpy(cache, values.data(), kCacheValues * sizeof(float),
                          hipMemcpyHostToDevice) == hipSuccess,
            "cache");
      caches.push_back(cache);
    }
    sequences[s] = {.key_cache = caches[2 * s],
                    .value_cache = caches[2 * s + 1],
                    .capacity = kCapacity,
                    .position = kPosition + static_cast<std::uint32_t>(s),
                    .token = static_cast<std::uint32_t>(100 + 7 * s)};
  }
  Result result{.tokens = std::vector<std::uint32_t>(width * kCount),
                .lengths = std::vector<std::size_t>(width),
                .rows = {}};
  decoder.Draft(sequences, kCount, result.tokens, result.lengths, nullptr,
                dispatch);
  std::vector<float> values(kCacheValues);
  for (std::size_t c = 0; c < caches.size(); ++c) {
    Check(hipMemcpy(values.data(), caches[c], kCacheValues * sizeof(float),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "read cache");
    const std::size_t s = c / 2;
    for (std::size_t head = 0; head < kLayers * kKeyHeads; ++head) {
      const auto first =
          values.begin() +
          static_cast<std::ptrdiff_t>(
              (head * kCapacity + sequences[s].position) * kHeadDim);
      result.rows.insert(
          result.rows.end(), first,
          first + static_cast<std::ptrdiff_t>(result.lengths[s] * kHeadDim));
    }
    (void)hipFree(caches[c]);
  }
  return result;
}

/// Compares every width and dispatch with the plain one.
Result CheckDispatches(asr::DraftDecoder& decoder, std::string_view name) {
  Result widest;
  for (const std::size_t width : {1U, 2U, 4U}) {
    // Nothing stops: the reference.
    const Result reference =
        Draft(decoder, width, {.workgroups = 160, .polls = ~0U});
    Check(decoder.launches() == 1, "an unlimited wait takes one launch");
    std::cout << name << ", " << width << " sequences: lengths";
    for (const std::size_t length : reference.lengths)
      std::cout << " " << length;
    std::cout << "; launches";
    for (const std::uint32_t polls : {0U, 1U, 4096U}) {
      for (const std::uint32_t workgroups : {1U, 2U, 7U, 160U}) {
        const Result result = Draft(
            decoder, width,
            {.workgroups = workgroups, .polls = polls, .max_launches = ~0U});
        Check(result == reference, "a stopped launch changes the guesses");
        Check(workgroups != 1 || decoder.launches() == 1,
              "one workgroup alone never has to wait");
        Check(polls != 0 || workgroups < 7 || decoder.launches() > 1,
              "without polls a launch must have stopped");
        std::cout << " " << decoder.launches();
      }
    }
    // A workgroup that returns long after the others have stopped finishes its
    // item or leaves it, before the next launch begins.
    std::cout << "; with a late workgroup";
    for (const std::uint32_t polls : {0U, 64U}) {
      const Result result = Draft(decoder, width,
                                  {.workgroups = 160,
                                   .polls = polls,
                                   .max_launches = ~0U,
                                   .delay = 200});
      Check(result == reference, "a late workgroup changes the guesses");
      Check(decoder.launches() > 1, "the late workgroup must stop a launch");
      std::cout << " " << decoder.launches();
    }
    std::cout << "\n";
    widest = reference;
  }
  return widest;
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cerr << "SKIP qwen3_asr_draft_decoder_hip_test: no HIP device\n";
    return 77;
  }
  const DeviceArray query(RandomWeights(kHidden * kHidden, 1));
  const DeviceArray key(RandomWeights(kHidden * kHidden / 2, 2));
  const DeviceArray value(RandomWeights(kHidden * kHidden / 2, 3));
  const DeviceArray output(RandomWeights(kHidden * kHidden, 4));
  const DeviceArray gate(RandomWeights(kWide * kHidden, 5));
  const DeviceArray up(RandomWeights(kWide * kHidden, 6));
  const DeviceArray down(RandomWeights(kHidden * kWide, 7));
  const DeviceArray embedding(RandomWeights(kVocabulary * kHidden, 8));
  const DeviceArray head(RandomWeights(kVocabulary * kHidden, 9));
  const DeviceArray ones(std::vector<float>(kHidden, 1.0F));
  eager::PackedWeights packed;
  const std::array<eager::PackedSource, 2> tables{
      eager::PackedSource{embedding.get(), kVocabulary, kHidden},
      eager::PackedSource{head.get(), kVocabulary, kHidden}};
  Check(packed.Pack(tables, nullptr), "pack the token tables");
  const std::vector<asr::DraftSourceLayer> layers(kLayers,
                                                  {.query = query.get(),
                                                   .key = key.get(),
                                                   .value = value.get(),
                                                   .output = output.get(),
                                                   .gate = gate.get(),
                                                   .up = up.get(),
                                                   .down = down.get(),
                                                   .input_norm = ones.get(),
                                                   .post_norm = ones.get(),
                                                   .query_norm = ones.get(),
                                                   .key_norm = ones.get()});
  // Larger final weights put the logits further apart.
  const DeviceArray sure(std::vector<float>(kHidden, 2000.0F));
  const DeviceArray unsure(std::vector<float>(kHidden, 4.0F));
  const auto create = [&](const DeviceArray<float>& final_norm,
                          std::uint32_t stop) {
    auto decoder = std::make_unique<asr::DraftDecoder>();
    Check(decoder->Create({.layers = layers,
                           .final_norm = final_norm.get(),
                           .embedding = *packed.Find(embedding.get()),
                           .lm_head = *packed.Find(head.get()),
                           .stop_tokens = {stop, stop},
                           .vocab_size = kVocabulary,
                           .hidden_size = kHidden,
                           .intermediate_size = kWide,
                           .num_attention_heads = 16,
                           .num_key_value_heads = kKeyHeads,
                           .head_dim = kHeadDim,
                           .rope_theta = 1.0e6F,
                           .epsilon = 1.0e-6F},
                          nullptr),
          "create");
    return decoder;
  };
  const Result full =
      CheckDispatches(*create(sure, kVocabulary), "no sequence ends");
  Check(std::ranges::all_of(
            full.lengths, [](std::size_t length) { return length == kCount; }),
        "every sequence has all its tokens");
  // The first sequence ends with its third token, the others go on.
  const Result ended =
      CheckDispatches(*create(sure, full.tokens[2]), "a stop token");
  Check(ended.lengths[0] <= 3 && std::ranges::max(ended.lengths) == kCount,
        "only the first sequence ends early");
  const Result doubtful =
      CheckDispatches(*create(unsure, kVocabulary), "doubtful tokens");
  Check(std::ranges::max(doubtful.lengths) < kCount,
        "every sequence ends early");
  // The doubts of several tokens add up, also over launches.
  const DeviceArray hesitant(std::vector<float>(kHidden, 16.0F));
  const Result adding =
      CheckDispatches(*create(hesitant, kVocabulary), "doubts that add up");
  Check(std::ranges::max(adding.lengths) > 2 &&
            std::ranges::max(adding.lengths) < kCount,
        "a sequence ends after several tokens");

  bool thrown = false;
  try {
    (void)Draft(*create(sure, kVocabulary), 1,
                {.workgroups = 160, .polls = 0, .max_launches = 1});
  } catch (const std::runtime_error&) {
    thrown = true;
  }
  Check(thrown, "the number of launches is limited");
  std::cout << "PASS qwen3_asr_draft_decoder_hip_test\n";
  return 0;
}
