#include "src/models/clef_2/head.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <gufo/ext/experimental/device_error.hpp>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <initializer_list>
#include <numbers>
#include <span>
#include <stdexcept>
#include <utility>

#include "src/models/clef_2/hip/kernels.hpp"

namespace gufo::models::clef_2 {
namespace {

using hip::kFeedForward;
using hip::kHidden;
using hip::kQ8Block;
using hip::kWidth;
using hip::Matrix;
using hip::Output;
using hip::SumRange;

constexpr int kRoutingLayers = 2;
constexpr int kDecoderLayers = 4;
/// Prompt rows that are normalized at a time.
constexpr std::size_t kSliceRows = 2048;
/// Query rows (options or questions) the scratch holds from the load on; a
/// request with more grows it.
constexpr std::size_t kQueryRows = 256;
/// The fewest tokens of a question or an option with its framing in the
/// prompt: the context bounds the query rows of any request.
constexpr std::size_t kQueryTokens = 8;
/// Floats per query row: the row, its normalized form, query, key, value, the
/// attention output and the feed-forward.
constexpr std::size_t kQueryFloats = std::size_t{6} * kWidth + kFeedForward;

void Check(hipError_t error, const char* what) {
  if (error != hipSuccess)
    throw ::gufo::hip::DeviceError(
        std::string("Clef-2 head: ") + what + ": " + hipGetErrorString(error),
        ::gufo::hip::IsDeviceLoss(error));
}

template<typename T>
class Buffer {
public:
  Buffer() = default;
  explicit Buffer(std::size_t count) {
    Check(hipMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)),
          "allocation");
  }
  Buffer(Buffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)) {}
  Buffer& operator=(Buffer&& other) noexcept {
    std::swap(data_, other.data_);
    return *this;
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() {
    if (data_ != nullptr)
      (void)hipFree(data_);
  }
  [[nodiscard]] T* get() const noexcept { return data_; }

private:
  T* data_{nullptr};
};

using Row = std::vector<float>;

/// A tensor of the GGUF as floats, `count` of them from `first` on.
Row ReadFloats(const core::GgufTensorInfo& tensor, std::size_t first,
               std::size_t count) {
  Row out(count);
  const auto* bytes = static_cast<const std::uint8_t*>(tensor.data);
  switch (tensor.type) {
    case core::GgmlType::kF32:
      std::memcpy(out.data(), bytes + first * sizeof(float),
                  count * sizeof(float));
      break;
    case core::GgmlType::kBF16:
      for (std::size_t i = 0; i < count; ++i) {
        std::uint16_t half = 0;
        std::memcpy(&half, bytes + (first + i) * sizeof(half), sizeof(half));
        const std::uint32_t bits = std::uint32_t{half} << 16;
        std::memcpy(&out[i], &bits, sizeof(bits));
      }
      break;
    case core::GgmlType::kQ8_0:
      // Callers ask for whole blocks.
      for (std::size_t i = 0; i < count; i += kQ8Block) {
        const auto* block = bytes + (first + i) / kQ8Block * (kQ8Block + 2);
        std::uint16_t half = 0;
        std::memcpy(&half, block, sizeof(half));
        const float scale = quant::Fp16ToFloat(half);
        for (std::size_t j = 0; j < kQ8Block; ++j)
          out[i + j] = scale * static_cast<float>(
                                   static_cast<std::int8_t>(block[2 + j]));
      }
      break;
    default:
      throw std::runtime_error(std::string(tensor.name) +
                               " has an unsupported type");
  }
  return out;
}

const core::GgufTensorInfo& Find(const core::GgufReader& reader,
                                 const std::string& name,
                                 std::initializer_list<std::uint64_t> shape) {
  const auto* tensor = reader.FindTensor(name);
  if (tensor == nullptr)
    throw std::runtime_error("missing tensor " + name);
  auto dimensions = tensor->dimensions;
  while (dimensions.size() > 1 && dimensions.back() == 1)
    dimensions.pop_back();
  if (!std::ranges::equal(dimensions, shape))
    throw std::runtime_error("unexpected shape of " + name);
  return *tensor;
}

/// LayerNorm of one row on the host.
Row Normalize(std::span<const float> in, const Row& weight, const Row& bias) {
  double mean = 0;
  for (const float x : in)
    mean += x;
  mean /= static_cast<double>(in.size());
  double variance = 0;
  for (const float x : in)
    variance += (x - mean) * (x - mean);
  variance /= static_cast<double>(in.size());
  const double scale = 1 / std::sqrt(variance + hip::kNormEps);
  Row out(in.size());
  for (std::size_t i = 0; i < in.size(); ++i)
    out[i] = static_cast<float>((in[i] - mean) * scale * weight[i] + bias[i]);
  return out;
}

double Dot(std::span<const float> a, std::span<const float> b) {
  double sum = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    sum += static_cast<double>(a[i]) * b[i];
  return sum;
}

double Length(std::span<const float> a) {
  return std::sqrt(Dot(a, a));
}

std::span<const float> RowOf(const Row& rows, std::size_t row,
                             std::size_t width) {
  return std::span(rows).subspan(row * width, width);
}

}  // namespace

struct JointHead::Impl {
  struct Linear {
    Buffer<std::int8_t> values;
    Buffer<float> scales;
    Buffer<float> bias;
    Matrix matrix{};
  };
  struct Norm {
    Buffer<float> weight;
    Buffer<float> bias;
  };
  struct Attention {
    Linear query, key, value, output;
    Norm norm;
  };
  struct Layer {
    /// Among the questions; decoder layers only.
    Attention self;
    /// Over the memory.
    Attention cross;
    /// Of the memory; routing layers only.
    Norm memory_norm;
    Norm feed_forward_norm;
    Linear up, down;
  };
  struct HostNorm {
    Row weight, bias;
    [[nodiscard]] Row operator()(std::span<const float> in) const {
      return Normalize(in, weight, bias);
    }
  };

  Impl(const core::GgufReader& gguf, std::uint32_t tokens)
      : reader(gguf), max_tokens(tokens) {}

  const core::GgufReader& reader;
  std::uint32_t max_tokens;
  std::vector<Layer> layers;
  Linear memory_projection, question_projection, option_question_projection,
      global_projection, context_projection, lexical_projection, scorer;
  Norm hidden_norm;
  HostNorm summary_norm, field_norm, option_norm;
  Row scorer_out, type_embedding;
  float scorer_bias{0};
  double prior_scale{0}, joint_scale{0}, gate{0};
  const core::GgufTensorInfo* lexical{nullptr};
  std::size_t vocabulary{0};

  /// Per prompt token: the memory, and one layer's keys and values.
  Buffer<float> memory, keys, values;
  /// kSliceRows normalized hidden rows, later rows of the normalized memory.
  Buffer<float> slice;
  /// Per question and option, then the last token: sums of hidden rows.
  Buffer<float> sums;
  Buffer<SumRange> ranges;
  std::size_t span_capacity{0};
  Buffer<float> query_scratch;
  std::size_t query_capacity{0};

  const EncodedRequest* request{nullptr};
  std::vector<TokenSpan> spans;
  /// Uploads that a queued copy still reads.
  std::vector<std::vector<SumRange>> queued_ranges;
  hipStream_t stream{nullptr};

  // ---- Loading ----
  template<typename T>
  static Buffer<T> Upload(const std::vector<T>& data) {
    Buffer<T> buffer(data.size());
    Check(hipMemcpy(buffer.get(), data.data(), data.size() * sizeof(T),
                    hipMemcpyHostToDevice),
          "upload");
    return buffer;
  }

  Row Floats(const std::string& name, std::uint64_t count) const {
    return ReadFloats(Find(reader, name, {count}), 0, count);
  }

  Linear LoadLinear(const std::string& name, int rows, int columns,
                    bool biased) const {
    const auto& tensor = Find(reader, name + ".weight",
                              {static_cast<std::uint64_t>(columns),
                               static_cast<std::uint64_t>(rows)});
    if (tensor.type != core::GgmlType::kQ8_0)
      throw std::runtime_error(name + ".weight is not Q8_0");
    const auto count = static_cast<std::size_t>(rows) * columns;
    std::vector<std::int8_t> integers(count);
    Row scale(count / kQ8Block);
    const auto* bytes = static_cast<const std::uint8_t*>(tensor.data);
    for (std::size_t i = 0; i < scale.size(); ++i) {
      const auto* block = bytes + i * (kQ8Block + 2);
      std::uint16_t half = 0;
      std::memcpy(&half, block, sizeof(half));
      scale[i] = quant::Fp16ToFloat(half);
      std::memcpy(&integers[i * kQ8Block], block + 2, kQ8Block);
    }
    Linear linear;
    linear.values = Upload(integers);
    linear.scales = Upload(scale);
    if (biased)
      linear.bias =
          Upload(Floats(name + ".bias", static_cast<std::uint64_t>(rows)));
    linear.matrix = {linear.values.get(), linear.scales.get(),
                     linear.bias.get(), rows, columns};
    return linear;
  }

  Norm LoadNorm(const std::string& name, std::uint64_t width) const {
    return {Upload(Floats(name + ".weight", width)),
            Upload(Floats(name + ".bias", width))};
  }

  HostNorm LoadHostNorm(const std::string& name) const {
    return {Floats(name + ".weight", kWidth), Floats(name + ".bias", kWidth)};
  }

  Attention LoadAttention(const std::string& name) const {
    Attention attention;
    attention.query = LoadLinear(name + "_q", kWidth, kWidth, true);
    attention.key = LoadLinear(name + "_k", kWidth, kWidth, true);
    attention.value = LoadLinear(name + "_v", kWidth, kWidth, true);
    attention.output = LoadLinear(name + "_o", kWidth, kWidth, true);
    attention.norm = LoadNorm(name + "_norm", kWidth);
    return attention;
  }

  void LoadWeights() {
    for (const auto& [key, expected] :
         {std::pair{"clef2.decision.routing_block_count", kRoutingLayers},
          std::pair{"clef2.decision.block_count", kDecoderLayers},
          std::pair{"clef2.decision.head_count", hip::kHeads}}) {
      if (reader.GetMetadataUint32(key) !=
          std::optional<std::uint32_t>{static_cast<std::uint32_t>(expected)})
        throw std::runtime_error(std::string("unsupported ") + key);
    }
    for (int i = 0; i < kRoutingLayers + kDecoderLayers; ++i) {
      const auto name = "dec.blk." + std::to_string(i) + ".";
      auto& layer = layers.emplace_back();
      layer.cross = LoadAttention(name + "cross_attn");
      if (i < kRoutingLayers)
        layer.memory_norm = LoadNorm(name + "cross_attn_norm_kv", kWidth);
      else
        layer.self = LoadAttention(name + "attn");
      layer.feed_forward_norm = LoadNorm(name + "ffn_norm", kWidth);
      layer.up = LoadLinear(name + "ffn_up", kFeedForward, kWidth, true);
      layer.down = LoadLinear(name + "ffn_down", kWidth, kFeedForward, true);
    }
    const auto projection = [&](const std::string& name) {
      return LoadLinear("decision.proj_" + name, kWidth, kHidden, false);
    };
    memory_projection = projection("memory");
    question_projection = projection("question");
    option_question_projection = projection("option_question");
    global_projection = projection("global");
    context_projection = projection("option_context");
    lexical_projection = projection("option_lexical");
    scorer = LoadLinear("decision.scorer", kWidth, kFeedForward, true);
    hidden_norm = LoadNorm("decision.hidden_norm", kHidden);
    summary_norm = LoadHostNorm("decision.option_summary_norm");
    field_norm = LoadHostNorm("decision.field_norm");
    option_norm = LoadHostNorm("decision.option_norm");
    scorer_out = Floats("decision.scorer_out.weight", kWidth);
    scorer_bias = Floats("decision.scorer_out.bias", 1)[0];
    type_embedding = ReadFloats(
        Find(reader, "token_types.weight", {std::uint64_t{kWidth}, 3}), 0,
        std::size_t{3} * kWidth);
    // The converter stored the scales after exp() and sigmoid().
    const auto scales = Floats("decision.scales", 3);
    prior_scale = scales[0];
    joint_scale = scales[1];
    gate = scales[2];
    lexical = reader.FindTensor("output.weight");
    if (lexical == nullptr || lexical->dimensions.size() != 2 ||
        lexical->dimensions[0] != kHidden)
      throw std::runtime_error("unexpected output.weight");
    // The requests read its rows: refuse a type they cannot read now.
    (void)ReadFloats(*lexical, 0, kHidden);
    vocabulary = lexical->dimensions[1];
    const auto tokens = std::size_t{max_tokens} * kWidth;
    memory = Buffer<float>(tokens);
    keys = Buffer<float>(tokens);
    values = Buffer<float>(tokens);
    slice = Buffer<float>(kSliceRows * kHidden);
    ReserveSpans(kQueryRows);
    ReserveQueries(kQueryRows);
  }

  void ReserveSpans(std::size_t count) {
    if (count <= span_capacity)
      return;
    sums = Buffer<float>(count * kHidden);
    ranges = Buffer<SumRange>(count);
    span_capacity = count;
  }

  void ReserveQueries(std::size_t rows) {
    if (rows <= query_capacity)
      return;
    query_scratch = Buffer<float>(rows * kQueryFloats);
    query_capacity = rows;
  }

  /// Column `index` of the scratch, `width` 1024 except for the last one.
  [[nodiscard]] float* Scratch(std::size_t index) const {
    return query_scratch.get() + index * query_capacity * kWidth;
  }

  // ---- Running ----
  void ToDevice(float* to, const Row& from) const {
    Check(hipMemcpyAsync(to, from.data(), from.size() * sizeof(float),
                         hipMemcpyHostToDevice, stream),
          "upload");
  }
  [[nodiscard]] Row ToHost(const float* from, std::size_t count) const {
    Row out(count);
    Check(hipMemcpyAsync(out.data(), from, count * sizeof(float),
                         hipMemcpyDeviceToHost, stream),
          "download");
    Check(hipStreamSynchronize(stream), "run");
    return out;
  }

  void Multiply(const Linear& linear, const float* in, float* out,
                std::size_t rows, Output output = Output::kStore) const {
    Check(hip::Multiply(linear.matrix, in, out, static_cast<int>(rows), output,
                        stream),
          "projection");
  }
  void LayerNorm(const Norm& norm, const float* in, float* out,
                 std::size_t rows, int width) const {
    Check(hip::LayerNorm(in, norm.weight.get(), norm.bias.get(), out,
                         static_cast<int>(rows), width, stream),
          "normalization");
  }

  /// A projection of host rows, for the few rows that are not prompt tokens.
  [[nodiscard]] Row Project(const Linear& linear, const Row& in,
                            Output output = Output::kStore) {
    const auto rows =
        in.size() / static_cast<std::size_t>(linear.matrix.columns);
    ReserveQueries(rows);
    // The widest input takes four columns of the scratch.
    ToDevice(Scratch(0), in);
    Multiply(linear, Scratch(0), Scratch(4), rows, output);
    return ToHost(Scratch(4), rows * kWidth);
  }

  /// x += attention(norm(x)) over `count` rows of keys and values.
  void Attend(const Attention& attention, float* x, std::size_t rows,
              const float* key, const float* value, std::size_t count) const {
    Multiply(attention.query, Scratch(1), Scratch(2), rows);
    Check(hip::Attend(Scratch(2), key, value, Scratch(5),
                      static_cast<int>(rows), static_cast<int>(count), stream),
          "attention");
    Multiply(attention.output, Scratch(5), x, rows, Output::kAdd);
  }

  /// Runs layers [first, last) over the host rows `x`.
  [[nodiscard]] Row RunLayers(std::size_t first, std::size_t last,
                              const Row& rows_in) {
    const auto rows = rows_in.size() / kWidth;
    const auto tokens = request->tokens.size();
    ReserveQueries(rows);
    float* x = Scratch(0);
    ToDevice(x, rows_in);
    for (std::size_t i = first; i < last; ++i) {
      const Layer& layer = layers[i];
      if (layer.self.query.matrix.rows != 0) {
        LayerNorm(layer.self.norm, x, Scratch(1), rows, kWidth);
        Multiply(layer.self.key, Scratch(1), Scratch(3), rows);
        Multiply(layer.self.value, Scratch(1), Scratch(4), rows);
        Attend(layer.self, x, rows, Scratch(3), Scratch(4), rows);
      }
      // The routing layers read a normalized memory, made slice by
      // slice.
      const bool routing = layer.memory_norm.weight.get() != nullptr;
      const auto step = routing ? kSliceRows : tokens;
      for (std::size_t at = 0; at < tokens; at += step) {
        const auto count = std::min(step, tokens - at);
        const float* source = memory.get() + at * kWidth;
        if (routing) {
          LayerNorm(layer.memory_norm, source, slice.get(), count, kWidth);
          source = slice.get();
        }
        Multiply(layer.cross.key, source, keys.get() + at * kWidth, count);
        Multiply(layer.cross.value, source, values.get() + at * kWidth, count);
      }
      LayerNorm(layer.cross.norm, x, Scratch(1), rows, kWidth);
      Attend(layer.cross, x, rows, keys.get(), values.get(), tokens);
      LayerNorm(layer.feed_forward_norm, x, Scratch(1), rows, kWidth);
      Multiply(layer.up, Scratch(1), Scratch(6), rows, Output::kGelu);
      Multiply(layer.down, Scratch(6), x, rows, Output::kAdd);
    }
    return ToHost(x, rows * kWidth);
  }

  /// The mean output embedding of the option's tokens.
  [[nodiscard]] Row LexicalMean(TokenSpan span) const {
    std::vector<double> sum(kHidden);
    for (auto i = span.begin; i < span.end; ++i) {
      const auto token = request->tokens[i];
      if (token >= vocabulary)
        throw std::runtime_error("token outside the vocabulary");
      const auto row =
          ReadFloats(*lexical, std::size_t{token} * kHidden, kHidden);
      for (std::size_t j = 0; j < row.size(); ++j)
        sum[j] += row[j];
    }
    Row mean(kHidden);
    for (std::size_t j = 0; j < mean.size(); ++j)
      mean[j] = static_cast<float>(sum[j] / (span.end - span.begin));
    return mean;
  }

  void ConsumeSlice(std::uint32_t position, std::uint32_t rows,
                    const float* hidden);
  std::vector<std::vector<float>> Finish();
};

void JointHead::Impl::ConsumeSlice(std::uint32_t position, std::uint32_t rows,
                                   const float* hidden) {
  LayerNorm(hidden_norm, hidden, slice.get(), rows, kHidden);
  Multiply(memory_projection, slice.get(),
           memory.get() + std::size_t{position} * kWidth, rows);
  auto& queued = queued_ranges.emplace_back();
  for (std::size_t i = 0; i < spans.size(); ++i) {
    const auto begin = std::max(spans[i].begin, position);
    const auto end = std::min(spans[i].end, position + rows);
    if (begin < end)
      queued.push_back({static_cast<std::int32_t>(begin - position),
                        static_cast<std::int32_t>(end - position),
                        static_cast<std::int32_t>(i)});
  }
  if (queued.empty())
    return;
  Check(hipMemcpyAsync(ranges.get(), queued.data(),
                       queued.size() * sizeof(SumRange), hipMemcpyHostToDevice,
                       stream),
        "upload");
  Check(hip::AddRows(slice.get(), ranges.get(), sums.get(),
                     static_cast<int>(queued.size()), stream),
        "span sums");
}

std::vector<std::vector<float>> JointHead::Impl::Finish() {
  const auto& questions = request->questions;
  // The span means, in the order of `spans`: every question with its options,
  // then the last token.
  Row means = ToHost(sums.get(), spans.size() * kHidden);
  queued_ranges.clear();
  for (std::size_t i = 0; i < spans.size(); ++i) {
    const auto count = static_cast<float>(spans[i].end - spans[i].begin);
    for (std::size_t j = 0; j < kHidden; ++j)
      means[i * kHidden + j] /= count;
  }
  const auto global = RowOf(means, spans.size() - 1, kHidden);
  Row question_rows, context_rows, lexical_rows;
  std::size_t span = 0;
  for (const auto& question : questions) {
    const auto mean = RowOf(means, span++, kHidden);
    question_rows.insert(question_rows.end(), mean.begin(), mean.end());
    for (const auto& option : question.options) {
      const auto context = RowOf(means, span++, kHidden);
      context_rows.insert(context_rows.end(), context.begin(), context.end());
      const auto row = LexicalMean(option);
      lexical_rows.insert(lexical_rows.end(), row.begin(), row.end());
    }
  }

  Row options = Project(context_projection, context_rows);
  {
    const Row from_lexical = Project(lexical_projection, lexical_rows);
    const Row from_question =
        Project(option_question_projection, question_rows);
    std::size_t option = 0;
    for (std::size_t q = 0; q < questions.size(); ++q) {
      for (std::size_t n = questions[q].options.size(); n > 0; --n, ++option) {
        for (std::size_t j = 0; j < kWidth; ++j)
          options[option * kWidth + j] +=
              from_lexical[option * kWidth + j] + from_question[q * kWidth + j];
      }
    }
  }
  options = RunLayers(0, kRoutingLayers, options);

  Row fields = Project(question_projection, question_rows);
  const Row global_field =
      Project(global_projection, Row(global.begin(), global.end()));
  std::size_t first = 0;
  for (std::size_t q = 0; q < questions.size(); ++q) {
    const std::span field(&fields[q * kWidth], std::size_t{kWidth});
    // The options, weighted by how well each fits the question.
    const auto count = questions[q].options.size();
    std::vector<double> weights(count);
    for (std::size_t o = 0; o < count; ++o)
      weights[o] = Dot(RowOf(options, first + o, kWidth), field) /
                   std::sqrt(static_cast<double>(kWidth));
    const double top = std::ranges::max(weights);
    double total = 0;
    for (auto& weight : weights)
      total += weight = std::exp(weight - top);
    Row summary(kWidth);
    for (std::size_t o = 0; o < count; ++o) {
      const auto option = RowOf(options, first + o, kWidth);
      for (std::size_t j = 0; j < kWidth; ++j)
        summary[j] += static_cast<float>(weights[o] / total) * option[j];
    }
    summary = summary_norm(summary);
    const auto type = RowOf(
        type_embedding, static_cast<std::size_t>(questions[q].type), kWidth);
    for (std::size_t j = 0; j < kWidth; ++j)
      field[j] += summary[j] + global_field[j] + type[j];
    first += count;
  }
  fields = RunLayers(kRoutingLayers, layers.size(), fields);

  std::vector<std::vector<float>> logits(questions.size());
  Row features(first * kFeedForward);
  std::size_t option = 0;
  for (std::size_t q = 0; q < questions.size(); ++q) {
    const Row field = field_norm(RowOf(fields, q, kWidth));
    Row anchor(kHidden);
    for (std::size_t j = 0; j < kHidden; ++j)
      anchor[j] = question_rows[q * kHidden + j] + global[j];
    for (std::size_t o = 0; o < questions[q].options.size(); ++o, ++option) {
      const auto words = RowOf(lexical_rows, option, kHidden);
      const double prior =
          Dot(words, anchor) /
          (std::max(Length(words), 1e-12) * std::max(Length(anchor), 1e-12));
      const Row routed = option_norm(RowOf(options, option, kWidth));
      const double cosine =
          Dot(field, routed) /
          (std::max(Length(field), 1e-8) * std::max(Length(routed), 1e-8));
      logits[q].push_back(static_cast<float>(prior_scale * prior +
                                             gate * joint_scale * cosine));
      float* feature = &features[option * kFeedForward];
      for (std::size_t j = 0; j < kWidth; ++j) {
        feature[j] = field[j];
        feature[kWidth + j] = routed[j];
        feature[2 * kWidth + j] = field[j] * routed[j];
        feature[3 * kWidth + j] = std::abs(field[j] - routed[j]);
      }
    }
  }
  const Row scored = Project(scorer, features, Output::kGelu);
  option = 0;
  for (auto& question : logits) {
    for (float& logit : question)
      logit += static_cast<float>(
          gate *
          (Dot(RowOf(scored, option++, kWidth), scorer_out) + scorer_bias));
  }
  return logits;
}

JointHead::JointHead(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
JointHead::~JointHead() = default;

std::unique_ptr<JointHead> JointHead::Load(const core::GgufReader& reader,
                                           std::uint32_t max_tokens,
                                           std::string* error) {
  try {
    auto impl = std::make_unique<Impl>(reader, max_tokens);
    impl->LoadWeights();
    return std::unique_ptr<JointHead>(new JointHead(std::move(impl)));
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = e.what();
    return nullptr;
  }
}

std::uint64_t JointHead::DeviceBytes(std::uint32_t max_tokens) {
  // Two feed-forward matrices per layer, four square ones per attention, six
  // projections of the hidden width and the scorer.
  constexpr std::uint64_t kSquare = std::uint64_t{kWidth} * kWidth;
  constexpr std::uint64_t kElements =
      kSquare * ((kRoutingLayers + kDecoderLayers) * (8 + 4) +
                 kDecoderLayers * 4 + 6 * 2 + 4);
  return kElements + kElements / kQ8Block * sizeof(float) +
         sizeof(float) *
             (std::uint64_t{max_tokens} * kWidth * 3 + kSliceRows * kHidden +
              std::max<std::uint64_t>(kQueryRows, max_tokens / kQueryTokens) *
                  (kHidden + kQueryFloats));
}

void JointHead::Begin(const EncodedRequest& request) {
  auto& head = *impl_;
  if (request.tokens.empty() || request.tokens.size() > head.max_tokens)
    throw std::invalid_argument("prompt does not fit the decision head");
  head.request = &request;
  if (!head.queued_ranges.empty()) {
    // Of a request that failed: its uploads may still read them.
    if (head.stream != nullptr)
      (void)hipStreamSynchronize(head.stream);
    head.queued_ranges.clear();
  }
  head.stream = nullptr;
  head.spans.clear();
  for (const auto& question : request.questions) {
    head.spans.push_back(question.instructions);
    head.spans.insert(head.spans.end(), question.options.begin(),
                      question.options.end());
  }
  const auto size = static_cast<std::uint32_t>(request.tokens.size());
  head.spans.push_back({size - 1, size});
  head.ReserveSpans(head.spans.size());
}

void JointHead::Consume(std::uint32_t position, std::uint32_t rows,
                        const float* hidden, void* stream) {
  auto& head = *impl_;
  if (position + rows > head.request->tokens.size())
    throw std::logic_error("hidden rows past the end of the prompt");
  head.stream = static_cast<hipStream_t>(stream);
  if (position == 0)
    Check(hipMemsetAsync(head.sums.get(), 0,
                         head.spans.size() * kHidden * sizeof(float),
                         head.stream),
          "clear");
  for (std::uint32_t done = 0; done < rows;) {
    const auto count =
        std::min(static_cast<std::uint32_t>(kSliceRows), rows - done);
    head.ConsumeSlice(position + done, count,
                      hidden + std::size_t{done} * kHidden);
    done += count;
  }
}

std::vector<std::vector<float>> JointHead::Finish() {
  return impl_->Finish();
}

}  // namespace gufo::models::clef_2
