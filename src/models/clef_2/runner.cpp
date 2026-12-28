// Clef-2: the Qwen4-35B-A3B engine run once over the prompt for its hidden
// states, then the joint schema head. Nothing is sampled.
#include "src/models/clef_2/runner.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <gufo/ext/experimental/state_memory.hpp>
#include <gufo/ext/families/qwen/models/flash_next/model.hpp>
#include <gufo/ext/families/qwen/models/flash_next/stages.hpp>
#include <gufo/ext/families/qwen/models/flash_next/weight_source.hpp>
#include <gufo/ext/families/qwen/models/qwen4_35b_a3b/traits.hpp>
#include <gufo/ext/families/qwen/vision/encoder.hpp>
#include <gufo/ext/families/qwen/vision/prompt.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/image.hpp>
#include <gufo/ext/sha256.hpp>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "src/models/clef_2/head.hpp"
#include "src/models/clef_2/request.hpp"

namespace gufo::models::clef_2 {
namespace {

namespace vision = models::qwen::vision;

constexpr std::string_view kArchitecture = "clef2";
constexpr std::string_view kName = "Clef-2";

constexpr std::uint32_t kPatchPixels = vision::kPatchSize * vision::kMergeSize;

/// The files of `images`: base64 data URLs only, because requests are answered
/// one after another and a download would hold up all of them. Stops at the
/// first image whose tokens exceed `context`.
std::vector<core::Image> ReadImages(const json::Value& request, bool encoder,
                                    std::uint32_t context) {
  const auto* videos = request.find("videos");
  if (videos != nullptr && !videos->is_null() &&
      !(videos->is_array() && videos->empty()))
    throw std::invalid_argument("videos are not supported");
  const auto* images = request.find("images");
  std::vector<core::Image> out;
  if (images == nullptr || images->is_null())
    return out;
  if (!images->is_array())
    throw std::invalid_argument("images must be an array");
  if (!encoder && !images->empty())
    throw std::invalid_argument(
        "image input requires the model's matching mmproj");
  core::ImageReadBudget budget;
  std::size_t tokens = 0;
  for (const auto& image : images->items()) {
    if (!image.is_string() || !image.str().starts_with("data:"))
      throw std::invalid_argument("images must be base64 data URLs");
    out.push_back(vision::ResizeImage(
        core::DecodeImage(core::ReadImageUrl(image.str(), budget)),
        tokenization::ChatMessage::ImageDetail::kAuto));
    tokens += std::size_t{out.back().height / kPatchPixels} *
              (out.back().width / kPatchPixels);
    if (tokens > context)
      throw std::invalid_argument("the images exceed the context of " +
                                  std::to_string(context) + " tokens");
  }
  return out;
}

/// Takes the bytes of every text in `value` from `budget`; false when they
/// exceed it.
bool TextFits(const json::Value& value, std::size_t* budget) {
  const auto take = [budget](std::size_t bytes) {
    const bool fits = bytes <= *budget;
    *budget -= std::min(bytes, *budget);
    return fits;
  };
  if (value.is_string())
    return take(value.str().size());
  if (value.is_array())
    return std::ranges::all_of(value.items(), [&](const json::Value& item) {
      return take(1) && TextFits(item, budget);
    });
  if (value.is_object())
    return std::ranges::all_of(value.members(), [&](const auto& member) {
      return take(member.first.size() + 1) && TextFits(member.second, budget);
    });
  return true;
}

void HashNumber(crypto::Sha256Hasher& hash, std::uint32_t value) {
  const std::array<std::uint8_t, 4> bytes{
      static_cast<std::uint8_t>(value), static_cast<std::uint8_t>(value >> 8),
      static_cast<std::uint8_t>(value >> 16),
      static_cast<std::uint8_t>(value >> 24)};
  hash.Update(bytes);
}

/// Requests in one pass, chosen by measurement: more requests per pass serve
/// steady clients faster, but delay the first answers of a burst.
constexpr std::size_t kPackRequests = 4;
/// The longest request that shares a pass, and the rows of all its requests.
/// A pack saves about the same time for every further request, but each one
/// waits for the rows of all: with longer requests the mean time of a small
/// burst gets worse. Both limits are measured with Q8_0.
constexpr std::size_t kPackRequestRows = 600;
constexpr std::size_t kPackRows = 1750;
/// The most text of a request that joins a pack. Far above what fits: it only
/// keeps the first request from waiting while a huge one is tokenized.
constexpr std::size_t kPackRequestBytes = 16 * kPackRequestRows;

/// The context of a pack's further sessions.
std::uint32_t PackContext(std::uint32_t context) {
  return std::min(context, static_cast<std::uint32_t>(kPackRequestRows));
}

class Runner final : public ext::DecisionRunner {
public:
  Runner(std::unique_ptr<core::GgufReader> reader,
         std::shared_ptr<qwen4exp::Model> model,
         std::unique_ptr<qwen4exp::Session> session,
         std::unique_ptr<JointHead> head, std::uint32_t context)
      : reader_(std::move(reader)),
        model_(std::move(model)),
        session_(std::move(session)),
        head_(std::move(head)),
        context_(context) {}

  json::Value Decide(const json::Value& request) override {
    return Run(Prepare(request));
  }

  std::size_t MaxBatch() const override {
    return model_->CanPack() ? kPackRequests : 1;
  }

  std::size_t DecideBatch(std::span<const json::Value* const> requests,
                          const BatchAnswer& answer) override {
    std::vector<Prepared> pack;
    const std::size_t most =
        std::min<std::size_t>(kPackRows, model_->PrefillThroughCapacity());
    std::size_t rows = 0;
    for (const auto* request : requests) {
      if (!pack.empty() &&
          (pack.front().tokens.size() > kPackRequestRows || !Joins(*request)))
        break;
      std::optional<Prepared> next;
      try {
        next = Prepare(*request);
      } catch (...) {
        if (!pack.empty())
          break;  // it gets its answer when its turn comes
        answer(0, {}, std::current_exception());
        return 1;
      }
      const auto n = next->tokens.size();
      // A short request does not wait for a much longer one, either.
      if (!pack.empty() && (n > kPackRequestRows || rows + n > most ||
                            2 * n > 3 * pack.front().tokens.size()))
        break;
      rows += n;
      pack.push_back(std::move(*next));
    }
    if (pack.size() > 1 && AddSessions(pack.size() - 1)) {
      RunPack(pack, answer);
      return pack.size();
    }
    RunAlone(pack.front(), 0, answer);
    return 1;
  }

  bool Multimodal() const override {
    return model_->VisionEncoder() != nullptr;
  }
  ext::DecisionMedia Media() const override { return {.images = Multimodal()}; }
  std::string ModelId() const override { return "clef-2"; }

private:
  /// A request up to the engine: its prompt and its images.
  struct Prepared {
    const json::Value* request;
    std::shared_ptr<vision::Prompt> prompt;
    EncodedRequest encoded;
    std::vector<std::int32_t> tokens;
  };

  /// Whether `request` may join a pack, before any work for it: its images
  /// would be decoded while the first request waits.
  static bool Joins(const json::Value& request) {
    const auto* images = request.find("images");
    std::size_t budget = kPackRequestBytes;
    return (images == nullptr || images->is_null()) &&
           TextFits(request, &budget);
  }

  Prepared Prepare(const json::Value& request) {
    Validate(request);
    auto images =
        ReadImages(request, model_->VisionEncoder() != nullptr, context_);
    auto prompt = std::make_shared<vision::Prompt>();
    if (!images.empty())
      AddImages(std::move(images), prompt.get());
    auto encoded = Encode(request, tokenize_, prompt->tokens, context_);
    // From here on the engine wants the whole prompt.
    prompt->tokens = encoded.tokens;
    std::vector<std::int32_t> tokens(encoded.tokens.begin(),
                                     encoded.tokens.end());
    return {&request, std::move(prompt), std::move(encoded), std::move(tokens)};
  }

  json::Value Run(const Prepared& request) {
    session_->ConfigureVision(request.prompt->images.empty() ? nullptr
                                                             : request.prompt);
    head_->Begin(request.encoded);
    // Also after a failure: the wide passes of a long prompt hold gigabytes.
    struct Release {
      const qwen4exp::Model& model;
      ~Release() { model.ReleaseWidePasses(); }
    } release{*model_};
    std::string error;
    const bool ran = session_->Encode(
        request.tokens,
        [&](const qwen4exp::HiddenRows& rows, std::string*) {
          head_->Consume(rows.position, rows.rows, rows.data, rows.stream);
          return true;
        },
        &error);
    if (!ran)
      throw std::runtime_error(std::string(kName) + ": " + error);
    return Answer(*request.request, request.encoded, head_->Finish());
  }

  void RunAlone(const Prepared& request, std::size_t index,
                const BatchAnswer& answer) {
    json::Value value;
    std::exception_ptr failure;
    try {
      value = Run(request);
    } catch (...) {
      failure = std::current_exception();
    }
    answer(index, std::move(value), failure);
  }

  /// Makes the sessions of `count` further requests, once. Without memory for
  /// them the requests run one at a time.
  bool AddSessions(std::size_t count) {
    while (more_.size() < count) {
      std::string error;
      auto session = model_->CreateSession(core::SessionMode::kAutoregressive,
                                           PackContext(context_), &error);
      if (!session)
        return false;
      more_.push_back(std::move(session));
    }
    return true;
  }

  /// Runs `pack` in one pass. The heads follow one by one, and each request is
  /// answered after its own. When the pass fails as a whole, for example
  /// without memory for the further sessions' states, the requests run one at
  /// a time.
  void RunPack(std::span<const Prepared> pack, const BatchAnswer& answer) {
    std::vector<char> answered(pack.size());
    std::vector<qwen4exp::HiddenSink> sinks;
    std::vector<qwen4exp::Session::EncodeItem> items;
    sinks.reserve(pack.size());
    for (std::size_t i = 0; i < pack.size(); ++i) {
      const auto& request = pack[i];
      auto& session = i == 0 ? *session_ : *more_[i - 1];
      sinks.push_back([&, i](const qwen4exp::HiddenRows& rows, std::string*) {
        const auto& own = pack[i];
        json::Value value;
        std::exception_ptr failure;
        try {
          head_->Begin(own.encoded);
          head_->Consume(rows.position, rows.rows, rows.data, rows.stream);
          value = Answer(*own.request, own.encoded, head_->Finish());
        } catch (...) {
          failure = std::current_exception();
        }
        answer(i, std::move(value), failure);
        answered[i] = 1;
        return true;
      });
      items.push_back({&session, request.tokens, &sinks[i]});
    }
    std::string error;
    bool ran = false;
    try {
      for (std::size_t i = 0; i < pack.size(); ++i)
        items[i].session->ConfigureVision(
            pack[i].prompt->images.empty() ? nullptr : pack[i].prompt);
      ran = qwen4exp::Session::EncodePack(items, &error);
    } catch (const std::exception&) {
      ran = false;
    }
    for (std::size_t i = 0; i < pack.size(); ++i) {
      if (answered[i] != 0)
        continue;
      if (ran)
        answer(i, {},
               std::make_exception_ptr(std::runtime_error(
                   std::string(kName) + ": " + items[i].error)));
      else
        RunAlone(pack[i], i, answer);
    }
  }

  /// Leaves the tokens between the prompt's head and the state in
  /// `prompt->tokens`, and the images at their positions in the whole prompt.
  void AddImages(std::vector<core::Image> images, vision::Prompt* prompt) {
    const auto& encoder = model_->VisionEncoder();
    const auto start = tokenize_("<|vision_start|>");
    const auto end = tokenize_("<|vision_end|>");
    const auto offset = tokenize_(PromptHead()).size();
    auto& tokens = prompt->tokens;
    crypto::Sha256Hasher identity;
    const auto& encoder_identity = encoder->identity();
    identity.Update(
        {reinterpret_cast<const std::uint8_t*>(encoder_identity.data()),
         encoder_identity.size()});
    for (auto& image : images) {
      tokens.insert(tokens.end(), start.begin(), start.end());
      const vision::ImageGrid grid{
          static_cast<std::uint32_t>(offset + tokens.size()),
          image.height / kPatchPixels, image.width / kPatchPixels};
      const auto count = std::size_t{grid.height} * grid.width;
      if (count > context_ || tokens.size() > context_ - count)
        throw std::invalid_argument("the images exceed the context of " +
                                    std::to_string(context_) + " tokens");
      tokens.insert(tokens.end(), count, vision::kImageToken);
      tokens.insert(tokens.end(), end.begin(), end.end());
      HashNumber(identity, grid.offset);
      HashNumber(identity, grid.height);
      HashNumber(identity, grid.width);
      identity.Update(image.pixels);
      prompt->rope.images.push_back(grid);
      prompt->images.push_back(
          {std::make_shared<const core::Image>(std::move(image)), grid,
           identity.Digest()});
    }
    const auto newline = tokenize_("\n");
    tokens.insert(tokens.end(), newline.begin(), newline.end());
    const auto digest = identity.Finish();
    prompt->cache_identity.assign(digest.begin(), digest.end());
    prompt->encoder_identity = encoder_identity;
  }

  /// Holds the output embeddings that the head reads on the host.
  std::unique_ptr<core::GgufReader> reader_;
  std::shared_ptr<qwen4exp::Model> model_;
  std::unique_ptr<qwen4exp::Session> session_;
  /// Sessions of the further requests of a pack, made when the first pack
  /// needs them.
  std::vector<std::unique_ptr<qwen4exp::Session>> more_;
  std::unique_ptr<JointHead> head_;
  std::uint32_t context_;
  Tokenize tokenize_ = [this](std::string_view text) {
    return model_->tokenizer().Encode(text);
  };
};

}  // namespace

std::unique_ptr<ext::DecisionRunner> CreateRunner(
    const ext::DecisionRunnerOptions& options, std::string* error) {
  const auto fail = [error](const std::string& reason) {
    if (error != nullptr)
      *error = "Failed to load " + std::string(kName) + ": " + reason;
    return nullptr;
  };
  try {
    std::string reason;
    auto reader = core::GgufReader::OpenFile(options.model_root, &reason);
    if (!reader)
      return fail(reason);
    const auto trained =
        reader->GetMetadataUint32("clef2.context_length").value_or(0);
    if (options.maximum_context_tokens == 0 ||
        options.maximum_context_tokens > trained)
      return fail("the context must be between 1 and " +
                  std::to_string(trained) + " tokens");
    const auto context =
        static_cast<std::uint32_t>(options.maximum_context_tokens);
    auto model = qwen4exp::Model::Load(
        options.model_root,
        qwen4exp::ModelOptions{
            .max_context = context,
            .vision_model_path = options.projector_path,
            .companion_bytes = JointHead::DeviceBytes(context),
            .pack_sessions = kPackRequests - 1,
            .pack_context = PackContext(context),
            .traits = &qwen4_35b_a3b::Traits(),
            .ops = &qwen4_35b_a3b::rocm::Ops(),
        },
        nullptr,
        ext::qwen::qwen4exp::CreateGgufWeightSource(
            std::string(kName), std::string(kArchitecture), false),
        &reason);
    if (!model)
      return fail(reason);
    vision::PrepareForServing(model->VisionEncoder());
    auto head = JointHead::Load(*reader, context, &reason);
    if (!head)
      return fail(reason);
    model->PlaceNgramTable(
        gufo::mem::HostFreeFloorBytes() + model->DeferredScratchBytes() +
        model->SessionBytes(core::SessionMode::kAutoregressive, context) +
        (model->CanPack()
             ? (kPackRequests - 1) *
                   model->SessionBytes(core::SessionMode::kAutoregressive,
                                       PackContext(context))
             : 0));
    auto session = model->CreateSession(core::SessionMode::kAutoregressive,
                                        context, &reason);
    if (!session)
      return fail(reason);
    return std::make_unique<Runner>(std::move(reader), std::move(model),
                                    std::move(session), std::move(head),
                                    context);
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

}  // namespace gufo::models::clef_2
