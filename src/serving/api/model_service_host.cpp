#include "src/serving/api/model_service_host.hpp"

#include <chrono>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/serving/embed/cpp/embed_runner.hpp"
#include "src/serving/launch/serve_host/cpp/held_check.hpp"

/// The inputs of one request, and what the runner made of them.
struct GufoApiInputs {
  std::vector<gufo::ext::EmbeddingInput> items;
  gufo::ext::EmbeddingBatch batch;
  gufo::ext::RerankScores scores;
  std::string message;
  std::vector<GufoApiFloats> values;
};

struct GufoApiDecision {
  gufo::json::Value request;
};

namespace gufo::server {
namespace {

using ext::EmbeddingPart;
using ext::EmbeddingRequestOptions;
using ext::EmbeddingStatus;
using ext::RerankInput;
using ext::RerankStatus;

static_assert(GUFO_API_MAX_INPUT_TOKENS == ext::kMaxInputTokens);
static_assert(GUFO_EMBEDDING_MAX_IMAGES == ext::kMaxImages);
static_assert(GUFO_EMBEDDING_MAX_AUDIO == ext::kMaxAudio);
static_assert(GUFO_EMBEDDING_MAX_VIDEOS == ext::kMaxVideos);
static_assert(GUFO_EMBEDDING_MAX_IMAGE_SOFT_TOKENS == ext::kMaxImageSoftTokens);
static_assert(static_cast<unsigned>(EmbeddingPart::Type::kText) ==
              GUFO_API_PART_TEXT);
static_assert(static_cast<unsigned>(EmbeddingPart::Type::kImage) ==
              GUFO_API_PART_IMAGE);
static_assert(static_cast<unsigned>(EmbeddingPart::Type::kAudio) ==
              GUFO_API_PART_AUDIO);
static_assert(static_cast<unsigned>(EmbeddingPart::Type::kVideo) ==
              GUFO_API_PART_VIDEO);

std::uint32_t StatusOf(EmbeddingStatus status) {
  switch (status) {
    case EmbeddingStatus::kOk:
      return GUFO_API_RUN_OK;
    case EmbeddingStatus::kCancelled:
      return GUFO_API_RUN_CANCELLED;
    case EmbeddingStatus::kInputTooLong:
      return GUFO_API_RUN_TOO_LONG;
    case EmbeddingStatus::kInvalidInput:
      return GUFO_API_RUN_INVALID;
    case EmbeddingStatus::kInvalidAudioInput:
      return GUFO_API_RUN_INVALID_AUDIO;
    case EmbeddingStatus::kInvalidVideoInput:
      return GUFO_API_RUN_INVALID_VIDEO;
    case EmbeddingStatus::kFailed:
      return GUFO_API_RUN_FAILED;
    case EmbeddingStatus::kDeviceLost:
      return GUFO_API_RUN_DEVICE_LOST;
  }
  return GUFO_API_RUN_FAILED;
}

std::uint32_t StatusOf(RerankStatus status) {
  switch (status) {
    case RerankStatus::kOk:
      return GUFO_API_RUN_OK;
    case RerankStatus::kCancelled:
      return GUFO_API_RUN_CANCELLED;
    case RerankStatus::kInputTooLong:
      return GUFO_API_RUN_TOO_LONG;
    case RerankStatus::kInvalidInput:
      return GUFO_API_RUN_INVALID;
    case RerankStatus::kUnsupportedInput:
      return GUFO_API_RUN_UNSUPPORTED;
    case RerankStatus::kFailed:
      return GUFO_API_RUN_FAILED;
    case RerankStatus::kDeviceLost:
      return GUFO_API_RUN_DEVICE_LOST;
  }
  return GUFO_API_RUN_FAILED;
}

/// Runs `call`, which allocates; -1 when memory runs out.
template<class F>
int Allocating(const F& call) noexcept {
  try {
    call();
    return 0;
  } catch (...) {
    return -1;
  }
}

/// The parts that both kinds of model share.
GufoApiModelRunner CommonRunner(void* runner, std::string_view backend) {
  GufoApiModelRunner host{};
  host.context = runner;
  host.backend = Slice(backend);
  host.inputs_new = [](std::size_t expected) noexcept -> GufoApiInputs* {
    try {
      auto inputs = std::make_unique<GufoApiInputs>();
      inputs->items.reserve(expected);
      return inputs.release();
    } catch (...) {
      return nullptr;
    }
  };
  host.inputs_free = [](GufoApiInputs* inputs) noexcept { delete inputs; };
  host.add_input = [](GufoApiInputs* inputs) noexcept -> int {
    return Allocating([&] { inputs->items.emplace_back(); });
  };
  host.add_part = [](GufoApiInputs* inputs, std::uint32_t kind,
                     GufoHttpSliceView prefix,
                     GufoHttpSliceView value) noexcept -> int {
    return Allocating([&] {
      std::string text;
      text.reserve(prefix.len + value.len);
      text += Text(prefix);
      text += Text(value);
      inputs->items.back().content.push_back(
          {static_cast<EmbeddingPart::Type>(kind), std::move(text)});
    });
  };
  return host;
}

}  // namespace

std::function<bool()> Cancellation(GufoApiCancel cancel) {
  return HeldCheck(cancel);
}

GufoEmbeddingOptions EmbeddingDefaults() {
  const EmbeddingRequestOptions defaults;
  return {
      .native = 0,
      .base64 = 0,
      .truncate = defaults.truncate,
      .video_timestamps = defaults.video.timestamps,
      .video_truncate_overflow = defaults.video.truncate_overflow,
      .image_soft_tokens = defaults.image_soft_tokens,
      .video_max_soft_tokens = defaults.video.max_soft_tokens,
      .dimensions = 0,
      .video_max_frames = defaults.video.max_frames,
      .video_fps = defaults.video.fps,
  };
}

GufoApiModelRunner EmbeddingHost(ext::EmbeddingRunner* runner,
                                 std::string_view backend) {
  auto host = CommonRunner(runner, backend);
  host.embed = [](void* context, GufoApiInputs* inputs,
                  const GufoEmbeddingOptions* decoded, GufoApiCancel cancel,
                  GufoApiReport* report, GufoHttpBytesSink error,
                  void* out) noexcept -> int {
    auto& runner = *static_cast<ext::EmbeddingRunner*>(context);
    return Ask(error, out, [&] {
      EmbeddingRequestOptions options;
      options.truncate = decoded->truncate != 0;
      options.image_soft_tokens = decoded->image_soft_tokens;
      options.video = {
          .fps = decoded->video_fps,
          .max_frames = static_cast<std::size_t>(decoded->video_max_frames),
          .timestamps = decoded->video_timestamps != 0,
          .truncate_overflow = decoded->video_truncate_overflow != 0,
          .max_soft_tokens = decoded->video_max_soft_tokens,
      };
      auto& batch = inputs->batch;
      const auto status =
          runner.EmbedInputs(inputs->items, Cancellation(cancel), &batch,
                             &inputs->message, options);
      inputs->values.reserve(batch.embeddings.size());
      for (const auto& embedding : batch.embeddings)
        inputs->values.push_back({embedding.data(), embedding.size()});
      *report = {
          .status = StatusOf(status),
          .device_lost = runner.device_lost(),
          .queue_ms = batch.queue_ms,
          .failed_index = batch.failed_index,
          .message = Slice(inputs->message),
          .values = inputs->values.data(),
          .values_len = inputs->values.size(),
          .token_counts = batch.token_counts.data(),
          .token_counts_len = batch.token_counts.size(),
      };
      return 1;
    });
  };
  return host;
}

GufoApiModelRunner RerankHost(ext::RerankRunner* runner,
                              std::string_view backend) {
  auto host = CommonRunner(runner, backend);
  host.rerank = [](void* context, GufoApiInputs* inputs,
                   GufoHttpSliceView instruction, bool truncate,
                   GufoApiCancel cancel, GufoApiReport* report,
                   GufoHttpBytesSink error, void* out) noexcept -> int {
    auto& runner = *static_cast<ext::RerankRunner*>(context);
    return Ask(error, out, [&] {
      std::vector<RerankInput> items;
      items.reserve(inputs->items.size());
      for (auto& input : inputs->items)
        items.push_back({std::move(input.content)});
      auto& scores = inputs->scores;
      const auto status = runner.Rerank(
          items.at(0), std::span<const RerankInput>(items).subspan(1),
          Cancellation(cancel), &scores, &inputs->message,
          {.instruction = std::string(Text(instruction)),
           .truncate = truncate});
      inputs->values = {{scores.scores.data(), scores.scores.size()}};
      *report = {
          .status = StatusOf(status),
          .device_lost = runner.device_lost(),
          .queue_ms = -1.0,
          .failed_index = scores.failed_index,
          .message = Slice(inputs->message),
          .values = inputs->values.data(),
          .values_len = inputs->values.size(),
          .token_counts = scores.token_counts.data(),
          .token_counts_len = scores.token_counts.size(),
      };
      return 1;
    });
  };
  return host;
}

GufoApiDecisionRunner DecisionHost(ext::DecisionRunner* runner) {
  GufoApiDecisionRunner host{};
  host.context = runner;
  const auto media = runner->Media();
  host.images = media.images;
  host.audio = media.audio;
  host.parse = [](GufoHttpSliceView body, GufoApiDecision** request,
                  GufoHttpBytesSink error, void* out) noexcept -> int {
    return Ask(error, out, [&] {
      *request = new GufoApiDecision{json::parse(Text(body))};
      return 1;
    });
  };
  host.free = [](GufoApiDecision* request) noexcept { delete request; };
  host.model = [](const GufoApiDecision* request,
                  GufoHttpSliceView* name) noexcept -> int {
    const auto* model = request->request.find("model");
    if (model == nullptr)
      return 0;
    if (!model->is_string())
      return -1;
    *name = Slice(model->str());
    return 1;
  };
  host.decide = [](void* context, const GufoApiDecision* request,
                   GufoHttpSliceView model, GufoApiCancel cancel,
                   double* milliseconds, GufoHttpBytesSink reply,
                   GufoHttpBytesSink error, void* out) noexcept -> int {
    auto& runner = *static_cast<ext::DecisionRunner*>(context);
    return Ask(error, out, [&] {
      try {
        const auto begin = std::chrono::steady_clock::now();
        auto result =
            runner.DecideCancellable(request->request, Cancellation(cancel));
        if (milliseconds != nullptr)
          *milliseconds = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - begin)
                              .count();
        if (model.len != 0)
          result["model"] = std::string(Text(model));
        Pass(reply, out, result.dump());
        return GUFO_API_DECIDE_ANSWERED;
      } catch (const ext::DecisionInputTooLongError& e) {
        Pass(reply, out, e.what());
        return GUFO_API_DECIDE_INPUT_TOO_LONG;
      } catch (const ext::DecisionCancelledError& e) {
        Pass(reply, out, e.what());
        return GUFO_API_DECIDE_CANCELLED;
      } catch (const std::invalid_argument& e) {
        Pass(reply, out, e.what());
        return GUFO_API_DECIDE_INVALID_REQUEST;
      } catch (const std::exception& e) {
        Pass(reply, out, e.what());
        return GUFO_API_DECIDE_FAILED;
      }
    });
  };
  host.max_batch = runner->MaxBatch();
  host.decide_batch = [](void* context, const GufoApiDecision* const* requests,
                         std::size_t count, GufoHttpSliceView model,
                         GufoApiDecisionSink sink,
                         void* answered) noexcept -> std::size_t {
    std::vector<char> done;
    const auto reply = [&](std::size_t index, int outcome,
                           std::string_view text) {
      if (index < done.size() && std::exchange(done[index], 1) == 0)
        sink(answered, index, outcome,
             reinterpret_cast<const std::uint8_t*>(text.data()), text.size());
    };
    const auto refuse = [&](std::size_t index, const std::exception_ptr& why) {
      try {
        std::rethrow_exception(why);
      } catch (const ext::DecisionInputTooLongError& e) {
        reply(index, GUFO_API_DECIDE_INPUT_TOO_LONG, e.what());
      } catch (const ext::DecisionCancelledError& e) {
        reply(index, GUFO_API_DECIDE_CANCELLED, e.what());
      } catch (const std::invalid_argument& e) {
        reply(index, GUFO_API_DECIDE_INVALID_REQUEST, e.what());
      } catch (const std::exception& e) {
        reply(index, GUFO_API_DECIDE_FAILED, e.what());
      } catch (...) {
        reply(index, GUFO_API_DECIDE_FAILED, "unknown failure");
      }
    };
    try {
      done.resize(count);
      std::vector<const json::Value*> values;
      for (std::size_t i = 0; i < count; ++i)
        values.push_back(&requests[i]->request);
      return static_cast<ext::DecisionRunner*>(context)->DecideBatch(
          values, [&](std::size_t index, json::Value answer,
                      const std::exception_ptr& failure) {
            if (failure) {
              refuse(index, failure);
              return;
            }
            if (model.len != 0)
              answer["model"] = std::string(Text(model));
            reply(index, GUFO_API_DECIDE_ANSWERED, answer.dump());
          });
    } catch (...) {
      const auto why = std::current_exception();
      for (std::size_t i = 0; i < done.size(); ++i)
        refuse(i, why);
    }
    return count;
  };
  return host;
}

}  // namespace gufo::server
