#include "src/models/qwen3_asr/hip/transcription_runtime.hpp"

#include <utility>

#if defined(ENGINE_ENABLE_HIP)

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <future>
#include <gufo/ext/cancellable_gate.hpp>
#include <gufo/ext/experimental/buffer_sink.hpp>
#include <gufo/ext/host.hpp>
#include <gufo/ext/memory_need.hpp>
#include <gufo/ext/utf8.hpp>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "src/models/qwen3_asr/audio.hpp"
#include "src/models/qwen3_asr/config.hpp"
#include "src/models/qwen3_asr/hip/audio_encoder_runtime.hpp"
#include "src/models/qwen3_asr/hip/text_decoder_runtime.hpp"
#include "src/models/qwen3_asr/live_text.hpp"
#include "src/models/qwen3_asr/npu/runtime.hpp"
#include "src/models/qwen3_asr/prompt.hpp"
#include "src/models/qwen3_asr/tokenizer.hpp"

namespace gufo::models::qwen3_asr::hip {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::uint32_t kEndOfTextToken = 151643;
constexpr std::uint32_t kImEndToken = 151645;
/// Passes that round differently move the logits much less than this.
constexpr float kSureLead = 2.0F;
constexpr std::size_t kLiveMinInitialSamples16k = 8000U;
constexpr std::size_t kLiveStepSamples16k = 9600U;
// Waveform bytes that concurrent requests may hold while they wait for and use
// decode slots. Each request's log-mel features stay below its waveform (128
// floats per 160 samples), so the cap also bounds their mel buffers. A request
// reserves once, before its first wave, so a request that already streams text
// never fails because peers arrived; live pieces are bounded by
// kMaxLiveSessions instead.
constexpr std::size_t kMaxQueuedAudioBytes = 256U << 20U;

bool IsStopToken(std::uint32_t token) {
  return token == kEndOfTextToken || token == kImEndToken;
}

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

double Milliseconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

std::string Lower(std::string_view value) {
  std::string result(value);
  std::ranges::transform(result, result.begin(), [](unsigned char character) {
    return static_cast<char>(std::tolower(character));
  });
  return result;
}

std::optional<std::string> NormalizeLanguage(
    const std::optional<std::string>& requested,
    const std::vector<std::string>& supported) {
  if (!requested.has_value() || requested->empty() ||
      Lower(*requested) == "auto") {
    return std::nullopt;
  }
  const std::string lower = Lower(*requested);
  static constexpr std::pair<std::string_view, std::string_view> kIsoNames[] = {
      {"zh", "Chinese"},   {"en", "English"},    {"yue", "Cantonese"},
      {"ar", "Arabic"},    {"de", "German"},     {"fr", "French"},
      {"es", "Spanish"},   {"pt", "Portuguese"}, {"id", "Indonesian"},
      {"it", "Italian"},   {"ko", "Korean"},     {"ru", "Russian"},
      {"th", "Thai"},      {"vi", "Vietnamese"}, {"ja", "Japanese"},
      {"tr", "Turkish"},   {"hi", "Hindi"},      {"ms", "Malay"},
      {"nl", "Dutch"},     {"sv", "Swedish"},    {"da", "Danish"},
      {"fi", "Finnish"},   {"pl", "Polish"},     {"cs", "Czech"},
      {"fil", "Filipino"}, {"fa", "Persian"},    {"el", "Greek"},
      {"ro", "Romanian"},  {"hu", "Hungarian"},  {"mk", "Macedonian"},
  };
  for (const auto& [code, name] : kIsoNames) {
    if (lower == code) {
      return std::string(name);
    }
  }
  for (const std::string& language : supported) {
    if (lower == Lower(language)) {
      return language;
    }
  }
  throw std::invalid_argument("Qwen3-ASR language is unsupported: " +
                              *requested);
}

void CheckCancellation(const CancellationCheck& is_cancelled) {
  if (is_cancelled && is_cancelled()) {
    throw std::runtime_error("Qwen3-ASR transcription cancelled");
  }
}

/// Shared synchronization primitive between a caller wave and the GPU worker.
/// Held by shared_ptr so early caller cancellation can never leave dangling
/// references in the worker thread.
struct WaveSync {
  std::mutex mutex;
  std::condition_variable cv;
};

/// How drafting went for one request or live session: one log line at its end,
/// however often the GPU held back workgroups.
struct DraftReport {
  std::atomic<std::uint32_t> stops{0U};
  std::atomic<bool> gave_up{false};
  /// Why it gave up; written once, by the worker.
  std::string error;

  DraftReport() = default;
  DraftReport(const DraftReport&) = delete;
  DraftReport& operator=(const DraftReport&) = delete;
  ~DraftReport() {
    if (gave_up) {
      ext::Host{}.Log(ext::LogLevel::kWarn, "asr",
                      "drafting gave up after " + std::to_string(stops) +
                          " stops, decoded without it: " + error);
    } else if (stops != 0U) {
      ext::Host{}.Log(ext::LogLevel::kInfo, "asr",
                      "drafting continued after " + std::to_string(stops) +
                          " stops: the GPU held back workgroups");
    }
  }
};

struct ChunkJob {
  LogMelFeatures features;
  std::size_t mel_frames{0U};
  double feature_ms{0.0};
  std::vector<std::uint32_t> prompt;
  std::size_t expected_audio_tokens{0U};
  std::size_t max_new_tokens{0U};
  std::vector<std::uint32_t> draft_ids;
  /// Whether the transcript opens with the language the model hears.
  bool names_language{false};

  Clock::time_point submitted_at;
  bool notify_on_token{false};
  std::atomic<bool> cancel_requested{false};
  std::shared_ptr<WaveSync> sync;
  std::shared_ptr<DraftReport> drafting;

  // Guarded by sync->mutex.
  std::vector<std::uint32_t> generated_ids;
  /// What `generated_ids` is sure to start with, for a client that streams.
  std::vector<std::uint32_t> expected_ids;
  std::size_t audio_tokens{0U};
  double encoder_ms{0.0};
  bool started{false};
  Clock::time_point started_at;
  Clock::time_point decode_started_at;
  Clock::time_point finished_at;
  bool finished{false};
  bool ok{false};
  std::string error;
};

/// GPU memory the process holds at ready beside the counted buffers: the
/// runtime's queues, kernel code and pools (measured).
constexpr std::uint64_t kRuntimeBytes = std::uint64_t{363} << 20;

/// Reports what the load will hold. The audio tower's scratch comes with the
/// requests and grows with them, so it is not part of the need. Files that
/// cannot be read are left to the load, which gives the reason.
void AnnounceNeed(const std::string& root, std::size_t token_capacity) {
  gufo::hip::LoadCount count;
  if (!AudioEncoderHipRuntime::Count(root, count) ||
      !TextDecoderHipRuntime::Count(root, token_capacity, count)) {
    return;
  }
  gufo::ext::AnnounceNeed(
      {.weight_bytes = count.weights.bytes(),
       .buffer_bytes = count.buffers.bytes() + kRuntimeBytes,
       .state_bytes = count.state.bytes(),
       .error_bytes = gufo::ext::kCountedNeedErrorBytes});
}

}  // namespace

struct TranscriptionHipRuntime::Impl {
  Impl(std::string model_root, std::size_t token_capacity, bool use_npu)
      : frontend_gate(use_npu ? 2U : 4U) {
    if (token_capacity < 32U) {
      throw std::invalid_argument(
          "Qwen3-ASR context capacity must be at least 32 tokens");
    }
    const std::optional<ModelConfig> loaded_config =
        LoadModelConfigFromPath(model_root);
    if (!loaded_config.has_value() || !IsSupportedModelConfig(*loaded_config)) {
      throw std::invalid_argument(
          "Qwen3-ASR runtime requires the supported 1.7B checkpoint");
    }
    config = *loaded_config;
    root = std::move(model_root);
    maximum_context_tokens = token_capacity;
    if (use_npu) {
      LoadTokenizer();
      std::shared_ptr<npu::Runtime> runtime =
          npu::Runtime::Create(root, token_capacity);
      maximum_prompt_tokens = runtime->PromptRows();
      audio_encoder = runtime;
      text_decoder = std::move(runtime);
      worker_thread = std::thread([this] { WorkerLoop(); });
      return;
    }

    AnnounceNeed(root, token_capacity);
    auto audio_future = std::async(std::launch::async, [model_root = root] {
      std::string error;
      auto runtime = AudioEncoderHipRuntime::Create(model_root, &error);
      return std::pair(std::move(runtime), std::move(error));
    });
    auto text_future =
        std::async(std::launch::async, [model_root = root, token_capacity] {
          std::string error;
          auto runtime =
              TextDecoderHipRuntime::Create(model_root, token_capacity, &error);
          return std::pair(std::move(runtime), std::move(error));
        });

    LoadTokenizer();
    auto [loaded_audio, audio_error] = audio_future.get();
    if (loaded_audio == nullptr) {
      throw std::runtime_error(audio_error);
    }
    auto [loaded_text, text_error] = text_future.get();
    if (loaded_text == nullptr) {
      throw std::runtime_error(text_error);
    }
    audio_encoder = std::move(loaded_audio);
    text_decoder = std::move(loaded_text);
    worker_thread = std::thread([this] { WorkerLoop(); });
  }

  void LoadTokenizer() {
    std::string error;
    if (!Tokenizer::Load(root, &tokenizer, &error)) {
      throw std::runtime_error(error);
    }
    transcript_header = tokenizer.Encode("language English<asr_text>");
  }

  ~Impl() {
    if (worker_thread.joinable()) {
      {
        const std::lock_guard lock(worker_mutex);
        stopping = true;
      }
      worker_cv.notify_all();
      worker_thread.join();
    }
  }

  /// RAII reservation against `kMaxQueuedAudioBytes` so concurrent queued
  /// waveforms and their mel buffers cannot grow without bound. A single
  /// lone caller (`current == 0`) is always admitted so valid large recordings
  /// never fail on their own.
  class AudioMemoryLease {
  public:
    AudioMemoryLease() = default;
    AudioMemoryLease(Impl* owner, std::size_t bytes)
        : owner_(owner), bytes_(bytes) {}
    ~AudioMemoryLease() { Release(); }
    AudioMemoryLease(const AudioMemoryLease&) = delete;
    AudioMemoryLease& operator=(const AudioMemoryLease&) = delete;
    AudioMemoryLease(AudioMemoryLease&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)),
          bytes_(std::exchange(other.bytes_, 0U)) {}
    AudioMemoryLease& operator=(AudioMemoryLease&& other) noexcept {
      if (this != &other) {
        Release();
        owner_ = std::exchange(other.owner_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0U);
      }
      return *this;
    }

  private:
    void Release() noexcept {
      if (owner_ != nullptr && bytes_ != 0U) {
        owner_->queued_audio_bytes.fetch_sub(bytes_, std::memory_order_acq_rel);
        owner_ = nullptr;
        bytes_ = 0U;
      }
    }

    Impl* owner_{nullptr};
    std::size_t bytes_{0U};
  };

  AudioMemoryLease ReserveAudioMemory(std::size_t bytes) {
    if (bytes == 0U) {
      return {};
    }
    std::size_t current = queued_audio_bytes.load(std::memory_order_acquire);
    for (;;) {
      if (current != 0U && (bytes > kMaxQueuedAudioBytes ||
                            current > kMaxQueuedAudioBytes - bytes)) {
        throw std::runtime_error(
            "Qwen3-ASR queued audio memory limit exceeded");
      }
      if (queued_audio_bytes.compare_exchange_weak(current, current + bytes,
                                                   std::memory_order_acq_rel,
                                                   std::memory_order_acquire)) {
        return AudioMemoryLease(this, bytes);
      }
    }
  }

  bool TryAcquireLiveSession() noexcept {
    std::size_t current = active_live_sessions.load(std::memory_order_acquire);
    while (current < TranscriptionHipRuntime::kMaxLiveSessions) {
      if (active_live_sessions.compare_exchange_weak(
              current, current + 1U, std::memory_order_acq_rel,
              std::memory_order_acquire)) {
        return true;
      }
    }
    return false;
  }

  void ReleaseLiveSession() noexcept {
    const std::size_t prev =
        active_live_sessions.fetch_sub(1U, std::memory_order_acq_rel);
    if (prev == 1U) {
      worker_cv.notify_one();
    }
  }

  void RecordDecodeBatchSize(std::size_t batch_size) noexcept {
    std::size_t current = peak_decode_batch.load(std::memory_order_relaxed);
    while (batch_size > current &&
           !peak_decode_batch.compare_exchange_weak(
               current, batch_size, std::memory_order_relaxed,
               std::memory_order_relaxed)) {
    }
  }

  /// Audio tokens of a piece whose prompt has `overhead` others and whose
  /// transcript may take `output`; these fit the context.
  std::size_t AudioBudget(std::size_t overhead, std::size_t output) const {
    const std::size_t room = maximum_context_tokens - overhead - output;
    return overhead < maximum_prompt_tokens
               ? std::min(room, maximum_prompt_tokens - overhead)
               : room;
  }

  std::vector<std::uint32_t> BuildPromptLocked(
      const std::string& context, const std::optional<std::string>& language,
      std::size_t audio_tokens) {
    const std::lock_guard lock(tokenizer_mutex);
    return BuildPrompt(tokenizer,
                       PromptOptions{.context = context,
                                     .language = language,
                                     .audio_embedding_tokens = audio_tokens});
  }

  std::string DecodeTokensLocked(std::span<const std::uint32_t> ids) {
    const std::lock_guard lock(tokenizer_mutex);
    return tokenizer.Decode(ids, true);
  }

  void Enqueue(const std::shared_ptr<ChunkJob>& job) {
    job->submitted_at = Clock::now();
    {
      const std::lock_guard lock(worker_mutex);
      pending_jobs.push_back(job);
    }
    worker_cv.notify_one();
  }

  void CancelWave(const std::vector<std::shared_ptr<ChunkJob>>& jobs) {
    for (const auto& job : jobs) {
      job->cancel_requested.store(true, std::memory_order_release);
    }
    std::vector<std::shared_ptr<ChunkJob>> dequeued;
    {
      const std::lock_guard lock(worker_mutex);
      for (const auto& job : jobs) {
        const auto found =
            std::find(pending_jobs.begin(), pending_jobs.end(), job);
        if (found != pending_jobs.end()) {
          dequeued.push_back(std::move(*found));
          pending_jobs.erase(found);
        }
      }
    }
    for (const auto& job : dequeued) {
      FinishJob(job, false, "Qwen3-ASR transcription cancelled");
    }
    worker_cv.notify_one();
  }

  static void FinishJob(const std::shared_ptr<ChunkJob>& job, bool ok,
                        std::string error_message) {
    {
      const std::lock_guard lock(job->sync->mutex);
      job->finished = true;
      job->ok = ok;
      job->finished_at = Clock::now();
      if (!ok) {
        job->error = std::move(error_message);
      }
    }
    job->sync->cv.notify_one();
  }

  /// Remembers how a transcript with speech opened, once its text begins.
  void LearnTranscriptHeader(std::span<const std::uint32_t> ids) {
    const auto opening =
        ids.first(std::min(ids.size(), TextDecoder::kMaxBatchSlots));
    const auto end = std::ranges::find(opening, transcript_header.back());
    if (end != opening.end() && end + 1 != opening.end() &&
        !IsStopToken(end[1])) {
      transcript_header.assign(opening.begin(), end + 1);
    }
  }

  struct ActiveSlot {
    std::shared_ptr<ChunkJob> job;
    std::uint32_t last_token{0U};
    /// The tokens expected after `last_token`.
    std::vector<std::uint32_t> drafts;
  };

  /// Records how the last `Draft` for `slot` went. One that gave up is not
  /// tried again for that request.
  /// `error` is why it failed.
  void ReportDraft(const ActiveSlot& slot, bool ok, const std::string& error) {
    if (slot.job == nullptr || slot.job->drafting == nullptr) {
      return;
    }
    slot.job->drafting->stops += text_decoder->DraftStops();
    if (!ok && !slot.job->drafting->gave_up) {
      slot.job->drafting->error = error;
      slot.job->drafting->gave_up = true;
    }
  }

  static bool MayDraft(const ActiveSlot& slot) {
    return slot.job != nullptr &&
           (slot.job->drafting == nullptr || !slot.job->drafting->gave_up);
  }

  /// `TextDecoderHipRuntime::Draft`, counted.
  bool RunDraft(std::span<const std::size_t> slots,
                std::span<const std::uint32_t> inputs, std::size_t count,
                std::span<std::uint32_t> drafts, std::span<std::size_t> lengths,
                std::string* error) {
    const bool ok =
        text_decoder->Draft(slots, inputs, count, drafts, lengths, error);
    draft_stops += text_decoder->DraftStops();
    draft_failures += ok ? 0U : 1U;
    return ok;
  }

  /// Guesses tokens for the slots that have none to check, sharing the rows a
  /// decode step has left. Without them the step just decodes one token.
  void DraftTokens(std::span<ActiveSlot> active, std::size_t active_count) {
    constexpr std::size_t kRows = TextDecoder::kMaxRows;
    const std::size_t count = text_decoder->RowsPerStep() / active_count - 1U;
    if (count == 0U || !text_decoder->CanDraft()) {
      return;
    }
    std::array<std::size_t, kRows> slots{};
    std::array<std::uint32_t, kRows> inputs{};
    std::array<std::uint32_t, kRows> drafts{};
    std::array<std::size_t, kRows> lengths{};
    std::size_t drafted = 0U;
    for (std::size_t slot = 0U; slot < active.size(); ++slot) {
      const ActiveSlot& entry = active[slot];
      if (MayDraft(entry) && entry.drafts.empty() &&
          text_decoder->ReserveDecodeSlot(slot, count + 1U)) {
        slots[drafted] = slot;
        inputs[drafted] = entry.last_token;
        ++drafted;
      }
    }
    if (drafted == 0U) {
      return;
    }
    std::string error;
    const bool ok = RunDraft(std::span(slots).first(drafted),
                             std::span(inputs).first(drafted), count,
                             std::span(drafts).first(drafted * count),
                             std::span(lengths).first(drafted), &error);
    for (std::size_t i = 0U; i < drafted; ++i) {
      ReportDraft(active[slots[i]], ok, error);
    }
    if (!ok) {
      return;
    }
    for (std::size_t i = 0U; i < drafted; ++i) {
      const auto tokens = std::span(drafts).subspan(i * count, lengths[i]);
      // What follows a stop token is never output.
      active[slots[i]].drafts.assign(tokens.begin(),
                                     std::ranges::find_if(tokens, IsStopToken));
    }
  }

  /// Adds drafts for the tokens after `drafts` of an admitted `slot`, whose KV
  /// cache already has the rows of all of these but the last.
  void ExtendDrafts(std::size_t slot, const ActiveSlot& entry,
                    std::size_t active_count,
                    std::vector<std::uint32_t>* drafts) {
    const std::size_t rows = text_decoder->RowsPerStep() / active_count - 1U;
    if (drafts->empty() || drafts->size() >= rows ||
        !text_decoder->CanDraft() || !MayDraft(entry)) {
      return;
    }
    const std::uint32_t input = drafts->back();
    std::vector<std::uint32_t> more(rows - drafts->size());
    std::size_t length = 0U;
    if (!text_decoder->ReserveDecodeSlot(slot, more.size())) {
      return;
    }
    std::string error;
    const bool ok = RunDraft(std::span(&slot, 1U), std::span(&input, 1U),
                             more.size(), more, std::span(&length, 1U), &error);
    ReportDraft(entry, ok, error);
    if (ok) {
      more.resize(length);
      drafts->insert(drafts->end(), more.begin(),
                     std::ranges::find_if(more, IsStopToken));
    }
  }

  /// Runs the batch loop. Any exception that escapes (for example an allocation
  /// failure) fails all currently held jobs, releases extra GPU buffers, and
  /// restarts cleanly instead of terminating the process.
  void WorkerLoop() {
    std::array<ActiveSlot, TextDecoder::kMaxBatchSlots> active{};
    std::size_t active_count = 0U;
    for (;;) {
      std::string failure;
      try {
        RunWorkerBatches(&active, &active_count);
        return;
      } catch (const std::exception& exception) {
        failure = exception.what();
      } catch (...) {
        failure = "Qwen3-ASR batch worker failed";
      }
      for (auto& entry : active) {
        if (entry.job != nullptr) {
          FinishJob(entry.job, false, failure);
          entry = {};
        }
      }
      active_count = 0U;
      try {
        text_decoder->ReleaseExtraSlots();
      } catch (...) {
        // The device failed: leave the slots for the next idle release, and
        // keep the worker alive to fail the requests that follow.
      }
    }
  }

  void RunWorkerBatches(
      std::array<ActiveSlot, TextDecoder::kMaxBatchSlots>* active_ptr,
      std::size_t* active_count_ptr) {
    auto& active = *active_ptr;
    auto& active_count = *active_count_ptr;
    const std::size_t vocab_size = text_decoder->VocabSize();

    // Enough for most of the short requests to finish.
    constexpr std::size_t kStepsBetweenPieces = 8U;
    std::size_t steps_since_admission = 0U;
    const auto drafts_of = [&](const ChunkJob& job) {
      // The pass over the prompt also takes the header the transcript likely
      // opens with. That guesses the first of the text; the rows of a decode
      // step, unless this pass rounds like them, then check all of it.
      return std::span<const std::uint32_t>(
          job.draft_ids.empty() && job.names_language ? transcript_header
                                                      : job.draft_ids);
    };
    // The pending job to admit next, if any. Needs `worker_mutex`.
    const auto next_job = [&] {
      if (active_count == text_decoder->SlotCount()) {
        return pending_jobs.end();
      }
      const auto pieces = [&](const std::shared_ptr<ChunkJob>& job) {
        return static_cast<std::size_t>(
            std::ranges::count_if(active, [&](const ActiveSlot& entry) {
              return entry.job != nullptr && entry.job->sync == job->sync;
            }));
      };
      // A request without a piece in a slot goes before the further pieces of
      // a recording, whose prompts take long: they come one at a time while
      // another request decodes.
      const auto next = std::ranges::find(pending_jobs, 0U, pieces);
      if (next == pending_jobs.end() && !pending_jobs.empty() &&
          (pieces(pending_jobs.front()) == active_count ||
           steps_since_admission >= kStepsBetweenPieces)) {
        return pending_jobs.begin();
      }
      return next;
    };
    // Admits the next job, and those after it that the decoder takes together
    // with it. Whether it does must not change any result: on the GPU, several
    // prompts in one pass change the GEMM shapes and with them the rounding.
    auto admit_next = [&]() {
      std::array<std::size_t, TextDecoder::kMaxBatchSlots> slots{};
      std::array<std::size_t, TextDecoder::kMaxBatchSlots> tokens{};
      std::size_t count = 0U;
      {
        const std::lock_guard lock(worker_mutex);
        for (auto next = next_job(); next != pending_jobs.end();
             next = next_job()) {
          tokens[count] = (*next)->prompt.size() + drafts_of(**next).size();
          if (count > 0U && text_decoder->PrefillsTogether(
                                std::span(tokens).first(count + 1U)) <= count) {
            break;
          }
          const auto free_slot =
              std::ranges::find(active, nullptr, &ActiveSlot::job);
          slots[count++] = static_cast<std::size_t>(free_slot - active.begin());
          free_slot->job = std::move(*next);
          pending_jobs.erase(next);
          ++active_count;
          steps_since_admission = 0U;
        }
      }
      if (count == 0U) {
        return false;
      }
      const auto fail = [&](std::size_t slot, std::string message) {
        FinishJob(active[slot].job, false, std::move(message));
        active[slot] = {};
        --active_count;
      };

      std::vector<TextDecoder::PrefillRequest> requests;
      std::vector<AudioEncoderDeviceOutput> encoded(count);
      std::vector<double> encoder_ms;
      for (std::size_t i = 0U; i < count; ++i) {
        const std::size_t slot = slots[i];
        ChunkJob& job = *active[slot].job;
        const auto cancelled = [&job] {
          return job.cancel_requested.load(std::memory_order_acquire);
        };
        if (cancelled()) {
          fail(slot, "Qwen3-ASR transcription cancelled");
          continue;
        }
        const Clock::time_point begin = Clock::now();
        {
          const std::lock_guard lock(job.sync->mutex);
          job.started = true;
          job.started_at = begin;
        }
        std::string error;
        if (!audio_encoder->EncodeDevice(job.features, &encoded[i], &error,
                                         cancelled)) {
          fail(slot, std::move(error));
        } else if (encoded[i].tokens != job.expected_audio_tokens) {
          fail(slot, "Qwen3-ASR audio frontend token count is inconsistent");
        } else if (cancelled()) {
          fail(slot, "Qwen3-ASR transcription cancelled");
        } else {
          job.features = {};
          encoder_ms.push_back(Milliseconds(begin, Clock::now()));
          requests.push_back({.slot = slot,
                              .prompt_ids = job.prompt,
                              .audio_embeddings_device = encoded[i].values,
                              .audio_tokens = encoded[i].tokens,
                              .draft_ids = drafts_of(job)});
        }
      }
      if (requests.empty()) {
        return true;
      }
      const Clock::time_point decode_begin = Clock::now();
      text_decoder->PrefillTogether(requests, [&] {
        return std::ranges::all_of(requests, [&](const auto& request) {
          return active[request.slot].job->cancel_requested.load(
              std::memory_order_acquire);
        });
      });
      for (std::size_t i = 0U; i < requests.size(); ++i) {
        auto& request = requests[i];
        const std::size_t slot = request.slot;
        if (!request.ok) {
          fail(slot, std::move(request.error));
          continue;
        }
        const std::shared_ptr<ChunkJob> job = active[slot].job;
        const auto& verified = request.result;
        std::vector<std::uint32_t> initial_tokens(
            request.draft_ids.begin(),
            request.draft_ids.begin() +
                static_cast<std::ptrdiff_t>(verified.accepted));
        initial_tokens.push_back(verified.next_token);
        std::vector<std::uint32_t> guessed;
        const bool check =
            job->draft_ids.empty() && job->names_language && !verified.settled;
        if (check) {
          guessed.assign(initial_tokens.begin() + 1, initial_tokens.end());
          initial_tokens.resize(1U);
          if (!guessed.empty() && IsStopToken(guessed.back())) {
            guessed.pop_back();
          }
        }
        initial_tokens.resize(
            std::min(initial_tokens.size(), job->max_new_tokens));
        const std::uint32_t last_token = initial_tokens.back();
        const bool done = IsStopToken(last_token) ||
                          initial_tokens.size() >= job->max_new_tokens;
        {
          const std::lock_guard lock(job->sync->mutex);
          job->audio_tokens = request.audio_tokens;
          job->encoder_ms = encoder_ms[i];
          job->decode_started_at = decode_begin;
          job->generated_ids.insert(job->generated_ids.end(),
                                    initial_tokens.begin(),
                                    initial_tokens.end());
          if (!guessed.empty() && verified.lead >= kSureLead) {
            job->expected_ids = job->generated_ids;
            job->expected_ids.insert(
                job->expected_ids.end(), guessed.begin(),
                guessed.begin() +
                    static_cast<std::ptrdiff_t>(
                        std::min(guessed.size(), job->max_new_tokens - 1U)));
          }
          if (done) {
            job->finished = true;
            job->ok = true;
            job->finished_at = Clock::now();
          }
        }
        if (done || job->notify_on_token) {
          job->sync->cv.notify_one();
        }
        if (done) {
          active[slot] = {};
          --active_count;
        } else {
          active[slot].last_token = last_token;
          if (check) {
            if (guessed.size() == verified.accepted) {
              ExtendDrafts(slot, active[slot], active_count, &guessed);
            }
            text_decoder->RewindSlot(slot, verified.accepted);
          }
          active[slot].drafts = std::move(guessed);
        }
      }
      return true;
    };

    for (;;) {
      if (active_count == 0U) {
        bool idle = false;
        {
          const std::lock_guard lock(worker_mutex);
          idle = pending_jobs.empty() && !stopping;
        }
        if (idle) {
          text_decoder->ReleaseExtraSlots(
              active_live_sessions.load(std::memory_order_acquire) == 0U);
        }
      }
      {
        std::unique_lock lock(worker_mutex);
        worker_cv.wait(lock, [&] {
          return stopping || !pending_jobs.empty() || active_count > 0U;
        });
        if (stopping && pending_jobs.empty() && active_count == 0U) {
          break;
        }
      }

      // Admit pending jobs into free slots, so that they decode together. While
      // a client streams, a decode step follows every prompt: its text does not
      // wait for those of the others.
      while (admit_next() &&
             std::ranges::none_of(active, [](const ActiveSlot& entry) {
               return entry.job != nullptr && entry.job->notify_on_token;
             })) {
      }

      if (active_count == 0U) {
        continue;
      }

      std::array<std::size_t, TextDecoder::kMaxRows> step_slots{};
      std::array<std::uint32_t, TextDecoder::kMaxRows> step_inputs{};
      std::array<std::uint32_t, TextDecoder::kMaxRows> step_outputs{};
      std::size_t step_count = 0U;
      DraftTokens(active, active_count);
      // The rows that remain for drafts once every slot has one.
      std::size_t draft_rows = text_decoder->RowsPerStep() - active_count;

      for (std::size_t slot = 0U; slot < TextDecoder::kMaxBatchSlots; ++slot) {
        auto& entry = active[slot];
        if (entry.job == nullptr) {
          continue;
        }
        if (entry.job->cancel_requested.load(std::memory_order_acquire)) {
          FinishJob(entry.job, false, "Qwen3-ASR transcription cancelled");
          entry = {};
          --active_count;
          continue;
        }
        // The worker alone appends tokens, so it reads them without the lock.
        entry.drafts.resize(
            std::min({entry.drafts.size(), draft_rows,
                      entry.job->max_new_tokens -
                          entry.job->generated_ids.size() - 1U}));
        std::string reserve_error;
        if (!text_decoder->ReserveDecodeSlot(slot, entry.drafts.size() + 1U,
                                             &reserve_error)) {
          FinishJob(entry.job, false, reserve_error);
          entry = {};
          --active_count;
          continue;
        }
        step_slots[step_count] = slot;
        step_inputs[step_count] = entry.last_token;
        ++step_count;
        for (const std::uint32_t draft : entry.drafts) {
          step_slots[step_count] = slot;
          step_inputs[step_count] = draft;
          ++step_count;
        }
        draft_rows -= entry.drafts.size();
      }
      if (step_count == 0U) {
        continue;
      }

      ++steps_since_admission;
      RecordDecodeBatchSize(active_count);
      std::string step_error;
      const bool stepped = text_decoder->DecodeStepBatch(
          std::span<const std::size_t>(step_slots.data(), step_count),
          std::span<const std::uint32_t>(step_inputs.data(), step_count),
          std::span<std::uint32_t>(step_outputs.data(), step_count),
          &step_error);
      if (!stepped) {
        for (auto& entry : active) {
          if (entry.job != nullptr) {
            FinishJob(entry.job, false, step_error);
            entry = {};
          }
        }
        active_count = 0U;
        continue;
      }

      for (std::size_t row = 0U; row < step_count;) {
        const std::size_t slot = step_slots[row];
        auto& entry = active[slot];
        // A draft holds when the row before it chose the same token.
        const auto outputs =
            std::span(step_outputs).subspan(row, entry.drafts.size() + 1U);
        row += outputs.size();
        const auto held = static_cast<std::size_t>(
            std::ranges::mismatch(entry.drafts, outputs).in1 -
            entry.drafts.begin());
        text_decoder->RewindSlot(slot, entry.drafts.size() - held);
        entry.drafts.clear();
        const auto tokens = outputs.first(held + 1U);
        const std::uint32_t token = tokens.back();
        if (token >= vocab_size) {
          FinishJob(entry.job, false,
                    "Qwen3-ASR decoder produced non-finite logits");
          entry = {};
          --active_count;
          continue;
        }
        bool done = false;
        {
          const std::lock_guard lock(entry.job->sync->mutex);
          std::vector<std::uint32_t>& ids = entry.job->generated_ids;
          ids.insert(ids.end(), tokens.begin(), tokens.end());
          done = IsStopToken(token) || ids.size() >= entry.job->max_new_tokens;
          if (done) {
            entry.job->finished = true;
            entry.job->ok = true;
            entry.job->finished_at = Clock::now();
          }
        }
        if (done || entry.job->notify_on_token) {
          entry.job->sync->cv.notify_one();
        }
        LearnTranscriptHeader(entry.job->generated_ids);
        if (done) {
          entry = {};
          --active_count;
        } else {
          entry.last_token = token;
        }
      }
    }
  }

  bool Transcribe(const TranscriptionRequest& request,
                  const CancellationCheck& is_cancelled,
                  TranscriptionResult* result, std::string* error) {
    if (result == nullptr) {
      SetError(error, "Qwen3-ASR transcription result must not be null");
      return false;
    }
    *result = {};
    const Clock::time_point total_begin = Clock::now();

    bool invalid_audio = false;
    double queue_ms = 0.0;
    try {
      if (request.wav.empty() == request.pcm16k.empty()) {
        throw std::invalid_argument(
            "Qwen3-ASR requires exactly one audio source");
      }
      if (request.max_new_tokens == 0U) {
        throw std::invalid_argument(
            "Qwen3-ASR max_new_tokens must be positive");
      }
      const std::optional<std::string> language =
          NormalizeLanguage(request.language, config.supported_languages);
      CheckCancellation(is_cancelled);
      audio_encoder->Expect();

      std::vector<float> decoded_waveform;
      std::span<const float> waveform = request.pcm16k;
      {
        const auto admission_begin = Clock::now();
        auto admission = frontend_gate.Acquire(is_cancelled, error);
        queue_ms += Milliseconds(admission_begin, Clock::now());
        if (!admission) {
          result->timings.queue_ms = queue_ms;
          return false;
        }
        const Clock::time_point decode_begin = Clock::now();
        std::string phase_error;
        if (!request.wav.empty()) {
          AudioBuffer decoded_audio;
          if (!DecodeWav(request.wav, &decoded_audio, &phase_error)) {
            invalid_audio = true;
            throw std::invalid_argument(phase_error);
          }
          decoded_waveform = ResampleMono16k(decoded_audio);
          waveform = decoded_waveform;
        }
        for (const float sample : waveform) {
          if (!std::isfinite(sample)) {
            throw std::invalid_argument("Qwen3-ASR PCM must be finite");
          }
        }
        result->timings.decode_audio_ms =
            Milliseconds(decode_begin, Clock::now());
      }
      result->audio_samples = waveform.size();
      auto waveform_lease = ReserveAudioMemory(waveform.size() * sizeof(float));
      CheckCancellation(is_cancelled);

      const auto base = BuildPromptLocked(request.context, language, 1U);
      const std::size_t overhead = base.size() - 1U;
      if (overhead >= maximum_context_tokens ||
          request.max_new_tokens >= maximum_context_tokens - overhead) {
        throw std::length_error("Qwen3-ASR context and output exceed capacity");
      }
      const std::size_t budget = AudioBudget(overhead, request.max_new_tokens);
      const auto chunks =
          SplitAudio(waveform, AudioSamplesForTokenBudget(budget));
      result->chunks = chunks.size();
      std::string previous_language;
      std::string published;

      const auto emit_partial = [&](std::span<const std::uint32_t> ids) {
        if (!request.on_text) {
          return true;
        }
        const std::string raw = DecodeTokensLocked(ids);
        // Automatic language metadata is not user-visible transcript text.
        if (!language && raw.find("<asr_text>") == std::string::npos) {
          return true;
        }
        auto partial = ParseTranscription(raw, language);
        const std::string current =
            core::Utf8Decoder{}.Push(result->text + partial.text);
        if (current == published) {
          return true;
        }
        published = current;
        return request.on_text(published);
      };

      // Submit chunks in waves of up to `kMaxBatchSlots` so long single-user
      // recordings self-batch across GPU slots while keeping strict in-order
      // streaming and fair admission for concurrent peers.
      const auto drafting = std::make_shared<DraftReport>();
      for (std::size_t wave_begin = 0U; wave_begin < chunks.size();
           wave_begin += TextDecoder::kMaxBatchSlots) {
        CheckCancellation(is_cancelled);
        const std::size_t wave_end =
            std::min(chunks.size(), wave_begin + TextDecoder::kMaxBatchSlots);
        auto sync = std::make_shared<WaveSync>();
        std::vector<std::shared_ptr<ChunkJob>> wave_jobs;
        for (std::size_t idx = wave_begin; idx < wave_end; ++idx) {
          auto job = std::make_shared<ChunkJob>();
          job->max_new_tokens = request.max_new_tokens;
          job->names_language = !language;
          job->notify_on_token = static_cast<bool>(request.on_text);
          job->sync = sync;
          job->drafting = drafting;
          wave_jobs.push_back(std::move(job));
        }
        const auto submit = [&](std::size_t index, bool ahead) {
          const std::shared_ptr<ChunkJob>& job = wave_jobs[index];
          const AudioChunk& chunk = chunks[wave_begin + index];
          std::span<const float> chunk_waveform =
              waveform.subspan(chunk.offset, chunk.samples);
          std::vector<float> padded;
          if (chunks.size() > 1U && chunk.samples < kAudioSampleRate / 2U) {
            padded.assign(chunk_waveform.begin(), chunk_waveform.end());
            padded.resize(kAudioSampleRate / 2U, 0.0F);
            chunk_waveform = padded;
          }
          const auto features_begin = Clock::now();
          job->features = ComputeLogMelFeatures(chunk_waveform);
          job->feature_ms = Milliseconds(features_begin, Clock::now());
          job->mel_frames = job->features.frames;
          job->expected_audio_tokens =
              AudioEmbeddingTokenCount(job->features.frames);
          job->prompt = BuildPromptLocked(request.context, language,
                                          job->expected_audio_tokens);
          if (job->prompt.size() > maximum_context_tokens ||
              request.max_new_tokens >
                  maximum_context_tokens - job->prompt.size()) {
            throw std::length_error(
                "Qwen3-ASR audio chunk exceeds context capacity");
          }
          audio_encoder->Prepare(&job->features, ahead);
          Enqueue(job);
        };
        // Computes the features of the further chunks while the worker is on
        // those before them and this thread passes on their text.
        std::future<void> rest;
        // Any exit before the wave completes (a chunk that does not fit, a
        // throwing on_text or decode) stops its jobs so they do not hold decode
        // slots.
        struct WaveGuard {
          Impl* impl;
          const std::vector<std::shared_ptr<ChunkJob>>* jobs;
          bool completed{false};
          ~WaveGuard() {
            if (!completed) {
              try {
                impl->CancelWave(*jobs);
              } catch (...) {
              }
            }
          }
        } wave_guard{this, &wave_jobs};

        {
          const auto admission_begin = Clock::now();
          auto admission = frontend_gate.Acquire(is_cancelled, error);
          queue_ms += Milliseconds(admission_begin, Clock::now());
          if (!admission) {
            result->timings.queue_ms = queue_ms;
            return false;
          }
          submit(0U, false);
          if (wave_jobs.size() > 1U) {
            rest = std::async(std::launch::async, [&, admission = std::move(
                                                          admission)] {
              std::string failure = "Qwen3-ASR transcription cancelled";
              for (std::size_t i = 1U; i < wave_jobs.size(); ++i) {
                const std::shared_ptr<ChunkJob>& job = wave_jobs[i];
                try {
                  if (!job->cancel_requested.load(std::memory_order_acquire)) {
                    submit(i, true);
                    continue;
                  }
                } catch (const std::exception& exception) {
                  failure = exception.what();
                }
                FinishJob(job, false, failure);
              }
            });
          }
        }
        const Clock::time_point wave_submitted =
            wave_jobs.front()->submitted_at;

        bool recorded_wave_queue = false;
        bool has_decode_window = false;
        Clock::time_point wave_decode_begin{};
        Clock::time_point wave_decode_end{};

        std::size_t stream_idx = 0U;
        std::size_t seen_tokens = 0U;
        while (stream_idx < wave_jobs.size()) {
          const auto& current_job = wave_jobs[stream_idx];
          std::vector<std::uint32_t> snapshot;
          bool is_finished = false;
          bool is_ok = false;
          std::string job_error;
          std::size_t job_audio_tokens = 0U;
          double job_encoder_ms = 0.0;
          Clock::time_point job_decode_begin{};
          Clock::time_point job_finished_at{};

          {
            std::unique_lock lock(sync->mutex);
            const auto ready = [&] {
              if (!recorded_wave_queue && wave_jobs.front()->started) {
                recorded_wave_queue = true;
                queue_ms +=
                    Milliseconds(wave_submitted, wave_jobs.front()->started_at);
              }
              return current_job->finished ||
                     (request.on_text &&
                      std::max(current_job->generated_ids.size(),
                               current_job->expected_ids.size()) > seen_tokens);
            };
            while (!ready()) {
              if (is_cancelled && is_cancelled()) {
                if (!recorded_wave_queue) {
                  recorded_wave_queue = true;
                  queue_ms += Milliseconds(wave_submitted, Clock::now());
                }
                lock.unlock();
                CancelWave(wave_jobs);
                throw std::runtime_error("Qwen3-ASR transcription cancelled");
              }
              if (is_cancelled) {
                sync->cv.wait_for(lock, std::chrono::milliseconds(5), ready);
              } else {
                sync->cv.wait(lock, ready);
              }
            }
            if (request.on_text) {
              const auto& ids = current_job->expected_ids.size() >
                                        current_job->generated_ids.size()
                                    ? current_job->expected_ids
                                    : current_job->generated_ids;
              if (ids.size() > seen_tokens) {
                snapshot = ids;
              }
            }
            is_finished = current_job->finished;
            if (is_finished) {
              is_ok = current_job->ok;
              job_error = current_job->error;
              if (is_ok) {
                snapshot = current_job->generated_ids;
              }
              job_audio_tokens = current_job->audio_tokens;
              job_encoder_ms = current_job->encoder_ms;
              job_decode_begin = current_job->decode_started_at;
              job_finished_at = current_job->finished_at;
            }
          }

          if (request.on_text && snapshot.size() > seen_tokens) {
            for (std::size_t len = seen_tokens + 1U; len <= snapshot.size();
                 ++len) {
              if (is_cancelled && is_cancelled()) {
                CancelWave(wave_jobs);
                throw std::runtime_error("Qwen3-ASR transcription cancelled");
              }
              if (!emit_partial(
                      std::span<const std::uint32_t>(snapshot.data(), len))) {
                CancelWave(wave_jobs);
                throw std::runtime_error("Qwen3-ASR transcription cancelled");
              }
            }
            seen_tokens = snapshot.size();
          }

          if (is_finished) {
            if (!is_ok) {
              CancelWave(wave_jobs);
              throw std::runtime_error(job_error.empty()
                                           ? "Qwen3-ASR transcription failed"
                                           : job_error);
            }
            result->audio_tokens += job_audio_tokens;
            result->mel_frames += current_job->mel_frames;
            result->prompt_tokens += current_job->prompt.size();
            result->timings.feature_extraction_ms += current_job->feature_ms;
            result->timings.audio_encoder_ms += job_encoder_ms;
            if (!has_decode_window) {
              has_decode_window = true;
              wave_decode_begin = job_decode_begin;
              wave_decode_end = job_finished_at;
            } else {
              wave_decode_begin = std::min(wave_decode_begin, job_decode_begin);
              wave_decode_end = std::max(wave_decode_end, job_finished_at);
            }
            const std::string raw = DecodeTokensLocked(snapshot);
            const auto parsed = ParseTranscription(raw, language);
            result->text += parsed.text;
            result->decoded += raw;
            result->generated_ids.insert(result->generated_ids.end(),
                                         snapshot.begin(), snapshot.end());
            if (!parsed.language.empty() &&
                parsed.language != previous_language) {
              if (!result->language.empty())
                result->language += ",";
              result->language += parsed.language;
              previous_language = parsed.language;
            }
            ++stream_idx;
            seen_tokens = 0U;
          }
        }
        wave_guard.completed = true;
        if (has_decode_window) {
          result->timings.text_decoder_ms +=
              Milliseconds(wave_decode_begin, wave_decode_end);
        }
      }

      result->text = core::Utf8Decoder{}.Push(result->text, true);
      if (request.on_text && result->text != published &&
          !request.on_text(result->text)) {
        throw std::runtime_error("Qwen3-ASR transcription cancelled");
      }
      result->sample_rate = kAudioSampleRate;
      result->timings.total_ms = Milliseconds(total_begin, Clock::now());
      result->timings.queue_ms = queue_ms;
      return true;
    } catch (const std::exception& exception) {
      *result = {};
      result->invalid_audio = invalid_audio;
      result->timings.queue_ms = queue_ms;
      SetError(error, exception.what());
      return false;
    }
  }

  /// Runs one synchronous speculative-verified chunk pass on the shared GPU
  /// worker (used by LiveTranscription so live streams share slots cleanly with
  /// concurrent HTTP/WebSocket traffic).
  bool RunLiveChunkPass(std::span<const float> pcm16k,
                        const std::string& context,
                        const std::optional<std::string>& language,
                        std::span<const std::uint32_t> draft_ids,
                        std::size_t max_new_tokens,
                        const std::shared_ptr<DraftReport>& drafting,
                        const CancellationCheck& is_cancelled,
                        std::vector<std::uint32_t>* generated_out,
                        std::string* error) {
    try {
      CheckCancellation(is_cancelled);
      LogMelFeatures features;
      std::size_t expected = 0U;
      std::vector<std::uint32_t> prompt;
      {
        auto admission = frontend_gate.Acquire(is_cancelled, error);
        if (!admission) {
          return false;
        }
        CheckCancellation(is_cancelled);
        features = ComputeLogMelFeatures(pcm16k);
        expected = AudioEmbeddingTokenCount(features.frames);
        prompt = BuildPromptLocked(context, language, expected);
        audio_encoder->Prepare(&features, false);
      }
      if (prompt.size() >= maximum_context_tokens) {
        throw std::length_error(
            "Qwen3-ASR live audio chunk exceeds context capacity");
      }
      const std::size_t allowed_new =
          std::min(max_new_tokens, maximum_context_tokens - prompt.size());
      CheckCancellation(is_cancelled);

      auto sync = std::make_shared<WaveSync>();
      auto job = std::make_shared<ChunkJob>();
      job->features = std::move(features);
      job->prompt = std::move(prompt);
      job->expected_audio_tokens = expected;
      job->max_new_tokens = allowed_new;
      job->names_language = !language;
      job->draft_ids.assign(draft_ids.begin(), draft_ids.end());
      job->sync = sync;
      job->drafting = drafting;
      std::vector<std::shared_ptr<ChunkJob>> single{job};
      Enqueue(job);
      struct LiveJobGuard {
        Impl* impl;
        const std::vector<std::shared_ptr<ChunkJob>>* jobs;
        bool completed{false};
        ~LiveJobGuard() {
          if (!completed) {
            try {
              impl->CancelWave(*jobs);
            } catch (...) {
            }
          }
        }
      } guard{this, &single};

      std::unique_lock lock(sync->mutex);
      while (!job->finished) {
        if (is_cancelled && is_cancelled()) {
          lock.unlock();
          CancelWave(single);
          SetError(error, "Qwen3-ASR live transcription cancelled");
          return false;
        }
        if (is_cancelled) {
          sync->cv.wait_for(lock, std::chrono::milliseconds(5),
                            [&] { return job->finished; });
        } else {
          sync->cv.wait(lock, [&] { return job->finished; });
        }
      }
      guard.completed = true;
      if (!job->ok) {
        SetError(error, job->error.empty()
                            ? "Qwen3-ASR live transcription failed"
                            : job->error);
        return false;
      }
      *generated_out = std::move(job->generated_ids);
      return true;
    } catch (const std::exception& exception) {
      SetError(error, exception.what());
      return false;
    }
  }

  ModelConfig config;
  std::string root;
  std::size_t maximum_context_tokens{0};
  /// Pieces of a recording keep their prompts within this if they can.
  std::size_t maximum_prompt_tokens{std::numeric_limits<std::size_t>::max()};
  Tokenizer tokenizer;
  std::mutex tokenizer_mutex;
  core::CancellableGate frontend_gate;
  std::shared_ptr<AudioEncoder> audio_encoder;
  std::shared_ptr<TextDecoder> text_decoder;
  /// The tokens that name the language of a transcript, through `<asr_text>`.
  /// Consecutive requests rarely change it, so the worker drafts the last one.
  std::vector<std::uint32_t> transcript_header;

  std::mutex worker_mutex;
  std::condition_variable worker_cv;
  std::deque<std::shared_ptr<ChunkJob>> pending_jobs;
  bool stopping{false};
  std::atomic<std::size_t> queued_audio_bytes{0U};
  std::atomic<std::size_t> active_live_sessions{0U};
  std::atomic<std::size_t> peak_decode_batch{0U};
  std::atomic<std::size_t> draft_stops{0U};
  std::atomic<std::size_t> draft_failures{0U};
  std::thread worker_thread;

  class LiveSessionLease {
  public:
    LiveSessionLease() = default;
    explicit LiveSessionLease(std::shared_ptr<Impl> runtime)
        : runtime_(std::move(runtime)) {}
    ~LiveSessionLease() {
      if (runtime_ != nullptr) {
        runtime_->ReleaseLiveSession();
      }
    }
    LiveSessionLease(const LiveSessionLease&) = delete;
    LiveSessionLease& operator=(const LiveSessionLease&) = delete;
    LiveSessionLease(LiveSessionLease&& other) noexcept = default;
    LiveSessionLease& operator=(LiveSessionLease&& other) noexcept = default;

  private:
    std::shared_ptr<Impl> runtime_;
  };

  class LiveSession final : public ext::LiveTranscription {
  public:
    LiveSession(std::shared_ptr<Impl> runtime, LiveSessionLease lease,
                std::uint32_t sample_rate, std::string context,
                std::optional<std::string> language, std::size_t max_new_tokens,
                CancellationCheck is_cancelled)
        : runtime_(std::move(runtime)),
          lease_(std::move(lease)),
          input_rate_(sample_rate),
          context_(std::move(context)),
          language_(std::move(language)),
          is_cancelled_(std::move(is_cancelled)) {
      const auto base = runtime_->BuildPromptLocked(context_, language_, 1U);
      const std::size_t overhead = base.size() - 1U;
      const std::size_t capacity = runtime_->maximum_context_tokens;
      const std::size_t one_second =
          AudioEmbeddingTokenCount(kAudioSampleRate / kAudioHopLength);
      if (capacity <= overhead + one_second) {
        throw std::length_error(
            "Qwen3-ASR context capacity leaves no room for one second of live "
            "audio after the prompt");
      }
      // A long prompt shortens the output rather than refusing the stream;
      // a piece always holds at least one second of audio.
      const std::size_t requested =
          max_new_tokens > 0U ? max_new_tokens
                              : std::min<std::size_t>(256U, capacity / 2U);
      max_new_tokens_ = std::min(requested, capacity - overhead - one_second);
      const std::size_t budget =
          runtime_->AudioBudget(overhead, max_new_tokens_);
      // The capacity of one piece, as Transcribe computes it, so a stream is
      // cut where a recording of the same audio would be.
      chunk_samples_16k_ = AudioSamplesForTokenBudget(budget);
      // SplitAudio cuts within the last 2 * search samples of a piece. Text
      // of audio there may belong to the next piece, so it is sent only once
      // the piece is cut; earlier text is sent as soon as it is stable.
      const std::size_t search =
          std::min<std::size_t>(5U * kAudioSampleRate, chunk_samples_16k_ / 4U);
      stable_samples_16k_ = chunk_samples_16k_ - 2U * search;
    }

    ~LiveSession() override { closed_->store(true, std::memory_order_release); }

    bool Push(std::span<const float> samples, const Text& on_text,
              std::string* error) override {
      if (finished_) {
        SetError(error, "Qwen3-ASR live transcription is already finished");
        return false;
      }
      if (IsCancelled()) {
        SetError(error, "Qwen3-ASR live transcription cancelled");
        return false;
      }
      if (samples.empty()) {
        return true;
      }
      for (const float sample : samples) {
        if (!std::isfinite(sample)) {
          SetError(error, "Qwen3-ASR live PCM must be finite");
          return false;
        }
      }
      if (raw_audio_.empty()) {
        runtime_->audio_encoder->Expect();
      }
      raw_audio_.insert(raw_audio_.end(), samples.begin(), samples.end());
      samples_since_decode_ += samples.size();

      // Finish every piece that is complete: once the audio exceeds one
      // piece's capacity, cut it at the quietest point, as SplitAudio cuts a
      // recording, and keep the rest for the next piece. One push may hold
      // several pieces.
      while (To16k(raw_audio_.size()) > chunk_samples_16k_) {
        const std::vector<float> pcm16k = Resampled(raw_audio_.size());
        const auto pieces = SplitAudio(pcm16k, chunk_samples_16k_);
        std::size_t cut = pieces.front().samples;
        if (input_rate_ != kAudioSampleRate) {
          cut = static_cast<std::size_t>(
              (static_cast<std::uint64_t>(cut) * input_rate_) /
              kAudioSampleRate);
        }
        cut = std::clamp<std::size_t>(cut, 1U, raw_audio_.size() - 1U);
        if (!RunPass(/*is_final=*/true, cut, on_text, error)) {
          return false;
        }
        raw_audio_.erase(raw_audio_.begin(),
                         raw_audio_.begin() + static_cast<std::ptrdiff_t>(cut));
        prev_draft_ids_.clear();
        prev_chunk_text_.clear();
        chunk_emitted_.clear();
        samples_since_decode_ = raw_audio_.size();
      }
      if (To16k(raw_audio_.size()) >= kLiveMinInitialSamples16k &&
          To16k(samples_since_decode_) >= kLiveStepSamples16k) {
        samples_since_decode_ = 0U;
        return RunPass(/*is_final=*/false, raw_audio_.size(), on_text, error);
      }
      return true;
    }

    bool Finish(const Text& on_text, std::string* error) override {
      if (finished_) {
        return true;
      }
      finished_ = true;
      if (IsCancelled()) {
        raw_audio_.clear();
        prev_draft_ids_.clear();
        SetError(error, "Qwen3-ASR live transcription cancelled");
        return false;
      }
      if (raw_audio_.empty()) {
        return true;
      }
      const bool ok =
          RunPass(/*is_final=*/true, raw_audio_.size(), on_text, error);
      raw_audio_.clear();
      prev_draft_ids_.clear();
      return ok;
    }

    const std::string& text() const override { return full_text_; }

  private:
    bool IsCancelled() const {
      return closed_->load(std::memory_order_acquire) ||
             (is_cancelled_ && is_cancelled_());
    }

    std::size_t To16k(std::size_t samples) const {
      return static_cast<std::size_t>(
          (static_cast<std::uint64_t>(samples) * kAudioSampleRate) /
          input_rate_);
    }

    /// The first `samples` of the buffered audio at 16 kHz.
    std::vector<float> Resampled(std::size_t samples) const {
      const std::span<const float> head(raw_audio_.data(), samples);
      if (input_rate_ == kAudioSampleRate) {
        return {head.begin(), head.end()};
      }
      AudioBuffer buf{.sample_rate = input_rate_,
                      .channels = 1U,
                      .samples = {head.begin(), head.end()}};
      return ResampleMono16k(buf);
    }

    // Pieces join as Transcribe joins them, with no separator, so the final
    // text matches a recording of the same audio.
    bool EmitDelta(std::string_view delta, const Text& on_text,
                   std::string* error) {
      if (delta.empty()) {
        return true;
      }
      const std::string piece(delta);
      full_text_ += piece;
      if (on_text && !on_text(piece)) {
        SetError(error, "Qwen3-ASR live transcription cancelled");
        return false;
      }
      return true;
    }

    /// Decodes the first `samples` of the buffered audio.
    bool RunPass(bool is_final, std::size_t samples, const Text& on_text,
                 std::string* error) {
      const std::vector<float> pcm16k = Resampled(samples);
      // Reflected STFT padding requires more than 200 samples (12.5 ms at 16
      // kHz).
      if (pcm16k.size() <= kAudioFftSize / 2U) {
        return true;
      }

      const CancellationCheck cancel_check = [closed = closed_,
                                              ext_cancel = is_cancelled_] {
        return closed->load(std::memory_order_acquire) ||
               (ext_cancel && ext_cancel());
      };
      std::vector<std::uint32_t> generated;
      if (!runtime_->RunLiveChunkPass(
              pcm16k, context_, language_, prev_draft_ids_, max_new_tokens_,
              drafting_, cancel_check, &generated, error)) {
        return false;
      }

      const std::string raw = runtime_->DecodeTokensLocked(generated);
      const auto parsed = ParseTranscription(raw, language_);
      const std::string curr_text = core::Utf8Decoder{}.Push(parsed.text, true);

      prev_draft_ids_.clear();
      prev_draft_ids_.reserve(generated.size());
      for (const std::uint32_t tok : generated) {
        if (IsStopToken(tok)) {
          break;
        }
        prev_draft_ids_.push_back(tok);
      }

      if (!is_final && To16k(samples) > stable_samples_16k_) {
        // The piece may still be cut inside this audio: keep the hypothesis
        // as drafts, send nothing new.
        prev_chunk_text_ = curr_text;
        return true;
      }
      if (!is_final) {
        const std::string_view stable =
            StableLivePrefix(prev_chunk_text_, curr_text);
        if (stable.size() > chunk_emitted_.size() &&
            stable.starts_with(chunk_emitted_)) {
          const std::string_view delta = stable.substr(chunk_emitted_.size());
          if (!EmitDelta(delta, on_text, error)) {
            return false;
          }
          chunk_emitted_.assign(stable);
        }
        prev_chunk_text_ = curr_text;
        return true;
      }

      const std::string suffix = LiveFinalSuffix(chunk_emitted_, curr_text);
      if (!suffix.empty()) {
        if (!EmitDelta(suffix, on_text, error)) {
          return false;
        }
        chunk_emitted_ += suffix;
      }
      prev_chunk_text_ = curr_text;
      return true;
    }

    std::shared_ptr<Impl> runtime_;
    LiveSessionLease lease_;
    std::uint32_t input_rate_{kAudioSampleRate};
    std::string context_;
    std::optional<std::string> language_;
    std::shared_ptr<DraftReport> drafting_{std::make_shared<DraftReport>()};
    CancellationCheck is_cancelled_;
    std::shared_ptr<std::atomic<bool>> closed_{
        std::make_shared<std::atomic<bool>>(false)};
    std::size_t max_new_tokens_{256U};
    std::size_t chunk_samples_16k_{kAudioSampleRate * 20U};
    std::size_t stable_samples_16k_{kAudioSampleRate * 10U};
    std::vector<float> raw_audio_;
    std::size_t samples_since_decode_{0U};
    std::vector<std::uint32_t> prev_draft_ids_;
    std::string prev_chunk_text_;
    std::string chunk_emitted_;
    std::string full_text_;
    bool finished_{false};
  };
};

TranscriptionHipRuntime::TranscriptionHipRuntime(std::shared_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

TranscriptionHipRuntime::~TranscriptionHipRuntime() = default;

std::unique_ptr<TranscriptionHipRuntime> TranscriptionHipRuntime::Create(
    const std::string& model_root, std::size_t maximum_context_tokens,
    std::string* error, bool use_npu) {
  try {
    return std::unique_ptr<TranscriptionHipRuntime>(new TranscriptionHipRuntime(
        std::make_shared<Impl>(model_root, maximum_context_tokens, use_npu)));
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return nullptr;
  }
}

bool TranscriptionHipRuntime::Transcribe(const TranscriptionRequest& request,
                                         const CancellationCheck& is_cancelled,
                                         TranscriptionResult* result,
                                         std::string* error) {
  return impl_->Transcribe(request, is_cancelled, result, error);
}

bool TranscriptionHipRuntime::SupportsLiveTranscription() const noexcept {
  return impl_ != nullptr;
}

std::unique_ptr<ext::LiveTranscription>
TranscriptionHipRuntime::CreateLiveTranscription(
    const ext::LiveTranscriptionOptions& options, std::string* error) {
  if (!SupportsLiveTranscription()) {
    SetError(error, "Qwen3-ASR live transcription is unavailable");
    return nullptr;
  }
  if (options.rate == 0U || options.rate > 192000U) {
    SetError(error, "Qwen3-ASR live sample rate must be 1 to 192000 Hz");
    return nullptr;
  }
  if (!impl_->TryAcquireLiveSession()) {
    SetError(error, "Qwen3-ASR live transcription session limit reached");
    return nullptr;
  }
  Impl::LiveSessionLease lease(impl_);
  try {
    auto language =
        NormalizeLanguage(options.language, impl_->config.supported_languages);
    return std::make_unique<Impl::LiveSession>(
        impl_, std::move(lease), options.rate, options.context,
        std::move(language), options.max_new_tokens, options.is_cancelled);
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return nullptr;
  }
}

std::size_t TranscriptionHipRuntime::DraftStops() const noexcept {
  return impl_ != nullptr ? impl_->draft_stops.load() : 0U;
}

std::size_t TranscriptionHipRuntime::DraftFailures() const noexcept {
  return impl_ != nullptr ? impl_->draft_failures.load() : 0U;
}

void TranscriptionHipRuntime::SetDraftDispatch(
    const DraftDispatch& dispatch) noexcept {
  if (impl_ == nullptr) {
    return;
  }
  if (auto* decoder =
          dynamic_cast<TextDecoderHipRuntime*>(impl_->text_decoder.get())) {
    decoder->SetDraftDispatch(dispatch);
  }
}

std::size_t TranscriptionHipRuntime::PeakDecodeBatchSize() const noexcept {
  return impl_ != nullptr
             ? impl_->peak_decode_batch.load(std::memory_order_relaxed)
             : 0U;
}

}  // namespace gufo::models::qwen3_asr::hip

#else

namespace gufo::models::qwen3_asr::hip {

struct TranscriptionHipRuntime::Impl {};

TranscriptionHipRuntime::TranscriptionHipRuntime(std::shared_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

TranscriptionHipRuntime::~TranscriptionHipRuntime() = default;

std::unique_ptr<TranscriptionHipRuntime> TranscriptionHipRuntime::Create(
    const std::string&, std::size_t, std::string* error, bool) {
  if (error != nullptr) {
    *error = "Qwen3-ASR native transcription requires a HIP build";
  }
  return nullptr;
}

bool TranscriptionHipRuntime::Transcribe(const TranscriptionRequest&,
                                         const CancellationCheck&,
                                         TranscriptionResult* result,
                                         std::string* error) {
  if (result != nullptr) {
    *result = {};
  }
  if (error != nullptr) {
    *error = "Qwen3-ASR native transcription requires a HIP build";
  }
  return false;
}

bool TranscriptionHipRuntime::SupportsLiveTranscription() const noexcept {
  return false;
}

std::unique_ptr<ext::LiveTranscription>
TranscriptionHipRuntime::CreateLiveTranscription(
    const ext::LiveTranscriptionOptions&, std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-ASR native transcription requires a HIP build";
  }
  return nullptr;
}

std::size_t TranscriptionHipRuntime::DraftStops() const noexcept {
  return 0U;
}

std::size_t TranscriptionHipRuntime::DraftFailures() const noexcept {
  return 0U;
}

void TranscriptionHipRuntime::SetDraftDispatch(const DraftDispatch&) noexcept {}

std::size_t TranscriptionHipRuntime::PeakDecodeBatchSize() const noexcept {
  return 0U;
}

}  // namespace gufo::models::qwen3_asr::hip

#endif
