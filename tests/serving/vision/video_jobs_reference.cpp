// Frozen copy of src/serving/vision/video_jobs.cpp before the Rust video job
// service; only the namespace and the include differ.
#include "tests/serving/vision/video_jobs_reference.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include <ranges>
#include <sstream>
#include <stop_token>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "src/ext/video.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::server::video_jobs_reference {
namespace {

std::optional<int> ResolveDurationFrames(std::string_view seconds,
                                         std::string* error = nullptr) {
  const auto* provider = ext::FindVideoProvider("minimax-h3");
  if (provider && provider->resolve_duration_frames) {
    return provider->resolve_duration_frames(seconds, error);
  }
  return std::nullopt;
}

bool ValidateGenerationParameters(const ext::VideoParameters& parameters,
                                  std::string* error = nullptr) {
  const auto* provider = ext::FindVideoProvider("minimax-h3");
  if (provider && provider->validate_parameters) {
    return provider->validate_parameters(parameters, error);
  }
  return false;
}

std::string GenerationParametersJson(const ext::VideoParameters& parameters,
                                     std::uint64_t seed,
                                     std::string_view prompt_sha256) {
  const auto* provider = ext::FindVideoProvider("minimax-h3");
  if (provider && provider->parameters_json) {
    return provider->parameters_json(parameters, seed, prompt_sha256);
  }
  return "{}";
}

std::string GenerationTelemetryJson(const ext::VideoTelemetry& telemetry) {
  const auto* provider = ext::FindVideoProvider("minimax-h3");
  if (provider && provider->telemetry_json) {
    return provider->telemetry_json(telemetry);
  }
  return "{}";
}

bool IsH3Model(std::string_view model) {
  return model == "minimax-h3" || model == "minimax-h3-exact" ||
         model == "minimax-h3-fast" || model == "minimax-h3-aggressive" ||
         model == "minimax-h3-dev" || model == "minimax-h3-fullres";
}

bool ModelMatchesPreset(std::string_view model, std::string_view preset) {
  if (model == "minimax-h3") {
    return true;
  }
  return (model == "minimax-h3-exact" && preset == "exact-512") ||
         (model == "minimax-h3-fast" && preset == "fast-384") ||
         (model == "minimax-h3-aggressive" && preset == "aggressive-320") ||
         (model == "minimax-h3-dev" && preset == "development-256") ||
         (model == "minimax-h3-fullres" && preset == "exact-1344x768");
}

bool MatchesOutputContract(const VideoJobRequest& request) {
  const auto& parameters = request.parameters;
  const auto frames = ResolveDurationFrames(request.seconds);
  if (!frames || parameters.frames != *frames ||
      !ModelMatchesPreset(request.model, parameters.preset)) {
    return false;
  }
  if (request.output_format == "mp4") {
    const bool square =
        request.size == "512x512" && parameters.output_width == 512 &&
        parameters.output_height == 512 &&
        (parameters.preset == "exact-512" || parameters.preset == "fast-384" ||
         parameters.preset == "aggressive-320");
    const bool released_full_resolution =
        request.size == "1344x768" && parameters.preset == "exact-1344x768" &&
        parameters.internal_width == 1344 &&
        parameters.internal_height == 768 && parameters.output_width == 1344 &&
        parameters.output_height == 768;
    return (square || released_full_resolution) && parameters.mux &&
           parameters.decode_audio && parameters.selected_frames.empty();
  }
  return request.output_format == "ppm" && request.size == "256x256" &&
         parameters.preset == "development-256" &&
         parameters.internal_width == 256 &&
         parameters.internal_height == 256 && parameters.output_width == 256 &&
         parameters.output_height == 256 && !parameters.mux &&
         !parameters.decode_audio && parameters.selected_frames.size() == 1;
}

void WipeString(std::string* value) noexcept {
  if (value == nullptr) {
    return;
  }
  volatile char* const data = value->data();
  for (std::size_t index = 0; index < value->size(); ++index) {
    data[index] = '\0';
  }
  value->clear();
}

std::string RandomVideoId() {
  std::array<unsigned char, 12> bytes{};
  std::random_device random;
  for (unsigned char& byte : bytes) {
    byte = static_cast<unsigned char>(random());
  }
  static constexpr char kHex[] = "0123456789abcdef";
  std::string id = "video_";
  id.reserve(6 + bytes.size() * 2U);
  for (const unsigned char byte : bytes) {
    id.push_back(kHex[byte >> 4U]);
    id.push_back(kHex[byte & 0xFU]);
  }
  return id;
}

std::int64_t UnixNow() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

bool IsVideoId(std::string_view id) {
  if (!id.starts_with("video_") || id.size() != 30) {
    return false;
  }
  return std::ranges::all_of(id.substr(6), [](char value) {
    return (value >= '0' && value <= '9') || (value >= 'a' && value <= 'f');
  });
}

bool IsStrictDescendant(const std::filesystem::path& root,
                        const std::filesystem::path& candidate) {
  auto root_iterator = root.begin();
  auto candidate_iterator = candidate.begin();
  for (; root_iterator != root.end() && candidate_iterator != candidate.end();
       ++root_iterator, ++candidate_iterator) {
    if (*root_iterator != *candidate_iterator) {
      return false;
    }
  }
  return root_iterator == root.end() && candidate_iterator != candidate.end();
}

bool IsSafeRegularContent(const std::filesystem::path& storage_root,
                          const std::filesystem::path& candidate,
                          std::uint64_t* bytes = nullptr) {
  std::error_code filesystem_error;
  const std::filesystem::file_status content_status =
      std::filesystem::symlink_status(candidate, filesystem_error);
  if (filesystem_error || std::filesystem::is_symlink(content_status) ||
      !std::filesystem::is_regular_file(content_status)) {
    return false;
  }
  const std::filesystem::path canonical_content =
      std::filesystem::canonical(candidate, filesystem_error);
  if (filesystem_error ||
      !IsStrictDescendant(storage_root, canonical_content)) {
    return false;
  }
  if (bytes != nullptr) {
    *bytes = std::filesystem::file_size(candidate, filesystem_error);
    if (filesystem_error) {
      return false;
    }
  }
  return true;
}

std::uint64_t NextFileNonce() {
  static std::atomic_uint64_t nonce{0};
  return nonce.fetch_add(1, std::memory_order_relaxed);
}

bool WriteAtomic(const std::filesystem::path& path, std::string_view contents,
                 std::string* error) {
  std::error_code filesystem_error;
  std::filesystem::create_directories(path.parent_path(), filesystem_error);
  if (filesystem_error) {
    if (error != nullptr) {
      *error =
          "cannot create video job directory: " + filesystem_error.message();
    }
    return false;
  }
  const std::filesystem::path partial = path.string() + ".gufo-partial-" +
                                        std::to_string(platform::ProcessId()) +
                                        "-" + std::to_string(NextFileNonce());
  {
    std::ofstream output(partial, std::ios::binary | std::ios::trunc);
    output.write(contents.data(),
                 static_cast<std::streamsize>(contents.size()));
    if (!output) {
      std::filesystem::remove(partial, filesystem_error);
      if (error != nullptr) {
        *error = "cannot write video job metadata";
      }
      return false;
    }
  }
  std::filesystem::rename(partial, path, filesystem_error);
  if (filesystem_error) {
    std::filesystem::remove(partial, filesystem_error);
    if (error != nullptr) {
      *error =
          "cannot publish video job metadata: " + filesystem_error.message();
    }
    return false;
  }
  return true;
}

// Persisted job.json schema. v2 (issue #177) adds an optional "keyframes"
// provenance object; RecoverJobs() still accepts v1 so pre-keyframe completed
// jobs resurrect unchanged.
constexpr std::string_view kVideoJobSchema = "gufo.video-job.v2";
constexpr std::string_view kLegacyVideoJobSchema = "gufo.video-job.v1";
constexpr std::string_view kFirstFrameFileName = "first_frame.img";
constexpr std::string_view kLastFrameFileName = "last_frame.img";

/// Appends the job-directory keyframe provenance block to a JSON object
/// (job.json and the parameters.json report share one shape).
void AddKeyframeProvenance(json::Value& root,
                           const VideoJobSnapshot& snapshot) {
  if (snapshot.first_frame_sha256.empty() &&
      snapshot.last_frame_sha256.empty()) {
    return;
  }
  json::Value keyframes = json::Value::object();
  if (!snapshot.first_frame_sha256.empty()) {
    json::Value first = json::Value::object();
    first["file"] = std::string(kFirstFrameFileName);
    first["sha256"] = snapshot.first_frame_sha256;
    keyframes["first_frame"] = std::move(first);
  }
  if (!snapshot.last_frame_sha256.empty()) {
    json::Value last = json::Value::object();
    last["file"] = std::string(kLastFrameFileName);
    last["sha256"] = snapshot.last_frame_sha256;
    keyframes["last_frame"] = std::move(last);
  }
  root["keyframes"] = std::move(keyframes);
}

/// Provider parameters report with the job's keyframe provenance merged in
/// (issue #177). The integrator's `parameters_json` provider hook stays
/// untouched; unknown provider payloads are passed through unmodified.
std::string ParametersReportJson(const ext::VideoParameters& parameters,
                                 std::uint64_t seed,
                                 std::string_view prompt_sha256,
                                 const VideoJobSnapshot& snapshot) {
  const std::string base =
      GenerationParametersJson(parameters, seed, prompt_sha256);
  if (snapshot.first_frame_sha256.empty() &&
      snapshot.last_frame_sha256.empty()) {
    return base;
  }
  try {
    json::Value root = json::parse(base);
    if (!root.is_object()) {
      return base;
    }
    AddKeyframeProvenance(root, snapshot);
    return root.dump();
  } catch (const std::exception&) {
    return base;
  }
}

std::string SnapshotJson(const VideoJobSnapshot& snapshot) {
  json::Value root = json::Value::object();
  root["schema"] = std::string(kVideoJobSchema);
  root["id"] = snapshot.id;
  root["status"] = std::string(ToString(snapshot.status));
  root["progress"] = snapshot.progress;
  root["created_at"] = static_cast<long long>(snapshot.created_at);
  root["completed_at"] = static_cast<long long>(snapshot.completed_at);
  root["expires_at"] = static_cast<long long>(snapshot.expires_at);
  root["model"] = snapshot.model;
  root["size"] = snapshot.size;
  root["seconds"] = snapshot.seconds;
  root["output_format"] = snapshot.output_format;
  if (!snapshot.error_code.empty()) {
    json::Value error = json::Value::object();
    error["code"] = snapshot.error_code;
    error["message"] = snapshot.error_message;
    root["error"] = std::move(error);
  } else {
    root["error"] = json::Value();
  }
  AddKeyframeProvenance(root, snapshot);
  return root.dump() + "\n";
}

int ProgressPercent(std::string_view phase, int completed, int total) {
  const auto scaled = [completed, total](int begin, int end) {
    if (total <= 0) {
      return begin;
    }
    const int bounded = std::clamp(completed, 0, total);
    return begin + ((end - begin) * bounded) / total;
  };
  if (phase == "inventory") {
    return scaled(1, 3);
  }
  if (phase == "prompt") {
    return scaled(3, 10);
  }
  if (phase == "denoiser") {
    return scaled(10, 80);
  }
  if (phase == "video_vae") {
    return scaled(80, 90);
  }
  if (phase == "audio_vae") {
    return scaled(90, 97);
  }
  if (phase == "media") {
    return scaled(97, 99);
  }
  return 1;
}

}  // namespace

std::string_view ToString(VideoJobStatus status) noexcept {
  switch (status) {
    case VideoJobStatus::kQueued:
      return "queued";
    case VideoJobStatus::kInProgress:
      return "in_progress";
    case VideoJobStatus::kCompleted:
      return "completed";
    case VideoJobStatus::kFailed:
      return "failed";
    case VideoJobStatus::kCancelled:
      return "cancelled";
  }
  return "failed";
}

struct VideoJobService::Impl {
  struct Job {
    VideoJobSnapshot snapshot;
    VideoJobRequest request;
    std::filesystem::path directory;
    /// Staged keyframe anchors inside `directory` (issue #177); empty when
    /// the job is text-only. They ride the directory's lifetime so DELETE,
    /// cancellation, and TTL expiry reclaim uploaded imagery with the output.
    std::filesystem::path first_frame_path;
    std::filesystem::path last_frame_path;
    std::filesystem::path content_path;
    std::string media_type;
    std::atomic<bool> cancelled{false};
    bool deleted{false};
    std::string logged_phase;
    int logged_bucket{-1};
  };

  explicit Impl(VideoJobServiceOptions supplied)
      : options(std::move(supplied)) {
    if (!options.id_factory) {
      options.id_factory = RandomVideoId;
    }
    if (!options.now) {
      options.now = UnixNow;
    }
    if (!options.runner) {
      const auto* provider = ext::FindVideoProvider("minimax-h3");
      if (provider && provider->create) {
        std::string create_err;
        auto video_runner =
            provider->create(options.model_root.string(), &create_err);
        if (video_runner) {
          std::shared_ptr<ext::VideoRunner> shared_runner =
              std::move(video_runner);
          options.runner = [shared_runner](const ext::VideoRequest& req,
                                           const ext::CancellationCheck& check,
                                           ext::VideoProgress progress,
                                           void* progress_opaque,
                                           ext::VideoTelemetry* telem,
                                           std::string* err) {
            return shared_runner->Generate(req, check, progress,
                                           progress_opaque, telem, err);
          };
        }
      }
    }
    if (options.model_root.empty() || options.source_manifest.empty() ||
        options.storage_root.empty() || options.queue_capacity == 0 ||
        options.artifact_ttl <= std::chrono::seconds::zero()) {
      initialization_error = "invalid MiniMax H3 video job configuration";
      return;
    }
#if !defined(ENGINE_ENABLE_HIP)
    if (options.validate_model_inventory) {
      initialization_error =
          "MiniMax H3 video serving requires a ROCm HIP-enabled build; no CPU "
          "inference fallback is provided";
      return;
    }
#endif
    if (options.validate_model_inventory) {
      const auto* provider = ext::FindVideoProvider("minimax-h3");
      std::string resolve_error;
      if (provider == nullptr ||
          (provider->resolve &&
           !provider->resolve(options.model_root.string(),
                              options.source_manifest.string(),
                              &resolve_error))) {
        initialization_error = resolve_error.empty()
                                   ? "MiniMax H3 model not resolved"
                                   : std::move(resolve_error);
        return;
      }
    }
    std::error_code filesystem_error;
    std::filesystem::create_directories(options.storage_root, filesystem_error);
    if (filesystem_error) {
      initialization_error =
          "cannot create video job storage: " + filesystem_error.message();
      return;
    }
    canonical_storage_root =
        std::filesystem::canonical(options.storage_root, filesystem_error);
    if (filesystem_error) {
      initialization_error =
          "cannot resolve video job storage: " + filesystem_error.message();
      return;
    }
    options.storage_root = canonical_storage_root;
    RecoverJobs();
    if (!initialization_error.empty()) {
      return;
    }
    worker = std::jthread([this](const std::stop_token& stop) { Run(stop); });
    ready = true;
  }

  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  Impl(Impl&&) = delete;
  Impl& operator=(Impl&&) = delete;

  ~Impl() {
    if (worker.joinable()) {
      worker.request_stop();
      {
        const std::lock_guard<std::mutex> lock(mutex);
        if (active != nullptr) {
          active->cancelled.store(true, std::memory_order_relaxed);
        }
        for (const auto& job : queue) {
          job->cancelled.store(true, std::memory_order_relaxed);
          WipeString(&job->request.prompt);
        }
      }
      condition.notify_all();
      worker.join();
    }
  }

  VideoJobSnapshot Snapshot(const Job& job) const { return job.snapshot; }

  bool Persist(const VideoJobSnapshot& snapshot, std::string* error = nullptr) {
    return WriteAtomic(options.storage_root / snapshot.id / "job.json",
                       SnapshotJson(snapshot), error);
  }

  void RecoverJobs() {
    std::error_code filesystem_error;
    const std::int64_t now_value = options.now();
    for (const auto& entry : std::filesystem::directory_iterator(
             options.storage_root, filesystem_error)) {
      if (filesystem_error) {
        initialization_error =
            "cannot inspect video job storage: " + filesystem_error.message();
        return;
      }
      const std::filesystem::file_status entry_status =
          entry.symlink_status(filesystem_error);
      if (filesystem_error) {
        initialization_error =
            "cannot inspect video job entry: " + filesystem_error.message();
        return;
      }
      const std::string directory_id = entry.path().filename().string();
      if (std::filesystem::is_symlink(entry_status) ||
          !std::filesystem::is_directory(entry_status) ||
          !IsVideoId(directory_id)) {
        continue;
      }
      for (const auto& child : std::filesystem::directory_iterator(
               entry.path(), filesystem_error)) {
        if (filesystem_error) {
          break;
        }
        if (child.path().filename().string().find(".gufo-partial-") !=
            std::string::npos) {
          std::filesystem::remove_all(child.path(), filesystem_error);
          filesystem_error.clear();
        }
      }
      const std::filesystem::path metadata = entry.path() / "job.json";
      std::ifstream input(metadata, std::ios::binary);
      const std::string text((std::istreambuf_iterator<char>(input)),
                             std::istreambuf_iterator<char>());
      if (text.empty()) {
        std::filesystem::remove_all(entry.path(), filesystem_error);
        filesystem_error.clear();
        continue;
      }
      try {
        const json::Value value = json::parse(text);
        auto job = std::make_shared<Job>();
        job->snapshot.id = value.member_str("id");
        job->snapshot.model = value.member_str("model");
        job->snapshot.size = value.member_str("size");
        job->snapshot.seconds = value.member_str("seconds");
        job->snapshot.output_format = value.member_str("output_format");
        const double progress = value.member_double("progress", -1);
        const double created_at = value.member_double("created_at", -1);
        const double completed_at = value.member_double("completed_at", -1);
        const double expires_at = value.member_double("expires_at", -1);
        job->directory = entry.path();
        const bool valid_output = (job->snapshot.output_format == "mp4" &&
                                   (job->snapshot.size == "512x512" ||
                                    job->snapshot.size == "1344x768")) ||
                                  (job->snapshot.output_format == "ppm" &&
                                   job->snapshot.size == "256x256");
        const bool valid_numbers =
            std::isfinite(progress) && std::floor(progress) == progress &&
            progress == 100.0 && std::isfinite(created_at) &&
            std::floor(created_at) == created_at && created_at > 0.0 &&
            created_at <=
                static_cast<double>(std::numeric_limits<std::int64_t>::max()) &&
            std::isfinite(completed_at) &&
            std::floor(completed_at) == completed_at &&
            completed_at >= created_at &&
            completed_at <=
                static_cast<double>(std::numeric_limits<std::int64_t>::max()) &&
            std::isfinite(expires_at) && std::floor(expires_at) == expires_at &&
            expires_at > completed_at &&
            expires_at <=
                static_cast<double>(std::numeric_limits<std::int64_t>::max());
        const std::string schema = value.member_str("schema");
        // Accept v1 (pre-keyframe) and v2 (issue #177 provenance) snapshots.
        if ((schema != std::string(kVideoJobSchema) &&
             schema != std::string(kLegacyVideoJobSchema)) ||
            !IsVideoId(job->snapshot.id) || job->snapshot.id != directory_id ||
            !IsH3Model(job->snapshot.model) ||
            !ResolveDurationFrames(job->snapshot.seconds) || !valid_output ||
            !valid_numbers || expires_at <= static_cast<double>(now_value) ||
            value.member_str("status") != "completed") {
          std::filesystem::remove_all(entry.path(), filesystem_error);
          filesystem_error.clear();
          continue;
        }
        job->snapshot.progress = static_cast<int>(progress);
        job->snapshot.created_at = static_cast<std::int64_t>(created_at);
        job->snapshot.completed_at = static_cast<std::int64_t>(completed_at);
        job->snapshot.expires_at = static_cast<std::int64_t>(expires_at);
        // Optional v2 keyframe provenance; v1 documents simply carry none.
        if (const json::Value* keyframes = value.find("keyframes");
            keyframes != nullptr && keyframes->is_object()) {
          if (const json::Value* first = keyframes->find("first_frame");
              first != nullptr && first->is_object()) {
            job->snapshot.first_frame_sha256 = first->member_str("sha256");
          }
          if (const json::Value* last = keyframes->find("last_frame");
              last != nullptr && last->is_object()) {
            job->snapshot.last_frame_sha256 = last->member_str("sha256");
          }
        }
        if (job->snapshot.output_format == "mp4") {
          job->content_path = entry.path() / "output.mp4";
          job->media_type = "video/mp4";
        } else {
          job->content_path = entry.path() / "output.ppm";
          job->media_type = "image/x-portable-pixmap";
        }
        if (!IsSafeRegularContent(canonical_storage_root, job->content_path)) {
          std::filesystem::remove_all(entry.path(), filesystem_error);
          filesystem_error.clear();
          continue;
        }
        job->snapshot.status = VideoJobStatus::kCompleted;
        jobs.emplace(job->snapshot.id, std::move(job));
      } catch (...) {
        std::filesystem::remove_all(entry.path(), filesystem_error);
        filesystem_error.clear();
      }
    }
  }

  void SweepExpiredLocked() {
    const std::int64_t now_value = options.now();
    for (auto iterator = jobs.begin(); iterator != jobs.end();) {
      const auto& job = iterator->second;
      if (job->snapshot.expires_at > 0 &&
          job->snapshot.expires_at <= now_value &&
          job->snapshot.status != VideoJobStatus::kInProgress &&
          job->snapshot.status != VideoJobStatus::kQueued) {
        std::error_code ignored;
        std::filesystem::remove_all(job->directory, ignored);
        iterator = jobs.erase(iterator);
      } else {
        ++iterator;
      }
    }
  }

  void UpdateProgress(const std::shared_ptr<Job>& job, std::string_view phase,
                      int completed, int total) {
    const std::lock_guard<std::mutex> lock(mutex);
    if (job->deleted || job->snapshot.status != VideoJobStatus::kInProgress) {
      return;
    }
    job->snapshot.progress =
        std::max(job->snapshot.progress,
                 std::clamp(ProgressPercent(phase, completed, total), 1, 99));
    const int bucket =
        total > 0 ? static_cast<int>(10LL * completed / total) : 0;
    if (job->logged_phase != phase || bucket > job->logged_bucket) {
      job->logged_phase = phase;
      job->logged_bucket = bucket;
      Logger::Info("video", "job=" + job->snapshot.id +
                                " event=progress phase=" + std::string(phase) +
                                " completed=" + std::to_string(completed) +
                                " total=" + std::to_string(total) + " " +
                                Logger::MemoryStatus());
    }
  }

  struct ProgressContext {
    Impl* service{nullptr};
    std::shared_ptr<Job> job;
  };

  static void Progress(std::string_view phase, int completed, int total,
                       void* opaque) {
    auto* context = static_cast<ProgressContext*>(opaque);
    if (context != nullptr && context->service != nullptr) {
      context->service->UpdateProgress(context->job, phase, completed, total);
    }
  }

  void Run(const std::stop_token& stop) {
    while (!stop.stop_requested()) {
      std::shared_ptr<Job> job;
      bool started = true;
      {
        std::unique_lock<std::mutex> lock(mutex);
        condition.wait(lock,
                       [&] { return stop.stop_requested() || !queue.empty(); });
        if (stop.stop_requested()) {
          break;
        }
        job = queue.front();
        queue.pop_front();
        if (job->deleted) {
          continue;
        }
        active = job;
        job->snapshot.status = VideoJobStatus::kInProgress;
        job->snapshot.progress = 1;
        std::string persist_error;
        if (!Persist(job->snapshot, &persist_error)) {
          active.reset();
          WipeString(&job->request.prompt);
          job->snapshot.status = VideoJobStatus::kFailed;
          job->snapshot.completed_at = options.now();
          job->snapshot.expires_at =
              job->snapshot.completed_at + options.artifact_ttl.count();
          job->snapshot.error_code = "storage_error";
          job->snapshot.error_message = "cannot persist video job transition";
          (void)Persist(job->snapshot);
          started = false;
        }
      }
      if (!started) {
        condition.notify_all();
        continue;
      }

      const auto start_time = std::chrono::steady_clock::now();
      Logger::Info(
          "video",
          "job=" + job->snapshot.id + " event=started preset=" +
              job->request.parameters.preset + " size=" + job->request.size +
              " frames=" + std::to_string(job->request.parameters.frames) +
              " steps=" + std::to_string(job->request.parameters.evaluations) +
              " seed=" + std::to_string(job->request.seed) + " " +
              Logger::MemoryStatus());
      ext::VideoRequest generation{
          .model_root = options.model_root,
          .source_manifest = options.source_manifest,
          .output_path = job->directory / "output.mp4",
          .frames_directory = job->request.output_format == "ppm"
                                  ? job->directory / "frames"
                                  : std::filesystem::path(),
          .latents_directory = {},
          .prompt = {},
          .seed = job->request.seed,
          .parameters = job->request.parameters,
          .first_frame_path = job->first_frame_path,
          .last_frame_path = job->last_frame_path,
      };
      {
        // Delete can clear a queued/active prompt concurrently with admission.
        const std::lock_guard<std::mutex> lock(mutex);
        generation.prompt = std::move(job->request.prompt);
        WipeString(&job->request.prompt);
      }
      const std::string prompt_hash =
          crypto::Sha256Hex(std::span<const std::uint8_t>(
              reinterpret_cast<const std::uint8_t*>(generation.prompt.data()),
              generation.prompt.size()));
      std::string metadata_error;
      if (!WriteAtomic(job->directory / "parameters.json",
                       GenerationParametersJson(job->request.parameters,
                                                job->request.seed, prompt_hash),
                       &metadata_error)) {
        WipeString(&generation.prompt);
        const std::lock_guard<std::mutex> lock(mutex);
        active.reset();
        job->snapshot.status = VideoJobStatus::kFailed;
        job->snapshot.completed_at = options.now();
        job->snapshot.expires_at =
            job->snapshot.completed_at + options.artifact_ttl.count();
        job->snapshot.error_code = "storage_error";
        job->snapshot.error_message = "cannot persist video job parameters";
        (void)Persist(job->snapshot);
        condition.notify_all();
        continue;
      }
      ProgressContext progress{this, job};
      ext::VideoTelemetry telemetry;
      std::string error;
      bool success = false;
      try {
        success = options.runner(
            generation,
            [&] { return job->cancelled.load(std::memory_order_relaxed); },
            Progress, &progress, &telemetry, &error);
      } catch (const std::exception& exception) {
        error = exception.what();
      } catch (...) {
        error = "video generation backend failed unexpectedly";
      }
      WipeString(&generation.prompt);
      if (!success && !job->cancelled.load(std::memory_order_relaxed)) {
        Logger::Error("video", "job=" + job->snapshot.id +
                                   " event=backend_failed detail=" + error);
      }

      std::filesystem::path content_path;
      std::string media_type;
      bool output_ready =
          success && !job->cancelled.load(std::memory_order_relaxed);
      if (output_ready && job->request.output_format == "mp4") {
        content_path = job->directory / "output.mp4";
        media_type = "video/mp4";
      } else if (output_ready) {
        std::ostringstream filename;
        filename << "frame-" << std::setw(4) << std::setfill('0')
                 << job->request.parameters.selected_frames.front() << ".ppm";
        const std::filesystem::path generated =
            job->directory / "frames" / filename.str();
        content_path = job->directory / "output.ppm";
        std::error_code rename_error;
        std::filesystem::rename(generated, content_path, rename_error);
        if (!rename_error) {
          std::filesystem::remove_all(job->directory / "frames", rename_error);
        } else {
          output_ready = false;
        }
        media_type = "image/x-portable-pixmap";
      }
      if (output_ready) {
        output_ready =
            IsSafeRegularContent(canonical_storage_root, content_path);
      }
      bool storage_failure = false;
      if (output_ready) {
        std::string telemetry_error;
        if (!WriteAtomic(job->directory / "telemetry.json",
                         GenerationTelemetryJson(telemetry),
                         &telemetry_error)) {
          output_ready = false;
          storage_failure = true;
        }
      }

      VideoJobSnapshot snapshot;
      bool deleted = false;
      {
        const std::lock_guard<std::mutex> lock(mutex);
        active.reset();
        deleted = job->deleted;
        if (!deleted) {
          const std::int64_t completed_at = options.now();
          snapshot = job->snapshot;
          snapshot.completed_at = completed_at;
          snapshot.expires_at = completed_at + options.artifact_ttl.count();
          if (output_ready) {
            snapshot.status = VideoJobStatus::kCompleted;
            snapshot.progress = 100;
          } else if (job->cancelled.load(std::memory_order_relaxed)) {
            snapshot.status = VideoJobStatus::kCancelled;
            snapshot.error_code = "cancelled";
            snapshot.error_message = "video generation was cancelled";
          } else if (storage_failure) {
            snapshot.status = VideoJobStatus::kFailed;
            snapshot.error_code = "storage_error";
            snapshot.error_message = "cannot persist video job telemetry";
          } else {
            snapshot.status = VideoJobStatus::kFailed;
            snapshot.error_code = "generation_failed";
            snapshot.error_message = "video generation failed";
          }
          std::string persist_error;
          if (!Persist(snapshot, &persist_error)) {
            snapshot.status = VideoJobStatus::kFailed;
            snapshot.progress = std::min(snapshot.progress, 99);
            snapshot.error_code = "storage_error";
            snapshot.error_message = "cannot persist video job completion";
            (void)Persist(snapshot);
          }
          job->snapshot = snapshot;
          if (snapshot.status == VideoJobStatus::kCompleted) {
            job->content_path = std::move(content_path);
            job->media_type = std::move(media_type);
          }
        }
      }
      Logger::Log(snapshot.status == VideoJobStatus::kFailed ? LogLevel::kError
                                                             : LogLevel::kInfo,
                  "video",
                  "job=" + job->snapshot.id + " event=finished state=" +
                      (deleted ? std::string("deleted")
                               : std::string(ToString(snapshot.status))) +
                      " elapsed_ms=" +
                      std::to_string(
                          std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - start_time)
                              .count()) +
                      " error_code=" + snapshot.error_code + " " +
                      Logger::MemoryStatus());
      if (deleted) {
        std::error_code ignored;
        std::filesystem::remove_all(job->directory, ignored);
      } else {
        if (snapshot.status != VideoJobStatus::kCompleted) {
          std::error_code ignored;
          std::filesystem::remove(job->directory / "output.mp4", ignored);
          std::filesystem::remove(job->directory / "output.ppm", ignored);
          std::filesystem::remove_all(job->directory / "frames", ignored);
          std::filesystem::remove(job->directory / "telemetry.json", ignored);
        }
      }
      condition.notify_all();
    }
  }

  VideoJobServiceOptions options;
  bool ready{false};
  std::string initialization_error;
  std::filesystem::path canonical_storage_root;
  std::mutex mutex;
  std::condition_variable condition;
  std::map<std::string, std::shared_ptr<Job>, std::less<>> jobs;
  std::deque<std::shared_ptr<Job>> queue;
  std::shared_ptr<Job> active;
  std::jthread worker;
};

VideoJobService::VideoJobService(VideoJobServiceOptions options)
    : impl_(std::make_unique<Impl>(std::move(options))) {}

VideoJobService::~VideoJobService() = default;

bool VideoJobService::ready() const noexcept {
  return impl_ != nullptr && impl_->ready;
}

std::string VideoJobService::initialization_error() const {
  return impl_ == nullptr ? "video job service is unavailable"
                          : impl_->initialization_error;
}

bool VideoJobService::serves_model(std::string_view name) const {
  return IsH3Model(name) ||
         std::find(impl_->options.model_aliases.begin(),
                   impl_->options.model_aliases.end(),
                   std::string(name)) != impl_->options.model_aliases.end();
}

std::string VideoJobService::normalize_model(std::string_view name) const {
  if (IsH3Model(name))
    return std::string(name);
  return serves_model(name) ? "minimax-h3" : std::string(name);
}

const std::vector<std::string>& VideoJobService::model_aliases() const {
  return impl_->options.model_aliases;
}

VideoJobCreateResult VideoJobService::Create(const VideoJobRequest& request) {
  if (!ready()) {
    return {.result = VideoJobResult::kIoError,
            .job = std::nullopt,
            .error = initialization_error()};
  }
  if (!IsH3Model(request.model) || request.prompt.empty() ||
      request.prompt.find('\0') != std::string::npos ||
      (request.output_format != "mp4" && request.output_format != "ppm") ||
      !ValidateGenerationParameters(request.parameters, nullptr) ||
      !MatchesOutputContract(request)) {
    return {.result = VideoJobResult::kInvalid,
            .job = std::nullopt,
            .error = "invalid MiniMax H3 video job request"};
  }

  auto job = std::make_shared<Impl::Job>();
  job->request = request;
  job->snapshot.id = impl_->options.id_factory();
  job->snapshot.status = VideoJobStatus::kQueued;
  job->snapshot.created_at = impl_->options.now();
  job->snapshot.model = request.model;
  job->snapshot.size = request.size;
  job->snapshot.seconds = request.seconds;
  job->snapshot.output_format = request.output_format;
  if (!IsVideoId(job->snapshot.id)) {
    WipeString(&job->request.prompt);
    return {.result = VideoJobResult::kInvalid,
            .job = std::nullopt,
            .error = "video job ID factory returned an invalid ID"};
  }
  job->directory = impl_->options.storage_root / job->snapshot.id;

  VideoJobSnapshot admitted;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->SweepExpiredLocked();
    if (impl_->queue.size() >= impl_->options.queue_capacity) {
      WipeString(&job->request.prompt);
      return {.result = VideoJobResult::kQueueFull,
              .job = std::nullopt,
              .error = "MiniMax H3 video queue is full"};
    }
    if (impl_->jobs.contains(job->snapshot.id)) {
      WipeString(&job->request.prompt);
      return {.result = VideoJobResult::kInvalid,
              .job = std::nullopt,
              .error = "duplicate video job ID"};
    }
    std::error_code filesystem_error;
    const bool directory_exists =
        std::filesystem::exists(job->directory, filesystem_error);
    if (filesystem_error) {
      WipeString(&job->request.prompt);
      return {.result = VideoJobResult::kIoError,
              .job = std::nullopt,
              .error = "cannot inspect video job destination"};
    }
    if (directory_exists) {
      WipeString(&job->request.prompt);
      return {.result = VideoJobResult::kInvalid,
              .job = std::nullopt,
              .error = "video job destination already exists"};
    }
    // Stage keyframe anchors inside the job directory (issue #177). Uploaded
    // imagery rides the directory lifetime so DELETE and TTL expiry reclaim
    // it with the outputs; the snapshot carries SHA-256 provenance written
    // before Persist emits job.json.
    const auto stage_keyframe = [&](const std::vector<std::uint8_t>& png,
                                    std::string_view filename,
                                    std::filesystem::path* destination,
                                    std::string* sha256_out) {
      if (png.empty()) {
        return true;
      }
      *destination = job->directory / filename;
      std::error_code filesystem_failure;
      std::filesystem::create_directories(job->directory, filesystem_failure);
      if (filesystem_failure) {
        return false;
      }
      std::ofstream file(*destination, std::ios::binary | std::ios::trunc);
      if (!file) {
        return false;
      }
      file.write(reinterpret_cast<const char*>(png.data()),
                 static_cast<std::streamsize>(png.size()));
      file.close();
      if (!file) {
        return false;
      }
      *sha256_out = crypto::Sha256Hex(
          std::span<const std::uint8_t>(png.data(), png.size()));
      return true;
    };
    if (!stage_keyframe(request.first_frame_bytes, kFirstFrameFileName,
                        &job->first_frame_path,
                        &job->snapshot.first_frame_sha256) ||
        !stage_keyframe(request.last_frame_bytes, kLastFrameFileName,
                        &job->last_frame_path,
                        &job->snapshot.last_frame_sha256)) {
      std::error_code ignored;
      std::filesystem::remove_all(job->directory, ignored);
      WipeString(&job->request.prompt);
      return {.result = VideoJobResult::kIoError,
              .job = std::nullopt,
              .error = "cannot stage keyframe anchors"};
    }
    impl_->jobs.emplace(job->snapshot.id, job);
    impl_->queue.push_back(job);
    std::string persist_error;
    if (!impl_->Persist(job->snapshot, &persist_error)) {
      impl_->queue.pop_back();
      impl_->jobs.erase(job->snapshot.id);
      std::error_code ignored;
      std::filesystem::remove_all(job->directory, ignored);
      WipeString(&job->request.prompt);
      return {.result = VideoJobResult::kIoError,
              .job = std::nullopt,
              .error = std::move(persist_error)};
    }
    admitted = impl_->Snapshot(*job);
  }
  Logger::Info("video", "job=" + admitted.id + " event=queued preset=" +
                            request.parameters.preset);
  impl_->condition.notify_one();
  return {
      .result = VideoJobResult::kOk, .job = std::move(admitted), .error = {}};
}

VideoJobLookupResult VideoJobService::Get(std::string_view id) {
  if (!IsVideoId(id)) {
    return {.result = VideoJobResult::kNotFound,
            .job = std::nullopt,
            .error = "video job not found"};
  }
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->SweepExpiredLocked();
  const auto iterator = impl_->jobs.find(id);
  if (iterator == impl_->jobs.end()) {
    return {.result = VideoJobResult::kNotFound,
            .job = std::nullopt,
            .error = "video job not found"};
  }
  return {.result = VideoJobResult::kOk,
          .job = impl_->Snapshot(*iterator->second),
          .error = {}};
}

VideoJobContentResult VideoJobService::Content(std::string_view id) {
  std::shared_ptr<Impl::Job> job;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->SweepExpiredLocked();
    const auto iterator = impl_->jobs.find(id);
    if (iterator == impl_->jobs.end()) {
      return {.result = VideoJobResult::kNotFound,
              .content = std::nullopt,
              .error = "video job not found"};
    }
    job = iterator->second;
    if (job->snapshot.status != VideoJobStatus::kCompleted) {
      return {.result = VideoJobResult::kNotReady,
              .content = std::nullopt,
              .error = "video content is not ready"};
    }
  }
  std::uint64_t bytes = 0;
  if (!IsSafeRegularContent(impl_->canonical_storage_root, job->content_path,
                            &bytes)) {
    return {.result = VideoJobResult::kIoError,
            .content = std::nullopt,
            .error = "video content is unavailable"};
  }
  return {.result = VideoJobResult::kOk,
          .content =
              VideoJobContent{
                  .path = job->content_path,
                  .media_type = job->media_type,
                  .bytes = bytes,
              },
          .error = {}};
}

VideoJobLookupResult VideoJobService::Delete(std::string_view id) {
  std::shared_ptr<Impl::Job> job;
  VideoJobSnapshot snapshot;
  bool was_active = false;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->SweepExpiredLocked();
    const auto iterator = impl_->jobs.find(id);
    if (iterator == impl_->jobs.end()) {
      return {.result = VideoJobResult::kNotFound,
              .job = std::nullopt,
              .error = "video job not found"};
    }
    job = iterator->second;
    snapshot = job->snapshot;
    job->deleted = true;
    job->cancelled.store(true, std::memory_order_relaxed);
    WipeString(&job->request.prompt);
    was_active = impl_->active == job;
    std::erase(impl_->queue, job);
    impl_->jobs.erase(iterator);
  }
  if (!was_active) {
    std::error_code ignored;
    std::filesystem::remove_all(job->directory, ignored);
  }
  impl_->condition.notify_all();
  return {
      .result = VideoJobResult::kOk, .job = std::move(snapshot), .error = {}};
}

}  // namespace gufo::server::video_jobs_reference
