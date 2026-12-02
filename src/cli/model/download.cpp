#include "src/cli/model/download.hpp"

#include <gufo/http_client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iostream>
#include <list>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <thread>

#include "src/formats/json/cpp/json.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/platform/os/fs.hpp"
#include "src/platform/os/os_info.hpp"

namespace gufo::cli::model_download {
namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr std::size_t kFlushBytes = 8U << 20U;
constexpr int kMaximumAttempts = 10;

std::string Env(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr ? value : "";
}

fs::path HfHome() {
  if (const auto home = Env("HF_HOME"); !home.empty())
    return home;
  const auto cache = platform::UserCacheDirectory();
  return cache.empty() ? fs::path{} : cache / "huggingface";
}

std::string ReadFirstLine(const fs::path& path) {
  std::ifstream input(path);
  std::string line;
  std::getline(input, line);
  while (!line.empty() && (line.back() == '\r' || line.back() == ' '))
    line.pop_back();
  return line;
}

// RFC 3986 unreserved bytes and '/' stay; the rest become %XX.
std::string Escape(std::string_view path) {
  constexpr std::string_view kHex = "0123456789ABCDEF";
  std::string escaped;
  for (const char c : path) {
    const auto byte = static_cast<unsigned char>(c);
    const bool alpha = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    if (alpha || (c >= '0' && c <= '9') || c == '-' || c == '.' || c == '_' ||
        c == '~' || c == '/') {
      escaped += c;
    } else {
      escaped += '%';
      escaped += kHex[byte >> 4U];
      escaped += kHex[byte & 15U];
    }
  }
  return escaped;
}

GufoHttpBytes Span(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

std::string Bytes(std::uint64_t bytes) {
  std::array<char, 32> text{};
  const double value = static_cast<double>(bytes);
  if (value >= 1e9)
    std::snprintf(text.data(), text.size(), "%.2f GB", value / 1e9);
  else
    std::snprintf(text.data(), text.size(), "%.1f MB", value / 1e6);
  return text.data();
}

struct Chunk {
  std::uint64_t begin = 0;
  std::uint64_t end = 0;     // exclusive
  std::uint64_t cursor = 0;  // next byte to write
  bool done = false;
  bool active = false;
  int attempts = 0;
  Clock::time_point not_before{};
};

struct Job {
  Item item;
  fs::path part;
  fs::path progress;
  std::string resolve_url;
  std::string url;  // CDN location of a ranged file, once resolved
  bool ranged = false;
  bool resolving = false;
  int resolve_attempts = 0;
  Clock::time_point resolve_not_before{};
  std::vector<Chunk> chunks;
  std::size_t done = 0;
  int active = 0;
  std::unique_ptr<std::fstream> out;
  std::mutex out_mutex;  // workers of this job share `out`
  std::future<std::string> hash;
  bool hashing = false;
  bool finished = false;
  bool verified_once = false;
};

class Downloader;

// One request on its own worker thread. The main thread reads the results
// only after joining it.
struct Transfer {
  Downloader* owner = nullptr;
  Job* job = nullptr;
  Chunk* chunk = nullptr;  // null while resolving
  std::string url;
  std::string range;
  bool authenticate = false;
  std::vector<char> buffer;
  bool rejected = false;  // wrong status or more bytes than requested
  std::uint16_t status = 0;
  std::uint64_t total = 0;  // Content-Range total, while resolving
  std::string effective_url;
  std::int32_t code = GUFO_HTTP_OK;
  std::string error;  // the client's failure name
  std::thread thread;
};

class Downloader {
public:
  Downloader(const fs::path& store, const Options& options)
      : store_(store),
        options_(options),
        endpoint_(Endpoint()),
        token_(Token()),
        terminal_(platform::StderrIsTerminal()) {
    // An http:// endpoint may redirect between http and https.
    flags_ = endpoint_.starts_with("http://") ? 0U : GUFO_HTTP_HTTPS_ONLY;
  }

  void Run(const std::vector<Item>& items) {
    fs::create_directories(store_ / "blobs");
    fs::create_directories(store_ / "downloads");
    std::uint64_t needed = 0;
    for (const auto& item : items) {
      if (Present(item))
        continue;
      auto& job = jobs_.emplace_back();
      job.item = item;
      job.part = store_ / "downloads" / (item.sha256 + ".part");
      job.progress = store_ / "downloads" / (item.sha256 + ".progress");
      job.resolve_url = endpoint_ + "/" + item.repo + "/resolve/" +
                        item.revision + "/" + Escape(item.path);
      if (Reuse(job))
        continue;
      Prepare(job);
      for (const auto& chunk : job.chunks)
        needed += chunk.end - chunk.cursor;
    }
    if (jobs_.empty())
      return;
    if (reused_files_ > 0)
      std::cerr << "Reusing " << reused_files_ << " files ("
                << Bytes(reused_bytes_) << ") from " << HubCache().string()
                << "\n";
    const auto space = fs::space(store_);
    if (space.available < needed)
      throw std::runtime_error("downloading needs " + Bytes(needed) + ", but " +
                               store_.string() + " has " +
                               Bytes(space.available) + " free");
    total_ = needed;
    started_ = Clock::now();
    reported_ = started_;
    if (needed > 0)
      std::cerr << "Downloading " << Bytes(needed) << " over "
                << options_.connections << " connections\n";
    Loop();
    Report(true);
  }

private:
  // Already in the store: blobs are only ever written after verification.
  bool Present(const Item& item) {
    std::error_code ec;
    const auto blob = store_ / "blobs" / item.sha256;
    return fs::is_regular_file(blob, ec) &&
           fs::file_size(blob, ec) == item.size;
  }

  // Links a matching blob of the Hugging Face cache instead of downloading
  // it (a reflink where no hard link reaches it, as across btrfs subvolumes;
  // a copy only where neither can); it is verified like a download.
  bool Reuse(Job& job) {
    const auto hub = HubCache();
    if (hub.empty())
      return false;
    const auto& repo = job.item.repo;
    const auto slash = repo.find('/');
    const auto cached =
        hub /
        ("models--" + repo.substr(0, slash) + "--" + repo.substr(slash + 1)) /
        "blobs" / job.item.sha256;
    std::error_code ec;
    if (!fs::is_regular_file(cached, ec) ||
        fs::file_size(cached, ec) != job.item.size)
      return false;
    fs::remove(job.part, ec);
    fs::remove(job.progress, ec);
    fs::create_hard_link(cached, job.part, ec);
    if (ec && !platform::CloneFile(cached, job.part, ec)) {
      ec.clear();
      fs::copy_file(cached, job.part, ec);
      if (ec)
        return false;
    }
    ++reused_files_;
    reused_bytes_ += job.item.size;
    StartHash(job);
    return true;
  }

  // Splits the file into ranges and recovers the ones a previous run wrote.
  void Prepare(Job& job) {
    const auto size = job.item.size;
    const auto chunk = options_.chunk_bytes;
    job.ranged = size > chunk;
    // A retry after a SHA-256 mismatch prepares the job again.
    job.chunks.clear();
    job.done = 0;
    for (std::uint64_t begin = 0; begin < size; begin += chunk)
      job.chunks.push_back({begin, std::min(size, begin + chunk), begin});
    std::error_code ec;
    bool resumed = false;
    if (fs::is_regular_file(job.part, ec) &&
        fs::file_size(job.part, ec) == size && fs::exists(job.progress, ec)) {
      try {
        std::ifstream input(job.progress, std::ios::binary);
        std::ostringstream text;
        text << input.rdbuf();
        const auto state = json::parse(text.str());
        if (state.member_double("size") == static_cast<double>(size) &&
            state.member_double("chunk") == static_cast<double>(chunk)) {
          if (const auto* done = state.find("done"); done && done->is_array()) {
            for (const auto& index : done->items()) {
              const auto i = index.as_size(job.chunks.size());
              if (i < job.chunks.size() && !job.chunks[i].done) {
                job.chunks[i].done = true;
                job.chunks[i].cursor = job.chunks[i].end;
                ++job.done;
              }
            }
          }
          resumed = true;
        }
      } catch (const std::exception&) {
        resumed = false;
      }
    }
    if (!resumed) {
      for (auto& item : job.chunks) {
        item.done = false;
        item.cursor = item.begin;
      }
      job.done = 0;
      fs::remove(job.progress, ec);
      // A new file: the old one may be a hard link into the Hugging Face
      // cache, which must not be truncated.
      fs::remove(job.part, ec);
      {
        std::ofstream create(job.part, std::ios::binary | std::ios::trunc);
      }
      fs::resize_file(job.part, size);
    } else if (job.done > 0) {
      std::cerr << "Resuming " << job.item.path << "\n";
    }
    if (job.chunks.empty() || job.done == job.chunks.size())
      StartHash(job);
  }

  void SaveProgress(const Job& job) {
    auto done = json::Value::array();
    for (std::size_t i = 0; i < job.chunks.size(); ++i) {
      if (job.chunks[i].done)
        done.push_back(i);
    }
    auto state = json::Value::object();
    state["size"] = job.item.size;
    state["chunk"] = options_.chunk_bytes;
    state["done"] = std::move(done);
    auto temporary = job.progress;
    temporary += ".tmp";
    {
      std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
      output << state.dump();
    }
    fs::rename(temporary, job.progress);
  }

  void StartHash(Job& job) {
    job.out.reset();
    job.hashing = true;
    job.hash = std::async(std::launch::async, [path = job.part] {
      return crypto::Sha256FileHex(path);
    });
  }

  void FinishHash(Job& job) {
    job.hashing = false;
    const auto digest = job.hash.get();
    std::error_code ec;
    if (digest == job.item.sha256) {
      fs::rename(job.part, store_ / "blobs" / job.item.sha256);
      fs::remove(job.progress, ec);
      job.finished = true;
      return;
    }
    fs::remove(job.progress, ec);
    if (job.verified_once)
      throw std::runtime_error(job.item.repo + "/" + job.item.path +
                               ": SHA-256 " + digest + " does not match " +
                               job.item.sha256);
    // One fresh download: a resumed or cached copy may have been damaged.
    job.verified_once = true;
    fs::remove(job.part, ec);
    total_ += job.item.size;
    Prepare(job);
  }

  // Runs one transfer on its worker thread: one connection, each with its
  // own TCP window. The low-speed limit also covers connecting and waiting
  // for the head; a stopped downloader cancels every worker within a second.
  void Work(Transfer& transfer) noexcept {
    try {
      const std::string range = "bytes=" + transfer.range;
      const std::string authorization = "Bearer " + token_;
      std::vector<GufoHttpHeader> headers{
          {Span("User-Agent"), Span("gufo-model")},
          {Span("Range"), Span(range)}};
      // The client sends the token only while redirects keep the endpoint's
      // scheme, host and port.
      if (transfer.authenticate && !token_.empty())
        headers.push_back({Span("Authorization"), Span(authorization)});
      GufoHttpRequest request{};
      request.method = GUFO_HTTP_GET;
      request.url = Span(transfer.url);
      request.headers = headers.data();
      request.header_count = headers.size();
      request.connect_timeout_ms = 30000;
      request.max_body_bytes = UINT64_MAX;  // OnBody checks the range
      request.flags = flags_;
      request.max_redirects = 30;
      request.low_speed_bytes = 1024;
      request.low_speed_seconds = 60;
      request.head = OnHead;
      request.cancelled = [](void* context) noexcept {
        return static_cast<Transfer*>(context)->owner->stop_.load() ? 1 : 0;
      };
      const GufoHttpBodySink discard = [](void*, const std::uint8_t*,
                                          std::size_t) noexcept { return 0; };
      std::uint16_t status = 0;
      const char* error = nullptr;
      transfer.code =
          gufo_http_fetch(&request, transfer.chunk ? OnBody : discard,
                          &transfer, &status, &error);
      if (transfer.code == GUFO_HTTP_FAILED)
        transfer.error = error;
    } catch (...) {
      transfer.code = GUFO_HTTP_FAILED;
      transfer.error = "internal_error";
    }
  }

  // The final response: its status, its URL and, while resolving, the
  // Content-Range total. A server that ignores the range must not overwrite
  // other ranges.
  static int OnHead(void* context, const GufoHttpResponse* response) noexcept {
    auto& transfer = *static_cast<Transfer*>(context);
    transfer.status = response->status;
    try {
      transfer.effective_url.assign(
          reinterpret_cast<const char*>(response->url.data), response->url.len);
    } catch (...) {
      return 1;
    }
    for (const auto& header :
         std::span(response->headers, response->header_count)) {
      const std::string_view name(
          reinterpret_cast<const char*>(header.name.data), header.name.len);
      const std::string_view value(
          reinterpret_cast<const char*>(header.value.data), header.value.len);
      const auto slash = value.rfind('/');
      if (name == "content-range" && slash != std::string_view::npos)
        transfer.total = std::strtoull(
            std::string(value.substr(slash + 1)).c_str(), nullptr, 10);
    }
    if (const auto* chunk = transfer.chunk) {
      const bool whole =
          chunk->cursor == 0 && chunk->end == transfer.job->item.size;
      if (transfer.status != 206 && !(transfer.status == 200 && whole)) {
        transfer.rejected = true;
        return 1;
      }
    }
    return 0;
  }

  // Writes the buffer at the chunk's cursor. The job's workers share its
  // file, so every access to it holds the job's lock.
  void Flush(Transfer& transfer) {
    if (transfer.buffer.empty())
      return;
    {
      const std::lock_guard lock(transfer.job->out_mutex);
      auto& out = *transfer.job->out;
      out.seekp(static_cast<std::streamoff>(transfer.chunk->cursor));
      out.write(transfer.buffer.data(),
                static_cast<std::streamsize>(transfer.buffer.size()));
      if (!out)
        throw std::runtime_error("cannot write " + transfer.job->part.string());
    }
    transfer.chunk->cursor += transfer.buffer.size();
    done_bytes_ += transfer.buffer.size();
    transfer.buffer.clear();
  }

  static int OnBody(void* context, const std::uint8_t* data,
                    std::size_t bytes) noexcept {
    auto* transfer = static_cast<Transfer*>(context);
    auto* chunk = transfer->chunk;
    if (transfer->rejected ||
        chunk->cursor + transfer->buffer.size() + bytes > chunk->end) {
      transfer->rejected = true;
      return 1;
    }
    try {
      transfer->buffer.insert(transfer->buffer.end(), data, data + bytes);
      if (transfer->buffer.size() >= kFlushBytes)
        transfer->owner->Flush(*transfer);
    } catch (...) {
      return 1;
    }
    return 0;
  }

  void StartResolve(Job& job) {
    // One byte proves access and the size; the body is dropped.
    auto transfer = std::make_unique<Transfer>();
    transfer->job = &job;
    transfer->url = job.resolve_url;
    transfer->authenticate = true;
    transfer->range = "0-0";
    job.resolving = true;
    Add(std::move(transfer));
  }

  void StartChunk(Job& job, Chunk& chunk) {
    if (!job.out) {
      job.out = std::make_unique<std::fstream>(
          job.part, std::ios::binary | std::ios::in | std::ios::out);
      if (!*job.out)
        throw std::runtime_error("cannot open " + job.part.string());
    }
    auto transfer = std::make_unique<Transfer>();
    transfer->job = &job;
    transfer->chunk = &chunk;
    // A ranged file goes straight to its CDN location, without the token.
    transfer->url = job.ranged ? job.url : job.resolve_url;
    transfer->authenticate = !job.ranged;
    transfer->range =
        std::to_string(chunk.cursor) + "-" + std::to_string(chunk.end - 1);
    transfer->buffer.reserve(kFlushBytes + (512U << 10U));
    chunk.active = true;
    ++job.active;
    Add(std::move(transfer));
  }

  void Add(std::unique_ptr<Transfer> transfer) {
    transfer->owner = this;
    auto* started = transfer.get();
    active_.push_back(std::move(transfer));
    started->thread = std::thread([this, started] {
      Work(*started);
      {
        const std::lock_guard lock(finished_mutex_);
        finished_.push_back(started);
      }
      finished_ready_.notify_one();
    });
  }

  // Starts work until every connection is busy, in file order so files
  // complete, and get hashed, one after another.
  void Fill() {
    const auto now = Clock::now();
    for (auto& job : jobs_) {
      if (active_.size() >= options_.connections)
        return;
      if (job.finished || job.hashing || job.done == job.chunks.size())
        continue;
      if (job.ranged && job.url.empty()) {
        if (!job.resolving && now >= job.resolve_not_before)
          StartResolve(job);
        continue;
      }
      for (auto& chunk : job.chunks) {
        if (active_.size() >= options_.connections)
          return;
        if (!chunk.done && !chunk.active && now >= chunk.not_before)
          StartChunk(job, chunk);
      }
    }
  }

  static Clock::time_point Backoff(int attempts) {
    return Clock::now() + std::chrono::seconds(std::min(30, 1 << attempts));
  }

  std::string Describe(const Transfer& transfer) const {
    const auto status = transfer.status;
    const auto& item = transfer.job->item;
    std::string where =
        item.repo + "@" + item.revision.substr(0, 12) + " " + item.path + ": ";
    if (status == 401 || status == 403)
      return where + "access denied (HTTP " + std::to_string(status) +
             "). Accept the model's terms on Hugging Face and set HF_TOKEN.";
    if (status == 404)
      return where + "not found at the pinned revision (HTTP 404)";
    if (status >= 400)
      return where + "HTTP " + std::to_string(status);
    if (transfer.code == GUFO_HTTP_FAILED)
      return where + transfer.error;
    return where + "unexpected response";
  }

  // On the main thread, after the worker joined.
  void Complete(Transfer& transfer) {
    auto& job = *transfer.job;
    const bool ok = transfer.code == GUFO_HTTP_OK;
    const auto status = transfer.status;
    if (transfer.chunk == nullptr) {
      job.resolving = false;
      if (ok && (status == 206 || status == 200)) {
        if (status == 206 && transfer.total != job.item.size)
          throw std::runtime_error(
              Describe(transfer) + " is " + std::to_string(transfer.total) +
              " bytes; the lock says " + std::to_string(job.item.size));
        job.url = transfer.effective_url;
        return;
      }
      if (status == 401 || status == 403 || status == 404 ||
          ++job.resolve_attempts > kMaximumAttempts)
        throw std::runtime_error(Describe(transfer));
      job.resolve_not_before = Backoff(job.resolve_attempts);
      return;
    }
    auto& chunk = *transfer.chunk;
    chunk.active = false;
    --job.active;
    if (!transfer.rejected)
      Flush(transfer);
    if (ok && !transfer.rejected && chunk.cursor == chunk.end) {
      chunk.done = true;
      ++job.done;
      {
        const std::lock_guard lock(job.out_mutex);
        job.out->flush();
      }
      SaveProgress(job);
      if (job.done == job.chunks.size() && job.active == 0)
        StartHash(job);
      return;
    }
    if (ok && !transfer.rejected && status < 400) {
      // A short body without an error: retry the remainder.
    } else if (job.ranged &&
               (status == 401 || status == 403 || status == 410)) {
      // The signed CDN location expired: resolve the file again, once for
      // all the chunks that used it. The others retry after the resolve.
      if (transfer.url == job.url) {
        if (++job.resolve_attempts > kMaximumAttempts)
          throw std::runtime_error(Describe(transfer));
        job.url.clear();
      }
    } else if (status == 401 || status == 403 || status == 404 ||
               status == 416) {
      throw std::runtime_error(Describe(transfer));
    }
    if (++chunk.attempts > kMaximumAttempts)
      throw std::runtime_error(Describe(transfer));
    chunk.not_before = Backoff(chunk.attempts);
  }

  void Report(bool last) {
    if (total_ == 0)
      return;
    const auto now = Clock::now();
    if (!last && now - reported_ < (terminal_ ? std::chrono::milliseconds(250)
                                              : std::chrono::seconds(15)))
      return;
    reported_ = now;
    const double seconds =
        std::chrono::duration<double>(now - started_).count();
    const std::uint64_t done = done_bytes_;
    const double rate = seconds > 0 ? static_cast<double>(done) / seconds : 0.0;
    std::array<char, 64> speed{};
    std::snprintf(speed.data(), speed.size(), "%.0f MB/s", rate / 1e6);
    std::string text;
    if (last) {
      std::array<char, 32> elapsed{};
      std::snprintf(elapsed.data(), elapsed.size(), "%.1f s", seconds);
      text = "Downloaded " + Bytes(done) + " in " + elapsed.data() + " (" +
             speed.data() + ")";
    } else {
      text = Bytes(done) + " / " + Bytes(total_) + "  " + speed.data();
      if (rate > 0) {
        const auto left = static_cast<long long>(
            static_cast<double>(total_ - std::min(total_, done)) / rate);
        text += "  " + std::to_string(left / 60) + "m" +
                std::to_string(left % 60) + "s left";
      }
    }
    if (terminal_)
      std::cerr << "\r\033[K" << text << (last ? "\n" : "") << std::flush;
    else
      std::cerr << text << "\n";
  }

  void Loop() {
    while (true) {
      for (auto& job : jobs_) {
        if (job.hashing && job.hash.wait_for(std::chrono::seconds(0)) ==
                               std::future_status::ready)
          FinishHash(job);
      }
      if (std::ranges::all_of(jobs_,
                              [](const Job& job) { return job.finished; }))
        return;
      Fill();
      std::vector<Transfer*> finished;
      {
        std::unique_lock lock(finished_mutex_);
        finished_ready_.wait_for(lock, std::chrono::milliseconds(100),
                                 [this] { return !finished_.empty(); });
        finished.swap(finished_);
      }
      for (auto* done : finished) {
        done->thread.join();
        const auto found = std::ranges::find_if(
            active_, [&](const auto& t) { return t.get() == done; });
        auto transfer = std::move(*found);
        active_.erase(found);
        Complete(*transfer);
      }
      Report(false);
    }
  }

public:
  ~Downloader() {
    stop_ = true;
    for (auto& transfer : active_) {
      if (transfer->thread.joinable())
        transfer->thread.join();
    }
    for (auto& job : jobs_) {
      if (job.hashing)
        job.hash.wait();
    }
  }

private:
  fs::path store_;
  Options options_;
  std::string endpoint_;
  std::string token_;
  std::uint32_t flags_ = 0;
  std::list<Job> jobs_;  // stable addresses for transfers
  std::vector<std::unique_ptr<Transfer>> active_;
  std::atomic<bool> stop_{false};
  std::mutex finished_mutex_;
  std::condition_variable finished_ready_;
  std::vector<Transfer*> finished_;  // workers that ended, not yet joined
  bool terminal_ = false;
  std::size_t reused_files_ = 0;
  std::uint64_t reused_bytes_ = 0;
  std::uint64_t total_ = 0;
  std::atomic<std::uint64_t> done_bytes_{0};
  Clock::time_point started_{};
  Clock::time_point reported_{};
};
}  // namespace

std::string Endpoint() {
  auto endpoint = Env("HF_ENDPOINT");
  if (endpoint.empty())
    endpoint = "https://huggingface.co";
  while (endpoint.ends_with('/'))
    endpoint.pop_back();
  return endpoint;
}

std::string Token() {
  if (auto token = Env("HF_TOKEN"); !token.empty())
    return token;
  const auto home = HfHome();
  return home.empty() ? std::string{} : ReadFirstLine(home / "token");
}

fs::path HubCache() {
  if (const auto cache = Env("HF_HUB_CACHE"); !cache.empty())
    return cache;
  const auto home = HfHome();
  return home.empty() ? fs::path{} : home / "hub";
}

std::string Get(const std::string& url, std::uint64_t limit) {
  const auto token = Token();
  const std::string authorization = "Bearer " + token;
  std::vector<GufoHttpHeader> headers{{Span("User-Agent"), Span("gufo-model")}};
  // The client sends the token only while redirects keep the first
  // request's scheme, host and port.
  if (!token.empty())
    headers.push_back({Span("Authorization"), Span(authorization)});
  GufoHttpRequest request{};
  request.method = GUFO_HTTP_GET;
  request.url = Span(url);
  request.headers = headers.data();
  request.header_count = headers.size();
  request.connect_timeout_ms = 30000;
  request.total_timeout_ms = 300000;
  request.max_body_bytes = limit;
  request.flags = Endpoint().starts_with("http://") ? 0U : GUFO_HTTP_HTTPS_ONLY;
  request.max_redirects = 30;
  std::pair<std::string, core::ffi::CallbackFailure> body;
  const GufoHttpBodySink append = [](void* context, const std::uint8_t* data,
                                     std::size_t len) noexcept {
    auto& state = *static_cast<decltype(body)*>(context);
    return state.second.Guard(1, [&] {
      state.first.append(reinterpret_cast<const char*>(data), len);
      return 0;
    });
  };
  std::uint16_t status = 0;
  const char* error = nullptr;
  const auto code = gufo_http_fetch(&request, append, &body, &status, &error);
  body.second.Rethrow();
  if (code != GUFO_HTTP_OK)
    throw std::runtime_error("cannot read " + url + ": " + error);
  if (status >= 400)
    throw std::runtime_error("cannot read " + url + ": HTTP " +
                             std::to_string(status));
  return std::move(body.first);
}

std::string EscapePath(std::string_view path) {
  return Escape(path);
}

void Fetch(const std::vector<Item>& items, const fs::path& store,
           const Options& options) {
  Downloader downloader(store, options);
  downloader.Run(items);
}

}  // namespace gufo::cli::model_download
