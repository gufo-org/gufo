#ifndef GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_DRIVE_KEEPER_H_
#define GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_DRIVE_KEEPER_H_

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/platform/mapped_file.hpp>
#include <memory>
#include <mutex>
#include <new>
#include <thread>

/* Keeps a drive out of its low-power states while tokens are generated from
 * resident weights (a streamed model's expert store does this itself).
 * Decoding then rarely reads the drive, and one left alone falls asleep: a
 * cold Engram row took 4.7 ms instead of 0.5 after 100 ms without a read, and
 * the GPU waited for it. From a Touch until kActive after the last one, a
 * thread reads one page past the OS cache every kPeriod, which is short
 * because other drives sleep after 30 ms. Without unbuffered reads it does
 * nothing. */
class DriveKeeper {
public:
  DriveKeeper() = default;
  DriveKeeper(const DriveKeeper&) = delete;
  DriveKeeper& operator=(const DriveKeeper&) = delete;
  ~DriveKeeper() { Stop(); }

  /* `file` must stay open until the first Touch returns. */
  void Touch(gufo::platform::PlatformFile file) {
    std::lock_guard<std::mutex> lock(mu_);
    if (stop_)
      return;
    last_ = Clock::now();
    if (!started_) {
      started_ = true;
      file_ = gufo::platform::ReopenUnbuffered(file);
      if (gufo::platform::FileValid(file_))
        thread_ = std::thread([this] { Loop(); });
    }
    if (asleep_)
      cv_.notify_one();
  }

  void Stop() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable())
      thread_.join();
    if (gufo::platform::FileValid(file_))
      gufo::platform::CloseFile(file_);
    file_ = gufo::platform::kInvalidFile;
  }

private:
  using Clock = std::chrono::steady_clock;
  static constexpr std::chrono::milliseconds kPeriod{10};
  static constexpr std::chrono::milliseconds kActive{250};
  static constexpr std::size_t kPage = 4096;

  struct Free {
    void operator()(std::byte* p) const {
      ::operator delete(p, std::align_val_t{kPage});
    }
  };

  void Loop() {
    const std::unique_ptr<std::byte, Free> page(static_cast<std::byte*>(
        ::operator new(kPage, std::align_val_t{kPage})));
    std::unique_lock<std::mutex> lock(mu_);
    while (!stop_) {
      if (Clock::now() - last_ > kActive) {
        asleep_ = true;
        cv_.wait(lock);
        asleep_ = false;
        continue;
      }
      lock.unlock();
      (void)gufo::platform::ReadFileAt(file_, page.get(), kPage, 0);
      lock.lock();
      cv_.wait_for(lock, kPeriod, [this] { return stop_; });
    }
  }

  std::mutex mu_;
  std::condition_variable cv_;
  std::thread thread_;
  gufo::platform::PlatformFile file_ = gufo::platform::kInvalidFile;
  Clock::time_point last_{};
  bool started_ = false;
  bool asleep_ = false;
  bool stop_ = false;
};

#endif  // GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_DRIVE_KEEPER_H_
