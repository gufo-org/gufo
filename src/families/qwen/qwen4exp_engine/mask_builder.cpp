#include "src/families/qwen/qwen4exp_engine/mask_builder.hpp"

#include <exception>
#include <utility>
#include <vector>

namespace gufo::models::qwen4exp {

MaskBuilder::~MaskBuilder() {
  {
    const std::lock_guard lock(mutex_);
    stop_ = true;
    tasks_.clear();
  }
  ready_.notify_all();
  if (worker_.joinable())
    worker_.join();
}

std::shared_future<void> MaskBuilder::Build(
    sampling::SamplerState sampler, std::span<const std::int32_t> chain) {
  std::packaged_task<void()> task([sampler = std::move(sampler),
                                   chain = std::vector<std::int32_t>(
                                       chain.begin(), chain.end())]() mutable {
    try {
      for (const auto token : chain) {
        const auto id = static_cast<sampling::TokenId>(token);
        if (!sampler.AllowsToken(id))
          return;  // nothing reads the later rows
        sampler.Accept(id);
        (void)sampler.NeedsConstraintMask();
      }
    } catch (const std::exception&) {
      // The selection that needs the mask builds it again and reports it.
    }
  });
  auto done = task.get_future().share();
  {
    const std::lock_guard lock(mutex_);
    if (!worker_.joinable())
      worker_ = std::thread([this] { Run(); });
    tasks_.push_back(std::move(task));
  }
  ready_.notify_one();
  return done;
}

void MaskBuilder::Run() {
  std::unique_lock lock(mutex_);
  for (;;) {
    ready_.wait(lock, [this] { return stop_ || !tasks_.empty(); });
    if (stop_)
      return;
    auto task = std::move(tasks_.front());
    tasks_.pop_front();
    lock.unlock();
    task();
    lock.lock();
  }
}

}  // namespace gufo::models::qwen4exp
