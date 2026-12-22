// One launch of a screened output head (qwen4exp_mmq_*_screen_head_preq): its
// selections and row masks, and the checks of the rows it keeps against the
// full head's logits.
#ifndef GUFO_TESTS_FAMILIES_QWEN_QWEN4EXP_SCREEN_CASE_HPP_
#define GUFO_TESTS_FAMILIES_QWEN_QWEN4EXP_SCREEN_CASE_HPP_

#include <gufo/ext/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

class ScreenCase {
public:
  /// Inputs select different widths from `top` up, every other one within a
  /// span of its best logit that a few of them reach. `masked`: every input
  /// takes a quiet mask (its five largest logits and a spread of rows; every
  /// third one with an unbounded penalty), odd
  /// ones an allowed mask without some of the largest logits and a third of
  /// the rows, and input 3 one of forty rows.
  ScreenCase(const std::vector<float>& want, int rows, int n, int top,
             bool masked)
      : rows_(rows), words_((rows + 31) / 32), selections_(n) {
    std::vector<unsigned> masks(std::size_t{2} * n * words_ + 1, 0);
    for (int t = 0; t < n; ++t) {
      auto& s = selections_[t];
      s = {static_cast<std::uint32_t>(std::min(top + t, 64)), -1, -1,
           std::numeric_limits<float>::infinity(),
           t % 3 == 0 ? std::numeric_limits<float>::infinity() : 0.5F * t};
      const float* w = &want[std::size_t{1} * t * rows];
      if ((t + top) % 2 == 0) {
        std::vector<float> finite;
        std::copy_if(w, w + rows, std::back_inserter(finite),
                     [](float v) { return std::isfinite(v); });
        if (finite.size() > 8) {
          std::ranges::nth_element(finite, finite.begin() + 7,
                                   std::greater<>());
          s.span = std::ranges::max(finite) - finite[7];
        }
      }
      if (!masked)
        continue;
      std::vector<int> order(rows);
      for (int r = 0; r < rows; ++r)
        order[r] = r;
      std::partial_sort(
          order.begin(), order.begin() + 8, order.end(),
          [&](int a, int b) { return w[a] > w[b] || (w[a] == w[b] && a < b); });
      const auto put = [&](int slot, int r, bool set) {
        auto& word = masks[std::size_t{1} * slot * words_ + r / 32];
        word = set ? word | 1U << (r % 32) : word & ~(1U << (r % 32));
      };
      s.quiet = 2 * t;
      for (int i = 0; i < 5; ++i)
        put(s.quiet, order[i], true);
      for (int r = 7; r < rows; r += 397)
        put(s.quiet, r, true);
      if (t % 2 == 0)
        continue;
      s.allowed = 2 * t + 1;
      for (int r = 0; r < rows; ++r)
        put(s.allowed, r, t == 3 ? r % (rows / 40) == 0 : r % 3 != 0);
      for (const int i : {1, 5, 6})
        put(s.allowed, order[i], false);
    }
    masks_ = masks;
    device_selections_ = Copy(selections_);
    device_masks_ = Copy(masks_);
    void* host = nullptr;
    Check(hipHostMalloc(
              &host,
              sizeof(qwen4exp_mmq_screen_entry) * QWEN4EXP_MMQ_SCREEN_KEPT * n,
              hipHostMallocMapped) == hipSuccess,
          "kept rows");
    host_.reset(static_cast<qwen4exp_mmq_screen_entry*>(host));
    void* mapped = nullptr;
    Check(hipHostGetDevicePointer(&mapped, host, 0) == hipSuccess, "mapping");
    kept_ = static_cast<qwen4exp_mmq_screen_entry*>(mapped);
  }

  const qwen4exp_mmq_screen_selection* selections() const {
    return device_selections_.get();
  }
  const unsigned* masks() const { return device_masks_.get(); }
  qwen4exp_mmq_screen_entry* kept() const { return kept_; }
  void Clear() const {
    std::memset(host_.get(), 0xFF,
                sizeof(qwen4exp_mmq_screen_entry) * QWEN4EXP_MMQ_SCREEN_KEPT *
                    selections_.size());
  }

  /// Checks the finished launch's rows; returns how many an input kept.
  std::size_t Verify(const std::vector<float>& want,
                     const std::string& where) const {
    constexpr float kInf = std::numeric_limits<float>::infinity();
    std::size_t total = 0;
    for (std::size_t t = 0; t < selections_.size(); ++t) {
      const auto& s = selections_[t];
      const float* w = &want[t * rows_];
      const auto* e = host_.get() + t * QWEN4EXP_MMQ_SCREEN_KEPT;
      const auto at = " of input " + std::to_string(t) + where;
      const auto allowed = [&](int r) {
        return s.allowed < 0 || Bit(s.allowed, r);
      };
      Check(e[0].row == 0, "no header" + at);
      const float threshold = e[0].value;
      std::vector<float> counted;
      std::size_t reach = 0;
      for (int r = 0; r < rows_; ++r) {
        if (!std::isfinite(w[r]) || !allowed(r))
          continue;
        reach += w[r] >= threshold;
        const bool quiet = s.quiet >= 0 && Bit(s.quiet, r);
        if (!quiet || std::isfinite(s.penalty))
          counted.push_back(quiet ? w[r] - s.penalty : w[r]);
      }
      float cut = -kInf;
      if (counted.size() >= s.top) {
        std::ranges::nth_element(counted, counted.begin() + (s.top - 1),
                                 std::greater<>());
        cut = counted[s.top - 1];
      }
      if (!counted.empty())
        cut = std::max(cut, std::ranges::max(counted) - s.span);
      Check(threshold <= cut, "threshold above the selection" + at);
      std::vector<bool> seen(rows_);
      std::size_t kept = 0;
      for (int i = 1; i < QWEN4EXP_MMQ_SCREEN_KEPT && e[i].row != UINT32_MAX;
           ++i, ++kept) {
        const auto r = static_cast<int>(e[i].row);
        Check(r < rows_ && !seen[r], "row listed twice" + at);
        seen[r] = true;
        Check(allowed(r) && e[i].value >= threshold &&
                  std::bit_cast<std::uint32_t>(e[i].value) ==
                      std::bit_cast<std::uint32_t>(w[r]),
              "wrong logit of row " + std::to_string(r) + at);
      }
      Check(kept == std::min<std::size_t>(reach, QWEN4EXP_MMQ_SCREEN_KEPT - 1),
            "kept " + std::to_string(kept) + " of " + std::to_string(reach) +
                " rows" + at);
      total += kept;
    }
    return total / selections_.size();
  }

  using ProjectRows = int (*)(const void*, const void*, int, int,
                              const int32_t*, int, float*, hipStream_t);
  /// Checks `project`'s logits of the first input `x` for a spread of head
  /// rows in no order, both lists in mapped memory.
  void VerifyRows(ProjectRows project, const void* head, const void* x,
                  int cols, const std::vector<float>& want,
                  const std::string& where) const {
    struct Lists {
      std::int32_t rows[512];
      float logits[512];
    };
    void* memory = nullptr;
    Check(hipHostMalloc(&memory, sizeof(Lists), hipHostMallocMapped) ==
              hipSuccess,
          "listed rows");
    const std::unique_ptr<Lists, FreeHost> host(static_cast<Lists*>(memory));
    void* mapped = nullptr;
    Check(hipHostGetDevicePointer(&mapped, memory, 0) == hipSuccess, "mapping");
    auto* lists = static_cast<Lists*>(mapped);
    int count = 0;
    for (int r = rows_ - 1; r >= 0 && count < 511; r -= 1 + r % 23)
      host->rows[count++] = r;
    host->rows[count++] = 0;
    Check(project(head, x, rows_, cols, lists->rows, count, lists->logits,
                  nullptr) == 0 &&
              hipDeviceSynchronize() == hipSuccess,
          "listed rows" + where);
    for (int i = 0; i < count; ++i)
      Check(
          std::bit_cast<std::uint32_t>(host->logits[i]) ==
              std::bit_cast<std::uint32_t>(want[host->rows[i]]),
          "wrong logit of listed row " + std::to_string(host->rows[i]) + where);
    Check(project(head, x, rows_, cols, lists->rows, 0, lists->logits,
                  nullptr) != 0,
          "an empty list was accepted" + where);
  }

private:
  struct Free {
    void operator()(void* p) const { (void)hipFree(p); }
  };
  struct FreeHost {
    void operator()(void* p) const { (void)hipHostFree(p); }
  };
  static void Check(bool ok, const std::string& what) {
    if (!ok)
      throw std::runtime_error(what);
  }
  template<typename T>
  static std::unique_ptr<T, Free> Copy(const std::vector<T>& host) {
    T* p = nullptr;
    Check(hipMalloc(&p, host.size() * sizeof(T)) == hipSuccess, "allocate");
    std::unique_ptr<T, Free> device(p);
    Check(hipMemcpy(p, host.data(), host.size() * sizeof(T),
                    hipMemcpyHostToDevice) == hipSuccess,
          "upload");
    return device;
  }
  bool Bit(int slot, int r) const {
    return (masks_[std::size_t{1} * slot * words_ + r / 32] >> (r % 32) & 1U) !=
           0;
  }

  int rows_, words_;
  std::vector<qwen4exp_mmq_screen_selection> selections_;
  std::vector<unsigned> masks_;
  std::unique_ptr<qwen4exp_mmq_screen_selection, Free> device_selections_;
  std::unique_ptr<unsigned, Free> device_masks_;
  std::unique_ptr<qwen4exp_mmq_screen_entry, FreeHost> host_;
  qwen4exp_mmq_screen_entry* kept_{nullptr};
};

#endif  // GUFO_TESTS_FAMILIES_QWEN_QWEN4EXP_SCREEN_CASE_HPP_
