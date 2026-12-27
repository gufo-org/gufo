// On-device check of gufo::npu::BfpGemm: bf16 x bfp16 products against a
// double reference over shapes that pad rows, inputs and outputs, then the
// timing of prefill-sized products. Skips (77) without an NPU.
// Usage: npu_bfp_device_test <bfpgemm dir>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <latch>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "src/platform/npu/bfp_gemm.hpp"

namespace npu = gufo::npu;

namespace {

double RelativeError(const std::vector<float>& y,
                     const std::vector<double>& ref) {
  double num = 0, den = 0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    num += (y[i] - ref[i]) * (y[i] - ref[i]);
    den += ref[i] * ref[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

}  // namespace

// Entering a program, before a product or while another thread's run, leaves
// the products of both row bands as they are.
bool EnterChangesNothing(npu::BfpGemm& gemm) {
  constexpr int kN = 512, kK = 512, kRows = 512, kFewRows = 64;
  std::mt19937 random(7);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> w(std::size_t(kN) * kK), x(std::size_t(kRows) * kK);
  for (float& value : w)
    value = normal(random);
  for (float& value : x)
    value = normal(random);
  const int id = gemm.Upload(kN, kK, w);
  // Enough short products in a row that they get the program of their own.
  const auto products = [&] {
    std::vector<float> all;
    for (const int rows :
         {kRows, kFewRows, kFewRows, kFewRows, kFewRows, kFewRows, kRows}) {
      std::vector<float> y(std::size_t(rows) * kN);
      gemm.Run(id, x.data(), rows, y.data());
      all.insert(all.end(), y.begin(), y.end());
    }
    return all;
  };
  const std::vector<float> expected = products();
  gemm.Enter(kRows);
  bool same = products() == expected;
  std::atomic<bool> stop{false};
  std::thread beside([&] {
    while (!stop) {
      gemm.Enter(kRows);
      gemm.Enter(kFewRows);
    }
  });
  for (int i = 0; i < 5; ++i)
    same = products() == expected && same;
  stop = true;
  beside.join();
  std::printf("%s products beside Enter\n", same ? "ok  " : "FAIL");
  return same;
}

int Run(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: npu_bfp_device_test <bfpgemm dir>\n");
    return 2;
  }
  if (npu::ProbeDevices().empty()) {
    std::printf("SKIP: no NPU\n");
    return 77;
  }
  npu::Device device;
  try {
    device = npu::Device::Open();
  } catch (const npu::Error& e) {
    std::printf("SKIP: %s\n", e.what());
    return 77;
  }
  auto gemm = npu::BfpGemm::Open(device, argv[1], std::size_t(512) << 20);
  if (argc == 6 && std::string(argv[2]) == "bench") {
    // bench n k rows: the time of one product shape, nothing else.
    const int n = std::atoi(argv[3]), k = std::atoi(argv[4]),
              rows = std::atoi(argv[5]);
    std::vector<float> w(std::size_t(n) * k, 0.01f),
        x(std::size_t(rows) * k, 1.0f), y(std::size_t(rows) * n);
    const int id = gemm.Upload(n, k, w);
    for (int i = 0; i < 3; ++i)
      gemm.Run(id, x.data(), rows, y.data());
    const int reps = 20;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i)
      gemm.Run(id, x.data(), rows, y.data());
    const double s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count() /
        reps;
    std::printf("bench n %d k %d rows %d: %.3f ms, %.2f TFLOPS\n", n, k, rows,
                s * 1e3, 2.0 * n * k * rows / s / 1e12);
    return 0;
  }
  const bool enter_ok = EnterChangesNothing(gemm);
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  int failures = enter_ok ? 0 : 1;
  struct Shape {
    int n, k, rows;
  };
  for (const Shape s :
       {Shape{1024, 512, 512}, Shape{1000, 600, 37}, Shape{3000, 2048, 700},
        Shape{512, 6144, 1100}, Shape{2048, 512, 2349}, Shape{1500, 700, 200},
        Shape{3000, 2048, 128}}) {
    std::vector<float> w(std::size_t(s.n) * s.k), x(std::size_t(s.rows) * s.k);
    for (float& v : w)
      v = normal(rng) * 0.05f;
    for (float& v : x)
      v = normal(rng);
    const int id = gemm.Upload(s.n, s.k, w);
    std::vector<float> y(std::size_t(s.rows) * s.n, -1.0f);
    for (int rep = 0; rep < 5; ++rep)  // short shapes reach bfpgemm_s
      gemm.Run(id, x.data(), s.rows, y.data());
    std::vector<double> ref(y.size());
    for (int r = 0; r < s.rows; ++r)
      for (int o = 0; o < s.n; ++o) {
        double acc = 0;
        for (int i = 0; i < s.k; ++i)
          acc +=
              double(x[std::size_t(r) * s.k + i]) * w[std::size_t(o) * s.k + i];
        ref[std::size_t(r) * s.n + o] = acc;
      }
    const double err = RelativeError(y, ref);
    std::printf("n %d k %d rows %d: relative error %.2e\n", s.n, s.k, s.rows,
                err);
    if (!(err < 2e-2))
      ++failures;
  }
  // Batches: one job over same-shaped calls of consecutive matrices. In the
  // second, columns past their outputs idle; the third's matrices are further
  // apart than a job's can be.
  struct Batch {
    int k;
    std::vector<int> ns, rows;
  };
  for (const auto& [k, ns, rows] :
       {Batch{256, {300, 512, 1000, 450, 77, 1024}, {100, 128, 7, 33, 64, 120}},
        Batch{256, {300, 512, 490, 256}, {490, 300, 512, 77}},
        Batch{4096, {1024, 1024}, {60, 60}}}) {
    std::vector<int> ids;
    std::vector<std::vector<float>> ws, xs, ys;
    for (std::size_t i = 0; i < ns.size(); ++i) {
      ws.emplace_back(std::size_t(ns[i]) * k);
      xs.emplace_back(std::size_t(rows[i]) * k);
      for (float& v : ws.back())
        v = normal(rng) * 0.05f;
      for (float& v : xs.back())
        v = normal(rng);
      ids.push_back(gemm.Upload(ns[i], k, ws.back()));
      ys.emplace_back(std::size_t(rows[i]) * ns[i]);
    }
    std::vector<npu::BfpGemm::Call> calls;
    for (std::size_t i = 0; i < ns.size(); ++i)
      calls.push_back({ids[i], xs[i].data(), rows[i], ys[i].data()});
    for (int rep = 0; rep < 5; ++rep)
      gemm.Run(calls);
    double worst = 0;
    for (std::size_t c = 0; c < ns.size(); ++c) {
      std::vector<double> ref(ys[c].size());
      for (int r = 0; r < rows[c]; ++r)
        for (int o = 0; o < ns[c]; ++o) {
          double acc = 0;
          for (int i = 0; i < k; ++i)
            acc += double(xs[c][std::size_t(r) * k + i]) *
                   ws[c][std::size_t(o) * k + i];
          ref[std::size_t(r) * ns[c] + o] = acc;
        }
      worst = std::max(worst, RelativeError(ys[c], ref));
    }
    std::printf("batch of %zu calls, k %d: relative error %.2e\n", ns.size(), k,
                worst);
    if (!(worst < 2e-2))
      ++failures;
  }
  // Concurrent Runs: more threads than lanes, so lanes past the first are
  // staged on first use while others compute.
  {
    const int n = 1024, k = 512, threads = 8, reps = 3;
    std::vector<float> w(std::size_t(n) * k);
    for (float& v : w)
      v = normal(rng) * 0.05f;
    const int id = gemm.Upload(n, k, w);
    std::vector<int> rows(threads);
    std::vector<std::vector<float>> xs(threads), ys(threads);
    for (int t = 0; t < threads; ++t) {
      rows[t] = 200 + 37 * t;
      xs[t].resize(std::size_t(rows[t]) * k);
      for (float& v : xs[t])
        v = normal(rng);
      ys[t].assign(std::size_t(rows[t]) * n, -1.0f);
    }
    std::latch start(threads);
    std::vector<std::exception_ptr> errors(threads);
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
      pool.emplace_back([&, t] {
        try {
          start.arrive_and_wait();
          for (int rep = 0; rep < reps; ++rep)
            gemm.Run(id, xs[t].data(), rows[t], ys[t].data());
        } catch (...) {
          errors[t] = std::current_exception();
        }
      });
    for (std::thread& th : pool)
      th.join();
    for (const std::exception_ptr& e : errors)
      if (e)
        std::rethrow_exception(e);
    double worst = 0;
    for (int t = 0; t < threads; ++t) {
      std::vector<double> ref(ys[t].size());
      for (int r = 0; r < rows[t]; ++r)
        for (int o = 0; o < n; ++o) {
          double acc = 0;
          for (int i = 0; i < k; ++i)
            acc += double(xs[t][std::size_t(r) * k + i]) *
                   w[std::size_t(o) * k + i];
          ref[std::size_t(r) * n + o] = acc;
        }
      worst = std::max(worst, RelativeError(ys[t], ref));
    }
    std::printf("%d concurrent threads: relative error %.2e\n", threads, worst);
    if (!(worst < 2e-2))
      ++failures;
  }
  // The same with products that outgrow the buffers which small ones gave the
  // lanes: the bits must be those of the product alone, in the first lane.
  {
    const int n = 1024, k = 2048, threads = 8;
    std::vector<float> w(std::size_t(n) * k);
    for (float& v : w)
      v = normal(rng) * 0.05f;
    const int id = gemm.Upload(n, k, w);
    const auto rows = [](int t, int rep) {
      return rep % 2 == 0 ? 200 + 37 * t : 2600 + 51 * t;
    };
    std::vector<float> x(std::size_t(rows(threads, 1)) * k);
    for (float& v : x)
      v = normal(rng);
    std::vector<std::vector<float>> alone[2];
    for (int rep = 0; rep < 2; ++rep)
      for (int t = 0; t < threads; ++t) {
        alone[rep].emplace_back(std::size_t(rows(t, rep)) * n);
        gemm.Run(id, x.data(), rows(t, rep), alone[rep].back().data());
      }
    std::latch start(threads);
    std::atomic<int> different{0};
    std::vector<std::exception_ptr> errors(threads);
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
      pool.emplace_back([&, t] {
        try {
          start.arrive_and_wait();
          for (int rep = 0; rep < 4; ++rep) {
            const std::vector<float>& expected = alone[rep % 2][std::size_t(t)];
            std::vector<float> y(expected.size(), -1.0f);
            gemm.Run(id, x.data(), rows(t, rep), y.data());
            different += y != expected;
          }
        } catch (...) {
          errors[std::size_t(t)] = std::current_exception();
        }
      });
    for (std::thread& th : pool)
      th.join();
    for (const std::exception_ptr& e : errors)
      if (e)
        std::rethrow_exception(e);
    std::printf("%d threads with growing products: %d of %d differ\n", threads,
                different.load(), threads * 4);
    failures += different.load() != 0;
  }
  // A new input for every product: an output row the CPU still has cached from
  // the product before shows up as a difference. Repeated inputs would hide it.
  for (const Shape s : {Shape{1024, 768, 100}, Shape{4096, 1024, 163},
                        Shape{3072, 768, 700}, Shape{4096, 1024, 1024}}) {
    std::vector<float> w(std::size_t(s.n) * s.k);
    for (float& v : w)
      v = normal(rng) * 0.05f;
    const int id = gemm.Upload(s.n, s.k, w);
    std::vector<std::vector<float>> xs(3), first(3);
    for (auto& x : xs) {
      x.resize(std::size_t(s.rows) * s.k);
      for (float& v : x)
        v = normal(rng);
    }
    std::vector<float> y(std::size_t(s.rows) * s.n);
    const int products = 90;
    int different = 0;
    for (int i = 0; i < products; ++i) {
      gemm.Run(id, xs[i % 3].data(), s.rows, y.data());
      if (i < 3)
        first[i] = y;
      else if (y != first[i % 3])
        ++different;
    }
    std::printf("n %d k %d rows %d, changing inputs: %d of %d differ\n", s.n,
                s.k, s.rows, different, products - 3);
    if (different)
      ++failures;
  }
  // Switching programs: 128-row bands for short calls, 512-row bands for
  // long ones, alternately.
  {
    std::vector<float> w(std::size_t(1024) * 512, 0.01f),
        x(std::size_t(600) * 512, 1.0f), y(std::size_t(600) * 1024);
    const int id = gemm.Upload(1024, 512, w);
    for (int i = 0; i < 3; ++i) {
      gemm.Run(id, x.data(), 64, y.data());
      gemm.Run(id, x.data(), 600, y.data());
    }
    auto time = [&](int rows_a, int rows_b) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < 10; ++i) {
        gemm.Run(id, x.data(), rows_a, y.data());
        gemm.Run(id, x.data(), rows_b, y.data());
      }
      return std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - t0)
                 .count() /
             20;
    };
    std::printf(
        "time 64-row runs %.3f ms, 600-row runs %.3f ms, alternating %.3f ms\n",
        time(64, 64), time(600, 600), time(64, 600));
  }
  // Timing: prefill-sized products (Qwen3 1.7B layer shapes).
  struct Timed {
    int n, k, rows;
  };
  for (const Timed t :
       {Timed{1024, 512, 8}, Timed{4096, 512, 8}, Timed{512, 2048, 8},
        Timed{4096, 2048, 512}, Timed{12288, 2048, 512}, Timed{2048, 6144, 512},
        Timed{12288, 2048, 2048}}) {
    std::vector<float> w(std::size_t(t.n) * t.k, 0.01f),
        x(std::size_t(t.rows) * t.k, 1.0f), y(std::size_t(t.rows) * t.n);
    const int id = gemm.Upload(t.n, t.k, w);
    gemm.Run(id, x.data(), t.rows, y.data());
    const int reps = 10;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i)
      gemm.Run(id, x.data(), t.rows, y.data());
    const double s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count() /
        reps;
    std::printf("time n %d k %d rows %d: %.3f ms, %.2f TFLOPS\n", t.n, t.k,
                t.rows, s * 1e3, 2.0 * t.n * t.k * t.rows / s / 1e12);
  }
  // A saved arena: its bytes in the caller's memory give the same products,
  // also after the arena was freed, and whatever does not match is refused.
  {
    const int n = 1500, k = 700, rows = 200, n2 = 300, k2 = 64;
    std::vector<float> w(std::size_t(n) * k), w2(std::size_t(n2) * k2),
        x(std::size_t(rows) * k);
    for (auto* values : {&w, &w2, &x})
      for (float& v : *values)
        v = normal(rng) * 0.05f;
    auto source = npu::BfpGemm::Open(device, argv[1], std::size_t(16) << 20);
    const auto product = [&](npu::BfpGemm& gemm, int id, int outputs) {
      std::vector<float> y(std::size_t(rows) * outputs);
      gemm.Run(id, x.data(), rows, y.data());
      return y;
    };
    const auto refusal = [](auto&& call) -> std::string {
      try {
        call();
      } catch (const npu::Error& e) {
        return e.what();
      }
      return "";
    };
    const auto check = [&](const char* what, bool ok) {
      std::printf("saved arena, %s: %s\n", what, ok ? "ok" : "WRONG");
      if (!ok)
        ++failures;
    };
    const int id = source.Upload(n, k, w);
    const auto first = source.ArenaManifest();
    const int id2 = source.Upload(n2, k2, w2);
    const auto manifest = source.ArenaManifest();
    const auto y = product(source, id, n), y2 = product(source, id2, n2);
    const std::size_t bytes = (source.arena_used() + 4095) / 4096 * 4096;
    std::vector<std::byte> storage(bytes + 4096);
    void* aligned = storage.data();
    std::size_t space = storage.size();
    auto* memory =
        static_cast<std::byte*>(std::align(4096, bytes, aligned, space));

    auto target = npu::BfpGemm::Open(device, argv[1], 4096);
    auto damaged = manifest;
    damaged.back() ^= 1;
    check(
        "damaged or cut manifest refused",
        !refusal([&] { target.UseArena({memory, bytes}, damaged); }).empty() &&
            !refusal([&] {
               target.UseArena({memory, bytes}, std::span(manifest).first(2));
             }).empty() &&
            !refusal([&] { target.UseArena({memory, bytes}, {}); }).empty());
    check("too little memory refused", !refusal([&] {
                                          target.UseArena(
                                              {memory, bytes - 4096}, manifest);
                                        }).empty());
    target.UseArena({memory, bytes}, manifest);
    check("another shape or an upload refused before Adopt",
          !refusal([&] { (void)target.Adopt(n2, k2); }).empty() &&
              !refusal([&] { (void)target.Upload(n, k, w); }).empty());
    const bool same_ids =
        target.Adopt(n, k) == id && target.Adopt(n2, k2) == id2;
    check("same places, nothing left to adopt",
          same_ids && target.arena_used() == source.arena_used() &&
              target.ArenaManifest() == manifest &&
              !refusal([&] { (void)target.Adopt(n2, k2); }).empty());
    std::memcpy(memory, source.arena().data(), source.arena_used());
    target.FlushArena(0, bytes);
    check("same products",
          product(target, id, n) == y && product(target, id2, n2) == y2);
    check("a refused UseArena keeps the arena",
          !refusal([&] {
             target.UseArena({memory + 1, bytes}, manifest);
           }).empty() &&
              !refusal([&] {
                 target.UseArena({memory, bytes}, first);
               }).empty() &&
              product(target, id, n) == y);
    target.FreeArena();
    check("no products without an arena", refusal([&] {
                                            (void)product(target, id, n);
                                          }) == "BfpGemm: no weight arena");
    target.UseArena({memory, bytes}, manifest);
    check("same products after FreeArena",
          product(target, id, n) == y && product(target, id2, n2) == y2);
  }
  std::printf("%s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}

int main(int argc, char** argv) {
  try {
    return Run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "npu_bfp_device_test: %s\n", e.what());
    return 1;
  }
}
