// Teacher-forcing oracle dump for the NemoChonk engine.
//
//   nemochonk_nano_oracle --model GGUF (--text FILE | --ids IDS) --out DUMP
//                         [--n N] [--ids-out IDS] [--tokenize-only]
//                         [--pass P] [--single] [--ref REF] [--mtp MTP]
//                         [--stream-experts] [--expert-cache-bytes N]
//
// Tokenizes FILE (BOS first, no special-token parsing) or reads int32 ids,
// runs them through the engine in passes of P rows (default 64), or one
// Decode call per token with --single, and writes per position the
// logsumexp, the top-64 (id, logit) and, with --ref, our logits at the
// reference's top-64 ids. --stream-experts reads the routed experts from the
// files through a cache filled to the free memory less 4 GiB (or N bytes).
// nemochonk_llama_dump.cpp writes the same format from
// llama.cpp; compare_dumps.py scores two dumps.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/experimental/expert_stream.hpp>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_engine.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_tokenizer.hpp"

namespace {

using namespace gufo::models::nemochonk;
constexpr int kTop = 64;

bool ReadFile(const std::string& path, std::string* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  *out = ss.str();
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, text, ids_in, ids_out, out, ref, mtp;
  std::size_t n = 1024;
  int pass = 64;
  bool single = false, tokenize_only = false;
  ExpertStreaming streaming;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--model")
      model = next();
    else if (a == "--text")
      text = next();
    else if (a == "--ids")
      ids_in = next();
    else if (a == "--ids-out")
      ids_out = next();
    else if (a == "--out")
      out = next();
    else if (a == "--ref")
      ref = next();
    else if (a == "--mtp")
      mtp = next();
    else if (a == "--n")
      n = std::strtoull(next().c_str(), nullptr, 10);
    else if (a == "--pass")
      pass = std::atoi(next().c_str());
    else if (a == "--single")
      single = true;
    else if (a == "--tokenize-only")
      tokenize_only = true;
    else if (a == "--stream-experts")
      streaming.stream = true;
    else if (a == "--expert-cache-bytes") {
      const std::string v = next();
      char* end = nullptr;
      streaming.cache_bytes = std::strtoull(v.c_str(), &end, 10);
      if (v.empty() || *end != '\0' || streaming.cache_bytes == 0) {
        std::fprintf(stderr, "--expert-cache-bytes needs a positive count\n");
        return 2;
      }
    } else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  std::vector<std::int32_t> ids;
  if (!ids_in.empty()) {
    std::string raw;
    if (!ReadFile(ids_in, &raw)) {
      std::fprintf(stderr, "cannot read %s\n", ids_in.c_str());
      return 1;
    }
    ids.resize(raw.size() / 4);
    std::memcpy(ids.data(), raw.data(), ids.size() * 4);
  } else {
    std::string err, body;
    const auto tok = nemochonk::text::Tokenizer::CreateFromGguf(model, &err);
    if (!tok || !ReadFile(text, &body)) {
      std::fprintf(stderr, "tokenizer/text: %s\n", err.c_str());
      return 1;
    }
    ids.push_back(1);  // <s>
    std::vector<nemochonk::text::TokenId> t;
    tok->EncodeOrdinary(body, &t);
    for (const auto id : t)
      ids.push_back(static_cast<std::int32_t>(id));
  }
  if (ids.size() > n)
    ids.resize(n);
  if (!ids_out.empty()) {
    std::ofstream f(ids_out, std::ios::binary);
    f.write(reinterpret_cast<const char*>(ids.data()), ids.size() * 4);
  }
  if (tokenize_only)
    return 0;
  std::vector<std::int32_t> ref_ids;
  if (!ref.empty()) {
    std::string rr;
    if (!ReadFile(ref, &rr))
      return 1;
    const std::size_t rec = 4 + kTop * 12;
    const std::size_t m = (rr.size() - 16) / rec;
    ref_ids.resize(m * kTop);
    for (std::size_t p = 0; p < m; ++p)
      std::memcpy(&ref_ids[p * kTop], rr.data() + 16 + p * rec + 4, kTop * 4);
  }

  std::string err;
  const auto t0 = std::chrono::steady_clock::now();
  auto engine = Engine::Load(model, ids.size() + 64, &err, mtp, {}, streaming);
  if (!engine) {
    std::fprintf(stderr, "load: %s\n", err.c_str());
    return 1;
  }
  if (auto* store = engine->expert_store()) {
    if (!gufo::expert_stream::FitAvailable(store, store->AvailableBytes(),
                                           std::uint64_t{4} << 30)) {
      std::fprintf(stderr, "cannot fill the expert cache\n");
      return 1;
    }
    store->Log();
    // Streamed blocks run unfolded experts: say so, as their dumps differ
    // from resident ones.
    std::fprintf(stderr, "streaming routed experts%s\n",
                 engine->streaming_decision().needed_bytes != 0
                     ? " (the whole model does not fit)"
                     : "");
  }
  const auto t1 = std::chrono::steady_clock::now();
  std::fprintf(stderr, "loaded %.2f GB in %.1f s\n",
               engine->weight_bytes() / 1e9,
               std::chrono::duration<double>(t1 - t0).count());
  auto session = engine->NewSession();
  const int V = Config::kVocab;
  const int width =
      single ? 1 : std::clamp(pass, 1, static_cast<int>(engine->PassLimit()));
  float* dlog = nullptr;
  if (hipMalloc(&dlog, static_cast<std::size_t>(width) * V * 4) != hipSuccess)
    return 1;
  std::vector<float> host(static_cast<std::size_t>(width) * V);

  std::ofstream f(out, std::ios::binary);
  const char magic[4] = {'N', 'C', 'O', 'R'};
  const std::uint32_t version = 1,
                      n_pos = static_cast<std::uint32_t>(ids.size()),
                      top = kTop;
  f.write(magic, 4);
  f.write(reinterpret_cast<const char*>(&version), 4);
  f.write(reinterpret_cast<const char*>(&n_pos), 4);
  f.write(reinterpret_cast<const char*>(&top), 4);
  std::vector<int> order(V);
  double compute = 0;
  for (std::size_t start = 0; start < ids.size(); start += width) {
    const int rows =
        static_cast<int>(std::min<std::size_t>(width, ids.size() - start));
    const std::span<const std::int32_t> span(ids.data() + start, rows);
    const auto a = std::chrono::steady_clock::now();
    if (single)
      engine->Decode(*session, span, dlog);
    else
      engine->PrefillRows(*session, span, dlog);
    (void)hipStreamSynchronize(engine->stream());
    compute +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - a)
            .count();
    (void)hipMemcpy(host.data(), dlog, static_cast<std::size_t>(rows) * V * 4,
                    hipMemcpyDeviceToHost);
    for (int r = 0; r < rows; ++r) {
      const float* l = host.data() + static_cast<std::size_t>(r) * V;
      double mx = -1e30;
      for (int k = 0; k < V; ++k)
        mx = std::max<double>(mx, l[k]);
      double sum = 0;
      for (int k = 0; k < V; ++k)
        sum += std::exp(static_cast<double>(l[k]) - mx);
      const float lse = static_cast<float>(mx + std::log(sum));
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(
          order.begin(), order.begin() + kTop, order.end(),
          [&](int x, int y) { return l[x] > l[y] || (l[x] == l[y] && x < y); });
      std::int32_t tid[kTop];
      float tl[kTop], at[kTop];
      const std::size_t pos = start + r;
      for (int k = 0; k < kTop; ++k) {
        tid[k] = order[k];
        tl[k] = l[order[k]];
        at[k] = ref_ids.size() >= (pos + 1) * kTop ? l[ref_ids[pos * kTop + k]]
                                                   : tl[k];
      }
      f.write(reinterpret_cast<const char*>(&lse), 4);
      f.write(reinterpret_cast<const char*>(tid), sizeof tid);
      f.write(reinterpret_cast<const char*>(tl), sizeof tl);
      f.write(reinterpret_cast<const char*>(at), sizeof at);
    }
  }
  std::fprintf(stderr, "%zu tokens, %.2f s compute (%.1f tok/s)\n", ids.size(),
               compute, ids.size() / compute);
  if (const auto* store = engine->expert_store())
    store->Log();
  (void)hipFree(dlog);
  return 0;
}
