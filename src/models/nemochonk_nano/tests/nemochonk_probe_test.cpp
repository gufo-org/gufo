// Configuration and probe refusals on synthetic GGUF headers. No GPU, no model
// files.

#include "src/models/nemochonk_nano/nemochonk_probe.hpp"

#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <limits>
#include <string>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_config.hpp"
#include "src/models/nemochonk_nano/nemochonk_pass_plan.hpp"
#include "src/models/nemochonk_nano/nemochonk_weights.hpp"
#include "src/models/nemochonk_nano/tests/nemochonk_gguf_builder.hpp"

namespace {

using namespace gufo::models::nemochonk;
using namespace nemochonk_test;

int g_failures = 0;

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      ++g_failures;                                                         \
    }                                                                       \
  } while (false)

// The released pattern M-M-M*EMEMEM*EMEMEMEM*...*EMEM-M-.
constexpr char kPattern[] =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

std::vector<Kv> ValidMeta(std::uint32_t extra_blocks = 0) {
  const std::string p = "nemochonk";
  std::vector<std::uint32_t> kv, ff, ffe;
  for (const char* c = kPattern; *c != 0;) {
    const bool attn = *c == '*';
    ++c;
    std::uint32_t f = 0, fe = 0;
    if (*c == '-') {
      f = 12288;
      ++c;
    } else if (*c == 'E') {
      fe = 4096;
      ++c;
    }
    kv.push_back(attn ? 1 : 0);
    ff.push_back(f);
    ffe.push_back(fe);
  }
  for (std::uint32_t i = 0; i < extra_blocks; ++i) {
    kv.push_back(1);
    ff.push_back(0);
    ffe.push_back(4096);
  }
  const auto n = static_cast<std::uint32_t>(kv.size());
  std::vector<Kv> m = {
      {"general.architecture", p},
      {p + ".block_count", n},
      {p + ".context_length", 1048576U},
      {p + ".embedding_length", 3072U},
      {p + ".vocab_size", 262144U},
      {p + ".feed_forward_length", U32Array{ff}},
      {p + ".attention.head_count", 16U},
      {p + ".attention.head_count_kv", U32Array{kv}},
      {p + ".attention.layer_norm_rms_epsilon", 1e-5F},
      {p + ".attention.key_length", 256U},
      {p + ".attention.value_length", 256U},
      {p + ".expert_count", 512U},
      {p + ".expert_used_count", 10U},
      {p + ".expert_shared_count", 1U},
      {p + ".expert_feed_forward_length", U32Array{ffe}},
      {p + ".expert_weights_scale", 3.16F},
      {p + ".expert_weights_norm", true},
      {p + ".expert_gating_func", 2U},
      {p + ".moe_latent_size", 768U},
      {p + ".attention.indexer.head_count", 4U},
      {p + ".attention.indexer.key_length", 128U},
      {p + ".attention.indexer.top_k", 2048U},
      {p + ".attention.layer_norm_epsilon", 1e-6F},
      {p + ".ssm.conv_kernel", 4U},
      {p + ".ssm.group_count", 24U},
      {p + ".ssm.state_size", 128U},
      {p + ".ssm.time_step_rank", 24U},
      {p + ".ssm.inner_size", 1536U},
      {p + ".router_bias_space", std::string("score")},
      {p + ".hyper_connection.count", 3U},
  };
  if (extra_blocks != 0)
    m.push_back({p + ".nextn_predict_layers", extra_blocks});
  return m;
}

std::unique_ptr<gufo::core::GgufReader> Open(const std::vector<char>& image) {
  std::string err;
  auto r = gufo::core::GgufReader::OpenMemory(image.data(), image.size(), &err);
  if (!r)
    std::fprintf(stderr, "open: %s\n", err.c_str());
  return r;
}

void Set(std::vector<Kv>* m, const std::string& key, Value v) {
  for (auto& kv : *m)
    if (kv.key == key) {
      kv.value = std::move(v);
      return;
    }
  m->push_back({key, std::move(v)});
}

void TestValidConfig() {
  const auto image = BuildGguf(ValidMeta(), {});
  const auto r = Open(image);
  CHECK(r != nullptr);
  Config c;
  std::string err;
  CHECK(ReadConfig(*r, &c, &err));
  CHECK(c.n_layers == 40);
  CHECK(c.CountMixer(Mixer::kGdp) == 32);
  CHECK(c.CountMixer(Mixer::kMqa) == 8);
  CHECK(c.blocks[0].ffn == Ffn::kDense);
  CHECK(c.blocks[2].ffn == Ffn::kNone);
  CHECK(c.blocks[3].mixer == Mixer::kMqa && c.blocks[3].ffn == Ffn::kMoe);
  CHECK(c.blocks[39].ffn == Ffn::kDense);
  // No tensors: the probe refuses with the first missing tensor.
  std::string why;
  CHECK(!ProbeNemoChonkGguf(*r, &why));
  CHECK(why.find("token_embd.weight") != std::string::npos);
}

void TestRefusals() {
  const auto refuses = [](std::vector<Kv> m, const char* needle) {
    const auto image = BuildGguf(m, {});
    const auto r = Open(image);
    Config c;
    std::string err;
    const bool ok = r && ReadConfig(*r, &c, &err);
    if (ok || err.find(needle) == std::string::npos) {
      std::fprintf(stderr, "expected refusal with '%s', got '%s'\n", needle,
                   err.c_str());
      ++g_failures;
    }
  };
  auto m = ValidMeta();
  Set(&m, "general.architecture", std::string("qwen4exp"));
  refuses(m, "not a nemochonk");
  m = ValidMeta();
  Set(&m, "nemochonk.ssm.state_size", 64U);
  refuses(m, "ssm.state_size");
  m = ValidMeta();
  Set(&m, "nemochonk.router_bias_space", std::string("logit"));
  refuses(m, "router_bias_space");
  m = ValidMeta();
  Set(&m, "nemochonk.hyper_connection.count", 4U);
  refuses(m, "hyper_connection");
  refuses(ValidMeta(1), "--mtp-model");
}

void TestMtpConfig() {
  const auto trunk_image = BuildGguf(ValidMeta(), {});
  const auto trunk = Open(trunk_image);
  Config c;
  std::string err;
  CHECK(ReadConfig(*trunk, &c, &err));
  const auto mtp_image = BuildGguf(ValidMeta(1), {});
  const auto mtp = Open(mtp_image);
  CHECK(CheckMtpConfig(*mtp, c, &err));
  std::string why;
  CHECK(!MtpWeights::Bind(*mtp, c, &why).has_value());
  CHECK(why.find("nextn.eh_proj") != std::string::npos);
  CHECK(!CheckMtpConfig(*trunk, c, &err));
}

// Writes a GGUF header whose tensors all alias offset 0 in a sparse file so
// TrunkWeights::Bind / MtpWeights::Bind can validate full tensor tables without
// allocating gigabytes of physical memory.
struct SparseGguf {
  std::filesystem::path path;
  ~SparseGguf() {
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  }
};

std::unique_ptr<gufo::core::GgufReader> OpenSparseGguf(
    const std::vector<Kv>& kvs, const std::vector<TensorSpec>& tensors,
    SparseGguf* guard) {
  static int seq = 0;
  const std::filesystem::path p =
      std::filesystem::temp_directory_path() /
      ("nemochonk_probe_test_" + std::to_string(getpid()) + "_" +
       std::to_string(++seq) + ".gguf");
  guard->path = p;
  Writer w;
  w.Pod<char>('G');
  w.Pod<char>('G');
  w.Pod<char>('U');
  w.Pod<char>('F');
  w.Pod<std::uint32_t>(3);
  w.Pod<std::uint64_t>(tensors.size());
  w.Pod<std::uint64_t>(kvs.size());
  for (const auto& kv : kvs) {
    w.Str(kv.key);
    w.Val(kv.value);
  }
  std::uint64_t max_bytes = 0;
  for (const auto& t : tensors) {
    w.Str(t.name);
    w.Pod<std::uint32_t>(static_cast<std::uint32_t>(t.dims.size()));
    for (const auto d : t.dims)
      w.Pod(d);
    w.Pod<std::uint32_t>(t.type);
    w.Pod<std::uint64_t>(0);  // alias offset 0
    max_bytes = std::max(max_bytes, t.bytes);
  }
  w.Pad(32);
  {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(w.bytes().data(), static_cast<std::streamsize>(w.bytes().size()));
  }
  std::filesystem::resize_file(p, w.bytes().size() + max_bytes);
  std::string err;
  auto r = gufo::core::GgufReader::OpenFile(p.string(), &err);
  if (!r)
    std::fprintf(stderr, "open sparse: %s\n", err.c_str());
  return r;
}

std::uint64_t TensorBytes(std::uint32_t type,
                          std::initializer_list<std::uint64_t> dims) {
  std::uint64_t n = 1;
  for (const auto d : dims)
    n *= d;
  switch (type) {
    case 0:  // F32
      return n * 4;
    case 8:  // Q8_0
      return (n / 32) * 34;
    case 12:  // Q4_K
      return (n / 256) * 144;
    case 14:  // Q6_K
      return (n / 256) * 210;
    case 39:  // MXFP4
      return (n / 32) * 17;
    default:
      return n * 4;
  }
}

void AddTensor(std::vector<TensorSpec>* out, const std::string& name,
               std::uint32_t type, std::initializer_list<std::uint64_t> dims) {
  out->push_back(
      {name, std::vector<std::uint64_t>(dims), type, TensorBytes(type, dims)});
}

// Builds a minimal 3-block trunk metadata: block 0 = GDP+Dense, block 1 =
// MQA+MoE, block 2 = GDP+None.
std::vector<Kv> SmallMeta(std::uint32_t extra_blocks = 0) {
  auto m = ValidMeta(extra_blocks);
  std::vector<std::uint32_t> kv = {0, 1, 0};
  std::vector<std::uint32_t> ff = {12288, 0, 0};
  std::vector<std::uint32_t> ffe = {0, 4096, 0};
  for (std::uint32_t i = 0; i < extra_blocks; ++i) {
    kv.push_back(1);
    ff.push_back(0);
    ffe.push_back(4096);
  }
  Set(&m, "nemochonk.block_count", static_cast<std::uint32_t>(kv.size()));
  Set(&m, "nemochonk.attention.head_count_kv", U32Array{kv});
  Set(&m, "nemochonk.feed_forward_length", U32Array{ff});
  Set(&m, "nemochonk.expert_feed_forward_length", U32Array{ffe});
  return m;
}

std::vector<TensorSpec> BuildSmallTrunkTensors(std::uint32_t q_type,
                                               std::uint32_t embd_type) {
  constexpr std::uint32_t kF32 = 0, kMx = 39;
  using C = Config;
  std::vector<TensorSpec> ts;
  AddTensor(&ts, "token_embd.weight", embd_type, {C::kEmbd, C::kVocab});
  AddTensor(&ts, "output.weight", q_type, {C::kEmbd, C::kVocab});
  AddTensor(&ts, "output_norm.weight", kF32, {C::kEmbd});
  AddTensor(&ts, "hc_head_read.weight", kF32, {C::kStreams});
  auto add_hc = [&](int il, const char* stem) {
    const std::string p = "blk." + std::to_string(il) + ".hc_" + stem;
    AddTensor(&ts, p + "_read.weight", kF32, {C::kStreams});
    AddTensor(&ts, p + "_write.weight", kF32, {C::kStreams});
    AddTensor(&ts, p + "_mix.weight", kF32, {C::kStreams, C::kStreams});
  };
  auto add_gdp = [&](int il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    AddTensor(&ts, p + "attn_norm.weight", kF32, {C::kEmbd});
    add_hc(il, "attn");
    AddTensor(&ts, p + "attn_q.weight", q_type, {C::kEmbd, C::kGdpQ});
    AddTensor(&ts, p + "attn_k.weight", q_type, {C::kEmbd, C::kGdpK});
    AddTensor(&ts, p + "attn_v.weight", q_type, {C::kEmbd, C::kGdpV});
    AddTensor(&ts, p + "attn_gate.weight", q_type, {C::kEmbd, C::kGdpInner});
    AddTensor(&ts, p + "attn_output.weight", q_type, {C::kGdpInner, C::kEmbd});
    AddTensor(&ts, p + "ssm_alpha.weight", q_type, {C::kEmbd, C::kGdpHeads});
    AddTensor(&ts, p + "ssm_beta.weight", q_type, {C::kEmbd, C::kGdpBeta});
    AddTensor(&ts, p + "ssm_conv1d.weight", kF32,
              {C::kGdpConv, C::kGdpChannels});
    AddTensor(&ts, p + "ssm_a.weight", kF32, {C::kGdpHeads});
    AddTensor(&ts, p + "ssm_dt.bias", kF32, {C::kGdpHeads});
    AddTensor(&ts, p + "ssm_norm.weight", kF32, {C::kGdpInner});
  };
  // Block 0: GDP + Dense
  add_gdp(0);
  AddTensor(&ts, "blk.0.ffn_norm.weight", kF32, {C::kEmbd});
  add_hc(0, "ffn");
  AddTensor(&ts, "blk.0.ffn_up.weight", q_type, {C::kEmbd, C::kDenseFf});
  AddTensor(&ts, "blk.0.ffn_down.weight", q_type, {C::kDenseFf, C::kEmbd});
  // Block 1: MQA + MoE
  AddTensor(&ts, "blk.1.attn_norm.weight", kF32, {C::kEmbd});
  add_hc(1, "attn");
  AddTensor(&ts, "blk.1.attn_q.weight", q_type, {C::kEmbd, C::kQ});
  AddTensor(&ts, "blk.1.attn_k.weight", q_type, {C::kEmbd, C::kHeadDim});
  AddTensor(&ts, "blk.1.attn_v.weight", q_type, {C::kEmbd, C::kHeadDim});
  AddTensor(&ts, "blk.1.attn_output.weight", q_type, {C::kQ, C::kEmbd});
  AddTensor(&ts, "blk.1.indexer.attn_k.weight", q_type, {C::kEmbd, C::kIdxDim});
  AddTensor(&ts, "blk.1.indexer.attn_q_b.weight", q_type,
            {C::kEmbd, C::kIdxDim * C::kIdxHeads});
  AddTensor(&ts, "blk.1.indexer.k_norm.weight", kF32, {C::kIdxDim});
  AddTensor(&ts, "blk.1.indexer.k_norm.bias", kF32, {C::kIdxDim});
  AddTensor(&ts, "blk.1.indexer.q_norm.weight", kF32, {C::kEmbd});
  AddTensor(&ts, "blk.1.indexer.q_norm.bias", kF32, {C::kEmbd});
  AddTensor(&ts, "blk.1.indexer.proj.weight", kF32, {C::kEmbd, C::kIdxHeads});
  AddTensor(&ts, "blk.1.ffn_norm.weight", kF32, {C::kEmbd});
  add_hc(1, "ffn");
  AddTensor(&ts, "blk.1.hc_moe_read.weight", kF32, {C::kStreams});
  AddTensor(&ts, "blk.1.ffn_gate_inp.weight", kF32, {C::kEmbd, C::kExperts});
  AddTensor(&ts, "blk.1.exp_probs_b.bias", kF32, {C::kExperts});
  AddTensor(&ts, "blk.1.ffn_latent_down.weight", q_type,
            {C::kEmbd, C::kLatent});
  AddTensor(&ts, "blk.1.ffn_latent_up.weight", q_type, {C::kLatent, C::kEmbd});
  AddTensor(&ts, "blk.1.ffn_routed_norm.weight", kF32, {C::kLatent});
  AddTensor(&ts, "blk.1.ffn_pre_exp_norm.weight", kF32, {C::kEmbd});
  AddTensor(&ts, "blk.1.ffn_up_exps.weight", kMx,
            {C::kLatent, C::kExpertFf, C::kExperts});
  AddTensor(&ts, "blk.1.ffn_down_exps.weight", kMx,
            {C::kExpertFf, C::kLatent, C::kExperts});
  AddTensor(&ts, "blk.1.ffn_up_shexp.weight", q_type, {C::kEmbd, C::kExpertFf});
  AddTensor(&ts, "blk.1.ffn_down_shexp.weight", q_type,
            {C::kExpertFf, C::kEmbd});
  // Block 2: GDP + None
  add_gdp(2);
  return ts;
}

std::vector<TensorSpec> BuildSmallMtpTensors(std::uint32_t eh_type,
                                             std::uint32_t mqa_q_type) {
  constexpr std::uint32_t kF32 = 0, kQ8 = 8, kMx = 39;
  using C = Config;
  const std::string p = "blk.3.";
  std::vector<TensorSpec> ts;
  AddTensor(&ts, p + "nextn.eh_proj.weight", eh_type, {2 * C::kEmbd, C::kEmbd});
  AddTensor(&ts, p + "nextn.enorm.weight", kF32, {C::kEmbd});
  AddTensor(&ts, p + "nextn.hnorm.weight", kF32, {C::kEmbd});
  AddTensor(&ts, p + "nextn.shared_head_norm.weight", kF32, {C::kEmbd});
  AddTensor(&ts, p + "attn_norm.weight", kF32, {C::kEmbd});
  AddTensor(&ts, p + "attn_q.weight", mqa_q_type, {C::kEmbd, C::kQ});
  AddTensor(&ts, p + "attn_k.weight", kQ8, {C::kEmbd, C::kHeadDim});
  AddTensor(&ts, p + "attn_v.weight", kQ8, {C::kEmbd, C::kHeadDim});
  AddTensor(&ts, p + "attn_output.weight", kQ8, {C::kQ, C::kEmbd});
  AddTensor(&ts, p + "indexer.attn_k.weight", kQ8, {C::kEmbd, C::kIdxDim});
  AddTensor(&ts, p + "indexer.attn_q_b.weight", kQ8,
            {C::kEmbd, C::kIdxDim * C::kIdxHeads});
  AddTensor(&ts, p + "indexer.k_norm.weight", kF32, {C::kIdxDim});
  AddTensor(&ts, p + "indexer.k_norm.bias", kF32, {C::kIdxDim});
  AddTensor(&ts, p + "indexer.q_norm.weight", kF32, {C::kEmbd});
  AddTensor(&ts, p + "indexer.q_norm.bias", kF32, {C::kEmbd});
  AddTensor(&ts, p + "indexer.proj.weight", kF32, {C::kEmbd, C::kIdxHeads});
  AddTensor(&ts, p + "ffn_norm.weight", kF32, {C::kEmbd});
  AddTensor(&ts, p + "ffn_gate_inp.weight", kF32, {C::kEmbd, C::kExperts});
  AddTensor(&ts, p + "exp_probs_b.bias", kF32, {C::kExperts});
  AddTensor(&ts, p + "ffn_latent_down.weight", kQ8, {C::kEmbd, C::kLatent});
  AddTensor(&ts, p + "ffn_latent_up.weight", kQ8, {C::kLatent, C::kEmbd});
  AddTensor(&ts, p + "ffn_routed_norm.weight", kF32, {C::kLatent});
  AddTensor(&ts, p + "ffn_pre_exp_norm.weight", kF32, {C::kEmbd});
  AddTensor(&ts, p + "ffn_up_exps.weight", kMx,
            {C::kLatent, C::kExpertFf, C::kExperts});
  AddTensor(&ts, p + "ffn_down_exps.weight", kMx,
            {C::kExpertFf, C::kLatent, C::kExperts});
  AddTensor(&ts, p + "ffn_up_shexp.weight", kQ8, {C::kEmbd, C::kExpertFf});
  AddTensor(&ts, p + "ffn_down_shexp.weight", kQ8, {C::kExpertFf, C::kEmbd});
  return ts;
}

void TestQ6KBinding() {
  constexpr std::uint32_t kQ8 = 8, kQ4K = 12, kQ6K = 14;
  // 1. All-Q6_K trunk binds cleanly.
  Config small_cfg;
  {
    SparseGguf g;
    auto r =
        OpenSparseGguf(SmallMeta(), BuildSmallTrunkTensors(kQ6K, kQ6K), &g);
    CHECK(r != nullptr);
    std::string why;
    auto bound = TrunkWeights::Bind(*r, &why);
    CHECK(bound.has_value());
    CHECK(ProbeNemoChonkGguf(*r, &why));
    if (bound)
      small_cfg = bound->config;
  }
  // 2. Hybrid Q8_0 token_embd + Q6_K output/trunk binds cleanly.
  {
    SparseGguf g;
    auto r = OpenSparseGguf(SmallMeta(), BuildSmallTrunkTensors(kQ6K, kQ8), &g);
    CHECK(r != nullptr);
    std::string why;
    CHECK(TrunkWeights::Bind(*r, &why).has_value());
  }
  // 3. Unsupported quant type (Q4_K) on trunk is rejected with clear reason.
  {
    SparseGguf g;
    auto r =
        OpenSparseGguf(SmallMeta(), BuildSmallTrunkTensors(kQ6K, kQ4K), &g);
    CHECK(r != nullptr);
    std::string why;
    CHECK(!TrunkWeights::Bind(*r, &why).has_value());
    CHECK(why.find("Q8_0 or Q6_K") != std::string::npos);
  }
  // 4. Mixed Q8_0 / Q6_K inside fused GDP projection is rejected.
  {
    auto ts = BuildSmallTrunkTensors(kQ6K, kQ6K);
    for (auto& t : ts)
      if (t.name == "blk.0.ssm_alpha.weight") {
        t.type = kQ8;
        t.bytes = TensorBytes(kQ8, {Config::kEmbd, Config::kGdpHeads});
      }
    SparseGguf g;
    auto r = OpenSparseGguf(SmallMeta(), ts, &g);
    CHECK(r != nullptr);
    std::string why;
    CHECK(!TrunkWeights::Bind(*r, &why).has_value());
    CHECK(why.find("GDP projection mixes") != std::string::npos);
  }
  // 5. Mixed Q8_0 / Q6_K inside fused MQA projection is rejected.
  {
    auto ts = BuildSmallTrunkTensors(kQ6K, kQ6K);
    for (auto& t : ts)
      if (t.name == "blk.1.indexer.attn_k.weight") {
        t.type = kQ8;
        t.bytes = TensorBytes(kQ8, {Config::kEmbd, Config::kIdxDim});
      }
    SparseGguf g;
    auto r = OpenSparseGguf(SmallMeta(), ts, &g);
    CHECK(r != nullptr);
    std::string why;
    CHECK(!TrunkWeights::Bind(*r, &why).has_value());
    CHECK(why.find("MQA projection mixes") != std::string::npos);
  }
  // 6. Independent hybrid mix: Q8_0 embd/output + Q6_K dense FFN succeeds.
  {
    auto ts = BuildSmallTrunkTensors(kQ8, kQ8);
    for (auto& t : ts) {
      if (t.name == "blk.0.ffn_up.weight") {
        t.type = kQ6K;
        t.bytes = TensorBytes(kQ6K, {Config::kEmbd, Config::kDenseFf});
      } else if (t.name == "blk.0.ffn_down.weight") {
        t.type = kQ6K;
        t.bytes = TensorBytes(kQ6K, {Config::kDenseFf, Config::kEmbd});
      }
    }
    SparseGguf g;
    auto r = OpenSparseGguf(SmallMeta(), ts, &g);
    CHECK(r != nullptr);
    std::string why;
    auto w = TrunkWeights::Bind(*r, &why);
    CHECK(w.has_value());
    CHECK(w->token_embd->type == gufo::core::GgmlType::kQ8_0);
    CHECK(w->output->type == gufo::core::GgmlType::kQ8_0);
    CHECK(w->blocks[0].dense.up->type == gufo::core::GgmlType::kQ6_K);
    CHECK(w->blocks[0].dense.down->type == gufo::core::GgmlType::kQ6_K);
  }
  // 7. MTP sidecar accepts Q8_0 and rejects Q6_K (eh_proj, block MQA, and FFN).
  {
    SparseGguf g;
    auto r = OpenSparseGguf(SmallMeta(1), BuildSmallMtpTensors(kQ8, kQ8), &g);
    CHECK(r != nullptr);
    std::string why;
    CHECK(MtpWeights::Bind(*r, small_cfg, &why).has_value());
  }
  {
    SparseGguf g;
    auto r = OpenSparseGguf(SmallMeta(1), BuildSmallMtpTensors(kQ6K, kQ8), &g);
    CHECK(r != nullptr);
    std::string why;
    CHECK(!MtpWeights::Bind(*r, small_cfg, &why).has_value());
    CHECK(why.find("expected Q8_0") != std::string::npos);
  }
  {
    SparseGguf g;
    auto r = OpenSparseGguf(SmallMeta(1), BuildSmallMtpTensors(kQ8, kQ6K), &g);
    CHECK(r != nullptr);
    std::string why;
    CHECK(!MtpWeights::Bind(*r, small_cfg, &why).has_value());
    CHECK(why.find("expected Q8_0") != std::string::npos);
  }
  {
    auto ts = BuildSmallMtpTensors(kQ8, kQ8);
    for (auto& t : ts)
      if (t.name == "blk.3.ffn_up_shexp.weight") {
        t.type = kQ6K;
        t.bytes = TensorBytes(kQ6K, {Config::kEmbd, Config::kExpertFf});
      }
    SparseGguf g;
    auto r = OpenSparseGguf(SmallMeta(1), ts, &g);
    CHECK(r != nullptr);
    std::string why;
    CHECK(!MtpWeights::Bind(*r, small_cfg, &why).has_value());
    CHECK(why.find("expected Q8_0") != std::string::npos);
  }
}

}  // namespace

// Serving sizes a step in two calls: a capture is accepted when it lies inside
// the pass planned for the whole prompt, then the step may end at a later
// boundary. The pass of that shorter step must still contain the capture.
void TestPassPlan() {
  constexpr std::size_t kNoLimit = std::numeric_limits<std::size_t>::max();
  struct Scratch {
    std::size_t resident, widest;
  };
  std::size_t uncovered = 0;  // steps that need `cover`
  for (const Scratch s : {Scratch{kLastPassRows, 32768},
                          Scratch{kNarrowPassRows, kNarrowPassRows}})
    for (const std::size_t limit :
         {std::size_t{1}, std::size_t{512}, std::size_t{2048},
          std::size_t{kNarrowPassRows}, std::size_t{kLastPassRows}, kNoLimit})
      for (std::size_t prompt = 1; prompt < 40000; prompt += 397) {
        const std::size_t planned =
            PlanPassRows(prompt, limit, 0, s.resident, s.widest);
        CHECK(planned >= 1 && planned <= std::min({prompt, limit, s.widest}));
        for (std::size_t capture = 1; capture < planned; capture += 701)
          for (std::size_t end = capture + 1; end <= prompt; end += 911) {
            const std::size_t most = std::min(limit, end);
            const std::size_t rows =
                PlanPassRows(end, most, capture + 1, s.resident, s.widest);
            CHECK(rows > capture && rows <= std::min(most, s.widest));
            uncovered +=
                PlanPassRows(end, most, 0, s.resident, s.widest) <= capture;
          }
      }
  CHECK(uncovered > 0);
  // A shared pass stays narrow even when a few more rows would end its prompt:
  // an arrival waits for all of it. Alone, one pass ends that prompt.
  constexpr std::size_t kShared = kNarrowPassRows;
  constexpr std::size_t kLast = kLastPassRows;
  CHECK(PlanPassRows(4600, kShared, 0, kLast, 32768) == kShared);
  CHECK(PlanPassRows(kLast + 1, kShared, 0, kLast, 32768) == kShared);
  CHECK(PlanPassRows(4600, kNoLimit, 0, kLast, 32768) == 4600);
  CHECK(PlanPassRows(11000, kNoLimit, 0, kLast, 32768) == 5504);
  CHECK(PlanPassRows(30000, kNoLimit, 0, kLast, 32768) == 30000);
}

/// Streamed experts: a wide pass only where the reads it saves outweigh the
/// experts evicted for its rows, and always one that covers the captures.
void TestStreamedWidth() {
  constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
  constexpr std::uint64_t kTotal = 44 * kGiB;
  constexpr std::size_t kNoLimit = std::numeric_limits<std::size_t>::max();
  const auto plan = [&](std::size_t remaining, std::size_t limit,
                        std::size_t cover, std::uint64_t cached,
                        bool free_memory) {
    std::vector<StreamedWidth> widths;
    for (const int rows : kStreamedWideRows)
      widths.push_back({static_cast<std::size_t>(rows),
                        free_memory ? 0 : rows * (std::uint64_t{330} << 10)});
    return PlanStreamedWidth(remaining, limit, cover, kNarrowPassRows, widths,
                             cached, kTotal);
  };
  for (const bool free_memory : {false, true}) {
    // One narrow pass is enough.
    CHECK(plan(4096, kNoLimit, 0, 22 * kGiB, free_memory) == -1);
    // The narrowest scratch that holds the prompt, or the pass limit.
    CHECK(plan(4700, kNoLimit, 0, 22 * kGiB, free_memory) == 0);
    CHECK(plan(8400, kNoLimit, 0, 22 * kGiB, free_memory) == 2);
    CHECK(plan(30000, 8192, 0, 22 * kGiB, free_memory) == 1);
    // Every expert cached: nothing to save.
    CHECK(plan(30000, kNoLimit, 0, kTotal, free_memory) == -1);
    // Captures decide the least width.
    CHECK(plan(6000, kNoLimit, 5000, kTotal, free_memory) == 0);
    CHECK(plan(20000, kNoLimit, 17000, 22 * kGiB, free_memory) == 4);
  }
  // Rows that take more than the whole cache are left out.
  CHECK(plan(30000, kNoLimit, 0, kGiB, false) == -1);
}

int main() {
  TestPassPlan();
  TestStreamedWidth();
  TestValidConfig();
  TestRefusals();
  TestMtpConfig();
  TestQ6KBinding();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("nemochonk_nano probe: ok\n");
  return 0;
}
