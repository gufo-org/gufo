/* DeepSeek V4.1 Flash DSpark drafter; see v41_dspark.h. */
#include "v41_dspark.h"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <gufo/ext/experimental/buffer_sink.hpp>
#include <gufo/ext/experimental/host_allocations.hpp>
#include <gufo/ext/platform/fs.hpp>
#include <utility>
#include <vector>

#include "ds41_v41.h"
#include "mmq/ds41_mmq.h"
#include "native_internal.h"
#include "resident_api.h"
#include "tensor_types.h"
#include "tp.h"

namespace {

constexpr uint32_t kHc = DS41_N_HC;
constexpr uint32_t kDim = DS41_N_EMBD;
constexpr uint32_t kHeadDim = DS41_N_HEAD_DIM;
constexpr uint32_t kRot = DS41_N_ROT;
constexpr uint32_t kQDim = DS41_N_HEAD * DS41_N_HEAD_DIM;
constexpr uint32_t kGroupDim = kQDim / DS41_N_OUT_GROUP;
constexpr uint32_t kMixes = 2 * kHc + kHc * kHc;
constexpr uint32_t kFeatureDim = DS41_DSPARK_TARGET_LAYERS * kDim;
constexpr uint32_t kRows = DS41_DSPARK_BLOCK;
constexpr uint32_t kMaxRows = kRows * DS41_DSPARK_MAX_BATCH;
/* Pinned staging for a draft's uploads and downloads, 256 B aligned. */
constexpr uint64_t kStageAlign = 256;
constexpr uint64_t stage_round(uint64_t b) {
  return (b + kStageAlign - 1) / kStageAlign * kStageAlign;
}
constexpr uint64_t kStageDraws = 0;
constexpr uint64_t kStageRows =
    kStageDraws + stage_round((uint64_t)kMaxRows * sizeof(uint64_t));
constexpr uint64_t kStageTokens =
    kStageRows + stage_round((uint64_t)kMaxRows * DS41_N_EMBD * sizeof(float));
constexpr uint64_t kStageOutTokens =
    kStageTokens + stage_round((uint64_t)DS41_DSPARK_MAX_BATCH * (kRows + 1) *
                               sizeof(int32_t));
constexpr uint64_t kStageOutProposals =
    kStageOutTokens + stage_round((uint64_t)DS41_DSPARK_MAX_BATCH *
                                  (kRows + 1) * sizeof(int32_t));
constexpr uint64_t kStageOutConf =
    kStageOutProposals +
    stage_round((uint64_t)kMaxRows * sizeof(ds41_v41_proposal));
constexpr uint64_t kStagingBytes =
    kStageOutConf + stage_round((uint64_t)kMaxRows * sizeof(float));
constexpr uint32_t kRouted = DS41_DSPARK_EXPERTS_USED;
constexpr uint64_t kRingFloats = (uint64_t)DS41_N_SWA * kHeadDim;
constexpr float kSwigluLimit = DS41_SWIGLU_CLAMP_EXP;

float half_to_float(uint16_t h) {
  const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x3ffu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      int e = -1;
      do {
        e++;
        mant <<= 1;
      } while ((mant & 0x400u) == 0);
      bits = sign | (uint32_t)(127 - 15 - e) << 23 | (mant & 0x3ffu) << 13;
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | mant << 13;
  } else {
    bits = sign | (exp + 127 - 15) << 23 | mant << 13;
  }
  float f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

}  // namespace

/* Draft scratch, shared by the sessions of one engine (evaluations are
 * serialized). */
struct ds41_dspark_scratch {
  std::vector<void*> owned;
  float *h = nullptr, *h2 = nullptr, *xn = nullptr, *mixes = nullptr,
        *pre[2] = {}, *post = nullptr;
  float *comb = nullptr, *ffn_post = nullptr, *ffn_comb = nullptr;
  float *qa = nullptr, *qr = nullptr, *q = nullptr, *kv = nullptr,
        *kvn = nullptr, *o = nullptr, *oa = nullptr;
  float *attn_out = nullptr, *router = nullptr, *route_w = nullptr;
  int32_t* route_ids = nullptr;
  int32_t *route_rows = nullptr, *route_bounds = nullptr,
          *route_tiles = nullptr;
  int32_t* expert_plan =
      nullptr;  // ds41_v41_expert_plan groups of a block's slots
  float *g = nullptr, *u = nullptr, *mid = nullptr, *down = nullptr,
        *sg = nullptr, *su = nullptr, *sm = nullptr;
  float *sd = nullptr, *logits = nullptr, *markov_x = nullptr, *bias = nullptr;
  int32_t *tokens = nullptr, *candidate_ids = nullptr;
  float* candidate_logits = nullptr;
  uint64_t* draws = nullptr;  // a sampled row's 24-bit draw or key
  float* markov_v = nullptr;
  float* confidence = nullptr;
  int32_t* markov_i = nullptr;
  ds41_v41_proposal* proposals = nullptr;
  float *main_in = nullptr, *main_raw = nullptr, *main_x = nullptr,
        *main_kv = nullptr;
  float* head_x =
      nullptr;  // the drafted rows' final norms, compacted for the target head
  unsigned char* markov_rerank_scratch = nullptr;
  std::vector<float>
      noise_host;  // cached dequantized DS41_DSPARK_NOISE_TOKEN row
  /* Pinned staging for a draft's uploads and downloads. */
  unsigned char* staging = nullptr;
  gufo::hip::HostAllocations host;  // holds it
  /* hc_mix side stream: overlaps the 6 stage mixes with attention and MoE. */
  /* The mix hc_mix left for start_mix; n = 0 for none. */
  struct Mix {
    const float *fn = nullptr, *h = nullptr, *scale = nullptr, *base = nullptr;
    float *pre = nullptr, *post = nullptr, *comb = nullptr;
    uint32_t n = 0;
  } mix;
  /* Orders a stage's router, routes and plan beside its shared expert. */
  ds41_v41_ticket route_ticket{};
  ~ds41_dspark_scratch() {
    for (void* p : owned)
      (void)hipFree(p);
  }
  /* Set in a scratch that only adds up its memory and has none. */
  gufo::hip::BufferSink* counting = nullptr;
  template<typename T>
  bool alloc(T** p, uint64_t count) {
    void* v = nullptr;
    if (counting != nullptr)
      return counting->Loose(&v, count * sizeof(T), "draft scratch");
    if (hipMalloc(&v, count * sizeof(T)) != hipSuccess)
      return false;
    owned.push_back(v);
    *p = static_cast<T*>(v);
    return true;
  }
};

struct ds41_dspark_state {
  ds41_engine* engine = nullptr;
  ds41_decoder* decoder = nullptr;
  float* ring =
      nullptr;  // [stage][DS41_N_SWA][head_dim], slot pos % DS41_N_SWA
  uint32_t ring_start = 0, ring_end = 0;
  /* The last sampled draft's proposals, kept past other sessions' drafts. */
  ds41_v41_proposal* proposals = nullptr;
};

namespace {

int slices(const ds41_dspark_tensor& t) {
  return t.k <= 2304 ? 2 : (t.k <= 5120 && t.rows <= 4096 ? 4 : 8);
}

bool lin(const ds41_dspark_tensor& t, const float* x, float* out, uint32_t n) {
  // The drafter's Q4_K rows take the FP32 GEMV (one weight read for every row)
  // rather than Q8_1 MMVQ; the target keeps its own dispatch.
  if (t.type == DS41_TENSOR_Q4_K && n <= 8 && t.k % 256 == 0)
    return ds41_v41_gemv((int)t.type, t.p, x, out, (uint32_t)t.rows, t.k, 0,
                         slices(t), n, t.k, (uint32_t)t.rows) == 0;
  return ds41_v41_linear(t.type, t.p, (uint32_t)t.rows, t.k, x, out, n);
}

bool dense_f16_q4(const ds41_dspark_tensor& t, uint32_t n) {
  return n > DS41_V41_GEMV_MAX_TOKENS && t.type == DS41_TENSOR_Q4_K &&
         t.rows % 256 == 0 && t.k % 256 == 0;
}

/* lin over the blocks of a batch, every row as in its own block's launch:
 * the Q4_K GEMV keeps each token's arithmetic for up to
 * DS41_V41_GEMV_MAX_TOKENS tokens; larger Q4_K batches use the FP16 matrix-core
 * kernel so weights are read once instead of per 16-token chunk. */
bool lin_rows(const ds41_dspark_tensor& t, const float* x, float* out,
              uint32_t n) {
  if (n <= kRows)
    return lin(t, x, out, n);
  if (dense_f16_q4(t, n))
    return ds41_v41_dense_f16((int)t.type, t.p, x, out, (uint32_t)t.rows, n,
                              t.k, 1, 0) == 0;
  const bool q4 = t.type == DS41_TENSOR_Q4_K && t.k % 256 == 0;
  if (t.type == DS41_TENSOR_F32)
    return lin(t, x, out, n);
  const uint32_t chunk = q4 ? DS41_V41_GEMV_MAX_TOKENS : kRows;
  for (uint32_t r = 0; r < n; r += chunk) {
    const uint32_t m = std::min(chunk, n - r);
    const float* xr = x + (uint64_t)r * t.k;
    float* yr = out + (uint64_t)r * t.rows;
    if (q4 ? ds41_v41_gemv((int)t.type, t.p, xr, yr, (uint32_t)t.rows, t.k, 0,
                           slices(t), m, t.k, (uint32_t)t.rows) != 0
           : !lin(t, xr, yr, m))
      return false;
  }
  return true;
}

const float* f32(const ds41_dspark_tensor& t) {
  return static_cast<const float*>(t.p);
}

bool gemv_type(uint32_t type) {
  return type == DS41_TENSOR_Q5_K || type == DS41_TENSOR_Q8_0 ||
         type == DS41_TENSOR_Q4_K;
}

bool alloc_scratch(ds41_dspark_scratch& s) {
  const uint64_t r = kMaxRows;
  const uint64_t hd = (uint64_t)kHc * kDim;
  const uint64_t f =
      std::max<uint64_t>(DS41_DSPARK_FEATURE_ROWS, DS41_DECODER_MAX_JOINT);
  if (s.counting != nullptr) {
    (void)s.counting->Pinned((void**)&s.staging, kStagingBytes,
                             "draft staging");
  } else if (s.host.Allocate(&s.staging, kStagingBytes) != hipSuccess) {
    s.staging = nullptr;
    return false;
  }
  return s.alloc(&s.h, r * hd) && s.alloc(&s.h2, r * hd) &&
         s.alloc(&s.xn, r * kDim) && s.alloc(&s.mixes, r * kMixes) &&
         s.alloc(&s.pre[0], r * kHc) && s.alloc(&s.pre[1], r * kHc) &&
         s.alloc(&s.post, r * kHc) && s.alloc(&s.comb, r * kHc * kHc) &&
         s.alloc(&s.ffn_post, r * kHc) && s.alloc(&s.ffn_comb, r * kHc * kHc) &&
         s.alloc(&s.qa, r * DS41_N_LORA_Q) &&
         s.alloc(&s.qr, r * DS41_N_LORA_Q) && s.alloc(&s.q, r * kQDim) &&
         s.alloc(&s.kv, r * kHeadDim) && s.alloc(&s.kvn, r * kHeadDim) &&
         s.alloc(&s.o, r * kQDim) &&
         s.alloc(&s.oa, r * DS41_N_OUT_GROUP * DS41_N_LORA_O) &&
         s.alloc(&s.attn_out, r * kDim) &&
         s.alloc(&s.router, r * DS41_DSPARK_EXPERTS) &&
         s.alloc(&s.route_ticket.done, 1) &&
         (s.counting != nullptr ||
          hipMemset(s.route_ticket.done, 0, sizeof(uint32_t)) == hipSuccess) &&
         s.alloc(&s.route_w, r * kRouted) &&
         s.alloc(&s.route_ids, r * kRouted) &&
         s.alloc(&s.route_rows, r * kRouted) &&
         s.alloc(&s.route_bounds, DS41_DSPARK_EXPERTS + 1) &&
         s.alloc(&s.route_tiles,
                 (r * kRouted / 64 + DS41_DSPARK_EXPERTS) * 2) &&
         s.alloc(&s.expert_plan, DS41_V41_EXPERT_PLAN_INTS(
                                     DS41_V41_EXPERT_PLAN_COLS * kRouted)) &&
         s.alloc(&s.g, r * kRouted * DS41_N_FF_EXP) &&
         s.alloc(&s.u, r * kRouted * DS41_N_FF_EXP) &&
         s.alloc(&s.mid, r * kRouted * DS41_N_FF_EXP) &&
         s.alloc(&s.down, r * kRouted * kDim) &&
         s.alloc(&s.sg, r * DS41_N_FF_EXP) &&
         s.alloc(&s.su, r * DS41_N_FF_EXP) &&
         s.alloc(&s.sm, r * DS41_N_FF_EXP) && s.alloc(&s.sd, r * kDim) &&
         s.alloc(&s.logits, r * DS41_N_VOCAB) &&
         s.alloc(&s.markov_x,
                 (uint64_t)DS41_DSPARK_MAX_BATCH * DS41_DSPARK_MARKOV_RANK) &&
         s.alloc(&s.bias, DS41_N_VOCAB) &&
         s.alloc(&s.tokens, (uint64_t)(kRows + 1) * DS41_DSPARK_MAX_BATCH) &&
         s.alloc(&s.candidate_ids, DS41_DSPARK_CANDIDATES) &&
         s.alloc(&s.candidate_logits, DS41_DSPARK_CANDIDATES) &&
         s.alloc(&s.draws, r) && s.alloc(&s.proposals, r) &&
         s.alloc(&s.markov_v, DS41_V41_MARKOV_CANDIDATES) &&
         s.alloc(&s.confidence, r) &&
         s.alloc(&s.markov_i, DS41_V41_MARKOV_CANDIDATES) &&
         s.alloc(&s.main_in, f * kFeatureDim) &&
         s.alloc(&s.main_raw, f * kDim) && s.alloc(&s.main_x, f * kDim) &&
         s.alloc(&s.main_kv, DS41_DSPARK_STAGES * f * kHeadDim) &&
         s.alloc(&s.head_x, r * kDim) &&
         s.alloc(&s.markov_rerank_scratch,
                 (uint64_t)DS41_DSPARK_MAX_BATCH *
                     DS41_V41_MARKOV_RERANK_SCRATCH_BYTES);
}

/* One drafting session of a batch: block rows [row0, row0 + kRows) at
 * positions pos .. pos + kRows - 1, attending to ring rows [first, pos). */
struct Job {
  ds41_dspark_draft_request* req = nullptr;
  uint32_t row0 = 0, pos = 0, first = 0, n_ring = 0;
  const float* freq = nullptr;
  bool stochastic = false;
  int selection = DS41_V41_SELECT_ARGMAX;
  float temperature = 1.0f;
};

/* The mix feeds only the expand closing its half, so it waits here (s.mix) and
 * launches beside the half's first large kernel (start_mix), whose own barrier
 * has seen the mix's input complete. */
bool hc_mix(const ds41_dspark_tensor& fn, const ds41_dspark_tensor& scale,
            const ds41_dspark_tensor& base, ds41_dspark_scratch& s,
            const float* h, float* pre, float* post, float* comb, uint32_t n) {
  s.mix = {f32(fn), h, f32(scale), f32(base), pre, post, comb, n};
  return true;
}

/* Launches the waiting mix, if any, beside the ordinary launch just made. */
bool start_mix(ds41_dspark_scratch& s) {
  /* One launch for all rows: two would overlap in the kernel's shared sums. */
  static_assert(kMaxRows <= DS41_V41_MIX_UNORDERED_ROWS);
  const auto m = std::exchange(s.mix, {});
  return !m.n || ds41_v41_hc_mix(m.fn, m.h, m.scale, m.base, s.mixes, m.pre,
                                 m.post, m.comb, kHc, kDim, DS41_RMS_EPS,
                                 DS41_N_HC_SINKHORN_ITER, DS41_HC_EPS, m.n,
                                 nullptr, 1) == 0;
}

/* The DSparkAttention of one stage for every job's block rows in xn: the
 * projections run over all rows, `rows` a job, the positional phases per job.
 */
bool attention(const ds41_dspark_stage& st, ds41_dspark_scratch& s,
               uint32_t stage, const std::vector<Job>& jobs, uint32_t rows) {
  const uint32_t n = (uint32_t)jobs.size() * rows;
  const float eps = DS41_RMS_EPS;
  if (dense_f16_q4(st.q_a, n) && dense_f16_q4(st.kv, n) &&
      st.q_a.k == st.kv.k) {
    if (ds41_v41_dense_f16_pair((int)st.q_a.type, st.q_a.p, s.qa,
                                (uint32_t)st.q_a.rows, st.kv.p, s.kv,
                                (uint32_t)st.kv.rows, s.xn, n, st.q_a.k, 0))
      return false;
  } else if (st.q_a.type == DS41_TENSOR_Q4_K &&
             st.kv.type == DS41_TENSOR_Q4_K && st.q_a.k == st.kv.k &&
             st.q_a.k % 256 == 0 && slices(st.q_a) == slices(st.kv)) {
    const uint32_t chunk = DS41_V41_GEMV_MAX_TOKENS;
    const int sl = slices(st.q_a);
    for (uint32_t r = 0; r < n; r += chunk) {
      const uint32_t m = std::min(chunk, n - r);
      if (ds41_v41_gemv_pair(
              (int)st.q_a.type, st.q_a.p, s.qa + (uint64_t)r * st.q_a.rows,
              (uint32_t)st.q_a.rows, st.kv.p, s.kv + (uint64_t)r * st.kv.rows,
              (uint32_t)st.kv.rows, s.xn + (uint64_t)r * st.q_a.k, st.q_a.k, sl,
              m))
        return false;
    }
  } else if (!lin_rows(st.q_a, s.xn, s.qa, n) ||
             !lin_rows(st.kv, s.xn, s.kv, n)) {
    return false;
  }
  if (!start_mix(s))
    return false;
  {
    std::vector<const float*> inv_freqs(jobs.size());
    std::vector<uint32_t> pos0s(jobs.size());
    for (size_t i = 0; i < jobs.size(); i++) {
      inv_freqs[i] = jobs[i].freq;
      pos0s[i] = jobs[i].pos;
    }
    if (ds41_v41_q_kv_norm_batch(s.qa, f32(st.q_a_norm), s.qr, nullptr,
                                 DS41_N_LORA_Q, s.kv, f32(st.kv_a_norm), s.kvn,
                                 kHeadDim, kRot, inv_freqs.data(), pos0s.data(),
                                 (uint32_t)jobs.size(), rows, eps))
      return false;
  }
  if (!lin_rows(st.q_b, s.qr, s.q, n))
    return false;
  {
    std::vector<ds41_dspark_attn_job> attn_jobs(jobs.size());
    for (size_t i = 0; i < jobs.size(); i++) {
      const Job& j = jobs[i];
      attn_jobs[i] = {
          s.q + (uint64_t)j.row0 * kQDim,
          j.req->state->ring + stage * kRingFloats,
          s.kvn + (uint64_t)j.row0 * kHeadDim,
          s.o + (uint64_t)j.row0 * kQDim,
          j.freq,
          j.first,
          j.n_ring,
          j.pos,
      };
    }
    if (ds41_v41_dspark_attention_rope_batch(
            attn_jobs.data(), (uint32_t)attn_jobs.size(), DS41_N_SWA, rows,
            f32(st.sinks), DS41_N_HEAD, kHeadDim, kRot,
            1.0f / sqrtf((float)kHeadDim)))
      return false;
  }
  /* Grouped LoRA output: group g maps head slice g of every row. */
  const uint32_t o_rows = DS41_N_OUT_GROUP * DS41_N_LORA_O;
  if (n > DS41_V41_GEMV_MAX_TOKENS && st.o_a.type == DS41_TENSOR_Q4_K &&
      DS41_N_LORA_O % 256 == 0 && kGroupDim % 256 == 0) {
    if (ds41_v41_dense_f16((int)st.o_a.type, st.o_a.p, s.o, s.oa, DS41_N_LORA_O,
                           n, kGroupDim, DS41_N_OUT_GROUP, 0))
      return false;
  } else {
    const bool gemv = gemv_type(st.o_a.type);
    const uint32_t chunk = gemv ? DS41_V41_GEMV_MAX_TOKENS : kRows;
    for (uint32_t r = 0; r < n; r += chunk) {
      const uint32_t m = std::min(chunk, n - r);
      const float* o = s.o + (uint64_t)r * kQDim;
      float* oa = s.oa + (uint64_t)r * o_rows;
      if (gemv ? ds41_v41_gemv((int)st.o_a.type, st.o_a.p, o, oa, o_rows,
                               kGroupDim, DS41_N_LORA_O, 0, m, kQDim, o_rows)
               : ds41_mmq_grouped_vec_typed((int)st.o_a.type, st.o_a.p, o, oa,
                                            DS41_N_LORA_O, (int)m, kGroupDim,
                                            DS41_N_OUT_GROUP, 0))
        return false;
    }
  }
  return lin_rows(st.o_b, s.oa, s.attn_out, n);
}

/* The routed experts' FP32-activation GEMV (ds41_expert_gemv.hip.cpp) covers
 * the drafter's K-quant and IQ1/IQ2 layers: one fused gate/up/SwiGLU launch and
 * one down launch replace the three mmvq passes and their Q8_1 rounding,
 * streaming the weights at the dense GEMV's bandwidth. */
static int expert_block_bytes(uint32_t type) {
  switch (type) {
    case 10:
      return 84;  // Q2_K
    case 12:
      return 144;  // Q4_K
    case 16:
      return 66;  // IQ2_XXS
    case 17:
      return 74;  // IQ2_XS
    case 19:
      return 50;  // IQ1_S
    case 22:
      return 82;  // IQ2_S
    case 29:
      return 56;  // IQ1_M
    default:
      return 0;
  }
}

/* The weights of the drafter's matvecs to come, in launch order, which
 * ds41_v41_read_on brings into the last level cache ahead of each. */
struct ReadOn {
  ds41_v41_read_on_list list{};

  void add(const void* w, uint64_t bytes, const void* up = nullptr,
           const int32_t* ids = nullptr, uint32_t slots = 1) {
    list.next[list.count++] = {.w = w,
                               .up = up,
                               .table = nullptr,
                               .up_table = nullptr,
                               .ids = ids,
                               .bytes = bytes,
                               .slots = slots};
  }
  void add(const ds41_dspark_tensor& t, const void* up = nullptr) {
    // Other types take kernels the meter does not count.
    if (gemv_type(t.type))
      add(t.p,
          t.rows * t.k / 256 *
              (t.type == DS41_TENSOR_Q4_K   ? 144
               : t.type == DS41_TENSOR_Q5_K ? 176
                                            : 272),
          up);
  }
  /* A stage up to its shared expert's gate and up. */
  void add_stage(const ds41_dspark_stage& st) {
    add(st.q_a);
    add(st.kv);
    add(st.q_b);
    add(st.o_a);
    add(st.o_b);
    add(st.gate_shexp, st.up_shexp.p);
  }
  bool launch() const { return ds41_v41_read_on(&list) == 0; }
};

/* The shared expert's SwiGLU rows. */
bool shared_act(const ds41_dspark_stage& st, ds41_dspark_scratch& s,
                uint32_t n) {
  if (dense_f16_q4(st.gate_shexp, n) && dense_f16_q4(st.up_shexp, n) &&
      st.gate_shexp.k == st.up_shexp.k) {
    if (ds41_v41_dense_f16_pair((int)st.gate_shexp.type, st.gate_shexp.p, s.sg,
                                DS41_N_FF_EXP, st.up_shexp.p, s.su,
                                DS41_N_FF_EXP, s.xn, n, kDim, 0) ||
        ds41_v41_swiglu(s.sg, s.su, nullptr, s.sm, n, DS41_N_FF_EXP,
                        kSwigluLimit))
      return false;
  } else if (st.gate_shexp.type == st.up_shexp.type &&
             gemv_type(st.gate_shexp.type)) {
    for (uint32_t r = 0; r < n; r += DS41_V41_GEMV_MAX_TOKENS)
      if (ds41_v41_gemv_swiglu(
              (int)st.gate_shexp.type, st.gate_shexp.p, st.up_shexp.p,
              s.xn + (uint64_t)r * kDim, s.sm + (uint64_t)r * DS41_N_FF_EXP,
              DS41_N_FF_EXP, kDim, kSwigluLimit, 0,
              std::min<uint32_t>(DS41_V41_GEMV_MAX_TOKENS, n - r)))
        return false;
  } else if (!lin_rows(st.gate_shexp, s.xn, s.sg, n) ||
             !lin_rows(st.up_shexp, s.xn, s.su, n) ||
             ds41_v41_swiglu(s.sg, s.su, nullptr, s.sm, n, DS41_N_FF_EXP,
                             kSwigluLimit)) {
    return false;
  }
  return true;
}

/* `next` lists what follows the stage's routed experts. */
bool moe(const ds41_dspark_stage& st, ds41_dspark_scratch& s, uint32_t n,
         const ReadOn& next) {
  const int experts = (int)DS41_DSPARK_EXPERTS;
  const int gu_type = (int)st.gate_exps.type;
  const uint64_t gu_bytes =
      (uint64_t)DS41_N_FF_EXP * kDim / 256 * expert_block_bytes(gu_type);
  const uint64_t down_bytes = (uint64_t)kDim * DS41_N_FF_EXP / 256 *
                              expert_block_bytes(st.down_exps.type);
  const bool gemv_experts = gu_type == (int)st.up_exps.type &&
                            gu_type == (int)st.down_exps.type &&
                            expert_block_bytes(gu_type) != 0;
  const auto routed_f16_ok = [](int type) {
    return type == 10 || type == 16 || type == 17 || type == 19 || type == 22 ||
           type == 29 || type == 39;
  };
  const bool routed_f16_experts =
      n > DS41_V41_EXPERT_PLAN_COLS && gu_type == (int)st.up_exps.type &&
      routed_f16_ok(gu_type) && routed_f16_ok((int)st.down_exps.type) &&
      expert_block_bytes(gu_type) != 0 &&
      expert_block_bytes(st.down_exps.type) != 0;
  /* The router, the routes and a small batch's plan take little memory
   * bandwidth: they run beside the shared expert, which reads the same input,
   * and the routed gate/up starts beside its down projection, whose launch
   * waited for them. */
  const bool beside = st.gate_inp.type == DS41_TENSOR_F32 &&
                      st.gate_inp.rows % 8 == 0 &&
                      n <= DS41_V41_EXPERT_PLAN_COLS;
  const bool planned = beside && gemv_experts && n > 1;
  ds41_v41_ticket* const ticket = beside ? &s.route_ticket : nullptr;
  if (!shared_act(st, s, n) ||
      (beside ? ds41_v41_matmul_f32(f32(st.gate_inp), s.xn, s.router,
                                    (uint32_t)st.gate_inp.rows, st.gate_inp.k,
                                    n, ticket) != 0
              : !lin_rows(st.gate_inp, s.xn, s.router, n)) ||
      ds41_v41_route(s.router, f32(st.probs_b), s.route_ids, s.route_w,
                     DS41_DSPARK_EXPERTS, kRouted, DS41_EXPERT_WEIGHT_SCALE, n,
                     nullptr, 0, ticket) ||
      (planned &&
       ds41_v41_expert_plan(s.route_ids, n * kRouted, s.expert_plan, ticket)) ||
      !start_mix(s) || !lin_rows(st.down_shexp, s.sm, s.sd, n))
    return false;
  /* For concurrent DSpark batches wider than the 16-row GEMV plan (C4=20,
   * C8=40), run the full routed MoE in one FP16 WMMA pass instead of 2-3
   * chunked GEMV passes that re-read hot drafter experts. */
  if (routed_f16_experts) {
    const uint32_t slots = n * kRouted;
    const uint32_t tile_slots =
        ds41_v41_routed_tile_slots(slots, DS41_DSPARK_EXPERTS);
    const uint32_t n_tiles =
        std::min(slots, slots / tile_slots + DS41_DSPARK_EXPERTS);
    auto* xn_half = reinterpret_cast<uint16_t*>(s.u);
    auto* mid_half = reinterpret_cast<uint16_t*>(s.g);
    if (ds41_v41_to_half(s.xn, xn_half, (uint64_t)n * kDim) ||
        ds41_v41_routed_plan_device(s.route_ids, slots, DS41_DSPARK_EXPERTS,
                                    s.route_rows, s.route_bounds, s.route_tiles,
                                    tile_slots) ||
        ds41_v41_routed_f16(gu_type, st.gate_exps.p, st.up_exps.p, gu_bytes,
                            xn_half, kRouted, s.route_rows, s.route_bounds,
                            s.route_tiles, n_tiles, tile_slots, s.route_w,
                            kSwigluLimit, mid_half, 1, DS41_N_FF_EXP, kDim) ||
        ds41_v41_routed_f16((int)st.down_exps.type, st.down_exps.p, nullptr,
                            down_bytes, mid_half, 1, s.route_rows,
                            s.route_bounds, s.route_tiles, n_tiles, tile_slots,
                            nullptr, 0.0f, s.down, 0, kDim, DS41_N_FF_EXP))
      return false;
  } else if (gemv_experts && n > 1) {
    for (uint32_t r = 0; r < n; r += DS41_V41_EXPERT_PLAN_COLS) {
      const uint32_t m = std::min<uint32_t>(DS41_V41_EXPERT_PLAN_COLS, n - r);
      const uint32_t chunk_slots = m * kRouted;
      const uint64_t slot0 = (uint64_t)r * kRouted;
      if (m == 1) {
        if (ds41_v41_gemv_experts_swiglu(
                gu_type, st.gate_exps.p, st.up_exps.p, gu_bytes,
                s.route_ids + slot0, chunk_slots, s.xn + (uint64_t)r * kDim,
                kDim, kRouted, s.route_w + slot0, kSwigluLimit,
                s.mid + slot0 * DS41_N_FF_EXP, DS41_N_FF_EXP, kDim, nullptr,
                nullptr, 1) ||
            ds41_v41_gemv_experts((int)st.down_exps.type, st.down_exps.p,
                                  down_bytes, s.route_ids + slot0, chunk_slots,
                                  s.mid + slot0 * DS41_N_FF_EXP, DS41_N_FF_EXP,
                                  1, s.down + slot0 * kDim, kDim, DS41_N_FF_EXP,
                                  nullptr, 1))
          return false;
      } else {
        if ((!planned && ds41_v41_expert_plan(s.route_ids + slot0, chunk_slots,
                                              s.expert_plan)) ||
            ds41_v41_gemv_experts_grouped(
                gu_type, st.gate_exps.p, st.up_exps.p, s.route_w + slot0,
                kSwigluLimit, gu_bytes, s.expert_plan, chunk_slots, m,
                s.xn + (uint64_t)r * kDim, kDim, kRouted,
                s.mid + slot0 * DS41_N_FF_EXP, DS41_N_FF_EXP, kDim, nullptr,
                nullptr, 1, planned && n <= 8))
          return false;
        /* One session's stage: every matvec is on the meter. */
        if (n <= kRows) {
          ReadOn on;
          on.add(st.down_exps.p, down_bytes, nullptr,
                 ds41_v41_plan_experts(s.expert_plan, chunk_slots),
                 chunk_slots);
          for (uint32_t i = 0; i < next.list.count; i++)
            on.list.next[on.list.count++] = next.list.next[i];
          if (!on.launch())
            return false;
        }
        if (ds41_v41_gemv_experts_grouped(
                (int)st.down_exps.type, st.down_exps.p, nullptr, nullptr, 0.0f,
                down_bytes, s.expert_plan, chunk_slots, m,
                s.mid + slot0 * DS41_N_FF_EXP, DS41_N_FF_EXP, 1,
                s.down + slot0 * kDim, kDim, DS41_N_FF_EXP, nullptr, nullptr,
                1))
          return false;
      }
    }
  } else if (gemv_experts) {
    if (ds41_v41_gemv_experts_swiglu(
            gu_type, st.gate_exps.p, st.up_exps.p, gu_bytes, s.route_ids,
            n * kRouted, s.xn, kDim, kRouted, s.route_w, kSwigluLimit, s.mid,
            DS41_N_FF_EXP, kDim, nullptr, nullptr, 1) ||
        ds41_v41_gemv_experts((int)st.down_exps.type, st.down_exps.p,
                              down_bytes, s.route_ids, n * kRouted, s.mid,
                              DS41_N_FF_EXP, 1, s.down, kDim, DS41_N_FF_EXP,
                              nullptr, 1))
      return false;
  } else {
    /* MMVQ block by block: each block's launch is its own pass's. */
    for (uint32_t r = 0; r < n; r += kRows) {
      const uint32_t m = std::min(kRows, n - r);
      const uint64_t slot = (uint64_t)r * kRouted;
      const uint64_t ff = slot * DS41_N_FF_EXP;
      if (ds41_mmq_moe_vec_typed(gu_type, st.gate_exps.p,
                                 s.xn + (uint64_t)r * kDim, s.route_ids + slot,
                                 s.g + ff, DS41_N_FF_EXP, kDim, (int)m, experts,
                                 (int)kRouted, 0) ||
          ds41_mmq_moe_vec_typed((int)st.up_exps.type, st.up_exps.p,
                                 s.xn + (uint64_t)r * kDim, s.route_ids + slot,
                                 s.u + ff, DS41_N_FF_EXP, kDim, (int)m, experts,
                                 (int)kRouted, 0) ||
          ds41_v41_swiglu(s.g + ff, s.u + ff, s.route_w + slot, s.mid + ff,
                          m * kRouted, DS41_N_FF_EXP, kSwigluLimit) ||
          ds41_mmq_moe_vec_typed((int)st.down_exps.type, st.down_exps.p,
                                 s.mid + ff, s.route_ids + slot,
                                 s.down + slot * kDim, kDim, DS41_N_FF_EXP,
                                 (int)(m * kRouted), experts, 1, 0))
        return false;
    }
  }
  return true;
}

}  // namespace

bool ds41_dspark_has_confidence(const ds41_dspark_model* m) {
  return m && m->confidence.p && m->confidence.type == DS41_TENSOR_F32 &&
         m->confidence.k == kDim + DS41_DSPARK_MARKOV_RANK &&
         (!m->confidence_bias.p || m->confidence_bias.type == DS41_TENSOR_F32);
}

bool ds41_dspark_upload(ds41_dspark_model* m) {
  /* F16 tensors widen to F32, except the Markov tables. A rank-256 F16 W2 also
   * gets a 4-bit copy (18.6 MB against 66.2 MB) that screens the vocabulary. */
  const auto widen = [m](const ds41_dspark_source& src) {
    return src.src->type == DS41_TENSOR_F16 && src.dst != &m->markov_w1 &&
           src.dst != &m->markov_w2;
  };
  const auto q4_w2 = [m](const ds41_dspark_source& src) {
    return src.dst == &m->markov_w2 && src.src->type == DS41_TENSOR_F16 &&
           src.dst->k == DS41_DSPARK_MARKOV_RANK &&
           src.dst->rows == DS41_N_VOCAB;
  };
  constexpr uint64_t kAlign = 256;
  constexpr uint64_t kChunk = 64ull << 20;
  std::vector<uint64_t> offsets;
  uint64_t total = 0;
  for (const ds41_dspark_source& src : m->sources) {
    const uint64_t bytes =
        (q4_w2(src) ? DS41_DSPARK_MARKOV_Q4_BYTES : 0) +
        (widen(src) ? src.src->elements * sizeof(float) : src.src->bytes);
    offsets.push_back(total);
    total += (bytes + kAlign - 1) / kAlign * kAlign;
  }
  if (const hipError_t err = hipMalloc(&m->device, total); err != hipSuccess) {
    (void)hipGetLastError();
    size_t free_b = 0, total_b = 0;
    (void)hipMemGetInfo(&free_b, &total_b);
    fprintf(stderr,
            "ds41: DSpark drafter needs %.2f GiB of GPU memory, %.2f GiB free "
            "of %.2f GiB after the backbone: %s\n",
            (double)total / 1073741824.0, (double)free_b / 1073741824.0,
            (double)total_b / 1073741824.0, hipGetErrorString(err));
    m->device = nullptr;
    return false;
  }
  m->device_bytes = total;
  gufo::hip::HostAllocations host;
  void* staging = nullptr;
  if (host.Allocate(&staging, kChunk) != hipSuccess)
    return false;
  const gufo::platform::PlatformFile fd = m->file.shard_fd[0];
  bool ok = true;
  std::vector<uint16_t> half;
  std::vector<float> full;
  for (size_t i = 0; i < m->sources.size() && ok; i++) {
    const ds41_tensor* t = m->sources[i].src;
    ds41_dspark_tensor* dst = m->sources[i].dst;
    uint8_t* out = static_cast<uint8_t*>(m->device) + offsets[i];
    const uint64_t at = t->abs_offset - m->file.shard_offset[0];
    if (widen(m->sources[i])) {
      half.resize(t->elements);
      full.resize(t->elements);
      ok =
          gufo::platform::ReadFileAt(fd, half.data(), t->bytes, at) == t->bytes;
      for (uint64_t j = 0; ok && j < t->elements; j++)
        full[j] = half_to_float(half[j]);
      ok = ok && hipMemcpy(out, full.data(), t->elements * sizeof(float),
                           hipMemcpyHostToDevice) == hipSuccess;
      dst->type = DS41_TENSOR_F32;
    } else {
      uint8_t* q4 = nullptr;
      if (q4_w2(m->sources[i])) {
        q4 = out;
        out += DS41_DSPARK_MARKOV_Q4_BYTES;
      }
      for (uint64_t done = 0; ok && done < t->bytes; done += kChunk) {
        const uint64_t bytes = std::min(kChunk, t->bytes - done);
        ok = gufo::platform::ReadFileAt(fd, staging, bytes, at + done) ==
                 bytes &&
             hipMemcpy(out + done, staging, bytes, hipMemcpyHostToDevice) ==
                 hipSuccess;
      }
      if (ok && q4) {
        auto* codes = reinterpret_cast<uint32_t*>(q4);
        auto* scales =
            reinterpret_cast<uint16_t*>(q4 + (uint64_t)DS41_N_VOCAB * 128);
        ok = ds41_v41_quantize_markov_q4(reinterpret_cast<const uint16_t*>(out),
                                         codes, scales, DS41_N_VOCAB) == 0;
        if (ok) {
          m->markov_w2_qs = codes;
          m->markov_w2_scales = scales;
        }
      }
    }
    gufo::platform::Advise(fd, gufo::platform::AdviseHint::kDontNeed, at,
                           t->bytes);
    dst->p = out;
  }
  host.Reset();
  if (ok) {
    m->scratch = new ds41_dspark_scratch();
    ok = alloc_scratch(*m->scratch);
  }
  return ok;
}

namespace {
/* A TP2 rank's output weight: its vocabulary rows of the whole tensor. */
const ds41_tensor* sliced_output(const ds41_engine* engine) {
  const ds41_tensor* w =
      engine && engine->weights ? engine->weights->output : nullptr;
  return w && ds41_tensor_is_slice(w) ? w : nullptr;
}
}  // namespace

uint64_t ds41_dspark_head_bytes(const ds41_engine* engine) {
  uint64_t bytes = ds41_v41_draft_head_bytes(DS41_N_VOCAB, kDim);
  if (const ds41_tensor* w = sliced_output(engine))
    bytes += w->bytes / w->dim[1] * ds41_tensor_full_rows(w);
  return bytes;
}

bool ds41_dspark_prepare_head(ds41_engine* engine) {
  if (!engine || !engine->dspark)
    return false;
  ds41_dspark_model* m = engine->dspark;
  uint32_t type = 0, rows = 0, k = 0;
  const void* exact_p = nullptr;
  if (!ds41_engine_output_weight(engine, &type, &exact_p, &rows, &k))
    return false;
  /* A TP2 rank loads the whole output weight: the drafter ranks the whole
   * vocabulary. */
  if (const ds41_tensor* w = sliced_output(engine)) {
    const uint64_t row_bytes = w->bytes / w->dim[1];
    const uint64_t full = row_bytes * ds41_tensor_full_rows(w);
    void* copy = nullptr;
    if (hipMalloc(&copy, full) != hipSuccess) {
      (void)hipGetLastError();
      return false;
    }
    const uint64_t sent = ds41_gpu_upload_rows(
        engine->model, w->abs_offset - (uint64_t)w->first_row * row_bytes, 1,
        full, full, copy);
    if (!sent || !ds41_gpu_release_model_staging()) {
      (void)hipGetLastError();
      (void)hipFree(copy);
      return false;
    }
    m->full_head = copy;
    m->full_head_bytes = full;
    m->draft_head_exact_type = type;
    exact_p = copy;
    rows = (uint32_t)ds41_tensor_full_rows(w);
  }
  if (rows != DS41_N_VOCAB || k != kDim)
    return false;
  if (type != DS41_TENSOR_Q8_0 && type != DS41_TENSOR_Q4_K &&
      type != DS41_TENSOR_Q5_K && type != DS41_TENSOR_Q6_K)
    return false;
  const uint64_t bytes = ds41_v41_draft_head_bytes(rows, k);
  void* buf = nullptr;
  if (hipMalloc(&buf, bytes) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  if (ds41_v41_draft_head_encode((int)type, exact_p, buf, rows, k) != 0 ||
      hipDeviceSynchronize() != hipSuccess) {
    (void)hipGetLastError();
    (void)hipFree(buf);
    return false;
  }
  m->draft_head = buf;
  m->draft_head_bytes = bytes;
  m->draft_head_exact_type = type;
  m->draft_head_exact_p = exact_p;
  return true;
}

void ds41_dspark_free(ds41_dspark_model* m) {
  if (!m)
    return;
  delete m->scratch;
  m->scratch = nullptr;
  if (m->draft_head)
    (void)hipFree(m->draft_head);
  m->draft_head = nullptr;
  m->draft_head_bytes = 0;
  m->draft_head_exact_p = nullptr;
  if (m->full_head)
    (void)hipFree(m->full_head);
  m->full_head = nullptr;
  m->full_head_bytes = 0;
  m->markov_w2_qs = nullptr;
  m->markov_w2_scales = nullptr;
  if (m->device)
    (void)hipFree(m->device);
  m->device = nullptr;
}

static constexpr uint64_t kRingBytes =
    DS41_DSPARK_STAGES * kRingFloats * sizeof(float);
static constexpr uint64_t kProposalBytes = kRows * sizeof(ds41_v41_proposal);

void ds41_dspark_count(gufo::hip::LoadCount& count) {
  ds41_dspark_scratch scratch;
  scratch.counting = &count.buffers;
  (void)alloc_scratch(scratch);
  void* none = nullptr;
  for (const uint64_t bytes :
       {kRingBytes, kProposalBytes, ds41_decoder_features_bytes()})
    (void)count.state.Loose(&none, bytes, "drafter state");
}

ds41_dspark_state* ds41_dspark_state_create(ds41_engine* engine,
                                            ds41_decoder* decoder) {
  if (!engine || !engine->dspark || !engine->dspark->device || !decoder ||
      !ds41_decoder_enable_features(decoder))
    return nullptr;
  auto* s = new ds41_dspark_state();
  s->engine = engine;
  s->decoder = decoder;
  void *ring = nullptr, *proposals = nullptr;
  if (hipMalloc(&ring, kRingBytes) != hipSuccess ||
      hipMalloc(&proposals, kProposalBytes) != hipSuccess) {
    (void)hipFree(ring);
    delete s;
    return nullptr;
  }
  s->ring = static_cast<float*>(ring);
  s->proposals = static_cast<ds41_v41_proposal*>(proposals);
  /* Each evaluation's features go through these (project_features), then
   * usually through the drafter. */
  const ds41_dspark_model* m = engine->dspark;
  ReadOn on;
  on.add(m->fc);
  for (const ds41_dspark_stage& stage : m->stage)
    on.add(stage.kv);
  on.add_stage(m->stage[0]);
  ds41_decoder_follow(decoder, &on.list);
  return s;
}

void ds41_dspark_state_destroy(ds41_dspark_state* s) {
  if (!s)
    return;
  (void)hipFree(s->ring);
  (void)hipFree(s->proposals);
  delete s;
}

void ds41_dspark_state_reset(ds41_dspark_state* s, uint32_t pos) {
  s->ring_start = s->ring_end = pos;
}

uint32_t ds41_dspark_state_end(const ds41_dspark_state* s) {
  return s->ring_end;
}

const ds41_v41_proposal* ds41_dspark_proposals(const ds41_dspark_state* s) {
  return s->proposals;
}

uint64_t ds41_dspark_ring_bytes(void) {
  return DS41_DSPARK_STAGES * kRingFloats * sizeof(float);
}

float* ds41_dspark_state_ring(ds41_dspark_state* s, uint64_t* bytes) {
  *bytes = ds41_dspark_ring_bytes();
  return s->ring;
}

void ds41_dspark_state_range(const ds41_dspark_state* s, uint32_t* start,
                             uint32_t* end) {
  *start = s->ring_start;
  *end = s->ring_end;
}

bool ds41_dspark_state_set_range(ds41_dspark_state* s, uint32_t start,
                                 uint32_t end) {
  if (start > end)
    return false;
  s->ring_start = start;
  s->ring_end = end;
  return true;
}

namespace {
/* main_kv = each stage's wkv(main_norm(main_proj(features))), `rows` rows a
 * stage. */
bool project_features(const ds41_dspark_model* m, const float* features,
                      uint32_t rows) {
  ds41_dspark_scratch& sc = *m->scratch;
  if (!lin_rows(m->fc, features, sc.main_raw, rows) ||
      ds41_v41_rms_norm(sc.main_raw, f32(m->main_norm), sc.main_x, rows, kDim,
                        DS41_RMS_EPS))
    return false;
  static_assert(DS41_DSPARK_STAGES <= DS41_V41_GEMV_AREAS);
  for (uint32_t st = 0; st < DS41_DSPARK_STAGES; st++) {
    const ds41_dspark_tensor& kv = m->stage[st].kv;
    float* out = sc.main_kv + (uint64_t)st * rows * kHeadDim;
    /* Small matvecs of one input: the later ones run beside the first, whose
     * barrier saw their input. The ticket's steps are all done by then. */
    if (kv.type == DS41_TENSOR_Q4_K && kv.k % 256 == 0 &&
                rows <= DS41_V41_GEMV_MAX_TOKENS
            ? ds41_v41_gemv(
                  (int)kv.type, kv.p, sc.main_x, out, (uint32_t)kv.rows, kv.k,
                  0, slices(kv), rows, kv.k, (uint32_t)kv.rows,
                  st > 0 ? &sc.route_ticket : nullptr, nullptr, st) != 0
            : !lin_rows(kv, sc.main_x, out, rows))
      return false;
  }
  return true;
}

/* Puts rows [row0, row0 + rows) of the `total` in main_kv into the session's
 * rings as positions pos0 on: kv_norm, roped and rounded to FP8. */
bool store_rings(ds41_dspark_state* s, uint32_t row0, uint32_t rows,
                 uint32_t total, uint32_t pos0) {
  const ds41_dspark_model* m = s->engine->dspark;
  ds41_v41_ring_rows_desc d{};
  d.x = m->scratch->main_kv + (uint64_t)row0 * kHeadDim;
  static_assert(DS41_DSPARK_STAGES <= DS41_V41_RING_PARTS);
  for (uint32_t st = 0; st < DS41_DSPARK_STAGES; st++)
    d.weight[st] = f32(m->stage[st].kv_a_norm);
  d.ring = s->ring;
  d.inv_freq = ds41_decoder_freq_plain(s->decoder);
  d.parts = DS41_DSPARK_STAGES;
  d.part_rows = total;
  d.window = DS41_N_SWA;
  d.dim = kHeadDim;
  d.rope_dim = kRot;
  if (ds41_v41_ring_rows(&d, pos0, rows, DS41_RMS_EPS))
    return false;
  if (pos0 != s->ring_end)
    s->ring_start = pos0;
  s->ring_end = pos0 + rows;
  return true;
}
}  // namespace

bool ds41_dspark_inject(ds41_dspark_state* s, uint32_t pos0, uint32_t rows) {
  if (rows == 0)
    return true;
  uint32_t fpos0 = 0, frows = 0;
  const float* features = ds41_decoder_features(s->decoder, &fpos0, &frows);
  if (!features || rows > DS41_DSPARK_FEATURE_ROWS || pos0 < fpos0 ||
      pos0 + rows > fpos0 + frows)
    return false;
  /* The drafter and the decoder follow on the same stream: no host sync. */
  return project_features(s->engine->dspark,
                          features + (uint64_t)(pos0 - fpos0) * kFeatureDim,
                          rows) &&
         store_rings(s, 0, rows, rows, pos0) && hipGetLastError() == hipSuccess;
}

bool ds41_dspark_inject_batch(const ds41_dspark_inject_item* items,
                              uint32_t count) {
  if (count == 0)
    return true;
  if (count == 1)
    return ds41_dspark_inject(items[0].state, items[0].pos0, items[0].rows);
  uint32_t total = 0;
  for (uint32_t i = 0; i < count; i++)
    total += items[i].rows;
  if (total == 0)
    return true;
  const uint32_t cap =
      std::max<uint32_t>(DS41_DSPARK_FEATURE_ROWS, DS41_DECODER_MAX_JOINT);
  if (total > cap) {
    for (uint32_t i = 0; i < count; i++)
      if (!ds41_dspark_inject(items[i].state, items[i].pos0, items[i].rows))
        return false;
    return true;
  }
  const ds41_dspark_model* m = items[0].state->engine->dspark;
  ds41_dspark_scratch& sc = *m->scratch;
  uint32_t off = 0;
  for (uint32_t i = 0; i < count; i++) {
    const ds41_dspark_inject_item& it = items[i];
    if (it.rows == 0)
      continue;
    uint32_t fpos0 = 0, frows = 0;
    const float* features =
        ds41_decoder_features(it.state->decoder, &fpos0, &frows);
    if (!features || it.rows > DS41_DSPARK_FEATURE_ROWS || it.pos0 < fpos0 ||
        it.pos0 + it.rows > fpos0 + frows)
      return false;
    if (hipMemcpyAsync(sc.main_in + (uint64_t)off * kFeatureDim,
                       features + (uint64_t)(it.pos0 - fpos0) * kFeatureDim,
                       (uint64_t)it.rows * kFeatureDim * sizeof(float),
                       hipMemcpyDeviceToDevice, 0) != hipSuccess)
      return false;
    off += it.rows;
  }
  if (!project_features(m, sc.main_in, total))
    return false;
  uint32_t row = 0;
  for (uint32_t i = 0; i < count; i++) {
    const ds41_dspark_inject_item& it = items[i];
    if (it.rows != 0 && !store_rings(it.state, row, it.rows, total, it.pos0))
      return false;
    row += it.rows;
  }
  return hipGetLastError() == hipSuccess;
}

bool ds41_dspark_draft(ds41_dspark_state* s, int anchor, int32_t* drafts,
                       uint32_t count, const ds41_dspark_sampler* sampler,
                       float* top, float* confidence) {
  ds41_dspark_draft_request request;
  request.state = s;
  request.anchor = anchor;
  request.drafts = drafts;
  request.count = count;
  request.sampler = sampler;
  request.top = top;
  request.confidence = confidence;
  return ds41_dspark_draft_batch(&request, 1) && request.drafted;
}

bool ds41_dspark_draft_batch(ds41_dspark_draft_request* requests,
                             uint32_t count) {
  if (count > DS41_DSPARK_MAX_BATCH)
    return false;
  std::vector<Job> jobs;
  for (uint32_t i = 0; i < count; i++) {
    ds41_dspark_draft_request& r = requests[i];
    r.drafted = false;
    ds41_dspark_state* s = r.state;
    if (!s || r.count == 0 || r.count > kRows || s->ring_end == s->ring_start)
      continue;
    if (!jobs.empty() &&
        s->engine->dspark != jobs[0].req->state->engine->dspark)
      return false;
    for (const Job& j : jobs)
      if (j.req->state == s)
        return false;
    Job j;
    j.req = &r;
    j.row0 = (uint32_t)jobs.size() * kRows;
    j.pos = s->ring_end;  // the anchor's position
    j.first =
        std::max(s->ring_start, j.pos > DS41_N_SWA ? j.pos - DS41_N_SWA : 0u);
    j.n_ring = j.pos - j.first;
    j.freq = ds41_decoder_freq_plain(s->decoder);
    jobs.push_back(j);
  }
  if (jobs.empty())
    return true;
  const ds41_dspark_model* m = jobs[0].req->state->engine->dspark;
  ds41_dspark_scratch& sc = *m->scratch;
  const uint32_t rows = jobs.size() == 1 ? std::clamp(jobs[0].req->rows,
                                                      jobs[0].req->count, kRows)
                                         : kRows;
  const uint32_t n = (uint32_t)jobs.size() * rows;
  const uint64_t hd = (uint64_t)kHc * kDim;
  constexpr uint32_t kTokenStride =
      kRows + 1;  // a job's anchor and its drafts in sc.tokens

  /* Block rows [anchor, noise ...], replicated over the hc streams; the first
   * stage's pre-mix is one-hot. Sampled requests draw each proposal on the
   * device from the biased top eight, so the next Markov row reads it without a
   * host round trip; the request RNG supplies the draws up front and q returns
   * once per cycle. */
  const size_t token_count = jobs.size() * kTokenStride;
  auto* stage_tokens = reinterpret_cast<int32_t*>(sc.staging + kStageTokens);
  auto* stage_draws = reinterpret_cast<uint64_t*>(sc.staging + kStageDraws);
  std::fill_n(stage_tokens, token_count, -1);
  std::fill_n(stage_draws, n, uint64_t{0});
  bool ok = true;
  bool any_stochastic = false;
  if (sc.noise_host.empty()) {
    const int noise_tok = DS41_DSPARK_NOISE_TOKEN;
    sc.noise_host.resize(kDim);
    ok = ds41_decoder_embed(jobs[0].req->state->decoder, &noise_tok, 1,
                            sc.noise_host.data());
  }
  for (Job& j : jobs) {
    const ds41_dspark_draft_request& r = *j.req;
    stage_tokens[(uint64_t)(j.row0 / kRows) * kTokenStride] = r.anchor;
    j.stochastic = r.sampler && r.sampler->draws && r.sampler->retain;
    if (j.stochastic) {
      uint32_t draws[kRows] = {};
      j.temperature = r.sampler->draws(r.sampler->ctx, r.count, draws);
      std::copy_n(draws, r.count, stage_draws + j.row0);
      j.selection = DS41_V41_SELECT_PROPOSAL;
      any_stochastic = true;
    } else if (r.draws && m->markov_w2_qs && m->markov_w2_scales) {
      j.temperature = r.draws->temperature[0];
      std::copy_n(r.draws->key, r.count, stage_draws + j.row0);
      j.selection = DS41_V41_SELECT_KEYED;
      any_stochastic = true;
    }
    float* dst_rows = reinterpret_cast<float*>(sc.staging + kStageRows) +
                      (uint64_t)j.row0 * kDim;
    ok = ok && ds41_decoder_embed(r.state->decoder, &r.anchor, 1, dst_rows);
    for (uint32_t t = 1; ok && t < rows; t++)
      memcpy(dst_rows + (uint64_t)t * kDim, sc.noise_host.data(),
             kDim * sizeof(float));
  }
  /* Pinned, asynchronous uploads queue behind the work in flight (the
   * previous cycle's injection) instead of waiting for it. */
  ok = ok &&
       (!any_stochastic ||
        hipMemcpyAsync(sc.draws, sc.staging + kStageDraws, n * sizeof(uint64_t),
                       hipMemcpyHostToDevice, 0) == hipSuccess) &&
       hipMemcpyAsync(sc.xn, sc.staging + kStageRows,
                      (uint64_t)n * kDim * sizeof(float), hipMemcpyHostToDevice,
                      0) == hipSuccess &&
       hipMemcpyAsync(sc.tokens, sc.staging + kStageTokens,
                      token_count * sizeof(int32_t), hipMemcpyHostToDevice,
                      0) == hipSuccess &&
       ds41_v41_init_hc(sc.xn, sc.h, sc.pre[0], kHc, kDim, n) == 0;

  /* Shifted mHC as in the decoder: attention takes pre[0] and leaves its mix
   * in pre[1] for the FFN, whose own mix returns to pre[0]. Each expand fuses
   * the next collapse-norm into one launch (bit-identical, E141). */
  for (uint32_t st = 0; st < DS41_DSPARK_STAGES && ok; st++) {
    const ds41_dspark_stage& l = m->stage[st];
    const bool last = st + 1 == DS41_DSPARK_STAGES;
    const float* next_norm =
        last ? f32(m->out_norm) : f32(m->stage[st + 1].attn_norm);
    ReadOn next;
    if (!last)
      next.add_stage(m->stage[st + 1]);
    else if (m->draft_head && m->markov_w2_qs) {
      next.add(m->draft_head, m->draft_head_bytes);
      next.add(m->markov_w2_qs, DS41_DSPARK_MARKOV_Q4_BYTES);
    }
    ok = hc_mix(l.hc_attn_fn, l.hc_attn_scale, l.hc_attn_base, sc, sc.h,
                sc.pre[1], sc.post, sc.comb, n) &&
         (st > 0 ||
          ds41_v41_hc_collapse_norm(sc.h, sc.pre[0], f32(l.attn_norm), sc.xn,
                                    kHc, kDim, DS41_RMS_EPS, n) == 0) &&
         attention(l, sc, st, jobs, rows) && start_mix(sc) &&
         ds41_v41_hc_expand_collapse_norm(
             sc.attn_out, sc.h, sc.post, sc.comb, sc.h2, sc.pre[1],
             f32(l.ffn_norm), sc.xn, kHc, kDim, DS41_RMS_EPS, n) == 0 &&
         hc_mix(l.hc_ffn_fn, l.hc_ffn_scale, l.hc_ffn_base, sc, sc.h2,
                sc.pre[0], sc.ffn_post, sc.ffn_comb, n) &&
         moe(l, sc, n, next) && start_mix(sc) &&
         ds41_v41_hc_expand_sum_collapse_norm(
             sc.down, sc.sd, kRouted, sc.h2, sc.ffn_post, sc.ffn_comb, sc.h,
             sc.pre[0], next_norm, sc.xn, kHc, kDim, DS41_RMS_EPS, n) == 0;
  }
  /* Target head over each job's drafted rows (compacted for several jobs),
   * in launches of at most 8 rows: the decode GEMV's per-token arithmetic. */
  std::vector<uint32_t> logits_row0(jobs.size());
  uint32_t head_rows = 0;
  for (uint32_t i = 0; i < jobs.size() && ok; i++) {
    const Job& j = jobs[i];
    logits_row0[i] = head_rows;
    if (jobs.size() > 1)
      ok = hipMemcpyAsync(sc.head_x + (uint64_t)head_rows * kDim,
                          sc.xn + (uint64_t)j.row0 * kDim,
                          (uint64_t)j.req->count * kDim * sizeof(float),
                          hipMemcpyDeviceToDevice, 0) == hipSuccess;
    head_rows += j.req->count;
  }
  const float* head_x = jobs.size() > 1 ? sc.head_x : sc.xn;
  const bool fast_head = m->draft_head != nullptr && m->markov_w2_qs != nullptr;
  if (fast_head) {
    constexpr uint32_t kInputs = DS41_V41_DRAFT_HEAD_INPUTS;
    for (uint32_t r = 0; r < head_rows && ok; r += kInputs)
      ok = ds41_v41_draft_head(m->draft_head, head_x + (uint64_t)r * kDim,
                               sc.logits + (uint64_t)r * DS41_N_VOCAB,
                               DS41_N_VOCAB, kDim,
                               std::min(kInputs, head_rows - r)) == 0;
  } else {
    constexpr uint32_t kHeadRows = 8;
    /* A TP2 rank's own output weight holds its vocabulary rows only. */
    for (uint32_t r = 0; r < head_rows && ok; r += kHeadRows)
      ok =
          m->full_head
              ? ds41_v41_linear(m->draft_head_exact_type, m->full_head,
                                DS41_N_VOCAB, kDim, head_x + (uint64_t)r * kDim,
                                sc.logits + (uint64_t)r * DS41_N_VOCAB,
                                std::min(kHeadRows, head_rows - r))
              : ds41_decoder_output_head(jobs[0].req->state->decoder,
                                         head_x + (uint64_t)r * kDim,
                                         sc.logits + (uint64_t)r * DS41_N_VOCAB,
                                         std::min(kHeadRows, head_rows - r));
  }
  const int format = m->markov_w1.type == DS41_TENSOR_BF16  ? DS41_V41_ROW_BF16
                     : m->markov_w1.type == DS41_TENSOR_F16 ? DS41_V41_ROW_F16
                                                            : DS41_V41_ROW_F32;
  // Later Markov rows depend only on earlier proposals; unused suffixes
  // cannot affect the requested prefix. The transformer body keeps all five
  // rows. The learned acceptance head reads each row's Markov input.
  const bool has_confidence = ds41_dspark_has_confidence(m);
  const auto* w2 = static_cast<const uint16_t*>(m->markov_w2.p);
  const auto job_tokens = [&](const Job& j) {
    return sc.tokens + (uint64_t)(j.row0 / kRows) * kTokenStride;
  };
  const auto accept = [&](const Job& j, uint32_t i, const float* markov_x) {
    return !j.req->confidence || !has_confidence ||
           ds41_v41_dspark_confidence(
               sc.h + (uint64_t)j.row0 * hd, sc.pre[0] + (uint64_t)j.row0 * kHc,
               markov_x, f32(m->confidence),
               m->confidence_bias.p ? f32(m->confidence_bias) : nullptr, kDim,
               DS41_DSPARK_MARKOV_RANK, i, sc.confidence + j.row0) == 0;
  };
  if (m->markov_w2_qs && m->markov_w2_scales) {
    /* The 4-bit W2 screens the vocabulary for the jobs that still draft; each
     * then scores its candidates exactly and leaves its next Markov input. */
    std::vector<uint32_t> active(jobs.size());
    for (uint32_t ji = 0; ji < jobs.size() && ok; ji++) {
      active[ji] = ji;
      ok = ds41_v41_gather_row(
               m->markov_w1.p, format, job_tokens(jobs[ji]), 0,
               sc.markov_x + (uint64_t)ji * DS41_DSPARK_MARKOV_RANK,
               DS41_DSPARK_MARKOV_RANK) == 0;
    }
    for (uint32_t i = 0; ok && !active.empty(); i++) {
      const auto input = [&](size_t b) {
        return sc.markov_x + b * DS41_DSPARK_MARKOV_RANK;
      };
      ds41_v41_markov_screen_batch desc{};
      for (const uint32_t ji : active)
        desc.logit_row[desc.count++] = logits_row0[ji] + i;
      ok = ds41_v41_markov_q4_screen(m->markov_w2_qs, m->markov_w2_scales,
                                     sc.markov_x, sc.logits, DS41_N_VOCAB, desc,
                                     sc.markov_rerank_scratch) == 0;
      for (uint32_t b = 0; b < active.size() && ok; b++)
        ok = accept(jobs[active[b]], i, input(b));
      std::vector<uint32_t> next;
      for (uint32_t b = 0; b < active.size() && ok; b++) {
        const Job& j = jobs[active[b]];
        const uint32_t at = j.row0 + i;
        const bool more = i + 1 < j.req->count;
        ok = ds41_v41_markov_q4_finish(
                 (int)m->draft_head_exact_type,
                 fast_head ? m->draft_head_exact_p : nullptr,
                 head_x + (uint64_t)desc.logit_row[b] * kDim, kDim, w2,
                 input(b), j.selection, sc.draws + at, j.temperature,
                 sc.markov_rerank_scratch +
                     (uint64_t)b * DS41_V41_MARKOV_RERANK_SCRATCH_BYTES,
                 sc.proposals + at, job_tokens(j) + i + 1, m->markov_w1.p,
                 format, more ? input(next.size()) : nullptr) == 0;
        if (more)
          next.push_back(active[b]);
      }
      active = std::move(next);
    }
  } else {
    const bool fused = m->markov_w2.type == DS41_TENSOR_F16 &&
                       m->markov_w2.k == DS41_DSPARK_MARKOV_RANK &&
                       m->markov_w2.rows == DS41_N_VOCAB &&
                       (uintptr_t)m->markov_w2.p % 16 == 0;
    for (uint32_t ji = 0; ji < jobs.size() && ok; ji++) {
      const Job& j = jobs[ji];
      int32_t* tokens = job_tokens(j);
      for (uint32_t i = 0; i < j.req->count && ok; i++) {
        const float* row =
            sc.logits + (uint64_t)(logits_row0[ji] + i) * DS41_N_VOCAB;
        const uint32_t at = j.row0 + i;
        const auto* draw = reinterpret_cast<const uint32_t*>(sc.draws + at);
        ok = ds41_v41_gather_row(m->markov_w1.p, format, tokens, i, sc.markov_x,
                                 DS41_DSPARK_MARKOV_RANK) == 0;
        if (!ok)
          break;
        if (fused)
          ok =
              (j.stochastic
                   ? ds41_v41_markov_propose(
                         w2, sc.markov_x, row, DS41_N_VOCAB, sc.markov_v,
                         sc.markov_i, sc.candidate_ids, sc.candidate_logits,
                         draw, j.temperature, sc.proposals + at, tokens + i + 1)
                   : ds41_v41_markov_argmax(w2, sc.markov_x, row, DS41_N_VOCAB,
                                            sc.markov_v, sc.markov_i, tokens,
                                            i + 1)) == 0;
        else
          ok = lin(m->markov_w2, sc.markov_x, sc.bias, 1) &&
               (j.stochastic ? ds41_v41_propose_top8(
                                   row, sc.bias, DS41_N_VOCAB, sc.candidate_ids,
                                   sc.candidate_logits, draw, j.temperature,
                                   sc.proposals + at, tokens + i + 1)
                             : ds41_v41_argmax_bias(row, sc.bias, DS41_N_VOCAB,
                                                    tokens, i + 1)) == 0;
        ok = ok && accept(j, i, sc.markov_x);
      }
    }
  }
  if (jobs.size() == 1 && jobs[0].req->verifier)
    ok = ok && ds41_decoder_read_ahead(jobs[0].req->verifier);
  /* Asynchronous pinned downloads followed by one stream sync. */
  auto* out_tokens = reinterpret_cast<int32_t*>(sc.staging + kStageOutTokens);
  auto* out_q =
      reinterpret_cast<ds41_v41_proposal*>(sc.staging + kStageOutProposals);
  auto* out_conf = reinterpret_cast<float*>(sc.staging + kStageOutConf);
  bool any_learned = false;
  for (const Job& j : jobs)
    any_learned = any_learned || (j.req->confidence && has_confidence);
  ok = ok &&
       hipMemcpyAsync(out_tokens, sc.tokens, token_count * sizeof(int32_t),
                      hipMemcpyDeviceToHost, 0) == hipSuccess &&
       (!any_stochastic ||
        hipMemcpyAsync(out_q, sc.proposals, n * sizeof(ds41_v41_proposal),
                       hipMemcpyDeviceToHost, 0) == hipSuccess) &&
       (!any_learned ||
        hipMemcpyAsync(out_conf, sc.confidence, n * sizeof(float),
                       hipMemcpyDeviceToHost, 0) == hipSuccess);
  for (Job& j : jobs)
    if (ok && j.stochastic)
      ok = hipMemcpyAsync(j.req->state->proposals, sc.proposals + j.row0,
                          j.req->count * sizeof(ds41_v41_proposal),
                          hipMemcpyDeviceToDevice, 0) == hipSuccess;
  const auto wait = ds41_gpu_wait(jobs[0].req->state->engine->tp);
  ok = ok && hipStreamSynchronize(0) == hipSuccess;
  /* A job without finite candidates fails alone, as its own draft would. */
  for (Job& j : jobs) {
    if (!ok)
      break;
    ds41_dspark_draft_request& r = *j.req;
    bool valid = true;
    if (j.stochastic) {
      for (uint32_t i = 0; i < r.count && ok && valid; i++) {
        const ds41_v41_proposal& p = out_q[j.row0 + i];
        valid = p.token >= 0;  // fewer than eight finite candidates
        if (valid)
          r.sampler->retain(r.sampler->ctx, i, p.ids, p.masses, p.size,
                            p.token);
        if (r.top)
          r.top[i] = (float)p.masses[0] / (float)(1u << 24);
        r.drafts[i] = p.token;
      }
    } else {
      const uint64_t base = (uint64_t)(j.row0 / kRows) * kTokenStride + 1;
      for (uint32_t i = 0; i < r.count; i++)
        r.drafts[i] = out_tokens[base + i];
      if (r.margin)
        std::fill_n(r.margin, r.count, -1.0f);
      if (j.selection == DS41_V41_SELECT_KEYED)
        for (uint32_t i = 0; i < r.count; i++) {
          const ds41_v41_proposal& p = out_q[j.row0 + i];
          if (r.top)
            r.top[i] = (float)p.masses[0] / (float)(1u << 24);
          if (r.margin)
            memcpy(r.margin + i, &p.masses[1], sizeof(float));
        }
    }
    if (!valid)
      continue;
    if (r.confidence) {
      if (has_confidence)
        std::copy_n(out_conf + j.row0, r.count, r.confidence);
      else
        std::fill_n(r.confidence, r.count, -1.0f);
    }
    for (uint32_t i = 0; i < r.count && valid; i++)
      valid = r.drafts[i] >= 0;
    r.drafted = valid;
  }
  return ok;
}

uint64_t ds41_dspark_state_bytes(const ds41_dspark_state*) {
  return 2 * sizeof(uint64_t) +
         DS41_DSPARK_STAGES * kRingFloats * sizeof(float);
}

bool ds41_dspark_state_save(const ds41_dspark_state* s,
                            std::vector<uint8_t>* out) {
  const uint64_t header[2] = {s->ring_start, s->ring_end};
  out->insert(out->end(), (const uint8_t*)header, (const uint8_t*)(header + 2));
  const size_t at = out->size();
  const uint64_t bytes = DS41_DSPARK_STAGES * kRingFloats * sizeof(float);
  out->resize(at + bytes);
  return hipMemcpy(out->data() + at, s->ring, bytes, hipMemcpyDeviceToHost) ==
         hipSuccess;
}

bool ds41_dspark_state_load(ds41_dspark_state* s, const uint8_t* data,
                            uint64_t size, uint64_t* consumed) {
  const uint64_t bytes = ds41_dspark_state_bytes(s);
  uint64_t header[2];
  if (size < bytes)
    return false;
  memcpy(header, data, sizeof(header));
  if (header[0] > header[1] || header[1] > UINT32_MAX ||
      hipMemcpy(s->ring, data + sizeof(header), bytes - sizeof(header),
                hipMemcpyHostToDevice) != hipSuccess)
    return false;
  s->ring_start = (uint32_t)header[0];
  s->ring_end = (uint32_t)header[1];
  *consumed = bytes;
  return true;
}

bool ds41_dspark_copy_logits(const ds41_engine* engine, float* out,
                             uint32_t row0, uint32_t rows) {
  const ds41_dspark_model* m =
      engine && engine->dspark ? engine->dspark : nullptr;
  return m && m->scratch && row0 + rows <= kMaxRows &&
         hipMemcpy(out, m->scratch->logits + (uint64_t)row0 * DS41_N_VOCAB,
                   (uint64_t)rows * DS41_N_VOCAB * sizeof(float),
                   hipMemcpyDeviceToHost) == hipSuccess;
}
