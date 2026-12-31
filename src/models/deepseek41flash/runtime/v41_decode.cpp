/* DeepSeek V4.1 Flash decoder.
 *
 * Follows the official inference/model.py: Engram (layers 1 and 14), shifted
 * mHC, CSA2 KV/index sharing, sparse attention with sinks, and the routed +
 * shared MoE. A batch of tokens runs layer-major, so prompts share every
 * weight read; decode is a batch of one. Quantized projections run on the
 * vendored mmvq (up to 8 tokens) and mmq kernels; everything else runs on
 * the kernels in kernels/rocm/ds41_v41.hip.cpp. */
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <future>
#include <gufo/ext/experimental/buffer_sink.hpp>
#include <gufo/ext/experimental/device_lora.hpp>
#include <gufo/ext/experimental/host_allocations.hpp>
#include <gufo/ext/platform/fs.hpp>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "drive_keeper.h"
#include "ds41_v41.h"
#include "engram_row_cache.h"
#include "expert_store.h"
#include "mmq/ds41_mmq.h"
#include "model.h"
#include "model_data_internal.h"
#include "native_internal.h"
#include "resident_api.h"
#include "tensor_types.h"
#include "tp.h"
#include "v41_dspark.h"

namespace {

constexpr uint32_t kHc = DS41_N_HC;
constexpr uint32_t kDim = DS41_N_EMBD;
constexpr uint32_t kHeadDim = DS41_N_HEAD_DIM;
constexpr uint32_t kRot = DS41_N_ROT;
constexpr uint32_t kQDim = DS41_N_HEAD * DS41_N_HEAD_DIM;
constexpr uint32_t kIndexQDim = DS41_N_INDEXER_HEAD * DS41_N_INDEXER_HEAD_DIM;
constexpr uint32_t kGroupDim =
    DS41_N_HEAD_DIM * (DS41_N_HEAD / DS41_N_OUT_GROUP);
constexpr uint32_t kMixes = 2 * kHc + kHc * kHc;
constexpr uint32_t kEngramIn = DS41_ENGRAM_COLS * DS41_ENGRAM_HEAD_DIM;
constexpr uint32_t kEngramOut = kDim * (kHc + 1);
constexpr uint32_t kMinCapacity = 16;  // the smallest batch capacity
/* Bytes per FP4 compressed row (ds41_fp4_rows): KV block 16, index-K block 32.
 */
constexpr uint32_t kCompCodeBytes = kHeadDim / 2,
                   kCompScaleBytes = kHeadDim / 16;
constexpr uint32_t kIndexCodeBytes = DS41_N_INDEXER_HEAD_DIM / 2,
                   kIndexScaleBytes = DS41_N_INDEXER_HEAD_DIM / 32;
constexpr uint64_t kEngramRowsPerThread = 4;
constexpr float kSwigluLimit = DS41_SWIGLU_CLAMP_EXP;
constexpr uint32_t kDecodeRows = 8;  // see ds41_decoder::decode_rows
/* Prompt batches need no single-token arithmetic: from 7 rows the batched
 * paths are faster (7 rows 108 -> 99 ms, 8 rows 122 -> 99 ms). */
constexpr uint32_t kPromptDecodeRows = 6;
/* Batches of at least this many tokens send a wide (prompt-scale) prediction
 * of the next layer's routed experts, which the store's adoption gate
 * mirrors; other prompt batches send ordinary ones. Decode and verification
 * batches (at most DS41_DECODER_MAX_JOINT rows) predict with predict_decode:
 * ordinary prefetches used 21% of their reads and held back the demand reads
 * behind them (DSpark 14.6 -> 18.0 tok/s without them). */
constexpr uint32_t kPrefillPredictTokens = 1024;
/* A prompt batch predicts its next layer only once a layer read at least
 * 1/kPredictMissShare of its route rows. */
constexpr uint32_t kPredictMissShare = 64;
constexpr uint32_t kTraceK = 12;
/* Decode-sized passes (at most the store's Policy::recent_rows, 16) hand the
 * expert store each row's 6 routed experts and the router's next 6 ranks
 * (route_width 12): the next ranks only refresh their eviction ages. */
constexpr uint32_t kRankedRows = 16;
constexpr uint32_t kRankedWidth = 2 * DS41_N_EXPERT_USED;
/* Trace mode records router predictions up to kTraceLeads layers ahead for
 * batches of up to kTraceRows rows (decode, verification, short turns and
 * the prompt's decoder replay), and for the replayed rows of a prompt's last
 * batch from its last encoder layer: every decoder layer ahead. */
constexpr uint32_t kTraceRows = DS41_DECODER_REPLAY_ROWS,
                   kTraceLeads = DS41_N_LAYER - DS41_FIRST_DECODER_LAYER;
/* Further one-layer-ahead predictions of decode batches, traced as leads
 * kTraceInputLead + i: the next router on this layer's collapsed state with
 * the next layer's FFN norm (0), and also with the next layer's pre-mix of the
 * state (1). */
constexpr uint32_t kTraceInputs = 2, kTraceInputLead = 101,
                   kTraceSlots = kTraceLeads + kTraceInputs;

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

uint16_t read_u16(const uint8_t* p) {
  return (uint16_t)(p[0] | p[1] << 8);
}

void scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

/* Host dequantization of one row; enough for the embedding and Engram rows. */
bool dequant_row(uint32_t type, const uint8_t* src, float* out, uint32_t n) {
  switch (type) {
    case DS41_TENSOR_F32:
      memcpy(out, src, n * sizeof(float));
      return true;
    case DS41_TENSOR_Q8_0:
      for (uint32_t b = 0; b < n / 32; b++, src += 34) {
        const float d = half_to_float(read_u16(src));
        for (int i = 0; i < 32; i++)
          out[b * 32 + i] = d * (float)(int8_t)src[2 + i];
      }
      return true;
    case DS41_TENSOR_IQ4_NL: {
      static const int8_t kValues[16] = {-127, -104, -83, -65, -49, -35,
                                         -22,  -10,  1,   13,  25,  38,
                                         53,   69,   89,  113};
      for (uint32_t b = 0; b < n / 32; b++, src += 18) {
        const float d = half_to_float(read_u16(src));
        for (int i = 0; i < 16; i++) {
          out[b * 32 + i] = d * kValues[src[2 + i] & 0xf];
          out[b * 32 + 16 + i] = d * kValues[src[2 + i] >> 4];
        }
      }
      return true;
    }
    case DS41_TENSOR_MXFP8: {
      /* OCP MX: 2^(e - 127) times E4M3FN (no infinities, S.1111.111 is NaN). */
      static const std::array<float, 256> kValues = [] {
        std::array<float, 256> v{};
        for (int c = 0; c < 256; c++) {
          const int e = (c >> 3) & 15, m = c & 7;
          const float x =
              e == 0 ? ldexpf((float)m, -9) : ldexpf((float)(8 + m), e - 10);
          v[c] = (e == 15 && m == 7) ? NAN : (c & 0x80 ? -x : x);
        }
        return v;
      }();
      /* An E4M3 value has at most four significant bits, so its product with
       * the block's power of two is exact in double and the one rounding to
       * float gives ldexpf's result, at a tenth of ldexpf's cost per value. */
      for (uint32_t b = 0; b < n / 32; b++, src += 33) {
        const double scale = std::ldexp(1.0, (int)src[0] - 127);
        for (int i = 0; i < 32; i++)
          out[b * 32 + i] = (float)(kValues[src[1 + i]] * scale);
      }
      return true;
    }
    case DS41_TENSOR_Q5_K:
      for (uint32_t b = 0; b < n / 256; b++, src += 176) {
        const float d = half_to_float(read_u16(src));
        const float dmin = half_to_float(read_u16(src + 2));
        const uint8_t* scales = src + 4;
        const uint8_t* qh = src + 16;
        const uint8_t* ql = src + 48;
        float* y = out + b * 256;
        uint8_t u1 = 1;
        uint8_t u2 = 2;
        for (int j = 0, is = 0; j < 256; j += 64, is += 2) {
          uint8_t sc;
          uint8_t m;
          scale_min_k4(is, scales, &sc, &m);
          const float d1 = d * sc;
          const float m1 = dmin * m;
          scale_min_k4(is + 1, scales, &sc, &m);
          const float d2 = d * sc;
          const float m2 = dmin * m;
          for (int l = 0; l < 32; l++)
            *y++ = d1 * ((ql[l] & 0xf) + (qh[l] & u1 ? 16 : 0)) - m1;
          for (int l = 0; l < 32; l++)
            *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
          ql += 32;
          u1 <<= 2;
          u2 <<= 2;
        }
      }
      return true;
    case DS41_TENSOR_Q6_K:
      for (uint32_t b = 0; b < n / 256; b++, src += 210) {
        const float d = half_to_float(read_u16(src + 208));
        const uint8_t* ql = src;
        const uint8_t* qh = src + 128;
        const int8_t* sc = (const int8_t*)(src + 192);
        float* y = out + b * 256;
        for (int half = 0; half < 2;
             half++, ql += 64, qh += 32, sc += 8, y += 128) {
          for (int l = 0; l < 32; l++) {
            const int is = l / 16;
            const int q1 = (int)((ql[l] & 0xf) | ((qh[l] & 3) << 4)) - 32;
            const int q2 =
                (int)((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 =
                (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l] = d * sc[is] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
          }
        }
      }
      return true;
    default:
      return false;
  }
}

/* Official precompute_freqs_cis inverse frequencies, YaRN when original_ctx >
 * 0. */
std::vector<float> rope_inv_freq(float base, uint64_t original_ctx) {
  const uint32_t dim = kRot;
  std::vector<float> freqs(dim / 2);
  for (uint32_t i = 0; i < dim / 2; i++)
    freqs[i] = 1.0f / powf(base, (float)(2 * i) / (float)dim);
  if (original_ctx > 0) {
    constexpr double kPi = 3.14159265358979323846;
    auto corrected = [&](double rotations) {
      return dim * std::log((double)original_ctx / (rotations * 2 * kPi)) /
             (2 * std::log((double)base));
    };
    const double low =
        std::max(std::floor(corrected(DS41_ROPE_YARN_BETA_FAST)), 0.0);
    const double high = std::min(std::ceil(corrected(DS41_ROPE_YARN_BETA_SLOW)),
                                 (double)dim - 1);
    for (uint32_t i = 0; i < dim / 2; i++) {
      const float ramp = std::clamp(
          ((float)i - (float)low) / (float)std::max(high - low, 1e-3), 0.0f,
          1.0f);
      const float smooth = 1.0f - ramp;
      freqs[i] = freqs[i] / DS41_ROPE_SCALE_FACTOR * (1.0f - smooth) +
                 freqs[i] * smooth;
    }
  }
  return freqs;
}

struct LayerState {
  float* window =
      nullptr;  // [DS41_N_SWA, head_dim] ring, slot pos % DS41_N_SWA
  /* KV sources: [context / ratio] compressed KV and index-K rows as FP4
   * (ds41_fp4_rows). */
  uint8_t *comp = nullptr, *comp_scale = nullptr;
  uint8_t *index_k = nullptr, *index_scale = nullptr;
  float* pool_kv = nullptr;  // [ratio, head_dim] compressor frontier
  float* pool_score = nullptr;
};

/* Batch capacity: up to the engine's prefill batch (4096 tokens by default,
 * where the routed expert tiles average 64 rows per expert, and 8192 with
 * every expert resident), fewer when the
 * activations (about 0.6 MiB per token) would leave less than kDeviceReserve
 * of device memory free. On gfx1151 the
 * reported free memory runs about 1 GiB below MemAvailable, so this keeps
 * about 2 GiB of RAM for kernel scratch and the rest of the system. */
constexpr uint32_t kMaxBatch = DS41_MAX_PREFILL_BATCH;
constexpr uint64_t kDeviceReserve = 1ull << 30;

/* Indexer score rows (context + 1 floats per token) run in groups of up to
 * this many tokens, bounding the score buffer to 256 MiB at any context. */
uint32_t score_rows(uint64_t score_stride) {
  const uint64_t rows = (256ull << 20) / (score_stride * sizeof(float));
  return (uint32_t)std::clamp<uint64_t>(rows / 16 * 16, 16, kMaxBatch);
}

constexpr uint32_t kLogitRows = 64;  // output projection rows per pass

/* Batch scratch, `capacity` rows per activation. No scratch value outlives
 * an evaluation and the engine serializes evaluations, so every decoder of
 * one engine and context shares one set. */
struct Activations {
  uint32_t capacity = 0;
  uint32_t score_rows = 0;  // tokens per indexer score group
  float *h = nullptr, *h2 = nullptr, *xn = nullptr;
  float *mixes = nullptr, *pre[2] = {}, *post = nullptr, *comb = nullptr,
        *ffn_post = nullptr, *ffn_comb = nullptr;
  float *qa = nullptr, *qr = nullptr, *q = nullptr, *kv = nullptr,
        *kvn = nullptr;
  float *ckv = nullptr, *cscore = nullptr, *craw = nullptr, *latent = nullptr;
  float *ik = nullptr, *ikn = nullptr, *iq = nullptr, *iw = nullptr;
  float *scores = nullptr, *block_scores = nullptr;  // score_rows rows each
  uint32_t* candidates =
      nullptr;  // [capacity, mask_words] candidate-block bits
  uint32_t *topk = nullptr, *block_select = nullptr;
  float* attn_partial = nullptr;
  /* A TP2 rank's block of each split output before its gather (tp_own). */
  float* tp_own = nullptr;
  float *o = nullptr, *o_group = nullptr, *oa_group = nullptr, *oa = nullptr,
        *attn_out = nullptr;
  float* rope =
      nullptr;  // [cap, kRot / 2] (cos, sin) for the batched attention
  float *router = nullptr, *route_w = nullptr;
  int32_t* route_ids = nullptr;
  int32_t* routed_plan =
      nullptr;  // ds41_v41_routed_plan rows, bounds and tiles
  int32_t* expert_plan =
      nullptr;  // ds41_v41_expert_plan groups of a small batch
  /* The streamed store's split gate+up passes: the resident-expert plan that
   * overlaps the projection reads, and the read-expert plan after them. */
  int32_t* expert_plan_split[2] = {nullptr, nullptr};
  float *g6 = nullptr, *u6 = nullptr, *mid6 = nullptr, *down6 = nullptr;
  float *sg = nullptr, *su = nullptr, *sm = nullptr, *sd = nullptr;
  float *engram_in = nullptr, *engram_kv = nullptr, *logits = nullptr;
  /* Pinned staging for the Engram rows of a batch (capacity rows), per
   * Engram layer, so the upload does not wait for the queue to drain and no
   * evaluation allocates host rows. Each evaluation ends with a device
   * synchronize, so the next one finds the buffers idle. */
  float* engram_pinned[DS41_N_ENGRAM_LAYER] = {};
  /* Pinned staging for a batch's embeddings (capacity rows) followed by its
   * layer-0 one-hot pre-mix (capacity * kHc), uploaded the same way. */
  float* embd_pinned = nullptr;
};

/* The Engram rows of the prompt batch after the current one, read once the
 * current batch's own rows are in (ds41_decoder_set_lookahead). Valid for
 * the batch whose position, tokens and n-gram history match. */
struct EngramAhead {
  uint64_t tickets[DS41_N_ENGRAM_LAYER] = {};
  const ds41_decoder* owner = nullptr;
  uint32_t pos = 0;
  size_t history = 0;
  int64_t tail[DS41_ENGRAM_MAX_NGRAM - 1] = {};
  std::vector<int> tokens;
  std::vector<int64_t> rows;  // [slot][token][column]
  int set = 0;                // the buffer set holding the rows
};

/* Pinned host rows of a batch's Engram layer: rows below split in lo, the
 * rest in hi (a wide batch's extra rows, allocated while it runs). A TP2 rank
 * packs the columns it reads. */
struct HostRows {
  float* lo = nullptr;
  float* hi = nullptr;
  uint64_t split = UINT64_MAX;
  float* row(uint64_t t, uint64_t width) const {
    return t < split ? lo + t * width : hi + (t - split) * width;
  }
};

/* The columns of each token's Engram rows this GPU's host reads in a pass of n
 * tokens: all of them, or a TP2 rank's share. */
struct EngramColumns {
  uint32_t first = 0;
  uint32_t count = DS41_ENGRAM_COLS;
  uint64_t width() const { return (uint64_t)count * DS41_ENGRAM_HEAD_DIM; }
};
uint32_t rank0_engram_columns(const ds41_tp* tp, uint32_t n) {
  return n <= kDecodeRows ? tp->engram_decode_columns : tp->engram_columns;
}
EngramColumns engram_columns(const ds41_engine* engine, uint32_t n) {
  const ds41_tp* tp = engine->tp;
  if (!tp)
    return {};
  const uint32_t rank0 = rank0_engram_columns(tp, n);
  return tp->rank == 0 ? EngramColumns{0, rank0}
                       : EngramColumns{rank0, DS41_ENGRAM_COLS - rank0};
}

/* Persistent worker pool for parallel Engram row reads + dequant jobs. Jobs run
 * strictly in FIFO submission order (layer 1 before layer 14, current batch
 * before lookahead), eliminating per-step thread spawns and std::async. */
class EngramPool {
public:
  static constexpr uint32_t kMaxWorkers = 32;
  static constexpr uint32_t kRing = 16;

  ~EngramPool() { Shutdown(); }

  uint64_t Submit(const ds41_engine* engine, const int64_t* rows, uint32_t n,
                  HostRows out) {
    const EngramColumns columns = engram_columns(engine, n);
    const uint64_t count = (uint64_t)n * columns.count;
    if (!engine->expert_store)
      keeper_.Touch(engine->engram->file.shard_fd[0]);
    std::unique_lock<std::mutex> lock(mu_);
    EnsureWorkersLocked();
    done_cv_.wait(lock, [&] { return tail_ - completed_ < kRing; });
    const uint64_t ticket = ++tail_;
    Job& j = ring_[(ticket - 1) % kRing];
    j.engine = engine;
    j.rows = rows;
    j.columns = columns;
    j.out = out;
    j.count = count;
    j.chunk = Chunk(count);
    j.in_flight = 0;
    j.next.store(0, std::memory_order_relaxed);
    j.ok.store(true, std::memory_order_relaxed);
    if (head_ + 1 == ticket) {
      if (count == 0) {
        ok_ring_[head_ % kRing] = true;
        ++head_;
        completed_ = head_;
        done_cv_.notify_all();
      } else {
        WakeForLocked(count);
      }
    }
    return ticket;
  }

  bool Wait(uint64_t ticket) {
    if (ticket == 0)
      return true;
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [&] { return completed_ >= ticket; });
    return ok_ring_[(ticket - 1) % kRing];
  }

  void Shutdown() {
    keeper_.Stop();
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    work_cv_.notify_all();
    for (std::thread& t : workers_)
      if (t.joinable())
        t.join();
    workers_.clear();
  }

private:
  struct Job {
    const ds41_engine* engine = nullptr;
    const int64_t* rows = nullptr;  // [token][DS41_ENGRAM_COLS]
    EngramColumns columns;
    HostRows out;
    uint64_t count = 0;
    uint64_t chunk = kEngramRowsPerThread;
    uint32_t in_flight = 0;
    std::atomic<uint64_t> next{0};
    std::atomic<bool> ok{true};
  };

  void EnsureWorkersLocked() {
    if (!workers_.empty())
      return;
    workers_.reserve(kMaxWorkers);
    for (uint32_t w = 0; w < kMaxWorkers; ++w)
      workers_.emplace_back([this] { WorkerLoop(); });
  }

  /* Rows a worker claims at a time. A decode step's 24 rows each take their
   * own worker: a row the page cache lacks is one drive read, and four of
   * them in a row on one worker outlasted the layer they hide behind. */
  static uint64_t Chunk(uint64_t count) {
    return std::clamp<uint64_t>(count / kMaxWorkers, 1, kEngramRowsPerThread);
  }

  void WakeForLocked(uint64_t count) {
    const uint64_t chunk = Chunk(count);
    const uint32_t want =
        (uint32_t)std::min<uint64_t>(kMaxWorkers, (count + chunk - 1) / chunk);
    if (want >= kMaxWorkers) {
      work_cv_.notify_all();
    } else {
      for (uint32_t i = 0; i < want; ++i)
        work_cv_.notify_one();
    }
  }

  void DrainEmptyLocked() {
    bool drained = false;
    while (head_ < tail_ && ring_[head_ % kRing].count == 0) {
      ok_ring_[head_ % kRing] = true;
      ++head_;
      completed_ = head_;
      drained = true;
    }
    if (drained)
      done_cv_.notify_all();
  }

  void WorkerLoop() {
    std::vector<uint8_t> raw;
    std::unique_lock<std::mutex> lock(mu_);
    for (;;) {
      DrainEmptyLocked();
      if (stop_)
        return;
      if (head_ >= tail_ ||
          ring_[head_ % kRing].next.load(std::memory_order_relaxed) >=
              ring_[head_ % kRing].count) {
        work_cv_.wait(lock);
        continue;
      }
      Job* job = &ring_[head_ % kRing];
      ++job->in_flight;
      const ds41_engram_tables* e = job->engine->engram;
      const ds41_tensor* table = e->table;
      const uint64_t base = table->abs_offset - e->file.shard_offset[0];
      const gufo::platform::PlatformFile fd = e->file.shard_fd[0];
      const uint64_t row_bytes = e->row_bytes;
      EngramRowCache* const cache = e->rows;
      const uint32_t type = table->type;
      const int64_t* rows = job->rows;
      const EngramColumns columns = job->columns;
      const HostRows out = job->out;
      const uint64_t count = job->count;
      const uint64_t chunk = job->chunk;
      lock.unlock();

      if (raw.size() < row_bytes)
        raw.resize(row_bytes);
      for (;;) {
        const uint64_t i0 =
            job->next.fetch_add(chunk, std::memory_order_relaxed);
        if (i0 >= count)
          break;
        const uint64_t end = std::min(i0 + chunk, count);
        for (uint64_t i = i0; i < end; ++i) {
          if (!job->ok.load(std::memory_order_relaxed))
            break;
          const uint64_t t = i / columns.count, column = i % columns.count;
          float* dst =
              out.row(t, columns.width()) + column * DS41_ENGRAM_HEAD_DIM;
          const int64_t row =
              rows[t * DS41_ENGRAM_COLS + columns.first + column];
          if (row < 0) {
            std::fill_n(dst, DS41_ENGRAM_HEAD_DIM, 0.0f);
            continue;
          }
          const uint64_t at = base + (uint64_t)row * row_bytes;
          bool ok = cache && cache->Get(row, raw.data());
          if (!ok) {
            ok = gufo::platform::ReadFileAt(fd, raw.data(), row_bytes, at) ==
                 row_bytes;
            if (ok && cache)
              cache->Put(row, raw.data());
          }
          if (!ok || !dequant_row(type, raw.data(), dst, DS41_ENGRAM_HEAD_DIM))
            job->ok.store(false, std::memory_order_relaxed);
        }
      }

      lock.lock();
      --job->in_flight;
      if (job->in_flight == 0 &&
          job->next.load(std::memory_order_relaxed) >= count) {
        const bool ok = job->ok.load(std::memory_order_relaxed);
        if (!ok)
          fprintf(stderr, "ds41: Engram row read failed\n");
        ok_ring_[head_ % kRing] = ok;
        ++head_;
        completed_ = head_;
        DrainEmptyLocked();
        done_cv_.notify_all();
        if (head_ < tail_)
          WakeForLocked(ring_[head_ % kRing].count);
      }
    }
  }

  DriveKeeper keeper_;
  std::mutex mu_;
  std::condition_variable work_cv_;
  std::condition_variable done_cv_;
  std::vector<std::thread> workers_;
  Job ring_[kRing];
  bool ok_ring_[kRing] = {};
  uint64_t head_ = 0;
  uint64_t tail_ = 0;
  uint64_t completed_ = 0;
  bool stop_ = false;
};

/* Device pages mapped at chosen addresses; ranges whose buffers are never
 * live together share pages. ROCm's hipMemMap takes no offset into a
 * physical allocation, so the pool is one allocation per segment between
 * the ranges' boundaries. */
constexpr uint64_t kAliasPage = 2ull << 20;

class AliasPool {
public:
  AliasPool() = default;
  AliasPool(const AliasPool&) = delete;
  AliasPool& operator=(const AliasPool&) = delete;
  ~AliasPool() { Unmap(); }
  /* Maps [va, va + bytes) onto the pool's [offset, offset + bytes). */
  void Add(char* va, uint64_t offset, uint64_t bytes) {
    ranges_.push_back({va, offset, bytes});
  }
  /* The bytes of each range Map(fraction) backs: its first `fraction` of
   * whole pages, plus one, as rows round up into the pages past them. */
  static uint64_t Prefix(uint64_t bytes, double fraction) {
    if (fraction >= 1.0)
      return bytes;
    const uint64_t pages =
        (uint64_t)std::ceil((double)bytes * fraction / (double)kAliasPage) + 1;
    return std::min(bytes, pages * kAliasPage);
  }
  /* Pool bytes Map(fraction) backs. */
  uint64_t bytes(double fraction = 1.0) const {
    uint64_t total = 0;
    for (const Segment& s : Segments(fraction))
      total += s.end - s.begin;
    return total;
  }
  /* Backs the first `fraction` of every range (Prefix). */
  bool Map(double fraction = 1.0) {
    if (!handles_.empty())
      return true;
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess)
      return false;
    hipMemAllocationProp prop = {};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = device;
    hipMemAccessDesc access = {};
    access.location = prop.location;
    access.flags = hipMemAccessFlagsProtReadWrite;
    const std::vector<Segment> segments = Segments(fraction);
    bool ok = true;
    for (size_t i = 0; i < segments.size() && ok; i++) {
      hipMemGenericAllocationHandle_t handle{};
      ok = hipMemCreate(&handle, segments[i].end - segments[i].begin, &prop,
                        0) == hipSuccess;
      if (ok)
        handles_.push_back(handle);
    }
    for (const Range& r : ranges_) {
      const uint64_t end = r.offset + Prefix(r.bytes, fraction);
      size_t i = std::lower_bound(segments.begin(), segments.end(), r.offset,
                                  [](const Segment& s, uint64_t at) {
                                    return s.begin < at;
                                  }) -
                 segments.begin();
      for (; ok && i < segments.size() && segments[i].begin < end; i++) {
        char* at = r.va + (segments[i].begin - r.offset);
        const uint64_t len = segments[i].end - segments[i].begin;
        ok = hipMemMap(at, len, 0, handles_[i], 0) == hipSuccess;
        if (ok)
          maps_.emplace_back(at, len);
        ok = ok && hipMemSetAccess(at, len, &access, 1) == hipSuccess;
      }
    }
    if (!ok) {
      (void)hipGetLastError();
      Unmap();
    }
    return ok;
  }
  void Unmap() {
    for (const auto& [at, len] : maps_)
      (void)hipMemUnmap(at, len);
    for (hipMemGenericAllocationHandle_t handle : handles_)
      (void)hipMemRelease(handle);
    maps_.clear();
    handles_.clear();
  }

private:
  struct Range {
    char* va;
    uint64_t offset, bytes;
  };
  struct Segment {
    uint64_t begin, end;
  };
  /* The pool pieces between the backed ranges' boundaries that some backed
   * range covers, ascending. */
  std::vector<Segment> Segments(double fraction) const {
    std::vector<uint64_t> cuts;
    for (const Range& r : ranges_)
      cuts.insert(cuts.end(), {r.offset, r.offset + Prefix(r.bytes, fraction)});
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    std::vector<Segment> segments;
    for (size_t i = 0; i + 1 < cuts.size(); i++)
      for (const Range& r : ranges_)
        if (r.offset <= cuts[i] &&
            cuts[i + 1] <= r.offset + Prefix(r.bytes, fraction)) {
          segments.push_back({cuts[i], cuts[i + 1]});
          break;
        }
    return segments;
  }
  std::vector<Range> ranges_;
  std::vector<hipMemGenericAllocationHandle_t> handles_;
  std::vector<std::pair<char*, uint64_t>> maps_;
};

struct SharedActivations {
  ds41_engine* engine = nullptr;
  uint32_t context = 0;
  Activations views;
  std::vector<void*> device;
  uint64_t logits_gen = 0;  // evaluations whose logits views.logits held
  /* Rows of the last evaluation that only selected its tokens (head_select):
   * views.logits holds bounds until whole_logits computes them from
   * views.xn. */
  uint32_t selected_rows = 0;
  /* A second set of Engram row buffers: a batch reads its rows from one set
   * while the next batch's rows land in the other. */
  float* engram_ahead[DS41_N_ENGRAM_LAYER] = {};
  EngramAhead ahead;
  EngramPool engram_pool;
  /* views is narrow, or wide while a long prompt runs (ds41_decoder_map_wide):
   * the same device buffers, wide's extra rows mapped. gen counts the
   * switches, so decoders refresh their copy of views. */
  Activations narrow, wide;
  uint64_t gen = 0;
  /* The address range of the buffers with wide rows (null without), the
   * pages of their first narrow rows and those of the rest. */
  char* wide_va = nullptr;
  uint64_t wide_va_bytes = 0;
  AliasPool narrow_pages, tail_pages;
  std::vector<std::pair<char*, uint64_t>>
      wide_rows;  // the ranges tail_pages backs, cleared after each map
  /* Pinned host rows past narrow.capacity for each Engram buffer set and
   * slot, allocated while mapped. */
  float* engram_wide[2][DS41_N_ENGRAM_LAYER] = {};
  bool wide_mapped = false;
  /* The pinned rows of narrow and the lookahead. Those of wide live for one
   * prompt, and pages pinned for good take longer to get. */
  gufo::hip::HostAllocations host;
  ~SharedActivations() {
    engram_pool.Wait(ahead.tickets[DS41_N_ENGRAM_LAYER - 1]);
    engram_pool.Shutdown();
    for (auto& set : engram_wide)
      for (float* p : set)
        if (p)
          (void)hipHostFree(p);
    if (wide.embd_pinned)
      (void)hipHostFree(wide.embd_pinned);
    for (void* p : device)
      (void)hipFree(p);
    tail_pages.Unmap();
    narrow_pages.Unmap();
    if (wide_va)
      (void)hipMemAddressFree(wide_va, wide_va_bytes);
  }
};

/* Waits for a pending Engram lookahead read and drops it. */
void join_engram_ahead(SharedActivations& sh) {
  (void)sh.engram_pool.Wait(sh.ahead.tickets[DS41_N_ENGRAM_LAYER - 1]);
  for (uint64_t& t : sh.ahead.tickets)
    t = 0;
  sh.ahead.owner = nullptr;
}

/* The rows a wide map backs for a prompt of `rows` tokens (0: all). */
uint32_t wide_map_rows(const SharedActivations& sh, uint64_t rows) {
  const uint64_t cap = sh.wide.capacity;
  if (!rows || rows >= cap)
    return (uint32_t)cap;
  return (uint32_t)std::max<uint64_t>(sh.narrow.capacity + 16,
                                      (rows + 15) / 16 * 16);
}

/* The share of each wide buffer's extra rows a map of `rows` backs. */
double wide_fraction(const SharedActivations& sh, uint32_t rows) {
  return (double)(rows - sh.narrow.capacity) /
         (double)(sh.wide.capacity - sh.narrow.capacity);
}

/* Bytes a wide pass of `rows` (0: all) maps beyond the narrow scratch:
 * device rows and pinned host rows. */
uint64_t wide_extra_bytes(const SharedActivations& sh, uint64_t rows = 0) {
  if (!sh.wide_va)
    return 0;
  const uint32_t mapped = wide_map_rows(sh, rows);
  const uint64_t extra = mapped - sh.narrow.capacity;
  return sh.tail_pages.bytes(wide_fraction(sh, mapped)) +
         2 * DS41_N_ENGRAM_LAYER * extra * kEngramIn * sizeof(float) +
         (uint64_t)mapped * (kDim + kHc) * sizeof(float);
}

/* An Engram buffer set's host rows for slot (set 1 is the lookahead's). */
HostRows engram_host_rows(const SharedActivations& sh, int set, uint32_t slot) {
  return {set ? sh.engram_ahead[slot] : sh.narrow.engram_pinned[slot],
          sh.engram_wide[set][slot], sh.narrow.capacity};
}

std::mutex g_shared_mutex;
std::vector<std::weak_ptr<SharedActivations>> g_shared;

}  // namespace

struct ds41_decoder : Activations {
  ds41_engine* engine = nullptr;
  uint32_t context = 0;
  uint32_t pos = 0;
  uint64_t views_gen =
      0;  // the SharedActivations::gen of this copy of its views
  uint64_t score_stride = 0;
  uint64_t block_stride = 0;
  uint64_t mask_words = 0;
  std::vector<void*> allocations;  // decoder state
  std::shared_ptr<SharedActivations> shared;
  LayerState layer[DS41_N_LAYER];
  float* freq_plain = nullptr;
  float* freq_compress = nullptr;
  /* The FP16 rows of xn while a state pass has left them (block()), or null.
   */
  const uint16_t* xn_half = nullptr;

  int comp_layer = -1;
  /* Positions whose encoder window rings prompt evaluations keep aside
   * (ds41_decoder_set_captures): capture_rings holds
   * [capture][encoder layer][DS41_N_SWA, head_dim], and capture_held marks
   * the ones an evaluation has covered since they were set. */
  uint32_t capture_pos[DS41_DECODER_MAX_CAPTURES] = {};
  bool capture_held[DS41_DECODER_MAX_CAPTURES] = {};
  uint32_t capture_n = 0;
  float* capture_rings = nullptr;
  /* During a bounded-replay prompt evaluation, the decoder layers' first
   * visible window position; 0 otherwise. */
  uint32_t window_floor = 0;
  /* A speculative batch of spec_n rows from spec_pos0 holds every layer's
   * window rows and the KV source layers' compressor inputs (kv, score)
   * here until ds41_decoder_commit; spec_n is 0 otherwise. spec_eval marks
   * the evaluation of that batch. */
  uint32_t spec_pos0 = 0, spec_n = 0;
  bool spec_eval = false;
  float* spec_window =
      nullptr;  // [layer][DS41_DECODER_MAX_SPECULATIVE][head_dim]
  float* spec_pool =
      nullptr;  // [layer][kv, score][DS41_DECODER_MAX_SPECULATIVE][head_dim]
  /* DSpark target features: [DS41_DSPARK_FEATURE_ROWS][3 * dim] hc-means of
   * the target layers' inputs for positions feature_pos0 .. + feature_rows. */
  float* features = nullptr;
  uint32_t feature_pos0 = 0, feature_rows = 0;
  /* Rows of the last evaluation's logits still resident in the shared
   * logits (all of them up to one output pass, until another decoder of the
   * engine evaluates), and ds41_decoder_sample's scratch. */
  uint32_t resident_logits = 0;
  uint32_t logits_row0 = 0;  // their first row there
  uint64_t logits_gen = 0;   // the evaluation that left them
  void* sample_scratch = nullptr;
  /* The grammar mask of a constrained draw on the device, and the words it
   * holds (uploaded again only when they change). */
  uint32_t* sample_mask = nullptr;
  std::vector<uint32_t> sample_mask_words;
  /* Rows' device argmax for the speculative evaluations (row_argmax), and
   * where eval_rows leaves them on the host (null: not wanted). */
  int32_t* row_argmax = nullptr;
  float* draw_row = nullptr;  // a host row's upload (ds41_decoder_draw)
  int32_t* argmax_out = nullptr;
  /* What argmax_out receives when set: each row's selection, and no logits. */
  const ds41_v41_draws* draws = nullptr;
  /* Streamed-expert prefetch (expert_store.h): the next layer's router is
   * evaluated one layer early on this layer's FFN input, and the store's
   * thread submits a background read when each prediction's ids land. The
   * per-layer pinned rows and events keep concurrent predictions valid. */
  int32_t* pred_ids = nullptr;       // device [capacity][DS41_N_EXPERT_USED]
  float* pred_w = nullptr;           // device [capacity][DS41_N_EXPERT_USED]
  int32_t* ranked_routes = nullptr;  // device [kRankedRows][kRankedWidth]
  /* A decode batch's ranked rows go to host memory instead, where the store
   * reads them as soon as the router has written them: the rows, and the
   * device's count of them (alone in its cache line). `landing.whole` counts
   * the rows launched. */
  int32_t* landed_routes = nullptr;  // host [kRankedRows][kRankedWidth]
  gufo::expert_stream::LandingRoutes landing;
  gufo::hip::HostAllocations host;  // the pinned buffers below
  int32_t* pred_pinned =
      nullptr;  // pinned [DS41_N_LAYER][capacity][DS41_N_EXPERT_USED]
  hipEvent_t pred_events[DS41_N_LAYER] = {};
  bool pred_ok = true;
  /* The last rows whose last-layer FFN this evaluation uses (its logit
   * rows); the routes of the rows before them are dropped there. */
  uint32_t last_ffn_rows = UINT32_MAX;
  /* Layers this eval runs: a prompt batch whose rows all stop at the replay
   * boundary ends at the first decoder layer, and predicts nothing past it. */
  uint32_t pass_end = DS41_N_LAYER;
  /* Expert trace (ds41_expert_store_tracing): top-kTraceK router predictions
   * for the next kTraceLeads layers of every batch of up to kTraceRows
   * rows, copied asynchronously and written once the target layer's prepare
   * returns (its routes copy orders them). */
  bool tracing = false;
  uint32_t trace_tail =
      0;  // rows of this eval the decoder replay keeps (trace mode)
  int32_t* trace_ids = nullptr;  // device [kTraceSlots][kTraceRows][kTraceK]
  float* trace_w = nullptr;      // device, as trace_ids
  int32_t* trace_pinned =
      nullptr;  // pinned [DS41_N_LAYER][kTraceSlots][kTraceRows][kTraceK]
  uint32_t trace_rows[DS41_N_LAYER][kTraceSlots] = {};
  /* The state's pre-mix this layer's FFN input was collapsed with (block). */
  const float* ffn_pre = nullptr;
  /* next_ffn_input's rows and mixes, for DS41_DECODER_MAX_JOINT rows. */
  float *next_x = nullptr, *next_mix = nullptr, *next_router = nullptr;
  /* Signals once predict_decode has read the state (h2); null for none. */
  hipEvent_t state_read = nullptr;
  /* Recorded after the router so the store reads the routes while the
   * shared expert runs; without it the store's copy waits for the stream. */
  hipEvent_t routes_ready = nullptr;
  /* A streamed decode batch's router runs here, beside the shared expert:
   * both read only the FFN input, recorded ready in router_start. The next
   * layer's prediction (predict_decode) follows it. */
  hipStream_t router_stream = nullptr;
  hipEvent_t router_start = nullptr;
  /* The pass before was one token's and read this one's first layer ahead. */
  bool passes_read_on = false;
  /* What runs after a pass and before the next one, if anything
   * (ds41_decoder_follow). */
  ds41_v41_read_on_list follower{};
  /* Orders a resident decode layer's router, route plan and routed gate/up,
   * which run beside the shared expert. */
  ds41_v41_ticket route_ticket{};
  /* On a TP2 rank: the attention's or the FFN's output comes from an exchange
   * the ticket counts, the last launch so far, and an ordinary launch follows
   * the half's mix. */
  bool out_chained = false;
  /* On a TP2 rank the FFN's and the next attention's input come from unordered
   * expands: the ticket right after each, for the launches that read it. */
  ds41_v41_ticket ffn_ready{};
  ds41_v41_ticket attn_ready{};
  /* The mix hc_mix left for start_mix; n = 0 for none. */
  struct Mix {
    const float *fn = nullptr, *h = nullptr, *scale = nullptr, *base = nullptr;
    float *pre = nullptr, *post = nullptr, *comb = nullptr;
    uint32_t n = 0;
    bool divided = false;  // start_mix_rows has run
  } mix;
  /* Batches of up to this many rows take the decode paths (FP32 GEMV,
   * grouped experts, per-row state mixes), where each row sees the
   * arithmetic of a single-token evaluation; up to
   * DS41_V41_GEMV_MAX_TOKENS for joint evaluations of independent rows. */
  uint32_t decode_rows = kDecodeRows;
  std::vector<int64_t> engram_history;
  /* Tokens of the prompt batch after the next evaluation
   * (ds41_decoder_set_lookahead). */
  std::vector<int> lookahead;
  /* Image spans (ds41_decoder_set_images) and, during an evaluation, its
   * runs of image positions as [first, end) pairs. */
  std::vector<ds41_image_span> images;
  std::vector<std::pair<uint32_t, uint32_t>> image_runs;
  std::vector<float> host_h;
  std::vector<int32_t> host_ids;
  /* A TP2 prefill pass's sd gather, started by moe() in two halves of rows
   * (sd_split rows, then the rest) and finished by block() before each
   * half's state pass; 0 without one. */
  gufo::distributed::StartedGather sd_started[2];
  uint32_t sd_split = 0;
  /* Whether each rank of a TP2 pair keeps the mHC state of its own rows alone
   * (state_share), and the exchanges that bring it their sd, in two halves. */
  bool state_divided = false;
  gufo::distributed::StartedCross sd_crossed[2];
  /* The installed request LoRA (null: none) and the plan before it, whose
   * last launches may still run. lora_scratch holds the rank vectors of a
   * decode batch's rows, lora_status a word per checked logit row, and
   * lora_pool_backup the compressor frontiers saved across an adapted joint
   * evaluation so a nonfinite fallback leaves every decoder intact. */
  std::unique_ptr<gufo::hip::DeviceLoraPlan> lora, lora_retired;
  float* lora_scratch = nullptr;
  uint32_t* lora_status = nullptr;
  float* lora_pool_backup = nullptr;
  bool lora_nonfinite = false;
};

namespace {

/* Where a decoder that only adds up its memory has its buffers. Nobody
 * follows it. */
void* const kCountedBuffer = reinterpret_cast<void*>(kAliasPage);

/* With `counting` the request is added up and there is no memory. */
template<typename T>
T* alloc(std::vector<void*>& owned, uint64_t count,
         gufo::hip::BufferSink* counting = nullptr) {
  void* p = nullptr;
  if (counting != nullptr) {
    (void)counting->Loose(&p, count * sizeof(T), "decoder");
    return static_cast<T*>(kCountedBuffer);
  }
  if (hipMalloc(&p, count * sizeof(T)) != hipSuccess)
    return nullptr;
  (void)hipMemset(p, 0, count * sizeof(T));
  owned.push_back(p);
  return static_cast<T*>(p);
}

/* A zeroed pinned buffer of `host`, or its count. */
bool alloc_pinned(gufo::hip::HostAllocations& host, void** p, uint64_t bytes,
                  gufo::hip::BufferSink* counting) {
  if (counting != nullptr)
    return counting->Pinned(p, bytes, "decoder");
  return host.Allocate(p, bytes) == hipSuccess;
}

const ds41_model* model(const ds41_decoder* d) {
  return d->engine->model;
}

const void* dev(const ds41_decoder* d, const ds41_tensor* t) {
  return ds41_gpu_model_ptr(model(d), t->abs_offset, t->bytes);
}

/* Attention heads this GPU computes: half of them on a TP2 rank. */
uint32_t n_heads(const ds41_decoder* d) {
  return d->engine->tp ? ds41_tp_split::kHeads : DS41_N_HEAD;
}

/* Floats of q and o per row: this GPU's heads. */
uint64_t q_dim(const ds41_decoder* d) {
  return (uint64_t)n_heads(d) * DS41_N_HEAD_DIM;
}

/* Values between the starts of attention's FP16 output rows in o. The gap keeps
 * o_a's reads apart (ds41_v41_dense_f16); FP16 rows take half of o, so there is
 * room for it. */
uint32_t o_half_stride(const ds41_decoder* d) {
  return (uint32_t)q_dim(d) + DS41_V41_ROW_GAP;
}

/* The same for the FP16 rows of oa, which o_b reads. An adapter reads them
 * packed. */
uint32_t oa_half_stride(const ds41_decoder* d) {
  return DS41_N_OUT_GROUP * DS41_N_LORA_O + (d->lora ? 0 : DS41_V41_ROW_GAP);
}

/* The device rows of TP2 scratch for this rank's block of a split output
 * (make_activations sizes it); null on one GPU. */
void* tp_own(const ds41_decoder* d) {
  return d->tp_own;
}

/* Queues one exchange. `arrived`, when the next launch reads nothing newer
 * than the exchange's rows, becomes the ticket it may wait for on the device
 * instead of for the exchange's launch to retire, or null. */
bool tp_queue(ds41_decoder* d, const void* own,
              std::span<const gufo::distributed::GatherBlock> blocks,
              const ds41_v41_ticket** arrived = nullptr) {
  ds41_tp* tp = d->engine->tp;
  gufo::distributed::GatherStep step{
      .done = arrived && !d->lora ? d->route_ticket.done : nullptr};
  if (!gufo::distributed::QueueGather(*tp->communicator, own, blocks, nullptr,
                                      &tp->error, &step))
    return false;
  if (step.counted)
    d->route_ticket.count++;
  if (arrived)
    *arrived = step.counted ? &d->route_ticket : nullptr;
  return true;
}

/* Joins this rank's `own` block of a split output, rows x its columns of
 * `full` with rank 0 holding `rank0` (packed, element_bytes each), and the
 * peer's into the full rows of `out`, queued on the stream in chunks that fit
 * one exchange. Staging reads the wider rank's block size from `own`.
 * `arrived` as in tp_queue. */
bool tp_gather(ds41_decoder* d, const void* own, void* out, uint64_t rows,
               uint64_t full, uint64_t rank0, size_t element_bytes,
               const ds41_v41_ticket** arrived = nullptr) {
  ds41_tp* tp = d->engine->tp;
  const uint64_t cols0 = rank0, cols1 = full - rank0;
  const uint64_t own_cols = tp->rank == 0 ? cols0 : cols1;
  const uint64_t row_bytes = std::max(cols0, cols1) * element_bytes;
  const uint64_t per = std::max<uint64_t>(
      1, (tp->communicator->MaxPartialBytes() - 16) / row_bytes);
  for (uint64_t r = 0; r < rows; r += per) {
    const uint64_t m = std::min(per, rows - r);
    const gufo::distributed::GatherBlock block{
        .out = static_cast<char*>(out) + r * full * element_bytes,
        .rows = m,
        .cols0 = cols0,
        .cols1 = cols1,
        .element_bytes = element_bytes};
    if (!tp_queue(d,
                  static_cast<const char*>(own) + r * own_cols * element_bytes,
                  {&block, 1}, rows <= per ? arrived : nullptr))
      return false;
  }
  return true;
}

const uint8_t* host(const ds41_decoder* d, const ds41_tensor* t) {
  return ds41_model_bytes(model(d), t->abs_offset);
}

/* Asks the OS for the embedding rows of `tokens` that left the page cache
 * (the table stays in the mapped file): each row then arrives as one read,
 * all of them in flight together, where faulting the rows in costs a read
 * per page, one after the other, with the GPU idle (one token: 325 us on
 * average). */
void embd_will_need(const ds41_decoder* d, const ds41_tensor* embd,
                    const int* tokens, uint32_t n) {
  if (!gufo::platform::kAdviseReachesOs)
    return;
  const ds41_model* m = model(d);
  uint32_t shard = 0;
  while (shard + 1 < m->n_shards &&
         embd->abs_offset >= m->shard_offset[shard + 1])
    shard++;
  const uint64_t row_bytes = embd->bytes / DS41_N_VOCAB;
  const uint64_t base = embd->abs_offset - m->shard_offset[shard];
  for (uint32_t t = 0; t < n; t++)
    gufo::platform::Advise(m->shard_fd[shard],
                           gufo::platform::AdviseHint::kWillNeed,
                           base + (uint64_t)tokens[t] * row_bytes, row_bytes);
}

bool grouped_vec_type(uint32_t type) {
  switch (type) {
    case DS41_TENSOR_Q8_0:
    case DS41_TENSOR_Q5_K:
    case DS41_TENSOR_Q6_K:
    case DS41_TENSOR_IQ1_S:
    case DS41_TENSOR_IQ1_M:
    case DS41_TENSOR_IQ2_XXS:
    case DS41_TENSOR_IQ2_XS:
    case DS41_TENSOR_IQ2_S:
      return true;
    default:
      return false;
  }
}

/* Waves per row group of the single-token GEMV, from a slice sweep over the
 * V4.1 shapes: short rows split fewer ways, so more rows run per block.
 * Q8_0 q_b (k 1280) is faster with 4 at every verification width (1-16 rows:
 * 208-267 us against 215-275 us with 2); 8 wins one row but loses from 8. */
int gemv_slices(uint32_t type, uint32_t rows, uint32_t k) {
  if (type == DS41_TENSOR_Q8_0 || type == DS41_TENSOR_Q8_LEVELS) {
    if (k <= 2304)
      return 4;
    return 8;
  }
  if (type == DS41_TENSOR_Q6_K && k >= 5120)
    return 8;
  if (k <= 2304)
    return 2;
  if (k <= 5120 && rows <= 4096)
    return 4;
  return 8;
}

bool gemv_type(uint32_t type) {
  return type == DS41_TENSOR_Q5_K || type == DS41_TENSOR_Q6_K ||
         type == DS41_TENSOR_Q8_0 || type == DS41_TENSOR_Q8_LEVELS;
}

/* Whether n rows of a matrix take the GEMV. Prompt passes of 7-8 rows run on
 * the typed Q8_1 kernels, which have no packed Q8_0: those matrices stay on the
 * GEMV up to the rows where dense_f16 starts, at the same speed. */
bool gemv_rows(uint32_t type, uint32_t n, uint32_t decode_rows) {
  return gemv_type(type) &&
         (n <= decode_rows ||
          (type == DS41_TENSOR_Q8_LEVELS && n <= kDecodeRows));
}

/* Batches of Q5_K, Q6_K and Q8_0 rows run on the FP16 matrix cores
 * (ds41_v41_dense_f16). */
bool dense_f16(uint32_t type, uint32_t rows, uint32_t k, uint32_t n,
               bool half_block = false) {
  return n > kDecodeRows && gemv_type(type) &&
         rows % (half_block ? 128 : 256) == 0 && k % 256 == 0;
}

/* Whether out1 = W1 x and out2 = W2 x fit one ds41_v41_dense_f16_pair launch.
 */
bool dense_f16_pair(const ds41_tensor* w1, const ds41_tensor* w2, uint32_t n,
                    bool half_block = false) {
  const uint32_t k = (uint32_t)w1->dim[0];
  return w1->type == w2->type && w2->dim[0] == k &&
         dense_f16(w1->type, (uint32_t)(w1->elements / k), k, n, half_block) &&
         dense_f16(w2->type, (uint32_t)(w2->elements / k), k, n, half_block);
}

bool run_dense_f16_pair(const ds41_decoder* d, const ds41_tensor* w1,
                        void* out1, const ds41_tensor* w2, void* out2,
                        const void* x, uint32_t n, uint32_t io) {
  const uint32_t k = (uint32_t)w1->dim[0];
  const void* p1 = dev(d, w1);
  const void* p2 = dev(d, w2);
  return p1 && p2 &&
         ds41_v41_dense_f16_pair(
             (int)w1->type, p1, out1, (uint32_t)(w1->elements / k), p2, out2,
             (uint32_t)(w2->elements / k), x, n, k, io) == 0;
}

/* out[t] = W x[t] for n tokens and a [rows, k] weight at `p` of `type`. */
/* `slice_rows`, when set, is the whole tensor's rows for a TP2 rank's slice:
 * the GEMV splits its rows as it would the whole tensor's, so each row sums
 * in the same order. */
bool linear_raw(uint32_t type, const void* p, uint32_t rows, uint32_t k,
                const float* x, float* out, uint32_t n,
                uint32_t decode_rows = kDecodeRows, uint32_t slice_rows = 0,
                const ds41_v41_ticket* after = nullptr,
                ds41_v41_ticket* post = nullptr, uint32_t area = 0) {
  if (!p)
    return false;
  switch (type) {
    case DS41_TENSOR_BF16:
      /* Decode batches keep the per-row kernel: from 16 rows WMMA tiles take
       * over. */
      if (n > kDecodeRows && n <= decode_rows) {
        for (uint32_t t = 0; t < n; t += kDecodeRows)
          if (ds41_v41_matmul_bf16((const uint16_t*)p, x + (uint64_t)t * k,
                                   out + (uint64_t)t * rows, rows, k,
                                   std::min(kDecodeRows, n - t)))
            return false;
        return true;
      }
      /* Only a chain on the ticket (compress_beside) takes these unordered. */
      return ds41_v41_matmul_bf16((const uint16_t*)p, x, out, rows, k, n,
                                  post ? after : nullptr, post) == 0;
    case DS41_TENSOR_F32:
      return ds41_v41_matmul_f32((const float*)p, x, out, rows, k, n) == 0;
    case DS41_TENSOR_F16:
      return ds41_v41_matmul_f16((const uint16_t*)p, x, out, rows, k, n) == 0;
    default:
      /* Decode batches: FP32 activations, no Q8_1 pass, each weight read once.
       */
      if (gemv_rows(type, n, decode_rows))
        return ds41_v41_gemv(
                   (int)type, p, x, out, rows, k, 0,
                   gemv_slices(type, slice_rows ? slice_rows : rows, k), n, k,
                   rows, after, post, area) == 0;
      /* A TP2 rank's rows may end in a 128-row block. */
      if (dense_f16(type, rows, k, n, slice_rows > rows))
        return ds41_v41_dense_f16((int)type, p, x, out, rows, n, k, 1, 0) == 0;
      for (uint32_t t = 0; t < n; t += 8) {
        const uint32_t cols = std::min(8u, n - t);
        if (ds41_mmq_dense_vec_typed((int)type, p, x + (uint64_t)t * k,
                                     out + (uint64_t)t * rows, (int)rows,
                                     (int)cols, (int)k, 0))
          return false;
      }
      return true;
  }
}

/* `after`: x is ready at that ticket (a decode batch's matvec then waits for it
 * alone; other launches wait for every launch before them). `post`: such a
 * matvec counts its steps there. `area`: another for each of those beside each
 * other (ds41_v41_gemv). */
bool linear(const ds41_decoder* d, const ds41_tensor* w, const float* x,
            float* out, uint32_t n, const ds41_v41_ticket* after = nullptr,
            ds41_v41_ticket* post = nullptr, uint32_t area = 0) {
  const uint32_t k = (uint32_t)w->dim[0];
  return linear_raw(w->type, dev(d, w), (uint32_t)(w->elements / k), k, x, out,
                    n, d->decode_rows, (uint32_t)ds41_tensor_full_rows(w),
                    after, post, area);
}

/* out1 = W1 x and out2 = W2 x; FP16 batches of one type take one launch. */
bool linear_pair(const ds41_decoder* d, const ds41_tensor* w1, float* out1,
                 const ds41_tensor* w2, float* out2, const float* x,
                 uint32_t n) {
  if (n > d->decode_rows && dense_f16_pair(w1, w2, n))
    return run_dense_f16_pair(d, w1, out1, w2, out2, x, n, 0);
  return linear(d, w1, x, out1, n) && linear(d, w2, x, out2, n);
}

const float* f32(const ds41_decoder* d, const ds41_tensor* t) {
  return (const float*)dev(d, t);
}

/* Rows whose LoRA rank vectors the decoder's scratch holds: every batch that
 * takes the decode paths. */
constexpr uint32_t kLoraRows =
    std::max<uint32_t>(DS41_DECODER_MAX_SPECULATIVE, DS41_DECODER_MAX_JOINT);
static_assert(kDecodeRows <= kLoraRows && kPromptDecodeRows <= kLoraRows);

size_t lora_site(uint32_t il, ds41_lora_site site) {
  return (size_t)il * DS41_N_LORA_SITES + site;
}

/* Decode and verification rows must not depend on their batch, as with the
 * base projections. */
gufo::hip::LowRankRegime lora_regime(const ds41_decoder* d, uint32_t n) {
  return n <= d->decode_rows ? gufo::hip::LowRankRegime::SmallRows
                             : gufo::hip::LowRankRegime::Matrix;
}

/* Runs the plan's launches. Evaluations report errors by return value: an
 * exception would skip the state their callers restore. */
template<typename Launch>
bool lora_launch(const ds41_decoder* d, Launch&& launch) {
  if (!d->lora)
    return true;
  try {
    launch(*d->lora);
    return true;
  } catch (const std::exception& e) {
    fprintf(stderr, "ds41: LoRA update failed: %s\n", e.what());
    return false;
  }
}

/* Whether the request updates layer il's projection `site`. Both ranks of a
 * TP2 pair hold the same adapters, so they agree. */
bool lora_updates(const ds41_decoder* d, uint32_t il, ds41_lora_site site) {
  return d->lora && !d->lora->sites[lora_site(il, site)].empty();
}

/* Adds the request's updates of layer il's dense projection `site` to its n
 * output rows y, from the projection's input rows x (FP16 with x_half). The
 * rows of y start `y_pitch` values apart, 0 when they are packed. */
bool lora_add(const ds41_decoder* d, uint32_t il, ds41_lora_site site,
              const void* x, bool x_half, float* y, uint32_t n,
              uint32_t y_pitch = 0) {
  return lora_launch(d, [&](const gufo::hip::DeviceLoraPlan& plan) {
    const size_t at = lora_site(il, site);
    if (x_half)
      plan.AddFp16(at, x, y, n, lora_regime(d, n), nullptr, y_pitch);
    else
      plan.Add(at, static_cast<const float*>(x), y, n, lora_regime(d, n),
               nullptr, y_pitch);
  });
}

/* Records the plan's last use, also when an evaluation fails part way. */
std::optional<gufo::hip::DeviceLoraPlan::Submission> lora_submission(
    const ds41_decoder* d) {
  std::optional<gufo::hip::DeviceLoraPlan::Submission> submission;
  if (d->lora)
    submission.emplace(*d->lora, nullptr);
  return submission;
}

/* Queues the nonfinite-logit check for the n rows of d->logits (adapted
 * targets only). When `target` is non-null (row_argmax already populated by
 * ds41_v41_argmax_rows), nonfinite rows overwrite their token with
 * UINT32_MAX (-1) in place so the caller's single argmax copy detects them
 * without an extra sync; otherwise d->lora_status is zeroed and written. */
bool lora_queue_check(const ds41_decoder* d, uint32_t n, uint32_t* target) {
  if (!d->lora)
    return true;
  if (n > kLogitRows)
    return false;
  if (target == nullptr) {
    if (hipMemsetAsync(d->lora_status, 0, n * sizeof(uint32_t), nullptr) !=
        hipSuccess)
      return false;
    target = d->lora_status;
  }
  d->lora->check_logits(d->logits, target, n, DS41_N_VOCAB, nullptr);
  return true;
}

/* Reads back d->lora_status after lora_queue_check(..., nullptr). */
bool lora_read_status(ds41_decoder* d, uint32_t n) {
  if (!d->lora)
    return true;
  if (n > kLogitRows)
    return false;
  uint32_t status[kLogitRows] = {};
  if (hipMemcpy(status, d->lora_status, n * sizeof(uint32_t),
                hipMemcpyDeviceToHost) != hipSuccess)
    return false;
  d->lora_nonfinite =
      std::any_of(status, status + n, [](uint32_t s) { return s != 0; });
  return !d->lora_nonfinite;
}

const float* layer_freq(const ds41_decoder* d, uint32_t il) {
  return ds41_layer_compress_ratio(il) ? d->freq_compress : d->freq_plain;
}

/* NgramHashState's cache entry for an image position. */
constexpr int64_t kEngramDead = -1;

bool is_image(const ds41_decoder* d, int token) {
  return d->engine->image_bias && token == DS41_IMAGE_TOKEN;
}

/* Engram row ids for the newest token; mirrors NgramHashState.forward,
 * whose look-back stops at image positions. */
void engram_hash_on(const ds41_decoder* d, std::vector<int64_t>& history,
                    int token, int64_t (*rows)[DS41_ENGRAM_COLS]) {
  const ds41_weights* w = d->engine->weights;
  const int32_t* token_map = w->engram_token_map;
  const int64_t* primes = w->engram_head_vocab;
  const int64_t* offsets = w->engram_head_offsets;
  const int64_t* multipliers = w->engram_multipliers;
  const int64_t pad = token_map[DS41_ENGRAM_PAD_TOKEN];
  history.push_back(is_image(d, token) ? kEngramDead : token_map[token]);
  const int64_t p = (int64_t)history.size() - 1;
  int64_t grams[DS41_ENGRAM_MAX_NGRAM];
  bool blocked = false;
  for (int64_t shift = 0; shift < DS41_ENGRAM_MAX_NGRAM; shift++) {
    blocked = blocked || p < shift || history[p - shift] == kEngramDead;
    grams[shift] = blocked ? pad : history[p - shift];
  }
  for (uint32_t layer = 0; layer < DS41_N_ENGRAM_LAYER; layer++) {
    const int64_t* mult = multipliers + layer * DS41_ENGRAM_MAX_NGRAM;
    int64_t rolling = grams[0] * mult[0];
    for (uint32_t i = 1; i < DS41_ENGRAM_MAX_NGRAM; i++) {
      rolling ^= grams[i] * mult[i];
      for (uint32_t head = 0; head < DS41_ENGRAM_HEADS; head++) {
        const uint32_t col = (i - 1) * DS41_ENGRAM_HEADS + head;
        rows[layer][col] = rolling % primes[layer * DS41_ENGRAM_COLS + col] +
                           offsets[layer * DS41_ENGRAM_COLS + col];
      }
    }
  }
}

void engram_hash(ds41_decoder* d, int token,
                 int64_t (*rows)[DS41_ENGRAM_COLS]) {
  engram_hash_on(d, d->engram_history, token, rows);
}

/* The n-gram history entries before position `size` that the next hashes read.
 */
void engram_tail(const std::vector<int64_t>& history, size_t size,
                 int64_t* tail) {
  for (uint32_t i = 0; i + 1 < DS41_ENGRAM_MAX_NGRAM; i++)
    tail[i] = size > i ? history[size - 1 - i] : kEngramDead;
}

bool engram_tail_matches(const int64_t* tail,
                         const std::vector<int64_t>& history, size_t size) {
  int64_t now[DS41_ENGRAM_MAX_NGRAM - 1];
  engram_tail(history, size, now);
  return std::equal(now, now + DS41_ENGRAM_MAX_NGRAM - 1, tail);
}

/* The rows of a pass whose per-row work this GPU does. A TP2 pair divides a
 * prefill pass's rows for the work that both ranks would otherwise repeat, and
 * exchanges the results: every such kernel's rows are independent, so they are
 * the undivided pass's. Both ranks derive one split from n alone. */
constexpr uint32_t kOverlapRows = 512;
struct RowShare {
  uint32_t first = 0, count = 0;
  uint32_t split = 0;  // rank 0's rows
  bool all = true;
};
RowShare row_share(const ds41_decoder* d, uint32_t n, bool whole) {
  const ds41_tp* tp = d->engine->tp;
  if (!tp || whole || n < kOverlapRows || n <= d->decode_rows)
    return {.first = 0, .count = n, .split = n, .all = true};
  const uint32_t split = ds41_tp_pass_split(n);
  return {.first = tp->rank == 0 ? 0 : split,
          .count = tp->rank == 0 ? split : n - split,
          .split = split,
          .all = false};
}

/* The rows whose mHC state this GPU holds: its share in the encoder layers of a
 * divided pass, whose other rows' state only the peer has. */
RowShare state_share(const ds41_decoder* d, uint32_t n) {
  return row_share(d, n, !d->state_divided);
}
/* Passes this long divide the state: both ranks' shares are then whole tiles
 * of the batched kernels, also of the rows before the replay boundary. */
constexpr uint32_t kDivideStateRows = 1024;

/* The first of two halves of m rows. */
uint32_t first_half(uint32_t m) {
  return std::min<uint32_t>(m - 1, (m / 2 + 127) / 128 * 128);
}

/* The Engram projection of d->engram_in. For a few tokens each rank of a TP2
 * pair computes half of each part's rows, and the first part crosses the link
 * while the second runs; a prompt's rows would take longer to gather than to
 * compute. */
constexpr uint32_t kEngramParts = 2, kEngramPart = kEngramOut / kEngramParts;
bool engram_in_parts(const ds41_decoder* d, const ds41_tensor* w, uint32_t n) {
  return d->engine->tp && n <= kDecodeRows && gemv_type(w->type);
}

/* This rank's rows of part i. */
const uint8_t* engram_part(const ds41_decoder* d, const ds41_tensor* w,
                           uint32_t i) {
  const auto* weights = static_cast<const uint8_t*>(dev(d, w));
  const uint64_t first =
      (uint64_t)i * kEngramPart + d->engine->tp->rank * (kEngramPart / 2);
  return weights ? weights + first * (w->bytes / kEngramOut) : nullptr;
}

bool engram_project(ds41_decoder* d, const ds41_tensor* w, uint32_t n) {
  if (!engram_in_parts(d, w, n))
    return linear(d, w, d->engram_in, d->engram_kv, n);
  ds41_tp* tp = d->engine->tp;
  constexpr uint32_t kHalf = kEngramPart / 2;
  static_assert(kHalf % 256 == 0);
  gufo::distributed::StartedGather started[kEngramParts];
  for (uint32_t i = 0; i < kEngramParts; i++) {
    float* own = static_cast<float*>(tp_own(d)) + (uint64_t)i * n * kHalf;
    const uint8_t* weights = engram_part(d, w, i);
    if (!weights ||
        !linear_raw(w->type, weights, kHalf, kEngramIn, d->engram_in, own, n,
                    d->decode_rows, kEngramOut) ||
        !gufo::distributed::StartGather(*tp->communicator, own,
                                        {.out = d->engram_kv + i * kEngramPart,
                                         .rows = n,
                                         .cols0 = kHalf,
                                         .cols1 = kHalf,
                                         .element_bytes = sizeof(float),
                                         .out_stride = kEngramOut},
                                        nullptr, &started[i], &tp->error))
      return false;
  }
  for (const auto& gather : started)
    gufo::distributed::FinishGather(gather, nullptr);
  return true;
}

/* Joins the Engram columns that the ranks of a divided pass read (`own`: this
 * rank's of all n rows) for the rows `mine`, into engram_in from its start. */
bool cross_engram(ds41_decoder* d, const float* own, uint32_t n,
                  const RowShare& mine) {
  ds41_tp* tp = d->engine->tp;
  const size_t cols0 =
      (size_t)rank0_engram_columns(tp, n) * DS41_ENGRAM_HEAD_DIM;
  const size_t cols[2] = {cols0, kEngramIn - cols0};
  const uint32_t kept[2] = {mine.split, n - mine.split};
  const uint32_t rank = tp->rank, theirs = mine.first ? 0 : mine.split;
  const uint32_t per = (uint32_t)(tp->communicator->MaxPartialBytes() /
                                  (std::max(cols[0], cols[1]) * sizeof(float)));
  for (uint32_t r = 0; r < std::max(kept[0], kept[1]); r += per) {
    const auto part = [&](uint32_t rows) {
      return (size_t)std::min(per, rows - std::min(r, rows));
    };
    gufo::distributed::StartedCross started;
    if (!gufo::distributed::StartCross(
            *tp->communicator,
            own + (uint64_t)(theirs + std::min(r, kept[1 - rank])) * cols[rank],
            {.out = d->engram_in + (uint64_t)r * kEngramIn,
             .rows = {part(kept[1]), part(kept[0])},
             .cols = {cols[0], cols[1]},
             .element_bytes = sizeof(float)},
            nullptr, &started, &tp->error))
      return false;
    gufo::distributed::FinishCross(
        started, own + (uint64_t)(mine.first + r) * cols[rank], nullptr);
  }
  return true;
}

/* Adds layer il's Engram term from rows read by engram_pool; a TP2 pair
 * gathers the columns its ranks read. */
bool engram(ds41_decoder* d, uint32_t il, HostRows rows, uint32_t n) {
  const ds41_layer_weights* l = &d->engine->weights->layer[il];
  const uint64_t lo = std::min<uint64_t>(n, rows.split),
                 width = engram_columns(d->engine, n).width(),
                 row_bytes = width * sizeof(float);
  const ds41_tp* tp = d->engine->tp;
  float* in = tp ? static_cast<float*>(tp_own(d)) : d->engram_in;
  const RowShare mine = state_share(d, n);
  if ((width && hipMemcpyAsync(in, rows.lo, lo * row_bytes,
                               hipMemcpyHostToDevice, 0) != hipSuccess) ||
      (n > lo && hipMemcpyAsync(in + lo * width, rows.hi, (n - lo) * row_bytes,
                                hipMemcpyHostToDevice, 0) != hipSuccess) ||
      (tp && !mine.all && !cross_engram(d, in, n, mine)) ||
      (tp && mine.all &&
       !tp_gather(d, in, d->engram_in, n, kEngramIn,
                  (uint64_t)rank0_engram_columns(tp, n) * DS41_ENGRAM_HEAD_DIM,
                  sizeof(float))))
    return false;
  if (!engram_project(d, l->engram_kv, mine.count) ||
      !lora_add(d, il, DS41_LORA_ENGRAM_KV, d->engram_in, false, d->engram_kv,
                mine.count))
    return false;
  return ds41_v41_engram_gate(d->h + (uint64_t)mine.first * kHc * kDim,
                              d->engram_kv, f32(d, l->engram_gate), kHc, kDim,
                              DS41_RMS_EPS, mine.count) == 0;
}

/* Up to this many tokens hc_mix is one kernel, which can overlap others. */
constexpr uint32_t kMixStreamTokens = 16;

/* Up to kMixStreamTokens the mix only waits here (d->mix): it feeds just the
 * expand closing its half, so it launches beside the half's first large kernel
 * (start_mix), whose own barrier has seen the mix's input complete. */
bool hc_mix(ds41_decoder* d, const ds41_tensor* fn, const ds41_tensor* scale,
            const ds41_tensor* base, const float* h, float* pre, float* post,
            float* comb, uint32_t n) {
  if (n <= kMixStreamTokens) {
    d->mix = {f32(d, fn), h, f32(d, scale), f32(d, base), pre, post, comb, n};
    return true;
  }
  return ds41_v41_hc_mix(f32(d, fn), h, f32(d, scale), f32(d, base), d->mixes,
                         pre, post, comb, kHc, kDim, DS41_RMS_EPS,
                         DS41_N_HC_SINKHORN_ITER, DS41_HC_EPS, n, nullptr,
                         0) == 0;
}

/* Launches the waiting mix, if any: right after an ordinary launch (one that
 * waited for the mix's input), beside it, or waiting for `after`. Of a mix that
 * the ranks divided (start_mix_rows) only the rest is left, once the exchange
 * with its rows, which counts on `arrived`, is in. */
bool start_mix(ds41_decoder* d, const ds41_v41_ticket* after = nullptr,
               const ds41_v41_ticket* arrived = nullptr) {
  const auto m = std::exchange(d->mix, {});
  if (m.divided)
    return ds41_v41_hc_mix_finish(d->mixes, m.scale, m.base, m.pre, m.post,
                                  m.comb, kHc, DS41_N_HC_SINKHORN_ITER,
                                  DS41_HC_EPS, m.n, arrived) == 0;
  return !m.n || ds41_v41_hc_mix(m.fn, m.h, m.scale, m.base, d->mixes, m.pre,
                                 m.post, m.comb, kHc, kDim, DS41_RMS_EPS,
                                 DS41_N_HC_SINKHORN_ITER, DS41_HC_EPS, m.n,
                                 nullptr, 1, after) == 0;
}

/* Whether the waiting mix runs during its half's first exchange: a decode
 * pass of a TP2 pair. */
bool mix_in_exchange(const ds41_decoder* d, uint32_t n) {
  return d->engine->tp && n <= kDecodeRows;
}

/* A pair divides a waiting mix's rows: this rank's go to `own`, behind what
 * the half's next exchange sends of its scratch, and start_mix ends the mix
 * after that exchange (mix_block). As in start_mix, the launch before has seen
 * the mix's input complete, or it waits for `after`. */
bool start_mix_rows(ds41_decoder* d, float* own, const ds41_v41_ticket* after) {
  auto& m = d->mix;
  if (!m.n)
    return true;
  const uint32_t rank = d->engine->tp->rank;
  const uint64_t width = (uint64_t)kHc * kDim;
  m.divided = true;
  return ds41_v41_hc_mix_rows(
             m.fn + ds41_tp_first(ds41_tp_split::kMixRows, rank) * width, m.h,
             own,
             (uint32_t)ds41_tp_count(ds41_tp_split::kMixRows, kMixes, rank),
             (uint32_t)width, DS41_RMS_EPS, m.n, after) == 0;
}
gufo::distributed::GatherBlock mix_block(const ds41_decoder* d) {
  return {.out = d->mixes,
          .rows = d->mix.n,
          .cols0 = ds41_tp_split::kMixRows,
          .cols1 = kMixes - ds41_tp_split::kMixRows,
          .element_bytes = sizeof(float)};
}

/* Whether a pass of n rows reads weights ahead (ds41_v41_read_on): one whose
 * matvecs are all on the meter, so not a prompt pass past its decode rows,
 * whose experts are not: it would wait for them in every layer (7 rows of a
 * pair: 440 ms, not 110). Without a pair's exchanges three rows' matvecs leave
 * the memory no time for it, and lost 4-6% to it. */
bool reads_on(const ds41_decoder* d, uint32_t n) {
  return n <= std::min(d->decode_rows, d->engine->tp ? kDecodeRows : 2);
}

/* Layer il's router sketch for a launch of n rows, or null for one that reads
 * the whole router. A trace takes every expert's logit. */
void* router_sketch(const ds41_decoder* d, uint32_t il, uint32_t n) {
  const ds41_engine* e = d->engine;
  return e->router_sketches && n <= DS41_V41_ROUTER_SKETCH_TOKENS && !d->tracing
             ? e->router_sketches + il * ds41_v41_router_sketch_bytes(
                                             e->weights->n_expert, DS41_N_EMBD)
             : nullptr;
}

/* The experts of a layer that a pair reads before its router has run
 * (ds41_v41_guess_routes). */
uint32_t route_guesses(const ds41_decoder* d, uint32_t n) {
  return d->engine->route_guesses && reads_on(d, n)
             ? std::min(n + 2, (uint32_t)DS41_V41_ROUTE_GUESSES)
             : 0;
}

/* While a small exchange crosses the link the GPU has no ordered work: the
 * waiting mix runs then (start_mix), and the heads of the weights the next
 * launches read (layer `router`'s router rows, then `next`) come into the last
 * level cache until the exchange's rows are there. A few tokens' weights are
 * already on their way (reads_on). */
bool fill_exchange(ds41_decoder* d, const ds41_v41_ticket* arrived, uint32_t n,
                   std::initializer_list<const ds41_tensor*> next,
                   int router = -1) {
  if (!start_mix(d, nullptr, arrived))
    return false;
  if (!arrived || reads_on(d, n))
    return true;
  ds41_v41_read_list list{};
  const auto add = [&](const void* w, uint64_t bytes) {
    list.w[list.count] = w;
    list.bytes[list.count++] = bytes;
  };
  const ds41_weights* w = d->engine->weights;
  const uint64_t router_floats = (uint64_t)w->n_expert * DS41_N_EMBD;
  if (router >= 0 && w->router_bf16)
    add(w->router_bf16 + router * router_floats,
        router_floats * sizeof(uint16_t));
  for (const ds41_tensor* t : next)
    if (const void* p = t->bytes ? dev(d, t) : nullptr)
      add(p, t->bytes);
  return ds41_v41_read_ahead(&list, arrived) == 0;
}

bool copy_dev(float* dst, const float* src, uint64_t count) {
  return count == 0 || hipMemcpyAsync(dst, src, count * sizeof(float),
                                      hipMemcpyDeviceToDevice, 0) == hipSuccess;
}

/* Device copies launched together (ds41_v41_copy_many): each small copy
 * on its own costs a dependent launch. */
struct CopyQueue {
  ds41_v41_copy_list list{};
  bool ok = true;
  void add(float* dst, const float* src, uint64_t count) {
    if (count == 0)
      return;
    if (list.count == DS41_V41_COPY_LIST)
      flush();
    list.copy[list.count++] = {dst, src, (uint32_t)count};
  }
  bool flush(const ds41_v41_ticket* after = nullptr) {
    ok = ok && ds41_v41_copy_many(&list, after) == 0;
    list.count = 0;
    return ok;
  }
};

/* Queues the newest DS41_N_SWA of the batch's window rows into the ring. */
void queue_window(CopyQueue& q, LayerState& s, const float* rows, uint32_t pos0,
                  uint32_t n) {
  const uint32_t first = n > DS41_N_SWA ? n - DS41_N_SWA : 0;
  for (uint32_t t = first; t < n;) {
    const uint32_t slot = (pos0 + t) % DS41_N_SWA;
    const uint32_t run = std::min(n - t, DS41_N_SWA - slot);
    q.add(s.window + (uint64_t)slot * kHeadDim, rows + (uint64_t)t * kHeadDim,
          (uint64_t)run * kHeadDim);
    t += run;
  }
}

/* Keeps the newest DS41_N_SWA of the batch's window rows in the ring. */
bool store_window(LayerState& s, const float* rows, uint32_t pos0, uint32_t n) {
  CopyQueue q;
  queue_window(q, s, rows, pos0, n);
  return q.flush();
}

/* Saves (restore == false) or restores (restore == true) the unfinished
 * compressor frontiers (pos % ratio slots) of every decoder in `ds`. Only
 * needed for adapted joint evaluations, which may return 3 without committing
 * and fall back to per-session evaluations. */
bool lora_joint_pools(ds41_decoder* const* ds, uint32_t count, bool restore) {
  CopyQueue q;
  for (uint32_t i = 0; i < count; i++) {
    ds41_decoder* d = ds[i];
    uint64_t offset = 0;
    for (uint32_t il = 0; il < DS41_N_LAYER; il++) {
      LayerState& s = d->layer[il];
      const uint32_t ratio = ds41_layer_compress_ratio(il);
      if (!s.pool_kv || ratio < 2)
        continue;
      const uint32_t pending = d->pos % ratio;
      if (pending > 0) {
        const uint64_t floats = (uint64_t)pending * kHeadDim;
        float* bak_kv = d->lora_pool_backup + offset;
        float* bak_score = bak_kv + (uint64_t)ratio * kHeadDim;
        if (restore) {
          q.add(s.pool_kv, bak_kv, floats);
          q.add(s.pool_score, bak_score, floats);
        } else {
          q.add(bak_kv, s.pool_kv, floats);
          q.add(bak_score, s.pool_score, floats);
        }
      }
      offset += 2 * (uint64_t)ratio * kHeadDim;
    }
  }
  return q.list.count == 0 ? q.ok : q.flush();
}

/* Layer il's pending rows of a speculative buffer; `part` selects kv or score
 * of spec_pool. */
float* spec_rows(const ds41_decoder* d, float* base, uint32_t il,
                 uint32_t part) {
  const uint64_t parts = base == d->spec_pool ? 2 : 1;
  return base + ((uint64_t)il * parts + part) * DS41_DECODER_MAX_SPECULATIVE *
                    kHeadDim;
}

/* Stores the compressed rows r0 .. r0 + rows - 1 of KV source layer il from
 * their unrotated latent in d->latent: the index keys (index sources) and
 * the rotated FP4 KV rows. */
bool store_compressed(ds41_decoder* d, uint32_t il, uint32_t r0, uint32_t rows,
                      uint32_t ratio) {
  const ds41_layer_weights* l = &d->engine->weights->layer[il];
  LayerState& s = d->layer[il];
  const float* freq = layer_freq(d, il);
  const float eps = DS41_RMS_EPS;
  if (ds41_layer_is_index_source(il) &&
      (!linear(d, l->indexer_attn_k, d->latent, d->ik, rows) ||
       ds41_v41_rms_norm(d->ik, f32(d, l->indexer_k_norm), d->ikn, rows,
                         DS41_N_INDEXER_HEAD_DIM, eps) ||
       ds41_v41_rope_tail(d->ikn, rows, DS41_N_INDEXER_HEAD_DIM, kRot, freq,
                          r0 * ratio, 1, ratio, 0) ||
       ds41_v41_fp4_store(d->ikn, s.index_k + (uint64_t)r0 * kIndexCodeBytes,
                          s.index_scale + (uint64_t)r0 * kIndexScaleBytes,
                          rows * DS41_N_INDEXER_HEAD_DIM, 32, 0)))
    return false;
  return ds41_v41_rope_tail(d->latent, rows, kHeadDim, kRot, freq, r0 * ratio,
                            1, ratio, 0) == 0 &&
         ds41_v41_fp4_store(d->latent, s.comp + (uint64_t)r0 * kCompCodeBytes,
                            s.comp_scale + (uint64_t)r0 * kCompScaleBytes,
                            rows * kHeadDim, 16, 1) == 0;
}

/* The views of a with every per-row buffer advanced by r rows. */
Activations rows_view(const Activations& a, uint64_t mask_words,
                      uint32_t experts, uint64_t r) {
  const uint64_t hd = (uint64_t)kHc * kDim;
  const uint64_t routed = (uint64_t)DS41_N_EXPERT_USED * DS41_N_FF_EXP;
  Activations v = a;
  for (float** p : {&v.h, &v.h2})
    *p += r * hd;
  for (float** p : {&v.xn, &v.attn_out, &v.sd})
    *p += r * kDim;
  v.mixes += r * kMixes;
  for (float** p : {&v.pre[0], &v.pre[1], &v.post, &v.ffn_post})
    *p += r * kHc;
  for (float** p : {&v.comb, &v.ffn_comb})
    *p += r * kHc * kHc;
  for (float** p : {&v.qa, &v.qr})
    *p += r * DS41_N_LORA_Q;
  for (float** p : {&v.q, &v.o})
    *p += r * kQDim;
  for (float** p : {&v.kv, &v.kvn, &v.ckv, &v.cscore, &v.craw, &v.latent})
    *p += r * kHeadDim;
  for (float** p : {&v.ik, &v.ikn})
    *p += r * DS41_N_INDEXER_HEAD_DIM;
  v.iq += r * kIndexQDim;
  v.iw += r * DS41_N_INDEXER_HEAD;
  v.candidates += r * mask_words;
  v.topk += r * DS41_N_INDEXER_TOP_K;
  v.oa += r * DS41_N_OUT_GROUP * DS41_N_LORA_O;
  v.rope += r * kRot;
  v.router += r * experts;
  v.route_w += r * DS41_N_EXPERT_USED;
  v.route_ids += r * DS41_N_EXPERT_USED;
  for (float** p : {&v.g6, &v.u6, &v.mid6})
    *p += r * routed;
  v.down6 += r * DS41_N_EXPERT_USED * kDim;
  for (float** p : {&v.sg, &v.su, &v.sm})
    *p += r * DS41_N_FF_EXP;
  v.engram_in += r * kEngramIn;
  v.engram_kv += r * kEngramOut;
  return v;
}

/* A joint evaluation of independent sessions: session i's rows follow those
 * of the sessions before it, and d[i]'s views start at its first row. */
struct Joint {
  ds41_decoder* const* d;
  const uint32_t* n;
  uint32_t count;
};

/* Projections run over all n rows of d; the phases that depend on a
 * session's positions and state run per session of `joint`. */
/* Whether attention leaves the output projection's input oa as FP16
 * rows (a single batch on the matrix cores). */
bool attention_oa_half(const ds41_decoder* d, const ds41_layer_weights* l,
                       uint32_t n, const Joint* joint) {
  const ds41_tensor* wo_a = l->attn_output_a;
  const ds41_tensor* wo_b = l->attn_output_b;
  return !joint && n >= DS41_V41_ATTN_SPLIT_TOKENS && n > d->decode_rows &&
         dense_f16(wo_a->type, DS41_N_LORA_O, kGroupDim, n) &&
         dense_f16(wo_b->type, (uint32_t)(wo_b->elements / wo_b->dim[0]),
                   (uint32_t)wo_b->dim[0], n);
}

/* The ring of encoder layer il at capture `index`. */
float* capture_ring(const ds41_decoder* d, uint32_t index, uint32_t il) {
  return d->capture_rings + ((uint64_t)index * DS41_FIRST_DECODER_LAYER + il) *
                                DS41_N_SWA * kHeadDim;
}

/* Keeps aside encoder layer il's window ring as a batch ending at each
 * capture position inside this one would leave it: the ring before this
 * batch, then the batch's rows before the position (kvn holds its n rows
 * from d->pos). Runs before the batch's rows enter the ring. */
bool keep_captures(ds41_decoder* d, uint32_t il, uint32_t n) {
  if (il >= DS41_FIRST_DECODER_LAYER || !d->capture_n)
    return true;
  const auto inside = [&](uint32_t at) {
    return at > d->pos && at <= d->pos + n;
  };
  /* Rows the batch does not replace come from the ring; those copies end
   * before the batch's rows overwrite part of them. */
  CopyQueue rings;
  bool old = false;
  for (uint32_t i = 0; i < d->capture_n; i++)
    if (inside(d->capture_pos[i]) && d->capture_pos[i] - d->pos < DS41_N_SWA) {
      rings.add(capture_ring(d, i, il), d->layer[il].window,
                (uint64_t)DS41_N_SWA * kHeadDim);
      old = true;
    }
  if (old && !rings.flush())
    return false;
  for (uint32_t i = 0; i < d->capture_n; i++) {
    const uint32_t at = d->capture_pos[i];
    if (!inside(at))
      continue;
    const uint32_t end = at - d->pos;
    float* ring = capture_ring(d, i, il);
    for (uint32_t t = end - std::min(end, DS41_N_SWA); t < end;) {
      const uint32_t slot = (d->pos + t) % DS41_N_SWA;
      const uint32_t run = std::min(end - t, DS41_N_SWA - slot);
      rings.add(ring + (uint64_t)slot * kHeadDim,
                d->kvn + (uint64_t)t * kHeadDim, (uint64_t)run * kHeadDim);
      t += run;
    }
    if (il + 1 == DS41_FIRST_DECODER_LAYER)
      d->capture_held[i] = true;
  }
  return rings.flush();
}

/* A TP2 prefill pass's two gathers after attention (oa, then attn_out) in two
 * halves of rows, so each half's transfer runs while the GPU computes the
 * other half: o_a(A) o_a(B) o_b(A) o_b(B), each half's gather started after
 * its rows and finished before the next projection reads them. Every row's
 * arithmetic is the whole batch's: the halves start at multiples of 128
 * rows. */

bool output_overlapped(ds41_decoder* d, uint32_t il, const ds41_tensor* wo_a,
                       const uint8_t* wo_a_dev, const ds41_tensor* wo_b,
                       uint32_t groups, bool o_half, uint32_t n) {
  using gufo::distributed::FinishGather;
  using gufo::distributed::GatherBlock;
  using gufo::distributed::StartedGather;
  using gufo::distributed::StartGather;
  ds41_tp* tp = d->engine->tp;
  const void* wo_b_dev = dev(d, wo_b);
  if (!wo_b_dev)
    return false;
  const uint32_t h = std::min<uint32_t>(n - 1, (n / 2 + 127) / 128 * 128);
  const uint32_t first[2] = {0, h}, count[2] = {h, n - h};
  const uint32_t o_stride = o_half ? o_half_stride(d) : 0;
  const uint64_t o_bytes =
      o_half ? o_stride * sizeof(uint16_t) : q_dim(d) * sizeof(float);
  const uint64_t oa_full = (uint64_t)DS41_N_OUT_GROUP * DS41_N_LORA_O;
  const uint32_t oa_line = oa_half_stride(d);
  const uint32_t ob_rows = (uint32_t)(wo_b->elements / wo_b->dim[0]);
  /* Both projections write this rank's columns where the joined rows need
   * them. */
  auto* const oa_full_rows = reinterpret_cast<uint16_t*>(d->oa);
  const uint64_t oa_first = tp->rank == 0 ? 0 : ds41_tp_split::kOutputARows;
  const uint64_t ob_first = tp->rank == 0 ? 0 : ds41_tp_split::kDimRows;
  StartedGather oa[2], out[2];
  for (int i = 0; i < 2; i++) {
    uint16_t* rows = oa_full_rows + first[i] * oa_line;
    if (ds41_v41_dense_f16(
            (int)wo_a->type, wo_a_dev,
            reinterpret_cast<const char*>(d->o) + first[i] * o_bytes,
            rows + oa_first, DS41_N_LORA_O, count[i], kGroupDim, groups,
            (o_half ? DS41_V41_DENSE_X_HALF : 0) | DS41_V41_DENSE_OUT_HALF,
            oa_line, o_stride))
      return false;
    const GatherBlock block{.out = rows,
                            .rows = count[i],
                            .cols0 = ds41_tp_split::kOutputARows,
                            .cols1 = oa_full - ds41_tp_split::kOutputARows,
                            .element_bytes = sizeof(uint16_t),
                            .out_stride = oa_line};
    if (!StartGather(*tp->communicator, nullptr, block, nullptr, &oa[i],
                     &tp->error))
      return false;
  }
  for (int i = 0; i < 2; i++) {
    FinishGather(oa[i], nullptr);
    float* rows = d->attn_out + (uint64_t)first[i] * kDim;
    const uint16_t* oa_in = oa_full_rows + first[i] * oa_line;
    if (ds41_v41_dense_f16((int)wo_b->type, wo_b_dev, oa_in, rows + ob_first,
                           ob_rows, count[i], (uint32_t)wo_b->dim[0], 1,
                           DS41_V41_DENSE_X_HALF, kDim, oa_line) ||
        !lora_add(d, il, DS41_LORA_ATTN_OUTPUT_B, oa_in, true, rows + ob_first,
                  count[i], kDim))
      return false;
    const GatherBlock block{.out = rows,
                            .rows = count[i],
                            .cols0 = ds41_tp_split::kDimRows,
                            .cols1 = kDim - ds41_tp_split::kDimRows,
                            .element_bytes = sizeof(float)};
    if (!StartGather(*tp->communicator, nullptr, block, nullptr, &out[i],
                     &tp->error))
      return false;
  }
  for (int i = 0; i < 2; i++)
    FinishGather(out[i], nullptr);
  return true;
}

/* output_overlapped for a divided pass, which needs attn_out for this rank's
 * rows only. Each rank sends its columns of oa for its own rows first, so the
 * peer can compute o_b's columns for them and send those back while each
 * computes the columns that it keeps. */
bool output_divided(ds41_decoder* d, uint32_t il, const ds41_tensor* wo_a,
                    const uint8_t* wo_a_dev, const ds41_tensor* wo_b,
                    uint32_t groups, bool o_half, uint32_t n,
                    const RowShare& mine) {
  using gufo::distributed::FinishCross;
  using gufo::distributed::StartCross;
  using gufo::distributed::StartedCross;
  ds41_tp* tp = d->engine->tp;
  const void* wo_b_dev = dev(d, wo_b);
  if (!wo_b_dev)
    return false;
  const uint32_t o_stride = o_half ? o_half_stride(d) : 0;
  const uint64_t o_bytes =
      o_half ? o_stride * sizeof(uint16_t) : q_dim(d) * sizeof(float);
  const uint64_t oa_full = (uint64_t)DS41_N_OUT_GROUP * DS41_N_LORA_O;
  const uint32_t oa_line = oa_half_stride(d);
  const uint32_t ob_rows = (uint32_t)(wo_b->elements / wo_b->dim[0]);
  /* Columns that this rank needs itself are written where the joined rows
   * need them; o_b's for the peer's rows only leave. */
  const uint64_t oa_first = tp->rank == 0 ? 0 : ds41_tp_split::kOutputARows;
  const uint64_t ob_first = tp->rank == 0 ? 0 : ds41_tp_split::kDimRows;
  auto* const own_b = static_cast<float*>(tp_own(d));
  auto* const oa = reinterpret_cast<uint16_t*>(d->oa);
  const uint32_t theirs = mine.first ? 0 : mine.split;
  const uint32_t others = n - mine.count;
  const size_t split = mine.split, rest = n - mine.split;
  const auto project_a = [&](uint64_t f, uint32_t m) {
    return ds41_v41_dense_f16(
               (int)wo_a->type, wo_a_dev,
               reinterpret_cast<const char*>(d->o) + f * o_bytes,
               oa + f * oa_line + oa_first, DS41_N_LORA_O, m, kGroupDim, groups,
               (o_half ? DS41_V41_DENSE_X_HALF : 0) | DS41_V41_DENSE_OUT_HALF,
               oa_line, o_stride) == 0;
  };
  const auto project_b = [&](uint64_t f, uint32_t m, float* out,
                             uint32_t stride) {
    return ds41_v41_dense_f16((int)wo_b->type, wo_b_dev, oa + f * oa_line, out,
                              ob_rows, m, (uint32_t)wo_b->dim[0], 1,
                              DS41_V41_DENSE_X_HALF, stride, oa_line) == 0 &&
           lora_add(d, il, DS41_LORA_ATTN_OUTPUT_B, oa + f * oa_line, true, out,
                    m, stride);
  };
  const auto start_a = [&](uint64_t send, uint64_t keep, size_t rows0,
                           size_t rows1, StartedCross* started) {
    return StartCross(*tp->communicator, oa + send * oa_line + oa_first,
                      {.out = oa + keep * oa_line,
                       .rows = {rows0, rows1},
                       .cols = {ds41_tp_split::kOutputARows,
                                oa_full - ds41_tp_split::kOutputARows},
                       .element_bytes = sizeof(uint16_t),
                       .send_stride = oa_line,
                       .out_stride = oa_line},
                      nullptr, started, &tp->error);
  };
  StartedCross a[2], b;
  if (!project_a(mine.first, mine.count) ||
      !start_a(mine.first, theirs, split, rest, &a[0]) ||
      !project_a(theirs, others) ||
      !start_a(theirs, mine.first, rest, split, &a[1]))
    return false;
  FinishCross(a[0], nullptr, nullptr);
  if (!project_b(theirs, others, own_b, 0) ||
      !StartCross(
          *tp->communicator, own_b,
          {.out = d->attn_out + (uint64_t)mine.first * kDim,
           .rows = {rest, split},
           .cols = {ds41_tp_split::kDimRows, kDim - ds41_tp_split::kDimRows},
           .element_bytes = sizeof(float)},
          nullptr, &b, &tp->error))
    return false;
  FinishCross(a[1], nullptr, nullptr);
  if (!project_b(mine.first, mine.count,
                 d->attn_out + (uint64_t)mine.first * kDim + ob_first, kDim))
    return false;
  FinishCross(b, nullptr, nullptr);
  return true;
}

/* Whether the chains of layer l's compressor and indexer run on the ticket
 * beside q_b (compress_beside). BF16 weights take the kernel that can wait on
 * it if their columns allow. */
bool compresses_beside(const ds41_decoder* d, const ds41_layer_weights* l,
                       uint32_t n) {
  if (!ds41_scores_beside(n, d->spec_eval, kDecodeRows) ||
      !d->route_ticket.done)
    return false;
  for (const ds41_tensor* w :
       {l->attn_q_b, l->indexer_attn_q_b, l->indexer_proj,
        l->attn_compressor_kv, l->attn_compressor_gate, l->indexer_attn_k})
    if (w && !gemv_type(w->type) &&
        !(w->type == DS41_TENSOR_BF16 && w->dim[0] % 256 == 0 &&
          w != l->attn_q_b))
      return false;
  return true;
}

/* The compressor of layer il for a decode batch and its indexer up to the index
 * queries, unordered on the ticket in stages: what runs beside each other waits
 * for the same steps. They follow the normed rows' steps, `normed`, or the last
 * launch: then the first one is ordinary, and so waits for it. */
bool compress_beside(ds41_decoder* d, uint32_t il, uint32_t n,
                     const ds41_v41_ticket* normed) {
  const ds41_layer_weights* l = &d->engine->weights->layer[il];
  LayerState& s = d->layer[il];
  const uint32_t ratio = ds41_layer_compress_ratio(il);
  const float* freq = layer_freq(d, il);
  ds41_v41_ticket* const chain = &d->route_ticket;
  const bool index_source = ds41_layer_is_index_source(il);
  ds41_v41_ticket start = *chain;
  uint32_t area = 0;  // q_b, beside them all, takes the first
  const auto matvec = [&](const ds41_tensor* w, const float* x, float* out) {
    return linear(d, w, x, out, n, std::exchange(normed, &start), chain,
                  ++area);
  };
  if (index_source && (!matvec(l->indexer_attn_q_b, d->qr, d->iq) ||
                       !matvec(l->indexer_proj, d->xn, d->iw)))
    return false;
  if (!ds41_layer_is_kv_source(il)) {
    start = *chain;
    return ds41_v41_rope_fp4(d->iq, n * DS41_N_INDEXER_HEAD,
                             DS41_N_INDEXER_HEAD_DIM, kRot, freq, d->pos,
                             DS41_N_INDEXER_HEAD, &start, chain) == 0;
  }
  if (!matvec(l->attn_compressor_kv, d->xn, d->ckv) ||
      (ratio > 1 && !matvec(l->attn_compressor_gate, d->xn, d->cscore)))
    return false;
  start = *chain;
  if (ratio > 1 && d->spec_eval) {
    CopyQueue pending;
    pending.add(spec_rows(d, d->spec_pool, il, 0), d->ckv,
                (uint64_t)n * kHeadDim);
    pending.add(spec_rows(d, d->spec_pool, il, 1), d->cscore,
                (uint64_t)n * kHeadDim);
    if (!pending.flush(&start))
      return false;
  }
  /* Compressed rows r0 .. r0 + emitted - 1 complete inside this batch. */
  const uint32_t r0 = d->pos / ratio, emitted = (d->pos + n) / ratio - r0;
  if ((index_source &&
       ds41_v41_rope_fp4(d->iq, n * DS41_N_INDEXER_HEAD,
                         DS41_N_INDEXER_HEAD_DIM, kRot, freq, d->pos,
                         DS41_N_INDEXER_HEAD, &start, chain)) ||
      ds41_v41_compress_rows(
          d->ckv, d->cscore, s.pool_kv, s.pool_score, d->pos, n, ratio,
          f32(d, l->attn_compressor_norm), DS41_RMS_EPS, d->latent, kHeadDim,
          kRot, freq, s.comp + (uint64_t)r0 * kCompCodeBytes,
          s.comp_scale + (uint64_t)r0 * kCompScaleBytes, &start, chain))
    return false;
  d->comp_layer = (int)il;
  if (!index_source || emitted == 0)
    return true;
  start = *chain;
  if (!linear(d, l->indexer_attn_k, d->latent, d->ik, emitted, &start, chain,
              ++area))
    return false;
  start = *chain;
  return ds41_v41_index_keys(d->ik, f32(d, l->indexer_k_norm), emitted,
                             DS41_N_INDEXER_HEAD_DIM, DS41_RMS_EPS, kRot, freq,
                             r0 * ratio, ratio,
                             s.index_k + (uint64_t)r0 * kIndexCodeBytes,
                             s.index_scale + (uint64_t)r0 * kIndexScaleBytes,
                             &start, chain) == 0;
}

/* The rows of attn_q_a that this rank computes in an evaluation of n rows whose
 * inputs the pair divides, 0 where each rank computes all of them. */
uint32_t divided_input_rows(const ds41_decoder* d, const ds41_layer_weights* l,
                            uint32_t n) {
  const ds41_tensor *qa = l->attn_q_a, *kv = l->attn_kv;
  return mix_in_exchange(d, n) && n <= d->decode_rows && !d->lora &&
                 qa->type == kv->type && qa->dim[0] == kv->dim[0] &&
                 gemv_type(qa->type)
             ? (uint32_t)ds41_tp_count(ds41_tp_split::kInputRows, DS41_N_LORA_Q,
                                       d->engine->tp->rank)
             : 0;
}

/* qa and kv of a pair's decode pass: each rank computes some of their rows, all
 * by the kernel that takes the whole matrices, and one exchange joins them,
 * which is `counted` on the decoder's ticket or an ordinary launch. */
bool divided_inputs(ds41_decoder* d, const ds41_tensor* wqa,
                    const ds41_tensor* wkv, uint32_t rows, uint32_t n,
                    const ds41_v41_ticket* ready, bool counted) {
  const uint32_t rank = d->engine->tp->rank;
  const uint32_t k = (uint32_t)wqa->dim[0];
  const uint64_t first = ds41_tp_first(ds41_tp_split::kInputRows, rank);
  const int slices = gemv_slices(wqa->type, DS41_N_LORA_Q + kHeadDim, k);
  const auto* wa = static_cast<const uint8_t*>(dev(d, wqa));
  auto* const own = static_cast<float*>(tp_own(d));
  if (!wa)
    return false;
  wa += wqa->bytes / DS41_N_LORA_Q * first;
  if (rank == 0 ? ds41_v41_gemv((int)wqa->type, wa, d->xn, own, rows, k, 0,
                                slices, n, k, rows, ready)
                : ds41_v41_gemv_pair((int)wqa->type, wa, own, rows, dev(d, wkv),
                                     own + (uint64_t)n * rows, kHeadDim, d->xn,
                                     k, slices, n, ready))
    return false;
  const gufo::distributed::GatherBlock blocks[2] = {
      {.out = d->qa,
       .rows = n,
       .cols0 = ds41_tp_split::kInputRows,
       .cols1 = DS41_N_LORA_Q - ds41_tp_split::kInputRows,
       .element_bytes = sizeof(float)},
      {.out = d->kv,
       .rows = n,
       .cols0 = 0,
       .cols1 = kHeadDim,
       .element_bytes = sizeof(float)}};
  const ds41_v41_ticket* arrived = nullptr;
  return tp_queue(d, own, blocks, counted ? &arrived : nullptr) &&
         (arrived || !counted);
}

bool attention(ds41_decoder* d, uint32_t il, uint32_t n, const Joint* joint) {
  d->out_chained = false;
  const ds41_layer_weights* l = &d->engine->weights->layer[il];
  const uint32_t ratio = ds41_layer_compress_ratio(il);
  const float* freq = layer_freq(d, il);
  const float eps = DS41_RMS_EPS;
  const auto each = [&](auto&& fn) {
    if (!joint)
      return fn(d, n);
    for (uint32_t i = 0; i < joint->count; i++)
      if (!fn(joint->d[i], joint->n[i]))
        return false;
    return true;
  };
  const RowShare mine = row_share(d, n, joint != nullptr);

  /* q_a and kv share the input; one token takes both in one launch. */
  const ds41_tensor* wqa = l->attn_q_a;
  const ds41_tensor* wkv = l->attn_kv;
  const bool pair = n <= d->decode_rows && wqa->type == wkv->type &&
                    wqa->dim[0] == wkv->dim[0] && gemv_type(wqa->type);
  /* The small launch after a decode batch's matvec or attention waits for the
   * steps those count on the ticket: an ordinary launch starts some
   * microseconds after the last store it needs. Adapters add launches between
   * them. */
  ds41_v41_ticket* const steps =
      n <= kDecodeRows && !joint && !d->lora && d->route_ticket.done
          ? &d->route_ticket
          : nullptr;
  const ds41_v41_ticket input = std::exchange(d->attn_ready, {});
  const ds41_v41_ticket* const ready = steps && input.done ? &input : nullptr;
  /* Where this rank's rows of a waiting mix go: behind its block of oa. */
  float* const mix_rows =
      mix_in_exchange(d, n) && !attention_oa_half(d, l, n, joint)
          ? static_cast<float*>(tp_own(d)) +
                (uint64_t)n * ds41_tp_count(ds41_tp_split::kOutputARows,
                                            DS41_N_OUT_GROUP * DS41_N_LORA_O,
                                            d->engine->tp->rank)
          : nullptr;
  if (const uint32_t rows = divided_input_rows(d, l, n)) {
    if (!divided_inputs(d, wqa, wkv, rows, n, ready, steps != nullptr))
      return false;
  } else if (pair) {
    const uint32_t k = (uint32_t)wqa->dim[0];
    const uint32_t m = (uint32_t)((wqa->elements + wkv->elements) / k);
    if (ds41_v41_gemv_pair((int)wqa->type, dev(d, wqa), d->qa, DS41_N_LORA_Q,
                           dev(d, wkv), d->kv, kHeadDim, d->xn, k,
                           gemv_slices(wqa->type, m, k), n, ready, steps))
      return false;
  } else if (n > d->decode_rows && dense_f16_pair(wqa, wkv, n)) {
    /* FP16 rows of xn (rounded as the kernel would stage them), half the
     * bytes per staged tile: the state pass's, else in o, idle until the
     * attention writes it. */
    const uint16_t* x16 = d->xn_half;
    if (!x16) {
      auto* half = reinterpret_cast<uint16_t*>(d->o);
      if (ds41_v41_to_half(d->xn + (uint64_t)mine.first * kDim,
                           half + (uint64_t)mine.first * kDim,
                           (uint64_t)mine.count * kDim))
        return false;
      x16 = half;
    }
    if (!run_dense_f16_pair(d, wqa, d->qa, wkv, d->kv,
                            x16 + (uint64_t)mine.first * kDim, mine.count,
                            DS41_V41_DENSE_X_HALF))
      return false;
  } else if (!linear_pair(d, wqa, d->qa, wkv, d->kv,
                          d->xn + (uint64_t)mine.first * kDim, mine.count)) {
    return false;
  }
  if (mix_rows ? !start_mix_rows(d, mix_rows, nullptr)
               : !mix_in_exchange(d, n) && !start_mix(d, ready))
    return false;
  /* A single batch on the matrix cores also gets qr as FP16 rows for q_b
   * (rounded as the dense kernel would stage them), in o: idle until the
   * attention writes it. */
  const ds41_tensor* wqb = l->attn_q_b;
  const uint32_t qb_k = (uint32_t)wqb->dim[0],
                 qb_rows = (uint32_t)(wqb->elements / qb_k);
  uint16_t* qr16 =
      !joint && n > d->decode_rows && dense_f16(wqb->type, qb_rows, qb_k, n)
          ? reinterpret_cast<uint16_t*>(d->o)
          : nullptr;
  /* Its matrix-core attention then takes q in FP16 except the rope
   * dimensions (the values it would round to): 44% fewer Q bytes. */
  const bool q_rope = qr16 != nullptr && n >= DS41_V41_ATTN_SPLIT_TOKENS &&
                      kHeadDim == 512 && kRot == 64 && n_heads(d) % 32 == 0;
  if (!each([&](ds41_decoder* e, uint32_t m) {
        const uint64_t f = mine.first, qf = f * DS41_N_LORA_Q;
        return ds41_v41_q_kv_norm(
                   e->qa, f32(e, l->attn_q_a_norm), e->qr + qf,
                   qr16 ? qr16 + qf : nullptr, DS41_N_LORA_Q, e->kv,
                   f32(e, l->attn_kv_a_norm), e->kvn + f * kHeadDim, kHeadDim,
                   kRot, freq, e->pos + mine.first, mine.all ? m : mine.count,
                   eps, pair ? steps : nullptr) == 0;
      }))
    return false;
  const bool kv_source = ratio && ds41_layer_is_kv_source(il),
             index_source = ratio && ds41_layer_is_index_source(il);
  const bool beside =
      (kv_source || index_source) && !joint && compresses_beside(d, l, n);
  const ds41_v41_ticket now = d->route_ticket;
  /* What reads only the normed rows waits for them alone. So does an attention
   * for them and q_b, unless this layer writes the rows or picks it reads. */
  const ds41_v41_ticket* const normed = pair && steps ? &now : nullptr;
  const bool chained_q =
      normed && !kv_source && !index_source && gemv_type(wqb->type);
  const auto compressor_inputs = [&] {
    const float* x = d->xn + (uint64_t)mine.first * kDim;
    const uint64_t at = (uint64_t)mine.first * kHeadDim;
    return linear(d, l->attn_compressor_kv, x, d->ckv + at, mine.count) &&
           (ratio == 1 ||
            linear(d, l->attn_compressor_gate, x, d->cscore + at, mine.count));
  };
  /* q of m rows from row f on. */
  const auto project_q = [&](uint64_t f, uint32_t m) {
    if (!qr16)
      return linear(d, wqb, d->qr + f * qb_k, d->q + f * qb_rows, m, normed,
                    chained_q ? steps : nullptr);
    const uint64_t row_bytes =
        q_rope ? (uint64_t)n_heads(d) * DS41_V41_QROPE_HEAD_BYTES
               : (uint64_t)qb_rows * sizeof(float);
    return dev(d, wqb) &&
           ds41_v41_dense_f16((int)wqb->type, dev(d, wqb), qr16 + f * qb_k,
                              reinterpret_cast<char*>(d->q) + f * row_bytes,
                              qb_rows, m, qb_k, 1,
                              DS41_V41_DENSE_X_HALF |
                                  (q_rope ? DS41_V41_DENSE_OUT_QROPE : 0)) == 0;
  };
  /* A divided pass projects its own rows while the normed rows, and a KV
   * source's compressor inputs, cross the link, and the peer's rows once they
   * are there. */
  const uint32_t theirs = mine.first ? 0 : mine.split;
  if (!mine.all) {
    using gufo::distributed::RowArray;
    RowArray arrays[4] = {qr16
                              ? RowArray{qr16, DS41_N_LORA_Q * sizeof(uint16_t)}
                              : RowArray{d->qr, DS41_N_LORA_Q * sizeof(float)},
                          {d->kvn, kHeadDim * sizeof(float)}};
    size_t count = 2;
    if (kv_source) {
      if (!compressor_inputs())
        return false;
      arrays[count++] = {d->ckv, kHeadDim * sizeof(float)};
      if (ratio > 1)
        arrays[count++] = {d->cscore, kHeadDim * sizeof(float)};
    }
    ds41_tp* tp = d->engine->tp;
    gufo::distributed::StartedRows rows;
    if (!gufo::distributed::StartRows(*tp->communicator, {arrays, count}, n,
                                      mine.split, nullptr, &rows, &tp->error) ||
        !project_q(mine.first, mine.count))
      return false;
    gufo::distributed::FinishRows(rows, nullptr);
    if (!index_source && !project_q(theirs, n - mine.count))
      return false;
  } else if (!beside && !project_q(0, n)) {
    return false;
  }
  const ds41_v41_ticket projected = d->route_ticket;
  /* The compressor and the indexer are chains of small launches that do not
   * read q, and little of the GPU's work: a decode batch's follow each other on
   * the ticket (`chain`), and q_b runs beside them. */
  ds41_v41_ticket* const chain = beside ? &d->route_ticket : nullptr;
  if (beside && !compress_beside(d, il, n, normed))
    return false;

  if (kv_source && !beside) {
    CopyQueue pending;
    if ((mine.all && !compressor_inputs()) ||
        !each([&](ds41_decoder* e, uint32_t m) {
          LayerState& s = e->layer[il];
          /* Compressed rows r0 .. r0 + emitted - 1 complete inside this batch.
           */
          const uint32_t r0 = e->pos / ratio;
          const uint32_t emitted = (e->pos + m) / ratio - r0;
          if (ratio == 1) {
            if (ds41_v41_rms_norm(e->ckv, f32(e, l->attn_compressor_norm),
                                  e->latent, m, kHeadDim, eps))
              return false;
          } else if (e->spec_eval) {
            pending.add(spec_rows(e, e->spec_pool, il, 0), e->ckv,
                        (uint64_t)m * kHeadDim);
            pending.add(spec_rows(e, e->spec_pool, il, 1), e->cscore,
                        (uint64_t)m * kHeadDim);
          }
          if (ratio > 1 &&
              (ds41_v41_compress_pool(e->ckv, e->cscore, s.pool_kv,
                                      s.pool_score, e->pos, m, ratio, e->craw,
                                      kHeadDim) ||
               ds41_v41_rms_norm(e->craw, f32(e, l->attn_compressor_norm),
                                 e->latent, emitted, kHeadDim, eps)))
            return false;
          if (emitted && !store_compressed(e, il, r0, emitted, ratio))
            return false;
          e->comp_layer = (int)il;
          return true;
        }) ||
        !pending.flush())
      return false;
  }
  if (index_source) {
    const float w_scale = 1.0f / sqrtf((float)DS41_N_INDEXER_HEAD_DIM) /
                          sqrtf((float)DS41_N_INDEXER_HEAD);
    const uint64_t f = mine.first;
    float* const iq = d->iq + f * kIndexQDim;
    if (!beside &&
        (!linear(d, l->indexer_attn_q_b, d->qr + f * DS41_N_LORA_Q, iq,
                 mine.count) ||
         !each([&](ds41_decoder* e, uint32_t m) {
           return ds41_v41_rope_tail(
                      e->iq + f * kIndexQDim,
                      (mine.all ? m : mine.count) * DS41_N_INDEXER_HEAD,
                      DS41_N_INDEXER_HEAD_DIM, kRot, freq, e->pos + mine.first,
                      DS41_N_INDEXER_HEAD, 1, 0) == 0;
         }) ||
         ds41_v41_fp4_fake_quant(iq, mine.count * kIndexQDim, 32, 0) ||
         !linear(d, l->indexer_proj, d->xn + f * kDim,
                 d->iw + f * DS41_N_INDEXER_HEAD, mine.count)))
      return false;
    const bool scored = each([&](ds41_decoder* e, uint32_t m) {
      const uint32_t pass = m, end = mine.all ? m : mine.first + mine.count;
      const LayerState& source = e->layer[e->comp_layer];
      // Verification retains the FP32 score/reduction used by serial decode.
      // Prefill may use the wider WMMA scorer; grouping by at most four rows
      // also keeps compact candidate rescoring active for wider verifications.
      const uint32_t score_rows =
          e->spec_eval ? std::min(e->score_rows, kScoreFewRows) : e->score_rows;
      for (uint32_t t0 = mine.first, m = 0; t0 < end; t0 += m) {
        const ds41_score_group group =
            ds41_next_score_group(t0, end, pass, score_rows);
        m = group.rows;
        const uint32_t p0 = e->pos + t0;
        uint32_t* mask = e->candidates + t0 * e->mask_words;
        const bool compact = il > DS41_CANDIDATE_SOURCE_LAYER && group.few &&
                             p0 / ratio >= DS41_CANDIDATE_TOPK_BLOCKS *
                                               DS41_CANDIDATE_BLOCK_SIZE;
        if (compact) {
          if (ds41_v41_indexer_score_candidates(
                  e->iq + (uint64_t)t0 * kIndexQDim,
                  {source.index_k, source.index_scale},
                  e->iw + (uint64_t)t0 * DS41_N_INDEXER_HEAD, w_scale,
                  e->scores, e->score_stride, mask, e->mask_words,
                  e->block_select, DS41_CANDIDATE_TOPK_BLOCKS, p0, m, ratio,
                  chain))
            return false;
        } else if (il > DS41_CANDIDATE_SOURCE_LAYER &&
                   DS41_CANDIDATE_BLOCK_SIZE == 8) {
          if (ds41_v41_indexer_score_masked(
                  e->iq + (uint64_t)t0 * kIndexQDim,
                  {source.index_k, source.index_scale},
                  e->iw + (uint64_t)t0 * DS41_N_INDEXER_HEAD, w_scale,
                  e->scores, e->score_stride, mask, e->mask_words, p0, m, ratio,
                  DS41_N_INDEXER_HEAD, DS41_N_INDEXER_HEAD_DIM, chain,
                  !group.few))
            return false;
        } else {
          if (ds41_v41_indexer_score(
                  e->iq + (uint64_t)t0 * kIndexQDim,
                  {source.index_k, source.index_scale},
                  e->iw + (uint64_t)t0 * DS41_N_INDEXER_HEAD, w_scale,
                  e->scores, e->score_stride, p0, m, ratio, DS41_N_INDEXER_HEAD,
                  DS41_N_INDEXER_HEAD_DIM, chain, !group.few))
            return false;
          if (il == DS41_CANDIDATE_SOURCE_LAYER) {
            if (ds41_v41_candidate_mask(e->scores, e->score_stride, mask,
                                        e->mask_words, e->block_scores,
                                        e->block_stride, e->block_select, p0, m,
                                        ratio, DS41_CANDIDATE_BLOCK_SIZE,
                                        DS41_CANDIDATE_TOPK_BLOCKS, chain))
              return false;
          } else if (il > DS41_CANDIDATE_SOURCE_LAYER &&
                     ds41_v41_apply_mask(e->scores, e->score_stride, mask,
                                         e->mask_words, p0, m, ratio,
                                         DS41_CANDIDATE_BLOCK_SIZE, chain)) {
            return false;
          }
        }
        /* The block scores are dead once the candidate mask is made. The pick
         * uses them for at most four tokens. */
        if (ds41_v41_topk_few(e->scores, e->score_stride,
                              compact ? e->block_select : nullptr,
                              DS41_CANDIDATE_TOPK_BLOCKS, e->block_scores,
                              e->score_rows / 4 * e->block_stride,
                              e->topk + (uint64_t)t0 * DS41_N_INDEXER_TOP_K,
                              DS41_N_INDEXER_TOP_K, p0, m, ratio, chain))
          return false;
      }
      return true;
    });
    if (!scored)
      return false;
    if (!mine.all) {
      ds41_tp* tp = d->engine->tp;
      const gufo::distributed::RowArray picks{
          d->topk, DS41_N_INDEXER_TOP_K * sizeof(uint32_t)};
      gufo::distributed::StartedRows rows;
      if (!gufo::distributed::StartRows(*tp->communicator, {&picks, 1}, n,
                                        mine.split, nullptr, &rows,
                                        &tp->error) ||
          !project_q(theirs, n - mine.count))
        return false;
      gufo::distributed::FinishRows(rows, nullptr);
    }
  }
  if (beside && !linear(d, wqb, d->qr, d->q, n, &now))
    return false;

  /* A single batch on the matrix cores leaves its output as FP16 rows in o
   * when the FP16 output projections take them (they round them so too). */
  const ds41_tensor* wo_a = l->attn_output_a;
  const ds41_tensor* wo_b = l->attn_output_b;
  const bool o_half = !joint && n >= DS41_V41_ATTN_SPLIT_TOKENS &&
                      n > d->decode_rows &&
                      dense_f16(wo_a->type, DS41_N_LORA_O, kGroupDim, n);
  const bool oa_half = attention_oa_half(d, l, n, joint);
  /* A TP2 rank's heads and their sinks. */
  const uint32_t heads = n_heads(d);
  const float* sinks = f32(d, l->attn_sinks);
  if (!sinks)
    return false;
  sinks += ds41_tp_head0(d->engine->tp);
  /* Speculative window rows wait for the commit; the ring keeps the rows
   * that rejected positions would overwrite. */
  CopyQueue windows;
  const uint32_t counted = d->route_ticket.count;
  if (!joint && !d->spec_eval && !keep_captures(d, il, n))
    return false;
  if (!each([&](ds41_decoder* e, uint32_t m) {
        LayerState& s = e->layer[il];
        ds41_fp4_rows comp{};
        if (ratio)
          comp = {e->layer[e->comp_layer].comp,
                  e->layer[e->comp_layer].comp_scale};
        const uint32_t floor =
            il >= DS41_FIRST_DECODER_LAYER ? e->window_floor : 0;
        /* Decode batches keep the split form's single-row arithmetic. */
        float* partial = m < DS41_V41_ATTN_SPLIT_TOKENS || m <= e->decode_rows
                             ? e->attn_partial
                             : nullptr;
        /* The attention stores its rows in the ring itself. */
        const bool ring_store = !q_rope && !e->spec_eval && m <= DS41_N_SWA;
        /* q_rope holds a single batch: m is n, so partial is null. */
        const int attn_rc =
            q_rope
                ? ds41_v41_attention_qrope(
                      e->q, s.window, e->kvn, DS41_N_SWA, floor, comp, e->topk,
                      DS41_N_INDEXER_TOP_K, ratio, sinks, e->o,
                      o_half ? reinterpret_cast<uint16_t*>(e->o) : nullptr,
                      e->pos, m, heads, kHeadDim, 1.0f / sqrtf((float)kHeadDim),
                      freq, kRot, e->rope, o_half ? o_half_stride(e) : 0)
                : ds41_v41_attention(
                      e->q, s.window, e->kvn, DS41_N_SWA, floor, comp, e->topk,
                      DS41_N_INDEXER_TOP_K, ratio, sinks, e->o,
                      o_half ? reinterpret_cast<uint16_t*>(e->o) : nullptr,
                      partial, e->pos, m, heads, kHeadDim,
                      1.0f / sqrtf((float)kHeadDim), freq, kRot, e->rope,
                      ring_store ? s.window : nullptr, steps,
                      chained_q ? &projected : nullptr,
                      o_half ? o_half_stride(e) : 0);
        return attn_rc == 0 &&
               (e->spec_eval
                    ? (windows.add(spec_rows(e, e->spec_window, il, 0), e->kvn,
                                   (uint64_t)m * kHeadDim),
                       true)
                    : (ring_store ||
                       (queue_window(windows, s, e->kvn, e->pos, m), true)));
      }) ||
      !windows.flush(normed))
    return false;
  const ds41_v41_ticket* const attended =
      steps && steps->count != counted ? steps : nullptr;
  /* Beside the attention, which leaves DRAM idle: the experts that the
   * read-ahead takes for this layer (ReadOn::add_layer). */
  const uint32_t guesses = joint ? 0 : route_guesses(d, n);
  if (const ds41_engine* e = d->engine; guesses) {
    const uint32_t experts = e->weights->n_expert;
    const uint64_t sketch = ds41_v41_route_sketch_bytes(experts, kDim);
    if (ds41_v41_guess_routes(
            static_cast<const char*>(e->route_sketches) + il * sketch, d->xn, n,
            f32(d, l->ffn_exp_probs_b),
            e->route_guesses + (uint64_t)il * DS41_V41_ROUTE_GUESSES, guesses,
            experts, kDim, normed))
      return false;
  }

  /* Grouped LoRA output: group g maps head slice g of every token. A TP2
   * rank holds the groups of its heads: it writes their rows of oa packed in
   * its scratch and gathers the full oa, then o_b's output rows likewise. */
  ds41_tp* tp = d->engine->tp;
  const uint32_t groups =
      tp ? DS41_N_OUT_GROUP * ds41_tp_split::kHeads / DS41_N_HEAD
         : DS41_N_OUT_GROUP;
  const uint32_t oa_rows = groups * DS41_N_LORA_O;
  const uint64_t qd = q_dim(d);
  float* oa = tp ? static_cast<float*>(tp_own(d)) : d->oa;
  const ds41_v41_ticket* arrived = nullptr;
  const auto gather_oa = [&](bool half) {
    if (!tp)
      return true;
    constexpr uint64_t kRows = (uint64_t)DS41_N_OUT_GROUP * DS41_N_LORA_O;
    const gufo::distributed::GatherBlock blocks[2] = {
        {.out = d->oa,
         .rows = n,
         .cols0 = ds41_tp_split::kOutputARows,
         .cols1 = kRows - ds41_tp_split::kOutputARows,
         .element_bytes = sizeof(float)},
        mix_block(d)};
    return (mix_rows
                ? tp_queue(d, oa, blocks, &arrived)
                : tp_gather(d, oa, d->oa, n, kRows, ds41_tp_split::kOutputARows,
                            half ? sizeof(uint16_t) : sizeof(float),
                            &arrived)) &&
           fill_exchange(d, arrived, n, {wo_b});
  };
  /* o_b on the full oa (FP16 rows with oa_half), into attn_out. */
  const auto output_b = [&](bool half) {
    float* out = tp ? static_cast<float*>(tp_own(d)) : d->attn_out;
    bool ok;
    if (half) {
      const void* wo_b_dev = dev(d, wo_b);
      ok = wo_b_dev &&
           ds41_v41_dense_f16((int)wo_b->type, wo_b_dev, d->oa, out,
                              (uint32_t)(wo_b->elements / wo_b->dim[0]), n,
                              (uint32_t)wo_b->dim[0], 1, DS41_V41_DENSE_X_HALF,
                              0, tp ? 0 : oa_half_stride(d)) == 0;
    } else {
      ok = linear(d, wo_b, d->oa, out, n, arrived);
    }
    if (!ok || !tp)
      return ok;
    if (!lora_add(d, il, DS41_LORA_ATTN_OUTPUT_B, d->oa, half, out, n))
      return false;
    ok = tp_gather(d, out, d->attn_out, n, kDim, ds41_tp_split::kDimRows,
                   sizeof(float), &arrived) &&
         fill_exchange(d, arrived, n, {l->ffn_gate_shexp, l->ffn_up_shexp},
                       (int)il);
    d->out_chained = ok && arrived && d->mix.n == 0;
    return ok;
  };
  const uint64_t group_bytes = wo_a->bytes / groups;
  const uint8_t* wo_a_dev = (const uint8_t*)dev(d, wo_a);
  if (!wo_a_dev)
    return false;
  /* Small batches take all groups in one matvec launch. */
  if (gemv_rows(wo_a->type, n, d->decode_rows)) {
    const int slices_a =
        gemv_slices(wo_a->type, DS41_N_OUT_GROUP * DS41_N_LORA_O, kGroupDim);
    /* One token's o_a and o_b of one type share a launch. */
    const void* wo_b_dev = dev(d, wo_b);
    if (n == 1 && !tp && wo_b_dev && wo_b->type == wo_a->type &&
        wo_b->dim[0] == oa_rows) {
      const uint32_t b_rows = (uint32_t)(wo_b->elements / wo_b->dim[0]);
      const int rc = ds41_v41_gemv_chain(
          (int)wo_a->type, wo_a_dev, nullptr, 0.0f, d->o, oa, oa_rows,
          kGroupDim, DS41_N_LORA_O, slices_a, wo_b_dev, d->attn_out, b_rows,
          gemv_slices(wo_b->type, (uint32_t)ds41_tensor_full_rows(wo_b),
                      oa_rows),
          nullptr, attended);
      /* The expand that follows also reads this half's mix, an unordered
       * launch that counts no steps: out_chained stays false, so that the
       * expand is an ordinary launch and waits for both. */
      if (rc >= 0)
        return rc == 0;
    }
    if (ds41_v41_gemv((int)wo_a->type, wo_a_dev, d->o, oa, oa_rows, kGroupDim,
                      DS41_N_LORA_O, slices_a, n, qd, oa_rows, attended))
      return false;
    return gather_oa(false) && output_b(false);
  }
  if (n <= 8 && grouped_vec_type(wo_a->type)) {
    if (ds41_mmq_grouped_vec_typed((int)wo_a->type, wo_a_dev, d->o, oa,
                                   DS41_N_LORA_O, (int)n, kGroupDim, groups, 0))
      return false;
    return gather_oa(false) && output_b(false);
  }
  /* Batches take all groups in one launch of the FP16 kernel's grid groups. */
  if (tp && oa_half && n >= kOverlapRows &&
      dense_f16(wo_a->type, DS41_N_LORA_O, kGroupDim, n) &&
      dense_f16(wo_b->type, (uint32_t)(wo_b->elements / wo_b->dim[0]),
                (uint32_t)wo_b->dim[0], n)) {
    const RowShare kept = state_share(d, n);
    return kept.all ? output_overlapped(d, il, wo_a, wo_a_dev, wo_b, groups,
                                        o_half, n)
                    : output_divided(d, il, wo_a, wo_a_dev, wo_b, groups,
                                     o_half, n, kept);
  }
  if (dense_f16(wo_a->type, DS41_N_LORA_O, kGroupDim, n)) {
    if (ds41_v41_dense_f16((int)wo_a->type, wo_a_dev, d->o, oa, DS41_N_LORA_O,
                           n, kGroupDim, groups,
                           (o_half ? DS41_V41_DENSE_X_HALF : 0) |
                               (oa_half ? DS41_V41_DENSE_OUT_HALF : 0),
                           oa_half && !tp ? oa_half_stride(d) : 0,
                           o_half ? o_half_stride(d) : 0))
      return false;
    return gather_oa(oa_half) && output_b(oa_half);
  }
  for (uint32_t g = 0; g < groups; g++) {
    const float* in = d->o + (uint64_t)g * kGroupDim;
    float* out = oa + (uint64_t)g * DS41_N_LORA_O;
    if (n > 1) {
      if (ds41_v41_copy_rows(d->o_group, kGroupDim, in, qd, n, kGroupDim))
        return false;
      in = d->o_group;
      out = d->oa_group;
    }
    if (!linear_raw(wo_a->type, wo_a_dev + g * group_bytes, DS41_N_LORA_O,
                    kGroupDim, in, out, n))
      return false;
    if (n > 1 &&
        ds41_v41_copy_rows(oa + (uint64_t)g * DS41_N_LORA_O, oa_rows,
                           d->oa_group, DS41_N_LORA_O, n, DS41_N_LORA_O))
      return false;
  }
  return gather_oa(false) && output_b(false);
}

/* attention() with the request's update of its output projection. Under TP2,
 * each rank already adds its output-row slice inside output_b /
 * output_overlapped before gathering attn_out. */
bool adapted_attention(ds41_decoder* d, uint32_t il, uint32_t n,
                       const Joint* joint) {
  return attention(d, il, n, joint) &&
         (d->engine->tp ||
          lora_add(
              d, il, DS41_LORA_ATTN_OUTPUT_B, d->oa,
              attention_oa_half(d, &d->engine->weights->layer[il], n, joint),
              d->attn_out, n));
}

/* Batched routed projections on the FP16 matrix cores (ds41_v41_routed_f16). */
bool routed_f16_type(int type) {
  return type == (int)DS41_TENSOR_IQ1_S || type == (int)DS41_TENSOR_IQ1_M ||
         type == (int)DS41_TENSOR_IQ2_XXS || type == (int)DS41_TENSOR_IQ2_XS ||
         type == (int)DS41_TENSOR_IQ2_S || type == (int)DS41_TENSOR_IQ3_XXS ||
         type == (int)DS41_TENSOR_MXFP4 || type == (int)DS41_TENSOR_MXFP4_ROWS;
}

/* Down projections also take IQ3_S and Q2_K (the Unsloth Dynamic builds). */
bool routed_f16_down_type(int type) {
  return routed_f16_type(type) || type == (int)DS41_TENSOR_IQ3_S ||
         type == (int)DS41_TENSOR_Q2_K;
}

/* Routed experts per layer of the loaded build. */
uint32_t n_expert(const ds41_decoder* d) {
  return d->engine->weights->n_expert;
}

/* ds41_v41_routed_plan's rows, bounds and tiles for batches up to cap tokens.
 */
uint64_t routed_plan_ints(uint64_t cap) {
  const uint64_t slots = cap * DS41_N_EXPERT_USED;
  return slots + (DS41_MAX_EXPERT + 1) + (slots / 64 + DS41_MAX_EXPERT);
}

uint64_t expert_block_bytes(uint32_t type) {
  switch (type) {
    case DS41_TENSOR_IQ1_S:
      return 50;
    case DS41_TENSOR_IQ1_M:
      return 56;
    case DS41_TENSOR_IQ2_XXS:
      return 66;
    case DS41_TENSOR_IQ2_XS:
      return 74;
    case DS41_TENSOR_IQ2_S:
      return 82;
    case DS41_TENSOR_Q2_K:
      return 84;
    case DS41_TENSOR_IQ3_XXS:
      return 98;
    case DS41_TENSOR_IQ3_S:
      return 110;
    case DS41_TENSOR_MXFP4:
      return 8 * 17;
    default:
      return 0;
  }
}

/* Bytes of an [m][k] matrix of one of the routed experts' types that the
 * expert GEMVs take, 0 for the others. */
uint64_t expert_bytes_of(int type, uint64_t m, uint64_t k) {
  return type == (int)DS41_TENSOR_MXFP4_ROWS
             ? m * DS41_V41_MXFP4_ROW_BYTES(k)
             : m * k / 256 * expert_block_bytes((uint32_t)type);
}

/* Single-token expert projection through the FP32-activation expert GEMV
 * where it measured faster than mmvq: IQ1 always, IQ2 with one input per slot
 * (down). Returns false to fall back to mmvq. */
bool expert_gemv(int type, const void* w, const int32_t* ids, uint32_t slots,
                 const float* x, bool per_slot, float* y, uint32_t m,
                 uint32_t k, int* status, const void* const* w_table = nullptr,
                 int zero_dropped = 1) {
  const uint64_t expert_bytes = expert_bytes_of(type, m, k);
  const bool iq1 =
      type == (int)DS41_TENSOR_IQ1_S || type == (int)DS41_TENSOR_IQ1_M;
  if (expert_bytes == 0 || (!per_slot && !iq1))
    return false;
  *status = ds41_v41_gemv_experts(type, w, expert_bytes, ids, slots, x,
                                  per_slot ? k : 0, 1, y, m, k, w_table,
                                  zero_dropped);
  return true;
}

/* Decode batches of 2 or more rows take the routed experts through the
 * grouped expert GEMV: each expert's weights are read once for its tokens,
 * with the single-token arithmetic and no host round trip for a plan. */
static_assert(DS41_V41_GEMV_MAX_TOKENS <= DS41_V41_EXPERT_PLAN_COLS &&
              DS41_V41_GEMV_MAX_TOKENS * DS41_N_EXPERT_USED <=
                  DS41_V41_EXPERT_PLAN_SLOTS);

/* x16, when set, is the FFN input as FP16 rows (the dense FP16 kernel takes
 * those as it would round xn). */
/* The shared SwiGLU of rows [first, first + count) from sg and su, m columns
 * of this rank: into `out`, or with `half` as FP16 into this rank's columns of
 * the pair's joined rows there. */
bool shared_swiglu(const ds41_decoder* d, float* out, uint16_t* half,
                   uint32_t first, uint32_t count, uint32_t m) {
  const uint64_t at = (uint64_t)first * m;
  if (!half)
    return ds41_v41_swiglu(d->sg + at, d->su + at, nullptr, out + at, count, m,
                           kSwigluLimit) == 0;
  const ds41_tp* tp = d->engine->tp;
  return ds41_v41_swiglu_half(d->sg + at, d->su + at,
                              half + (uint64_t)first * DS41_N_FF_EXP +
                                  (tp->rank == 0 ? 0 : tp->rows.shared),
                              count, m, DS41_N_FF_EXP, kSwigluLimit) == 0;
}

/* The rank that runs a pass's shared down projections ahead of the exchange of
 * the SwiGLU rows (ds41_tp::shared_down_rank), or -1. One token's experts keep
 * both ranks as busy without it. An adapter's update reads the shared SwiGLU
 * rows on both. */
int shared_down_rank(const ds41_decoder* d, uint32_t n) {
  const ds41_tp* tp = d->engine->tp;
  return tp && n > 1 && n <= kDecodeRows && n <= d->decode_rows && !d->lora &&
                 gemv_type(d->engine->weights->layer[0].ffn_down_shexp->type)
             ? tp->shared_down_rank
             : -1;
}

/* The shared expert's columns that lead a TP2 decode pass's exchange of the
 * SwiGLU rows, of each rank: its SwiGLU rows, or the output rows that the rank
 * with the whole down projection computed for the other. */
struct SharedColumns {
  uint64_t cols[2];
};
SharedColumns shared_columns(const ds41_decoder* d, uint32_t n) {
  const ds41_tp_rows& rows = d->engine->tp->rows;
  const int whole = shared_down_rank(d, n);
  if (whole < 0)
    return {{rows.shared, DS41_N_FF_EXP - rows.shared}};
  return {{whole == 0 ? kDim - rows.down : 0, whole == 1 ? rows.down : 0}};
}

/* The floats that a decode pass's exchange sends of a TP2 rank's SwiGLU rows:
 * the shared expert's, then the routed ones. This rank's rows of the waiting
 * mix follow them. */
uint64_t mid_floats(const ds41_decoder* d, const ds41_layer_weights* l,
                    uint32_t n) {
  return (gufo::distributed::GatherBlockBytes(
              n, shared_columns(d, n).cols[d->engine->tp->rank],
              sizeof(float)) +
          gufo::distributed::GatherBlockBytes((uint64_t)n * DS41_N_EXPERT_USED,
                                              l->ffn_gate_exps->dim[1],
                                              sizeof(float))) /
         sizeof(float);
}

/* `act_only` (a TP2 rank): leaves the SwiGLU rows at the start of the
 * rank's scratch for moe() to gather beside the routed rows, or in the joined
 * FP16 rows `half` (shared_swiglu). `after` (one
 * token): xn and the waiting mix's input are ready at that ticket. */
bool shared_moe(ds41_decoder* d, const ds41_layer_weights* l, uint32_t n,
                const uint16_t* x16, bool act_only = false,
                const std::function<bool()>& beside = nullptr,
                const ds41_v41_ticket* after = nullptr,
                uint16_t* half = nullptr) {
  const ds41_tensor* sg = l->ffn_gate_shexp;
  const ds41_tensor* su = l->ffn_up_shexp;
  /* A TP2 rank's SwiGLU rows land in its scratch; the down projection takes
   * the gathered rows and leaves this rank's output rows in sd. */
  ds41_tp* tp = d->engine->tp;
  /* The rank with the whole down projection sends its output rows instead. */
  const bool whole_down = tp && shared_down_rank(d, n) == (int)tp->rank;
  float* sm = tp && !whole_down ? static_cast<float*>(tp_own(d)) : d->sm;
  const uint32_t k = (uint32_t)sg->dim[0];
  const uint32_t m = (uint32_t)(sg->elements / k);
  if (mix_in_exchange(d, n) && !x16 &&
      !start_mix_rows(d, static_cast<float*>(tp_own(d)) + mid_floats(d, l, n),
                      after))
    return false;
  if (m == 0) {
    /* The other rank computes all rows. The router's launch has seen the
     * waiting mix's input complete. */
  } else if (x16 && dense_f16_pair(sg, su, n, tp != nullptr)) {
    if (!run_dense_f16_pair(d, sg, d->sg, su, d->su, x16, n,
                            DS41_V41_DENSE_X_HALF) ||
        !shared_swiglu(d, sm, half, 0, n, m))
      return false;
  } else if (n <= d->decode_rows && sg->type == su->type &&
             sg->elements == su->elements && gemv_type(sg->type)) {
    /* One token's gate/up and down projection of one type share a launch. */
    const ds41_tensor* down = l->ffn_down_shexp;
    if (n == 1 && !tp && !act_only && down->type == sg->type &&
        down->dim[0] == m && dev(d, down)) {
      const uint32_t down_rows = (uint32_t)(down->elements / m);
      const int rc = ds41_v41_gemv_chain(
          (int)sg->type, dev(d, sg), dev(d, su), kSwigluLimit, d->xn, sm, m, k,
          0, gemv_slices(sg->type, (uint32_t)ds41_tensor_full_rows(sg), k),
          dev(d, down), d->sd, down_rows,
          gemv_slices(down->type, (uint32_t)ds41_tensor_full_rows(down), m),
          nullptr, after);
      if (rc > 0)
        return false;
      if (rc == 0)
        return (!beside || beside()) && start_mix(d, after) &&
               lora_add(d, (uint32_t)(l - d->engine->weights->layer),
                        DS41_LORA_FFN_DOWN_SHEXP, d->sm, false, d->sd, 1);
    }
    if (ds41_v41_gemv_swiglu(
            (int)sg->type, dev(d, sg), dev(d, su), d->xn, sm, m, k,
            kSwigluLimit,
            gemv_slices(sg->type, (uint32_t)ds41_tensor_full_rows(sg), k), n,
            after))
      return false;
  } else if (!linear_pair(d, sg, d->sg, su, d->su, d->xn, n) ||
             !shared_swiglu(d, sm, half, 0, n, m)) {
    return false;
  }
  if (whole_down) {
    const ds41_weights* w = d->engine->weights;
    const ds41_tensor* own = l->ffn_down_shexp;
    const ds41_tensor* peer = &w->shared_down_peer[l - w->layer];
    if (own->type != peer->type ||
        ds41_v41_gemv_pair(
            (int)own->type, dev(d, peer), static_cast<float*>(tp_own(d)),
            (uint32_t)peer->dim[1], dev(d, own), d->sd, (uint32_t)own->dim[1],
            sm, m, gemv_slices(own->type, kDim, m), n))
      return false;
  }
  if ((beside && !beside()) || (!mix_in_exchange(d, n) && !start_mix(d, after)))
    return false;
  if (act_only)
    return true;
  if (tp && !tp_gather(d, sm, d->sm, n, DS41_N_FF_EXP, tp->rows.shared,
                       sizeof(float)))
    return false;
  return linear(d, l->ffn_down_shexp, d->sm, d->sd, n) &&
         lora_add(d, (uint32_t)(l - d->engine->weights->layer),
                  DS41_LORA_FFN_DOWN_SHEXP, d->sm, false, d->sd, n);
}

/* The shared expert's SwiGLU of rows [first, first + count) of a TP2 prefill
 * pass, from their FP16 input rows into this rank's scratch, as shared_moe
 * computes them: a row's values do not depend on the rows beside it. */
bool shared_act_rows(ds41_decoder* d, const ds41_layer_weights* l,
                     const uint16_t* x16, uint32_t first, uint32_t count,
                     uint16_t* half) {
  const ds41_tensor* sg = l->ffn_gate_shexp;
  const ds41_tensor* su = l->ffn_up_shexp;
  const uint32_t k = (uint32_t)sg->dim[0];
  const uint32_t m = (uint32_t)(sg->elements / k);
  if (m == 0 || count == 0)
    return true;
  const uint64_t at = (uint64_t)first * m;
  return run_dense_f16_pair(d, sg, d->sg + at, su, d->su + at,
                            x16 + (uint64_t)first * k, count,
                            DS41_V41_DENSE_X_HALF) &&
         shared_swiglu(d, static_cast<float*>(tp_own(d)), half, first, count,
                       m);
}

/* Enqueues the next layer's router on this layer's FFN input (one layer
 * stale) and records the prediction; the store's thread turns the landed
 * ids into a background read the next layer's prepare adopts, skipping the
 * experts the batch does not route. Called from the read overlap, where the
 * extra matvec hides in the read stall. Prompt batches predict once any
 * layer of the same evaluation has waited on reads, including the prompt's
 * decoder replay: their layers then keep missing, and a stale prediction's
 * extra reads still arrive before they are needed. Decode and verification
 * batches use predict_decode. A model whose experts stay cached never pays
 * for the extra router pass. */
/* Router logits of layer il (the narrowed BF16 copy when there is one). */
bool router_logits(ds41_decoder* d, uint32_t il, uint32_t n,
                   const float* x = nullptr) {
  const ds41_weights* w = d->engine->weights;
  if (!x)
    x = d->xn;
  if (!w->router_bf16)
    return linear(d, w->layer[il].ffn_gate_inp, x, d->router, n);
  return linear_raw(DS41_TENSOR_BF16,
                    w->router_bf16 + (uint64_t)il * n_expert(d) * DS41_N_EMBD,
                    n_expert(d), DS41_N_EMBD, x, d->router, n, d->decode_rows);
}

/* Estimates layer il + 1's FFN input for n decode rows in next_x before this
 * layer's FFN and the next attention have run: the state after this layer's
 * attention, normed with that FFN's norm. With `mix` the state is collapsed
 * with the pre-mix the next layer computes from it (that layer's FFN uses its
 * attention's pre-mix), otherwise with this layer's. */
bool next_ffn_input(ds41_decoder* d, uint32_t il, uint32_t n, bool mix,
                    hipStream_t stream = nullptr) {
  const ds41_layer_weights* nl = &d->engine->weights->layer[il + 1];
  const float* pre = d->ffn_pre;
  if (mix) {
    const uint64_t rows = DS41_DECODER_MAX_JOINT;
    float* mixes = d->next_mix;
    float* out = mixes + rows * kMixes;
    float* post = out + rows * kHc;
    if (ds41_v41_hc_mix(f32(d, nl->hc_attn_fn), d->h2,
                        f32(d, nl->hc_attn_scale), f32(d, nl->hc_attn_base),
                        mixes, out, post, post + rows * kHc, kHc, kDim,
                        DS41_RMS_EPS, DS41_N_HC_SINKHORN_ITER, DS41_HC_EPS, n,
                        stream, 0))
      return false;
    pre = out;
  }
  return ds41_v41_hc_collapse_norm(d->h2, pre, f32(d, nl->ffn_norm), d->next_x,
                                   kHc, kDim, DS41_RMS_EPS, n, stream) == 0;
}

/* Trace mode: route the next kTraceLeads layers on this layer's FFN input
 * (x: n rows of it; the whole input when null), and a decode batch's next
 * layer on next_ffn_input's estimates. */
bool trace_predict(ds41_decoder* d, uint32_t il, uint32_t n,
                   const float* x = nullptr) {
  const uint64_t span = (uint64_t)kTraceRows * kTraceK;
  for (uint32_t i = 0; !x && n <= DS41_DECODER_MAX_JOINT && i < kTraceInputs &&
                       il + 1 < DS41_N_LAYER;
       ++i) {
    const uint32_t slot = kTraceLeads + i;
    int32_t* host =
        d->trace_pinned + ((uint64_t)(il + 1) * kTraceSlots + slot) * span;
    if (!next_ffn_input(d, il, n, i == 1) ||
        !router_logits(d, il + 1, n, d->next_x) ||
        ds41_v41_route(
            d->router,
            f32(d, d->engine->weights->layer[il + 1].ffn_exp_probs_b),
            d->trace_ids + slot * span, d->trace_w + slot * span, n_expert(d),
            kTraceK, DS41_EXPERT_WEIGHT_SCALE, n, nullptr, 0) ||
        hipMemcpyAsync(host, d->trace_ids + slot * span,
                       (size_t)n * kTraceK * sizeof(int32_t),
                       hipMemcpyDeviceToHost, nullptr) != hipSuccess)
      return false;
    d->trace_rows[il + 1][slot] = n;
  }
  for (uint32_t lead = 1; lead <= kTraceLeads; ++lead) {
    const uint32_t tl = il + lead;
    if (tl >= DS41_N_LAYER)
      break;
    const ds41_layer_weights* nl = &d->engine->weights->layer[tl];
    if (!nl->ffn_exp_probs_b)
      continue;
    int32_t* dev_ids = d->trace_ids + (lead - 1) * span;
    int32_t* host =
        d->trace_pinned + ((uint64_t)tl * kTraceSlots + (lead - 1)) * span;
    if (!router_logits(d, tl, n, x) ||
        ds41_v41_route(d->router, f32(d, nl->ffn_exp_probs_b), dev_ids,
                       d->trace_w + (lead - 1) * span, n_expert(d), kTraceK,
                       DS41_EXPERT_WEIGHT_SCALE, n, nullptr, 0) ||
        hipMemcpyAsync(host, dev_ids, (size_t)n * kTraceK * sizeof(int32_t),
                       hipMemcpyDeviceToHost, nullptr) != hipSuccess)
      return false;
    d->trace_rows[tl][lead - 1] = n;
  }
  return true;
}

/* Routes a decode batch's next layer on next_ffn_input's estimate and hands
 * the routes to the store, while this layer's missed experts are read and the
 * GPU has little else to run: on every layer the pass costs 4.5% of decode,
 * more than its reads save. It runs on router_stream behind this layer's
 * router, which has waited for the state it reads (moe's side_router); the
 * null stream waits for it before that state is overwritten
 * (join_prediction). */
void predict_decode(ds41_decoder* d, uint32_t il, uint32_t n) {
  const ds41_weights* w = d->engine->weights;
  const uint32_t target = il + 1;
  if (!ds41_expert_store_decode_prefetch(d->engine->expert_store) ||
      !d->next_x || d->tracing || !d->pred_ok || !d->router_stream ||
      !w->router_bf16 || d->engine->tp || target >= d->pass_end ||
      n > DS41_DECODER_MAX_JOINT || n > d->decode_rows)
    return;
  const uint32_t used = DS41_N_EXPERT_USED;
  int32_t* ids = d->pred_pinned + (size_t)target * d->capacity * used;
  if (next_ffn_input(d, il, n, true, d->router_stream) &&
      ds41_v41_router_bf16_route(
          w->router_bf16 + (uint64_t)target * n_expert(d) * DS41_N_EMBD,
          d->next_x, d->next_router, f32(d, w->layer[target].ffn_exp_probs_b),
          d->pred_ids, d->pred_w, n_expert(d), DS41_N_EMBD, used,
          DS41_EXPERT_WEIGHT_SCALE, n, d->router_stream, nullptr, 0) == 0 &&
      hipMemcpyAsync(ids, d->pred_ids, (size_t)n * used * sizeof(int32_t),
                     hipMemcpyDeviceToHost, d->router_stream) == hipSuccess &&
      hipEventRecord(d->pred_events[target], d->router_stream) == hipSuccess) {
    d->state_read = d->pred_events[target];
    (void)ds41_expert_store_predict(d->engine->expert_store, target,
                                    d->pred_events[target], ids, n * used,
                                    false, true);
  } else {
    d->pred_ok = false;
    // Whatever launched may still read the state.
    (void)hipStreamSynchronize(d->router_stream);
  }
}

/* Makes the null stream's next launches, which overwrite the state, wait for
 * predict_decode's, if any. */
bool join_prediction(ds41_decoder* d) {
  const hipEvent_t read = std::exchange(d->state_read, nullptr);
  return !read || hipStreamWaitEvent(nullptr, read, 0) == hipSuccess;
}

/* Routes layer `target` on xn and records the prediction with the store. */
void predict_layer(ds41_decoder* d, uint32_t target, uint32_t n,
                   uint32_t first = 0) {
  const ds41_weights* w = d->engine->weights;
  const ds41_layer_weights* nl = &w->layer[target];
  const uint32_t used = DS41_N_EXPERT_USED;
  const uint64_t rows = (uint64_t)d->capacity * DS41_N_EXPERT_USED;
  int32_t* ids = d->pred_pinned + (size_t)target * rows;
  const bool routed =
      router_logits(d, target, n, d->xn + (uint64_t)first * kDim) &&
      ds41_v41_route(d->router, f32(d, nl->ffn_exp_probs_b), d->pred_ids,
                     d->pred_w, n_expert(d), used, DS41_EXPERT_WEIGHT_SCALE, n,
                     nullptr, 0) == 0;
  if (!routed ||
      hipMemcpyAsync(ids, d->pred_ids, (size_t)n * used * sizeof(int32_t),
                     hipMemcpyDeviceToHost, nullptr) != hipSuccess ||
      hipEventRecord(d->pred_events[target], nullptr) != hipSuccess)
    d->pred_ok = false;
  else
    (void)ds41_expert_store_predict(d->engine->expert_store, target,
                                    d->pred_events[target], ids, n * used,
                                    n >= kPrefillPredictTokens);
}

/* A prompt batch's next layer, routed on this layer's FFN input. */
void predict_next_layer(ds41_decoder* d, uint32_t il, uint32_t n) {
  if (d->tracing || !d->engine->expert_store || !d->pred_ok ||
      il + 1 >= d->pass_end || n <= DS41_DECODER_MAX_JOINT)
    return;
  /* A divided pass has the input of this rank's rows, whose experts are nearly
   * all of the pass's. */
  const RowShare mine = state_share(d, n);
  predict_layer(d, il + 1, mine.count, mine.first);
}

/* A prompt batch's first layer has no layer before it to predict its
 * experts: route it on the embedding, normed with its FFN norm, so its
 * reads run during its attention. xn is free once the streams are copied. */
bool predict_first_layer(ds41_decoder* d, uint32_t n) {
  if (d->tracing || !d->engine->expert_store || !d->pred_ok ||
      n < kPrefillPredictTokens)
    return true;
  const ds41_layer_weights* l = &d->engine->weights->layer[0];
  if (!l->ffn_exp_probs_b)
    return true;
  if (ds41_v41_rms_norm(d->xn, f32(d, l->ffn_norm), d->xn, n, kDim,
                        DS41_RMS_EPS))
    return false;
  ds41_expert_store_expect(d->engine->expert_store, 0);
  predict_layer(d, 0, n);
  return true;
}

/* Whether selections take the head's sketch in place of its logits. */
bool head_screened(const ds41_decoder* d) {
  return d->engine->head_sketch && !d->lora;
}

/* The weights of the matvecs to come for n rows, in launch order
 * (ds41_v41_read_on). */
struct ReadOn {
  const ds41_decoder* d;
  uint32_t n;
  ds41_v41_read_on_list list{};

  /* A pair's shared down projection follows the routed gate and up. Those of
   * several tokens run long enough for the read-ahead launched behind them to
   * bring it; the one before would wait for them to end, and keep that one from
   * the routed down projection. */
  bool down_follows() const { return d->engine->tp && n > 1; }
  /* That projection's rows on this rank, unless one computes all of them. */
  void add_shared_down(const ds41_layer_weights* l) {
    if (shared_down_rank(d, n) < 0)
      add(l->ffn_down_shexp);
  }

  /* Null weights: bytes that a matvec reads and this does not. */
  void add_bytes(const void* weights, uint64_t bytes,
                 const void* up = nullptr) {
    list.next[list.count++] = {.w = weights,
                               .up = up,
                               .table = nullptr,
                               .up_table = nullptr,
                               .ids = nullptr,
                               .bytes = bytes,
                               .slots = 1};
  }
  void add(const ds41_tensor* t, const ds41_tensor* up = nullptr) {
    // Other types take kernels the meter does not count.
    if (t->bytes && gemv_type(t->type))
      add_bytes(dev(d, t), t->bytes, up ? dev(d, up) : nullptr);
  }
  /* Layer il up to its shared down projection, for the tokens from `pos`. The
   * routed experts are not known yet: a pair reads the likeliest. */
  void add_layer(uint32_t il, uint32_t pos) {
    const ds41_weights* w = d->engine->weights;
    const ds41_layer_weights* l = &w->layer[il];
    if (ds41_layer_engram_slot(il) >= 0) {
      const ds41_tensor* kv = l->engram_kv;
      if (!engram_in_parts(d, kv, 1))
        add(kv);
      else
        for (uint32_t i = 0; i < kEngramParts; i++)
          add_bytes(engram_part(d, kv, i), kv->bytes / kEngramParts / 2);
    }
    if (const uint32_t rows = divided_input_rows(d, l, n)) {
      const uint64_t row = l->attn_q_a->bytes / DS41_N_LORA_Q,
                     rank = d->engine->tp->rank;
      add_bytes(static_cast<const uint8_t*>(dev(d, l->attn_q_a)) +
                    ds41_tp_first(ds41_tp_split::kInputRows, rank) * row,
                rows * row);
      if (rank != 0)
        add(l->attn_kv);
    } else {
      add(l->attn_q_a);
      add(l->attn_kv);
    }
    const uint32_t ratio = ds41_layer_compress_ratio(il);
    const bool index_source = ratio && ds41_layer_is_index_source(il);
    if (index_source) {
      add(l->indexer_attn_q_b);
      add(l->indexer_proj);
    }
    if (ratio && ds41_layer_is_kv_source(il)) {
      add(l->attn_compressor_kv);
      if (ratio > 1)
        add(l->attn_compressor_gate);
      if (index_source && (pos + n) / ratio != pos / ratio)
        add(l->indexer_attn_k);
    }
    // It follows the small matvecs of the compressor and the indexer.
    add(l->attn_q_b);
    add(l->attn_output_a);
    add(l->attn_output_b);
    if (const void* sketch = router_sketch(d, il, n)) {
      add_bytes(sketch, ds41_v41_router_sketch_read(w->n_expert));
    } else if (w->router_bf16) {
      const uint64_t floats = (uint64_t)w->n_expert * DS41_N_EMBD;
      add_bytes(w->router_bf16 + il * floats, floats * sizeof(uint16_t));
    }
    add(l->ffn_gate_shexp, l->ffn_up_shexp);
    if (const int whole = shared_down_rank(d, n);
        whole >= 0 && whole == (int)d->engine->tp->rank) {
      add(&w->shared_down_peer[il]);
      add(l->ffn_down_shexp);
    }
    if (const ds41_engine* e = d->engine; e->tp) {
      const uint64_t bytes =
          expert_bytes_of((int)l->ffn_gate_exps->type, l->ffn_gate_exps->dim[1],
                          l->ffn_gate_exps->dim[0]);
      /* A rank with an expert store finds them where the layer's last pass
       * did. */
      const void* const* tables[2] = {};
      if (e->expert_store)
        for (uint32_t p = 0; p < 2; p++)
          tables[p] = ds41_expert_store_last_table(e->expert_store, il, p);
      const uint32_t guesses =
          e->expert_store && !tables[0] ? 0 : route_guesses(d, n);
      if (guesses)
        list.next[list.count++] = {
            .w = e->expert_store ? nullptr : dev(d, l->ffn_gate_exps),
            .up = e->expert_store ? nullptr : dev(d, l->ffn_up_exps),
            .table = tables[0],
            .up_table = tables[1],
            .ids = e->route_guesses + (uint64_t)il * DS41_V41_ROUTE_GUESSES,
            .bytes = bytes,
            .slots = guesses};
      add_bytes(nullptr, 2 * (n * DS41_N_EXPERT_USED - guesses) * bytes);
    }
    if (!down_follows())
      add_shared_down(l);
  }
  bool launch() const { return ds41_v41_read_on(&list) == 0; }
};

/* Once a pass's routed gate and up are launched: brings the weights of the
 * matvecs after them into the last level cache ahead of each (this layer's
 * routed down projection, then the next layer with its shared expert, or the
 * head), so that DRAM stays busy through the small kernels and exchanges
 * between them. */
bool read_on(ds41_decoder* d, uint32_t il, uint32_t n, const void* down_exps) {
  const ds41_engine* e = d->engine;
  const ds41_layer_weights* l = &e->weights->layer[il];
  const bool tp = e->tp != nullptr;
  const uint32_t slots = n * DS41_N_EXPERT_USED;
  ReadOn on{d, n};
  /* For one token of a pair it is too late to read much of the shared down
   * projection: the layer before did, or for the first layer the pass before
   * (read_on_pass). One host takes the shared expert whole, ahead of them. */
  const bool first = il == 0 && !std::exchange(d->passes_read_on, false);
  if (tp && (first || on.down_follows()))
    on.add_shared_down(l);
  else if (tp && gemv_type(l->ffn_down_shexp->type))
    on.add_bytes(nullptr, l->ffn_down_shexp->bytes);
  const ds41_tensor* down = l->ffn_down_exps;
  const bool streamed = e->expert_store != nullptr;
  on.list.next[on.list.count++] = {
      .w = streamed ? nullptr : down_exps,
      .up = nullptr,
      .table = streamed ? static_cast<const void* const*>(down_exps) : nullptr,
      .up_table = nullptr,
      .ids =
          n == 1 ? d->route_ids : ds41_v41_plan_experts(d->expert_plan, slots),
      .bytes = expert_bytes_of((int)down->type, down->dim[1], down->dim[0]),
      .slots = slots};
  if (il + 1 < DS41_N_LAYER) {
    on.add_layer(il + 1, d->pos);
  } else if (d->draws && head_screened(d)) {
    const ds41_tensor* head = e->weights->output;
    uint64_t bytes = 0;
    const void* codes = ds41_v41_head_sketch_codes(
        e->head_sketch, (uint32_t)(head->elements / head->dim[0]), &bytes);
    on.add_bytes(codes, bytes);
  } else {
    on.add(e->weights->output);
  }
  return on.launch();
}

/* The first layer of the next pass, whose tokens the host does not have yet,
 * taken to be one: more only read more of its experts. */
bool read_on_pass(ds41_decoder* d, uint32_t pos) {
  d->passes_read_on = true;
  ReadOn on{d, 1};
  on.add_layer(0, pos);
  return on.launch();
}

bool moe(ds41_decoder* d, uint32_t il, uint32_t n) {
  const ds41_weights* w = d->engine->weights;
  const ds41_layer_weights* l = &w->layer[il];
  const int used = (int)DS41_N_EXPERT_USED;
  const int gate_type = (int)l->ffn_gate_exps->type;
  const int up_type = (int)l->ffn_up_exps->type;
  const int down_type = (int)l->ffn_down_exps->type;
  const int rows = (int)n * used;
  /* A TP2 rank computes its rows of every expert: ff of the intermediate
   * rows (gate, up) and dim_out of the output rows (down). Its SwiGLU rows
   * land packed in its scratch (mid, or mid16_own as FP16) and the pair
   * gathers the full rows into mid6 or mid16 before the down projection; an
   * overlapped pass writes them into mid16 directly. */
  ds41_tp* tp = d->engine->tp;
  const uint32_t ff = (uint32_t)l->ffn_gate_exps->dim[1];
  const uint32_t dim_out = (uint32_t)l->ffn_down_exps->dim[1];
  /* The shared expert's SwiGLU rows lead the scratch; the routed rows
   * follow, so one exchange gathers both. */
  const uint64_t mid_offset =
      tp ? gufo::distributed::GatherBlockBytes(
               n, shared_columns(d, n).cols[tp->rank], sizeof(float))
         : 0;
  float* mid =
      tp ? reinterpret_cast<float*>(static_cast<char*>(tp_own(d)) + mid_offset)
         : d->mid6;
  /* Small batches take gate, up and SwiGLU in one pass when gate and up share
   * a type (the IQ2 types too: the pair runs as fast as two mmvq launches;
   * MXFP4's is 5% slower, but the streamed store's read overlap needs it). */
  const bool fused_pair = gate_type == up_type && routed_f16_type(gate_type);
  const bool grouped = n > 1 && n <= d->decode_rows &&
                       expert_bytes_of(gate_type, ff, kDim) &&
                       expert_bytes_of(up_type, ff, kDim) &&
                       expert_bytes_of(down_type, dim_out, DS41_N_FF_EXP);
  const bool small = n == 1 || grouped;
  const bool fused_router = w->router_bf16 && n <= d->decode_rows &&
                            n <= DS41_V41_ROUTER_FUSED_MAX_TOKENS &&
                            d->image_runs.empty();
  /* A decode batch routes beside the shared expert, which reads the same
   * input. With the expert store it does so on router_stream, which records
   * routes_ready for the store's host thread; nothing on the null stream reads
   * the routes before the host has seen them land. With resident experts the
   * router launches unordered after the shared expert's first kernel. The last
   * layer's dropped rows and the trace need the routes in stream order. */
  const bool beside = fused_router && small && !tp && !d->tracing &&
                      !(il + 1 == DS41_N_LAYER && d->last_ffn_rows < n);
  const bool side_router =
      beside && d->router_stream && d->routes_ready && d->engine->expert_store;
  const bool beside_router =
      beside && !d->engine->expert_store && d->route_ticket.done;
  const ds41_v41_ticket ready = std::exchange(d->ffn_ready, {});
  /* A pair's router and shared expert wait for the expand alone, not for the
   * launch ahead of it to retire, and its routes and plan for each other the
   * same way. Every other path's first launch is an ordinary one. */
  const ds41_v41_ticket* const input =
      tp && fused_router && small && !d->tracing && ready.done &&
              !(il + 1 == DS41_N_LAYER && d->last_ffn_rows < n)
          ? &ready
          : nullptr;
  /* Ranked rows for the store, written beside the routes by the same kernel
   * (routes and weights unchanged); not when image rows reroute or the last
   * layer drops rows after routing, which the ranked rows would not see. */
  int32_t* ranked = d->engine->expert_store && d->ranked_routes &&
                            n <= kRankedRows && d->image_runs.empty() &&
                            !(il + 1 == DS41_N_LAYER && d->last_ffn_rows < n)
                        ? d->ranked_routes
                        : nullptr;
  /* Where the shared expert runs while the store reads the routes, it reads
   * them from host memory. */
  const gufo::expert_stream::LandingRoutes* landing = nullptr;
  if (ranked && fused_router && small && d->landed_routes) {
    ranked = d->landed_routes;
    d->landing.whole += n;
    d->landing.stream = side_router ? d->router_stream : nullptr;
    landing = &d->landing;
  }
  const uint32_t ranks = ranked ? kRankedWidth : 0;
  const bool f16_gate =
      !small && gate_type == up_type && routed_f16_type(gate_type);
  /* A divided pass routes its own rows, while the FP16 rows that the state
   * pass left of them cross the link; the routes follow. */
  const RowShare mine = state_share(d, n);
  /* The shared expert's gate and up take this rank's rows while the peer's
   * cross, and then the peer's while the routes do. A streaming rank keeps
   * them behind its routes, which its host waits for. */
  const bool shared_beside =
      !mine.all && f16_gate && !d->engine->expert_store &&
      dense_f16_pair(l->ffn_gate_shexp, l->ffn_up_shexp, n, true);
  const bool f16_down = !small && routed_f16_down_type(down_type);
  /* A TP2 prefill pass sends the shared SwiGLU rows while the routed gate
   * and up run, and the routed rows while the shared down projection runs.
   * Whether a rank streams its experts must not change this: one may while
   * its peer holds them all, and both make the same exchanges. A layer whose
   * routed down projection an adapter updates gathers them at once instead:
   * the update sums each token's rows (AddSum), which the parts below hold in
   * the plan's expert order. */
  const bool overlap = tp && n >= kOverlapRows && f16_gate && f16_down &&
                       !lora_updates(d, il, DS41_LORA_FFN_DOWN_EXPS);
  /* Its shared rows cross as FP16 when the down projection, their only
   * reader, would round them to it; an adapter's update reads them as FP32, as
   * on one GPU. Both ranks decide by the whole tensor. */
  uint16_t* const sm16 =
      overlap && !lora_updates(d, il, DS41_LORA_FFN_DOWN_SHEXP) &&
              dense_f16(l->ffn_down_shexp->type, kDim, DS41_N_FF_EXP, n)
          ? reinterpret_cast<uint16_t*>(d->sm)
          : nullptr;
  gufo::distributed::StartedRows inputs;
  if (!mine.all) {
    auto* x16 = d->xn_half ? const_cast<uint16_t*>(d->xn_half)
                           : reinterpret_cast<uint16_t*>(d->g6);
    const uint64_t at = (uint64_t)mine.first * kDim;
    const gufo::distributed::RowArray array{x16, kDim * sizeof(uint16_t)};
    if ((!d->xn_half &&
         ds41_v41_to_half(d->xn + at, x16 + at, (uint64_t)mine.count * kDim)) ||
        !gufo::distributed::StartRows(*tp->communicator, {&array, 1}, n,
                                      mine.split, nullptr, &inputs, &tp->error))
      return false;
  }
  if (fused_router) {
    hipStream_t stream = side_router ? d->router_stream : nullptr;
    if (side_router &&
        (hipEventRecord(d->router_start, nullptr) != hipSuccess ||
         hipStreamWaitEvent(stream, d->router_start, 0) != hipSuccess))
      return false;
    ds41_v41_ticket* const ticket =
        beside_router || input ? &d->route_ticket : nullptr;
    const auto route = [&] {
      return ds41_v41_router_bf16_route(
                 w->router_bf16 + (uint64_t)il * n_expert(d) * DS41_N_EMBD,
                 d->xn, d->router, f32(d, l->ffn_exp_probs_b), d->route_ids,
                 d->route_w, n_expert(d), DS41_N_EMBD, used,
                 DS41_EXPERT_WEIGHT_SCALE, n, stream, ranked, ranks, ticket,
                 input, landing ? landing->count : nullptr,
                 router_sketch(d, il, n)) == 0 &&
             (!ticket || !grouped ||
              ds41_v41_expert_plan(d->route_ids, (uint32_t)rows, d->expert_plan,
                                   ticket) == 0);
    };
    if (beside_router ? !shared_moe(d, l, n, nullptr, false, route) : !route())
      return false;
    if (side_router && !landing &&
        hipEventRecord(d->routes_ready, stream) != hipSuccess)
      return false;
  } else {
    const uint64_t at = (uint64_t)mine.first * used;
    if (!router_logits(d, il, mine.count,
                       d->xn + (uint64_t)mine.first * kDim) ||
        ds41_v41_route(d->router, f32(d, l->ffn_exp_probs_b), d->route_ids + at,
                       d->route_w + at, n_expert(d), used,
                       DS41_EXPERT_WEIGHT_SCALE, mine.count, ranked, ranks))
      return false;
  }
  /* Image positions select with the image bias (the gate's bias_vl). */
  for (const auto& [first, end] : d->image_runs) {
    /* This layer's rows are the positions from d->pos. */
    const uint32_t row0 = d->pos + mine.first;
    const uint32_t lo = std::max(first, row0),
                   hi = std::min(end, row0 + mine.count);
    if (lo >= hi)
      continue;
    const uint64_t r = lo - d->pos;
    if (ds41_v41_route(d->router + (uint64_t)(lo - row0) * n_expert(d),
                       d->engine->image_bias + (uint64_t)il * n_expert(d),
                       d->route_ids + r * used, d->route_w + r * used,
                       n_expert(d), used, DS41_EXPERT_WEIGHT_SCALE, hi - lo,
                       nullptr, 0))
      return false;
  }
  if (!mine.all) {
    /* A route row takes 24 bytes: pairs of them make whole vectors. */
    static_assert(2 * DS41_N_EXPERT_USED * sizeof(float) % 16 == 0);
    const size_t pair_bytes = 2 * (size_t)used * sizeof(float);
    const gufo::distributed::RowArray routes[2] = {{d->route_ids, pair_bytes},
                                                   {d->route_w, pair_bytes}};
    gufo::distributed::StartedRows routed;
    if (!gufo::distributed::StartRows(*tp->communicator, routes, (n + 1) / 2,
                                      mine.split / 2, nullptr, &routed,
                                      &tp->error))
      return false;
    const auto* x16 =
        d->xn_half ? d->xn_half : reinterpret_cast<const uint16_t*>(d->g6);
    if (shared_beside &&
        !shared_act_rows(d, l, x16, mine.first, mine.count, sm16))
      return false;
    gufo::distributed::FinishRows(inputs, nullptr);
    if (shared_beside &&
        !shared_act_rows(d, l, x16, mine.first ? 0 : mine.split, n - mine.count,
                         sm16))
      return false;
    gufo::distributed::FinishRows(routed, nullptr);
  }
  /* Rows whose last-layer output nothing reads skip their routed experts:
   * a dropped route reads and computes nothing. */
  if (il + 1 == DS41_N_LAYER && d->last_ffn_rows < n &&
      hipMemsetAsync(d->route_ids, 0xFF,
                     (uint64_t)(n - d->last_ffn_rows) * used * sizeof(int32_t),
                     nullptr) != hipSuccess)
    return false;
  if (d->tracing && n <= kTraceRows && !trace_predict(d, il, n))
    return false;
  /* The replayed rows of a prompt's last batch are its last trace_tail rows. */
  if (d->tracing && n > kTraceRows && d->trace_tail &&
      il + 1 == DS41_FIRST_DECODER_LAYER &&
      !trace_predict(d, il, d->trace_tail,
                     d->xn + (uint64_t)(n - d->trace_tail) * kDim))
    return false;
  /* FP16 copies of the input (unless the state pass left one) and of the
   * SwiGLU rows, in the buffers the unfused path uses for the gate and up
   * rows. The routed FP16 gate/up
   * and the shared expert's dense projections share the input copy. */
  const uint16_t* x16 =
      d->xn_half ? d->xn_half : reinterpret_cast<const uint16_t*>(d->g6);
  auto* mid16 = reinterpret_cast<uint16_t*>(d->u6);
  auto* mid16_own = tp ? reinterpret_cast<uint16_t*>(mid) : mid16;
  bool mid_half = false;
  if (f16_gate && !d->xn_half && mine.all &&
      ds41_v41_to_half(d->xn, reinterpret_cast<uint16_t*>(d->g6),
                       (uint64_t)n * kDim))
    return false;
  const uint16_t* shared_x16 = f16_gate ? x16 : nullptr;
  const size_t sm_bytes = sm16 ? sizeof(uint16_t) : sizeof(float);
  /* The shared rows leave in two parts when an uneven split makes them
   * larger than one exchange. */
  gufo::distributed::StartedGather sm_gather[2];
  const uint32_t sm_parts =
      overlap && gufo::distributed::GatherBlockBytes(
                     n, tp->rows.widest_shared(), sm_bytes) >
                     tp->communicator->MaxPartialBytes()
          ? 2
          : 1;
  const auto start_shared_gather = [&] {
    const uint32_t cols = (uint32_t)(l->ffn_gate_shexp->dim[1]);
    for (uint32_t i = 0; i < sm_parts; i++) {
      const uint64_t r = (uint64_t)n * i / sm_parts;
      const uint64_t end = (uint64_t)n * (i + 1) / sm_parts;
      if (!gufo::distributed::StartGather(
              *tp->communicator,
              sm16 ? nullptr : static_cast<const float*>(tp_own(d)) + r * cols,
              {.out = reinterpret_cast<char*>(d->sm) +
                      r * DS41_N_FF_EXP * sm_bytes,
               .rows = end - r,
               .cols0 = tp->rows.shared,
               .cols1 = DS41_N_FF_EXP - tp->rows.shared,
               .element_bytes = sm_bytes},
              nullptr, &sm_gather[i], &tp->error))
        return false;
    }
    return true;
  };
  const void* gate = nullptr;
  const void* up = nullptr;
  const void* down = nullptr;
  /* While the store streams the missing experts, the shared expert and the
   * resident routed experts compute; the read rows complete the batch after
   * the reads. */
  struct StreamWork {
    ds41_decoder* d;
    const ds41_layer_weights* layer;
    uint32_t il, n, rows, used;
    int gate_type;
    int32_t* plan_hit;
    bool fused;
    bool small;  // a decode-sized batch keeps the grouped-GEMV split below
    bool f16;    // the batched FP16 pair path: its kernels take device plans
    const uint16_t* x16;
    uint16_t* mid16 = nullptr;
    int down_type = 0;
    bool gate_up_done = false;
    bool down_done = false;
    bool shared_done = false;
    bool side_router = false;
    ds41_expert_overlap info{};
  };
  StreamWork work{d,
                  l,
                  il,
                  n,
                  (uint32_t)rows,
                  (uint32_t)used,
                  gate_type,
                  d->expert_plan_split[0],
                  fused_pair,
                  small,
                  f16_gate && f16_down,
                  shared_x16,
                  f16_gate ? reinterpret_cast<uint16_t*>(d->u6) : nullptr,
                  down_type};
  work.shared_done = beside_router;
  work.side_router = side_router;
  const auto streamed_overlap = [](void* context,
                                   const ds41_expert_overlap* info) {
    StreamWork& w = *static_cast<StreamWork*>(context);
    if (!w.shared_done && !shared_moe(w.d, w.layer, w.n, w.x16))
      return false;
    if (w.side_router && info && info->miss_rows)
      predict_decode(w.d, w.il, w.n);
    /* A layer that read only a few of its rows (a cache holding nearly
     * every expert) predicts nothing worth a router pass: the prediction's
     * reads of experts the next layer does not route cost more than the
     * rare misses it would hide. */
    if (!info || (uint64_t)info->miss_rows * kPredictMissShare >= info->rows)
      predict_next_layer(w.d, w.il, w.n);
    /* A TP2 rank's down projection needs the gathered SwiGLU rows, and both
     * ranks must gather in one order whatever their caches hold: the routed
     * rows all run after the reads. */
    if (w.d->engine->tp)
      return true;
    if (!info || !info->hit_ids || info->miss_rows == 0 ||
        info->miss_rows == info->rows || !w.fused || !(w.f16 || w.small))
      return true;
    w.info = *info;
    w.gate_up_done = true;
    const uint64_t expert_bytes =
        expert_bytes_of(w.gate_type, DS41_N_FF_EXP, kDim);
    if (w.f16) {
      /* The resident experts' gate+up and down run while the reads stream:
       * the plan and launches go into the routed plan buffer the batch's own
       * kernels use, stream-ordered after this callback's work. */
      int32_t* plan_rows = w.d->routed_plan;
      int32_t* plan_bounds = plan_rows + w.rows;
      int32_t* plan_tiles = plan_bounds + n_expert(w.d) + 1;
      const uint32_t tile_slots =
          ds41_v41_routed_tile_slots(w.rows, n_expert(w.d));
      const uint32_t n_tiles =
          std::min<uint32_t>(w.rows, w.rows / tile_slots + n_expert(w.d));
      const uint64_t down_bytes =
          expert_bytes_of(w.down_type, kDim, DS41_N_FF_EXP);
      const auto* down_table = static_cast<const void* const*>(info->table[2]);
      return ds41_v41_routed_plan_device(info->hit_ids, w.rows, n_expert(w.d),
                                         plan_rows, plan_bounds, plan_tiles,
                                         tile_slots) == 0 &&
             ds41_v41_routed_f16(
                 w.gate_type, info->table[0], info->table[1], expert_bytes,
                 w.x16, w.used, plan_rows, plan_bounds, plan_tiles, n_tiles,
                 tile_slots, w.d->route_w, kSwigluLimit, w.mid16, 1,
                 DS41_N_FF_EXP, kDim,
                 static_cast<const void* const*>(info->table[0]),
                 static_cast<const void* const*>(info->table[1])) == 0 &&
             ds41_v41_routed_f16(w.down_type, info->table[2], nullptr,
                                 down_bytes, w.mid16, 1, plan_rows, plan_bounds,
                                 plan_tiles, n_tiles, tile_slots, nullptr, 0.0f,
                                 w.d->down6, 0, kDim, DS41_N_FF_EXP, down_table,
                                 nullptr) == 0;
    }
    if (w.n == 1) {
      if (ds41_v41_gemv_experts_swiglu(
              w.gate_type, info->table[0], info->table[1], expert_bytes,
              info->hit_ids, w.used, w.d->xn, 0, 1, w.d->route_w, kSwigluLimit,
              w.d->mid6, DS41_N_FF_EXP, kDim,
              static_cast<const void* const*>(info->table[0]),
              static_cast<const void* const*>(info->table[1]), 0))
        return false;
      const uint64_t down_bytes =
          expert_bytes_of(w.down_type, kDim, DS41_N_FF_EXP);
      if (!down_bytes)
        return true;
      w.down_done = true;
      return ds41_v41_gemv_experts(
                 w.down_type, info->table[2], down_bytes, info->hit_ids, w.used,
                 w.d->mid6, DS41_N_FF_EXP, 1, w.d->down6, kDim, DS41_N_FF_EXP,
                 static_cast<const void* const*>(info->table[2]), 0) == 0;
    }
    if (ds41_v41_expert_plan(info->hit_ids, w.rows, w.plan_hit) ||
        ds41_v41_gemv_experts_grouped(
            w.gate_type, info->table[0], info->table[1], w.d->route_w,
            kSwigluLimit, expert_bytes, w.plan_hit, w.rows, w.n, w.d->xn, kDim,
            w.used, w.d->mid6, DS41_N_FF_EXP, kDim,
            static_cast<const void* const*>(info->table[0]),
            static_cast<const void* const*>(info->table[1]), 0))
      return false;
    const uint64_t down_bytes =
        expert_bytes_of(w.down_type, kDim, DS41_N_FF_EXP);
    if (!down_bytes)
      return true;
    w.down_done = true;
    return ds41_v41_gemv_experts_grouped(
               w.down_type, info->table[2], nullptr, nullptr, 0.0f, down_bytes,
               w.plan_hit, w.rows, w.n, w.d->mid6, DS41_N_FF_EXP, 1, w.d->down6,
               kDim, DS41_N_FF_EXP,
               static_cast<const void* const*>(info->table[2]), nullptr,
               0) == 0;
  };
  if (d->engine->expert_store) {
    /* Decode batches queue the shared expert, which reads none of the
     * store's buffers, so it runs while the host reads the routes and plans
     * the layer. Prefill keeps it in the read overlap, where the gap is
     * small next to its reads. */
    /* A TP2 rank always runs it here, so both ranks gather its rows at the
     * same point. */
    if ((small || tp) && (d->routes_ready || landing)) {
      if ((!side_router && !landing &&
           hipEventRecord(d->routes_ready, nullptr) != hipSuccess) ||
          !shared_moe(d, l, n, shared_x16, tp != nullptr, nullptr, input, sm16))
        return false;
      work.shared_done = true;
    } else if (tp) {
      if (!shared_moe(d, l, n, shared_x16, true, nullptr, nullptr, sm16))
        return false;
      work.shared_done = true;
    }
    // The shared rows cross the link while the missing experts are read.
    if (overlap && !start_shared_gather())
      return false;
    if (!ds41_expert_store_prepare(
            d->engine->expert_store, il, ranked ? ranked : d->route_ids, n,
            &gate, &up, &down, streamed_overlap, &work,
            work.shared_done ? d->routes_ready : nullptr, ranks, landing))
      return false;
    for (uint32_t slot = 0; d->tracing && slot < kTraceSlots; ++slot) {
      uint32_t& rows_pred = d->trace_rows[il][slot];
      if (rows_pred == n)
        ds41_expert_store_trace_prediction(
            d->engine->expert_store, il,
            slot < kTraceLeads ? slot + 1
                               : kTraceInputLead + (slot - kTraceLeads),
            d->trace_pinned +
                ((uint64_t)il * kTraceSlots + slot) * kTraceRows * kTraceK,
            n, kTraceK);
      rows_pred = 0;
    }
  } else {
    /* A TP2 rank's shared SwiGLU rows join the routed rows' gather, or
     * leave first in a prefill pass. */
    if (tp) {
      if (!shared_beside &&
          !shared_moe(d, l, n, shared_x16, true, nullptr, input, sm16))
        return false;
      work.shared_done = true;
      if (overlap && !start_shared_gather())
        return false;
    }
    gate = dev(d, l->ffn_gate_exps);
    up = dev(d, l->ffn_up_exps);
    down = dev(d, l->ffn_down_exps);
  }
  if (!gate || !up || !down)
    return false;
  /* The streamed tables map each expert index to its device weights; the
   * resident path passes packed tensor bases instead. */
  const void* const* gate_table =
      d->engine->expert_store ? static_cast<const void* const*>(gate) : nullptr;
  const void* const* up_table =
      d->engine->expert_store ? static_cast<const void* const*>(up) : nullptr;
  const void* const* down_table =
      d->engine->expert_store ? static_cast<const void* const*>(down) : nullptr;
  const int32_t* small_plan = d->expert_plan;
  if (grouped && !beside_router && !input) {
    const int32_t* plan_ids =
        work.gate_up_done ? work.info.miss_ids : d->route_ids;
    int32_t* plan_dst =
        work.gate_up_done ? d->expert_plan_split[1] : d->expert_plan;
    if (ds41_v41_expert_plan(plan_ids, (uint32_t)rows, plan_dst))
      return false;
    small_plan = plan_dst;
    if (work.gate_up_done && !work.down_done &&
        ds41_v41_expert_plan(d->route_ids, (uint32_t)rows, d->expert_plan))
      return false;
  }
  /* y = W x over the planned slots (with w_up: the routed SwiGLU into mid6). */
  const auto grouped_gemv =
      [&](int type, const void* w, const void* w_up, const float* x,
          uint32_t x_slot, uint32_t slots_per_x, float* y, uint32_t m,
          uint32_t k, const void* const* w_table = nullptr,
          const void* const* w_up_table = nullptr,
          const int32_t* plan = nullptr, int zero_dropped = 1,
          int unordered = 0, const ds41_v41_ticket* ready = nullptr) {
        return ds41_v41_gemv_experts_grouped(
                   type, w, w_up, w_up ? d->route_w : nullptr,
                   w_up ? kSwigluLimit : 0.0f, expert_bytes_of(type, m, k),
                   plan ? plan : d->expert_plan, (uint32_t)rows, n, x, x_slot,
                   slots_per_x, y, m, k, w_table, w_up_table, zero_dropped,
                   unordered, ready) == 0;
      };
  const int32_t* plan_rows = d->routed_plan;
  int32_t* plan_bounds = d->routed_plan + rows;
  int32_t* plan_tiles = plan_bounds + n_expert(d) + 1;
  uint32_t n_tiles = 0, tile_slots = 64;
  if (!small) {
    // The loader admits only routed types the FP16 kernels take. Both
    // projections consume the device plan. When the store's read overlap
    // already ran the resident experts' gate+up and down, both passes here
    // cover only the rows the reads filled.
    if (!f16_gate || !f16_down)
      return false;
    tile_slots = ds41_v41_routed_tile_slots((uint32_t)rows, n_expert(d));
    n_tiles = std::min<uint32_t>((uint32_t)rows,
                                 (uint32_t)rows / tile_slots + n_expert(d));
    if (ds41_v41_routed_plan_device(
            work.gate_up_done ? work.info.miss_ids : d->route_ids,
            (uint32_t)rows, n_expert(d), d->routed_plan, plan_bounds,
            plan_tiles, tile_slots))
      return false;
  }
  /* The streamed store already ran the resident experts' gate+up during the
   * reads; finish with the rows the reads filled, in place of the zeros the
   * overlapped launch left. A batch without reads keeps one full pass. */
  const bool streamed = d->engine->expert_store != nullptr;
  if (streamed && small && fused_pair) {
    const uint64_t expert_bytes = expert_bytes_of(gate_type, ff, kDim);
    const int32_t* ids = work.gate_up_done ? work.info.miss_ids : d->route_ids;
    if (n == 1) {
      if (ds41_v41_gemv_experts_swiglu(gate_type, gate, up, expert_bytes, ids,
                                       used, d->xn, 0, 1, d->route_w,
                                       kSwigluLimit, mid, ff, kDim, gate_table,
                                       up_table, work.gate_up_done ? 0 : 1))
        return false;
    } else if (!grouped_gemv(gate_type, gate, up, d->xn, kDim, used, mid, ff,
                             kDim, gate_table, up_table, small_plan,
                             work.gate_up_done ? 0 : 1)) {
      return false;
    }
  } else if (grouped && gate_type == up_type) {
    /* Beside the shared down projection, whose launch waited for the plan. */
    if (!grouped_gemv(gate_type, gate, up, d->xn, kDim, used, mid, ff, kDim,
                      gate_table, up_table, nullptr, 1, beside_router && n <= 8,
                      input ? &d->route_ticket : nullptr))
      return false;
  } else if (grouped) {
    if (!grouped_gemv(gate_type, gate, nullptr, d->xn, kDim, used, d->g6, ff,
                      kDim, gate_table) ||
        !grouped_gemv(up_type, up, nullptr, d->xn, kDim, used, d->u6, ff, kDim,
                      up_table))
      return false;
  } else if (n == 1 && fused_pair) {
    if (ds41_v41_gemv_experts_swiglu(
            gate_type, gate, up, expert_bytes_of(gate_type, ff, kDim),
            d->route_ids, used, d->xn, 0, 1, d->route_w, kSwigluLimit, mid, ff,
            kDim, nullptr, nullptr, 1,
            beside_router || input ? &d->route_ticket : nullptr))
      return false;
  } else if (small) {
    int status = 0;
    if (!expert_gemv(gate_type, gate, d->route_ids, rows, d->xn, false, d->g6,
                     ff, kDim, &status, gate_table))
      status = streamed ? 1
                        : ds41_mmq_moe_vec_typed(gate_type, gate, d->xn,
                                                 d->route_ids, d->g6, ff, kDim,
                                                 (int)n, n_expert(d), used, 0);
    if (status)
      return false;
    if (!expert_gemv(up_type, up, d->route_ids, rows, d->xn, false, d->u6, ff,
                     kDim, &status, up_table))
      status = streamed ? 1
                        : ds41_mmq_moe_vec_typed(up_type, up, d->xn,
                                                 d->route_ids, d->u6, ff, kDim,
                                                 (int)n, n_expert(d), used, 0);
    if (status)
      return false;
  } else if (f16_gate && overlap) {
    mid_half = true;  // the overlapped gathers below run the projections
  } else if (f16_gate) {
    const uint64_t expert_bytes = expert_bytes_of(gate_type, ff, kDim);
    if (ds41_v41_routed_f16(gate_type, gate, up, expert_bytes, x16,
                            (uint32_t)used, plan_rows, plan_bounds, plan_tiles,
                            n_tiles, tile_slots, d->route_w, kSwigluLimit,
                            f16_down ? (void*)mid16_own : (void*)mid, f16_down,
                            ff, kDim, gate_table, up_table))
      return false;
    mid_half = f16_down;
  } else {
    return false;  // the loader admits only gate/up types the FP16 kernel takes
  }
  if (reads_on(d, n) && !read_on(d, il, n, down))
    return false;
  const bool mid_done = (n == 1 && fused_pair) ||
                        (grouped && gate_type == up_type) ||
                        (!small && gate_type == up_type);
  if (!mid_done &&
      ds41_v41_swiglu(d->g6, d->u6, d->route_w, mid, rows, ff, kSwigluLimit))
    return false;
  /* What the routed down projection waits for: the exchange of its rows, or the
   * launch ahead of it. */
  const ds41_v41_ticket* mids_ready = nullptr;
  /* A TP2 rank gathers the shared and routed SwiGLU rows, in one exchange
   * when they fit one, and runs the shared expert's down projection. */
  if (overlap) {
    /* The routed rows in parts that fit one exchange, in the plan's expert
     * order (sorted), this rank's columns written into the joined rows: each
     * part's gate/up runs while the previous part is in
     * flight, and each part's down projection while the later ones are. The
     * shared rows' gather finishes, and the shared down projection runs,
     * after the first part. At most two gathers are started and unfinished.
     * Every row's products are the unsplit call's (the kernel's tiles do not
     * change), so results are unchanged. */
    const uint64_t row_bytes = tp->rows.widest_routed() * sizeof(uint16_t);
    const uint64_t per = std::max<uint64_t>(
        1, (tp->communicator->MaxPartialBytes() - 16) / row_bytes);
    constexpr uint32_t kMaxParts = 16;
    const uint32_t parts = (uint32_t)std::clamp<uint64_t>(
        ((uint64_t)rows + per - 1) / per, 2, kMaxParts);
    if ((uint64_t)rows > per * kMaxParts) {
      tp->error = "TP2 routed rows exceed the overlapped gather parts";
      return false;
    }
    uint32_t bound[kMaxParts + 1];
    for (uint32_t i = 0; i <= parts; i++)
      bound[i] = (uint32_t)((uint64_t)rows * i / parts);
    const uint64_t gu_bytes = expert_bytes_of(gate_type, ff, kDim);
    const uint64_t down_bytes =
        expert_bytes_of(down_type, dim_out, DS41_N_FF_EXP);
    gufo::distributed::StartedGather chunk[kMaxParts];
    bool finished[kMaxParts] = {};
    for (uint32_t i = 0; i < parts; i++) {
      if (ds41_v41_routed_f16_range(
              gate_type, gate, up, gu_bytes, x16, (uint32_t)used, plan_rows,
              plan_bounds, plan_tiles, n_tiles, tile_slots, d->route_w,
              kSwigluLimit, mid16 + (tp->rank == 0 ? 0 : tp->rows.routed), 1,
              ff, kDim, gate_table, up_table, (int32_t)bound[i],
              (int32_t)bound[i + 1], 1, DS41_N_FF_EXP))
        return false;
      if (i >= 2) {
        gufo::distributed::FinishGather(chunk[i - 2], nullptr);
        finished[i - 2] = true;
      } else if (i == 0 && sm_parts == 2) {
        gufo::distributed::FinishGather(sm_gather[0], nullptr);
      }
      const uint64_t r = bound[i], m = bound[i + 1] - bound[i];
      if (!gufo::distributed::StartGather(
              *tp->communicator, nullptr,
              {.out = mid16 + r * DS41_N_FF_EXP,
               .rows = m,
               .cols0 = tp->rows.routed,
               .cols1 = DS41_N_FF_EXP - tp->rows.routed,
               .element_bytes = sizeof(uint16_t)},
              nullptr, &chunk[i], &tp->error))
        return false;
      if (i == 0) {
        gufo::distributed::FinishGather(sm_gather[sm_parts - 1], nullptr);
        const ds41_tensor* sd = l->ffn_down_shexp;
        const void* sd_dev = sm16 ? dev(d, sd) : nullptr;
        if ((sm16 ? !sd_dev || ds41_v41_dense_f16(
                                   (int)sd->type, sd_dev, sm16, d->sd,
                                   (uint32_t)(sd->elements / DS41_N_FF_EXP), n,
                                   DS41_N_FF_EXP, 1, DS41_V41_DENSE_X_HALF)
                  : !linear(d, sd, d->sm, d->sd, n)) ||
            !lora_add(d, il, DS41_LORA_FFN_DOWN_SHEXP, d->sm, false, d->sd, n))
          return false;
      }
    }
    for (uint32_t i = 0; i < parts; i++) {
      if (!finished[i])
        gufo::distributed::FinishGather(chunk[i], nullptr);
      if (ds41_v41_routed_f16_range(
              down_type, down, nullptr, down_bytes, mid16, 1, plan_rows,
              plan_bounds, plan_tiles, n_tiles, tile_slots, nullptr, 0.0f,
              d->down6, 0, dim_out, DS41_N_FF_EXP, down_table, nullptr,
              (int32_t)bound[i], (int32_t)bound[i + 1], 1))
        return false;
    }
  } else if (tp) {
    const size_t mid_bytes = mid_half ? sizeof(uint16_t) : sizeof(float);
    void* mid_out = mid_half ? (void*)mid16 : (void*)d->mid6;
    /* The shared expert's output rows for the rank without the whole down
     * projection land where it would have computed them. */
    const int whole = shared_down_rank(d, n);
    const SharedColumns shared = shared_columns(d, n);
    /* The rows of a waiting mix follow the others. */
    const gufo::distributed::GatherBlock all[3] = {
        {.out = whole < 0 || whole == (int)tp->rank ? d->sm : d->sd,
         .rows = n,
         .cols0 = shared.cols[0],
         .cols1 = shared.cols[1],
         .element_bytes = sizeof(float)},
        {.out = mid_out,
         .rows = (size_t)rows,
         .cols0 = tp->rows.routed,
         .cols1 = DS41_N_FF_EXP - tp->rows.routed,
         .element_bytes = mid_bytes},
        mix_block(d)};
    const std::span blocks(all, d->mix.divided ? 3 : 2);
    const ds41_v41_ticket* arrived = nullptr;
    const bool gathered =
        gufo::distributed::GatherRegionBytes(blocks) <=
                tp->communicator->MaxPartialBytes()
            ? tp_queue(d, tp_own(d), blocks, &arrived)
            : tp_gather(d, tp_own(d), all[0].out, n,
                        shared.cols[0] + shared.cols[1], shared.cols[0],
                        sizeof(float)) &&
                  tp_gather(d, mid, mid_out, rows, DS41_N_FF_EXP,
                            tp->rows.routed, mid_bytes) &&
                  (!d->mix.divided ||
                   tp_queue(
                       d, static_cast<float*>(tp_own(d)) + mid_floats(d, l, n),
                       blocks.subspan(2)));
    if (!gathered || !fill_exchange(d, arrived, n, {l->ffn_down_shexp}))
      return false;
    if (whole >= 0)
      mids_ready = arrived;
    else if (!linear(d, l->ffn_down_shexp, d->sm, d->sd, n, arrived) ||
             !lora_add(d, il, DS41_LORA_FFN_DOWN_SHEXP, d->sm, false, d->sd, n))
      return false;
  }
  /* Each (token, slot) row multiplies its own expert's down projection
   * (the overlapped gathers already ran it). */
  if (overlap) {
  } else if (grouped) {
    if (!grouped_gemv(down_type, down, nullptr, d->mid6, DS41_N_FF_EXP, 1,
                      d->down6, dim_out, DS41_N_FF_EXP, down_table, nullptr,
                      work.down_done ? small_plan : d->expert_plan,
                      work.down_done ? 0 : 1, 0, mids_ready))
      return false;
  } else if (small) {
    int status = 0;
    const int32_t* down_ids =
        work.down_done ? work.info.miss_ids : d->route_ids;
    if (!expert_gemv(down_type, down, down_ids, rows, d->mid6, true, d->down6,
                     dim_out, DS41_N_FF_EXP, &status, down_table,
                     work.down_done ? 0 : 1))
      status = streamed ? 1
                        : ds41_mmq_moe_vec_typed(
                              down_type, down, d->mid6, d->route_ids, d->down6,
                              dim_out, DS41_N_FF_EXP, rows, n_expert(d), 1, 0);
    if (status)
      return false;
  } else if (f16_down) {
    const uint64_t expert_bytes =
        expert_bytes_of(down_type, dim_out, DS41_N_FF_EXP);
    if (ds41_v41_routed_f16(down_type, down, nullptr, expert_bytes, mid16, 1,
                            plan_rows, plan_bounds, plan_tiles, n_tiles,
                            tile_slots, nullptr, 0.0f, d->down6, 0, dim_out,
                            DS41_N_FF_EXP, down_table, nullptr))
      return false;
  } else {
    return false;  // the loader admits only down types the FP16 kernel takes
  }
  /* Each routed row takes its own expert's factors, from the down projection's
   * input rows (weighted by the router). A batch adds a token's
   * DS41_N_EXPERT_USED updates to the shared output, written once, instead of
   * to each routed row; few rows finish sooner with a block per routed row.
   * Under TP2 each rank adds its output-row slice before slot_sum and gather.
   */
  const auto add_down_exps_lora = [&] {
    return lora_launch(d, [&](const gufo::hip::DeviceLoraPlan& plan) {
      const size_t site = lora_site(il, DS41_LORA_FFN_DOWN_EXPS);
      if (small)
        plan.AddIndexed(site, d->mid6, d->down6, (uint32_t)rows,
                        {.experts = d->route_ids,
                         .weights = nullptr,
                         .compact_to_pair = nullptr},
                        nullptr);
      else
        plan.AddSum(site, f16_down ? static_cast<const void*>(mid16) : d->mid6,
                    f16_down, d->sd, n, (uint32_t)used, d->route_ids, nullptr);
    });
  };
  if (tp && !overlap && !add_down_exps_lora())
    return false;
  /* The routed rows (down6) and the shared output (sd) are summed by block()'s
   * hc expand. A TP2 rank sums its output columns of them as the expand
   * would and gathers the sums into sd, which the expand then takes with no
   * routed rows (ffn_rows). */
  if (overlap) {
    /* Each half's sums leave as soon as they are taken; block() finishes
     * each half before its rows' state pass. */
    float* own = static_cast<float*>(tp_own(d));
    /* A divided pass sends the peer the sums of its rows, and keeps the rest.
     */
    if (!mine.all) {
      const auto sum = [&](uint64_t f, uint32_t m) {
        return ds41_v41_slot_sum(d->down6 + f * DS41_N_EXPERT_USED * dim_out,
                                 d->sd + f * dim_out, DS41_N_EXPERT_USED,
                                 own + f * dim_out, dim_out, m) == 0;
      };
      const uint32_t kept[2] = {mine.split, n - mine.split};
      const uint32_t half[2] = {first_half(kept[0]), first_half(kept[1])};
      const uint32_t rank = tp->rank, theirs = mine.first ? 0 : mine.split;
      for (uint32_t i = 0; i < 2; i++) {
        const auto part = [&](uint32_t r) {
          return i ? kept[r] - half[r] : half[r];
        };
        const uint64_t f = theirs + (i ? half[1 - rank] : 0);
        const uint64_t out = mine.first + (i ? half[rank] : 0);
        if (!sum(f, part(1 - rank)) ||
            !gufo::distributed::StartCross(
                *tp->communicator, own + f * dim_out,
                {.out = d->sd + out * kDim,
                 .rows = {part(1), part(0)},
                 .cols = {tp->rows.down, kDim - tp->rows.down},
                 .element_bytes = sizeof(float)},
                nullptr, &d->sd_crossed[i], &tp->error))
          return false;
      }
      d->sd_split = half[rank];
      return sum(mine.first, mine.count);
    }
    const uint32_t h = first_half(n);
    const uint32_t first[2] = {0, h}, count[2] = {h, n - h};
    for (int i = 0; i < 2; i++)
      if (ds41_v41_slot_sum(
              d->down6 + (uint64_t)first[i] * DS41_N_EXPERT_USED * dim_out,
              d->sd + (uint64_t)first[i] * dim_out, DS41_N_EXPERT_USED,
              own + (uint64_t)first[i] * dim_out, dim_out, count[i]) != 0 ||
          !gufo::distributed::StartGather(
              *tp->communicator, own + (uint64_t)first[i] * dim_out,
              {.out = d->sd + (uint64_t)first[i] * kDim,
               .rows = count[i],
               .cols0 = tp->rows.down,
               .cols1 = kDim - tp->rows.down,
               .element_bytes = sizeof(float)},
              nullptr, &d->sd_started[i], &tp->error))
        return false;
    d->sd_split = h;
    return true;
  }
  if (tp) {
    const ds41_v41_ticket* arrived = nullptr;
    if (ds41_v41_slot_sum(d->down6, d->sd, DS41_N_EXPERT_USED,
                          static_cast<float*>(tp_own(d)), dim_out, n) ||
        !tp_gather(d, tp_own(d), d->sd, n, kDim, tp->rows.down, sizeof(float),
                   &arrived))
      return false;
    /* The next layer's input projections, unless its Engram rows come first. */
    if (il + 1 < DS41_N_LAYER && ds41_layer_engram_slot(il + 1) < 0 &&
        !fill_exchange(d, arrived, n,
                       {w->layer[il + 1].attn_q_a, w->layer[il + 1].attn_kv}))
      return false;
    d->out_chained = arrived && d->mix.n == 0 && !d->state_read;
    return true;
  }
  /* A streamed layer ran the shared expert beside its reads, a resident
   * decode batch beside its router. */
  if (!d->engine->expert_store && !work.shared_done &&
      !shared_moe(d, l, n, shared_x16))
    return false;
  return add_down_exps_lora();
}

/* The routed rows block()'s FFN close adds to sd: none on a TP2 rank, whose
 * sd already holds the gathered sums (moe). */
uint32_t ffn_rows(const ds41_decoder* d) {
  return d->engine->tp ? 0 : DS41_N_EXPERT_USED;
}

/* Tokens from which block() fuses the batched state passes. */
constexpr uint32_t kStatePassTokens = 16;

/* Whether layer il's attention of n batched rows reads xn as FP32 rows
 * beside their FP16 copy: its compressor and indexer projections do. */
bool attention_reads_f32(const ds41_layer_weights* l, uint32_t il, uint32_t n) {
  return (ds41_layer_compress_ratio(il) &&
          (ds41_layer_is_kv_source(il) || ds41_layer_is_index_source(il))) ||
         !dense_f16_pair(l->attn_q_a, l->attn_kv, n);
}

/* Runs layer il on n rows. `then`, when set, is layer il + 1, which runs
 * next on the same h: a batch then closes with that layer's attention state
 * pass (mixes and xn) on the expanded state, and *mixed tells the next call
 * to skip its own; nothing may change h in between. */
bool block(ds41_decoder* d, uint32_t il, int prev, int next, uint32_t n,
           const Joint* joint = nullptr, bool* mixed = nullptr,
           const ds41_layer_weights* then = nullptr) {
  const ds41_layer_weights* l = &d->engine->weights->layer[il];
  const float eps = DS41_RMS_EPS;
  const bool entered = mixed && *mixed;
  if (mixed)
    *mixed = false;
  d->ffn_pre = d->pre[next];
  /* Batches read each state once for its mixes and collapse (the FFN's
   * after the attention expand); the collapse uses the pre-mix that was
   * known before the mix. */
  if (n >= kStatePassTokens && n > d->decode_rows) {
    const RowShare mine = state_share(d, n);
    const uint64_t f0 = mine.first, x0 = f0 * kDim, p0 = f0 * kHc,
                   c0 = f0 * kHc * kHc, h0 = f0 * kHc * kDim;
    float* const mixes = d->mixes + f0 * kMixes;
    const auto sinkhorn = [&](const ds41_tensor* scale, const ds41_tensor* base,
                              float* pre, float* post, float* comb) {
      return ds41_v41_hc_sinkhorn(mixes, f32(d, scale), f32(d, base), pre + p0,
                                  post + p0, comb + c0, kHc,
                                  DS41_N_HC_SINKHORN_ITER, DS41_HC_EPS,
                                  mine.count) == 0;
    };
    /* When the next layer's attention follows this FFN's close, the
     * attention's close leaves its expanded state unwritten and the FFN's
     * redoes that expand in registers, over h in place: each layer then
     * writes and reads the state once instead of twice. h2, where that state
     * would go, holds the attention's output instead, and each state pass's
     * xn as FP16 rows for the projections. */
    const bool deferred = then != nullptr;
    const uint64_t rows_floats = (uint64_t)n * kDim;
    auto* const ffn_half = reinterpret_cast<uint16_t*>(d->h2 + rows_floats);
    auto* const attn_half =
        reinterpret_cast<uint16_t*>(d->h2 + 2 * rows_floats);
    struct Outputs {
      ds41_decoder* d;
      float* attn_out = d->attn_out;
      ~Outputs() {
        d->attn_out = attn_out;
        d->xn_half = nullptr;
      }
    } outputs{d};
    d->xn_half = attn_half;
    if (deferred)
      d->attn_out = d->h2;
    if (!(entered || ds41_v41_hc_state_pass(
                         nullptr, nullptr, 0, nullptr, nullptr, d->h + h0,
                         nullptr, d->pre[prev] + p0, f32(d, l->attn_norm),
                         d->xn + x0, attn_half + x0, f32(d, l->hc_attn_fn),
                         mixes, kHc, kDim, eps, mine.count) == 0) ||
        !sinkhorn(l->hc_attn_scale, l->hc_attn_base, d->pre[next], d->post,
                  d->comb) ||
        !adapted_attention(d, il, n, joint))
      return false;
    d->xn_half = deferred ? ffn_half : nullptr;
    if (ds41_v41_hc_state_pass(
            d->attn_out + x0, nullptr, 0, d->post + p0, d->comb + c0, d->h + h0,
            deferred ? nullptr : d->h2 + h0, d->pre[next] + p0,
            f32(d, l->ffn_norm), d->xn + x0, deferred ? ffn_half + x0 : nullptr,
            f32(d, l->hc_ffn_fn), mixes, kHc, kDim, eps, mine.count) ||
        !sinkhorn(l->hc_ffn_scale, l->hc_ffn_base, d->pre[prev], d->ffn_post,
                  d->ffn_comb) ||
        !moe(d, il, n))
      return false;
    /* The FFN's close of rows f to f + m when the next layer's attention
     * follows, which uses this FFN's pre-mix. A TP2 rank's sd holds the
     * gathered sums, so no routed rows are added. */
    const auto close = [&](uint64_t f, uint32_t m) {
      const float* xn = attention_reads_f32(then, il + 1, n) ? d->xn : nullptr;
      const uint64_t summed = ffn_rows(d);
      return ds41_v41_hc_state_pass_deferred(
                 d->attn_out + f * kDim, d->post + f * kHc,
                 d->comb + f * kHc * kHc, d->sd + f * kDim,
                 summed ? d->down6 + f * summed * kDim : nullptr,
                 (uint32_t)summed, d->ffn_post + f * kHc,
                 d->ffn_comb + f * kHc * kHc, d->h + f * kHc * kDim,
                 d->pre[prev] + f * kHc, f32(d, then->attn_norm),
                 xn ? d->xn + f * kDim : nullptr, attn_half + f * kDim,
                 f32(d, then->hc_attn_fn), d->mixes + f * kMixes, kHc, kDim,
                 eps, m) == 0;
    };
    /* A TP2 prefill pass's sd arrives in two halves (moe): each half's rows
     * close as soon as their half is in. */
    if (const uint32_t split = d->sd_split) {
      d->sd_split = 0;
      const uint64_t hd = (uint64_t)kHc * kDim;
      const uint32_t first[2] = {mine.first, mine.first + split},
                     count[2] = {split, mine.count - split};
      const uint64_t own_cols = l->ffn_down_exps->dim[1];
      for (int i = 0; i < 2; i++) {
        const uint64_t f = first[i];
        if (mine.all)
          gufo::distributed::FinishGather(d->sd_started[i], nullptr);
        else
          gufo::distributed::FinishCross(
              d->sd_crossed[i],
              static_cast<const float*>(tp_own(d)) + f * own_cols, nullptr);
        const bool ok =
            then ? close(f, count[i])
                 : ds41_v41_hc_expand_sum(
                       d->down6, d->sd + f * kDim, 0, d->h2 + f * hd,
                       d->ffn_post + f * kHc, d->ffn_comb + f * kHc * kHc,
                       d->h + f * hd, kHc, kDim, count[i]) == 0;
        if (!ok)
          return false;
      }
      if (then)
        *mixed = true;
      return true;
    }
    if (!then)
      return ds41_v41_hc_expand_sum(d->down6, d->sd + x0, ffn_rows(d),
                                    d->h2 + h0, d->ffn_post + p0,
                                    d->ffn_comb + c0, d->h + h0, kHc, kDim,
                                    mine.count) == 0;
    if (!close(f0, mine.count))
      return false;
    *mixed = true;
    return true;
  }
  if (!entered)
    d->attn_ready = {};
  /* Attention uses the pre-mix of the previous FFN (shifted mHC). When
   * `entered` is set, the previous layer's fused close already wrote d->xn. */
  if (!hc_mix(d, l->hc_attn_fn, l->hc_attn_scale, l->hc_attn_base, d->h,
              d->pre[next], d->post, d->comb, n) ||
      (!entered &&
       ds41_v41_hc_collapse_norm(d->h, d->pre[prev], f32(d, l->attn_norm),
                                 d->xn, kHc, kDim, eps, n)) ||
      !adapted_attention(d, il, n, joint) || !start_mix(d))
    return false;
  const bool chained = std::exchange(d->out_chained, false);
  if (ds41_v41_hc_expand_collapse_norm(d->attn_out, d->h, d->post, d->comb,
                                       d->h2, d->pre[next], f32(d, l->ffn_norm),
                                       d->xn, kHc, kDim, eps, n,
                                       chained ? &d->route_ticket : nullptr))
    return false;
  d->ffn_ready = chained ? d->route_ticket : ds41_v41_ticket{};
  /* The FFN uses this layer's attention pre-mix; its own pre-mix feeds the next
   * attention. */
  if (!hc_mix(d, l->hc_ffn_fn, l->hc_ffn_scale, l->hc_ffn_base, d->h2,
              d->pre[prev], d->ffn_post, d->ffn_comb, n) ||
      !moe(d, il, n) || !start_mix(d) || !join_prediction(d))
    return false;
  const bool summed = std::exchange(d->out_chained, false);
  if (then && mixed) {
    if (d->engine->tp ? ds41_v41_hc_expand_collapse_norm(
                            d->sd, d->h2, d->ffn_post, d->ffn_comb, d->h,
                            d->pre[prev], f32(d, then->attn_norm), d->xn, kHc,
                            kDim, eps, n, summed ? &d->route_ticket : nullptr)
                      : ds41_v41_hc_expand_sum_collapse_norm(
                            d->down6, d->sd, DS41_N_EXPERT_USED, d->h2,
                            d->ffn_post, d->ffn_comb, d->h, d->pre[prev],
                            f32(d, then->attn_norm), d->xn, kHc, kDim, eps, n))
      return false;
    d->attn_ready = summed ? d->route_ticket : ds41_v41_ticket{};
    *mixed = true;
    return true;
  }
  return ds41_v41_hc_expand_sum(d->down6, d->sd, ffn_rows(d), d->h2,
                                d->ffn_post, d->ffn_comb, d->h, kHc, kDim,
                                n) == 0;
}

/* Layer il + 1 for block()'s fused close when it runs next on the same rows
 * and nothing changes h in between: no Engram add or replay boundary. */
const ds41_layer_weights* next_layer(const ds41_decoder* d, uint32_t il,
                                     bool boundary) {
  const uint32_t nl = il + 1;
  if (nl >= DS41_N_LAYER || ds41_layer_engram_slot(nl) >= 0 ||
      (boundary && nl == DS41_FIRST_DECODER_LAYER))
    return nullptr;
  return &d->engine->weights->layer[nl];
}

uint64_t device_free_bytes() {
  size_t free_bytes = 0, total_bytes = 0;
  return hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess ? free_bytes
                                                                : 0;
}

/* Allocates the batch scratch, sizing the batch from the memory left after
 * the decoder state. */
std::shared_ptr<SharedActivations> make_activations(
    ds41_engine* engine, uint32_t context, uint64_t score_stride,
    uint64_t block_stride, uint64_t state_bytes, bool streams,
    gufo::hip::BufferSink* counting) {
  auto sh = std::make_shared<SharedActivations>();
  sh->engine = engine;
  sh->context = context;
  Activations& a = sh->views;
  const uint64_t hd = (uint64_t)kHc * kDim;
  const uint64_t routed = (uint64_t)DS41_N_EXPERT_USED * DS41_N_FF_EXP;
  /* Buffers of one phase are dead outside it, so the three phases overlay
   * one region: attention (dead after its hc expand), the FFN (dead after
   * the closing hc expand) and the Engram add. */
  enum Phase { kOwn, kAttention, kFfn, kEngram, kPhases };
  struct Buf {
    float** p;
    uint64_t n;
    Phase phase = kOwn;
  };
  const auto float_buffers = [&](uint64_t cap,
                                 uint64_t rows) -> std::vector<Buf> {
    std::vector<Buf> buffers = {
        {&a.h, cap * hd},
        {&a.h2, cap * hd},
        {&a.xn, cap * kDim},
        {&a.mixes, cap * kMixes},
        {&a.pre[0], cap * kHc},
        {&a.pre[1], cap * kHc},
        {&a.post, cap * kHc},
        {&a.comb, cap * kHc * kHc},
        {&a.ffn_post, cap * kHc},
        {&a.ffn_comb, cap * kHc * kHc},
        {&a.qa, cap * DS41_N_LORA_Q, kAttention},
        {&a.qr, cap * DS41_N_LORA_Q, kAttention},
        {&a.q, cap * kQDim, kAttention},
        {&a.kv, cap * kHeadDim, kAttention},
        {&a.kvn, cap * kHeadDim, kAttention},
        {&a.ckv, cap * kHeadDim, kAttention},
        {&a.cscore, cap * kHeadDim, kAttention},
        {&a.craw, cap * kHeadDim, kAttention},
        {&a.latent, cap * kHeadDim, kAttention},
        {&a.ik, cap * DS41_N_INDEXER_HEAD_DIM, kAttention},
        {&a.ikn, cap * DS41_N_INDEXER_HEAD_DIM, kAttention},
        {&a.iq, cap * kIndexQDim, kAttention},
        {&a.iw, cap * DS41_N_INDEXER_HEAD, kAttention},
        {&a.scores, rows * score_stride},
        {&a.block_scores, rows * block_stride},
        {&a.o, cap * kQDim, kAttention},
        {&a.o_group, cap * kGroupDim, kAttention},
        {&a.oa_group, cap * DS41_N_LORA_O, kAttention},
        {&a.oa, cap * DS41_N_OUT_GROUP * DS41_N_LORA_O, kAttention},
        {&a.attn_out, cap * kDim, kAttention},
        {&a.rope, cap * kRot, kAttention},
        {&a.router, cap * DS41_MAX_EXPERT, kFfn},
        {&a.route_w, cap * DS41_N_EXPERT_USED, kFfn},
        {&a.g6, cap * routed, kFfn},
        {&a.u6, cap * routed, kFfn},
        {&a.mid6, cap * routed, kFfn},
        {&a.down6, cap * DS41_N_EXPERT_USED * kDim, kFfn},
        {&a.sg, cap * DS41_N_FF_EXP, kFfn},
        {&a.su, cap * DS41_N_FF_EXP, kFfn},
        {&a.sm, cap * DS41_N_FF_EXP, kFfn},
        {&a.sd, cap * kDim, kFfn},
        {&a.engram_in, cap * kEngramIn, kEngram},
        {&a.engram_kv, cap * kEngramOut, kEngram},
        {&a.logits, (uint64_t)kLogitRows * DS41_N_VOCAB},
        {&a.attn_partial, (uint64_t)DS41_V41_ATTN_SPLIT_MAX_TOKENS *
                              DS41_N_HEAD * DS41_V41_ATTN_PARTIAL_PER_HEAD},
    };
    /* A TP2 rank's largest block before its gather: its o_a rows, its
     * SwiGLU rows, its Engram columns or its logits. */
    if (engine->tp) {
      /* Its shared expert's SwiGLU rows, then its routed rows: FP16 in
       * batches, FP32 in decode batches. */
      const uint64_t shared = cap * engine->tp->rows.widest_shared() + 4;
      const uint64_t widest = engine->tp->rows.widest_routed();
      const uint64_t widest_columns =
          std::max(engine->tp->engram_columns,
                   DS41_ENGRAM_COLS - engine->tp->engram_columns);
      const uint64_t routed = std::max(
          cap * DS41_N_EXPERT_USED * widest / 2,
          (uint64_t)DS41_V41_GEMV_MAX_TOKENS * DS41_N_EXPERT_USED * widest);
      buffers.push_back(
          {&a.tp_own,
           std::max({cap * ds41_tp_split::kOutputARows, shared + routed,
                     cap * widest_columns * DS41_ENGRAM_HEAD_DIM,
                     (uint64_t)kLogitRows * ds41_tp_split::kVocabRows})});
    }
    return buffers;
  };
  const auto padded = [](uint64_t n) {
    return (n + 63) / 64 * 64;
  };  // 256-byte offsets in the region
  /* Floats of the separate buffers and of the shared region. */
  const auto counts = [&](uint64_t cap, uint64_t rows, uint64_t* region) {
    uint64_t own = 0, phase[kPhases] = {};
    for (const Buf& b : float_buffers(cap, rows))
      if (b.phase == kOwn)
        own += b.n;
      else
        phase[b.phase] += padded(b.n);
    *region = std::max({phase[kAttention], phase[kFfn], phase[kEngram]});
    return own;
  };
  const auto float_count = [&](uint64_t cap, uint64_t rows) {
    uint64_t region = 0;
    const uint64_t own = counts(cap, rows, &region);
    return own + region;
  };
  /* Size the batch from the memory left after the KV state: per token, the
   * float activations, the candidate mask, top-k and route ids, and the
   * host embedding rows. */
  const uint32_t rows = score_rows(score_stride);
  const uint64_t per_token =
      (float_count(1, rows) - float_count(0, rows)) * sizeof(float) +
      (block_stride + 31) / 32 * sizeof(uint32_t) +
      DS41_N_INDEXER_TOP_K * sizeof(uint32_t) +
      DS41_N_EXPERT_USED * sizeof(int32_t) +
      (routed_plan_ints(1) - routed_plan_ints(0)) * sizeof(int32_t) +
      kDim * sizeof(float);
  const uint64_t fixed = float_count(0, rows) * sizeof(float) +
                         rows * DS41_CANDIDATE_TOPK_BLOCKS * sizeof(uint32_t);
  size_t free_bytes = 0, total_bytes = 0;
  /* A count takes the full batch, which free memory narrows only when it is
   * short. */
  if (counting != nullptr)
    free_bytes = std::numeric_limits<int64_t>::max();
  bool ok = counting != nullptr ||
            hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess;
  /* A GPU heap smaller than host memory holds this scratch but not the expert
   * cache, which cannot make room for it later. It keeps the narrow batch
   * unless the wider one fits beside the sessions and the store's prefetch
   * stage, which are still to come. */
  if (auto* store = ds41_engine_expert_store(engine);
      ok && store && !engine->tp &&
      engine->prefill_batch > DS41_FIRST_PREFILL_BATCH &&
      gufo::expert_stream::SmallHeapFreeBytes() &&
      free_bytes < fixed + engine->prefill_batch * per_token +
                       (engine->sessions - 1) * state_bytes +
                       store->PendingStageBytes() +
                       DS41_SMALL_HEAP_RESERVE_BYTES)
    engine->prefill_batch = DS41_FIRST_PREFILL_BATCH;
  const uint64_t budget = free_bytes > kDeviceReserve + fixed
                              ? free_bytes - kDeviceReserve - fixed
                              : 0;
  /* A TP2 rank's pass width must not depend on its free memory: both ranks
   * run passes of the widest batch, and a rank short of memory fails. Its
   * resident experts leave room for the rows one host only maps for long
   * prompts (wide prefill); wider passes cut the per-pass work and the
   * exchanges' fixed costs, and leave each row's results unchanged. */
  a.capacity = engine->tp ? engine->prefill_batch
                          : (uint32_t)std::clamp<uint64_t>(
                                budget / per_token / 16 * 16, kMinCapacity,
                                engine->prefill_batch / 16 * 16);
  a.score_rows = std::min(rows, a.capacity);
  const uint64_t cap = a.capacity;
  /* A streamed engine at its full default batch can run a long prompt in
   * wider passes (DS41_WIDE_PREFILL_BATCH rows) once the expert cache has
   * made room (ds41_decoder_map_wide). A buffer
   * whose wide rows take at least a page more than its cap rows then lives in
   * an address range sized for the wide rows: the pages of its first cap rows
   * are held for good, the rest mapped only while a long prompt runs wide.
   * Phase buffers share pages in both pools, as they share the region. The
   * batch's smaller buffers are allocated wide; the score groups stay narrow.
   */
  const uint64_t wide_cap = DS41_WIDE_PREFILL_BATCH;
  const bool wide = ok && !engine->tp && streams &&
                    cap == engine->prefill_batch / 16 * 16 && cap < wide_cap;
  const uint64_t wcap = wide ? wide_cap : cap;
  struct Plan {
    void** p;
    uint64_t narrow, wide;
    Phase phase;
    bool alias = false;
  };
  std::vector<Plan> plans;
  {
    const std::vector<Buf> nb = float_buffers(cap, a.score_rows),
                           wb = float_buffers(wcap, a.score_rows);
    for (size_t i = 0; i < nb.size(); i++)
      plans.push_back({reinterpret_cast<void**>(nb[i].p),
                       nb[i].n * sizeof(float), wb[i].n * sizeof(float),
                       nb[i].phase});
    const uint64_t mask = (block_stride + 31) / 32 * sizeof(uint32_t);
    plans.push_back({reinterpret_cast<void**>(&a.candidates), cap * mask,
                     wcap * mask, kOwn});
    plans.push_back({reinterpret_cast<void**>(&a.topk),
                     cap * DS41_N_INDEXER_TOP_K * sizeof(uint32_t),
                     wcap * DS41_N_INDEXER_TOP_K * sizeof(uint32_t), kOwn});
    plans.push_back({reinterpret_cast<void**>(&a.route_ids),
                     cap * DS41_N_EXPERT_USED * sizeof(int32_t),
                     wcap * DS41_N_EXPERT_USED * sizeof(int32_t), kOwn});
    plans.push_back({reinterpret_cast<void**>(&a.routed_plan),
                     routed_plan_ints(cap) * sizeof(int32_t),
                     routed_plan_ints(wcap) * sizeof(int32_t), kOwn});
  }
  const auto pages = [](uint64_t bytes) {
    return (bytes + kAliasPage - 1) / kAliasPage * kAliasPage;
  };
  for (Plan& b : plans)
    if (wide && pages(b.wide) >= pages(b.narrow) + kAliasPage) {
      b.alias = true;
      b.narrow = pages(b.narrow);
      b.wide = pages(b.wide);
    }
  const auto padded_bytes = [](uint64_t bytes) {
    return (bytes + 255) / 256 * 256;
  };
  uint64_t phase_bytes[kPhases] = {}, va_bytes = 0, own_narrow = 0,
           own_tail = 0;
  for (const Plan& b : plans)
    if (b.alias) {
      va_bytes += b.wide;
      if (b.phase == kOwn)
        own_narrow += b.narrow, own_tail += b.wide - b.narrow;
    } else if (b.phase != kOwn) {
      phase_bytes[b.phase] += padded_bytes(b.wide);
    }
  const uint64_t region_bytes = std::max(
      {phase_bytes[kAttention], phase_bytes[kFfn], phase_bytes[kEngram]});
  uint8_t* region = ok && region_bytes
                        ? alloc<uint8_t>(sh->device, region_bytes, counting)
                        : nullptr;
  ok = ok && (region || !region_bytes);
  if (ok && va_bytes && counting == nullptr) {
    ok = hipMemAddressReserve(reinterpret_cast<void**>(&sh->wide_va), va_bytes,
                              kAliasPage, nullptr, 0) == hipSuccess;
    if (ok)
      sh->wide_va_bytes = va_bytes;
  }
  uint64_t va_off = 0, region_off[kPhases] = {}, own_n = 0, own_t = 0,
           phase_n[kPhases] = {}, phase_t[kPhases] = {};
  for (const Plan& b : plans) {
    if (!ok)
      break;
    if (b.alias) {
      char* p = sh->wide_va + va_off;
      va_off += b.wide;
      *b.p = p;
      uint64_t* n_off = b.phase == kOwn ? &own_n : &phase_n[b.phase];
      uint64_t* t_off = b.phase == kOwn ? &own_t : &phase_t[b.phase];
      const uint64_t n_base = b.phase == kOwn ? 0 : own_narrow,
                     t_base = b.phase == kOwn ? 0 : own_tail;
      sh->narrow_pages.Add(p, n_base + *n_off, b.narrow);
      sh->tail_pages.Add(p + b.narrow, t_base + *t_off, b.wide - b.narrow);
      sh->wide_rows.emplace_back(p + b.narrow, b.wide - b.narrow);
      *n_off += b.narrow;
      *t_off += b.wide - b.narrow;
    } else if (b.phase == kOwn) {
      *b.p = alloc<uint8_t>(sh->device, b.wide, counting);
      ok = *b.p != nullptr;
    } else {
      *b.p = region + region_off[b.phase];
      region_off[b.phase] += padded_bytes(b.wide);
    }
  }
  /* Cleared, as alloc clears the other scratch. */
  if (ok && va_bytes && counting != nullptr) {
    void* pages = nullptr;
    (void)counting->Loose(&pages, sh->narrow_pages.bytes(), "decoder");
  } else if (ok && va_bytes) {
    ok = sh->narrow_pages.Map();
    for (const Plan& b : plans)
      if (ok && b.alias)
        ok = hipMemset(*b.p, 0, b.narrow) == hipSuccess;
  }
  if (ok) {
    a.block_select = alloc<uint32_t>(
        sh->device, (uint64_t)a.score_rows * DS41_CANDIDATE_TOPK_BLOCKS,
        counting);
    a.expert_plan = alloc<int32_t>(
        sh->device, DS41_V41_EXPERT_PLAN_INTS(DS41_V41_EXPERT_PLAN_SLOTS),
        counting);
    a.expert_plan_split[0] = alloc<int32_t>(
        sh->device, DS41_V41_EXPERT_PLAN_INTS(DS41_V41_EXPERT_PLAN_SLOTS),
        counting);
    a.expert_plan_split[1] = alloc<int32_t>(
        sh->device, DS41_V41_EXPERT_PLAN_INTS(DS41_V41_EXPERT_PLAN_SLOTS),
        counting);
    ok = a.block_select && a.expert_plan && a.expert_plan_split[0] &&
         a.expert_plan_split[1];
  }
  for (uint32_t slot = 0; slot < DS41_N_ENGRAM_LAYER && ok; slot++)
    ok =
        alloc_pinned(sh->host, reinterpret_cast<void**>(&a.engram_pinned[slot]),
                     cap * kEngramIn * sizeof(float), counting) &&
        alloc_pinned(sh->host,
                     reinterpret_cast<void**>(&sh->engram_ahead[slot]),
                     cap * kEngramIn * sizeof(float), counting);
  ok = ok && alloc_pinned(sh->host, reinterpret_cast<void**>(&a.embd_pinned),
                          cap * (kDim + kHc) * sizeof(float), counting);
  sh->narrow = a;
  if (!ok)
    return nullptr;
  if (counting != nullptr) {
    sh->wide.capacity = wide ? (uint32_t)wcap : 0;
    return sh;
  }
  if (wide) {
    sh->wide = a;
    sh->wide.capacity = (uint32_t)wcap;
    sh->wide.embd_pinned = nullptr;  // allocated while mapped
    fprintf(stderr,
            "ds41: batch scratch %u rows, %u for long prompts (%llu MiB while "
            "they run)\n",
            a.capacity, sh->wide.capacity,
            (unsigned long long)(wide_extra_bytes(*sh) >> 20));
  }
  return sh;
}

/* The scratch of a live decoder with this engine and context, or a new one. */
std::shared_ptr<SharedActivations> shared_activations(ds41_engine* engine,
                                                      uint32_t context,
                                                      uint64_t score_stride,
                                                      uint64_t block_stride,
                                                      uint64_t state_bytes) {
  const std::lock_guard<std::mutex> lock(g_shared_mutex);
  std::erase_if(g_shared, [](const std::weak_ptr<SharedActivations>& w) {
    return w.expired();
  });
  for (const auto& w : g_shared) {
    auto sh = w.lock();
    if (sh && sh->engine == engine && sh->context == context)
      return sh;
  }
  auto sh =
      make_activations(engine, context, score_stride, block_stride, state_bytes,
                       engine->expert_store != nullptr, nullptr);
  if (sh)
    g_shared.push_back(sh);
  return sh;
}

}  // namespace

static void set_shape(ds41_decoder* d, ds41_engine* engine, uint32_t context) {
  d->engine = engine;
  d->context = context;
  d->score_stride = (uint64_t)context + 1;
  d->block_stride = (uint64_t)context / DS41_CANDIDATE_BLOCK_SIZE + 2;
  d->mask_words = (d->block_stride + 31) / 32;
}

/* The buffers that hold a session's state. */
static bool alloc_state(ds41_decoder* d, gufo::hip::BufferSink* counting) {
  const uint32_t context = d->context;
  bool ok = true;
  uint64_t pool_backup_floats = 0;
  for (uint32_t il = 0; il < DS41_N_LAYER && ok; il++) {
    LayerState& s = d->layer[il];
    s.window =
        alloc<float>(d->allocations, (uint64_t)DS41_N_SWA * kHeadDim, counting);
    ok = s.window != nullptr;
    const uint32_t ratio = ds41_layer_compress_ratio(il);
    if (ok && ds41_layer_is_kv_source(il)) {
      const uint64_t rows = context / ratio + 1;
      s.comp = alloc<uint8_t>(d->allocations, rows * kCompCodeBytes, counting);
      s.comp_scale =
          alloc<uint8_t>(d->allocations, rows * kCompScaleBytes, counting);
      s.index_k =
          alloc<uint8_t>(d->allocations, rows * kIndexCodeBytes, counting);
      s.index_scale =
          alloc<uint8_t>(d->allocations, rows * kIndexScaleBytes, counting);
      s.pool_kv =
          alloc<float>(d->allocations, (uint64_t)ratio * kHeadDim, counting);
      s.pool_score =
          alloc<float>(d->allocations, (uint64_t)ratio * kHeadDim, counting);
      ok = s.comp && s.comp_scale && s.index_k && s.index_scale && s.pool_kv &&
           s.pool_score;
      if (ratio > 1)
        pool_backup_floats += 2 * (uint64_t)ratio * kHeadDim;
    }
  }
  const uint64_t spec_floats =
      (uint64_t)DS41_N_LAYER * DS41_DECODER_MAX_SPECULATIVE * kHeadDim;
  d->spec_window =
      ok ? alloc<float>(d->allocations, spec_floats, counting) : nullptr;
  d->spec_pool =
      ok ? alloc<float>(d->allocations, 2 * spec_floats, counting) : nullptr;
  d->lora_scratch =
      ok ? alloc<float>(d->allocations,
                        (uint64_t)kLoraRows * gufo::hip::kLowRankMaxRank,
                        counting)
         : nullptr;
  d->lora_status =
      ok ? alloc<uint32_t>(d->allocations, kLogitRows, counting) : nullptr;
  d->lora_pool_backup =
      ok && pool_backup_floats > 0
          ? alloc<float>(d->allocations, pool_backup_floats, counting)
          : nullptr;
  ok = ok && d->spec_window && d->spec_pool && d->lora_scratch &&
       d->lora_status && (pool_backup_floats == 0 || d->lora_pool_backup);
  return ok;
}

/* The buffers of a decoder on a streamed engine. */
static bool alloc_routes(ds41_decoder* d, gufo::hip::BufferSink* counting) {
  const uint64_t rows =
      std::max(d->shared->narrow.capacity, d->shared->wide.capacity);
  d->pred_ids =
      alloc<int32_t>(d->allocations, rows * DS41_N_EXPERT_USED, counting);
  d->pred_w = alloc<float>(d->allocations, rows * DS41_N_EXPERT_USED, counting);
  return d->pred_ids && d->pred_w &&
         alloc_pinned(
             d->host, reinterpret_cast<void**>(&d->pred_pinned),
             (size_t)DS41_N_LAYER * rows * DS41_N_EXPERT_USED * sizeof(int32_t),
             counting);
}

bool ds41_decoder_count(ds41_engine* engine, uint32_t context, bool streams,
                        gufo::hip::LoadCount& count) {
  /* Never destroyed by ds41_decoder_destroy: it owns nothing on the device. */
  ds41_decoder d;
  set_shape(&d, engine, context);
  if (!alloc_state(&d, &count.state))
    return false;
  d.shared = make_activations(engine, context, d.score_stride, d.block_stride,
                              0, streams, &count.buffers);
  return d.shared && (!streams || alloc_routes(&d, &count.state));
}

ds41_decoder* ds41_decoder_create(ds41_engine* engine, uint32_t context) {
  if (!engine || !engine->rocm_ready || context == 0)
    return nullptr;
  auto* d = new ds41_decoder();
  set_shape(d, engine, context);
  const uint64_t before = device_free_bytes();
  bool ok = alloc_state(d, nullptr);
  const std::vector<float> plain = rope_inv_freq(DS41_ROPE_FREQ_BASE, 0);
  const std::vector<float> compress =
      rope_inv_freq(DS41_COMPRESS_ROPE_FREQ_BASE, DS41_ROPE_ORIG_CTX);
  d->freq_plain = alloc<float>(d->allocations, plain.size());
  d->freq_compress = alloc<float>(d->allocations, compress.size());
  ok = ok && d->freq_plain && d->freq_compress &&
       hipMemcpy(d->freq_plain, plain.data(), plain.size() * 4,
                 hipMemcpyHostToDevice) == hipSuccess &&
       hipMemcpy(d->freq_compress, compress.data(), compress.size() * 4,
                 hipMemcpyHostToDevice) == hipSuccess;

  if (ok) {
    d->shared =
        shared_activations(engine, context, d->score_stride, d->block_stride,
                           before - std::min(before, device_free_bytes()));
    ok = d->shared != nullptr;
  }
  if (!ok) {
    fprintf(stderr, "ds41: decoder allocation failed\n");
    ds41_decoder_destroy(d);
    return nullptr;
  }
  static_cast<Activations&>(*d) = d->shared->views;
  d->views_gen = d->shared->gen;
  if (engine->expert_store) {
    ok = alloc_routes(d, nullptr);
    for (uint32_t l = 0; ok && l < DS41_N_LAYER; ++l)
      ok = hipEventCreateWithFlags(&d->pred_events[l], hipEventDisableTiming) ==
           hipSuccess;
    // Without its buffers the decoder runs without route prediction.
    d->pred_ok = ok;
    // Without it, the store sees the routed experts alone (route_width 0).
    d->ranked_routes =
        alloc<int32_t>(d->allocations, (uint64_t)kRankedRows * kRankedWidth);
    // Without them, routes_ready shows the routes.
    constexpr size_t kCountBytes = 64;
    void* landed = nullptr;
    if (d->host.Allocate(
            &landed,
            kCountBytes + (size_t)kRankedRows * kRankedWidth * sizeof(int32_t),
            hipHostMallocCoherent) == hipSuccess) {
      d->landing.count = new (landed) uint32_t{0};
      d->landed_routes = reinterpret_cast<int32_t*>(
          static_cast<uint8_t*>(landed) + kCountBytes);
    }
    if (ok) {
      const uint64_t joint = DS41_DECODER_MAX_JOINT;
      d->next_mix =
          alloc<float>(d->allocations, joint * (kMixes + 2 * kHc + kHc * kHc));
      d->next_router = alloc<float>(d->allocations, joint * DS41_MAX_EXPERT);
      // Last: its presence enables the decode predictions.
      if (d->next_mix && d->next_router)
        d->next_x = alloc<float>(d->allocations, joint * kDim);
    }
    if (ok && ds41_expert_store_tracing(engine->expert_store)) {
      const uint64_t span = (uint64_t)kTraceSlots * kTraceRows * kTraceK;
      d->trace_ids = alloc<int32_t>(d->allocations, span);
      d->trace_w = alloc<float>(d->allocations, span);
      d->tracing =
          d->trace_ids && d->trace_w && d->next_x &&
          d->host.Allocate(&d->trace_pinned, (size_t)DS41_N_LAYER * span *
                                                 sizeof(int32_t)) == hipSuccess;
    }
  }
  d->route_ticket.done = alloc<uint32_t>(d->allocations, 1);
  if (d->route_ticket.done &&
      hipMemset(d->route_ticket.done, 0, sizeof(uint32_t)) != hipSuccess)
    d->route_ticket.done = nullptr;
  if (hipEventCreateWithFlags(&d->router_start, hipEventDisableTiming) !=
          hipSuccess ||
      hipStreamCreateWithFlags(&d->router_stream, hipStreamNonBlocking) !=
          hipSuccess)
    d->router_stream = nullptr;
  if (hipEventCreateWithFlags(&d->routes_ready, hipEventDisableTiming) !=
      hipSuccess)
    d->routes_ready = nullptr;
  d->host_h.resize((uint64_t)kHc * kDim);
  d->host_ids.resize(DS41_N_EXPERT_USED);
  return d;
}

void ds41_decoder_destroy(ds41_decoder* d) {
  ds41_v41_read_on_finish();
  if (!d)
    return;
  if (d->shared && d->shared->ahead.owner == d)
    join_engram_ahead(*d->shared);
  if (d->pred_pinned && d->engine && d->engine->expert_store)
    ds41_expert_store_predict_flush(d->engine->expert_store);
  for (hipEvent_t event : d->pred_events)
    if (event)
      (void)hipEventDestroy(event);
  if (d->routes_ready)
    (void)hipEventDestroy(d->routes_ready);
  if (d->router_stream) {
    (void)hipStreamSynchronize(d->router_stream);
    (void)hipStreamDestroy(d->router_stream);
  }
  if (d->router_start)
    (void)hipEventDestroy(d->router_start);
  d->lora.reset();  // waits for the plans' last launches
  d->lora_retired.reset();
  for (void* p : d->allocations)
    (void)hipFree(p);
  delete d;
}

uint32_t ds41_decoder_batch_capacity(const ds41_decoder* d) {
  return d && d->shared ? d->shared->views.capacity : 0;
}

namespace {
/* How long a batch would wait for the layer 1 Engram rows of tokens
 * [begin, end) of `tokens`, which follow the decoder's history: a few of
 * those tokens' rows are read on the pool and timed, at the pool's own
 * concurrency. Rows in the page cache or on a fast drive cost next to
 * nothing, a slow drive's about 0.35 ms a token. The rows read stay in the
 * host's row cache for the batch that needs them. */
double engram_wait_ns(ds41_decoder* d, const int* tokens, uint64_t begin,
                      uint64_t end) {
  constexpr uint32_t kSample = 8;
  constexpr uint32_t kLookBack = DS41_ENGRAM_MAX_NGRAM - 1;
  if (end <= begin)
    return 0.0;
  const int32_t* token_map = d->engine->weights->engram_token_map;
  std::vector<int64_t> rows(kSample * DS41_ENGRAM_COLS);
  std::vector<float> values((uint64_t)kSample * kEngramIn);
  std::vector<int64_t> history;
  for (uint32_t i = 0; i < kSample; i++) {
    const uint64_t at = begin + (end - begin) * i / kSample;
    history.clear();
    for (uint64_t t = at - std::min<uint64_t>(at, kLookBack); t < at; t++)
      history.push_back(is_image(d, tokens[t]) ? kEngramDead
                                               : token_map[tokens[t]]);
    int64_t hashed[DS41_N_ENGRAM_LAYER][DS41_ENGRAM_COLS];
    engram_hash_on(d, history, tokens[at], hashed);
    std::copy_n(hashed[0], DS41_ENGRAM_COLS,
                rows.begin() + (std::ptrdiff_t)i * DS41_ENGRAM_COLS);
  }
  EngramPool& pool = d->shared->engram_pool;
  const auto start = std::chrono::steady_clock::now();
  if (!pool.Wait(
          pool.Submit(d->engine, rows.data(), kSample, {.lo = values.data()})))
    return std::numeric_limits<double>::infinity();
  const std::chrono::duration<double, std::nano> took =
      std::chrono::steady_clock::now() - start;
  return took.count() / kSample * (double)(end - begin);
}
}  // namespace

uint32_t ds41_decoder_first_batch(ds41_decoder* d, const int* tokens,
                                  uint64_t n) {
  const uint32_t cap = ds41_decoder_batch_capacity(d);
  /* A TP2 rank must not choose by its own reads: both run the same widths. */
  if (!d || !d->shared || !d->engine || d->engine->tp ||
      n <= DS41_FIRST_PREFILL_BATCH || cap <= DS41_FIRST_PREFILL_BATCH)
    return cap;
  const EngramAhead& ahead = d->shared->ahead;
  if (ahead.tickets[0] != 0 && ahead.owner == d && ahead.pos == d->pos)
    return cap;
  /* The fewest passes, and the least first pass that leaves no more. */
  const uint64_t least = n - (n - 1) / cap * cap;
  if (least <= DS41_FIRST_PREFILL_BATCH)
    return DS41_FIRST_PREFILL_BATCH;
  double pass_ns = DS41_PREFILL_PASS_NS;
  if (d->engine->expert_store)
    pass_ns += ds41_expert_store_pass_wait(
                   ds41_expert_store_get_stats(d->engine->expert_store))
                   .ns;
  /* A narrow first pass hides at most its own compute of that wait: the
   * drive that reads the rows also reads the experts. */
  constexpr double kRowNs = 0.55e6;
  constexpr double kHidden =
      DS41_PREFILL_PASS_NS + DS41_FIRST_PREFILL_BATCH * kRowNs;
  return pass_ns >= kHidden ||
                 engram_wait_ns(d, tokens, DS41_FIRST_PREFILL_BATCH, least) <
                     pass_ns
             ? (uint32_t)least
             : DS41_FIRST_PREFILL_BATCH;
}

uint64_t ds41_decoder_wide_bytes(const ds41_decoder* d, uint64_t rows) {
  return d && d->shared ? wide_extra_bytes(*d->shared, rows) : 0;
}

uint32_t ds41_decoder_prefill_width(const ds41_decoder* d, uint64_t remaining) {
  if (!d)
    return 0;
  /* A streamed prompt needing more than one default pass goes wide: each
   * pass it saves skips a read of the uncached experts its rows route to. */
  return ds41_decoder_wide_bytes(d, 0) && remaining > d->shared->narrow.capacity
             ? d->shared->wide.capacity
             : ds41_decoder_batch_capacity(d);
}

namespace {
void release_wide(SharedActivations& sh) {
  if (!sh.wide_mapped)
    return;
  /* Nothing may still read the wide rows when they are unmapped. */
  join_engram_ahead(sh);
  (void)hipDeviceSynchronize();
  sh.views = sh.narrow;
  sh.gen++;
  for (auto& set : sh.engram_wide)
    for (float*& p : set) {
      if (p)
        (void)hipHostFree(p);
      p = nullptr;
    }
  if (sh.wide.embd_pinned)
    (void)hipHostFree(sh.wide.embd_pinned);
  sh.wide.embd_pinned = nullptr;
  sh.tail_pages.Unmap();
  sh.wide_mapped = false;
}

/* Refreshes a decoder's copy of the shared views after a switch. */
void sync_views(ds41_decoder* d) {
  if (d->views_gen == d->shared->gen)
    return;
  static_cast<Activations&>(*d) = d->shared->views;
  d->views_gen = d->shared->gen;
}
}  // namespace

int ds41_decoder_map_wide(ds41_decoder* d, uint64_t rows) {
  if (!d || !d->shared || !d->shared->wide_va)
    return 1;
  SharedActivations& sh = *d->shared;
  if (sh.wide_mapped)
    return 0;
  /* A pending lookahead read writes the Engram host rows. */
  join_engram_ahead(sh);
  sh.wide_mapped = true;
  const uint32_t mapped = wide_map_rows(sh, rows);
  const double fraction = wide_fraction(sh, mapped);
  const uint64_t extra = mapped - sh.narrow.capacity;
  bool ok = sh.tail_pages.Map(fraction);
  for (auto& set : sh.engram_wide)
    for (float*& p : set)
      ok = ok &&
           hipHostMalloc(&p, extra * kEngramIn * sizeof(float)) == hipSuccess;
  ok = ok && hipHostMalloc(&sh.wide.embd_pinned,
                           mapped * (kDim + kHc) * sizeof(float)) == hipSuccess;
  for (const auto& [p, bytes] : sh.wide_rows)
    ok =
        ok && hipMemset(p, 0, AliasPool::Prefix(bytes, fraction)) == hipSuccess;
  ok = hipDeviceSynchronize() == hipSuccess && ok;
  if (!ok) {
    (void)hipGetLastError();
    fprintf(stderr, "ds41: wide batch rows not mapped\n");
    release_wide(sh);
    return 1;
  }
  sh.views = sh.wide;
  sh.views.capacity = mapped;
  sh.gen++;
  sync_views(d);
  return 0;
}

void ds41_decoder_release_wide(ds41_decoder* d) {
  if (d && d->shared)
    release_wide(*d->shared);
}

void ds41_engine_release_wide(ds41_engine* engine) {
  const std::lock_guard<std::mutex> lock(g_shared_mutex);
  for (const auto& w : g_shared)
    if (auto sh = w.lock(); sh && sh->engine == engine)
      release_wide(*sh);
}

uint32_t ds41_decoder_pos(const ds41_decoder* d) {
  return d ? d->pos : 0;
}

namespace {

/* Every device range that carries state across steps, with its live bytes. */
template<typename Fn>
bool for_each_state(const ds41_decoder* d, uint32_t pos, Fn&& fn) {
  for (uint32_t il = 0; il < DS41_N_LAYER; il++) {
    const LayerState& s = d->layer[il];
    const uint32_t ratio = ds41_layer_compress_ratio(il);
    if (!fn(s.window, (uint64_t)DS41_N_SWA * kHeadDim * sizeof(float)))
      return false;
    if (!s.comp)
      continue;
    const uint64_t rows = pos / ratio;
    if (!fn(s.comp, rows * kCompCodeBytes) ||
        !fn(s.comp_scale, rows * kCompScaleBytes) ||
        !fn(s.index_k, rows * kIndexCodeBytes) ||
        !fn(s.index_scale, rows * kIndexScaleBytes) ||
        !fn(s.pool_kv, (uint64_t)ratio * kHeadDim * sizeof(float)) ||
        !fn(s.pool_score, (uint64_t)ratio * kHeadDim * sizeof(float)))
      return false;
  }
  return true;
}

constexpr uint64_t kStateMagic =
    0x3376615453313453ull;  // "S4STav3": FP4 compressed rows

}  // namespace

uint64_t ds41_decoder_state_bytes(const ds41_decoder* d) {
  if (!d)
    return 0;
  uint64_t bytes =
      4 * sizeof(uint64_t) + d->engram_history.size() * sizeof(int64_t);
  (void)for_each_state(d, d->pos, [&](void*, uint64_t n) {
    bytes += n;
    return true;
  });
  return bytes;
}

int ds41_decoder_save(const ds41_decoder* d, std::vector<uint8_t>* out) {
  if (!d || !out || d->spec_n)
    return 1;
  const uint64_t header[4] = {kStateMagic, d->pos,
                              (uint64_t)(int64_t)d->comp_layer,
                              (uint64_t)d->engram_history.size()};
  out->insert(out->end(), (const uint8_t*)header, (const uint8_t*)(header + 4));
  out->insert(
      out->end(), (const uint8_t*)d->engram_history.data(),
      (const uint8_t*)(d->engram_history.data() + d->engram_history.size()));
  return for_each_state(d, d->pos,
                        [&](void* p, uint64_t bytes) {
                          const size_t at = out->size();
                          out->resize(at + bytes);
                          return hipMemcpy(out->data() + at, p, bytes,
                                           hipMemcpyDeviceToHost) == hipSuccess;
                        })
             ? 0
             : 1;
}

int ds41_decoder_load(ds41_decoder* d, const uint8_t* data, uint64_t size,
                      uint64_t* consumed) {
  if (!d || !data || size < 32)
    return 1;
  uint64_t header[4];
  memcpy(header, data, sizeof(header));
  if (header[0] != kStateMagic || header[1] > d->context ||
      header[3] != header[1])
    return 1;
  uint64_t at = sizeof(header);
  if (size - at < header[3] * sizeof(int64_t))
    return 1;
  std::vector<int64_t> history(header[3]);
  memcpy(history.data(), data + at, header[3] * sizeof(int64_t));
  at += header[3] * sizeof(int64_t);
  const bool ok =
      for_each_state(d, (uint32_t)header[1], [&](void* p, uint64_t bytes) {
        if (size - at < bytes)
          return false;
        const bool copied =
            hipMemcpy(p, data + at, bytes, hipMemcpyHostToDevice) == hipSuccess;
        at += bytes;
        return copied;
      });
  if (!ok)
    return 1;
  d->pos = (uint32_t)header[1];
  d->spec_n = 0;
  d->feature_rows = 0;
  d->comp_layer = (int)(int64_t)header[2];
  d->engram_history = std::move(history);
  if (consumed)
    *consumed = at;
  return 0;
}

uint32_t ds41_layer_state_ratio(uint32_t layer) {
  return layer < DS41_N_LAYER && ds41_layer_is_kv_source(layer)
             ? ds41_layer_compress_ratio(layer)
             : 0;
}

void* ds41_decoder_state_part(ds41_decoder* d, uint32_t layer, int part,
                              uint64_t* bytes) {
  if (!d || layer >= DS41_N_LAYER || !bytes)
    return nullptr;
  LayerState& s = d->layer[layer];
  const uint64_t frontier =
      (uint64_t)ds41_layer_state_ratio(layer) * kHeadDim * sizeof(float);
  switch (part) {
    case DS41_STATE_WINDOW:
      *bytes = (uint64_t)DS41_N_SWA * kHeadDim * sizeof(float);
      return s.window;
    case DS41_STATE_COMP:
      *bytes = kCompCodeBytes;
      return s.comp;
    case DS41_STATE_COMP_SCALE:
      *bytes = kCompScaleBytes;
      return s.comp_scale;
    case DS41_STATE_INDEX_K:
      *bytes = kIndexCodeBytes;
      return s.index_k;
    case DS41_STATE_INDEX_SCALE:
      *bytes = kIndexScaleBytes;
      return s.index_scale;
    case DS41_STATE_POOL_KV:
      *bytes = frontier;
      return s.pool_kv;
    case DS41_STATE_POOL_SCORE:
      *bytes = frontier;
      return s.pool_score;
    default:
      return nullptr;
  }
}

int ds41_decoder_adopt(ds41_decoder* d, const int* tokens, uint32_t n) {
  if (!d || n > d->context || (n && !tokens))
    return 1;
  const int32_t* token_map = d->engine->weights->engram_token_map;
  d->engram_history.resize(n);
  for (uint32_t i = 0; i < n; i++) {
    if (tokens[i] < 0 || tokens[i] >= DS41_N_VOCAB)
      return 1;
    d->engram_history[i] =
        is_image(d, tokens[i]) ? kEngramDead : token_map[tokens[i]];
  }
  d->spec_n = 0;
  /* Every evaluation leaves the last KV source layer here. */
  d->comp_layer = -1;
  for (uint32_t il = 0; n && il < DS41_N_LAYER; il++)
    if (ds41_layer_is_kv_source(il))
      d->comp_layer = (int)il;
  d->pos = n;
  d->feature_rows = 0;
  return 0;
}

int ds41_decoder_set_lookahead(ds41_decoder* d, const int* tokens, uint32_t n) {
  if (!d || (n && !tokens))
    return 1;
  d->lookahead.assign(tokens, tokens + n);
  return 0;
}

int ds41_decoder_reset(ds41_decoder* d) {
  if (!d)
    return 1;
  for (uint32_t il = 0; il < DS41_N_LAYER; il++) {
    const LayerState& s = d->layer[il];
    const uint32_t ratio = ds41_layer_compress_ratio(il);
    const size_t pool = (size_t)ratio * kHeadDim * sizeof(float);
    if (hipMemsetAsync(s.window, 0,
                       (size_t)DS41_N_SWA * kHeadDim * sizeof(float),
                       nullptr) != hipSuccess)
      return 1;
    if (s.pool_kv &&
        (hipMemsetAsync(s.pool_kv, 0, pool, nullptr) != hipSuccess ||
         hipMemsetAsync(s.pool_score, 0, pool, nullptr) != hipSuccess))
      return 1;
  }
  const auto wait = ds41_gpu_wait(d->engine->tp);
  if (hipStreamSynchronize(nullptr) != hipSuccess)
    return 1;
  d->pos = 0;
  d->spec_n = 0;
  d->feature_rows = 0;
  d->comp_layer = -1;
  d->lora_nonfinite = false;
  d->engram_history.clear();
  return 0;
}

namespace {

static_assert(DS41_FIRST_DECODER_LAYER == DS41_CANDIDATE_SOURCE_LAYER &&
                  DS41_KV_SOURCE_LAYERS[DS41_N_KV_SOURCE - 1] ==
                      DS41_FIRST_DECODER_LAYER,
              "bounded replay compresses the first decoder layer's rows");
static_assert(DS41_ENGRAM_LAYERS[DS41_N_ENGRAM_LAYER - 1] <
                      DS41_FIRST_DECODER_LAYER &&
                  DS41_DSPARK_TARGET_LAYER[0] >= DS41_FIRST_DECODER_LAYER,
              "Engram runs every row, DSpark features the replayed ones");

/* The first `skip` rows reach the first decoder layer but no decoder layer
 * runs them: that layer only compresses them (global KV and index keys).
 * The remaining rows move to the front of the batch. */
bool replay_boundary(ds41_decoder* d, uint32_t il, int prev, uint32_t skip,
                     uint32_t n) {
  const ds41_layer_weights* l = &d->engine->weights->layer[il];
  const uint64_t hd = (uint64_t)kHc * kDim;
  const uint32_t kept = n - skip;
  /* A divided pass compresses this rank's rows and exchanges them, and the
   * state of the rows that the decoder layers run on both ranks. */
  const RowShare mine = state_share(d, n);
  if (!mine.all) {
    ds41_tp* tp = d->engine->tp;
    const uint32_t split = std::min(mine.split, skip);
    const uint32_t f = std::min(mine.first, skip),
                   m = std::min(mine.first + mine.count, skip) - f;
    const gufo::distributed::RowArray keys{d->ckv, kHeadDim * sizeof(float)};
    const gufo::distributed::RowArray state[2] = {
        {d->h + skip * hd, hd * sizeof(float)},
        {d->pre[prev] + (uint64_t)skip * kHc, kHc * sizeof(float)}};
    gufo::distributed::StartedRows rows, held;
    if (ds41_v41_hc_state_pass(
            nullptr, nullptr, 0, nullptr, nullptr, d->h + f * hd, nullptr,
            d->pre[prev] + (uint64_t)f * kHc, f32(d, l->attn_norm), d->xn,
            nullptr, f32(d, l->hc_attn_fn), d->mixes, kHc, kDim, DS41_RMS_EPS,
            m) ||
        !linear(d, l->attn_compressor_kv, d->xn,
                d->ckv + (uint64_t)f * kHeadDim, m) ||
        !gufo::distributed::StartRows(*tp->communicator, {&keys, 1}, skip,
                                      split, nullptr, &rows, &tp->error) ||
        (kept && !gufo::distributed::StartRows(*tp->communicator, state, kept,
                                               mine.split - split, nullptr,
                                               &held, &tp->error)))
      return false;
    gufo::distributed::FinishRows(rows, nullptr);
    if (kept)
      gufo::distributed::FinishRows(held, nullptr);
    d->state_divided = false;
  }
  /* The attention input as block() derives it for this many rows. */
  const bool collapsed =
      !mine.all || (skip >= kStatePassTokens
                        ? ds41_v41_hc_state_pass(
                              nullptr, nullptr, 0, nullptr, nullptr, d->h,
                              nullptr, d->pre[prev], f32(d, l->attn_norm),
                              d->xn, nullptr, f32(d, l->hc_attn_fn), d->mixes,
                              kHc, kDim, DS41_RMS_EPS, skip) == 0
                        : ds41_v41_hc_collapse_norm(
                              d->h, d->pre[prev], f32(d, l->attn_norm), d->xn,
                              kHc, kDim, DS41_RMS_EPS, skip) == 0);
  if (!collapsed ||
      (mine.all && !linear(d, l->attn_compressor_kv, d->xn, d->ckv, skip)) ||
      ds41_v41_rms_norm(d->ckv, f32(d, l->attn_compressor_norm), d->latent,
                        skip, kHeadDim, DS41_RMS_EPS) ||
      !store_compressed(d, il, d->pos, skip, 1))
    return false;
  /* h2 and the other pre-mix are free between blocks. */
  if (!copy_dev(d->h2, d->h + skip * hd, kept * hd) ||
      !copy_dev(d->h, d->h2, kept * hd) ||
      !copy_dev(d->pre[prev ^ 1], d->pre[prev] + (uint64_t)skip * kHc,
                (uint64_t)kept * kHc) ||
      !copy_dev(d->pre[prev], d->pre[prev ^ 1], (uint64_t)kept * kHc))
    return false;
  d->pos += skip;
  return true;
}

/* The vocabulary projection of n rows. A TP2 rank projects its rows of the
 * vocabulary and gathers the rest. */
bool project(ds41_decoder* d, const float* x, float* logits, uint32_t n) {
  const ds41_tensor* w = d->engine->weights->output;
  if (!d->engine->tp)
    return linear(d, w, x, logits, n);
  float* own = static_cast<float*>(tp_own(d));
  return linear(d, w, x, own, n) &&
         tp_gather(d, own, logits, n, DS41_N_VOCAB, ds41_tp_split::kVocabRows,
                   sizeof(float));
}

/* A selection's key on a TP2 pair, in 32-bit words (ds41_v41_key_token). */
constexpr uint32_t kKeyWords = sizeof(uint64_t) / sizeof(uint32_t);

/* Queues the selections of the n rows of d->xn into row_argmax, without their
 * logits where the head has a sketch. */
bool head_select(ds41_decoder* d, const ds41_v41_draws& draws, uint32_t n) {
  const ds41_engine* e = d->engine;
  const ds41_tensor* w = e->weights->output;
  if (head_screened(d)) {
    d->shared->selected_rows = n;
    if (!e->tp)
      return ds41_v41_head_select((int)w->type, dev(d, w), e->head_sketch,
                                  d->xn, DS41_N_VOCAB, n, &draws, d->logits,
                                  e->head_scratch, d->row_argmax, 0,
                                  nullptr) == 0;
    /* A TP2 rank selects among its vocabulary rows; read_selections takes the
     * better of the two. */
    auto* keys = static_cast<uint64_t*>(tp_own(d));
    return ds41_v41_head_select(
               (int)w->type, dev(d, w), e->head_sketch, d->xn,
               (uint32_t)(w->elements / w->dim[0]), n, &draws, d->logits,
               e->head_scratch, nullptr,
               (uint32_t)ds41_tp_first(ds41_tp_split::kVocabRows, e->tp->rank),
               keys) == 0 &&
           tp_gather(d, keys, d->row_argmax, n, 2 * kKeyWords, kKeyWords,
                     sizeof(uint32_t));
  }
  return project(d, d->xn, d->logits, n) &&
         ds41_v41_draw_rows(d->logits, DS41_N_VOCAB, n, &draws,
                            d->row_argmax) == 0;
}

/* Waits for head_select's n tokens. */
bool read_selections(ds41_decoder* d, uint32_t n, int32_t* tokens) {
  if (!d->engine->tp || !d->shared->selected_rows)
    return hipMemcpy(tokens, d->row_argmax, n * sizeof(int32_t),
                     hipMemcpyDeviceToHost) == hipSuccess;
  uint64_t keys[kLogitRows][2];
  if (hipMemcpy(keys, d->row_argmax, n * sizeof(keys[0]),
                hipMemcpyDeviceToHost) != hipSuccess)
    return false;
  for (uint32_t r = 0; r < n; r++)
    tokens[r] = ds41_v41_key_token(std::max(keys[r][0], keys[r][1]));
  return true;
}

/* The logits of an evaluation that only selected its tokens. Both ranks of a
 * TP2 pair compute them together, within the call that evaluated the rows. */
bool whole_logits(ds41_decoder* d) {
  const uint32_t n = std::exchange(d->shared->selected_rows, 0u);
  const Activations& v = d->shared->views;
  for (uint32_t r = 0; r < n; r += kDecodeRows)
    if (!project(d, v.xn + (uint64_t)r * kDim,
                 v.logits + (uint64_t)r * DS41_N_VOCAB,
                 std::min(kDecodeRows, n - r)))
      return false;
  ds41_tp* tp = d->engine->tp;
  if (!tp || n == 0)
    return true;
  const auto wait = ds41_gpu_wait(tp);
  return hipDeviceSynchronize() == hipSuccess &&
         tp->communicator->CheckQueued(&tp->error);
}

/* Evaluates n tokens; the decoder layers run the positions from keep_from
 * on (bounded replay; 0 runs every row), whose windows start there. */
int eval_rows(ds41_decoder* d, const int* tokens, uint32_t n,
              uint32_t keep_from, float* logits, uint32_t logit_rows,
              ds41_decoder_layer_fn layer_fn, void* ctx) {
  if (!d)
    return 1;
  d->lora_nonfinite = false;
  if (!tokens || n == 0 || n > ds41_decoder_batch_capacity(d) ||
      logit_rows > n || (logit_rows > kLogitRows && !logits) ||
      d->pos + n > d->context || d->spec_n)
    return 1;
  sync_views(d);
  d->resident_logits = 0;
  d->shared->selected_rows = 0;
  const uint32_t pos0 = d->pos;
  const uint32_t skip = std::clamp(keep_from, pos0, pos0 + n) - pos0;
  const uint32_t kept = n - skip;
  if (logit_rows > kept)
    return 1;
  for (uint32_t t = 0; t < n; t++)
    if (tokens[t] < 0 || tokens[t] >= (int)DS41_N_VOCAB)
      return 1;
  const auto lora_use = lora_submission(d);
  const ds41_weights* w = d->engine->weights;
  const uint64_t hd = (uint64_t)kHc * kDim;
  const size_t history = d->engram_history.size();

  d->image_runs.clear();
  for (uint32_t t = 0; t < n; t++) {
    if (is_image(d, tokens[t])) {
      if (!d->image_runs.empty() && d->image_runs.back().second == pos0 + t)
        d->image_runs.back().second++;
      else
        d->image_runs.emplace_back(pos0 + t, pos0 + t + 1);
    }
  }

  /* A lookahead read made during the previous batch serves this one when it
   * covered at least these tokens after the same history; any other pending
   * lookahead read finishes ahead of this batch in the FIFO pool. */
  SharedActivations& sh = *d->shared;
  EngramAhead& ahead = sh.ahead;
  const bool from_ahead =
      ahead.tickets[0] != 0 && ahead.owner == d && ahead.pos == pos0 &&
      ahead.history == history &&
      engram_tail_matches(ahead.tail, d->engram_history, history) &&
      ahead.tokens.size() >= n &&
      std::equal(tokens, tokens + n, ahead.tokens.begin()) &&
      d->image_runs.empty();

  /* Engram rows, [layer][token][column]; image positions read none. On a
   * lookahead hit we only advance the n-gram history without re-hashing. */
  std::vector<int64_t> engram_rows;
  if (from_ahead) {
    const int32_t* token_map = w->engram_token_map;
    d->engram_history.reserve(history + n);
    for (uint32_t t = 0; t < n; t++)
      d->engram_history.push_back(token_map[tokens[t]]);
  } else {
    engram_rows.resize((uint64_t)DS41_N_ENGRAM_LAYER * n * DS41_ENGRAM_COLS);
    for (uint32_t t = 0; t < n; t++) {
      int64_t rows[DS41_N_ENGRAM_LAYER][DS41_ENGRAM_COLS];
      engram_hash(d, tokens[t], rows);
      if (is_image(d, tokens[t]))
        std::fill_n(&rows[0][0], DS41_N_ENGRAM_LAYER * DS41_ENGRAM_COLS,
                    int64_t{-1});
      for (uint32_t layer = 0; layer < DS41_N_ENGRAM_LAYER; layer++)
        memcpy(&engram_rows[((uint64_t)layer * n + t) * DS41_ENGRAM_COLS],
               rows[layer], sizeof(rows[layer]));
    }
  }
  const int set = from_ahead ? ahead.set : 0;
  uint64_t pending_tickets[DS41_N_ENGRAM_LAYER] = {};
  for (uint32_t slot = 0; slot < DS41_N_ENGRAM_LAYER; slot++) {
    pending_tickets[slot] = ahead.tickets[slot];
    ahead.tickets[slot] = 0;
  }
  const std::vector<int64_t> pending_rows = std::move(ahead.rows);
  ahead.owner = nullptr;
  HostRows engram_src[DS41_N_ENGRAM_LAYER];
  for (uint32_t slot = 0; slot < DS41_N_ENGRAM_LAYER; slot++)
    engram_src[slot] = engram_host_rows(sh, set, slot);

  /* Every Engram layer's rows are read in layer order on the persistent pool
   * while the GPU runs the layers before it. The guard waits before local
   * engram_rows / pending_rows go out of scope. */
  uint64_t engram_tickets[DS41_N_ENGRAM_LAYER] = {};
  for (uint32_t slot = 0; slot < DS41_N_ENGRAM_LAYER; slot++)
    engram_tickets[slot] =
        from_ahead ? pending_tickets[slot]
                   : sh.engram_pool.Submit(
                         d->engine,
                         &engram_rows[(uint64_t)slot * n * DS41_ENGRAM_COLS], n,
                         engram_src[slot]);
  struct EngramGuard {
    EngramPool* pool;
    uint64_t ticket;
    ~EngramGuard() {
      if (ticket)
        (void)pool->Wait(ticket);
    }
  } engram_guard{&sh.engram_pool, engram_tickets[DS41_N_ENGRAM_LAYER - 1]};
  /* The next prompt batch's rows are queued right behind this batch's in the
   * FIFO pool into the other buffer set. */
  if (!d->lookahead.empty() && d->images.empty() &&
      d->lookahead.size() <= ds41_decoder_batch_capacity(d)) {
    const uint32_t m = (uint32_t)d->lookahead.size();
    const size_t tail_keep =
        std::min<size_t>(d->engram_history.size(), DS41_ENGRAM_MAX_NGRAM - 1);
    std::vector<int64_t> hist;
    hist.reserve(tail_keep + m);
    hist.insert(hist.end(), d->engram_history.end() - (std::ptrdiff_t)tail_keep,
                d->engram_history.end());
    ahead.rows.assign((uint64_t)DS41_N_ENGRAM_LAYER * m * DS41_ENGRAM_COLS, 0);
    for (uint32_t t = 0; t < m; t++) {
      int64_t rows[DS41_N_ENGRAM_LAYER][DS41_ENGRAM_COLS];
      engram_hash_on(d, hist, d->lookahead[t], rows);
      for (uint32_t layer = 0; layer < DS41_N_ENGRAM_LAYER; layer++)
        memcpy(&ahead.rows[((uint64_t)layer * m + t) * DS41_ENGRAM_COLS],
               rows[layer], sizeof(rows[layer]));
    }
    ahead.owner = d;
    ahead.pos = pos0 + n;
    ahead.history = d->engram_history.size();
    engram_tail(d->engram_history, ahead.history, ahead.tail);
    ahead.tokens = d->lookahead;
    ahead.set = set ^ 1;
    for (uint32_t slot = 0; slot < DS41_N_ENGRAM_LAYER; slot++)
      ahead.tickets[slot] = sh.engram_pool.Submit(
          d->engine, ahead.rows.data() + (uint64_t)slot * m * DS41_ENGRAM_COLS,
          m, engram_host_rows(sh, ahead.set, slot));
  }

  /* Embedding, replicated over the hc residual streams; layer 0 pre-mix is
   * one-hot. */
  const ds41_tensor* embd = w->token_embd;
  const uint64_t row_bytes = embd->bytes / DS41_N_VOCAB;
  float* embd_rows = d->embd_pinned;
  /* Long batches dequantize their rows on a few threads. */
  auto dequant_rows = [&](uint32_t begin, uint32_t end) {
    bool rows_ok = true;
    for (uint32_t t = begin; t < end && rows_ok; t++)
      rows_ok = dequant_row(embd->type,
                            host(d, embd) + (uint64_t)tokens[t] * row_bytes,
                            embd_rows + t * kDim, kDim);
    return rows_ok;
  };
  embd_will_need(d, embd, tokens, n);
  constexpr uint32_t kDequantThreads = 4, kDequantMinRows = 256;
  const uint32_t parts = n >= kDequantMinRows ? kDequantThreads : 1,
                 step = (n + parts - 1) / parts;
  std::future<bool> dequant_parts[kDequantThreads - 1];
  for (uint32_t i = 1; i < parts; i++)
    dequant_parts[i - 1] =
        std::async(std::launch::async, dequant_rows, std::min(n, i * step),
                   std::min(n, (i + 1) * step));
  bool ok = dequant_rows(0, std::min(n, step));
  for (uint32_t i = 1; i < parts; i++)
    ok = dequant_parts[i - 1].get() && ok;
  /* One upload into xn (free until the first block), then one kernel to
   * replicate across the hc streams and initialize the one-hot pre-mix. */
  ok =
      ok && hipMemcpyAsync(d->xn, embd_rows, (uint64_t)n * kDim * sizeof(float),
                           hipMemcpyHostToDevice, 0) == hipSuccess;
  /* Image rows replace their placeholder embeddings (merge_image_embeddings).
   */
  for (const ds41_image_span& image : d->images) {
    const uint32_t first = std::max(image.pos, pos0),
                   end = std::min(image.pos + image.rows, pos0 + n);
    if (first < end && ok)
      ok = hipMemcpyAsync(d->xn + (uint64_t)(first - pos0) * kDim,
                          image.data + (uint64_t)(first - image.pos) * kDim,
                          (uint64_t)(end - first) * kDim * sizeof(float),
                          hipMemcpyDeviceToDevice, 0) == hipSuccess;
  }
  ok = ok && ds41_v41_init_hc(d->xn, d->h, d->pre[0], kHc, kDim, n) == 0;
  d->pass_end = kept ? DS41_N_LAYER : DS41_FIRST_DECODER_LAYER;
  d->trace_tail = skip && kept <= kTraceRows ? kept : 0;
  d->state_divided = d->engine->tp && skip && n >= kDivideStateRows &&
                     !layer_fn && !d->tracing;
  ok = ok && predict_first_layer(d, n);

  const int prev = 0;
  const uint32_t feature_rows = std::min(kept, DS41_DSPARK_FEATURE_ROWS);
  d->feature_rows = 0;
  d->window_floor = keep_from;
  /* layer_fn reads the last row's routes. */
  d->last_ffn_rows = layer_fn ? std::max(logit_rows, 1u) : logit_rows;
  uint32_t rows = n;   // rows of the current layer
  bool mixed = false;  // the previous block made this layer's attention mixes
  for (uint32_t il = 0; il < DS41_N_LAYER && ok; il++) {
    if (il == DS41_FIRST_DECODER_LAYER && skip) {
      ok = replay_boundary(d, il, prev, skip, n);
      rows = kept;
      if (!ok || !kept)
        break;
    }
    const int slot = ds41_layer_engram_slot(il);
    if (slot >= 0)
      ok = sh.engram_pool.Wait(engram_tickets[slot]) &&
           engram(d, il, engram_src[slot], n);
    if (d->features) {
      for (uint32_t f = 0; f < DS41_DSPARK_TARGET_LAYERS && ok; f++)
        if (il == DS41_DSPARK_TARGET_LAYER[f])
          ok = ds41_v41_hc_mean(d->h + (uint64_t)(rows - feature_rows) * hd,
                                d->features + (uint64_t)f * kDim,
                                (uint64_t)DS41_DSPARK_TARGET_LAYERS * kDim, kHc,
                                kDim, feature_rows) == 0;
    }
    /* block() leaves this layer's FFN pre-mix in pre[prev]. */
    ok = ok && block(d, il, prev, prev ^ 1, rows, nullptr, &mixed,
                     next_layer(d, il, skip != 0));
    if (ok && layer_fn) {
      ok = hipMemcpy(d->host_h.data(), d->h + (rows - 1) * hd,
                     hd * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess &&
           hipMemcpy(d->host_ids.data(),
                     d->route_ids + (uint64_t)(rows - 1) * DS41_N_EXPERT_USED,
                     d->host_ids.size() * sizeof(int32_t),
                     hipMemcpyDeviceToHost) == hipSuccess;
      if (ok)
        layer_fn(ctx, il, d->host_h.data(), d->host_ids.data());
    }
  }
  d->window_floor = 0;
  d->pass_end = DS41_N_LAYER;
  d->trace_tail = 0;
  d->state_divided = false;
  d->last_ffn_rows = UINT32_MAX;
  /* From here on this thread only launches and waits for the launches. */
  const auto wait = ds41_gpu_wait(d->engine->tp);

  /* Final mix and norm for the requested rows, then the vocabulary projection
   * in passes. */
  const uint32_t first = rows - logit_rows;
  if (ok && logit_rows) {
    ok = ds41_v41_hc_collapse_norm(d->h + first * hd,
                                   d->pre[prev] + (uint64_t)first * kHc,
                                   f32(d, w->output_norm), d->xn, kHc, kDim,
                                   DS41_RMS_EPS, logit_rows) == 0;
    const bool select = d->draws && d->argmax_out && !logits;
    if (ok && select)
      ok = head_select(d, *d->draws, logit_rows) &&
           (!reads_on(d, n) ||
            (d->follower.count ? ds41_v41_read_on(&d->follower) == 0
                               : read_on_pass(d, d->pos + n))) &&
           lora_queue_check(d, logit_rows,
                            reinterpret_cast<uint32_t*>(d->row_argmax));
    for (uint32_t r = 0; r < logit_rows && ok && !select; r += kLogitRows) {
      const uint32_t rows = std::min(kLogitRows, logit_rows - r);
      ok = project(d, d->xn + (uint64_t)r * kDim, d->logits, rows);
      if (ok && d->argmax_out) {
        ok = (d->draws ? ds41_v41_draw_rows(d->logits, DS41_N_VOCAB, rows,
                                            d->draws, d->row_argmax)
                       : ds41_v41_argmax_rows(d->logits, DS41_N_VOCAB, rows,
                                              d->row_argmax + r)) == 0 &&
             lora_queue_check(d, rows,
                              reinterpret_cast<uint32_t*>(d->row_argmax + r));
      } else if (ok) {
        ok = lora_queue_check(d, rows, nullptr);
      }
      ok = ok &&
           (!logits || hipMemcpy(logits + (uint64_t)r * DS41_N_VOCAB, d->logits,
                                 (uint64_t)rows * DS41_N_VOCAB * sizeof(float),
                                 hipMemcpyDeviceToHost) == hipSuccess);
      if (ok && !d->argmax_out)
        ok = lora_read_status(d, rows);
    }
    if (ok && d->argmax_out) {
      ok = read_selections(d, logit_rows, d->argmax_out);
      if (ok && d->lora &&
          std::any_of(d->argmax_out, d->argmax_out + logit_rows,
                      [](int32_t id) { return id < 0; })) {
        d->lora_nonfinite = true;
        ok = false;
      }
    }
  }
  ok = ok && ((logit_rows && (logits || d->argmax_out || d->lora)) ||
              hipDeviceSynchronize() == hipSuccess);
  /* A TP2 rank's queued exchanges have all run once the stream drained. */
  if (ds41_tp* tp = d->engine->tp) {
    if (!ok)
      (void)hipDeviceSynchronize();
    const bool queued = tp->communicator->CheckQueued(&tp->error);
    if ((!ok || !queued) && !tp->error.empty())
      fprintf(stderr, "ds41: TP exchange failed: %s\n", tp->error.c_str());
    ok = ok && queued;
    tp->error.clear();
  }
  if (!ok) {
    /* The device state is partial; callers reset or reload before reuse. */
    d->engram_history.resize(history);
    d->pos = pos0;
    return 1;
  }
  d->resident_logits = logit_rows <= kLogitRows ? logit_rows : 0;
  d->logits_row0 = 0;
  d->logits_gen = ++d->shared->logits_gen;
  if (d->features) {
    d->feature_pos0 = pos0 + n - feature_rows;
    d->feature_rows = feature_rows;
  }
  d->pos = pos0 + n;
  return 0;
}

/* alloc for a buffer first used between passes: clearing it waits for the
 * GPU. */
template<typename T>
T* alloc_between_passes(ds41_decoder* d, uint64_t count) {
  const auto wait = ds41_gpu_wait(d->engine->tp);
  return alloc<T>(d->allocations, count);
}

}  // namespace

void ds41_decoder_set_images(ds41_decoder* d, const ds41_image_span* images,
                             size_t n_images) {
  if (d)
    d->images.assign(images, images + (images ? n_images : 0));
}

int ds41_decoder_eval(ds41_decoder* d, const int* tokens, uint32_t n,
                      float* logits, uint32_t logit_rows,
                      ds41_decoder_layer_fn layer_fn, void* ctx) {
  return eval_rows(d, tokens, n, 0, logits, logit_rows, layer_fn, ctx);
}

int ds41_decoder_eval_prompt(ds41_decoder* d, const int* tokens, uint32_t n,
                             uint32_t prompt_end, float* logits,
                             uint32_t logit_rows) {
  if (!d || prompt_end < d->pos + n)
    return 1;
  const uint32_t keep_from = prompt_end > DS41_DECODER_REPLAY_ROWS
                                 ? prompt_end - DS41_DECODER_REPLAY_ROWS
                                 : 0;
  d->decode_rows = kPromptDecodeRows;
  const int rc =
      eval_rows(d, tokens, n, keep_from, logits, logit_rows, nullptr, nullptr);
  d->decode_rows = kDecodeRows;
  return rc;
}

bool ds41_decoder_in_pass_captures(const ds41_decoder* d) {
  return d && !d->engine->exact_prefill;
}

int ds41_decoder_set_captures(ds41_decoder* d, const uint32_t* positions,
                              uint32_t n) {
  if (!d || n > DS41_DECODER_MAX_CAPTURES || (n && !positions))
    return 1;
  d->capture_n = 0;
  if (n && !d->capture_rings)
    d->capture_rings = alloc_between_passes<float>(
        d, (uint64_t)DS41_DECODER_MAX_CAPTURES * DS41_FIRST_DECODER_LAYER *
               DS41_N_SWA * kHeadDim);
  if (n && !d->capture_rings)
    return 1;
  for (uint32_t i = 0; i < n; i++) {
    d->capture_pos[i] = positions[i];
    d->capture_held[i] = false;
  }
  d->capture_n = n;
  return 0;
}

void* ds41_decoder_capture_window(const ds41_decoder* d, uint32_t index,
                                  uint32_t layer) {
  return d && index < d->capture_n && d->capture_held[index] &&
                 layer < DS41_FIRST_DECODER_LAYER
             ? capture_ring(d, index, layer)
             : nullptr;
}

/* The device rows for row_argmax, allocated on first use: a token each, or on
 * a TP2 pair both ranks' keys. */
static bool ensure_row_argmax(ds41_decoder* d) {
  if (!d->row_argmax)
    d->row_argmax =
        alloc_between_passes<int32_t>(d, (uint64_t)kLogitRows * 2 * kKeyWords);
  return d->row_argmax != nullptr;
}

int ds41_decoder_eval_argmax(ds41_decoder* d, const int* tokens, uint32_t n,
                             float* logits, uint32_t logit_rows,
                             int32_t* argmax, const ds41_v41_draws* draws) {
  if (!d || (argmax && (logit_rows > kLogitRows || !ensure_row_argmax(d))))
    return 1;
  d->argmax_out = argmax;
  d->draws = draws;
  const int rc =
      eval_rows(d, tokens, n, 0, logits, logit_rows, nullptr, nullptr);
  d->argmax_out = nullptr;
  d->draws = nullptr;
  return rc;
}

bool ds41_decoder_read_ahead(ds41_decoder* d) {
  return read_on_pass(d, d->pos);
}

void ds41_decoder_follow(ds41_decoder* d, const ds41_v41_read_on_list* next) {
  d->follower = *next;
}

int ds41_decoder_eval_speculative(ds41_decoder* d, const int* tokens,
                                  uint32_t n, float* logits, int32_t* argmax,
                                  const ds41_v41_draws* draws) {
  static_assert(DS41_DECODER_MAX_SPECULATIVE <= DS41_V41_GEMV_MAX_TOKENS &&
                DS41_DECODER_MAX_SPECULATIVE <=
                    DS41_V41_ATTN_SPLIT_MAX_TOKENS &&
                DS41_DECODER_MAX_SPECULATIVE <= kLogitRows);
  if (!d || d->spec_n || n == 0 || n > DS41_DECODER_MAX_SPECULATIVE ||
      (argmax && !ensure_row_argmax(d)))
    return 1;
  d->spec_pos0 = d->pos;
  d->spec_eval = true;
  d->argmax_out = argmax;
  d->draws = draws;
  /* Every row keeps single-token arithmetic, as serial decode would. */
  d->decode_rows = DS41_DECODER_MAX_SPECULATIVE;
  const int rc = ds41_decoder_eval(d, tokens, n, logits, n, nullptr, nullptr);
  d->decode_rows = kDecodeRows;
  d->spec_eval = false;
  d->argmax_out = nullptr;
  d->draws = nullptr;
  if (rc == 0)
    d->spec_n = n;
  return rc;
}

int ds41_decoder_eval_joint(ds41_decoder* const* ds, const int* const* tokens,
                            const uint32_t* ns, uint32_t count,
                            float* const* logits, int32_t* const* argmax,
                            const ds41_v41_draws* const* draws) {
  static_assert(DS41_DECODER_MAX_JOINT <= DS41_V41_GEMV_MAX_TOKENS &&
                DS41_DECODER_MAX_JOINT <= kMinCapacity &&
                DS41_DECODER_MAX_JOINT <= kLogitRows &&
                DS41_DECODER_MAX_JOINT <= DS41_V41_ATTN_SPLIT_MAX_TOKENS);
  /* A TP2 rank evaluates one session at a time. */
  if (!ds || !tokens || !ns || count == 0 || !ds[0] || ds[0]->engine->tp)
    return 1;
  ds41_decoder* lead = ds[0];
  if (lead)
    lead->lora_nonfinite = false;
  uint32_t total = 0;
  for (uint32_t i = 0; i < count; i++) {
    ds41_decoder* d = ds[i];
    if (!d || !tokens[i] || d->spec_n || ns[i] == 0 ||
        ns[i] > DS41_DECODER_MAX_SPECULATIVE || d->pos + ns[i] > d->context)
      return 1;
    for (uint32_t j = 0; j < i; j++)
      if (ds[j] == d)
        return 1;
    for (uint32_t t = 0; t < ns[i]; t++)
      if (tokens[i][t] < 0 || tokens[i][t] >= (int)DS41_N_VOCAB)
        return 1;
    if (d->shared != lead->shared ||
        !gufo::hip::DeviceLoraPlan::Compatible(d->lora.get(), lead->lora.get()))
      return 2;
    for (uint32_t t = 0; t < ns[i]; t++)
      if (is_image(d, tokens[i][t]))
        return 2;
    total += ns[i];
  }
  if (total > DS41_DECODER_MAX_JOINT)
    return 2;
  sync_views(lead);
  lead->shared->selected_rows = 0;
  const auto lora_use = lora_submission(lead);
  const ds41_weights* w = lead->engine->weights;
  const uint64_t hd = (uint64_t)kHc * kDim;
  const bool backup_pools = lead->lora != nullptr;
  if (backup_pools && !lora_joint_pools(ds, count, false))
    return 1;

  /* Engram rows, [layer][row][column], from each session's history. */
  std::vector<uint32_t> first(count);
  std::vector<size_t> history(count);
  std::vector<int64_t> engram_rows((uint64_t)DS41_N_ENGRAM_LAYER * total *
                                   DS41_ENGRAM_COLS);
  for (uint32_t i = 0, r = 0; i < count; r += ns[i++]) {
    ds41_decoder* d = ds[i];
    first[i] = r;
    history[i] = d->engram_history.size();
    for (uint32_t t = 0; t < ns[i]; t++) {
      int64_t rows[DS41_N_ENGRAM_LAYER][DS41_ENGRAM_COLS];
      engram_hash(d, tokens[i][t], rows);
      for (uint32_t layer = 0; layer < DS41_N_ENGRAM_LAYER; layer++)
        memcpy(
            &engram_rows[((uint64_t)layer * total + r + t) * DS41_ENGRAM_COLS],
            rows[layer], sizeof(rows[layer]));
    }
  }
  /* A pending prompt lookahead read may write these buffers. */
  join_engram_ahead(*lead->shared);
  uint64_t engram_tickets[DS41_N_ENGRAM_LAYER] = {};
  for (uint32_t slot = 0; slot < DS41_N_ENGRAM_LAYER; slot++)
    engram_tickets[slot] = lead->shared->engram_pool.Submit(
        lead->engine, &engram_rows[(uint64_t)slot * total * DS41_ENGRAM_COLS],
        total, HostRows{lead->engram_pinned[slot]});
  struct EngramGuard {
    EngramPool* pool;
    uint64_t ticket;
    ~EngramGuard() {
      if (ticket)
        (void)pool->Wait(ticket);
    }
  } engram_guard{&lead->shared->engram_pool,
                 engram_tickets[DS41_N_ENGRAM_LAYER - 1]};

  /* Embedding, replicated over the hc residual streams; layer 0 pre-mix is
   * one-hot. */
  const ds41_tensor* embd = w->token_embd;
  const uint64_t row_bytes = embd->bytes / DS41_N_VOCAB;
  float* embd_rows = lead->embd_pinned;
  bool ok = true;
  for (uint32_t i = 0; i < count && ok; i++)
    for (uint32_t t = 0; t < ns[i] && ok; t++) {
      const uint64_t r = first[i] + t;
      ok = dequant_row(embd->type,
                       host(lead, embd) + (uint64_t)tokens[i][t] * row_bytes,
                       embd_rows + r * kDim, kDim);
    }
  ok = ok &&
       hipMemcpyAsync(lead->xn, embd_rows,
                      (uint64_t)total * kDim * sizeof(float),
                      hipMemcpyHostToDevice, 0) == hipSuccess &&
       ds41_v41_init_hc(lead->xn, lead->h, lead->pre[0], kHc, kDim, total) == 0;

  /* Each session's views start at its rows; every one takes the decode paths.
   */
  for (uint32_t i = 0; i < count; i++) {
    ds41_decoder* d = ds[i];
    static_cast<Activations&>(*d) =
        rows_view(d->shared->views, d->mask_words, n_expert(d), first[i]);
    d->decode_rows = DS41_DECODER_MAX_JOINT;
    d->spec_pos0 = d->pos;
    d->spec_eval = true;
    d->resident_logits = 0;
    d->feature_rows = 0;
    d->image_runs.clear();
  }
  const Joint joint{ds, ns, count};
  const int prev = 0;
  bool mixed = false;  // the previous block made this layer's attention mixes
  for (uint32_t il = 0; il < DS41_N_LAYER && ok; il++) {
    const int slot = ds41_layer_engram_slot(il);
    if (slot >= 0)
      ok = lead->shared->engram_pool.Wait(engram_tickets[slot]) &&
           engram(lead, il, HostRows{lead->engram_pinned[slot]}, total);
    for (uint32_t i = 0; i < count && ok; i++) {
      ds41_decoder* d = ds[i];
      const uint32_t feature_rows = std::min(ns[i], DS41_DSPARK_FEATURE_ROWS);
      for (uint32_t f = 0; d->features && f < DS41_DSPARK_TARGET_LAYERS && ok;
           f++)
        if (il == DS41_DSPARK_TARGET_LAYER[f])
          ok = ds41_v41_hc_mean(d->h + (uint64_t)(ns[i] - feature_rows) * hd,
                                d->features + (uint64_t)f * kDim,
                                (uint64_t)DS41_DSPARK_TARGET_LAYERS * kDim, kHc,
                                kDim, feature_rows) == 0;
    }
    ok = ok && block(lead, il, prev, prev ^ 1, total, &joint, &mixed,
                     next_layer(lead, il, false));
  }

  /* Final mix and norm, the vocabulary projection, and each session's rows.
   * A session without draws needs its logits, and takes argmaxes. */
  if (ok)
    ok = ds41_v41_hc_collapse_norm(lead->h, lead->pre[prev],
                                   f32(lead, w->output_norm), lead->xn, kHc,
                                   kDim, DS41_RMS_EPS, total) == 0;
  bool select = argmax && draws && !logits;
  ds41_v41_draws all{};
  for (uint32_t i = 0; i < count && argmax && draws; i++) {
    select = select && draws[i];
    for (uint32_t t = 0; t < ns[i] && draws[i]; t++) {
      all.temperature[first[i] + t] = draws[i]->temperature[t];
      all.key[first[i] + t] = draws[i]->key[t];
    }
  }
  if (ok && !select)
    ok = linear(lead, w->output, lead->xn, lead->logits, total);
  int32_t ids[DS41_DECODER_MAX_JOINT];
  if (ok && argmax) {
    ok = ensure_row_argmax(lead) &&
         (select ? head_select(lead, all, total)
                 : ds41_v41_draw_rows(lead->logits, DS41_N_VOCAB, total, &all,
                                      lead->row_argmax) == 0) &&
         lora_queue_check(lead, total,
                          reinterpret_cast<uint32_t*>(lead->row_argmax));
  } else if (ok) {
    ok = lora_queue_check(lead, total, nullptr);
  }
  bool copied_any = false;
  for (uint32_t i = 0; i < count && ok; i++)
    if (logits && logits[i]) {
      ok =
          hipMemcpy(logits[i], lead->logits + (uint64_t)first[i] * DS41_N_VOCAB,
                    (uint64_t)ns[i] * DS41_N_VOCAB * sizeof(float),
                    hipMemcpyDeviceToHost) == hipSuccess;
      copied_any = true;
    }
  if (ok && argmax) {
    ok = hipMemcpy(ids, lead->row_argmax, total * sizeof(int32_t),
                   hipMemcpyDeviceToHost) == hipSuccess;
    if (ok && lead->lora &&
        std::any_of(ids, ids + total, [](int32_t id) { return id < 0; })) {
      lead->lora_nonfinite = true;
      ok = false;
    }
  } else if (ok) {
    ok = lora_read_status(lead, total);
  }
  for (uint32_t i = 0; i < count && ok && argmax; i++)
    if (argmax[i])
      memcpy(argmax[i], ids + first[i], ns[i] * sizeof(int32_t));
  ok = ok && (copied_any || argmax || lead->lora ||
              hipDeviceSynchronize() == hipSuccess);
  const uint64_t gen = ok ? ++lead->shared->logits_gen : 0;
  for (uint32_t i = 0; i < count; i++) {
    ds41_decoder* d = ds[i];
    static_cast<Activations&>(*d) = d->shared->views;
    d->decode_rows = kDecodeRows;
    d->spec_eval = false;
    if (!ok) {
      /* The device state is partial; callers reset or reload before reuse. */
      d->engram_history.resize(history[i]);
      continue;
    }
    d->resident_logits = ns[i];
    d->logits_row0 = first[i];
    d->logits_gen = gen;
    if (d->features) {
      const uint32_t feature_rows = std::min(ns[i], DS41_DSPARK_FEATURE_ROWS);
      d->feature_pos0 = d->pos + ns[i] - feature_rows;
      d->feature_rows = feature_rows;
    }
    d->pos += ns[i];
    d->spec_n = ns[i];
  }
  if (!ok && lead->lora_nonfinite) {
    lead->lora_nonfinite = false;
    if (backup_pools && !lora_joint_pools(ds, count, true))
      return 1;
    return 3;
  }
  return ok ? 0 : 1;
}

bool ds41_decoder_install_lora(
    ds41_decoder* d, const gufo::hip::DeviceLoraModel& model,
    std::shared_ptr<const gufo::ext::TextLoraSelection> selection) {
  const bool changed = gufo::hip::DeviceLoraPlan::Install(
      d->lora, d->lora_retired, model, (size_t)DS41_N_LAYER * DS41_N_LORA_SITES,
      std::move(selection),
      {d->lora_scratch, (size_t)kLoraRows * gufo::hip::kLowRankMaxRank});
  if (changed)
    d->lora_nonfinite = false;
  return changed;
}

gufo::hip::DeviceLoraPlan* ds41_decoder_lora(const ds41_decoder* d) {
  return d ? d->lora.get() : nullptr;
}

bool ds41_decoder_lora_nonfinite(const ds41_decoder* d) {
  return d && d->lora_nonfinite;
}

void ds41_decoder_clear_lora_nonfinite(ds41_decoder* d) {
  if (d)
    d->lora_nonfinite = false;
}

bool ds41_decoder_selected_only(const ds41_decoder* d) {
  return d && d->shared->selected_rows != 0;
}

int ds41_decoder_commit(ds41_decoder* d, uint32_t keep) {
  if (!d || !d->spec_n || keep == 0 || keep > d->spec_n)
    return 1;
  const uint32_t pos0 = d->spec_pos0;
  const uint32_t end = pos0 + keep;
  d->spec_n = 0;
  CopyQueue q;
  for (uint32_t il = 0; il < DS41_N_LAYER; il++) {
    LayerState& s = d->layer[il];
    queue_window(q, s, spec_rows(d, d->spec_window, il, 0), pos0, keep);
    const uint32_t ratio = ds41_layer_compress_ratio(il);
    if (!s.pool_kv || ratio < 2)
      continue;
    /* The frontier holds the positions of the kept tokens' unfinished group,
     * slot pos % ratio. Ratio 2 keeps at most the last kept token, which is
     * in the batch; older pending positions would need the earlier frontier. */
    for (uint32_t pos = end - end % ratio; pos < end; pos++) {
      if (pos < pos0)
        return 1;
      const uint64_t row = (uint64_t)(pos - pos0) * kHeadDim;
      const uint64_t slot = (uint64_t)(pos % ratio) * kHeadDim;
      q.add(s.pool_kv + slot, spec_rows(d, d->spec_pool, il, 0) + row,
            kHeadDim);
      q.add(s.pool_score + slot, spec_rows(d, d->spec_pool, il, 1) + row,
            kHeadDim);
    }
  }
  /* The copies stay queued ahead of the next evaluation; a batch's sessions
   * do their host work meanwhile. */
  if (!q.flush())
    return 1;
  d->pos = end;
  d->engram_history.resize(end);
  return 0;
}

int ds41_decoder_step(ds41_decoder* d, int token, float* logits,
                      ds41_decoder_layer_fn layer_fn, void* ctx) {
  return ds41_decoder_eval(d, &token, 1, logits, logits ? 1 : 0, layer_fn, ctx);
}

bool ds41_decoder_sample(ds41_decoder* d, uint32_t row,
                         const ds41_v41_proposal* q, const uint32_t* mask,
                         uint32_t mask_words, float temperature, double u,
                         double u2, ds41_v41_sample_result* out) {
  if (!d || row >= d->resident_logits || d->logits_gen != d->shared->logits_gen)
    return false;
  if (!d->sample_scratch)
    d->sample_scratch =
        alloc_between_passes<uint8_t>(d, DS41_V41_SAMPLE_SCRATCH_BYTES);
  constexpr uint32_t kWords = (DS41_N_VOCAB + 31) / 32;
  if (mask) {
    if (mask_words != kWords)
      return false;
    if (!d->sample_mask)
      d->sample_mask = alloc_between_passes<uint32_t>(d, kWords);
    if (!d->sample_mask)
      return false;
    if (d->sample_mask_words.size() != kWords ||
        memcmp(d->sample_mask_words.data(), mask, kWords * sizeof(uint32_t)) !=
            0) {
      d->sample_mask_words.clear();
      const auto wait = ds41_gpu_wait(d->engine->tp);
      if (hipMemcpy(d->sample_mask, mask, kWords * sizeof(uint32_t),
                    hipMemcpyHostToDevice) != hipSuccess) {
        (void)hipGetLastError();
        return false;
      }
      d->sample_mask_words.assign(mask, mask + kWords);
    }
  }
  if (!whole_logits(d))
    return false;
  const auto wait = ds41_gpu_wait(d->engine->tp);
  const float* logits =
      d->shared->views.logits + (uint64_t)(d->logits_row0 + row) * DS41_N_VOCAB;
  return d->sample_scratch &&
         ds41_v41_sample_row(logits, DS41_N_VOCAB, q,
                             mask ? d->sample_mask : nullptr, temperature, u,
                             u2, d->sample_scratch, out) == 0;
}

bool ds41_decoder_softmax_totals(ds41_decoder* d, uint32_t row,
                                 float temperature, double* maximum,
                                 double* sum) {
  if (!d || row >= d->resident_logits || d->logits_gen != d->shared->logits_gen)
    return false;
  if (!d->sample_scratch)
    d->sample_scratch =
        alloc_between_passes<uint8_t>(d, DS41_V41_SAMPLE_SCRATCH_BYTES);
  if (!whole_logits(d))
    return false;
  const auto wait = ds41_gpu_wait(d->engine->tp);
  const float* logits =
      d->shared->views.logits + (uint64_t)(d->logits_row0 + row) * DS41_N_VOCAB;
  return d->sample_scratch &&
         ds41_v41_softmax_totals(logits, DS41_N_VOCAB, temperature,
                                 d->sample_scratch, maximum, sum) == 0;
}

bool ds41_decoder_argmax(ds41_decoder* d, uint32_t row, int32_t* token) {
  if (!d || !token || row >= d->resident_logits ||
      d->logits_gen != d->shared->logits_gen || !ensure_row_argmax(d))
    return false;
  if (!whole_logits(d))
    return false;
  const auto wait = ds41_gpu_wait(d->engine->tp);
  const float* logits =
      d->shared->views.logits + (uint64_t)(d->logits_row0 + row) * DS41_N_VOCAB;
  return ds41_v41_argmax_rows(logits, DS41_N_VOCAB, 1, d->row_argmax) == 0 &&
         hipMemcpy(token, d->row_argmax, sizeof(int32_t),
                   hipMemcpyDeviceToHost) == hipSuccess;
}

bool ds41_decoder_draw(ds41_decoder* d, uint32_t row, const float* host_row,
                       const ds41_v41_draws& draws, int32_t* token) {
  if (!d || !token || !ensure_row_argmax(d))
    return false;
  const float* logits = nullptr;
  if (row < d->resident_logits && d->logits_gen == d->shared->logits_gen) {
    if (!whole_logits(d))
      return false;
    logits = d->shared->views.logits +
             (uint64_t)(d->logits_row0 + row) * DS41_N_VOCAB;
  } else {
    if (!host_row)
      return false;
    if (!d->draw_row)
      d->draw_row = alloc_between_passes<float>(d, DS41_N_VOCAB);
    const auto wait = ds41_gpu_wait(d->engine->tp);
    if (!d->draw_row ||
        hipMemcpy(d->draw_row, host_row, DS41_N_VOCAB * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess)
      return false;
    logits = d->draw_row;
  }
  const auto wait = ds41_gpu_wait(d->engine->tp);
  return ds41_v41_draw_rows(logits, DS41_N_VOCAB, 1, &draws, d->row_argmax) ==
             0 &&
         hipMemcpy(token, d->row_argmax, sizeof(int32_t),
                   hipMemcpyDeviceToHost) == hipSuccess;
}

bool ds41_decoder_copy_logits(ds41_decoder* d, uint32_t row, float* out) {
  if (!d || !out || row >= d->resident_logits ||
      d->logits_gen != d->shared->logits_gen)
    return false;
  if (!whole_logits(d))
    return false;
  const auto wait = ds41_gpu_wait(d->engine->tp);
  const float* logits =
      d->shared->views.logits + (uint64_t)(d->logits_row0 + row) * DS41_N_VOCAB;
  return hipMemcpy(out, logits, DS41_N_VOCAB * sizeof(float),
                   hipMemcpyDeviceToHost) == hipSuccess;
}

uint64_t ds41_decoder_features_bytes() {
  return (uint64_t)DS41_DSPARK_FEATURE_ROWS * DS41_DSPARK_TARGET_LAYERS * kDim *
         sizeof(float);
}

bool ds41_decoder_enable_features(ds41_decoder* d) {
  if (!d)
    return false;
  if (!d->features)
    d->features = alloc<float>(d->allocations,
                               ds41_decoder_features_bytes() / sizeof(float));
  d->feature_rows = 0;
  return d->features != nullptr;
}

const float* ds41_decoder_features(const ds41_decoder* d, uint32_t* pos0,
                                   uint32_t* rows) {
  *pos0 = d->feature_pos0;
  *rows = d->feature_rows;
  return d->features;
}

bool ds41_v41_linear(uint32_t type, const void* w, uint32_t rows, uint32_t k,
                     const float* x, float* out, uint32_t n, bool prompt) {
  return linear_raw(type, w, rows, k, x, out, n,
                    prompt ? kPromptDecodeRows : kDecodeRows);
}

bool ds41_decoder_output_head(const ds41_decoder* d, const float* x,
                              float* logits, uint32_t n) {
  return linear(d, d->engine->weights->output, x, logits, n);
}

uint64_t ds41_engine_head_sketch_bytes(const ds41_engine* engine) {
  const ds41_tensor* w =
      engine && engine->weights ? engine->weights->output : nullptr;
  if (!w || w->dim[0] == 0)
    return 0;
  /* A TP2 rank sketches its vocabulary rows. */
  const uint64_t rows = engine->tp
                            ? ds41_tp_count(ds41_tp_split::kVocabRows,
                                            DS41_N_VOCAB, engine->tp->rank)
                            : DS41_N_VOCAB;
  if (w->elements / w->dim[0] != rows)
    return 0;
  return ds41_v41_head_sketch_bytes((int)w->type, (uint32_t)rows,
                                    (uint32_t)w->dim[0]);
}

bool ds41_engine_prepare_head_sketch(ds41_engine* engine) {
  const uint64_t bytes = ds41_engine_head_sketch_bytes(engine);
  if (bytes == 0)
    return false;
  uint32_t type = 0, rows = 0, k = 0;
  const void* w = nullptr;
  void *sketch = nullptr, *scratch = nullptr;
  if (!ds41_engine_output_weight(engine, &type, &w, &rows, &k) ||
      hipMalloc(&sketch, bytes) != hipSuccess ||
      hipMalloc(&scratch, DS41_V41_HEAD_SCREEN_SCRATCH_BYTES) != hipSuccess ||
      hipMemset(scratch, 0, DS41_V41_HEAD_SCREEN_SCRATCH_BYTES) != hipSuccess ||
      ds41_v41_head_sketch((int)type, w, rows, k, sketch) != 0) {
    (void)hipGetLastError();
    (void)hipFree(sketch);
    (void)hipFree(scratch);
    return false;
  }
  engine->head_sketch = sketch;
  engine->head_scratch = scratch;
  return true;
}

uint64_t ds41_engine_route_guess_bytes(const ds41_engine* engine) {
  const ds41_weights* w = engine->weights;
  if (!engine->tp)
    return 0;
  const uint64_t sketch = ds41_v41_route_sketch_bytes(w->n_expert, DS41_N_EMBD);
  return sketch ? DS41_N_LAYER *
                      (sketch + DS41_V41_ROUTE_GUESSES * sizeof(int32_t))
                : 0;
}

void ds41_engine_prepare_route_guesses(ds41_engine* engine) {
  const ds41_weights* w = engine->weights;
  const uint64_t bytes = ds41_engine_route_guess_bytes(engine);
  if (bytes == 0 || !w->router_bf16)
    return;
  uint8_t* sketches = nullptr;
  bool ok = hipMalloc(&sketches, bytes) == hipSuccess &&
            hipMemset(sketches, 0, bytes) == hipSuccess;
  const uint64_t each = ds41_v41_route_sketch_bytes(w->n_expert, DS41_N_EMBD);
  const auto norm = [&](const ds41_tensor* t) {
    return static_cast<const float*>(
        ds41_gpu_model_ptr(engine->model, t->abs_offset, t->bytes));
  };
  for (uint32_t il = 0; ok && il < DS41_N_LAYER; il++) {
    const float *from = norm(w->layer[il].attn_norm),
                *to = norm(w->layer[il].ffn_norm);
    ok = from && to &&
         ds41_v41_route_sketch(
             w->router_bf16 + (uint64_t)il * w->n_expert * DS41_N_EMBD, from,
             to, w->n_expert, DS41_N_EMBD, sketches + il * each) == 0;
  }
  if (!ok) {
    (void)hipGetLastError();
    (void)hipFree(sketches);
    return;
  }
  engine->route_sketches = sketches;
  engine->route_guesses =
      reinterpret_cast<int32_t*>(sketches + DS41_N_LAYER * each);
}

uint64_t ds41_engine_router_sketch_bytes(const ds41_engine* engine) {
  const ds41_weights* w = engine->weights;
  return w->routers_narrowed ? DS41_N_LAYER * ds41_v41_router_sketch_bytes(
                                                  w->n_expert, DS41_N_EMBD)
                             : 0;
}

void ds41_engine_prepare_router_sketches(ds41_engine* engine) {
  const ds41_weights* w = engine->weights;
  const uint64_t bytes = ds41_engine_router_sketch_bytes(engine);
  if (bytes == 0 || !w->router_bf16)
    return;
  uint8_t* sketches = nullptr;
  bool ok = hipMalloc(&sketches, bytes) == hipSuccess;
  const uint64_t each = bytes / DS41_N_LAYER;
  for (uint32_t il = 0; ok && il < DS41_N_LAYER; il++)
    ok = ds41_v41_router_sketch(
             w->router_bf16 + (uint64_t)il * w->n_expert * DS41_N_EMBD,
             w->n_expert, DS41_N_EMBD, sketches + il * each) == 0;
  if (!ok) {
    (void)hipGetLastError();
    (void)hipFree(sketches);
    return;
  }
  engine->router_sketches = sketches;
}

bool ds41_engine_output_weight(const ds41_engine* engine, uint32_t* type,
                               const void** dev_ptr, uint32_t* rows,
                               uint32_t* k) {
  if (!engine || !engine->model || !engine->weights || !engine->weights->output)
    return false;
  const ds41_tensor* w = engine->weights->output;
  const void* p = ds41_gpu_model_ptr(engine->model, w->abs_offset, w->bytes);
  if (!p || w->dim[0] == 0)
    return false;
  *type = w->type;
  *dev_ptr = p;
  *k = (uint32_t)w->dim[0];
  *rows = (uint32_t)(w->elements / w->dim[0]);
  return true;
}

bool ds41_decoder_embed(const ds41_decoder* d, const int* tokens, uint32_t n,
                        float* host_rows) {
  const ds41_tensor* embd = d->engine->weights->token_embd;
  const uint64_t row_bytes = embd->bytes / DS41_N_VOCAB;
  for (uint32_t t = 0; t < n; t++)
    if (tokens[t] < 0 || tokens[t] >= (int)DS41_N_VOCAB ||
        !dequant_row(embd->type,
                     host(d, embd) + (uint64_t)tokens[t] * row_bytes,
                     host_rows + (uint64_t)t * kDim, kDim))
      return false;
  return true;
}

const float* ds41_decoder_freq_plain(const ds41_decoder* d) {
  return d->freq_plain;
}
