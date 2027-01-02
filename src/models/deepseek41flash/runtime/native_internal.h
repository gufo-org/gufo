#ifndef GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_NATIVE_INTERNAL_H_
#define GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_NATIVE_INTERNAL_H_

#include <cstddef>
#include <cstdint>

#include "../kernels/rocm/ds41_v41.h"
#include "model.h"
#include "model_data_internal.h"

struct ds41_dspark_model;
struct ds41_engram_tables;
struct ds41_expert_store;
struct ds41_model;
struct ds41_session;
struct ds41_vocab;
struct ds41_weights;

struct ds41_string_view {
  const char* ptr;
  uint64_t len;
};

struct ds41_string_iterator {
  const ds41_model* model;
  uint64_t pos;
  uint64_t remaining;
};

struct ds41_engine {
  ds41_model* model;
  ds41_vocab* vocab;
  ds41_weights* weights;
  ds41_dspark_model* dspark;
  ds41_engram_tables* engram;
  ds41_expert_store* expert_store;
  bool rocm_ready;
  uint32_t prefill_batch;  // most tokens per prefill batch
  uint32_t sessions;       // the caller will create
  bool exact_prefill;      // no decoder SWA bounded replay
  float* image_bias;       // device [layer][expert], or NULL without vision
  struct ds41_tp* tp;      // this rank of a TP2 pair, or NULL
  /* Sessions whose latest frontier logits stay only on the device until read
   * or displaced by another session's evaluation. */
  ds41_session* dirty_logits[DS41_DECODER_MAX_JOINT];
  uint32_t n_dirty_logits;
  /* The output head's sketch and its screen's device words, or NULL
   * (ds41_engine_prepare_head_sketch). */
  void* head_sketch;
  void* head_scratch;
  /* A TP2 rank's route sketches, one after the other by layer, and
   * [layer][DS41_V41_ROUTE_GUESSES] guessed experts, or NULL
   * (ds41_engine_prepare_route_guesses). */
  void* route_sketches;
  int32_t* route_guesses;
  /* The routers' sketches, one after the other by layer, or NULL
   * (ds41_engine_prepare_router_sketches). */
  uint8_t* router_sketches;
};

/* Maps the GGUF at `path` (the first shard of a split build) and parses its
 * metadata and tensor directory; throws std::runtime_error when the file is
 * invalid, leaving `model` closed. */
void ds41_model_open(ds41_model* model, const char* path);
void ds41_model_close(ds41_model* model);

bool ds41_model_string_array_begin(const ds41_model* model, const char* key,
                                   ds41_string_iterator* iterator);
bool ds41_model_string_array_next(ds41_string_iterator* iterator,
                                  ds41_string_view* value);

ds41_vocab* ds41_vocab_create(const ds41_model* model);
void ds41_vocab_destroy(ds41_vocab* vocab);
void ds41_vocab_tokenize(const ds41_vocab* vocab, const char* text, size_t len,
                         ds41_tokens* tokens);
void ds41_vocab_tokenize_rendered_chat(const ds41_vocab* vocab,
                                       const char* text, size_t len,
                                       ds41_tokens* tokens,
                                       const ds41_text_span* literal = nullptr,
                                       size_t n_literal = 0,
                                       bool grounding = false);
char* ds41_vocab_token_text(const ds41_vocab* vocab, int token, size_t* length);
int ds41_vocab_size(const ds41_vocab* vocab);
int ds41_vocab_eos(const ds41_vocab* vocab);
int ds41_vocab_think_end(const ds41_vocab* vocab);
bool ds41_vocab_is_stop(const ds41_vocab* vocab, int token);

void ds41_tokens_push(ds41_tokens* tokens, int token);
void ds41_tokens_copy(ds41_tokens* destination, const ds41_tokens* source);
bool ds41_tokens_starts_with(const ds41_tokens* tokens,
                             const ds41_tokens* prefix);

int ds41_sample_argmax(const float* logits, uint32_t vocabulary_size);
int ds41_sample_top_p_min_p(const float* logits, uint32_t vocabulary_size,
                            float temperature, int top_k, float top_p,
                            float min_p, uint64_t* rng_state);

#endif  // GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_NATIVE_INTERNAL_H_
