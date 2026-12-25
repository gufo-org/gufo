#ifndef GUFO_CHAT_RESPONSE_H
#define GUFO_CHAT_RESPONSE_H

#include <stdbool.h>
#include <stddef.h>

#include "gufo/chat_request.h"

typedef enum GufoChatFinishReason {
  GUFO_CHAT_FINISH_STOP = 0,
  GUFO_CHAT_FINISH_LENGTH = 1,
  GUFO_CHAT_FINISH_STOP_SEQUENCE = 2,
} GufoChatFinishReason;

typedef struct GufoChatMetrics {
  size_t prompt_tokens;
  size_t completion_tokens;
  size_t cached_prompt_tokens;
  size_t reasoning_tokens;
  size_t draft_tokens;
  size_t draft_accepted_tokens;
  size_t draft_rounds;
  double prompt_tokens_per_second;
  double decode_ms;
  bool cache_hit;
  GufoChatBytes cache_miss_reason;
  size_t cache_common_prefix_tokens;
  size_t cache_checkpoint_tokens;
  size_t cache_restore_bytes;
  size_t cache_snapshot_bytes;
  size_t cache_disk_queued_bytes;
  double cache_restore_ms;
  double cache_snapshot_ms;
  double cache_disk_enqueue_ms;
  bool cache_disk_hit;
  size_t prefill_tokens;
  size_t prefill_chunks;
  size_t active_decode_prefill_chunks;
  size_t max_prefill_chunk_tokens;
  size_t max_prefill_layer_groups;
  size_t prefill_yield_rounds;
  size_t queue_depth_at_submit;
  size_t client_queue_depth_at_submit;
  size_t resident_requests_at_admission;
  size_t requested_logical_concurrency;
  size_t physical_execution_width;
  double queue_ms;
  double shared_prefix_wait_ms;
  double prefill_ms;
  double ttft_ms;
  double mean_inter_token_ms;
  double max_inter_token_ms;
  GufoChatBytes execution_plan;
  GufoChatBytes component_cache_json;
  GufoChatBytes timings_json;
} GufoChatMetrics;

#endif  // GUFO_CHAT_RESPONSE_H
