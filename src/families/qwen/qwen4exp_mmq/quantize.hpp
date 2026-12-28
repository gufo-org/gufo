#pragma once

#include "common.hpp"
#include "mmq.hpp"

#include <cstdint>

#define HIP_QUANTIZE_BLOCK_SIZE     256
#define HIP_QUANTIZE_BLOCK_SIZE_MMQ 128

static_assert(MATRIX_ROW_PADDING %    HIP_QUANTIZE_BLOCK_SIZE      == 0, "Risk of out-of-bounds access.");
static_assert(MATRIX_ROW_PADDING % (4*HIP_QUANTIZE_BLOCK_SIZE_MMQ) == 0, "Risk of out-of-bounds access.");

void quantize_row_q8_1_hip(
        const float * x, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, hipStream_t stream);

// quantize_row_q8_1_hip for `slots` one-expert rows, written in expert
// order: row r of vy is slot slot_of_rank[r], whose expert is sorted_ids[r].
// For 16..64 slots of width 512, a non-null runs also requests the compact
// down-run list (count followed by up to slots entries) in the same grid.
void quantize_row_q8_1_by_expert_hip(
        const float * x, const int32_t * ids, void * vy, int32_t * sorted_ids,
        int32_t * slot_of_rank, int64_t ne00, int64_t s01, int64_t ne0,
        int slots, hipStream_t stream, int32_t * runs);

// quantize_mmq_q8_1_hip for ne1 rows of ne0 values with d and sum per 32, the
// blocks of a row one after another.
void quantize_mmq_q8_1_rows_hip(const float * x, void * vy, int64_t ne0, int64_t ne1, hipStream_t stream);

void quantize_mmq_q8_1_hip(
        const float * x, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, hipStream_t stream);
