#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/eager/packed_row_sums.hpp"
#include "src/families/qwen/eager/packed_rows.hpp"
#include "src/runtime/hip/buffer_sink.hpp"

namespace gufo::qwen::eager {
namespace {

__device__ __forceinline__ std::uint32_t Bfloat16Exponent(std::uint32_t bits) {
  return (bits >> 7U) & 0xFFU;
}

// Shared by the packing passes: one workgroup per row, thread t owning units
// t, t + 256, ... A weight escapes when its exponent is not above the row's
// base, which covers zeros and subnormals.
__launch_bounds__(256) __global__
    void PackedRowsScanKernel(const std::uint16_t* __restrict__ weights,
                              std::uint32_t units_per_row,
                              PackedRow* __restrict__ rows,
                              std::uint32_t* __restrict__ escape_total) {
  __shared__ std::uint32_t reduced[256];
  const std::uint16_t* row = weights + static_cast<std::size_t>(blockIdx.x) *
                                           units_per_row * kPackedUnitWeights;
  std::uint32_t largest = 0;
  for (std::uint32_t unit = threadIdx.x; unit < units_per_row; unit += 256) {
#pragma unroll
    for (unsigned k = 0; k < kPackedUnitWeights; ++k)
      largest =
          max(largest, Bfloat16Exponent(row[unit * kPackedUnitWeights + k]));
  }
  reduced[threadIdx.x] = largest;
  __syncthreads();
  for (unsigned t = 0; t < 256; ++t)
    largest = max(largest, reduced[t]);
  __syncthreads();
  const std::uint32_t base = largest > 15U ? largest - 15U : 0U;
  std::uint32_t count = 0;
  for (std::uint32_t unit = threadIdx.x; unit < units_per_row; unit += 256) {
#pragma unroll
    for (unsigned k = 0; k < kPackedUnitWeights; ++k)
      count +=
          Bfloat16Exponent(row[unit * kPackedUnitWeights + k]) > base ? 0U : 1U;
  }
  reduced[threadIdx.x] = count;
  __syncthreads();
  if (threadIdx.x != 0)
    return;
  count = 0;
  for (unsigned t = 0; t < 256; ++t)
    count += reduced[t];
  rows[blockIdx.x] = PackedRow{base << 23U, 0U, count, 0U};
  if (count != 0)
    atomicAdd(escape_total, count);
}

__launch_bounds__(256) __global__
    void PackedRowsWriteKernel(const std::uint16_t* __restrict__ weights,
                               std::uint32_t units_per_row,
                               PackedUnit* __restrict__ units,
                               PackedRow* __restrict__ rows,
                               PackedEscape* __restrict__ escapes,
                               std::uint32_t* __restrict__ escape_cursor) {
  __shared__ std::uint32_t counts[256];
  __shared__ std::uint32_t begin;
  const std::uint16_t* row = weights + static_cast<std::size_t>(blockIdx.x) *
                                           units_per_row * kPackedUnitWeights;
  const PackedRow info = rows[blockIdx.x];
  const std::uint32_t base = info.exponent_base >> 23U;
  std::uint32_t slot = 0;
  if (info.escape_count != 0) {
    // Thread t's escapes follow those of the threads before it.
    std::uint32_t count = 0;
    for (std::uint32_t unit = threadIdx.x; unit < units_per_row; unit += 256) {
#pragma unroll
      for (unsigned k = 0; k < kPackedUnitWeights; ++k)
        count += Bfloat16Exponent(row[unit * kPackedUnitWeights + k]) > base
                     ? 0U
                     : 1U;
    }
    counts[threadIdx.x] = count;
    if (threadIdx.x == 0) {
      begin = atomicAdd(escape_cursor, info.escape_count);
      rows[blockIdx.x].escape_begin = begin;
    }
    __syncthreads();
    slot = begin;
    for (unsigned t = 0; t < threadIdx.x; ++t)
      slot += counts[t];
  }
  for (std::uint32_t unit = threadIdx.x; unit < units_per_row; unit += 256) {
    std::uint32_t fields[kPackedUnitWeights];
#pragma unroll
    for (unsigned k = 0; k < kPackedUnitWeights; ++k) {
      const std::uint32_t column = unit * kPackedUnitWeights + k;
      const std::uint32_t weight = row[column];
      const std::uint32_t exponent = Bfloat16Exponent(weight);
      fields[k] = 0;
      if (exponent > base)
        fields[k] = ((weight >> 4U) & 0x800U) | ((exponent - base) << 7U) |
                    (weight & 0x7FU);
      else
        escapes[slot++] = PackedEscape{column, weight << 16U};
    }
    PackedUnit packed;
    packed.words[0] = fields[0] | (fields[1] << 12U) | (fields[2] << 24U);
    packed.words[1] = (fields[2] >> 8U) | (fields[3] << 4U) |
                      (fields[4] << 16U) | (fields[5] << 28U);
    packed.words[2] =
        (fields[5] >> 4U) | (fields[6] << 8U) | (fields[7] << 20U);
    units[static_cast<std::size_t>(blockIdx.x) * units_per_row + unit] = packed;
  }
}

__launch_bounds__(256) __global__
    void PackedRowsVerifyKernel(const std::uint16_t* __restrict__ weights,
                                std::uint32_t units_per_row,
                                const PackedUnit* __restrict__ units,
                                const PackedRow* __restrict__ rows,
                                const PackedEscape* __restrict__ escapes,
                                std::uint32_t* __restrict__ mismatches) {
  const std::uint16_t* row = weights + static_cast<std::size_t>(blockIdx.x) *
                                           units_per_row * kPackedUnitWeights;
  const PackedRow info = rows[blockIdx.x];
  std::uint32_t wrong = 0;
  for (std::uint32_t unit = threadIdx.x; unit < units_per_row; unit += 256) {
    float decoded[kPackedUnitWeights];
    UnpackUnit(
        units[static_cast<std::size_t>(blockIdx.x) * units_per_row + unit],
        info, escapes, unit, decoded);
#pragma unroll
    for (unsigned k = 0; k < kPackedUnitWeights; ++k)
      wrong +=
          __float_as_uint(decoded[k]) ==
                  static_cast<std::uint32_t>(row[unit * kPackedUnitWeights + k])
                      << 16U
              ? 0U
              : 1U;
  }
  if (wrong != 0)
    atomicAdd(mismatches, wrong);
}

// One workgroup per row, thread t writing units t, t + 256, ...
__launch_bounds__(256) __global__
    void PackedRowLookupKernel(PackedMatrix matrix, std::uint32_t units_per_row,
                               const std::uint32_t* __restrict__ row_ids,
                               float* __restrict__ output) {
  const std::uint32_t row = row_ids[blockIdx.x];
  const PackedRow info = matrix.rows[row];
  const auto* units = reinterpret_cast<const PackedUnit*>(matrix.units) +
                      static_cast<std::size_t>(row) * units_per_row;
  float* target = output + static_cast<std::size_t>(blockIdx.x) *
                               units_per_row * kPackedUnitWeights;
  for (std::uint32_t unit = threadIdx.x; unit < units_per_row; unit += 256) {
    float weights[kPackedUnitWeights];
    UnpackUnit(units[unit], info, matrix.escapes, unit, weights);
#pragma unroll
    for (unsigned k = 0; k < kPackedUnitWeights; ++k)
      target[unit * kPackedUnitWeights + k] = weights[k];
  }
}

struct PackedGemvArgs {
  const PackedUnit* units[kPackedGemvMaxGroups];
  const PackedRow* rows[kPackedGemvMaxGroups];
  const PackedEscape* escapes;
  float* outputs[kPackedGemvMaxGroups];
  // Running row totals of the groups; the last is the row count.
  std::uint32_t row_end[kPackedGemvMaxGroups];
};

template<unsigned kOrderWaves, PackedShape kShape, unsigned kVectors>
__launch_bounds__(kShape.waves * 32) __global__
    void PackedGemvKernel(PackedGemvArgs args, const uint4* __restrict__ inputs,
                          std::uint32_t units_per_row) {
  constexpr unsigned kSums = kPackedSums<kOrderWaves, kShape>;
  __shared__ float wave_sums[kVectors][kSums][kShape.waves];
  const unsigned wave = threadIdx.x / 32;
  unsigned group = 0;
#pragma unroll
  for (unsigned boundary = 1; boundary < kPackedGemvMaxGroups; ++boundary)
    group += blockIdx.x >= args.row_end[boundary - 1] ? 1U : 0U;
  const std::uint32_t begin = group == 0U ? 0U : args.row_end[group - 1];
  const std::uint32_t row = blockIdx.x - begin;
  SumPackedRows<kOrderWaves, kShape, kVectors, 1>(
      {args.units[group] + static_cast<std::size_t>(row) * units_per_row},
      {args.rows[group][row]}, args.escapes, inputs, units_per_row, wave, [] {},
      [&](unsigned, unsigned v, unsigned i, float total) {
        wave_sums[v][i][wave] = total;
      });
  __syncthreads();
  if (threadIdx.x >= kVectors)
    return;
  float total = 0.0F;
#pragma unroll
  for (unsigned index = 0; index < kSums * kShape.waves; ++index)
    total += wave_sums[threadIdx.x][index / kShape.waves][index % kShape.waves];
  args.outputs[group][static_cast<std::size_t>(threadIdx.x) *
                          (args.row_end[group] - begin) +
                      row] = total;
}

struct PackedSwiGluArgs {
  const PackedUnit* units[2];
  const PackedRow* rows[2];
  const PackedEscape* escapes;
  hip_bfloat16* output;
  std::uint32_t row_count;
};

// The first half of the workgroup's waves takes the gate row, the second half
// the up row.
template<PackedShape kShape, unsigned kVectors>
__launch_bounds__(kShape.waves * 64) __global__
    void PackedGemvSwiGluKernel(PackedSwiGluArgs args,
                                const uint4* __restrict__ inputs,
                                std::uint32_t units_per_row) {
  constexpr unsigned kSums = kPackedSums<8, kShape>;
  __shared__ float wave_sums[kVectors][2][kSums][kShape.waves];
  const unsigned wave = threadIdx.x / 32 % kShape.waves;
  const unsigned matrix = threadIdx.x / 32 / kShape.waves;
  const std::uint32_t row = blockIdx.x;
  SumPackedRows<8, kShape, kVectors, 1>(
      {args.units[matrix] + static_cast<std::size_t>(row) * units_per_row},
      {args.rows[matrix][row]}, args.escapes, inputs, units_per_row, wave,
      [] {},
      [&](unsigned, unsigned v, unsigned i, float total) {
        wave_sums[v][matrix][i][wave] = total;
      });
  __syncthreads();
  if (threadIdx.x >= kVectors)
    return;
  float totals[2] = {};
#pragma unroll
  for (unsigned index = 0; index < kSums * kShape.waves; ++index)
#pragma unroll
    for (unsigned m = 0; m < 2; ++m)
      totals[m] +=
          wave_sums[threadIdx.x][m][index / kShape.waves][index % kShape.waves];
  const float gate = static_cast<float>(hip_bfloat16(totals[0]));
  const float up = static_cast<float>(hip_bfloat16(totals[1]));
  const float activated =
      static_cast<float>(hip_bfloat16(gate / (1.0F + expf(-gate))));
  args.output[static_cast<std::size_t>(threadIdx.x) * args.row_count + row] =
      hip_bfloat16(activated * up);
}

void RequireHip(hipError_t status, const char* operation) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("packed rows: ") + operation + ": " +
                             hipGetErrorString(status));
}

/// Calls `launch.operator()<batch>()`.
template<typename Launch>
void ForVectors(std::size_t batch, Launch&& launch) {
  [&]<std::size_t... kIndex>(std::index_sequence<kIndex...>) {
    (void)((batch == kIndex + 1 &&
            (launch.template operator()<static_cast<unsigned>(kIndex + 1)>(),
             true)) ||
           ...);
  }(std::make_index_sequence<kPackedGemvMaxBatch>{});
}

/// Calls `launch.operator()<shape>()` with the shape that streams a row of
/// `units` fastest in the eight-wave order. A row must issue all its loads
/// early for the stream to reach the memory rate, one row per workgroup of as
/// few waves as hold them. On gfx1151 these read 210 to 230 GB/s, where one to
/// four rows per workgroup of eight waves, each with one load in flight, read
/// 150 to 190 GB/s; the ceiling is 236 GB/s.
template<typename Launch>
void ForShape(std::uint32_t units, Launch&& launch) {
  if (units == 128)
    launch.template operator()<PackedShape{.waves = 1, .sets = 4}>();
  else if (units == 256)
    launch.template operator()<PackedShape{.waves = 2, .sets = 4}>();
  else if (units == 384)
    launch.template operator()<PackedShape{.waves = 4, .sets = 3}>();
  else
    launch.template operator()<PackedShape{.waves = 4, .sets = 2}>();
}

/// Rows of 1,024, 2,048 or 3,072 weights or a multiple of 2,048.
constexpr bool SupportedColumns(std::size_t columns) {
  return columns == 1024 || columns == 3072 ||
         (columns != 0 && columns % 2048 == 0);
}

bool SupportedInputs(const void* inputs, std::size_t batch, std::size_t columns,
                     std::uint64_t rows) {
  return batch != 0 && batch <= kPackedGemvMaxBatch &&
         SupportedColumns(columns) && rows != 0 &&
         rows <= std::numeric_limits<std::uint32_t>::max() &&
         reinterpret_cast<std::uintptr_t>(inputs) % sizeof(uint4) == 0;
}

}  // namespace

PackedWeights::~PackedWeights() {
  Free();
}

void PackedWeights::Free() {
  if (allocation_ != nullptr)
    (void)hipFree(allocation_);
  if (escapes_ != nullptr)
    (void)hipFree(escapes_);
  allocation_ = nullptr;
  escapes_ = nullptr;
  matrices_.clear();
}

bool PackedWeights::Pack(std::span<const PackedSource> sources,
                         hipStream_t stream,
                         gufo::hip::BufferSink* counting) {
  Free();
  const auto aligned = [](std::size_t bytes) {
    return (bytes + 255) & ~std::size_t{255};
  };
  struct Job {
    const std::uint16_t* weights;
    std::uint32_t units_per_row;
    unsigned int row_count;
    PackedUnit* units;
    PackedRow* rows;
  };
  // Three counters lead the allocation: the escape total, the cursor the
  // write pass hands escape ranges out from, and the verify mismatches.
  constexpr std::size_t kCounterBytes = 3 * sizeof(std::uint32_t);
  std::size_t total = aligned(kCounterBytes);
  const auto unit_bytes = [&](const PackedSource& source) {
    return aligned(source.rows * PackedRowWords(source.columns) *
                   sizeof(std::uint32_t));
  };
  for (const PackedSource& source : sources) {
    if (source.rows == 0 || !SupportedColumns(source.columns))
      return false;
    total += unit_bytes(source) + aligned(source.rows * sizeof(PackedRow));
  }
  if (counting != nullptr) {
    (void)counting->Loose(&allocation_, total, "packed weights");
    for (const PackedSource& source : sources)
      matrices_[source.weights_bfloat16] = PackedMatrix{
          static_cast<const std::uint32_t*>(source.weights_bfloat16), nullptr,
          nullptr};
    return true;
  }
  if (hipMalloc(&allocation_, total) != hipSuccess) {
    allocation_ = nullptr;
    return false;
  }
  auto* counters = static_cast<std::uint32_t*>(allocation_);
  auto* next = static_cast<std::uint8_t*>(allocation_) + aligned(kCounterBytes);
  std::vector<Job> jobs;
  jobs.reserve(sources.size());
  for (const PackedSource& source : sources) {
    auto* units = reinterpret_cast<PackedUnit*>(next);
    next += unit_bytes(source);
    auto* rows = reinterpret_cast<PackedRow*>(next);
    next += aligned(source.rows * sizeof(PackedRow));
    jobs.push_back(
        {static_cast<const std::uint16_t*>(source.weights_bfloat16),
         static_cast<std::uint32_t>(source.columns / kPackedUnitWeights),
         static_cast<unsigned int>(source.rows), units, rows});
  }
  RequireHip(hipMemsetAsync(counters, 0, kCounterBytes, stream),
             "clear counters");
  for (const Job& job : jobs)
    PackedRowsScanKernel<<<job.row_count, 256, 0, stream>>>(
        job.weights, job.units_per_row, job.rows, &counters[0]);
  std::uint32_t escape_count = 0;
  RequireHip(hipMemcpyAsync(&escape_count, &counters[0], sizeof(escape_count),
                            hipMemcpyDeviceToHost, stream),
             "read escape count");
  RequireHip(hipStreamSynchronize(stream), "scan");
  // Never empty, so the kernels always hold a valid pointer.
  if (hipMalloc(&escapes_, (std::size_t{escape_count} + 1) *
                               sizeof(PackedEscape)) != hipSuccess) {
    escapes_ = nullptr;
    Free();
    return false;
  }
  auto* escapes = static_cast<PackedEscape*>(escapes_);
  for (const Job& job : jobs)
    PackedRowsWriteKernel<<<job.row_count, 256, 0, stream>>>(
        job.weights, job.units_per_row, job.units, job.rows, escapes,
        &counters[1]);
  // The copies must hold every weight exactly: decode them all once.
  for (const Job& job : jobs)
    PackedRowsVerifyKernel<<<job.row_count, 256, 0, stream>>>(
        job.weights, job.units_per_row, job.units, job.rows, escapes,
        &counters[2]);
  std::uint32_t mismatches = 0;
  RequireHip(hipMemcpyAsync(&mismatches, &counters[2], sizeof(mismatches),
                            hipMemcpyDeviceToHost, stream),
             "read mismatches");
  RequireHip(hipStreamSynchronize(stream), "write");
  RequireHip(hipGetLastError(), "launch");
  if (mismatches != 0)
    throw std::runtime_error("packed decode weights differ from BF16");
  for (const Job& job : jobs)
    matrices_[job.weights] = PackedMatrix{
        reinterpret_cast<const std::uint32_t*>(job.units), job.rows, escapes};
  return true;
}

bool PackedWeights::Matches(const PackedMatrix& matrix,
                            const PackedSource& source,
                            hipStream_t stream) const {
  auto* mismatches = static_cast<std::uint32_t*>(allocation_);
  RequireHip(hipMemsetAsync(mismatches, 0, sizeof(*mismatches), stream),
             "clear mismatches");
  PackedRowsVerifyKernel<<<static_cast<unsigned int>(source.rows), 256, 0,
                           stream>>>(
      static_cast<const std::uint16_t*>(source.weights_bfloat16),
      static_cast<std::uint32_t>(source.columns / kPackedUnitWeights),
      reinterpret_cast<const PackedUnit*>(matrix.units), matrix.rows,
      matrix.escapes, mismatches);
  std::uint32_t count = 0;
  RequireHip(hipMemcpyAsync(&count, mismatches, sizeof(count),
                            hipMemcpyDeviceToHost, stream),
             "read mismatches");
  RequireHip(hipStreamSynchronize(stream), "compare");
  RequireHip(hipGetLastError(), "launch");
  return count == 0;
}

const PackedMatrix* PackedWeights::Find(const void* weights_bfloat16) const {
  const auto found = matrices_.find(weights_bfloat16);
  return found == matrices_.end() ? nullptr : &found->second;
}

bool LaunchPackedGemv(std::span<const PackedGemvGroup> groups,
                      const void* inputs_bfloat16, std::size_t batch,
                      std::size_t columns, PackedOrder order,
                      hipStream_t stream) {
  if (groups.empty() || groups.size() > kPackedGemvMaxGroups)
    return false;
  std::uint64_t rows = 0;
  for (const PackedGemvGroup& group : groups)
    rows += group.rows;
  if (!SupportedInputs(inputs_bfloat16, batch, columns, rows))
    return false;
  PackedGemvArgs args{};
  args.escapes = groups.front().matrix.escapes;
  std::uint32_t end = 0;
  for (std::size_t g = 0; g < kPackedGemvMaxGroups; ++g) {
    if (g < groups.size()) {
      args.units[g] =
          reinterpret_cast<const PackedUnit*>(groups[g].matrix.units);
      args.rows[g] = groups[g].matrix.rows;
      args.outputs[g] = groups[g].output;
      end += static_cast<std::uint32_t>(groups[g].rows);
    }
    args.row_end[g] = end;
  }
  const auto units = static_cast<std::uint32_t>(columns / kPackedUnitWeights);
  const auto* inputs = static_cast<const uint4*>(inputs_bfloat16);
  ForVectors(batch, [&]<unsigned kVectors>() {
    const auto launch = [&]<unsigned kOrderWaves, PackedShape kShape>() {
      PackedGemvKernel<kOrderWaves, kShape, kVectors>
          <<<end, kShape.waves * 32, 0, stream>>>(args, inputs, units);
    };
    if (order == PackedOrder::kEightWaves) {
      ForShape(units, [&]<PackedShape kShape>() {
        launch.template operator()<8, kShape>();
      });
    } else {
      // Eight sets of more than four vectors do not fit in the registers.
      constexpr unsigned kSets = kVectors <= 4 ? 8 : 4;
      if (units % 256 == 0)
        launch.template operator()<1, PackedShape{.waves = 1, .sets = kSets}>();
      else
        launch.template operator()<1, PackedShape{.waves = 1, .sets = 4}>();
    }
  });
  return true;
}

bool LaunchPackedGemvSwiGlu(const PackedMatrix& gate, const PackedMatrix& up,
                            const void* inputs_bfloat16, void* output_bfloat16,
                            std::size_t batch, std::size_t rows,
                            std::size_t columns, hipStream_t stream) {
  if (output_bfloat16 == nullptr || output_bfloat16 == inputs_bfloat16 ||
      !SupportedInputs(inputs_bfloat16, batch, columns, rows))
    return false;
  const PackedSwiGluArgs args{{reinterpret_cast<const PackedUnit*>(gate.units),
                               reinterpret_cast<const PackedUnit*>(up.units)},
                              {gate.rows, up.rows},
                              gate.escapes,
                              static_cast<hip_bfloat16*>(output_bfloat16),
                              static_cast<std::uint32_t>(rows)};
  const auto units = static_cast<std::uint32_t>(columns / kPackedUnitWeights);
  const auto* inputs = static_cast<const uint4*>(inputs_bfloat16);
  ForVectors(batch, [&]<unsigned kVectors>() {
    ForShape(units, [&]<PackedShape kShape>() {
      PackedGemvSwiGluKernel<kShape, kVectors>
          <<<args.row_count, kShape.waves * 64, 0, stream>>>(args, inputs,
                                                             units);
    });
  });
  return true;
}

void LaunchPackedRowLookup(const PackedMatrix& matrix,
                           const std::uint32_t* row_ids, float* output,
                           std::size_t count, std::size_t columns,
                           hipStream_t stream) {
  if (count == 0)
    return;
  PackedRowLookupKernel<<<static_cast<unsigned int>(count), 256, 0, stream>>>(
      matrix, static_cast<std::uint32_t>(columns / kPackedUnitWeights), row_ids,
      output);
}

}  // namespace gufo::qwen::eager
