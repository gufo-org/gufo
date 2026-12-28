#pragma once

/* Model-neutral helpers for building an expert store (store.hpp) from a
 * model's files: finding each expert tensor's bytes in a split GGUF,
 * turning a fixed or measured expert order into a seeding ranking, and
 * sizing the cache for hosts that run without the server. A model keeps
 * only its own data: which tensors, its ranking and its memory headroom. */

#include <cstdint>
#include <string>
#include <vector>

#include "src/platform/os/mapped_file.hpp"
#include "src/runtime/hip/expert_stream/store.hpp"

namespace gufo::expert_stream {

/* One file of a split model: its open handle and where its bytes sit in the
 * model's absolute offset space. */
struct Shard {
  platform::PlatformFile file = platform::kInvalidFile;
  uint64_t offset = 0;  // absolute offset of the file's first byte
  uint64_t size = 0;
};

/* The piece for an expert tensor of `bytes` bytes at absolute offset
 * `abs_offset` holding `experts` experts back to back (expert dimension
 * outermost, as in a GGUF expert tensor of any quantization type): the shard
 * that holds the whole tensor and one expert's bytes. With a `stride`, the
 * tensor's `bytes` are the same part of each expert, the first at `abs_offset`
 * and each `stride` file bytes after the last. False when the tensor is empty,
 * does not split evenly into experts, its parts overlap, or no shard holds
 * it. */
bool FindPiece(const Shard* shards, uint32_t n_shards, uint64_t abs_offset,
               uint64_t bytes, uint32_t experts, Piece* piece,
               uint64_t stride = 0);

/* A ranking from an expert order, most wanted first: entry i is
 * layer * stride + expert and starts with count n - i. */
std::vector<Ranked> RankingFromOrder(const uint16_t* order, size_t n,
                                     uint32_t stride);

/* Reads an expert histogram text file: a first line `magic`, then one
 * "layer expert count" line per expert, each (layer, expert) at most once,
 * every count nonzero, layer < layers and expert < experts. Sorted most
 * counted first (ties by layer, then expert). False when the file is
 * malformed. */
bool ReadHistogramRanking(const char* path, const std::string& magic,
                          uint32_t layers, uint32_t experts,
                          std::vector<Ranked>* out);

/* Store::Fit for a host that sizes the cache before its sessions exist (a
 * tool or bench): the current cache plus what is available beyond
 * `headroom`. */
bool FitAvailable(Store* store, uint64_t available, uint64_t headroom);

}  // namespace gufo::expert_stream
