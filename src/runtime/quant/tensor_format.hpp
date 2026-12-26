#ifndef GUFO_RUNTIME_QUANT_TENSOR_FORMAT_HPP_
#define GUFO_RUNTIME_QUANT_TENSOR_FORMAT_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "src/formats/gguf/cpp/gguf_reader.hpp"

namespace gufo::quant {

// Tensor formats a model does not have to know. An extension, or Gufo for a
// GGML type, registers how a format is laid out and how to decode it on the
// CPU; a model that finds a tensor it cannot read natively asks for the decoder
// and converts the rows to a type it runs. Formats are looked up when a file
// opens and when its weights load, never during inference.

/// One matrix of a tensor (a 3-D tensor holds several, back to back).
struct TensorFormatMatrix {
  const std::uint8_t* data{};
  std::uint64_t rows{};
  std::uint64_t cols{};
};

struct TensorFormat {
  /// The GGUF tensor type. It means this format only in a file whose metadata
  /// has `gufo.format.<id>` = `name`, so a type GGML assigns later is never
  /// read as an extension's.
  std::uint32_t id{};
  std::string name;
  /// `id` is the one GGML assigned to this very format, which files use
  /// without declaring it.
  bool ggml_id{false};
  /// A row is whole blocks of `block_cols` weights in `block_bytes` bytes.
  std::uint32_t block_cols{};
  std::uint32_t block_bytes{};
  /// Writes rows [first_row, first_row + rows) as F32 to out[rows][cols]. Runs
  /// on several threads at once. False: the data is not valid.
  bool (*decode)(const TensorFormatMatrix& matrix, std::uint64_t first_row,
                 std::uint64_t rows, float* out) noexcept {};
};

/// Registers a format, or replaces the one with its id; Q6_K is there already.
/// Like the other extension registrations this precedes any model load and is
/// not synchronized with lookups. Throws std::invalid_argument for an
/// incomplete description, or the id of a type core defines.
void RegisterTensorFormat(TensorFormat format);

/// The format of tensors of type `id` in `file`, or null when none is
/// registered, or the file does not declare one whose id is not GGML's. The
/// pointer stays valid.
[[nodiscard]] const TensorFormat* FindTensorFormat(const core::GgufReader& file,
                                                   std::uint32_t id) noexcept;

/// Encoded bytes of a tensor of `elements` weights in rows of `cols`, or zero
/// when the format does not hold that shape.
[[nodiscard]] std::size_t TensorFormatBytes(const TensorFormat& format,
                                            std::uint64_t elements,
                                            std::uint64_t cols) noexcept;

/// A tensor stored in a registered format: what its rows are converted from.
/// The bytes stay in the file's mapping.
struct FormattedTensor {
  const TensorFormat* format{};
  std::string name;
  std::span<const std::uint8_t> data;
  std::uint64_t cols{};
  std::uint64_t rows{};  ///< Per matrix.
  std::uint64_t matrices{1};
};

/// Looks up the format of `tensor`. Null with `error` empty when there is no
/// registered format for its type in `file`, else null with what is wrong with
/// the tensor.
[[nodiscard]] std::shared_ptr<const FormattedTensor> BindFormattedTensor(
    const core::GgufReader& file, const core::GgufTensorInfo& tensor,
    std::string& error);

/// Writes rows [first_row, first_row + rows), counted through all matrices, as
/// Q8_0 or F32 rows to `out`, on up to `threads` threads. False with `error`
/// when the data does not decode, or decodes to a value `type` cannot hold.
[[nodiscard]] bool ConvertRows(const FormattedTensor& tensor,
                               core::GgmlType type, std::uint64_t first_row,
                               std::uint64_t rows, std::uint8_t* out,
                               std::size_t threads, std::string& error);

}  // namespace gufo::quant

#endif  // GUFO_RUNTIME_QUANT_TENSOR_FORMAT_HPP_
