#include "src/runtime/quant/tensor_format.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstring>
#include <deque>
#include <limits>
#include <stdexcept>
#include <thread>
#include <utility>

#include "src/formats/gguf/cpp/tensor_sizer.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"

namespace gufo::quant {
namespace {

bool DecodeQ6K(const TensorFormatMatrix& m, std::uint64_t first_row,
               std::uint64_t rows, float* out) noexcept {
  const std::size_t row_bytes = m.cols / 256 * sizeof(block_q6_K);
  DequantizeQ6_K(m.data + first_row * row_bytes, out, rows * m.cols);
  return true;
}

// A deque keeps registered formats at stable addresses.
std::deque<TensorFormat>& Formats() {
  static std::deque<TensorFormat> formats{
      {.id = static_cast<std::uint32_t>(core::GgmlType::kQ6_K),
       .name = "Q6_K",
       .ggml_id = true,
       .block_cols = 256,
       .block_bytes = sizeof(block_q6_K),
       .decode = DecodeQ6K}};
  return formats;
}

std::size_t SizeTensor(const core::GgufReader& file, std::uint32_t type,
                       std::uint64_t elements,
                       std::uint64_t first_dimension) noexcept {
  const TensorFormat* format = FindTensorFormat(file, type);
  return format != nullptr
             ? TensorFormatBytes(*format, elements, first_dimension)
             : 0;
}

}  // namespace

void RegisterTensorFormat(TensorFormat format) {
  const auto fail = [&](std::string_view reason) {
    throw std::invalid_argument("tensor format '" + format.name + "' " +
                                std::string(reason));
  };
  if (format.name.empty())
    fail("needs a name");
  if (format.id > std::numeric_limits<std::uint16_t>::max())
    fail("has an id outside GGUF's 16 bits");
  if (core::ToString(static_cast<core::GgmlType>(format.id)) != "UNKNOWN")
    fail("has the id of a type core defines");
  if (format.block_cols == 0 || format.block_bytes == 0)
    fail("needs a block size");
  if (format.decode == nullptr)
    fail("needs a decoder");
  auto& formats = Formats();
  const auto known = std::ranges::find(formats, format.id, &TensorFormat::id);
  if (known != formats.end())
    *known = std::move(format);
  else
    formats.push_back(std::move(format));
  core::SetTensorSizer(SizeTensor);
}

const TensorFormat* FindTensorFormat(const core::GgufReader& file,
                                     std::uint32_t id) noexcept {
  const auto& formats = Formats();
  const auto format = std::ranges::find(formats, id, &TensorFormat::id);
  if (format == formats.end())
    return nullptr;
  if (format->ggml_id)
    return &*format;
  std::array<char, 32> key{};
  constexpr std::string_view kPrefix = "gufo.format.";
  char* digits = std::ranges::copy(kPrefix, key.data()).out;
  const char* end = std::to_chars(digits, key.data() + key.size(), id).ptr;
  const auto name = file.GetMetadataString({key.data(), end});
  return !name || *name == format->name ? &*format : nullptr;
}

std::size_t TensorFormatBytes(const TensorFormat& format,
                              std::uint64_t elements,
                              std::uint64_t cols) noexcept {
  if (cols == 0 || elements % cols != 0 || cols % format.block_cols != 0)
    return 0;
  const std::uint64_t blocks = elements / format.block_cols;
  if (blocks > std::numeric_limits<std::size_t>::max() / format.block_bytes)
    return 0;
  return static_cast<std::size_t>(blocks) * format.block_bytes;
}

std::shared_ptr<const FormattedTensor> BindFormattedTensor(
    const core::GgufReader& file, const core::GgufTensorInfo& tensor,
    std::string& error) {
  error.clear();
  const TensorFormat* format =
      FindTensorFormat(file, static_cast<std::uint32_t>(tensor.type));
  if (format == nullptr)
    return nullptr;
  const auto fail = [&](std::string_view reason) {
    error = "tensor " + std::string(tensor.name) + " (" + format->name + ") " +
            std::string(reason);
    return nullptr;
  };
  auto bound = std::make_shared<FormattedTensor>();
  bound->format = format;
  bound->name = tensor.name;
  const auto& d = tensor.dimensions;
  bound->cols = !d.empty() ? d[0] : 1;
  bound->rows = d.size() > 1 ? d[1] : 1;
  for (std::size_t i = 2; i < d.size(); ++i)
    bound->matrices *= d[i];
  bound->data = {static_cast<const std::uint8_t*>(tensor.data),
                 tensor.size_bytes};
  const std::size_t bytes = TensorFormatBytes(
      *format, bound->cols * bound->rows * bound->matrices, bound->cols);
  if (bytes == 0 || bound->data.size() != bytes)
    return fail("has a shape its format does not hold");
  // A payload running past its file is caught here, not as a fault later.
  const bool mapped =
      std::ranges::any_of(file.GetMappedRegions(), [&](const auto& region) {
        const auto base = reinterpret_cast<std::uintptr_t>(region.data);
        const auto at = reinterpret_cast<std::uintptr_t>(bound->data.data());
        return at >= base && at - base < region.size &&
               bytes <= region.size - (at - base);
      });
  if (!mapped)
    return fail("is truncated");
  return bound;
}

bool ConvertRows(const FormattedTensor& tensor, core::GgmlType type,
                 std::uint64_t first_row, std::uint64_t rows, std::uint8_t* out,
                 std::size_t threads, std::string& error) {
  const TensorFormat& format = *tensor.format;
  const std::size_t row_bytes = core::EncodedSizeBytes(type, tensor.cols);
  const std::uint64_t total = tensor.rows * tensor.matrices;
  if ((type != core::GgmlType::kQ8_0 && type != core::GgmlType::kF32) ||
      row_bytes == 0 || first_row > total || rows > total - first_row) {
    error = "cannot convert these rows of " + tensor.name;
    return false;
  }
  // Each step takes up to 64 rows, which may span matrices.
  constexpr std::uint64_t kStepRows = 64;
  const std::size_t matrix_bytes = tensor.data.size() / tensor.matrices;
  const std::uint64_t end_row = first_row + rows;
  std::atomic<std::uint64_t> next{first_row};
  std::atomic<bool> decoded{true};
  std::atomic<bool> fits{true};
  const auto work = [&] {
    std::vector<float> values(kStepRows * tensor.cols);
    while (decoded && fits) {
      const std::uint64_t begin = next.fetch_add(kStepRows);
      if (begin >= end_row)
        return;
      const std::uint64_t end = std::min(begin + kStepRows, end_row);
      for (std::uint64_t row = begin, count = 0; row < end; row += count) {
        const std::uint64_t in_matrix = row % tensor.rows;
        count = std::min(end - row, tensor.rows - in_matrix);
        const TensorFormatMatrix matrix{
            .data = tensor.data.data() + row / tensor.rows * matrix_bytes,
            .rows = tensor.rows,
            .cols = tensor.cols};
        std::uint8_t* to = out + (row - first_row) * row_bytes;
        if (!format.decode(matrix, in_matrix, count, values.data()))
          decoded = false;
        else if (type == core::GgmlType::kF32)
          std::memcpy(to, values.data(), count * row_bytes);
        else if (!EncodeQ8_0(values.data(), to, count * tensor.cols))
          fits = false;
      }
    }
  };
  const std::uint64_t steps = (rows + kStepRows - 1) / kStepRows;
  std::vector<std::thread> pool;
  for (std::uint64_t i = 1; i < std::min<std::uint64_t>(threads, steps); ++i)
    pool.emplace_back(work);
  work();
  for (auto& thread : pool)
    thread.join();
  if (!decoded)
    error = "tensor " + tensor.name + " is not valid " + format.name + " data";
  else if (!fits)
    error = "tensor " + tensor.name + " has values Q8_0 cannot hold";
  return decoded && fits;
}

}  // namespace gufo::quant
