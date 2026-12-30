// The 12-bit copy of a BF16 matrix (hipk::PackDense12): decode products with
// it must equal the BF16 matrix's bit for bit, with values too small for the
// format's exponent (and zeros) in some rows, and a matrix with a row the
// format cannot hold must be refused. No model.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"

namespace {

namespace hipk = gufo::models::nemochonk::hipk;

constexpr int kRows = 500, kCols = 3072, kTokens = 8;

void Check(hipError_t e) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(e));
    std::exit(2);
  }
}

template<typename T>
T* Device(const std::vector<T>& h) {
  T* p = nullptr;
  Check(hipMalloc(&p, h.size() * sizeof(T)));
  Check(hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
  return p;
}

/// Whether `w` packs; then its products with every count of rows are compared.
bool Packs(const std::vector<std::uint16_t>& w, bool* same) {
  hipk::DenseMatrix m;
  m.data = Device(w);
  m.bf16 = true;
  m.n = kRows;
  m.k = kCols;
  auto* packed =
      Device(std::vector<std::uint32_t>(hipk::Dense12Words(kRows, kCols)));
  int* misses = Device(std::vector<int>(1));
  hipk::PackDense12(nullptr, m, packed, misses);
  int missed = 0;
  Check(hipMemcpy(&missed, misses, sizeof missed, hipMemcpyDeviceToHost));

  std::mt19937 rng(5);
  std::normal_distribution<float> normal(0.0F, 0.7F);
  std::vector<float> x(static_cast<std::size_t>(kTokens) * kCols);
  for (float& v : x)
    v = normal(rng);
  const float* dx = Device(x);
  const std::size_t outputs = static_cast<std::size_t>(kTokens) * kRows;
  float* y = Device(std::vector<float>(outputs));
  const auto product = [&](const std::uint32_t* p, int rows) {
    m.packed = p;
    Check(hipMemset(y, 0, outputs * sizeof(float)));
    hipk::GemvDense(nullptr, m, dx, kCols, y, kRows, rows);
    std::vector<float> h(outputs);
    Check(
        hipMemcpy(h.data(), y, outputs * sizeof(float), hipMemcpyDeviceToHost));
    return h;
  };
  *same = true;
  for (int rows = 1; rows <= kTokens; ++rows) {
    const auto a = product(nullptr, rows), b = product(packed, rows);
    *same = *same && a[0] != 0.0F &&
            std::memcmp(a.data(), b.data(), outputs * sizeof(float)) == 0;
  }
  return missed == 0;
}

}  // namespace

int main() {
  std::mt19937 rng(3);
  // Signs, mantissas and exponents of 14 binades below a largest one a row.
  std::vector<std::uint16_t> w(static_cast<std::size_t>(kRows) * kCols);
  for (std::size_t i = 0; i < w.size(); ++i) {
    const unsigned top = 110 + i / kCols % 20;
    w[i] = static_cast<std::uint16_t>((rng() & 0x807Fu) |
                                      ((top - rng() % 15) << 7));
  }
  // Up to all the far values a row may have, zeros among them.
  const auto far = [&](std::size_t row, int count) {
    for (int i = 0; i < count; ++i)
      w[row * kCols + static_cast<std::size_t>(i) * 23 + 5] =
          static_cast<std::uint16_t>(i % 9 == 0 ? rng() & 0x8000u
                                                : (rng() & 0x807Fu) |
                                                      ((60 + rng() % 30) << 7));
  };
  for (std::size_t row = 0; row < kRows; row += 7)
    far(row, static_cast<int>(row) % (hipk::kDense12Far + 1));
  far(kRows - 1, hipk::kDense12Far);
  bool same = false;
  if (!Packs(w, &same) || !same) {
    std::puts(same ? "dense: a matrix that fits was refused"
                   : "dense: the products differ");
    return 1;
  }
  far(kRows / 2, hipk::kDense12Far + 1);
  if (Packs(w, &same)) {
    std::puts("dense: a row with too many far values was packed");
    return 1;
  }
  std::puts("dense: ok");
  return 0;
}
