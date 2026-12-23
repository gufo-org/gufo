#include "src/families/qwen/qwen4exp_engine/rocm/blaslt.hpp"

#include <array>
#include <hipblaslt/hipblaslt-ext.hpp>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

void AssignError(std::string* error, const char* message) {
  if (error != nullptr) {
    *error = message;
  }
}

/// The stream widths of the known qwen4exp geometries (config.hpp).
bool IsHiddenWidth(int k) {
  for (const models::qwen4exp::Geometry& g : models::qwen4exp::kKnownGeometries)
    if (k == static_cast<int>(g.hidden))
      return true;
  return false;
}

bool OwnF16(hipDataType type, int k) {
  // Every F16 projection of the hidden row (router, GDN alpha/beta at any
  // expert count): library plans are chosen per token count, so a row's
  // logits would depend on its pass width.
  return type == HIP_R_16F && IsHiddenWidth(k);
}

/// The hyper-connection pairs: down [rank, 4 x hidden] and up
/// [4 x hidden, rank]. A llama.cpp-converted BF16 checkpoint keeps both in
/// BF16.
bool IsHcPair(int m, int k) {
  for (const models::qwen4exp::Geometry& g :
       models::qwen4exp::kKnownGeometries) {
    const int rank = static_cast<int>(g.hc_rank);
    const int hc_dim = 4 * static_cast<int>(g.hidden);
    if ((m == rank && k == hc_dim) || (m == hc_dim && k == rank)) {
      return true;
    }
  }
  return false;
}

bool OwnBf16(hipDataType type, int m, int k) {
  // The indexer query/key projections, TP2 halves, the PLE key (4 * hidden)
  // and value (hidden) projections, and the hyper-connection pairs. The
  // library's narrow tile rotates its K reduction by the token tile's index,
  // so a token's result depended on its position within the batch.
  return type == HIP_R_16BF &&
         ((IsHiddenWidth(k) && (m == 512 || m == 256 || m == 128 || m == 64 ||
                                m == 4 * k || m == k)) ||
          IsHcPair(m, k));
}

}  // namespace

struct BlasLt::Plan {
  hipblasLtMatmulDesc_t operation{nullptr};
  hipblasLtMatrixLayout_t weights{nullptr};
  hipblasLtMatrixLayout_t input{nullptr};
  hipblasLtMatrixLayout_t output{nullptr};
  hipblasLtMatmulAlgo_t algorithm{};

  ~Plan() {
    if (output != nullptr)
      (void)hipblasLtMatrixLayoutDestroy(output);
    if (input != nullptr)
      (void)hipblasLtMatrixLayoutDestroy(input);
    if (weights != nullptr)
      (void)hipblasLtMatrixLayoutDestroy(weights);
    if (operation != nullptr)
      (void)hipblasLtMatmulDescDestroy(operation);
  }
};

BlasLt::~BlasLt() {
  plans_.clear();
  if (handle_ != nullptr) {
    (void)hipblasLtDestroy(handle_);
  }
}

std::unique_ptr<BlasLt> BlasLt::Create(hipStream_t stream, std::string* error) {
  std::unique_ptr<BlasLt> blas(new BlasLt());
  blas->stream_ = stream;
  if (hipblasLtCreate(&blas->handle_) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error, "hipblasLtCreate failed");
    return nullptr;
  }
  return blas;
}

std::unique_ptr<BlasLt::Plan> BlasLt::MakePlan(hipDataType type, int m, int n,
                                               int k,
                                               std::string* error) const {
  auto p = std::make_unique<Plan>();
  const hipblasOperation_t transpose = HIPBLAS_OP_T;
  const hipblasOperation_t normal = HIPBLAS_OP_N;
  if (hipblasLtMatmulDescCreate(&p->operation, HIPBLAS_COMPUTE_32F,
                                HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatmulDescSetAttribute(
          p->operation, HIPBLASLT_MATMUL_DESC_TRANSA, &transpose,
          sizeof(transpose)) != HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatmulDescSetAttribute(
          p->operation, HIPBLASLT_MATMUL_DESC_TRANSB, &normal,
          sizeof(normal)) != HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&p->weights, type, k, m, k) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&p->input, type, k, n, k) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&p->output, HIP_R_32F, m, n, m) !=
          HIPBLAS_STATUS_SUCCESS) {
    AssignError(error, "hipBLASLt descriptor creation failed");
    return nullptr;
  }

  const float one = 1.0F;
  const float zero = 0.0F;
  const auto usable = [&](hipblasLtMatmulAlgo_t& algorithm) {
    std::size_t workspace = 0;
    return hipblaslt_ext::matmulIsAlgoSupported(
               handle_, p->operation, &one, p->weights, p->input, &zero,
               p->output, p->output, algorithm,
               workspace) == HIPBLAS_STATUS_SUCCESS &&
           workspace == 0;
  };

  // Initialize the solution library and keep a deterministic fallback for
  // other tensor geometries. No trial GEMMs run on model activations.
  hipblasLtMatmulPreference_t preference = nullptr;
  if (hipblasLtMatmulPreferenceCreate(&preference) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error, "hipBLASLt preference creation failed");
    return nullptr;
  }
  constexpr std::size_t workspace = 0;
  (void)hipblasLtMatmulPreferenceSetAttribute(
      preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace,
      sizeof(workspace));
  std::array<hipblasLtMatmulHeuristicResult_t, 16> candidates{};
  int count = 0;
  const auto status = hipblasLtMatmulAlgoGetHeuristic(
      handle_, p->operation, p->weights, p->input, p->output, p->output,
      preference, candidates.size(), candidates.data(), &count);
  (void)hipblasLtMatmulPreferenceDestroy(preference);

  if (status == HIPBLAS_STATUS_SUCCESS) {
    for (int i = 0; i < count; ++i) {
      if (candidates[i].state == HIPBLAS_STATUS_SUCCESS &&
          candidates[i].workspaceSize == 0 && usable(candidates[i].algo)) {
        p->algorithm = candidates[i].algo;
        return p;
      }
    }
  }
  AssignError(error, "no workspace-free hipBLASLt kernel for the GEMM shape");
  return nullptr;
}

bool BlasLt::Gemm(const void* weights, const void* input, float* out,
                  hipDataType type, int m, int n, int k, std::string* error,
                  std::size_t input_stride) {
  if (m <= 0 || n <= 0 || k <= 0) {
    AssignError(error, "hipBLASLt dimensions must be positive");
    return false;
  }
  // Library edge tiles change the accumulation order when the same token
  // moves within a batch. Router and recurrent-gate errors then amplify across
  // layers. Keep one K reduction for every row and prefill chunk size.
  if (OwnF16(type, k)) {
    return UnquantizedF16Gemm(weights, static_cast<const __half*>(input), out,
                              n, m, k, stream_, input_stride);
  }
  if (input_stride != 0 && input_stride != static_cast<std::size_t>(k)) {
    AssignError(error, "padded rows need Gufo's own F16 kernel");
    return false;
  }
  // The library's MT32x32x64 BF16 kernel starts each 32-token tile's K loop
  // at a block rotated by the tile's index in the batch, so a token's indexer
  // score depended on its position modulo 128 tokens within the prefill
  // chunk, and a top-k near-tie could select another key with the chunking.
  if (OwnBf16(type, m, k)) {
    return DenseBf16Gemm(weights, input, out, n, m, k, stream_);
  }
  Plan* p = FindPlan(type, m, n, k, error);
  return p != nullptr && Run(*p, weights, input, out, error);
}

bool BlasLt::Prepare(hipDataType type, int m, int n, int k,
                     std::string* error) {
  if (m <= 0 || n <= 0 || k <= 0) {
    AssignError(error, "hipBLASLt dimensions must be positive");
    return false;
  }
  return OwnF16(type, k) || OwnBf16(type, m, k) ||
         FindPlan(type, m, n, k, error) != nullptr;
}

BlasLt::Plan* BlasLt::FindPlan(hipDataType type, int m, int n, int k,
                               std::string* error) {
  // Exact dimensions prevent the first ragged request from determining
  // which kernel later requests in the same size bucket receive.
  const std::array<int, 4> key{static_cast<int>(type), m, n, k};
  auto& p = plans_[key];
  if (!p)
    p = MakePlan(type, m, n, k, error);
  return p.get();
}

bool BlasLt::UsesOwnKernel(hipDataType type, int m, int k) {
  return OwnF16(type, k) || OwnBf16(type, m, k);
}

bool BlasLt::LibraryGemm(const void* weights, const void* input, float* out,
                         hipDataType type, int m, int n, int k,
                         std::string* error) {
  Plan* p = FindPlan(type, m, n, k, error);
  return p != nullptr && Run(*p, weights, input, out, error);
}

bool BlasLt::Run(Plan& p, const void* weights, const void* input, float* out,
                 std::string* error) {
  const float one = 1.0F;
  const float zero = 0.0F;
  if (hipblasLtMatmul(handle_, p.operation, &one, weights, p.weights, input,
                      p.input, &zero, out, p.output, out, p.output,
                      &p.algorithm, nullptr, 0,
                      stream_) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error, "hipBLASLt GEMM failed");
    return false;
  }
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
