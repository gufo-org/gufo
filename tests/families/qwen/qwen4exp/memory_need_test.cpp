// The announced memory need against the load it describes, built per model
// (CMakeLists.txt). The counting walk must request exactly the bytes the load
// allocates, with either draft model and without, and must not touch the load.
//
// CTest reads <ENV>_MODEL, <ENV>_MTP_MODEL and <ENV>_DFLASH_MODEL, else the
// model store, and skips without the model.

#include <cstdint>
#include <cstdlib>
#include <gufo/ext/memory_need.hpp>
#include <iostream>
#include <string>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "tests/support/model_path.hpp"
#include QWEN4EXP_TEST_MODEL_OPS
#include QWEN4EXP_TEST_MODEL_TRAITS

namespace {

namespace q = gufo::models::qwen4exp;
namespace model = QWEN4EXP_TEST_MODEL_NS;

bool Same(const char* what, std::uint64_t announced, std::uint64_t allocated) {
  std::cout << "  " << what << ": announced " << announced << ", allocated "
            << allocated << '\n';
  return announced == allocated;
}

bool Check(const std::string& path, const std::string& mtp,
           const std::string& dflash, std::uint32_t context) {
  std::cout << (!mtp.empty()      ? "MTP"
                : !dflash.empty() ? "DFlash2"
                                  : "no drafts")
            << ", context " << context << '\n';
  std::string error;
  const auto loaded = q::Model::Load(path,
                                     {.max_context = context,
                                      .mtp_model_path = mtp,
                                      .dflash_model_path = dflash,
                                      .sessions = 2,
                                      .traits = &model::Traits(),
                                      .ops = &model::rocm::Ops()},
                                     &error);
  if (!loaded) {
    std::cerr << error << '\n';
    return false;
  }
  const auto need = gufo::ext::AnnouncedNeed();
  if (!need) {
    std::cerr << "nothing was announced\n";
    return false;
  }
  const auto allocated = loaded->Allocated();
  const auto& vision = loaded->VisionEncoder();
  const auto mode = mtp.empty() && dflash.empty()
                        ? gufo::core::SessionMode::kAutoregressive
                        : gufo::core::SessionMode::kSpeculative;
  bool ok =
      Same("weights", need->weight_bytes - (vision ? vision->WeightBytes() : 0),
           allocated.weights);
  ok &= Same("buffers", need->buffer_bytes, allocated.buffers);
  ok &= Same("session state and pinned host memory",
             need->state_bytes + need->growth_bytes + need->host_bytes,
             2 * loaded->SessionBytes(mode, context) + allocated.host);
  return ok;
}

}  // namespace

int main() {
  const std::string prefix = QWEN4EXP_TEST_MODEL_ENV;
  const auto path = gufo::testing::ModelPath(QWEN4EXP_TEST_STORE_MODEL,
                                             (prefix + "_MODEL").c_str());
  const auto mtp = gufo::testing::ModelPath(QWEN4EXP_TEST_STORE_MTP,
                                            (prefix + "_MTP_MODEL").c_str());
  if (path.empty()) {
    std::cerr << "neither GUFO_MODELS_DIR nor " << prefix
              << "_MODEL names the model; skipping\n";
    return 77;
  }
  const auto dflash = gufo::testing::ModelPath(
      QWEN4EXP_TEST_STORE_DFLASH, (prefix + "_DFLASH_MODEL").c_str());
  bool ok = Check(path.string(), {}, {}, 4096);
  ok &= Check(path.string(), {}, {}, 131072);
  if (!mtp.empty())
    ok &= Check(path.string(), mtp.string(), {}, 131072);
  else
    std::cout << "SKIPPED with MTP: neither GUFO_MODELS_DIR nor " << prefix
              << "_MTP_MODEL names its file\n";
  if (!dflash.empty())
    ok &= Check(path.string(), {}, dflash.string(), 131072);
  else
    std::cout << "SKIPPED with DFlash2: neither GUFO_MODELS_DIR nor " << prefix
              << "_DFLASH_MODEL names its file\n";
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
