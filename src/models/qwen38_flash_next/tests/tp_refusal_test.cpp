// What TP=2 refuses on Flash-Next, with a stub communicator that never
// exchanges: a world other than two ranks and a DFlash2 drafter at load, and
// LoRA and steering registration on a loaded rank. Loading rank 0 uploads
// its half of the trunk and runs no collective. A 1,536-token prefill on
// that rank must reach its first exchange (the first layer's DeltaNet output
// projection runs at a rank's half width before it); the TP=2 probe's
// --prompt-tokens covers the layers after it on two hosts. Reads
// QWEN38_FLASH_NEXT_MODEL and QWEN38_FLASH_NEXT_MTP_MODEL; skips without
// them (QWEN38_FLASH_NEXT_DFLASH_MODEL is not needed: the path is refused
// before it is opened).

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/models/qwen38_flash_next/tests/flash_next_options.hpp"
#include "src/runtime/distributed/tp_communicator.hpp"
#include "tests/support/model_path.hpp"

namespace qfn = gufo::models::qwen4exp;

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

/// A communicator whose every exchange fails; nothing here may exchange.
class StubCommunicator final : public gufo::distributed::TpCommunicator {
public:
  explicit StubCommunicator(std::uint32_t world) : world_(world) {}
  std::uint32_t rank() const noexcept override { return 0; }
  std::uint32_t world_size() const noexcept override { return world_; }
  int device_index() const noexcept override { return 0; }
  std::string Describe() const override { return "stub"; }
  std::size_t MaxPartialBytes() const noexcept override { return 48U << 20; }
  Resident ResidentBytes() const noexcept override { return {}; }
  bool BeginOperation(std::uint64_t, std::string* error) override {
    return Refuse(error);
  }
  bool EndOperation(std::uint64_t, std::string* error) override {
    return Refuse(error);
  }
  const float* ExchangePartial(const float*, std::size_t, hipStream_t,
                               std::string* error) override {
    (void)Refuse(error);
    return nullptr;
  }
  bool StartPartial(const float*, std::size_t, hipStream_t,
                    std::string* error) override {
    return Refuse(error);
  }
  const float* FinishPartial(std::size_t, std::string* error) override {
    (void)Refuse(error);
    return nullptr;
  }
  bool QueuePartial(std::size_t, QueuedPartial*, std::string* error) override {
    return Refuse(error);
  }
  bool CheckQueued(std::string* error) override { return Refuse(error); }
  bool TransferBulk(const void*, std::size_t, bool, void*, std::size_t, bool,
                    hipStream_t, std::string* error) override {
    return Refuse(error);
  }
  void Abort(const std::string&) noexcept override {}

  bool exchanged{false};

private:
  bool Refuse(std::string* error) {
    exchanged = true;
    if (error != nullptr)
      *error = "the stub communicator does not exchange";
    return false;
  }
  std::uint32_t world_;
};

qfn::ModelOptions Options(const std::string& mtp,
                          std::shared_ptr<StubCommunicator> communicator) {
  auto options = qwen38_flash_next_test::FlashNext(
      {.max_context = 2048, .mtp_model_path = mtp, .max_draft_tokens = 7});
  options.tp_communicator = std::move(communicator);
  return options;
}

template<class Call>
bool Throws(Call&& call, const std::string& part) {
  try {
    (void)call();
  } catch (const std::invalid_argument& error) {
    return std::string(error.what()).find(part) != std::string::npos;
  }
  return false;
}

}  // namespace

int main() {
  const std::string model_path =
      gufo::testing::ModelPath(
          "flash-next-q4/UD-Q4_K_XL/"
          "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
          "QWEN38_FLASH_NEXT_MODEL")
          .string();
  const char* model = model_path.empty() ? nullptr : model_path.c_str();
  const std::string mtp_path =
      gufo::testing::ModelPath(
          "flash-next-q4/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
          "QWEN38_FLASH_NEXT_MTP_MODEL")
          .string();
  const char* mtp = mtp_path.empty() ? nullptr : mtp_path.c_str();
  if (!model || !*model || !mtp || !*mtp) {
    std::cerr << "QWEN38_FLASH_NEXT_MODEL and QWEN38_FLASH_NEXT_MTP_MODEL "
                 "are not set; skipping\n";
    return 77;
  }
  try {
    std::string error;
    Require(qfn::Model::Load(
                model, Options(mtp, std::make_shared<StubCommunicator>(3)),
                &error) == nullptr &&
                error.find("exactly two ranks") != std::string::npos,
            "a world of three ranks was not refused: " + error);
    std::cout << "world_three,PASS\n";

    auto dflash = Options({}, std::make_shared<StubCommunicator>(2));
    dflash.dflash_model_path = "unopened-dflash2.gguf";
    error.clear();
    Require(
        qfn::Model::Load(model, dflash, &error) == nullptr &&
            error.find("does not run a DFlash2 drafter") != std::string::npos,
        "a DFlash2 drafter was not refused: " + error);
    std::cout << "dflash2,PASS\n";

    auto communicator = std::make_shared<StubCommunicator>(2);
    error.clear();
    auto rank = qfn::Model::Load(model, Options(mtp, communicator), &error);
    Require(rank != nullptr, "rank 0 did not load: " + error);
    Require(!communicator->exchanged, "loading a rank exchanged");
    Require(Throws([&] { return rank->RegisterLora("unopened-lora.gguf"); },
                   "not supported under TP=2"),
            "LoRA was not refused under TP=2");
    std::cout << "lora,PASS\n";
    Require(Throws(
                [&] {
                  return rank->RegisterSteering(
                      "unopened-steering.gguf",
                      gufo::ext::TextAdapterKind::kSteeringAddition);
                },
                "not supported under TP=2"),
            "steering was not refused under TP=2");
    std::cout << "steering,PASS\n";

    // A prefill of 1,024 tokens or more takes the wide kernel shapes, which
    // must accept a rank's half-width projections: it reaches the first
    // exchange, where the stub fails it, instead of failing in a kernel.
    std::string text;
    while (text.size() < 16384)
      text +=
          "The keeper of the lighthouse wrote down every ship, its flag, "
          "its cargo and the weather on the evening it passed. ";
    auto tokens = rank->Tokenize(text);
    Require(tokens.size() >= 1536, "the long prompt is too short");
    tokens.resize(1536);
    auto session = rank->CreateSession(gufo::core::SessionMode::kSpeculative,
                                       2048, &error);
    Require(session != nullptr, "session: " + error);
    error.clear();
    Require(!session->Sync(tokens, &error), "the stub prefill succeeded");
    Require(
        communicator->exchanged,
        "a 1,536-token TP prefill failed before its first exchange: " + error);
    std::cout << "long_prefill_reaches_exchange,PASS\n";
  } catch (const std::exception& failure) {
    std::cerr << "tp_refusal_test: " << failure.what() << '\n';
    return 1;
  }
  return 0;
}
