#include "src/families/qwen/qwen4exp_engine/continuation_identity.hpp"

#include <cmath>
#include <sstream>

#include "src/models/qwen38_flash_next/traits.hpp"
#include "src/runtime/speculative/speculative_verifier.hpp"
#include "tests/support/continuation_identity.hpp"

namespace identity_test {
using namespace gufo;
using namespace gufo::models::qwen4exp;
void FlashCases() {
  for (bool mtp : {false, true}) {
    Golden("draft-" + std::to_string(mtp),
           Qwen4expCompatibilityIdentity(
               gufo::models::qwen38_flash_next::Traits(), artifact, draft, mtp,
               4096, 4, 1, 0.0F, 0, 0, 0.0F, "absolute-v1"));
    Golden("context-" + std::to_string(mtp),
           Qwen4expCompatibilityIdentity(
               gufo::models::qwen38_flash_next::Traits(), artifact, draft, mtp,
               131072, 4, 1, 0.0F, 0, 0, 0.0F, "absolute-v1"));
    Golden("position-" + std::to_string(mtp),
           Qwen4expCompatibilityIdentity(
               gufo::models::qwen38_flash_next::Traits(), artifact, draft, mtp,
               4096, 4, 1, 0.0F, 0, 0, 0.0F,
               "absolute-yarn-v1;factor=0x1p+1;original=262144;beta_fast=0x1p+"
               "5;beta_slow=0x1p+0"));
    Golden("concurrency-" + std::to_string(mtp),
           Qwen4expCompatibilityIdentity(
               gufo::models::qwen38_flash_next::Traits(), artifact, draft, mtp,
               4096, 4, 8, 0.0F, 0, 0, 0.0F, "absolute-v1"));
    Golden("tokens-" + std::to_string(mtp),
           Qwen4expCompatibilityIdentity(
               gufo::models::qwen38_flash_next::Traits(), artifact, draft, mtp,
               4096, 7, 1, 0.0F, 0, 0, 0.0F, "absolute-v1"));
  }
  Golden("artifact",
         Qwen4expCompatibilityIdentity(
             gufo::models::qwen38_flash_next::Traits(), draft, artifact, true,
             4096, 4, 1, 0.0F, 0, 0, 0.0F, "absolute-v1"));
}

void Validation() {
  for (const std::string& bad :
       {std::string{}, std::string(63, 'a'), std::string(64, 'A'),
        std::string(64, 'g'), std::string(65, 'a')}) {
    Reject(
        [&] {
          Qwen4expCompatibilityIdentity(
              gufo::models::qwen38_flash_next::Traits(), bad, draft, false,
              4096, 4, 1, 0.0F, 0, 0, 0.0F, "absolute-v1");
        },
        "Qwen3.8-Flash-Next disk cache requires an artifact fingerprint");
    Reject(
        [&] {
          Qwen4expCompatibilityIdentity(
              gufo::models::qwen38_flash_next::Traits(), artifact, bad, true,
              4096, 4, 1, 0.0F, 0, 0, 0.0F, "absolute-v1");
        },
        "Qwen3.8-Flash-Next MTP disk cache requires a draft artifact "
        "fingerprint");
  }
  Golden("draft-0",
         Qwen4expCompatibilityIdentity(
             gufo::models::qwen38_flash_next::Traits(), artifact, "ignored",
             false, 4096, 4, 1, 0.0F, 0, 0, 0.0F, "absolute-v1"));
  // A DFlash2 drafter keys the identity by its artifact; without one the
  // identity is the autoregressive one.
  {
    const auto id = [&](std::string_view fp, std::string_view scheme) {
      return Qwen4expCompatibilityIdentity(
          gufo::models::qwen38_flash_next::Traits(), artifact, {}, false, 4096,
          7, 1, 0.0F, 0, 0, 0.0F, "absolute-v1", ext::kGgufIdentityScheme,
          ext::kGgufIdentityScheme, fp, scheme);
    };
    const auto ar = id({}, ext::kGgufIdentityScheme);
    const auto a = id(draft, ext::kGgufIdentityScheme);
    const auto b = id(std::string(64, 'c'), ext::kGgufIdentityScheme);
    const auto c = id(draft, "dflash2-checkpoint-sha256-v1");
    Require(ar == Qwen4expCompatibilityIdentity(
                      gufo::models::qwen38_flash_next::Traits(), artifact,
                      "ignored", false, 4096, 7, 1, 0.0F, 0, 0, 0.0F,
                      "absolute-v1"),
            "a DFlash2-less identity changed");
    Require(a != ar && a != b && a != c, "DFlash2 drafters share an identity");
    Require(Text(a).ends_with("draft_backend=qfn-dflash2-v1\ndraft_artifact_id="
                              "gguf-sha256-v1:" +
                              draft +
                              "\ndraft_max_tokens=7\ndraft_cost_concurrency="
                              "1\n"),
            "DFlash2 identity serialization changed");
    Reject([&] { (void)id(std::string(63, 'a'), ext::kGgufIdentityScheme); },
           "Qwen3.8-Flash-Next DFlash2 disk cache requires a drafter "
           "fingerprint");
  }
  int model{}, other{};
  const auto base_identity =
      Qwen4expProcessIdentity(&model, 4096, false, 4, 1, 0.75F, 0, 0, 0.0F);
  const auto next_bonus = Qwen4expProcessIdentity(
      &model, 4096, false, 4, 1, std::nextafter(0.75F, 1.0F), 0, 0, 0.0F);
  Require(base_identity != next_bonus,
          "adjacent router-bonus floats alias in identity");
  const auto negative_zero =
      Qwen4expProcessIdentity(&model, 4096, false, 4, 1, -0.0F, 0, 0, -0.0F);
  const auto positive_zero =
      Qwen4expProcessIdentity(&model, 4096, false, 4, 1, 0.0F, 0, 0, 0.0F);
  Require(negative_zero == positive_zero,
          "signed zero splits an otherwise identical identity");
  std::ostringstream pointer;
  pointer << &model;
  Require(
      Text(Qwen4expProcessIdentity(&model, 4096, true, 4, 8, 0.0F, 0, 0,
                                   0.0F)) ==
          "schema=gufo-process-text-continuation-v1\nmodel_instance=" +
              pointer.str() +
              "\ncontext_tokens=4096\nmtp=1\ndraft_max_tokens=4\ndraft_"
              "cost_concurrency=8\ncache_router_bonus_bits=00000000\n"
              "cache_router_bonus_core=0\ncache_router_bonus_skip_layers=0\n"
              "cache_prior_bias_bits=00000000\n",
      "process identity serialization changed");
  const auto baseline =
      Qwen4expProcessIdentity(&model, 4096, false, 4, 1, 0.0F, 0, 0, 0.0F);
  Require(
      Text(baseline) ==
          "schema=gufo-process-text-continuation-v1\nmodel_instance=" +
              pointer.str() +
              "\ncontext_tokens=4096\nmtp=0\ndraft_max_tokens=4\ndraft_"
              "cost_concurrency=1\ncache_router_bonus_bits=00000000\n"
              "cache_router_bonus_core=0\ncache_router_bonus_skip_layers=0\n"
              "cache_prior_bias_bits=00000000\n",
      "disabled-MTP process identity serialization changed");
  Require(baseline != Qwen4expProcessIdentity(&other, 4096, false, 4, 1, 0.0F,
                                              0, 0, 0.0F),
          "model lifetimes alias");
  Require(baseline != Qwen4expProcessIdentity(&model, 8192, false, 4, 1, 0.0F,
                                              0, 0, 0.0F),
          "process contexts alias");
  Require(baseline != Qwen4expProcessIdentity(&model, 4096, true, 4, 1, 0.0F, 0,
                                              0, 0.0F),
          "process MTP modes alias");
  Require(baseline != Qwen4expProcessIdentity(&model, 4096, false, 7, 1, 0.0F,
                                              0, 0, 0.0F),
          "process draft lengths alias");
  Require(baseline != Qwen4expProcessIdentity(&model, 4096, false, 4, 8, 0.0F,
                                              0, 0, 0.0F),
          "process concurrency aliases");
}

}  // namespace identity_test
int main() {
  return identity_test::Run([] {
    identity_test::FlashCases();
    identity_test::Validation();
  });
}
