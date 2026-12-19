#include <gufo/ext/generated/nemochonk_nano_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "src/models/nemochonk_nano/nemochonk_probe.hpp"
#include "src/models/nemochonk_nano/nemochonk_runner.hpp"

void nemochonk_nano_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_nemochonk_nano::kProvider_nemochonk_nano);
#if defined(ENGINE_ENABLE_HIP)
  registry.AddTextProvider({
      .id = "nemochonk-nano",
      .probe = &gufo::models::nemochonk::ProbeNemoChonk,
      .probe_gguf = &gufo::models::nemochonk::ProbeNemoChonkGguf,
      .create = &gufo::models::nemochonk::CreateNemoChonkTextRunner,
      // The MTP layer was trained for three steps: up to three drafts a
      // round, each after one the head gives >= Engine::kDraftGate (the
      // measured policy, Engine::kDraftDepth).
      // A long context match drafts up to Engine::kLookupDepth.
      .speculative_defaults = {{.backend = "mtp",
                                .max_draft_tokens = 7,
                                .min_draft_tokens = 1,
                                .draft_policy = {},
                                .draft_policies = {}}},
  });
#endif
}
